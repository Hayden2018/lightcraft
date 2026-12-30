//! Non-destructive AI object removal (inpainting) pipeline helpers:
//! - Invertible working-view linear Rec.2020 ↔ sRGB HDR/wide-gamut transfer (`CropTransfer`) so the
//!   AI inpainting model runs on properly exposed, white-balanced `[0, 1]` sRGB without clipping
//!   sky/specular highlights `> 1.0` or wide-gamut Rec.2020 chromaticity, then inverts cleanly back
//!   to pre-WB scene-linear Rec.2020.
//! - Smooth low-frequency perceptual OkLab harmonization (`harmonize_ai_patch`) that removes
//!   residual VAE + 4-step FP8 diffusion color/luminance drift without creating textured edge halos.
//! - Fast resolution-independent compositing (`apply_ai_spot`) of cached pre-WB linear Rec.2020
//!   patches for both brushed and `SegMask`-backed `SpotMode::AiRemove` spots, keeping post-removal
//!   WB/exposure/tone/crop/opacity/feather edits instant.

use std::sync::Arc;

use lightcraft_color::perceptual::{oklab_from_2020, oklab_to_2020};
use lightcraft_color::transfer::{linear_to_srgb, srgb_to_linear};
use lightcraft_color::{LUMA_709, Mat3, REC2020, SRGB, luminance_2020};
use lightcraft_develop::{SegMask, Spot};
use lightcraft_geom::Point;
use lightcraft_raster::blur::gaussian;
use lightcraft_raster::{Plane, Rgb32f};

use crate::geometry::Frame;

const SHOULDER_KNEE: f32 = 0.75;
/// Cap inverse shoulder argument so `1 / (1 - t)` stays bounded (at most ~11.5× scale above knee).
const SHOULDER_MAX_T: f32 = 0.92;
/// Minimum invertible chroma-compression factor when unmasked Rec.2020 pixels fall outside sRGB
/// (pure Rec.2020 blue needs ~0.45 and pure Rec.2020 green needs ~0.54).
const MIN_GAMUT_SCALE: f32 = 0.40;
/// Safety caps for low-frequency OkLab harmonization shifts (`L` and `a`/`b`).
const HARMONIZE_MAX_DL: f32 = 0.12;
const HARMONIZE_MAX_DAB: f32 = 0.06;

/// A cached scene-linear Rec.2020 (pre-WB) AI removal crop patch in transformed normalized photo
/// coordinates.
#[derive(Clone, Debug, PartialEq)]
pub struct AiPatch {
    /// Normalized bounding box `[x0, y0, x1, y1]` in transformed image space (`Frame::norm_to_out`).
    pub rect: [f64; 4],
    pub width: usize,
    pub height: usize,
    /// Row-major `width * height` scene-linear Rec.2020 RGB pixels (pre-WB).
    pub data: Vec<[f32; 3]>,
}

impl AiPatch {
    /// Bilinear sample at normalized transformed coordinates `(nx, ny)`.
    pub fn sample_norm(&self, nx: f64, ny: f64) -> [f32; 3] {
        if self.width == 0 || self.height == 0 || self.data.len() != self.width * self.height {
            return [0.0; 3];
        }
        let rw = (self.rect[2] - self.rect[0]).max(1e-9);
        let rh = (self.rect[3] - self.rect[1]).max(1e-9);
        let u = ((nx - self.rect[0]) / rw).clamp(0.0, 1.0) * self.width as f64 - 0.5;
        let v = ((ny - self.rect[1]) / rh).clamp(0.0, 1.0) * self.height as f64 - 0.5;
        let x0 = u.floor().clamp(0.0, (self.width - 1) as f64) as usize;
        let y0 = v.floor().clamp(0.0, (self.height - 1) as f64) as usize;
        let x1 = (x0 + 1).min(self.width - 1);
        let y1 = (y0 + 1).min(self.height - 1);
        let fx = (u - x0 as f64).clamp(0.0, 1.0) as f32;
        let fy = (v - y0 as f64).clamp(0.0, 1.0) as f32;
        let p00 = self.data[y0 * self.width + x0];
        let p10 = self.data[y0 * self.width + x1];
        let p01 = self.data[y1 * self.width + x0];
        let p11 = self.data[y1 * self.width + x1];
        std::array::from_fn(|c| {
            let top = p00[c] + (p10[c] - p00[c]) * fx;
            let bot = p01[c] + (p11[c] - p01[c]) * fx;
            top + (bot - top) * fy
        })
    }
}

/// Resolved AI removal patches for one photo render, aligned by index with `DevelopSettings::spots`.
#[derive(Clone, Debug, Default)]
pub struct AiPatches {
    /// Combined hash key mixed into `Plan::pre_nr_key` so caches invalidate cleanly when patches arrive.
    pub key: u64,
    /// Per-spot patch (`Some` for ready `SpotMode::AiRemove` spots; `None` for other or pending spots).
    pub patches: Vec<Option<Arc<AiPatch>>>,
}

impl PartialEq for AiPatches {
    fn eq(&self, other: &Self) -> bool {
        self.key == other.key && self.patches.len() == other.patches.len()
    }
}

thread_local! {
    static CURRENT_AI_SPOTS: std::cell::RefCell<Option<Arc<AiPatches>>> = const { std::cell::RefCell::new(None) };
}

/// Read the active render's AI removal patches bound on the current thread via [`AiSpotsGuard`].
pub(crate) fn current_ai_spots() -> Option<Arc<AiPatches>> {
    CURRENT_AI_SPOTS.with(|cell| cell.borrow().clone())
}

/// Scoped thread-local binding for precomputed AI removal patches during a render pass.
/// Restores any previous binding on drop (including early returns and unwinds), keeping
/// `SourceInfo` free of extra fields.
pub struct AiSpotsGuard(Option<Arc<AiPatches>>);

impl AiSpotsGuard {
    pub fn enter(patches: Option<Arc<AiPatches>>) -> Self {
        let prev = CURRENT_AI_SPOTS.with(|cell| std::mem::replace(&mut *cell.borrow_mut(), patches));
        Self(prev)
    }
}

impl Drop for AiSpotsGuard {
    fn drop(&mut self) {
        CURRENT_AI_SPOTS.with(|cell| {
            *cell.borrow_mut() = self.0.take();
        });
    }
}

/// Invertible per-crop linear Rec.2020 ↔ sRGB `[0, 1]` transfer with working-view WB/exposure
/// normalization, invertible wide-gamut chroma compression, and ratio-preserving HDR highlight rolloff.
#[derive(Clone, Copy, Debug)]
pub struct CropTransfer {
    /// `None` when the working crop fits in SDR (`<= 1.0`); `Some(scale)` for a ratio-preserving
    /// Reinhard highlight shoulder above `SHOULDER_KNEE`.
    shoulder: Option<f32>,
    /// Invertible chroma compression factor in `[MIN_GAMUT_SCALE, 1.0]` when unmasked Rec.2020
    /// colors fall outside sRGB (`min(sRGB) < 0`); `1.0` for in-sRGB crops.
    gamut_scale: f32,
    /// Whether the unmasked source crop contains legitimate negative linear values (V19 signed
    /// shadow noise or measured camera looks).
    has_negatives: bool,
    /// Pre-WB linear Rec.2020 → working-view linear Rec.2020 (`ev_gain * wb_fwd`).
    work_fwd: [[f32; 3]; 3],
    /// Working-view linear Rec.2020 → pre-WB linear Rec.2020 (`ev_inv * wb_inv`).
    work_inv: [[f32; 3]; 3],
    /// Pre-WB linear Rec.2020 → working-view linear sRGB.
    to_srgb: [[f32; 3]; 3],
    /// Working-view linear sRGB → pre-WB linear Rec.2020.
    to_2020: [[f32; 3]; 3],
}

impl CropTransfer {
    /// Measure transfer parameters from unmasked pixels (`mask < 0.5`) of a linear Rec.2020 crop
    /// without external white-balance or exposure normalization.
    pub fn measure(crop: &Rgb32f, mask: &[f32]) -> Self {
        Self::measure_with_view(crop, mask, None, 0.0)
    }

    /// Measure an invertible working-view transfer from unmasked pixels (`mask < 0.5`) of a pre-WB
    /// linear Rec.2020 crop, normalizing into the photo's live white balance (`wb`) and midtone
    /// exposure (`exposure_ev`) for inference and inverting cleanly back to pre-WB linear Rec.2020
    /// on decode.
    pub fn measure_with_view(crop: &Rgb32f, mask: &[f32], wb: Option<[[f32; 3]; 3]>, exposure_ev: f32) -> Self {
        let (wb_fwd_64, wb_inv_64) = checked_wb_pair(wb);
        let wb_fwd_32 = wb_fwd_64.to_f32();
        let user_gain = if exposure_ev.is_finite() { 2f32.powf(exposure_ev.clamp(-4.0, 4.0)) } else { 1.0 };

        let mut lums: Vec<f32> = Vec::new();
        let mut neg_count = 0usize;
        let mut total_unmasked = 0usize;
        for (p, &m) in crop.data.iter().zip(mask) {
            if m >= 0.5 || !p.iter().all(|v| v.is_finite()) {
                continue;
            }
            total_unmasked += 1;
            if p[0] < -1e-4 || p[1] < -1e-4 || p[2] < -1e-4 {
                neg_count += 1;
            }
            let w = mul3(&wb_fwd_32, *p);
            let y = luminance_2020(w) * user_gain;
            if y.is_finite() && y > 1e-4 {
                lums.push(y);
            }
        }
        let has_negatives = neg_count > 0;
        let auto_gain = if lums.len() >= 16 {
            let mid = lums.len() / 2;
            let (_, med, _) = lums.select_nth_unstable_by(mid, f32::total_cmp);
            let med_y = *med;
            if med_y < 0.08 {
                (0.12 / med_y).clamp(1.0, 3.0)
            } else if med_y > 0.65 {
                (0.55 / med_y).clamp(0.35, 1.0)
            } else {
                1.0
            }
        } else {
            1.0
        };
        let ev_gain = f64::from((user_gain * auto_gain).clamp(0.125, 16.0));
        let ev_inv = 1.0 / ev_gain;

        let work_fwd_64 = Mat3::diag(ev_gain, ev_gain, ev_gain).mul(&wb_fwd_64);
        let work_inv_64 = wb_inv_64.mul(&Mat3::diag(ev_inv, ev_inv, ev_inv));
        let to_srgb_64 = REC2020.to_space(&SRGB).mul(&work_fwd_64);
        let to_2020_64 = work_inv_64.mul(&SRGB.to_space(&REC2020));
        let to_srgb = to_srgb_64.to_f32();
        let to_2020 = to_2020_64.to_f32();

        // Measure whether wide-gamut Rec.2020 colors produce negative linear sRGB channels and, if
        // so, choose one crop-wide invertible chroma-compression factor toward Rec.709 luminance.
        let mut gamut_reqs: Vec<f32> = Vec::new();
        for (p, &m) in crop.data.iter().zip(mask) {
            if m >= 0.5 || !p.iter().all(|v| v.is_finite()) {
                continue;
            }
            let s = mul3(&to_srgb, *p);
            let min_c = s[0].min(s[1]).min(s[2]);
            if min_c < -1e-4 {
                let y = luma709(s);
                if y > 1e-3 {
                    let g = (y / (y - min_c)) * 0.99;
                    if g.is_finite() {
                        gamut_reqs.push(g.clamp(MIN_GAMUT_SCALE, 1.0));
                    }
                }
            }
        }
        let gamut_scale = if !gamut_reqs.is_empty() && (gamut_reqs.len() * 200 >= total_unmasked.max(1) || gamut_reqs.len() >= 16) {
            let idx = (gamut_reqs.len() * 5 / 100).min(gamut_reqs.len() - 1);
            let (_, p05, _) = gamut_reqs.select_nth_unstable_by(idx, f32::total_cmp);
            p05.clamp(MIN_GAMUT_SCALE, 1.0)
        } else {
            1.0
        };

        // Measure highlight headroom after working-view + gamut fit using max-channel values.
        let mut peaks: Vec<f32> = Vec::with_capacity(total_unmasked);
        for (p, &m) in crop.data.iter().zip(mask) {
            if m >= 0.5 || !p.iter().all(|v| v.is_finite()) {
                continue;
            }
            let s = compress_gamut_with(mul3(&to_srgb, *p), gamut_scale);
            let peak = s[0].max(s[1]).max(s[2]).max(0.0);
            if peak.is_finite() {
                peaks.push(peak);
            }
        }
        let shoulder = if peaks.len() >= 16 {
            let idx = (peaks.len() * 998 / 1000).min(peaks.len() - 1);
            let (_, p998, _) = peaks.select_nth_unstable_by(idx, f32::total_cmp);
            let p998 = *p998;
            if p998 > 1.0 { Some((p998.min(32.0) - SHOULDER_KNEE).max(0.5)) } else { None }
        } else {
            None
        };

        Self { shoulder, gamut_scale, has_negatives, work_fwd: work_fwd_64.to_f32(), work_inv: work_inv_64.to_f32(), to_srgb, to_2020 }
    }

    /// Map a pre-WB linear Rec.2020 pixel into the working-view linear Rec.2020 frame.
    #[inline]
    pub fn to_working(&self, p: [f32; 3]) -> [f32; 3] {
        mul3(&self.work_fwd, p)
    }

    /// Map a working-view linear Rec.2020 pixel back to pre-WB linear Rec.2020.
    #[inline]
    pub fn from_working(&self, p: [f32; 3]) -> [f32; 3] {
        mul3(&self.work_inv, p)
    }

    #[inline]
    fn compress_hdr(&self, s: [f32; 3]) -> [f32; 3] {
        let s = [s[0].max(0.0), s[1].max(0.0), s[2].max(0.0)];
        let m = s[0].max(s[1]).max(s[2]);
        match self.shoulder {
            Some(scale) if m > SHOULDER_KNEE => {
                let d = m - SHOULDER_KNEE;
                let m_out = SHOULDER_KNEE + (1.0 - SHOULDER_KNEE) * (d / (d + scale));
                let ratio = m_out / m;
                [s[0] * ratio, s[1] * ratio, s[2] * ratio]
            }
            _ => [s[0].min(1.0), s[1].min(1.0), s[2].min(1.0)],
        }
    }

    #[inline]
    fn expand_hdr(&self, y: [f32; 3]) -> [f32; 3] {
        let y = [y[0].clamp(0.0, 1.0), y[1].clamp(0.0, 1.0), y[2].clamp(0.0, 1.0)];
        let m = y[0].max(y[1]).max(y[2]);
        match self.shoulder {
            Some(scale) if m > SHOULDER_KNEE => {
                let t = ((m - SHOULDER_KNEE) / (1.0 - SHOULDER_KNEE)).clamp(0.0, SHOULDER_MAX_T);
                let m_exp = SHOULDER_KNEE + scale * t / (1.0 - t);
                let ratio = m_exp / m;
                [y[0] * ratio, y[1] * ratio, y[2] * ratio]
            }
            _ => y,
        }
    }

    /// Encode pre-WB linear Rec.2020 crop into `[3, H, W]` CHW sRGB `[0, 1]` for AI inpainting.
    pub fn encode_chw(&self, crop: &Rgb32f) -> Vec<f32> {
        let hw = crop.width * crop.height;
        let mut out = vec![0.0f32; 3 * hw];
        let (r_out, rest) = out.split_at_mut(hw);
        let (g_out, b_out) = rest.split_at_mut(hw);
        for (i, p) in crop.data.iter().enumerate() {
            let lin = self.compress_hdr(compress_gamut_with(mul3(&self.to_srgb, *p), self.gamut_scale));
            r_out[i] = linear_to_srgb(lin[0]).clamp(0.0, 1.0);
            g_out[i] = linear_to_srgb(lin[1]).clamp(0.0, 1.0);
            b_out[i] = linear_to_srgb(lin[2]).clamp(0.0, 1.0);
        }
        out
    }

    /// Decode `[3, H, W]` CHW sRGB `[0, 1]` back to pre-WB scene-linear Rec.2020.
    pub fn decode_chw(&self, rgb_chw: &[f32], width: usize, height: usize) -> Rgb32f {
        let hw = width * height;
        let mut data = vec![[0.0f32; 3]; hw];
        if rgb_chw.len() < 3 * hw {
            return Rgb32f { width, height, data };
        }
        let r_in = &rgb_chw[0..hw];
        let g_in = &rgb_chw[hw..2 * hw];
        let b_in = &rgb_chw[2 * hw..3 * hw];
        let floor = if self.has_negatives { -0.5 } else { 0.0 };
        for i in 0..hw {
            let y = [srgb_to_linear(r_in[i].clamp(0.0, 1.0)), srgb_to_linear(g_in[i].clamp(0.0, 1.0)), srgb_to_linear(b_in[i].clamp(0.0, 1.0))];
            let s = expand_gamut_with(self.expand_hdr(y), self.gamut_scale);
            let rec = mul3(&self.to_2020, s);
            data[i] = [rec[0].max(floor), rec[1].max(floor), rec[2].max(floor)];
        }
        Rgb32f { width, height, data }
    }
}

fn checked_wb_pair(wb: Option<[[f32; 3]; 3]>) -> (Mat3, Mat3) {
    let Some(m) = wb else { return (Mat3::IDENTITY, Mat3::IDENTITY) };
    if !m.iter().flatten().all(|v| v.is_finite()) {
        return (Mat3::IDENTITY, Mat3::IDENTITY);
    }
    let m64 = Mat3(m.map(|r| r.map(f64::from)));
    if m64.determinant().abs() < 1e-3 {
        return (Mat3::IDENTITY, Mat3::IDENTITY);
    }
    let Some(inv) = m64.inverse() else {
        return (Mat3::IDENTITY, Mat3::IDENTITY);
    };
    if !inv.0.iter().flatten().all(|v| v.is_finite() && v.abs() < 20.0) {
        return (Mat3::IDENTITY, Mat3::IDENTITY);
    }
    (m64, inv)
}

#[inline]
fn luma709(c: [f32; 3]) -> f32 {
    c[0] * LUMA_709[0] + c[1] * LUMA_709[1] + c[2] * LUMA_709[2]
}

#[inline]
fn compress_gamut_with(c: [f32; 3], scale: f32) -> [f32; 3] {
    if scale >= 1.0 {
        return c;
    }
    let y = luma709(c);
    [y + scale * (c[0] - y), y + scale * (c[1] - y), y + scale * (c[2] - y)]
}

#[inline]
fn expand_gamut_with(c: [f32; 3], scale: f32) -> [f32; 3] {
    if scale >= 1.0 {
        return c;
    }
    let y = luma709(c);
    let inv = 1.0 / scale;
    [y + inv * (c[0] - y), y + inv * (c[1] - y), y + inv * (c[2] - y)]
}

#[inline]
fn mul3(m: &[[f32; 3]; 3], v: [f32; 3]) -> [f32; 3] {
    [
        m[0][0] * v[0] + m[0][1] * v[1] + m[0][2] * v[2],
        m[1][0] * v[0] + m[1][1] * v[1] + m[1][2] * v[2],
        m[2][0] * v[0] + m[2][1] * v[1] + m[2][2] * v[2],
    ]
}

/// Remove residual low-frequency VAE + 4-step FP8 diffusion color/luminance drift from a decoded
/// pre-WB linear Rec.2020 crop using perceptual OkLab measured in the clean dilation band between
/// `orig_mask` and `model_mask`.
///
/// Unlike hard 1-px log-space boundary pinning, this uses a robust median baseline plus an
/// edge-rejected, widely blurred local residual so textured boundaries stay crisp and halo-free.
pub fn harmonize_ai_patch(
    original: &Rgb32f,
    decoded: &Rgb32f,
    orig_mask: &[f32],
    model_mask: &[f32],
    valid_size: (usize, usize),
    xfer: &CropTransfer,
) -> Rgb32f {
    let (w, h) = (decoded.width, decoded.height);
    let n = w.saturating_mul(h);
    if n == 0 || original.width != w || original.height != h || orig_mask.len() != n || model_mask.len() != n {
        return decoded.clone();
    }
    let valid_w = valid_size.0.min(w);
    let valid_h = valid_size.1.min(h);
    let orig_hole: Vec<bool> = orig_mask.iter().map(|&m| m >= 0.5).collect();
    let model_hole: Vec<bool> = model_mask.iter().map(|&m| m >= 0.5).collect();
    if !model_hole.iter().any(|&b| b) {
        return decoded.clone();
    }

    // Prefer the clean dilation ring (`!inner_guard && model_hole`) where `original` holds untouched
    // background pixels and `decoded` went through both 4-step FP8 diffusion and VAE decode.
    let inner_guard = dilate_bool_box(&orig_hole, w, h, 2);
    let mut ring = vec![false; n];
    let mut ring_count = 0usize;
    for y in 0..valid_h {
        let row = y * w;
        for x in 0..valid_w {
            let i = row + x;
            if !inner_guard[i] && model_hole[i] {
                ring[i] = true;
                ring_count += 1;
            }
        }
    }
    if ring_count < 64 {
        ring.fill(false);
        ring_count = 0;
        for y in 0..valid_h {
            let row = y * w;
            for x in 0..valid_w {
                let i = row + x;
                if !orig_hole[i] && model_hole[i] {
                    ring[i] = true;
                    ring_count += 1;
                }
            }
        }
    }
    if ring_count < 32 {
        ring.fill(false);
        ring_count = 0;
        for y in 0..valid_h {
            let row = y * w;
            for x in 0..valid_w {
                let i = row + x;
                if !orig_hole[i] {
                    ring[i] = true;
                    ring_count += 1;
                }
            }
        }
    }
    if ring_count < 16 {
        return decoded.clone();
    }

    let dec_lab: Vec<[f32; 3]> = decoded.data.iter().map(|&p| oklab_from_2020(xfer.to_working(p))).collect();
    // Flat-top 4th-power outlier weight on absolute perceptual difference: preserves real color
    // drift up to ~0.06 OkLab symmetrically (including bimodal sky/ground horizons) while strongly
    // rejecting structural edge/branch mismatches (err > 0.15 -> weight < 0.08).
    const OUTLIER_SCALE: f32 = 0.085;
    let inv_scale_sq = 1.0 / (OUTLIER_SCALE * OUTLIER_SCALE);
    let mut ring_diffs = vec![[0.0f32; 3]; n];
    let mut wt_data = vec![0.0f32; n];
    let mut base_sum = [0.0f64; 3];
    let mut wt_sum = 0.0f64;
    for i in 0..n {
        if !ring[i] {
            continue;
        }
        let ol = oklab_from_2020(xfer.to_working(original.data[i]));
        let dl = dec_lab[i];
        let d = [ol[0] - dl[0], ol[1] - dl[1], ol[2] - dl[2]];
        if !d.iter().all(|v| v.is_finite()) {
            ring[i] = false;
            continue;
        }
        let err_sq = d[0] * d[0] + 4.0 * (d[1] * d[1] + d[2] * d[2]);
        let ratio_sq = err_sq * inv_scale_sq;
        let wt = 1.0 / (1.0 + ratio_sq * ratio_sq);
        ring_diffs[i] = d;
        wt_data[i] = wt;
        for c in 0..3 {
            base_sum[c] += f64::from(d[c]) * f64::from(wt);
        }
        wt_sum += f64::from(wt);
    }
    if wt_sum < 1.0 {
        return decoded.clone();
    }
    let base = [
        ((base_sum[0] / wt_sum) as f32).clamp(-HARMONIZE_MAX_DL, HARMONIZE_MAX_DL),
        ((base_sum[1] / wt_sum) as f32).clamp(-HARMONIZE_MAX_DAB, HARMONIZE_MAX_DAB),
        ((base_sum[2] / wt_sum) as f32).clamp(-HARMONIZE_MAX_DAB, HARMONIZE_MAX_DAB),
    ];

    let mut res_data = vec![[0.0f32; 3]; n];
    for i in 0..n {
        if !ring[i] {
            continue;
        }
        let wt = wt_data[i];
        res_data[i] = [(ring_diffs[i][0] - base[0]) * wt, (ring_diffs[i][1] - base[1]) * wt, (ring_diffs[i][2] - base[2]) * wt];
    }

    let span = bool_bbox_span(&orig_hole, w, h).max(bool_bbox_span(&model_hole, w, h)).max(16);
    let sigma = (span as f32 * 0.14).clamp(10.0, 36.0);
    let res_blur = gaussian(&Rgb32f { width: w, height: h, data: res_data }, sigma);
    let wt_blur = gaussian(&Plane { width: w, height: h, data: wt_data }, sigma);
    let soft_mask = gaussian(&Plane { width: w, height: h, data: model_hole.iter().map(|&b| if b { 1.0 } else { 0.0 }).collect() }, 4.0);

    const PRIOR_WT: f32 = 0.02;
    let floor = if xfer.has_negatives { -0.5 } else { 0.0 };
    let mut out = decoded.data.clone();
    for i in 0..n {
        let k = if model_hole[i] { 1.0 } else { soft_mask.data[i].clamp(0.0, 1.0) };
        if k <= 1e-4 {
            continue;
        }
        let denom = wt_blur.data[i].max(0.0) + PRIOR_WT;
        let rb = res_blur.data[i];
        let dl = (base[0] + rb[0] / denom).clamp(-HARMONIZE_MAX_DL, HARMONIZE_MAX_DL);
        let da = (base[1] + rb[1] / denom).clamp(-HARMONIZE_MAX_DAB, HARMONIZE_MAX_DAB);
        let db = (base[2] + rb[2] / denom).clamp(-HARMONIZE_MAX_DAB, HARMONIZE_MAX_DAB);

        let lab = dec_lab[i];
        let l_raw = lab[0] + dl * k;
        let l_new = if xfer.has_negatives { l_raw } else { l_raw.max(0.0) };
        let chroma_guard = (l_new.max(0.0) / 0.05).clamp(0.0, 1.0);
        let lab_fixed = [l_new, lab[1] + da * k * chroma_guard, lab[2] + db * k * chroma_guard];
        let rec = xfer.from_working(oklab_to_2020(lab_fixed));
        if rec.iter().all(|v| v.is_finite()) {
            out[i] = [rec[0].max(floor), rec[1].max(floor), rec[2].max(floor)];
        }
    }
    Rgb32f { width: w, height: h, data: out }
}

fn bool_bbox_span(mask: &[bool], w: usize, h: usize) -> usize {
    let (mut x0, mut y0, mut x1, mut y1) = (w, h, 0usize, 0usize);
    for y in 0..h {
        let row = y * w;
        for x in 0..w {
            if mask[row + x] {
                x0 = x0.min(x);
                y0 = y0.min(y);
                x1 = x1.max(x);
                y1 = y1.max(y);
            }
        }
    }
    if x0 > x1 || y0 > y1 { 0 } else { (x1 - x0 + 1).max(y1 - y0 + 1) }
}

fn dilate_bool_box(mask: &[bool], w: usize, h: usize, r: usize) -> Vec<bool> {
    if r == 0 || w == 0 || h == 0 {
        return mask.to_vec();
    }
    let mut tmp = vec![false; w * h];
    for y in 0..h {
        let row = y * w;
        for x in 0..w {
            let a = x.saturating_sub(r);
            let b = (x + r + 1).min(w);
            tmp[row + x] = mask[row + a..row + b].iter().any(|&v| v);
        }
    }
    let mut out = vec![false; w * h];
    for y in 0..h {
        let a = y.saturating_sub(r);
        let b = (y + r + 1).min(h);
        for x in 0..w {
            let mut hit = false;
            for yy in a..b {
                if tmp[yy * w + x] {
                    hit = true;
                    break;
                }
            }
            out[y * w + x] = hit;
        }
    }
    out
}

/// Normalized bounding box `[x0, y0, x1, y1]` of an AI Remove spot in transformed photo space.
pub fn spot_norm_bounds(spot: &Spot) -> Option<[f64; 4]> {
    if let Some(seg) = &spot.mask {
        let bounds = seg.bounds()?;
        let logits = seg.logits()?;
        let side = seg.side as usize;
        let (mut x0, mut y0, mut x1, mut y1) = (side, side, 0usize, 0usize);
        for y in 0..side {
            for x in 0..side {
                if logits[y * side + x] > 0.0 {
                    x0 = x0.min(x);
                    y0 = y0.min(y);
                    x1 = x1.max(x);
                    y1 = y1.max(y);
                }
            }
        }
        if x0 > x1 || y0 > y1 {
            return None;
        }
        let bw = bounds[2] - bounds[0];
        let bh = bounds[3] - bounds[1];
        let nx0 = (bounds[0] + (x0 as f64 / side as f64) * bw).clamp(0.0, 1.0);
        let ny0 = (bounds[1] + (y0 as f64 / side as f64) * bh).clamp(0.0, 1.0);
        let nx1 = (bounds[0] + ((x1 + 1) as f64 / side as f64) * bw).clamp(0.0, 1.0);
        let ny1 = (bounds[1] + ((y1 + 1) as f64 / side as f64) * bh).clamp(0.0, 1.0);
        return (nx1 > nx0 && ny1 > ny0).then_some([nx0, ny0, nx1, ny1]);
    }
    if spot.points.is_empty() {
        return None;
    }
    let r = if spot.size.is_nan() { 0.01 } else { spot.size.clamp(1e-4, 2.0) };
    let (mut x0, mut y0, mut x1, mut y1) = (f64::MAX, f64::MAX, f64::MIN, f64::MIN);
    for p in &spot.points {
        x0 = x0.min(p.x - r);
        y0 = y0.min(p.y - r);
        x1 = x1.max(p.x + r);
        y1 = y1.max(p.y + r);
    }
    let (x0, y0, x1, y1) = (x0.clamp(0.0, 1.0), y0.clamp(0.0, 1.0), x1.clamp(0.0, 1.0), y1.clamp(0.0, 1.0));
    (x1 > x0 && y1 > y0).then_some([x0, y0, x1, y1])
}

/// Solid (100% replaced) and outer-feather pixel radii of a brushed AI Remove spot.
///
/// The Remove brush draws its bright solid outline at `solid = r * (1 + 0.3 * f)`. Making the
/// entire painted `<= solid` area 100% replaced and feathering strictly *outside* `solid` across a
/// resolution-scaled ramp (matching FLUX.2-klein's 16 px latent grid) prevents both original-pixel
/// leaks along the painted edge and sharp cutout seams even at low Feather values.
fn ai_brush_radii(spot: &Spot, ppl: f64) -> (f32, f32) {
    let r = super::radius_px(spot.size, ppl) as f32;
    let f = (spot.feather / 100.0).clamp(0.0, 1.0) as f32;
    let solid = r * (1.0 + 0.3 * f);
    let base_feather = (ppl as f32 * 0.008).clamp(3.0, 24.0);
    let feather_pad = (r * 0.35 * f).max(base_feather * (0.5 + 0.5 * f));
    (solid, solid + feather_pad)
}

/// Exact distance from `(px, py)` to the continuous polyline `pts` (capsules between consecutive
/// stroke points, eliminating dab-to-dab scalloping along fast dragged brush trajectories).
fn segment_distance(pts: &[(f32, f32)], px: f32, py: f32) -> f32 {
    if pts.is_empty() {
        return f32::MAX;
    }
    if pts.len() == 1 {
        let (dx, dy) = (px - pts[0].0, py - pts[0].1);
        return (dx * dx + dy * dy).sqrt();
    }
    let mut best_sq = f32::MAX;
    for w in pts.windows(2) {
        let (ax, ay) = w[0];
        let (bx, by) = w[1];
        let (abx, aby) = (bx - ax, by - ay);
        let len_sq = abx * abx + aby * aby;
        let t = if len_sq > 1e-8 { (((px - ax) * abx + (py - ay) * aby) / len_sq).clamp(0.0, 1.0) } else { 0.0 };
        let (cx, cy) = (ax + abx * t, ay + aby * t);
        let (dx, dy) = (px - cx, py - cy);
        best_sq = best_sq.min(dx * dx + dy * dy);
    }
    best_sq.sqrt()
}

/// Output-pixel bounding box `[x0, y0, x1, y1)` of an AI Remove spot (brush or `SegMask`).
pub fn ai_spot_box(spot: &Spot, frame: &Frame, w: usize, h: usize, ppl: f64) -> Option<[usize; 4]> {
    if spot.mask.is_some() {
        let nb = spot_norm_bounds(spot)?;
        let to_out = frame.norm_to_out(w, h);
        let corners = [
            to_out.apply(Point::new(nb[0], nb[1])),
            to_out.apply(Point::new(nb[2], nb[1])),
            to_out.apply(Point::new(nb[0], nb[3])),
            to_out.apply(Point::new(nb[2], nb[3])),
        ];
        let mut x0 = f64::MAX;
        let mut y0 = f64::MAX;
        let mut x1 = f64::MIN;
        let mut y1 = f64::MIN;
        for c in corners {
            x0 = x0.min(c.x);
            y0 = y0.min(c.y);
            x1 = x1.max(c.x);
            y1 = y1.max(c.y);
        }
        // Account for 1-cell SAM 3 grid dilation + soft outer feathering
        let cell_px = spot
            .mask
            .as_ref()
            .and_then(|seg| {
                let b = seg.bounds()?;
                let s = f64::from(seg.side.max(1));
                let dx = (b[2] - b[0]) / s * w as f64;
                let dy = (b[3] - b[1]) / s * h as f64;
                Some(dx.max(dy) * 2.0)
            })
            .unwrap_or(0.0);
        let pad = (ppl / 128.0).clamp(6.0, 32.0).max(cell_px + 4.0);
        let bx0 = (x0 - pad).floor().max(0.0) as usize;
        let by0 = (y0 - pad).floor().max(0.0) as usize;
        let bx1 = ((x1 + pad).ceil().max(0.0) as usize).min(w);
        let by1 = ((y1 + pad).ceil().max(0.0) as usize).min(h);
        return (bx1 > bx0 && by1 > by0).then_some([bx0, by0, bx1, by1]);
    }
    if spot.points.is_empty() {
        return None;
    }
    let to_out = frame.norm_to_out(w, h);
    let (_, outer) = ai_brush_radii(spot, ppl);
    let pad = outer as f64 + 4.0;
    let (mut x0, mut y0, mut x1, mut y1) = (f64::MAX, f64::MAX, f64::MIN, f64::MIN);
    for p in &spot.points {
        let q = to_out.apply(*p);
        x0 = x0.min(q.x - pad);
        y0 = y0.min(q.y - pad);
        x1 = x1.max(q.x + pad);
        y1 = y1.max(q.y + pad);
    }
    let bx0 = x0.floor().max(0.0) as usize;
    let by0 = y0.floor().max(0.0) as usize;
    let bx1 = (x1.ceil().max(0.0) as usize).min(w);
    let by1 = (y1.ceil().max(0.0) as usize).min(h);
    (bx1 > bx0 && by1 > by0).then_some([bx0, by0, bx1, by1])
}

/// Expand `SegMask` logits outward by 1 grid cell (3×3 max filter) so coarse 256×256 SAM 3
/// quantization halos at object boundaries are fully covered in both inference and compositing.
fn dilate_seg_logits(logits: &[f32], side: usize) -> Vec<f32> {
    if side == 0 || logits.len() < side * side {
        return logits.to_vec();
    }
    let mut tmp = vec![f32::NEG_INFINITY; side * side];
    for y in 0..side {
        let row = y * side;
        for x in 0..side {
            let mut m = logits[row + x];
            if x > 0 {
                m = m.max(logits[row + x - 1]);
            }
            if x + 1 < side {
                m = m.max(logits[row + x + 1]);
            }
            tmp[row + x] = m;
        }
    }
    let mut out = vec![f32::NEG_INFINITY; side * side];
    for y in 0..side {
        for x in 0..side {
            let mut m = tmp[y * side + x];
            if y > 0 {
                m = m.max(tmp[(y - 1) * side + x]);
            }
            if y + 1 < side {
                m = m.max(tmp[(y + 1) * side + x]);
            }
            out[y * side + x] = m;
        }
    }
    out
}

/// Evaluate `SegMask` probability `[0, 1]` at normalized point `(nx, ny)` via bilinear logit sampling.
fn sample_seg_mask(seg: &SegMask, logits: &[f32], bounds: [f64; 4], nx: f64, ny: f64, sharp: f32) -> f32 {
    if nx < bounds[0] || nx > bounds[2] || ny < bounds[1] || ny > bounds[3] {
        return 0.0;
    }
    let side = seg.side as usize;
    let u = ((nx - bounds[0]) / (bounds[2] - bounds[0]).max(1e-9)) * side as f64 - 0.5;
    let v = ((ny - bounds[1]) / (bounds[3] - bounds[1]).max(1e-9)) * side as f64 - 0.5;
    let x0 = u.floor().clamp(0.0, (side - 1) as f64) as usize;
    let y0 = v.floor().clamp(0.0, (side - 1) as f64) as usize;
    let x1 = (x0 + 1).min(side - 1);
    let y1 = (y0 + 1).min(side - 1);
    let fx = (u - x0 as f64).clamp(0.0, 1.0) as f32;
    let fy = (v - y0 as f64).clamp(0.0, 1.0) as f32;
    let l00 = logits[y0 * side + x0];
    let l10 = logits[y0 * side + x1];
    let l01 = logits[y1 * side + x0];
    let l11 = logits[y1 * side + x1];
    let l = (l00 + (l10 - l00) * fx) * (1.0 - fy) + (l01 + (l11 - l01) * fx) * fy;
    1.0 / (1.0 + (-l * sharp).exp())
}

/// Rasterize an AI Remove spot's coverage mask `[0, 1]` over pixel rectangle `crop_box = [x0, y0, x1, y1)`.
/// Used during inference to produce the binary hole mask for the AI inpainting model.
pub fn rasterize_spot_mask(spot: &Spot, frame: &Frame, full_w: usize, full_h: usize, ppl: f64, crop_box: [usize; 4]) -> Vec<f32> {
    let cw = crop_box[2].saturating_sub(crop_box[0]);
    let ch = crop_box[3].saturating_sub(crop_box[1]);
    let mut out = vec![0.0f32; cw * ch];
    if cw == 0 || ch == 0 {
        return out;
    }
    if let Some(seg) = &spot.mask {
        let Some(bounds) = seg.bounds() else { return out };
        let Some(raw_logits) = seg.logits() else { return out };
        let logits = dilate_seg_logits(&raw_logits, seg.side as usize);
        let to_norm = frame.out_to_norm(full_w, full_h);
        for y in 0..ch {
            for x in 0..cw {
                let p = to_norm.apply(Point::new((crop_box[0] + x) as f64 + 0.5, (crop_box[1] + y) as f64 + 0.5));
                out[y * cw + x] = sample_seg_mask(seg, &logits, bounds, p.x, p.y, 2.0);
            }
        }
        return out;
    }
    let to_out = frame.norm_to_out(full_w, full_h);
    let (_, outer) = ai_brush_radii(spot, ppl);
    let pts: Vec<(f32, f32)> = spot
        .points
        .iter()
        .map(|p| {
            let q = to_out.apply(*p);
            (q.x as f32, q.y as f32)
        })
        .collect();
    if pts.is_empty() {
        return out;
    }
    for y in 0..ch {
        for x in 0..cw {
            let (px, py) = ((crop_box[0] + x) as f32 + 0.5, (crop_box[1] + y) as f32 + 0.5);
            let d = segment_distance(&pts, px, py);
            if d <= outer {
                out[y * cw + x] = 1.0;
            }
        }
    }
    out
}

/// Geometry and transform context for compositing a cached AI removal patch onto a render buffer.
pub struct AiCompositeCtx<'a> {
    pub origin: (usize, usize),
    pub full_w: usize,
    pub full_h: usize,
    pub frame: &'a Frame,
    pub ppl: f64,
    pub wb: Option<[[f32; 3]; 3]>,
    /// Keep signed shadow samples until colour noise reduction clamps them (process V19).
    pub signed: bool,
}

#[inline]
fn blend_patch_pixel(img: &mut Rgb32f, (px, py): (usize, usize), np: Point, a: f32, patch: &AiPatch, ctx: &AiCompositeCtx<'_>) {
    let mut v = patch.sample_norm(np.x, np.y);
    if let Some(m) = ctx.wb.as_ref() {
        v = mul3(m, v);
    }
    let t = img.get(px, py);
    let o = [t[0] + (v[0] - t[0]) * a, t[1] + (v[1] - t[1]) * a, t[2] + (v[2] - t[2]) * a];
    // (signed: the render clamps after colour noise reduction)
    img.set(px, py, if ctx.signed { o } else { o.map(|c| c.max(0.0)) });
}

/// Composite a cached pre-WB linear Rec.2020 `patch` for one `SpotMode::AiRemove` spot onto `img`
/// (whose pixel `(0, 0)` corresponds to output pixel `ctx.origin` in a `full_w × full_h` render).
pub fn apply_ai_spot(img: &mut Rgb32f, ctx: &AiCompositeCtx<'_>, spot: &Spot, patch: &AiPatch) {
    let opacity = (spot.opacity / 100.0).clamp(0.0, 1.0) as f32;
    if opacity <= 0.0 {
        return;
    }
    let Some(box_r) = ai_spot_box(spot, ctx.frame, ctx.full_w, ctx.full_h, ctx.ppl) else { return };
    let (ox, oy) = ctx.origin;
    let x0 = box_r[0].max(ox);
    let y0 = box_r[1].max(oy);
    let x1 = box_r[2].min(ox + img.width);
    let y1 = box_r[3].min(oy + img.height);
    if x1 <= x0 || y1 <= y0 {
        return;
    }
    let to_norm = ctx.frame.out_to_norm(ctx.full_w, ctx.full_h);
    let feather = (spot.feather / 100.0).clamp(0.0, 1.0) as f32;

    if let Some(seg) = &spot.mask {
        let Some(bounds) = seg.bounds() else { return };
        let Some(raw_logits) = seg.logits() else { return };
        let logits = dilate_seg_logits(&raw_logits, seg.side as usize);
        // Higher feather softens the sigmoid transition around the expanded mask edge.
        let sharp = 2.5 - 1.5 * feather;
        for y in y0..y1 {
            for x in x0..x1 {
                let np = to_norm.apply(Point::new(x as f64 + 0.5, y as f64 + 0.5));
                let a = sample_seg_mask(seg, &logits, bounds, np.x, np.y, sharp) * opacity;
                if a <= 1e-4 {
                    continue;
                }
                blend_patch_pixel(img, (x - ox, y - oy), np, a, patch, ctx);
            }
        }
        return;
    }

    let to_out = ctx.frame.norm_to_out(ctx.full_w, ctx.full_h);
    let (solid, outer) = ai_brush_radii(spot, ctx.ppl);
    let pts: Vec<(f32, f32)> = spot
        .points
        .iter()
        .map(|p| {
            let q = to_out.apply(*p);
            (q.x as f32, q.y as f32)
        })
        .collect();
    if pts.is_empty() {
        return;
    }
    for y in y0..y1 {
        for x in x0..x1 {
            let d = segment_distance(&pts, x as f32 + 0.5, y as f32 + 0.5);
            let a = if d <= solid {
                opacity
            } else if outer > solid {
                (1.0 - super::smooth(solid, outer, d)) * opacity
            } else {
                0.0
            };
            if a <= 1e-4 {
                continue;
            }
            let np = to_norm.apply(Point::new(x as f64 + 0.5, y as f64 + 0.5));
            blend_patch_pixel(img, (x - ox, y - oy), np, a, patch, ctx);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::{AiCompositeCtx, AiPatch, CropTransfer, apply_ai_spot};
    use crate::geometry::Frame;
    use lightcraft_develop::{DevelopSettings, SegMask, Spot, SpotMode};
    use lightcraft_geom::Point;
    use lightcraft_raster::Rgb32f;

    #[test]
    fn hdr_crop_transfer_roundtrips_sdr_and_hdr_highlights() {
        let w = 32;
        let h = 32;
        let crop = Rgb32f::from_fn(w, h, |x, y| {
            if x > 24 && y > 24 {
                // HDR specular highlight well above 1.0
                [4.5, 3.2, 2.8]
            } else {
                // In-sRGB-gamut Rec.2020 gradient spanning shadows through midtones
                let base = 0.08 + (x + y) as f32 / 96.0;
                [base + 0.02, base, (base - 0.015).max(0.02)]
            }
        });
        let mask = vec![0.0f32; w * h];
        let xfer = CropTransfer::measure(&crop, &mask);
        assert!(xfer.shoulder.is_some(), "HDR crop should engage smooth shoulder");
        let encoded = xfer.encode_chw(&crop);
        assert!(encoded.iter().all(|v| *v >= 0.0 && *v <= 1.0 && v.is_finite()));
        let decoded = xfer.decode_chw(&encoded, w, h);
        for (a, b) in crop.data.iter().zip(&decoded.data) {
            for c in 0..3 {
                assert!((a[c] - b[c]).abs() < 1e-3, "HDR roundtrip mismatch: {a:?} vs {b:?}");
            }
        }
        // Wide-gamut out-of-sRGB Rec.2020 colors stay bounded and finite.
        let wide = Rgb32f::filled(4, 4, [0.01, 0.85, 0.90]);
        let wide_dec = xfer.decode_chw(&xfer.encode_chw(&wide), 4, 4);
        assert!(wide_dec.data.iter().all(|p| p.iter().all(|v| v.is_finite() && *v >= 0.0)));
    }

    #[test]
    fn apply_ai_spot_composites_brush_and_segmask_with_wb() {
        let (w, h) = (64, 64);
        let mut img = Rgb32f::from_fn(w, h, |_, _| [0.1, 0.1, 0.1]);
        let frame = Frame::new(w, h, &DevelopSettings::default(), true);
        let patch = AiPatch { rect: [0.0, 0.0, 1.0, 1.0], width: 16, height: 16, data: vec![[0.5, 0.4, 0.3]; 16 * 16] };
        let seg = SegMask::from_logits(16, &vec![4.0; 16 * 16]);
        let spot = Spot {
            mode: SpotMode::AiRemove,
            points: vec![Point::new(0.5, 0.5)],
            size: 0.1,
            feather: 0.0,
            opacity: 100.0,
            source_offset: None,
            mask: Some(seg),
        };
        let wb = [[1.2, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 0.8]];
        let ctx = AiCompositeCtx { origin: (0, 0), full_w: w, full_h: h, frame: &frame, ppl: frame.px_per_long(w), wb: Some(wb), signed: false };
        apply_ai_spot(&mut img, &ctx, &spot, &patch);
        let p = img.get(32, 32);
        assert!((p[0] - 0.6).abs() < 0.02 && (p[1] - 0.4).abs() < 0.02 && (p[2] - 0.24).abs() < 0.02, "{p:?}");
    }

    #[test]
    fn brush_ai_spot_replaces_fully_inside_radius_and_feathers_outside() {
        let (w, h) = (128, 128);
        let sky = [0.1, 0.3, 0.7];
        let sign = [0.9, 0.8, 0.01];
        let frame = Frame::new(w, h, &DevelopSettings::default(), true);
        let ppl = frame.px_per_long(w);
        let patch = AiPatch { rect: [0.0, 0.0, 1.0, 1.0], width: 16, height: 16, data: vec![sky; 16 * 16] };

        for feather in [50.0, 100.0] {
            let mut img = Rgb32f::filled(w, h, sign);
            let spot = Spot {
                mode: SpotMode::AiRemove,
                points: vec![Point::new(0.5, 0.5)],
                size: 0.2, // r = 25.6 px
                feather,
                opacity: 100.0,
                source_offset: None,
                mask: None,
            };
            let ctx = AiCompositeCtx { origin: (0, 0), full_w: w, full_h: h, frame: &frame, ppl, wb: None, signed: false };
            apply_ai_spot(&mut img, &ctx, &spot, &patch);

            // Everywhere inside the solid brush outline (`r * (1 + 0.3*f)`) must be 100% replaced
            // with zero original-pixel leak along the painted edge.
            let (solid, outer) = super::ai_brush_radii(&spot, ppl);
            let inside_solid = img.get(64 + (solid.floor() as usize).saturating_sub(1), 64);
            for c in 0..3 {
                assert!((inside_solid[c] - sky[c]).abs() < 1e-3, "feather={feather} leaked original inside solid edge: {inside_solid:?}");
            }
            // Mid-feather band strictly outside `solid` (`(solid + outer) / 2`) blends smoothly.
            let mid_x = 64 + ((solid + outer) * 0.5).round() as usize;
            let mid_band = img.get(mid_x, 64);
            assert!(mid_band[0] > sky[0] + 0.05 && mid_band[0] < sign[0] - 0.05, "feather={feather} did not feather outside solid: {mid_band:?}");
            // Far outside outer radius must remain untouched.
            assert_eq!(img.get(64 + (outer.ceil() as usize) + 6, 64), sign);

            // Rasterized inference mask covers out to `outer` so the model never sees unmasked object pixels there.
            let mask = super::rasterize_spot_mask(&spot, &frame, w, h, ppl, [0, 0, w, h]);
            assert_eq!(mask[64 * w + mid_x], 1.0);
            assert_eq!(mask[64 * w + (64 + (outer.ceil() as usize) + 6)], 0.0);
        }
    }

    #[test]
    fn dragged_brush_trajectory_has_zero_scallop_leak_between_points() {
        let (w, h) = (128, 128);
        let sky = [0.1, 0.3, 0.7];
        let sign = [0.9, 0.8, 0.01];
        let mut img = Rgb32f::filled(w, h, sign);
        let frame = Frame::new(w, h, &DevelopSettings::default(), true);
        let ppl = frame.px_per_long(w);
        let patch = AiPatch { rect: [0.0, 0.0, 1.0, 1.0], width: 16, height: 16, data: vec![sky; 16 * 16] };
        // Two stroke points spaced 32 px apart with r = 12.8 px: point-only distance would pinch inward
        // at the midpoint (x = 64, y = 64 + 12) and leak original pixels along the trajectory edge.
        let spot = Spot {
            mode: SpotMode::AiRemove,
            points: vec![Point::new(0.375, 0.5), Point::new(0.625, 0.5)],
            size: 0.1, // r = 12.8 px, solid = 14.72 px at feather=50
            feather: 50.0,
            opacity: 100.0,
            source_offset: None,
            mask: None,
        };
        let ctx = AiCompositeCtx { origin: (0, 0), full_w: w, full_h: h, frame: &frame, ppl, wb: None, signed: false };
        apply_ai_spot(&mut img, &ctx, &spot, &patch);
        let edge_mid = img.get(64, 64 + 13);
        for c in 0..3 {
            assert!((edge_mid[c] - sky[c]).abs() < 1e-3, "dragged trajectory scalloped/leaked at midpoint edge: {edge_mid:?}");
        }
        let mask = super::rasterize_spot_mask(&spot, &frame, w, h, ppl, [0, 0, w, h]);
        assert_eq!(mask[(64 + 13) * w + 64], 1.0);
    }

    #[test]
    fn inpaint_tap_stays_unflipped_when_crop_flip_is_enabled() {
        let mut src = Rgb32f::filled(64, 64, [0.1, 0.2, 0.3]);
        for y in 24..40 {
            for x in 4..20 {
                src.set(x, y, [0.9, 0.8, 0.1]);
            }
        }
        let mut ds = DevelopSettings::default();
        ds.crop.flip_h = true;
        ds.crop.flip_v = true;
        let (tap, _, _) = crate::inpaint_tap(&src, &crate::SourceInfo::default(), &ds, &crate::RenderRequest::fit(64, 64));
        assert!(tap.get(12, 32)[0] > 0.7, "inpaint_tap must stay in canonical unflipped coordinates");
        assert!(tap.get(52, 32)[0] < 0.3, "marker must not move to the flipped side in inpaint_tap");
    }

    #[test]
    fn segmask_ai_spot_dilates_one_cell_to_swallow_tight_edge_halos() {
        let (w, h) = (256, 256);
        let sky = [0.1, 0.3, 0.7];
        let sign = [0.9, 0.8, 0.01];
        let mut img = Rgb32f::filled(w, h, sky);
        // Sign covers 98..158 (half a cell wider on every side than the tight 25..39 mask cells)
        for y in 98..158 {
            for x in 98..158 {
                img.set(x, y, sign);
            }
        }
        // Tight 64x64 SegMask (1 grid cell = 4 px): cells 25..39 cover centers 102..154 px
        let mut logits = vec![-6.0f32; 64 * 64];
        for gy in 25..39 {
            for gx in 25..39 {
                logits[gy * 64 + gx] = 6.0;
            }
        }
        let spot = Spot {
            mode: SpotMode::AiRemove,
            points: vec![Point::new(0.5, 0.5)],
            size: 0.05,
            feather: 25.0,
            opacity: 100.0,
            source_offset: None,
            mask: Some(SegMask::from_logits(64, &logits)),
        };
        let frame = Frame::new(w, h, &DevelopSettings::default(), true);
        let ppl = frame.px_per_long(w);
        let patch = AiPatch { rect: [0.0, 0.0, 1.0, 1.0], width: 16, height: 16, data: vec![sky; 16 * 16] };
        let ctx = AiCompositeCtx { origin: (0, 0), full_w: w, full_h: h, frame: &frame, ppl, wb: None, signed: false };
        apply_ai_spot(&mut img, &ctx, &spot, &patch);
        // Every sign pixel (including the outer ring missed by the un-dilated grid) must be replaced.
        for y in 98..158 {
            for x in 98..158 {
                let px = img.get(x, y);
                for c in 0..3 {
                    assert!((px[c] - sky[c]).abs() < 0.02, "tight SegMask left sign halo at ({x}, {y}): {px:?}");
                }
            }
        }
    }

    #[test]
    fn evaluate_mask_canonical_preserves_unflipped_coords_and_luminance_range() {
        // Non-square 128x64 image: bright band on the canonical left (x < 32), dark elsewhere.
        let (w, h) = (128, 64);
        let mut src = Rgb32f::filled(w, h, [0.02, 0.02, 0.02]);
        for y in 0..h {
            for x in 0..32 {
                src.set(x, y, [0.85, 0.85, 0.85]);
            }
        }
        let mut ds = DevelopSettings::default();
        ds.crop.flip_h = true;
        ds.crop.flip_v = true;
        let mask = lightcraft_develop::Mask {
            id: 1,
            name: "Bright".into(),
            components: vec![lightcraft_develop::MaskComponent {
                name: None,
                shape: lightcraft_develop::MaskShape::LuminanceRange { lo: 0.5, hi: 1.0, lo_feather: 0.05, hi_feather: 0.05 },
                op: lightcraft_develop::MaskOp::Add,
                invert: false,
            }],
            ..Default::default()
        };
        let alpha = crate::evaluate_mask_canonical(&src, &crate::SourceInfo::default(), &ds, &mask, 128);
        assert_eq!((alpha.width, alpha.height), (128, 64), "canonical evaluation must keep photo aspect ratio");
        assert!(alpha.get(16, 32) > 0.8, "bright left band must stay selected on the canonical left even when flipped");
        assert!(alpha.get(112, 32) < 0.2, "dark right side must stay unselected when flipped");
    }

    #[test]
    fn inpaint_tap_converts_negative_to_positive_before_inpainting() {
        // Dense scan value (dark negative -> bright positive) vs light scan value (clear film base -> dark positive).
        let dark_scan = [0.05f32, 0.04, 0.03];
        let clear_scan = [0.65f32, 0.45, 0.30];
        let src = Rgb32f::from_fn(64, 64, |x, _| if x < 32 { dark_scan } else { clear_scan });
        let mut ds = DevelopSettings::default();
        ds.negative.enabled = true;
        let (tap, _, _) = crate::inpaint_tap(&src, &crate::SourceInfo::default(), &ds, &crate::RenderRequest::fit(64, 64));
        // As a positive, the denser half of the negative must render brighter than the clearer half.
        assert!(tap.get(16, 32)[0] > tap.get(48, 32)[0], "inpaint_tap must invert a negative scan to a positive");
    }

    #[test]
    fn apply_ai_spot_preserves_signed_negative_feather_samples_when_signed() {
        let (w, h) = (64, 64);
        let noisy_shadow = [-0.02f32, -0.015, -0.01];
        let mut img_signed = Rgb32f::filled(w, h, noisy_shadow);
        let mut img_clamped = img_signed.clone();
        let frame = Frame::new(w, h, &DevelopSettings::default(), true);
        let ppl = frame.px_per_long(w);
        let patch = AiPatch { rect: [0.0, 0.0, 1.0, 1.0], width: 16, height: 16, data: vec![[0.002; 3]; 16 * 16] };
        let spot = Spot {
            mode: SpotMode::AiRemove,
            points: vec![Point::new(0.5, 0.5)],
            size: 0.15,
            feather: 80.0,
            opacity: 100.0,
            source_offset: None,
            mask: None,
        };
        let (solid, outer) = super::ai_brush_radii(&spot, ppl);
        let mid_x = 32 + ((solid + outer) * 0.5).round() as usize;
        apply_ai_spot(
            &mut img_signed,
            &AiCompositeCtx { origin: (0, 0), full_w: w, full_h: h, frame: &frame, ppl, wb: None, signed: true },
            &spot,
            &patch,
        );
        apply_ai_spot(
            &mut img_clamped,
            &AiCompositeCtx { origin: (0, 0), full_w: w, full_h: h, frame: &frame, ppl, wb: None, signed: false },
            &spot,
            &patch,
        );
        assert!(img_signed.get(mid_x, 32)[0] < 0.0, "signed V19 compositing must preserve negative shadow noise in the feather band");
        assert!(img_clamped.get(mid_x, 32)[0] >= 0.0, "clamped compositing must keep non-negative samples");
    }

    #[test]
    fn crop_transfer_roundtrips_wide_gamut_hdr_and_working_wb_exposure() {
        let (w, h) = (32, 32);
        let wide_green = [0.01f32, 0.72, 0.08];
        let hdr_warm = [4.5f32, 2.2, 1.1];
        let crop = Rgb32f::from_fn(w, h, |x, y| {
            if x >= 26 && y >= 26 {
                hdr_warm
            } else if x < 16 {
                wide_green
            } else {
                // Dark underexposed RAW midtone with warm tungsten cast
                [0.08, 0.04, 0.015]
            }
        });
        let mask = vec![0.0f32; w * h];
        let wb = [[0.65, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 2.1]];
        let xfer = CropTransfer::measure_with_view(&crop, &mask, Some(wb), 1.5);
        assert!(xfer.gamut_scale < 1.0, "wide-gamut Rec.2020 colors should engage invertible gamut fit");
        assert!(xfer.shoulder.is_some(), "HDR highlight should engage ratio-preserving shoulder");

        let enc = xfer.encode_chw(&crop);
        assert!(enc.iter().all(|v| v.is_finite() && (0.0..=1.0).contains(v)));
        let dec = xfer.decode_chw(&enc, w, h);

        // Wide-gamut color, dark RAW color, and HDR highlight all roundtrip cleanly without clipping or hue drift.
        for &(x, y, expected, label) in &[
            (4, 4, wide_green, "wide-gamut Rec.2020"),
            (20, 10, [0.08, 0.04, 0.015], "underexposed WB-shifted RAW"),
            (28, 28, hdr_warm, "HDR highlight"),
        ] {
            let got = dec.get(x, y);
            for c in 0..3 {
                assert!(
                    (got[c] - expected[c]).abs() < 2e-3 * expected[c].abs().max(1.0),
                    "{label} channel {c} mismatch: got {got:?}, expected {expected:?}"
                );
            }
        }
        // Ratio-preserving shoulder keeps exact chromatic ratios on HDR highlights even under small VAE error.
        let mut perturbed = enc.clone();
        let idx = 28 * w + 28;
        let hw = w * h;
        for ch in 0..3 {
            perturbed[ch * hw + idx] = (perturbed[ch * hw + idx] + 0.004).min(1.0);
        }
        let dec_p = xfer.decode_chw(&perturbed, w, h).get(28, 28);
        let ratio_orig = hdr_warm[0] / hdr_warm[2];
        let ratio_pert = dec_p[0] / dec_p[2];
        assert!((ratio_pert - ratio_orig).abs() / ratio_orig < 0.05, "HDR ratio drifted: {ratio_orig} vs {ratio_pert}");
    }

    #[test]
    fn harmonize_ai_patch_removes_color_drift_without_edge_halos() {
        use lightcraft_color::perceptual::{oklab_from_2020, oklab_to_2020};
        let (w, h) = (128, 128);
        let sky = [0.14f32, 0.28, 0.58];
        let orig = Rgb32f::filled(w, h, sky);
        let mut orig_mask = vec![0.0f32; w * h];
        let mut model_mask = vec![0.0f32; w * h];
        for y in 0..h {
            for x in 0..w {
                let d = ((x as f32 - 64.0).hypot(y as f32 - 64.0)) as usize;
                if d <= 20 {
                    orig_mask[y * w + x] = 1.0;
                }
                if d <= 36 {
                    model_mask[y * w + x] = 1.0;
                }
            }
        }
        // Simulate typical FLUX.2 + VAE drift (+0.035 L, -0.02 a, +0.025 b in OkLab) inside model_mask,
        // plus a sharp high-contrast shifted branch outlier on one side of the dilation ring.
        let sky_lab = oklab_from_2020(sky);
        let drifted = oklab_to_2020([sky_lab[0] + 0.035, sky_lab[1] - 0.02, sky_lab[2] + 0.025]);
        let mut decoded = orig.clone();
        for y in 0..h {
            for x in 0..w {
                let i = y * w + x;
                if model_mask[i] >= 0.5 {
                    decoded.data[i] = drifted;
                }
                // Contrasting branch outlier on a small arc of the dilation ring
                if (92..=96).contains(&x) && (56..72).contains(&y) {
                    decoded.data[i] = [0.01, 0.01, 0.01];
                }
            }
        }
        let xfer = CropTransfer::measure(&orig, &model_mask);
        let fixed = super::harmonize_ai_patch(&orig, &decoded, &orig_mask, &model_mask, (w, h), &xfer);

        // Center of mask should recover true sky color closely.
        let center_err = (0..3).map(|c| (fixed.get(64, 64)[c] - sky[c]).abs()).fold(0.0f32, f32::max);
        let raw_err = (0..3).map(|c| (drifted[c] - sky[c]).abs()).fold(0.0f32, f32::max);
        assert!(center_err < raw_err * 0.15, "harmonization did not eliminate drift: raw={raw_err}, fixed={center_err}");
        // Side adjacent to the contrasting outlier must not pull a dark/bright streak halo inward.
        let near_outlier_err = (0..3).map(|c| (fixed.get(82, 64)[c] - sky[c]).abs()).fold(0.0f32, f32::max);
        assert!(near_outlier_err < raw_err * 0.25, "contrasting outlier created an edge halo: {near_outlier_err}");
    }

    #[test]
    fn harmonize_ai_patch_tracks_spatial_gradient_drift() {
        use lightcraft_color::perceptual::{oklab_from_2020, oklab_to_2020};
        let (w, h) = (128, 128);
        let sky = [0.16f32, 0.30, 0.60];
        let grass = [0.12f32, 0.30, 0.08];
        let orig = Rgb32f::from_fn(w, h, |_, y| if y < 64 { sky } else { grass });
        let mut orig_mask = vec![0.0f32; w * h];
        let mut model_mask = vec![0.0f32; w * h];
        for y in 0..h {
            for x in 0..w {
                let d = ((x as f32 - 64.0).hypot(y as f32 - 64.0)) as usize;
                if d <= 20 {
                    orig_mask[y * w + x] = 1.0;
                }
                if d <= 36 {
                    model_mask[y * w + x] = 1.0;
                }
            }
        }
        // Opposite shifts on top half (warmer/brighter) vs bottom half (cooler/darker).
        let mut decoded = orig.clone();
        for y in 0..h {
            for x in 0..w {
                let i = y * w + x;
                if model_mask[i] >= 0.5 {
                    let lab = oklab_from_2020(orig.data[i]);
                    let shift = if y < 64 { [0.03, 0.015, 0.02] } else { [-0.03, -0.015, -0.02] };
                    decoded.data[i] = oklab_to_2020([lab[0] + shift[0], lab[1] + shift[1], lab[2] + shift[2]]);
                }
            }
        }
        let xfer = CropTransfer::measure(&orig, &model_mask);
        let fixed = super::harmonize_ai_patch(&orig, &decoded, &orig_mask, &model_mask, (w, h), &xfer);
        let top_raw = (0..3).map(|c| (decoded.get(64, 48)[c] - sky[c]).abs()).fold(0.0f32, f32::max);
        let top_fix = (0..3).map(|c| (fixed.get(64, 48)[c] - sky[c]).abs()).fold(0.0f32, f32::max);
        let bot_raw = (0..3).map(|c| (decoded.get(64, 80)[c] - grass[c]).abs()).fold(0.0f32, f32::max);
        let bot_fix = (0..3).map(|c| (fixed.get(64, 80)[c] - grass[c]).abs()).fold(0.0f32, f32::max);
        assert!(top_fix < top_raw * 0.4, "top zone drift not reduced: {top_raw} -> {top_fix}");
        assert!(bot_fix < bot_raw * 0.4, "bottom zone drift not reduced: {bot_raw} -> {bot_fix}");
    }
}
