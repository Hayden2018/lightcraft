//! Non-destructive AI object removal (inpainting) pipeline helpers:
//! - Invertible scene-linear Rec.2020 ↔ sRGB HDR transfer (`CropTransfer`) so the AI inpainting
//!   model runs on natural `[0, 1]` sRGB without clipping sky/specular highlights `> 1.0`.
//! - Log-domain Laplace boundary pinning (`membrane_fill`) and surrounding-ring grain matching
//!   (`finish_ai_patch`) so high-ISO RAW patches blend seamlessly at 100% zoom.
//! - Fast resolution-independent compositing (`apply_ai_spot`) of cached pre-WB linear Rec.2020
//!   patches for both brushed and `SegMask`-backed `SpotMode::AiRemove` spots, keeping post-removal
//!   WB/exposure/tone/crop/opacity/feather edits instant.

use std::sync::Arc;

use lightcraft_color::transfer::{linear_to_srgb, srgb_to_linear};
use lightcraft_color::{REC2020, SRGB, luminance_2020};
use lightcraft_develop::{SegMask, Spot};
use lightcraft_geom::Point;
use lightcraft_raster::blur::gaussian;
use lightcraft_raster::{Plane, Rgb32f};

use crate::geometry::Frame;

const LOG_FLOOR: f32 = 1.0 / 4096.0;
const DETAIL_SIGMA: f32 = 1.5;
const SHOULDER_KNEE: f32 = 0.85;
const GRAIN_MIN_SIGMA: f32 = 0.008;
const MIN_RING_SAMPLES: usize = 32;

/// A cached scene-linear Rec.2020 (pre-WB) AI removal crop patch, already boundary-pinned
/// and grain-matched in transformed normalized photo coordinates.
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

/// Invertible per-crop linear Rec.2020 ↔ sRGB `[0, 1]` transfer with optional HDR highlight shoulder.
#[derive(Clone, Copy, Debug)]
pub struct CropTransfer {
    /// `None` when the unmasked crop fits in SDR (`<= 1.02`); `Some(scale)` for HDR Reinhard shoulder above `SHOULDER_KNEE`.
    shoulder: Option<f32>,
    to_srgb: [[f32; 3]; 3],
    to_2020: [[f32; 3]; 3],
}

impl CropTransfer {
    /// Measure highlight headroom from unmasked pixels (`mask < 0.5`) of a linear Rec.2020 crop.
    pub fn measure(crop: &Rgb32f, mask: &[f32]) -> Self {
        let to_srgb = REC2020.to_space(&SRGB).to_f32();
        let to_2020 = SRGB.to_space(&REC2020).to_f32();
        let mut peaks: Vec<f32> = crop
            .data
            .iter()
            .zip(mask)
            .filter(|(_, m)| **m < 0.5)
            .map(|(p, _)| {
                let s = mul3(&to_srgb, *p);
                s[0].max(s[1]).max(s[2]).max(0.0)
            })
            .filter(|v| v.is_finite())
            .collect();
        let shoulder = if peaks.len() >= 16 {
            let idx = (peaks.len() * 995 / 1000).min(peaks.len() - 1);
            let (_, p995, _) = peaks.select_nth_unstable_by(idx, f32::total_cmp);
            let p995 = *p995;
            if p995 > 1.02 { Some((p995.min(64.0) - SHOULDER_KNEE).max(0.5)) } else { None }
        } else {
            None
        };
        Self { shoulder, to_srgb, to_2020 }
    }

    #[inline]
    fn compress(&self, v: f32) -> f32 {
        let v = v.max(0.0);
        match self.shoulder {
            Some(s) if v > SHOULDER_KNEE => {
                let d = v - SHOULDER_KNEE;
                SHOULDER_KNEE + (1.0 - SHOULDER_KNEE) * (d / (d + s))
            }
            _ => v.min(1.0),
        }
    }

    #[inline]
    fn expand(&self, y: f32) -> f32 {
        let y = y.clamp(0.0, 0.999);
        match self.shoulder {
            Some(s) if y > SHOULDER_KNEE => {
                let t = (y - SHOULDER_KNEE) / (1.0 - SHOULDER_KNEE);
                let denom = (1.0 - t).max(1e-4);
                SHOULDER_KNEE + s * t / denom
            }
            _ => y,
        }
    }

    /// Encode linear Rec.2020 crop into `[3, H, W]` CHW sRGB `[0, 1]` for AI inpainting.
    pub fn encode_chw(&self, crop: &Rgb32f) -> Vec<f32> {
        let hw = crop.width * crop.height;
        let mut out = vec![0.0f32; 3 * hw];
        let (r_out, rest) = out.split_at_mut(hw);
        let (g_out, b_out) = rest.split_at_mut(hw);
        for (i, p) in crop.data.iter().enumerate() {
            let lin = mul3(&self.to_srgb, *p);
            r_out[i] = linear_to_srgb(self.compress(lin[0])).clamp(0.0, 1.0);
            g_out[i] = linear_to_srgb(self.compress(lin[1])).clamp(0.0, 1.0);
            b_out[i] = linear_to_srgb(self.compress(lin[2])).clamp(0.0, 1.0);
        }
        out
    }

    /// Decode `[3, H, W]` CHW sRGB `[0, 1]` back to scene-linear Rec.2020.
    pub fn decode_chw(&self, rgb_chw: &[f32], width: usize, height: usize) -> Rgb32f {
        let hw = width * height;
        let mut data = vec![[0.0f32; 3]; hw];
        if rgb_chw.len() < 3 * hw {
            return Rgb32f { width, height, data };
        }
        let r_in = &rgb_chw[0..hw];
        let g_in = &rgb_chw[hw..2 * hw];
        let b_in = &rgb_chw[2 * hw..3 * hw];
        for i in 0..hw {
            let lin = [
                self.expand(srgb_to_linear(r_in[i].clamp(0.0, 1.0))),
                self.expand(srgb_to_linear(g_in[i].clamp(0.0, 1.0))),
                self.expand(srgb_to_linear(b_in[i].clamp(0.0, 1.0))),
            ];
            let rec = mul3(&self.to_2020, lin);
            data[i] = [rec[0].max(0.0), rec[1].max(0.0), rec[2].max(0.0)];
        }
        Rgb32f { width, height, data }
    }
}

#[inline]
fn mul3(m: &[[f32; 3]; 3], v: [f32; 3]) -> [f32; 3] {
    [
        m[0][0] * v[0] + m[0][1] * v[1] + m[0][2] * v[2],
        m[1][0] * v[0] + m[1][1] * v[1] + m[1][2] * v[2],
        m[2][0] * v[0] + m[2][1] * v[1] + m[2][2] * v[2],
    ]
}

#[inline]
fn log_enc(v: f32) -> f32 {
    (v.max(0.0) + LOG_FLOOR).ln()
}

#[inline]
fn log_dec(v: f32) -> f32 {
    (v.exp() - LOG_FLOOR).max(0.0)
}

/// Apply log-domain Laplace boundary pinning and surrounding-ring grain matching to a filled
/// scene-linear Rec.2020 crop. Outside `mask >= 0.5` pixels remain `original`.
pub fn finish_ai_patch(original: &Rgb32f, filled: &Rgb32f, mask: &[f32]) -> Rgb32f {
    let (w, h) = (original.width, original.height);
    let n = w * h;
    if filled.width != w || filled.height != h || mask.len() != n || n == 0 {
        return filled.clone();
    }
    let cover: Vec<bool> = mask.iter().map(|m| *m >= 0.5).collect();
    let Some(sub) = sub_box(&cover, w, h) else {
        return original.clone();
    };
    let source_log: [Vec<f32>; 3] = std::array::from_fn(|c| filled.data.iter().map(|p| log_enc(p[c])).collect());
    let edge = edge_ratio(original, &source_log, &cover);
    let fill = solve_membrane(&cover, &edge, w, h, &sub);

    let mut out = original.data.clone();
    for yy in 0..sub.h {
        for xx in 0..sub.w {
            let i = (sub.y + yy) * w + sub.x + xx;
            if !cover[i] {
                continue;
            }
            let j = (yy * sub.w + xx) * 3;
            let v: [f32; 3] = std::array::from_fn(|c| log_dec(source_log[c][i] + fill.get(j + c).copied().unwrap_or(0.0)));
            if v.iter().all(|c| c.is_finite()) {
                out[i] = v;
            }
        }
    }

    // Surrounding-ring grain matching (zero-mean deterministic sensor noise in log luminance).
    if let Some(add_sigma) = missing_grain_sigma(original, &out, &cover, &sub) {
        for yy in 0..sub.h {
            for xx in 0..sub.w {
                let (x, y) = (sub.x + xx, sub.y + yy);
                let i = y * w + x;
                if !cover[i] {
                    continue;
                }
                let g = det_gaussian(x, y) * add_sigma;
                let factor = g.exp();
                let p = out[i];
                out[i] = [(p[0] * factor).max(0.0), (p[1] * factor).max(0.0), (p[2] * factor).max(0.0)];
            }
        }
    }
    Rgb32f { width: w, height: h, data: out }
}

struct SubBox {
    x: usize,
    y: usize,
    w: usize,
    h: usize,
}

fn sub_box(cover: &[bool], w: usize, h: usize) -> Option<SubBox> {
    let (mut x0, mut y0, mut x1, mut y1) = (usize::MAX, usize::MAX, 0usize, 0usize);
    for (i, &c) in cover.iter().enumerate() {
        if c {
            let (x, y) = (i % w, i / w);
            x0 = x0.min(x);
            y0 = y0.min(y);
            x1 = x1.max(x);
            y1 = y1.max(y);
        }
    }
    if x0 == usize::MAX {
        return None;
    }
    let (x, y) = (x0.saturating_sub(1), y0.saturating_sub(1));
    Some(SubBox { x, y, w: (x1 + 2).min(w) - x, h: (y1 + 2).min(h) - y })
}

fn edge_ratio(orig: &Rgb32f, src_log: &[Vec<f32>; 3], cover: &[bool]) -> [Vec<f32>; 3] {
    let (w, h) = (orig.width, orig.height);
    let outside = Plane { width: w, height: h, data: cover.iter().map(|c| if *c { 0.0 } else { 1.0 }).collect() };
    let weight = gaussian(&outside, DETAIL_SIGMA);
    std::array::from_fn(|c| {
        let ratio = Plane {
            width: w,
            height: h,
            data: orig.data.iter().zip(&src_log[c]).zip(cover).map(|((t, s), inside)| if *inside { 0.0 } else { log_enc(t[c]) - s }).collect(),
        };
        let blurred = gaussian(&ratio, DETAIL_SIGMA);
        blurred.data.iter().zip(&weight.data).map(|(v, m)| v / m.max(1e-4)).collect()
    })
}

fn touches_cover(cover: &[bool], w: usize, h: usize, x: usize, y: usize) -> bool {
    let i = y * w + x;
    (x > 0 && cover[i - 1]) || (x + 1 < w && cover[i + 1]) || (y > 0 && cover[i - w]) || (y + 1 < h && cover[i + w])
}

const MEMBRANE_MAX_SIDE: usize = 128;

fn solve_membrane(cover: &[bool], edge: &[Vec<f32>; 3], w: usize, h: usize, sub: &SubBox) -> Vec<f32> {
    if sub.w <= MEMBRANE_MAX_SIDE && sub.h <= MEMBRANE_MAX_SIDE {
        let mut field = vec![0.0f32; sub.w * sub.h * 3];
        let mut unknown = vec![true; sub.w * sub.h];
        for yy in 0..sub.h {
            for xx in 0..sub.w {
                let (x, y) = (sub.x + xx, sub.y + yy);
                if cover[y * w + x] || !touches_cover(cover, w, h, x, y) {
                    continue;
                }
                let j = yy * sub.w + xx;
                unknown[j] = false;
                for (c, e) in edge.iter().enumerate() {
                    field[j * 3 + c] = e[y * w + x];
                }
            }
        }
        return lightcraft_inpaint::membrane_fill(sub.w, sub.h, 3, &field, &unknown);
    }

    // Harmonic membranes are smooth inside the hole: solve on a bounded <=128 px grid (fast and
    // fully converged) and bilinearly upsample back to (sub.w, sub.h).
    let scale = MEMBRANE_MAX_SIDE as f64 / sub.w.max(sub.h) as f64;
    let mw = ((sub.w as f64 * scale).round() as usize).clamp(4, MEMBRANE_MAX_SIDE);
    let mh = ((sub.h as f64 * scale).round() as usize).clamp(4, MEMBRANE_MAX_SIDE);
    let mut sum = vec![[0.0f32; 3]; mw * mh];
    let mut cnt = vec![0u32; mw * mh];
    for yy in 0..sub.h {
        let my = ((yy * mh) / sub.h).min(mh - 1);
        for xx in 0..sub.w {
            let (x, y) = (sub.x + xx, sub.y + yy);
            if cover[y * w + x] || !touches_cover(cover, w, h, x, y) {
                continue;
            }
            let mx = ((xx * mw) / sub.w).min(mw - 1);
            let idx = my * mw + mx;
            cnt[idx] += 1;
            for (c, e) in edge.iter().enumerate() {
                sum[idx][c] += e[y * w + x];
            }
        }
    }
    let mut field = vec![0.0f32; mw * mh * 3];
    let mut unknown = vec![true; mw * mh];
    for i in 0..mw * mh {
        if cnt[i] > 0 {
            unknown[i] = false;
            let inv = 1.0 / cnt[i] as f32;
            for c in 0..3 {
                field[i * 3 + c] = sum[i][c] * inv;
            }
        }
    }
    let coarse = lightcraft_inpaint::membrane_fill(mw, mh, 3, &field, &unknown);
    let mut out = vec![0.0f32; sub.w * sub.h * 3];
    for yy in 0..sub.h {
        let v = ((yy as f64 + 0.5) / sub.h as f64) * mh as f64 - 0.5;
        let y0 = v.floor().clamp(0.0, (mh - 1) as f64) as usize;
        let y1 = (y0 + 1).min(mh - 1);
        let fy = (v - y0 as f64).clamp(0.0, 1.0) as f32;
        for xx in 0..sub.w {
            let u = ((xx as f64 + 0.5) / sub.w as f64) * mw as f64 - 0.5;
            let x0 = u.floor().clamp(0.0, (mw - 1) as f64) as usize;
            let x1 = (x0 + 1).min(mw - 1);
            let fx = (u - x0 as f64).clamp(0.0, 1.0) as f32;
            let dst = (yy * sub.w + xx) * 3;
            for c in 0..3 {
                let p00 = coarse[(y0 * mw + x0) * 3 + c];
                let p10 = coarse[(y0 * mw + x1) * 3 + c];
                let p01 = coarse[(y1 * mw + x0) * 3 + c];
                let p11 = coarse[(y1 * mw + x1) * 3 + c];
                let top = p00 + (p10 - p00) * fx;
                let bot = p01 + (p11 - p01) * fx;
                out[dst + c] = top + (bot - top) * fy;
            }
        }
    }
    out
}

fn missing_grain_sigma(orig: &Rgb32f, pinned: &[[f32; 3]], cover: &[bool], sub: &SubBox) -> Option<f32> {
    let (w, h) = (orig.width, orig.height);
    let fine_of = |px: &[[f32; 3]]| {
        let l = Plane { width: w, height: h, data: px.iter().map(|c| log_enc(luminance_2020(*c))).collect() };
        let base = gaussian(&l, DETAIL_SIGMA);
        l.data.iter().zip(&base.data).map(|(v, b)| (v - b).abs()).collect::<Vec<f32>>()
    };
    let f_orig = fine_of(&orig.data);
    let f_pin = fine_of(pinned);
    let margin = 14usize;
    let rx0 = sub.x.saturating_sub(margin);
    let ry0 = sub.y.saturating_sub(margin);
    let rx1 = (sub.x + sub.w + margin).min(w);
    let ry1 = (sub.y + sub.h + margin).min(h);
    let mut ring = Vec::new();
    let mut inside = Vec::new();
    for y in ry0..ry1 {
        for x in rx0..rx1 {
            let i = y * w + x;
            if cover[i] {
                inside.push(f_pin[i]);
            } else {
                ring.push(f_orig[i]);
            }
        }
    }
    let mad_to_sigma = 1.4826f32;
    let s_ring = median(ring)? * mad_to_sigma;
    let s_in = median(inside).unwrap_or(0.0) * mad_to_sigma;
    if s_ring <= GRAIN_MIN_SIGMA || s_ring <= s_in * 1.15 {
        return None;
    }
    Some((s_ring * s_ring - s_in * s_in).max(0.0).sqrt().min(0.18))
}

fn median(mut v: Vec<f32>) -> Option<f32> {
    if v.len() < MIN_RING_SAMPLES {
        return None;
    }
    let mid = v.len() / 2;
    let (_, m, _) = v.select_nth_unstable_by(mid, f32::total_cmp);
    let m = *m;
    m.is_finite().then_some(m)
}

/// Deterministic zero-mean unit-variance approximate Gaussian (Irwin-Hall sum of 4 uniforms).
fn det_gaussian(x: usize, y: usize) -> f32 {
    let mut sum = 0.0f32;
    for s in 0..4u32 {
        let mut h = (x as u32).wrapping_mul(374_761_393) ^ (y as u32).wrapping_mul(668_265_263) ^ s.wrapping_mul(2_246_822_519);
        h = (h ^ (h >> 13)).wrapping_mul(1_274_126_177);
        h ^= h >> 16;
        sum += (f64::from(h) / f64::from(u32::MAX)) as f32;
    }
    // sum in [0, 4], mean 2.0, std = sqrt(4 / 12) = 1/sqrt(3)
    (sum - 2.0) * 1.732_050_8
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
                let mut v = patch.sample_norm(np.x, np.y);
                if let Some(m) = &ctx.wb {
                    v = mul3(m, v);
                }
                let t = img.get(x - ox, y - oy);
                img.set(x - ox, y - oy, [t[0] + (v[0] - t[0]) * a, t[1] + (v[1] - t[1]) * a, t[2] + (v[2] - t[2]) * a].map(|c| c.max(0.0)));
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
            let mut v = patch.sample_norm(np.x, np.y);
            if let Some(m) = &ctx.wb {
                v = mul3(m, v);
            }
            let t = img.get(x - ox, y - oy);
            img.set(x - ox, y - oy, [t[0] + (v[0] - t[0]) * a, t[1] + (v[1] - t[1]) * a, t[2] + (v[2] - t[2]) * a].map(|c| c.max(0.0)));
        }
    }
}

#[cfg(test)]
mod tests {
    use super::{AiCompositeCtx, AiPatch, CropTransfer, apply_ai_spot, finish_ai_patch};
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
    fn boundary_pinning_removes_exposure_step_across_hole() {
        let (w, h) = (64, 64);
        let orig = Rgb32f::from_fn(w, h, |_, _| [0.30, 0.25, 0.20]);
        // Model output has a 20% brighter exposure step everywhere
        let filled = Rgb32f::from_fn(w, h, |_, _| [0.36, 0.30, 0.24]);
        let mut mask = vec![0.0f32; w * h];
        for y in 20..44 {
            for x in 20..44 {
                mask[y * w + x] = 1.0;
            }
        }
        let pinned = finish_ai_patch(&orig, &filled, &mask);
        let center = pinned.get(32, 32);
        for c in 0..3 {
            assert!((center[c] - orig.get(0, 0)[c]).abs() < 5e-3, "step not pinned: {center:?}");
        }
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
        let ctx = AiCompositeCtx { origin: (0, 0), full_w: w, full_h: h, frame: &frame, ppl: frame.px_per_long(w), wb: Some(wb) };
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
            let ctx = AiCompositeCtx { origin: (0, 0), full_w: w, full_h: h, frame: &frame, ppl, wb: None };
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
        let ctx = AiCompositeCtx { origin: (0, 0), full_w: w, full_h: h, frame: &frame, ppl, wb: None };
        apply_ai_spot(&mut img, &ctx, &spot, &patch);
        let edge_mid = img.get(64, 64 + 13);
        for c in 0..3 {
            assert!((edge_mid[c] - sky[c]).abs() < 1e-3, "dragged trajectory scalloped/leaked at midpoint edge: {edge_mid:?}");
        }
        let mask = super::rasterize_spot_mask(&spot, &frame, w, h, ppl, [0, 0, w, h]);
        assert_eq!(mask[(64 + 13) * w + 64], 1.0);
    }

    #[test]
    fn boundary_pinning_converges_on_large_holes_above_membrane_cap() {
        let (w, h) = (200, 200);
        let orig = Rgb32f::filled(w, h, [0.25, 0.30, 0.35]);
        let filled = Rgb32f::filled(w, h, [0.35, 0.42, 0.49]);
        let mut mask = vec![0.0f32; w * h];
        for y in 20..180 {
            for x in 20..180 {
                mask[y * w + x] = 1.0;
            }
        }
        let pinned = finish_ai_patch(&orig, &filled, &mask);
        let center = pinned.get(100, 100);
        for c in 0..3 {
            assert!((center[c] - orig.get(0, 0)[c]).abs() < 1e-2, "large hole step not pinned: {center:?}");
        }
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
        let ctx = AiCompositeCtx { origin: (0, 0), full_w: w, full_h: h, frame: &frame, ppl, wb: None };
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
}
