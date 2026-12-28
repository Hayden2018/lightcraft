//! Non-destructive AI object removal (inpainting) pipeline helpers:
//! - Invertible scene-linear Rec.2020 ↔ sRGB HDR transfer (`CropTransfer`) so the AI inpainting
//!   model runs on natural `[0, 1]` sRGB without clipping sky/specular highlights `> 1.0`.
//! - Fast resolution-independent compositing (`apply_ai_spot`) of cached pre-WB linear Rec.2020
//!   patches for both brushed and `SegMask`-backed `SpotMode::AiRemove` spots, keeping post-removal
//!   WB/exposure/tone/crop/opacity/feather edits instant.

use std::sync::Arc;

use lightcraft_color::transfer::{linear_to_srgb, srgb_to_linear};
use lightcraft_color::{REC2020, SRGB};
use lightcraft_develop::{SegMask, Spot};
use lightcraft_geom::Point;
use lightcraft_raster::Rgb32f;

use crate::geometry::Frame;

const SHOULDER_KNEE: f32 = 0.85;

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
}
