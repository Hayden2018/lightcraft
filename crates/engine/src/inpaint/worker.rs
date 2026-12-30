//! Background AI Remove worker thread: loads FLUX.2-klein-4B FP8 on demand (GPU via `lightcraft-gpu`
//! wgpu or macOS Metal, CPU fallback), unloads after 10 minutes idle, runs adaptive HDR crop
//! inpainting, and writes `.lcinp` cache files.

use std::panic::AssertUnwindSafe;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::mpsc::{self, RecvTimeoutError};
use std::sync::{Arc, Mutex, PoisonError};
use std::time::{Duration, Instant};

use lightcraft_ai_inpaint::{Flux2Klein, InpaintProvider, InpaintRequest, MAX_SIDE, snapped_size};
use lightcraft_develop::{DevelopSettings, Spot, SpotMode};
use lightcraft_pipeline::spots::{
    AiCompositeCtx, AiPatch, AiPatches, CropTransfer, HealMethod, ai_spot_box, apply_ai_spot, harmonize_ai_patch, rasterize_spot_mask,
};
use lightcraft_pipeline::{RenderRequest, SourceInfo};
use lightcraft_raster::Rgb32f;
use lightcraft_raster::resample::{Filter, resize};

use super::cache;
use crate::activity::TaskGuard;
use crate::media::SourceRef;

/// Unload the model after 10 minutes without requests.
pub const IDLE_UNLOAD: Duration = Duration::from_secs(10 * 60);

/// Context padding factor around the spot bounding box (3.0× gives FLUX.2-klein rich scene context).
const CONTEXT_SCALE: f64 = 3.0;
/// Minimum padding margin (px) on each side around small spots (+128 px total).
const MIN_MARGIN_PX: usize = 64;
/// Minimum crop side (px) when the photo is large enough: 512 px gives small spots (<= 160 px)
/// >= 3x 1:1 sensor context at ~2.3x higher speed, while larger objects smoothly expand up to 768 px.
const MIN_CROP_SIDE: usize = 512;
/// Maximum crop aspect ratio (clamped when frame allows so thin strokes keep wide context).
const MAX_CROP_ASPECT: f64 = 1.35;
/// Elliptical dilation radius in model space (px) so FLUX.2's 16 px latent seam stays outside the feather band.
const MODEL_DILATE_BRUSH_PX: usize = 14;
const MODEL_DILATE_SEG_PX: usize = 16;
/// Maximum stored patch side (px) for oversized crops so 50 MP RAWs stay fast and compact.
const MAX_PATCH_SIDE: usize = 2048;

/// Backend status reported in `inpaint.model.status` and Settings ▸ Performance.
#[derive(Clone, Debug, Default, serde::Serialize)]
#[serde(rename_all = "camelCase")]
pub struct Backend {
    pub device: Option<String>,
    pub runtime: Option<String>,
    pub fallback: Option<String>,
    pub last_ms: Option<u64>,
}

/// Everything the worker needs to compute one AI Remove spot patch.
pub struct Job {
    pub spot_idx: usize,
    pub key: u64,
    pub dir: PathBuf,
    pub cpu: bool,
    pub source: SourceRef,
    pub info: SourceInfo,
    pub settings: Arc<DevelopSettings>,
    /// Already-ready AI patches for spots earlier than `spot_idx`, if any.
    pub prior_ai: Option<Arc<AiPatches>>,
    pub cache_path: Option<PathBuf>,
    /// Superseded legacy (`ai-inpaint-4`) cache file to remove once `cache_path` is written.
    pub supersedes_path: Option<PathBuf>,
    pub epoch: Arc<Mutex<u64>>,
    pub epoch_at: u64,
    pub reply: mpsc::Sender<Outcome>,
    pub photo_name: String,
    pub task: Option<TaskGuard>,
}

pub struct Outcome {
    pub key: u64,
    pub result: Result<AiPatch, String>,
}

#[derive(Default)]
struct Shared {
    pending: AtomicUsize,
    loaded: AtomicBool,
    backend: Mutex<Backend>,
}

struct PendingGuard(Arc<Shared>);

impl Drop for PendingGuard {
    fn drop(&mut self) {
        self.0.pending.fetch_sub(1, Ordering::SeqCst);
    }
}

enum Msg {
    Run(Box<Job>),
    Unload,
}

#[derive(Default)]
pub struct Worker {
    shared: Arc<Shared>,
    tx: Mutex<Option<mpsc::Sender<Msg>>>,
}

impl Worker {
    pub fn pending(&self) -> usize {
        self.shared.pending.load(Ordering::Relaxed)
    }

    pub fn loaded(&self) -> bool {
        self.shared.loaded.load(Ordering::Relaxed)
    }

    pub fn backend(&self) -> Backend {
        self.shared.backend.lock().unwrap_or_else(PoisonError::into_inner).clone()
    }

    /// Ask the worker thread (if running) to drop its loaded model so replaced or removed files
    /// release VRAM immediately and reload cleanly on the next job.
    pub fn unload(&self) {
        let tx_guard = self.tx.lock().unwrap_or_else(PoisonError::into_inner);
        if let Some(tx) = tx_guard.as_ref() {
            let _ = tx.send(Msg::Unload);
        }
    }

    pub fn enqueue(&self, job: Job) -> Result<(), String> {
        let mut tx_guard = self.tx.lock().unwrap_or_else(PoisonError::into_inner);
        self.shared.pending.fetch_add(1, Ordering::SeqCst);
        let msg = match tx_guard.as_ref() {
            Some(tx) => match tx.send(Msg::Run(Box::new(job))) {
                Ok(()) => return Ok(()),
                Err(e) => e.0,
            },
            None => Msg::Run(Box::new(job)),
        };
        let (tx, rx) = mpsc::channel::<Msg>();
        let shared = self.shared.clone();
        if let Err(e) = std::thread::Builder::new().name("lc-ai-inpaint".into()).spawn(move || run_loop(rx, shared)) {
            self.shared.pending.fetch_sub(1, Ordering::SeqCst);
            return Err(format!("could not start AI Remove worker thread: {e}"));
        }
        *tx_guard = Some(tx.clone());
        if tx.send(msg).is_err() {
            self.shared.pending.fetch_sub(1, Ordering::SeqCst);
            return Err("AI Remove worker exited immediately".into());
        }
        Ok(())
    }

    /// Execute `job` synchronously on the shared worker thread so exports and CLI/MCP batch calls
    /// reuse the already-loaded VRAM model and serialize cleanly with background work.
    pub fn run_sync(&self, mut job: Job) -> Result<AiPatch, String> {
        let (reply_tx, reply_rx) = mpsc::channel();
        job.reply = reply_tx;
        self.enqueue(job)?;
        reply_rx.recv().map_err(|_| "AI Remove worker exited before returning a patch".to_string())?.result
    }
}

struct Loaded {
    dir: PathBuf,
    cpu: bool,
    model: Arc<Flux2Klein>,
    fallback: Option<String>,
}

/// Load FLUX.2-klein-4B FP8 from `dir` using GPU when `!cpu` (Metal on macOS, `lightcraft-gpu` wgpu
/// on Windows/Linux), automatically falling back to CPU if the GPU cannot initialize.
pub fn load_model(dir: &Path, cpu: bool) -> Result<(Arc<Flux2Klein>, Option<String>), String> {
    if cpu {
        let m = Flux2Klein::load_cpu(dir).map_err(|e| e.to_string())?;
        return Ok((Arc::new(m), Some(super::CPU_CHOSEN.into())));
    }
    #[cfg(target_os = "macos")]
    {
        if let Some(why) = lightcraft_gpu::env_off_reason() {
            let m = Flux2Klein::load_cpu(dir).map_err(|e| e.to_string())?;
            return Ok((Arc::new(m), Some(why.into())));
        }
        match Flux2Klein::load(dir) {
            Ok(m) => return Ok((Arc::new(m), None)),
            Err(e) => {
                log::warn!("ai-inpaint: Metal load failed ({e}); falling back to CPU");
                let m = Flux2Klein::load_cpu(dir).map_err(|e2| e2.to_string())?;
                return Ok((Arc::new(m), Some(e.to_string())));
            }
        }
    }
    #[cfg(not(target_os = "macos"))]
    {
        let weights = Flux2Klein::open_weights(dir).map_err(|e| e.to_string())?;
        if let Some(why) = lightcraft_gpu::switched_off() {
            return Ok((Arc::new(Flux2Klein::from_weights(weights, lightcraft_ai_inpaint::Device::Cpu)), Some(why)));
        }
        match lightcraft_gpu::inpaint::Flux2Accelerator::new(&weights) {
            Ok(accel) => {
                let cfg = weights.config;
                // Free the ~4 GB CPU weight copy now that VRAM holds the FP8 tensors; CPU fallback
                // reloads lazily from `dir` only if a mid-session GPU error ever occurs.
                drop(weights);
                Ok((Arc::new(Flux2Klein::load_accelerated(cfg, Box::new(accel), None, Some(dir.to_path_buf()))), None))
            }
            Err(why) => {
                log::warn!("ai-inpaint: GPU accelerator unavailable ({why}); using CPU");
                Ok((Arc::new(Flux2Klein::from_weights(weights, lightcraft_ai_inpaint::Device::Cpu)), Some(why)))
            }
        }
    }
}

fn run_loop(rx: mpsc::Receiver<Msg>, shared: Arc<Shared>) {
    let mut loaded: Option<Loaded> = None;
    loop {
        let msg = match rx.recv_timeout(IDLE_UNLOAD) {
            Ok(m) => m,
            Err(RecvTimeoutError::Timeout) => {
                if loaded.take().is_some() {
                    shared.loaded.store(false, Ordering::SeqCst);
                    log::info!("ai-inpaint: unloaded idle FLUX.2-klein model");
                }
                continue;
            }
            Err(RecvTimeoutError::Disconnected) => {
                shared.loaded.store(false, Ordering::SeqCst);
                break;
            }
        };
        let job = match msg {
            Msg::Unload => {
                if loaded.take().is_some() {
                    shared.loaded.store(false, Ordering::SeqCst);
                    log::info!("ai-inpaint: unloaded FLUX.2-klein model");
                }
                continue;
            }
            Msg::Run(job) => job,
        };
        let _guard = PendingGuard(shared.clone());
        let outcome = std::panic::catch_unwind(AssertUnwindSafe(|| run_one(&job, &mut loaded, &shared))).unwrap_or_else(|_| {
            loaded = None;
            shared.loaded.store(false, Ordering::SeqCst);
            Err("AI Remove worker panicked".into())
        });
        let _ = job.reply.send(Outcome { key: job.key, result: outcome });
    }
}

fn run_one(job: &Job, loaded: &mut Option<Loaded>, shared: &Shared) -> Result<AiPatch, String> {
    let need_load = loaded.as_ref().is_none_or(|l| l.dir != job.dir || l.cpu != job.cpu);
    if need_load {
        if let Some(t) = &job.task {
            t.progress(0, 0);
            t.detail("Loading model");
        }
        *loaded = None;
        shared.loaded.store(false, Ordering::SeqCst);
        let (model, fallback) = load_model(&job.dir, job.cpu)?;
        *loaded = Some(Loaded { dir: job.dir.clone(), cpu: job.cpu, model, fallback });
        shared.loaded.store(true, Ordering::SeqCst);
    }
    let state = loaded.as_ref().ok_or("model not loaded")?;
    let model = state.model.clone();
    let load_fallback = state.fallback.clone();
    if let Some(t) = &job.task {
        t.detail(&job.photo_name);
        t.progress(5, 100);
    }
    let on_progress = |done: u64, total: u64| {
        if let Some(t) = &job.task {
            t.progress(done, total);
        }
    };
    let progress_cb: Option<&(dyn Fn(u64, u64) + Send + Sync)> = job.task.as_ref().map(|_| &on_progress as _);
    let t0 = Instant::now();
    let patch = compute_patch_from_source(model.as_ref(), &job.source, &job.info, &job.settings, job.spot_idx, job.prior_ai.as_deref(), progress_cb)?;
    let elapsed_ms = t0.elapsed().as_millis() as u64;
    if let Some(path) = &job.cache_path
        && cache::write_patch(path, job.key, &patch, &job.epoch, job.epoch_at).is_ok()
        && let Some(old) = &job.supersedes_path
        && old != path
    {
        let _ = std::fs::remove_file(old);
    }
    let mut b = shared.backend.lock().unwrap_or_else(PoisonError::into_inner);
    b.device = Some(model.device_name());
    b.runtime = Some(model.runtime_name().to_string());
    b.fallback = model.fallback_reason().or(load_fallback);
    b.last_ms = Some(elapsed_ms);
    Ok(patch)
}

/// Decode `source`, apply prior spots in order, and compute one AI removal patch synchronously.
pub fn compute_patch_from_source(
    provider: &dyn InpaintProvider,
    source: &SourceRef,
    info: &SourceInfo,
    settings: &DevelopSettings,
    spot_idx: usize,
    prior_ai: Option<&AiPatches>,
    on_progress: Option<&(dyn Fn(u64, u64) + Send + Sync)>,
) -> Result<AiPatch, String> {
    let spot = settings.spots.get(spot_idx).ok_or("spot index out of bounds")?;
    if spot.mode != SpotMode::AiRemove {
        return Err("spot is not an AI Remove spot".into());
    }
    let decoded = source.load_source()?;
    let src = decoded.image_for(settings.denoise_amount());
    let info = decoded.info_or(info.clone());
    let long = src.width.max(src.height);
    let req = RenderRequest { apply_crop: false, ..RenderRequest::fit(long, long) };
    let (mut tap, frame, ppl) = lightcraft_pipeline::inpaint_tap(&src, &info, settings, &req);

    // Apply all earlier spots in sequence onto the pre-WB tap so overlapping spots stack cleanly.
    if spot_idx > 0 {
        let method = HealMethod::of(settings);
        let prior_spots = &settings.spots[..spot_idx];
        for (i, sp) in prior_spots.iter().enumerate() {
            if sp.mode == SpotMode::AiRemove {
                if let Some(p) = prior_ai.and_then(|a| a.patches.get(i)).and_then(|p| p.as_deref()) {
                    let ctx = AiCompositeCtx { origin: (0, 0), full_w: tap.width, full_h: tap.height, frame: &frame, ppl, wb: None, signed: false };
                    apply_ai_spot(&mut tap, &ctx, sp, p);
                }
            } else {
                lightcraft_pipeline::spots::apply(&mut tap, std::slice::from_ref(sp), &frame, ppl, method);
            }
        }
    }
    let effective = settings.effective();
    let wb = lightcraft_pipeline::local::wb_matrix_for(&info, &effective);
    let exposure_ev = effective.light.exposure as f32;
    compute_spot_patch(provider, &tap, &frame, ppl, spot, (wb, exposure_ev), on_progress)
}

/// Run adaptive-context HDR crop inpainting on scene-linear Rec.2020 `tap` for one AI Remove
/// `spot` with working-view white balance and exposure hints `(wb, exposure_ev)` applied
/// invertibly around inference and low-frequency OkLab harmonization.
pub fn compute_spot_patch(
    provider: &dyn InpaintProvider,
    tap: &Rgb32f,
    frame: &lightcraft_pipeline::geometry::Frame,
    ppl: f64,
    spot: &Spot,
    view: (Option<[[f32; 3]; 3]>, f32),
    on_progress: Option<&(dyn Fn(u64, u64) + Send + Sync)>,
) -> Result<AiPatch, String> {
    let (wb, exposure_ev) = view;
    let (fw, fh) = (tap.width, tap.height);
    if fw == 0 || fh == 0 {
        return Err("empty photo buffer".into());
    }
    let [sx0, sy0, sx1, sy1] = ai_spot_box(spot, frame, fw, fh, ppl).ok_or("AI Remove spot has an empty mask")?;
    let sw = sx1 - sx0;
    let sh = sy1 - sy0;

    // Expand to a square-ish context window (3× spot max side, >= +128 px, >= 512 px when frame
    // allows, aspect <= 1.35:1) so FLUX.2-klein always sees rich surrounding scene geometry.
    let base = sw.max(sh);
    let side = (((base as f64) * CONTEXT_SCALE).ceil() as usize).max(base + 2 * MIN_MARGIN_PX).max(MIN_CROP_SIDE).min(fw.max(fh));
    let mut target_w = side.min(fw);
    let mut target_h = side.min(fh);
    if target_w > target_h && fw >= target_h {
        target_w = target_w.min(((target_h as f64) * MAX_CROP_ASPECT).floor() as usize).max(sw);
    } else if target_h > target_w && fh >= target_w {
        target_h = target_h.min(((target_w as f64) * MAX_CROP_ASPECT).floor() as usize).max(sh);
    }
    let (iw, ih) = snapped_size(target_w, target_h, MAX_SIDE);
    if target_w <= MAX_SIDE && target_h <= MAX_SIDE {
        target_w = iw.min(fw);
        target_h = ih.min(fh);
    } else {
        let want_h = ((target_w as f64) * (ih as f64 / iw as f64)).round() as usize;
        let want_w = ((target_h as f64) * (iw as f64 / ih as f64)).round() as usize;
        if want_h > target_h {
            target_h = want_h.min(fh);
        } else if want_w > target_w {
            target_w = want_w.min(fw);
        }
    }

    let cx = (sx0 + sx1) / 2;
    let cy = (sy0 + sy1) / 2;
    let mut cx0 = cx.saturating_sub(target_w / 2);
    let mut cy0 = cy.saturating_sub(target_h / 2);
    if cx0 + target_w > fw {
        cx0 = fw.saturating_sub(target_w);
    }
    if cy0 + target_h > fh {
        cy0 = fh.saturating_sub(target_h);
    }
    let cx1 = (cx0 + target_w).min(fw);
    let cy1 = (cy0 + target_h).min(fh);
    let cw = cx1 - cx0;
    let ch = cy1 - cy0;

    let crop = extract_crop(tap, cx0, cy0, cw, ch);
    let orig_mask = rasterize_spot_mask(spot, frame, fw, fh, ppl, [cx0, cy0, cx1, cy1]);
    let model_dilate_r = if spot.mask.is_some() { MODEL_DILATE_SEG_PX } else { MODEL_DILATE_BRUSH_PX };
    let seed = spot_seed(spot);

    // Run FLUX.2-klein inside an invertible working-view HDR/wide-gamut transfer, then apply
    // smooth low-frequency OkLab harmonization against the clean dilation ring to eliminate
    // residual VAE + 4-step FP8 diffusion color drift without edge halos.
    let patch_rgb = if cw <= MAX_SIDE && ch <= MAX_SIDE {
        // Native 1:1 sensor resolution: if the whole photo is smaller than (iw, ih), border-clamp
        // both RGB and mask (only repeats the 1-px outer border, never mirrors interior objects).
        let (in_img, base_mask) =
            if cw == iw && ch == ih { (crop.clone(), orig_mask) } else { (edge_pad_rgb(&crop, iw, ih), edge_pad_mask(&orig_mask, cw, ch, iw, ih)) };
        let in_mask = dilate_mask_ellipse(&base_mask, iw, ih, model_dilate_r);
        let xfer = CropTransfer::measure_with_view(&in_img, &in_mask, wb, exposure_ev);
        let rgb_chw = xfer.encode_chw(&in_img);
        if let Some(cb) = on_progress {
            cb(8, 100);
        }
        let out = provider
            .inpaint(&InpaintRequest { rgb_chw: &rgb_chw, mask: &in_mask, width: iw, height: ih, seed: Some(seed), on_progress })
            .map_err(|e| e.to_string())?;
        let decoded = xfer.decode_chw(&out.rgb_chw, iw, ih);
        let harmonized = harmonize_ai_patch(&in_img, &decoded, &base_mask, &in_mask, (cw, ch), &xfer);
        extract_crop(&harmonized, 0, 0, cw, ch)
    } else {
        // Oversized crop (> 768 px): downscale with strictly non-negative Bilinear filter (zero
        // Lanczos negative-lobe ringing across the object boundary), then dilate elliptically in
        // model space so the 16 px latent seam stays safely outside the composite feather ramp.
        let small_img = resize(&crop, iw, ih, Filter::Bilinear);
        let small_orig_mask = resample_mask_max(&orig_mask, cw, ch, iw, ih);
        let small_mask = dilate_mask_ellipse(&small_orig_mask, iw, ih, model_dilate_r);
        let xfer = CropTransfer::measure_with_view(&small_img, &small_mask, wb, exposure_ev);
        let rgb_chw = xfer.encode_chw(&small_img);
        if let Some(cb) = on_progress {
            cb(8, 100);
        }
        let out = provider
            .inpaint(&InpaintRequest { rgb_chw: &rgb_chw, mask: &small_mask, width: iw, height: ih, seed: Some(seed), on_progress })
            .map_err(|e| e.to_string())?;
        let decoded_small = xfer.decode_chw(&out.rgb_chw, iw, ih);
        let harmonized_small = harmonize_ai_patch(&small_img, &decoded_small, &small_orig_mask, &small_mask, (iw, ih), &xfer);
        if cw <= MAX_PATCH_SIDE && ch <= MAX_PATCH_SIDE {
            resize(&harmonized_small, cw, ch, Filter::Mitchell)
        } else {
            let scale = MAX_PATCH_SIDE as f64 / cw.max(ch) as f64;
            let pw = ((cw as f64 * scale).round() as usize).clamp(iw, MAX_PATCH_SIDE);
            let ph = ((ch as f64 * scale).round() as usize).clamp(ih, MAX_PATCH_SIDE);
            resize(&harmonized_small, pw, ph, Filter::Mitchell)
        }
    };

    let rect = [cx0 as f64 / fw as f64, cy0 as f64 / fh as f64, cx1 as f64 / fw as f64, cy1 as f64 / fh as f64];
    Ok(AiPatch { rect, width: patch_rgb.width, height: patch_rgb.height, data: patch_rgb.data })
}

fn spot_seed(spot: &Spot) -> u64 {
    let mut h = 0x517c_c1b7_2722_0a95u64;
    for p in &spot.points {
        h ^= p.x.to_bits().wrapping_mul(0x9e37_79b9_7f4a_7c15);
        h = h.rotate_left(17) ^ p.y.to_bits().wrapping_mul(0xbf58_476d_1ce4_e5b9);
    }
    h ^ spot.size.to_bits()
}

fn extract_crop(img: &Rgb32f, x0: usize, y0: usize, w: usize, h: usize) -> Rgb32f {
    let mut data = Vec::with_capacity(w * h);
    for y in y0..y0 + h {
        let row = y * img.width;
        data.extend_from_slice(&img.data[row + x0..row + x0 + w]);
    }
    Rgb32f { width: w, height: h, data }
}

/// Border-clamp RGB padding: repeats only the outermost 1-pixel border, never mirroring interior pixels.
fn edge_pad_rgb(src: &Rgb32f, dst_w: usize, dst_h: usize) -> Rgb32f {
    let (sw, sh) = (src.width.max(1), src.height.max(1));
    let mut data = Vec::with_capacity(dst_w * dst_h);
    for y in 0..dst_h {
        let sy = y.min(sh - 1);
        for x in 0..dst_w {
            let sx = x.min(sw - 1);
            data.push(src.get(sx, sy));
        }
    }
    Rgb32f { width: dst_w, height: dst_h, data }
}

/// Border-clamp mask padding matching [`edge_pad_rgb`]: any masked object touching the photo edge
/// stays masked in the clamped border too.
fn edge_pad_mask(src: &[f32], sw: usize, sh: usize, dw: usize, dh: usize) -> Vec<f32> {
    let (sw_m, sh_m) = (sw.max(1), sh.max(1));
    let mut out = vec![0.0f32; dw * dh];
    for y in 0..dh {
        let sy = y.min(sh_m - 1);
        for x in 0..dw {
            let sx = x.min(sw_m - 1);
            out[y * dw + x] = src[sy * sw + sx];
        }
    }
    out
}

/// Exact circular/elliptical binary mask dilation (matching `cv2.MORPH_ELLIPSE`).
fn dilate_mask_ellipse(mask: &[f32], w: usize, h: usize, radius: usize) -> Vec<f32> {
    if radius == 0 || w == 0 || h == 0 {
        return mask.to_vec();
    }
    // Precompute per-row horizontal half-widths for the disc of radius `radius`.
    let r_i = radius as isize;
    let r_sq = r_i * r_i;
    let mut row_spans: Vec<(isize, usize)> = Vec::with_capacity(2 * radius + 1);
    for dy in -r_i..=r_i {
        let dx_max = ((r_sq - dy * dy) as f64).sqrt().floor() as usize;
        row_spans.push((dy, dx_max));
    }
    // Collect active pixels (skip empty rows/columns cleanly) and paint disc spans.
    let mut out = vec![0.0f32; w * h];
    for y in 0..h {
        let row = y * w;
        // Find contiguous horizontal runs of masked pixels on row `y` so dilation is O(area * r) not O(area * r^2).
        let mut x = 0;
        while x < w {
            if mask[row + x] < 0.5 {
                x += 1;
                continue;
            }
            let x_start = x;
            while x < w && mask[row + x] >= 0.5 {
                x += 1;
            }
            let x_end = x - 1;
            for &(dy, dx) in &row_spans {
                let ny = y as isize + dy;
                if ny < 0 || ny >= h as isize {
                    continue;
                }
                let dst_row = (ny as usize) * w;
                let a = x_start.saturating_sub(dx);
                let b = (x_end + dx + 1).min(w);
                for v in &mut out[dst_row + a..dst_row + b] {
                    *v = 1.0;
                }
            }
        }
    }
    out
}

fn resample_mask_max(mask: &[f32], sw: usize, sh: usize, dw: usize, dh: usize) -> Vec<f32> {
    let mut out = vec![0.0f32; dw * dh];
    for y in 0..dh {
        let sy0 = (y * sh) / dh;
        let sy1 = (((y + 1) * sh) / dh).max(sy0 + 1).min(sh);
        for x in 0..dw {
            let sx0 = (x * sw) / dw;
            let sx1 = (((x + 1) * sw) / dw).max(sx0 + 1).min(sw);
            let mut m = 0.0f32;
            for sy in sy0..sy1 {
                for sx in sx0..sx1 {
                    m = m.max(mask[sy * sw + sx]);
                }
            }
            out[y * dw + x] = if m >= 0.5 { 1.0 } else { 0.0 };
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::{compute_spot_patch, edge_pad_mask, edge_pad_rgb};
    use lightcraft_ai_inpaint::{InpaintOutput, InpaintProvider, InpaintRequest};
    use lightcraft_develop::{DevelopSettings, Spot, SpotMode};
    use lightcraft_geom::Point;
    use lightcraft_pipeline::geometry::Frame;
    use lightcraft_raster::Rgb32f;

    struct LeakCheckProvider {
        sky_srgb: [f32; 3],
    }

    impl InpaintProvider for LeakCheckProvider {
        fn id(&self) -> &str {
            "leak-check"
        }

        fn supports_variations(&self) -> bool {
            false
        }

        fn inpaint(&self, req: &InpaintRequest<'_>) -> lightcraft_ai_inpaint::Result<InpaintOutput> {
            let hw = req.width * req.height;
            assert_eq!(req.rgb_chw.len(), 3 * hw);
            assert_eq!(req.mask.len(), hw);
            // Every unmasked pixel handed to the model MUST be pure sky — zero sign pixels or
            // reflected copies or ringing fringes may ever appear where `mask < 0.5`.
            for i in 0..hw {
                if req.mask[i] < 0.5 {
                    let px = [req.rgb_chw[i], req.rgb_chw[hw + i], req.rgb_chw[2 * hw + i]];
                    for c in 0..3 {
                        assert!(
                            (px[c] - self.sky_srgb[c]).abs() < 0.02,
                            "unmasked pixel ({}, {}) leaked object color {px:?} vs sky {:?} (size {}x{})",
                            i % req.width,
                            i / req.width,
                            self.sky_srgb,
                            req.width,
                            req.height,
                        );
                    }
                }
            }
            // Return pure sky everywhere.
            let mut out = vec![0.0f32; 3 * hw];
            for i in 0..hw {
                out[i] = self.sky_srgb[0];
                out[hw + i] = self.sky_srgb[1];
                out[2 * hw + i] = self.sky_srgb[2];
            }
            Ok(InpaintOutput { rgb_chw: out, width: req.width, height: req.height })
        }
    }

    #[test]
    fn edge_pad_never_mirrors_interior_objects_and_preserves_edge_masks() {
        let sky = [0.1, 0.3, 0.7];
        let sign = [0.95, 0.85, 0.05];
        let mut src = Rgb32f::filled(100, 100, sky);
        for y in 30..70 {
            for x in 30..70 {
                src.set(x, y, sign);
            }
        }
        let padded = edge_pad_rgb(&src, 256, 256);
        for y in 0..256 {
            for x in 0..256 {
                if x >= 100 || y >= 100 {
                    assert_eq!(padded.get(x, y), sky, "interior sign mirrored into padding at ({x}, {y})");
                }
            }
        }
        let mut m = vec![0.0f32; 100 * 100];
        for y in 40..60 {
            m[y * 100 + 99] = 1.0;
        }
        let pm = edge_pad_mask(&m, 100, 100, 256, 256);
        assert_eq!(pm[50 * 256 + 200], 1.0, "edge-touching mask must stay masked in clamped padding");
        assert_eq!(pm[10 * 256 + 200], 0.0, "unmasked edge must stay unmasked in clamped padding");
    }

    #[test]
    fn compute_spot_patch_never_exposes_masked_object_to_model_across_all_crop_sizes() {
        let sky = [0.073f32, 0.262, 0.694];
        let sign = [0.88f32, 0.72, 0.01];
        let sky_xfer = lightcraft_pipeline::spots::CropTransfer::measure(&Rgb32f::filled(8, 8, sky), &[0.0; 64]);
        let sky_enc = sky_xfer.encode_chw(&Rgb32f::filled(1, 1, sky));
        let provider = LeakCheckProvider { sky_srgb: [sky_enc[0], sky_enc[1], sky_enc[2]] };
        let ds = DevelopSettings::default();

        // 1) Standard 1:1 crop (1200x800, sign 80x80 inside brush r=66 px, feather=50)
        // 2) Small photo needing edge-clamp padding (300x300, sign 50x50 inside r=42 px)
        // 3) Oversized >768 crop needing downscaling (2400x1600, sign 440x440 inside r=336 px)
        for (fw, fh, box_half, size) in [(1200usize, 800usize, 40usize, 0.055), (300, 300, 25, 0.14), (2400, 1600, 220, 0.14)] {
            let mut img = Rgb32f::filled(fw, fh, sky);
            for y in (fh / 2 - box_half)..(fh / 2 + box_half) {
                for x in (fw / 2 - box_half)..(fw / 2 + box_half) {
                    img.set(x, y, sign);
                }
            }
            let spot = Spot {
                mode: SpotMode::AiRemove,
                points: vec![Point::new(0.5, 0.5)],
                size,
                feather: 50.0,
                opacity: 100.0,
                source_offset: None,
                mask: None,
            };
            let frame = Frame::new(fw, fh, &ds, false);
            let ppl = frame.px_per_long(fw);
            let patch = compute_spot_patch(&provider, &img, &frame, ppl, &spot, (None, 0.0), None).unwrap();
            assert!(patch.width <= 2048 && patch.height <= 2048, "patch exceeded MAX_PATCH_SIDE: {}x{}", patch.width, patch.height);
        }
    }

    struct BiasedProvider {
        bias_srgb: [f32; 3],
    }

    impl InpaintProvider for BiasedProvider {
        fn id(&self) -> &str {
            "biased-test"
        }

        fn supports_variations(&self) -> bool {
            false
        }

        fn inpaint(&self, req: &InpaintRequest<'_>) -> lightcraft_ai_inpaint::Result<InpaintOutput> {
            let hw = req.width * req.height;
            // Reconstruct the true surrounding background color from unmasked pixels, then inject
            // a constant sRGB color/luminance bias across the entire dilated model mask (simulating
            // FLUX.2 4-step FP8 + AutoencoderKLFlux2 drift).
            let mut bg = [0.0f64; 3];
            let mut n = 0usize;
            for i in 0..hw {
                if req.mask[i] < 0.5 {
                    for c in 0..3 {
                        bg[c] += f64::from(req.rgb_chw[c * hw + i]);
                    }
                    n += 1;
                }
            }
            let bg = bg.map(|s| (s / n.max(1) as f64) as f32);
            let mut out = req.rgb_chw.to_vec();
            for i in 0..hw {
                if req.mask[i] >= 0.5 {
                    for c in 0..3 {
                        out[c * hw + i] = (bg[c] + self.bias_srgb[c]).clamp(0.0, 1.0);
                    }
                }
            }
            Ok(InpaintOutput { rgb_chw: out, width: req.width, height: req.height })
        }
    }

    #[test]
    fn compute_spot_patch_with_view_cancels_provider_color_bias_under_wb_and_exposure() {
        // Dark underexposed, strongly warm pre-WB RAW background + contrasting sign inside mask.
        let bg_pre_wb = [0.07f32, 0.04, 0.015];
        let sign = [0.45f32, 0.35, 0.02];
        let (fw, fh) = (512, 512);
        let mut img = Rgb32f::filled(fw, fh, bg_pre_wb);
        for y in 236..276 {
            for x in 236..276 {
                img.set(x, y, sign);
            }
        }
        let spot = Spot {
            mode: SpotMode::AiRemove,
            points: vec![Point::new(0.5, 0.5)],
            size: 0.06,
            feather: 40.0,
            opacity: 100.0,
            source_offset: None,
            mask: None,
        };
        let ds = DevelopSettings::default();
        let frame = Frame::new(fw, fh, &ds, false);
        let ppl = frame.px_per_long(fw);
        let wb = [[0.65, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 2.2]];
        let provider = BiasedProvider { bias_srgb: [0.03, -0.015, -0.025] };
        let patch = compute_spot_patch(&provider, &img, &frame, ppl, &spot, (Some(wb), 1.5), None).unwrap();

        // Sample the center of the filled spot and apply the live WB matrix as `apply_ai_spot` does.
        let got_pre = patch.sample_norm(0.5, 0.5);
        let apply_wb = |v: [f32; 3]| [wb[0][0] * v[0], wb[1][1] * v[1], wb[2][2] * v[2]];
        let got_wb = apply_wb(got_pre);
        let want_wb = apply_wb(bg_pre_wb);
        for c in 0..3 {
            assert!((got_wb[c] - want_wb[c]).abs() < 0.004, "post-WB patch channel {c} drifted from background: got {got_wb:?} vs want {want_wb:?}");
        }
    }
}
