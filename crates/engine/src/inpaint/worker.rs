//! Background AI Remove worker thread: loads Big-LaMa on demand (GPU via `lightcraft-gpu` wgpu
//! or macOS Metal, CPU fallback), unloads after 10 minutes idle, runs adaptive HDR crop inpainting
//! with boundary pinning and grain matching, and writes `.lcinp` cache files.

use std::panic::AssertUnwindSafe;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::mpsc::{self, RecvTimeoutError};
use std::sync::{Arc, Mutex, PoisonError};
use std::time::{Duration, Instant};

use lightcraft_ai_inpaint::{BigLama, InpaintProvider, InpaintRequest, MAX_SIDE, snapped_size};
use lightcraft_develop::{DevelopSettings, Spot, SpotMode};
use lightcraft_pipeline::spots::{
    AiCompositeCtx, AiPatch, AiPatches, CropTransfer, HealMethod, apply_ai_spot, finish_ai_patch, rasterize_spot_mask, spot_norm_bounds,
};
use lightcraft_pipeline::{RenderRequest, SourceInfo};
use lightcraft_raster::Rgb32f;
use lightcraft_raster::resample::{Filter, resize};

use super::cache;
use crate::activity::TaskGuard;
use crate::media::SourceRef;

/// Unload the model after 10 minutes without requests.
pub const IDLE_UNLOAD: Duration = Duration::from_secs(10 * 60);

/// Context padding factor around the spot bounding box (2.8× gives Big-LaMa rich structural context).
const CONTEXT_SCALE: f64 = 2.8;
/// Minimum padding margin (px) around small spots.
const MIN_MARGIN_PX: usize = 64;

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
    pub epoch: Arc<Mutex<u64>>,
    pub epoch_at: u64,
    pub reply: mpsc::Sender<Outcome>,
    pub _task: Option<TaskGuard>,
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

#[derive(Default)]
pub struct Worker {
    shared: Arc<Shared>,
    tx: Mutex<Option<mpsc::Sender<Job>>>,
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

    pub fn enqueue(&self, job: Job) -> Result<(), String> {
        let mut tx_guard = self.tx.lock().unwrap_or_else(PoisonError::into_inner);
        self.shared.pending.fetch_add(1, Ordering::SeqCst);
        let job = match tx_guard.as_ref() {
            Some(tx) => match tx.send(job) {
                Ok(()) => return Ok(()),
                Err(e) => e.0,
            },
            None => job,
        };
        let (tx, rx) = mpsc::channel::<Job>();
        let shared = self.shared.clone();
        if let Err(e) = std::thread::Builder::new().name("lc-ai-inpaint".into()).spawn(move || run_loop(rx, shared)) {
            self.shared.pending.fetch_sub(1, Ordering::SeqCst);
            return Err(format!("could not start AI Remove worker thread: {e}"));
        }
        *tx_guard = Some(tx.clone());
        if tx.send(job).is_err() {
            self.shared.pending.fetch_sub(1, Ordering::SeqCst);
            return Err("AI Remove worker exited immediately".into());
        }
        Ok(())
    }
}

struct Loaded {
    dir: PathBuf,
    cpu: bool,
    model: Arc<BigLama>,
}

/// Load Big-LaMa from `dir` using GPU when `!cpu` (Metal on macOS, `lightcraft-gpu` wgpu on Windows/Linux),
/// automatically falling back to CPU if the GPU cannot initialize.
pub fn load_model(dir: &Path, cpu: bool) -> Result<(Arc<BigLama>, Option<String>), String> {
    if cpu {
        let m = BigLama::load_cpu(dir).map_err(|e| e.to_string())?;
        return Ok((Arc::new(m), Some(super::CPU_CHOSEN.into())));
    }
    #[cfg(target_os = "macos")]
    {
        if let Some(why) = lightcraft_gpu::env_off_reason() {
            let m = BigLama::load_cpu(dir).map_err(|e| e.to_string())?;
            return Ok((Arc::new(m), Some(why.into())));
        }
        match BigLama::load(dir) {
            Ok(m) => return Ok((Arc::new(m), None)),
            Err(e) => {
                log::warn!("ai-inpaint: Metal load failed ({e}); falling back to CPU");
                let m = BigLama::load_cpu(dir).map_err(|e2| e2.to_string())?;
                return Ok((Arc::new(m), Some(e.to_string())));
            }
        }
    }
    #[cfg(not(target_os = "macos"))]
    {
        let folded = BigLama::open_folded(dir).map_err(|e| e.to_string())?;
        if let Some(why) = lightcraft_gpu::switched_off() {
            let m = BigLama::from_folded(folded, lightcraft_ai_inpaint::Device::Cpu).map_err(|e| e.to_string())?;
            return Ok((Arc::new(m), Some(why)));
        }
        match lightcraft_gpu::inpaint::LamaAccelerator::new(&folded) {
            Ok(accel) => Ok((Arc::new(BigLama::load_accelerated(folded, Box::new(accel))), None)),
            Err(why) => {
                log::warn!("ai-inpaint: GPU accelerator unavailable ({why}); using CPU");
                let m = BigLama::from_folded(folded, lightcraft_ai_inpaint::Device::Cpu).map_err(|e| e.to_string())?;
                Ok((Arc::new(m), Some(why)))
            }
        }
    }
}

fn run_loop(rx: mpsc::Receiver<Job>, shared: Arc<Shared>) {
    let mut loaded: Option<Loaded> = None;
    loop {
        let job = match rx.recv_timeout(IDLE_UNLOAD) {
            Ok(j) => j,
            Err(RecvTimeoutError::Timeout) => {
                if loaded.take().is_some() {
                    shared.loaded.store(false, Ordering::SeqCst);
                    log::info!("ai-inpaint: unloaded idle Big-LaMa model");
                }
                continue;
            }
            Err(RecvTimeoutError::Disconnected) => {
                shared.loaded.store(false, Ordering::SeqCst);
                break;
            }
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
    let mut load_fallback = None;
    if need_load {
        *loaded = None;
        shared.loaded.store(false, Ordering::SeqCst);
        let (model, fb) = load_model(&job.dir, job.cpu)?;
        load_fallback = fb;
        *loaded = Some(Loaded { dir: job.dir.clone(), cpu: job.cpu, model });
        shared.loaded.store(true, Ordering::SeqCst);
    }
    let model = loaded.as_ref().ok_or("model not loaded")?.model.clone();
    let t0 = Instant::now();
    let patch = compute_patch_from_source(model.as_ref(), &job.source, &job.info, &job.settings, job.spot_idx, job.prior_ai.as_deref())?;
    let elapsed_ms = t0.elapsed().as_millis() as u64;
    if let Some(path) = &job.cache_path {
        let _ = cache::write_patch(path, job.key, &patch, &job.epoch, job.epoch_at);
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
) -> Result<AiPatch, String> {
    let spot = settings.spots.get(spot_idx).ok_or("spot index out of bounds")?;
    if spot.mode != SpotMode::AiRemove {
        return Err("spot is not an AI Remove spot".into());
    }
    let decoded = source.load_source()?;
    let src = decoded.image.clone();
    let info = decoded.info_or(info.clone());
    let req = RenderRequest { apply_crop: false, ..RenderRequest::fit(src.width, src.height) };
    let (mut tap, frame, ppl) = lightcraft_pipeline::inpaint_tap(&src, &info, settings, &req);

    // Apply all earlier spots in sequence onto the pre-WB tap so overlapping spots stack cleanly.
    if spot_idx > 0 {
        let method = HealMethod::of(settings);
        let prior_spots = &settings.spots[..spot_idx];
        for (i, sp) in prior_spots.iter().enumerate() {
            if sp.mode == SpotMode::AiRemove {
                if let Some(p) = prior_ai.and_then(|a| a.patches.get(i)).and_then(|p| p.as_deref()) {
                    let ctx = AiCompositeCtx { origin: (0, 0), full_w: tap.width, full_h: tap.height, frame: &frame, ppl, wb: None };
                    apply_ai_spot(&mut tap, &ctx, sp, p);
                }
            } else {
                lightcraft_pipeline::spots::apply(&mut tap, std::slice::from_ref(sp), &frame, ppl, method);
            }
        }
    }
    compute_spot_patch(provider, &tap, &frame, ppl, spot)
}

/// Run adaptive-context HDR crop inpainting on scene-linear Rec.2020 `tap` for one AI Remove `spot`.
pub fn compute_spot_patch(
    provider: &dyn InpaintProvider,
    tap: &Rgb32f,
    frame: &lightcraft_pipeline::geometry::Frame,
    ppl: f64,
    spot: &Spot,
) -> Result<AiPatch, String> {
    let (fw, fh) = (tap.width, tap.height);
    if fw == 0 || fh == 0 {
        return Err("empty photo buffer".into());
    }
    let nb = spot_norm_bounds(spot).ok_or("AI Remove spot has an empty mask")?;
    let sx0 = (nb[0] * fw as f64).floor().clamp(0.0, (fw - 1) as f64) as usize;
    let sy0 = (nb[1] * fh as f64).floor().clamp(0.0, (fh - 1) as f64) as usize;
    let sx1 = (nb[2] * fw as f64).ceil().clamp((sx0 + 1) as f64, fw as f64) as usize;
    let sy1 = (nb[3] * fh as f64).ceil().clamp((sy0 + 1) as f64, fh as f64) as usize;
    let sw = sx1 - sx0;
    let sh = sy1 - sy0;

    // Expand by CONTEXT_SCALE (with MIN_MARGIN_PX floor), clamped to frame.
    let target_w = (((sw as f64) * CONTEXT_SCALE).ceil() as usize).max(sw + 2 * MIN_MARGIN_PX).min(fw);
    let target_h = (((sh as f64) * CONTEXT_SCALE).ceil() as usize).max(sh + 2 * MIN_MARGIN_PX).min(fh);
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
    // Dilate binary mask slightly (2 px) so edge fringes of the object are completely covered.
    let dilated_mask = dilate_mask(&orig_mask, cw, ch, 2);
    let xfer = CropTransfer::measure(&crop, &dilated_mask);

    let (iw, ih) = snapped_size(cw, ch, MAX_SIDE);
    let filled_crop = if cw <= MAX_SIDE && ch <= MAX_SIDE {
        // Native 1:1 sensor resolution: reflect-pad crop to (iw, ih), run Big-LaMa, unpad.
        let padded_img = reflect_pad_rgb(&crop, iw, ih);
        let padded_mask = zero_pad_mask(&dilated_mask, cw, ch, iw, ih);
        let rgb_chw = xfer.encode_chw(&padded_img);
        let out = provider
            .inpaint(&InpaintRequest { rgb_chw: &rgb_chw, mask: &padded_mask, width: iw, height: ih, seed: None })
            .map_err(|e| e.to_string())?;
        let decoded = xfer.decode_chw(&out.rgb_chw, iw, ih);
        extract_crop(&decoded, 0, 0, cw, ch)
    } else {
        // Oversized crop (> 1024 px): downscale with Lanczos3, run Big-LaMa at (iw, ih), upscale back.
        let small_img = resize(&crop, iw, ih, Filter::Lanczos3);
        let small_mask = resample_mask_max(&dilated_mask, cw, ch, iw, ih);
        let rgb_chw = xfer.encode_chw(&small_img);
        let out = provider
            .inpaint(&InpaintRequest { rgb_chw: &rgb_chw, mask: &small_mask, width: iw, height: ih, seed: None })
            .map_err(|e| e.to_string())?;
        let decoded_small = xfer.decode_chw(&out.rgb_chw, iw, ih);
        resize(&decoded_small, cw, ch, Filter::Mitchell)
    };

    let pinned = finish_ai_patch(&crop, &filled_crop, &dilated_mask);
    let rect = [cx0 as f64 / fw as f64, cy0 as f64 / fh as f64, cx1 as f64 / fw as f64, cy1 as f64 / fh as f64];
    Ok(AiPatch { rect, width: cw, height: ch, data: pinned.data })
}

fn extract_crop(img: &Rgb32f, x0: usize, y0: usize, w: usize, h: usize) -> Rgb32f {
    let mut data = Vec::with_capacity(w * h);
    for y in y0..y0 + h {
        let row = y * img.width;
        data.extend_from_slice(&img.data[row + x0..row + x0 + w]);
    }
    Rgb32f { width: w, height: h, data }
}

fn reflect_pad_rgb(src: &Rgb32f, dst_w: usize, dst_h: usize) -> Rgb32f {
    let (sw, sh) = (src.width, src.height);
    let reflect = |i: usize, n: usize| -> usize {
        if i < n {
            i
        } else if n <= 1 {
            0
        } else {
            let over = i - n;
            (n - 1).saturating_sub(over + 1).min(n - 1)
        }
    };
    let mut data = Vec::with_capacity(dst_w * dst_h);
    for y in 0..dst_h {
        let sy = reflect(y, sh);
        for x in 0..dst_w {
            let sx = reflect(x, sw);
            data.push(src.get(sx, sy));
        }
    }
    Rgb32f { width: dst_w, height: dst_h, data }
}

fn zero_pad_mask(src: &[f32], sw: usize, sh: usize, dw: usize, dh: usize) -> Vec<f32> {
    let mut out = vec![0.0f32; dw * dh];
    for y in 0..sh.min(dh) {
        let len = sw.min(dw);
        out[y * dw..y * dw + len].copy_from_slice(&src[y * sw..y * sw + len]);
    }
    out
}

fn dilate_mask(mask: &[f32], w: usize, h: usize, radius: usize) -> Vec<f32> {
    if radius == 0 || w == 0 || h == 0 {
        return mask.to_vec();
    }
    let mut tmp = vec![0.0f32; w * h];
    for y in 0..h {
        for x in 0..w {
            let mut m = 0.0f32;
            let x0 = x.saturating_sub(radius);
            let x1 = (x + radius + 1).min(w);
            for xx in x0..x1 {
                m = m.max(mask[y * w + xx]);
            }
            tmp[y * w + x] = if m >= 0.5 { 1.0 } else { 0.0 };
        }
    }
    let mut out = vec![0.0f32; w * h];
    for y in 0..h {
        let y0 = y.saturating_sub(radius);
        let y1 = (y + radius + 1).min(h);
        for x in 0..w {
            let mut m = 0.0f32;
            for yy in y0..y1 {
                m = m.max(tmp[yy * w + x]);
            }
            out[y * w + x] = m;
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
