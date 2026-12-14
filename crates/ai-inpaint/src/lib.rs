//! Pure-Rust local AI object removal (inpainting) for LightCraft (L3).
//!
//! Implements **FLUX.2 [klein] 4B FP8** (4-step distilled, Apache-2.0, Qwen3-free via a 15 MiB
//! precomputed prompt embedding) in pure Rust:
//! - `AutoencoderKLFlux2` + `Flux2Transformer2DModel` (5 double-stream + 20 single-stream MMDiT
//!   blocks, `F8_E4M3` weights) + `FlowMatchEulerDiscreteScheduler` (4 steps).
//! - CPU execution everywhere via `candle-core`, Metal GPU on macOS, and cross-platform GPU
//!   execution on Windows DX12 / Linux Vulkan / macOS Metal via the [`InpaintAccel`] trait
//!   implemented in `lightcraft-gpu`.
//!
//! Zero `unsafe` code, zero Python or C/C++ runtime dependencies.
#![forbid(unsafe_code)]
#![deny(clippy::unwrap_used, clippy::expect_used, clippy::panic, clippy::unimplemented, clippy::todo, clippy::unreachable)]

#[cfg(not(target_arch = "wasm32"))]
pub mod fetch;
#[cfg(not(target_arch = "wasm32"))]
pub mod prefill;
#[cfg(not(target_arch = "wasm32"))]
pub mod scheduler;
#[cfg(not(target_arch = "wasm32"))]
pub mod transformer;
#[cfg(not(target_arch = "wasm32"))]
pub mod vae;
#[cfg(not(target_arch = "wasm32"))]
pub mod weights;

use std::path::{Path, PathBuf};
#[cfg(not(target_arch = "wasm32"))]
use std::sync::{Arc, Mutex, OnceLock, PoisonError};

#[cfg(not(target_arch = "wasm32"))]
pub use candle_core::Device;
#[cfg(not(target_arch = "wasm32"))]
pub use weights::{
    Conv2dW, DoubleBlockW, F32Linear, FP8_E4M3_LUT, Flux2Config, Flux2Weights, Fp8Linear, GroupNormW, LinearBiasW, SingleBlockW, VaeAttnW,
    VaeDownBlockW, VaeResnetW, VaeUpBlockW, VaeWeights, classify_model_file, validate_transformer_header,
};

/// FP8 transformer checkpoint filename inside the FLUX.2-klein model directory.
pub const TRANSFORMER_FILE: &str = "flux-2-klein-4b-fp8.safetensors";
/// `AutoencoderKLFlux2` VAE filename inside the FLUX.2-klein model directory.
pub const VAE_FILE: &str = "vae.safetensors";
/// Precomputed Qwen3 removal prompt embedding filename inside the FLUX.2-klein model directory.
pub const EMBED_FILE: &str = "remove_and_fill.safetensors";

/// Default model inference steps for the 4-step distilled FLUX.2-klein-4B FP8 checkpoint.
pub const DEFAULT_STEPS: usize = 4;
/// Maximum side (pixels) for FLUX.2-klein crops (multiples of 16).
pub const MAX_SIDE: usize = 768;
/// Minimum side (pixels) for FLUX.2-klein crops (multiples of 16).
pub const MIN_SIDE: usize = 128;

#[derive(Debug, thiserror::Error)]
pub enum Error {
    #[error("AI Remove model: {0}")]
    Model(String),
    #[error("AI Remove model files not found in {0} (expected flux-2-klein-4b-fp8.safetensors, vae.safetensors, and remove_and_fill.safetensors)")]
    Missing(PathBuf),
    #[error("invalid inpaint input: {0}")]
    InvalidInput(String),
    #[cfg(not(target_arch = "wasm32"))]
    #[error(transparent)]
    Candle(#[from] candle_core::Error),
}

pub type Result<T> = std::result::Result<T, Error>;

/// Whether `dir` contains all three FLUX.2-klein-4B FP8 model files.
pub fn is_model_dir(dir: &Path) -> bool {
    dir.join(TRANSFORMER_FILE).is_file() && dir.join(VAE_FILE).is_file() && dir.join(EMBED_FILE).is_file()
}

/// Snap `(w, h)` to valid FLUX.2-klein dimensions (multiples of 16, `128..=max_side`) preserving aspect ratio.
pub fn snapped_size(w: usize, h: usize, max_side: usize) -> (usize, usize) {
    let cap = (max_side.clamp(MIN_SIDE, 1024) / 16) * 16;
    let (w, h) = (w.max(1), h.max(1));
    let round16 = |v: f64| -> usize { (((v / 16.0).round() as usize) * 16).clamp(MIN_SIDE, cap) };
    if w >= h {
        let in_w = cap.min(((w.div_ceil(16) * 16).max(MIN_SIDE)).min(cap));
        let in_h = round16(in_w as f64 * (h as f64 / w as f64));
        (in_w, in_h)
    } else {
        let in_h = cap.min(((h.div_ceil(16) * 16).max(MIN_SIDE)).min(cap));
        let in_w = round16(in_h as f64 * (w as f64 / h as f64));
        (in_w, in_h)
    }
}

/// SHA-256 hex digest of a file on disk (streaming, zero large allocations).
pub fn sha256_file(path: &Path) -> std::io::Result<String> {
    use sha2::{Digest, Sha256};
    use std::io::Read;
    let mut f = std::fs::File::open(path)?;
    let mut hasher = Sha256::new();
    let mut buf = [0u8; 64 * 1024];
    loop {
        let n = f.read(&mut buf)?;
        if n == 0 {
            break;
        }
        hasher.update(&buf[..n]);
    }
    Ok(hex_digest(&hasher.finalize()))
}

/// Stream-copy `src` to `dst` while computing its SHA-256 hex digest in a single read pass.
pub fn copy_and_sha256(src: &Path, dst: &Path) -> std::io::Result<String> {
    use sha2::{Digest, Sha256};
    use std::io::{Read, Write};
    let mut reader = std::fs::File::open(src)?;
    let mut writer = std::fs::File::create(dst)?;
    let mut hasher = Sha256::new();
    let mut buf = [0u8; 64 * 1024];
    loop {
        let n = reader.read(&mut buf)?;
        if n == 0 {
            break;
        }
        hasher.update(&buf[..n]);
        writer.write_all(&buf[..n])?;
    }
    writer.flush()?;
    Ok(hex_digest(&hasher.finalize()))
}

fn hex_digest(digest: &[u8]) -> String {
    let mut hex = String::with_capacity(digest.len() * 2);
    for b in digest {
        use std::fmt::Write;
        let _ = write!(&mut hex, "{b:02x}");
    }
    hex
}

/// Provider-agnostic inpainting request (sRGB `[0, 1]` CHW + binary mask `[H, W]`).
pub struct InpaintRequest<'a> {
    /// sRGB `[0, 1]` CHW `[3, height, width]`.
    pub rgb_chw: &'a [f32],
    /// Binary mask `[height, width]` (`>= 0.5` = region to inpaint, `< 0.5` = keep).
    pub mask: &'a [f32],
    pub width: usize,
    pub height: usize,
    /// Variation seed (defaults to `42` when `None`).
    pub seed: Option<u64>,
    /// Optional real-stage progress callback `(done, total)` invoked after VAE encode, each
    /// denoising step, and VAE decode.
    pub on_progress: Option<&'a (dyn Fn(u64, u64) + Send + Sync)>,
}

/// Provider-agnostic inpainting output (sRGB `[0, 1]` CHW).
pub struct InpaintOutput {
    pub rgb_chw: Vec<f32>,
    pub width: usize,
    pub height: usize,
}

/// Engine-level abstraction for local AI object removal backends.
pub trait InpaintProvider: Send + Sync {
    fn id(&self) -> &str;
    fn supports_variations(&self) -> bool;
    fn inpaint(&self, req: &InpaintRequest<'_>) -> Result<InpaintOutput>;
}

#[cfg(not(target_arch = "wasm32"))]
/// Whether [`best_device`] can use a Candle GPU directly (Metal on macOS).
pub const GPU_BUILD: bool = cfg!(target_os = "macos");

#[cfg(not(target_arch = "wasm32"))]
/// Best Candle device: Metal on macOS if available, else CPU.
pub fn best_device() -> Device {
    #[cfg(target_os = "macos")]
    if let Ok(d) = Device::new_metal(0) {
        return d;
    }
    Device::Cpu
}

#[cfg(not(target_arch = "wasm32"))]
/// GPU accelerator interface for FLUX.2-klein-4B FP8 (implemented by `lightcraft-gpu` via `wgpu`).
pub trait InpaintAccel: Send + Sync {
    /// Encode `[3, height, width]` RGB in `[-1, 1]` via `AutoencoderKLFlux2`, returning
    /// patchified + BN-normalized `[N_lat * in_channels]` (`N_lat = (height/16) * (width/16)`).
    fn vae_encode(&self, rgb_chw: &[f32], width: usize, height: usize) -> std::result::Result<Vec<f32>, String>;

    /// Run one `Flux2Transformer2DModel` step on `img_tokens` (`[2 * N_lat, in_channels]`) at
    /// `sigma in [0, 1]`, returning velocity prediction `[N_lat * in_channels]` for the noisy tokens.
    fn transformer_step(&self, img_tokens: &[f32], latent_h: usize, latent_w: usize, sigma: f32) -> std::result::Result<Vec<f32>, String>;

    /// Decode patchified + BN-normalized `[N_lat * in_channels]` via `AutoencoderKLFlux2`,
    /// returning `[3, latent_h * 16, latent_w * 16]` in `[0, 1]`.
    fn vae_decode(&self, latents: &[f32], latent_h: usize, latent_w: usize) -> std::result::Result<Vec<f32>, String>;

    /// Human-readable adapter description for Settings and logs.
    fn device(&self) -> String;

    /// True once LightCraft has started shutting down.
    fn closing(&self) -> bool {
        false
    }
}

#[cfg(not(target_arch = "wasm32"))]
enum CpuSource {
    Loaded(Arc<Flux2Weights>),
    LazyDir(PathBuf),
}

#[cfg(not(target_arch = "wasm32"))]
struct CpuBackend {
    vae: vae::Flux2Vae,
    transformer: transformer::Flux2Transformer,
}

#[cfg(not(target_arch = "wasm32"))]
/// Loaded FLUX.2-klein-4B FP8 inpainting pipeline with optional `wgpu` GPU accelerator and CPU fallback.
pub struct Flux2Klein {
    cfg: Flux2Config,
    device: Device,
    cpu_src: CpuSource,
    cpu: OnceLock<std::result::Result<CpuBackend, String>>,
    accel: Mutex<Option<Box<dyn InpaintAccel>>>,
    accel_device: Option<String>,
    fallback: Mutex<Option<String>>,
    steps: usize,
}

#[cfg(not(target_arch = "wasm32"))]
impl Flux2Klein {
    /// Load weights from `dir` (does not upload to GPU yet).
    pub fn open_weights(dir: &Path) -> Result<Arc<Flux2Weights>> {
        Ok(Arc::new(Flux2Weights::load_dir(dir)?))
    }

    /// Load FLUX.2-klein on [`best_device`] (Metal on macOS, CPU elsewhere).
    pub fn load(dir: &Path) -> Result<Self> {
        let w = Self::open_weights(dir)?;
        Ok(Self::from_weights(w, best_device()))
    }

    /// Load FLUX.2-klein explicitly on CPU.
    pub fn load_cpu(dir: &Path) -> Result<Self> {
        let w = Self::open_weights(dir)?;
        Ok(Self::from_weights(w, Device::Cpu))
    }

    /// Build a CPU/Metal `Flux2Klein` from already-loaded weights.
    pub fn from_weights(weights: Arc<Flux2Weights>, device: Device) -> Self {
        let cfg = weights.config;
        let cpu = OnceLock::new();
        let backend = CpuBackend {
            vae: vae::Flux2Vae::new(cfg, weights.vae.clone(), device.clone()),
            transformer: transformer::Flux2Transformer::new(weights.clone(), device.clone()),
        };
        let _ = cpu.set(Ok(backend));
        Self {
            cfg,
            device,
            cpu_src: CpuSource::Loaded(weights),
            cpu,
            accel: Mutex::new(None),
            accel_device: None,
            fallback: Mutex::new(None),
            steps: DEFAULT_STEPS,
        }
    }

    /// Build a GPU-accelerated `Flux2Klein` backed by `accel`. When `lazy_dir` is `Some`, CPU
    /// weights are NOT retained in system RAM while the GPU holds them (reloaded lazily only if the
    /// GPU fails mid-session).
    pub fn load_accelerated(
        cfg: Flux2Config,
        accel: Box<dyn InpaintAccel>,
        fallback_weights: Option<Arc<Flux2Weights>>,
        lazy_dir: Option<PathBuf>,
    ) -> Self {
        let accel_device = Some(accel.device());
        let cpu_src = match (fallback_weights, lazy_dir) {
            (Some(w), _) => CpuSource::Loaded(w),
            (None, Some(dir)) => CpuSource::LazyDir(dir),
            (None, None) => CpuSource::LazyDir(PathBuf::new()),
        };
        Self {
            cfg,
            device: Device::Cpu,
            cpu_src,
            cpu: OnceLock::new(),
            accel: Mutex::new(Some(accel)),
            accel_device,
            fallback: Mutex::new(None),
            steps: DEFAULT_STEPS,
        }
    }

    /// Override denoising step count (default `4` for distilled FP8).
    pub fn with_steps(mut self, steps: usize) -> Self {
        self.steps = steps.max(1);
        self
    }

    pub fn device_name(&self) -> String {
        if let Some(d) = &self.accel_device
            && self.fallback_reason().is_none()
        {
            return d.clone();
        }
        match &self.device {
            Device::Cpu => "CPU".into(),
            Device::Metal(_) => "Metal GPU".into(),
            Device::Cuda(_) => "CUDA GPU".into(),
        }
    }

    pub fn runtime_name(&self) -> &'static str {
        if self.accel_device.is_some() && self.fallback_reason().is_none() { "wgpu" } else { "candle" }
    }

    pub fn fallback_reason(&self) -> Option<String> {
        self.fallback.lock().unwrap_or_else(PoisonError::into_inner).clone()
    }

    fn cpu_backend(&self) -> Result<&CpuBackend> {
        let res = self.cpu.get_or_init(|| {
            let weights = match &self.cpu_src {
                CpuSource::Loaded(w) => w.clone(),
                CpuSource::LazyDir(dir) => match Flux2Weights::load_dir(dir) {
                    Ok(w) => Arc::new(w),
                    Err(e) => return Err(e.to_string()),
                },
            };
            Ok(CpuBackend {
                vae: vae::Flux2Vae::new(weights.config, weights.vae.clone(), self.device.clone()),
                transformer: transformer::Flux2Transformer::new(weights, self.device.clone()),
            })
        });
        res.as_ref().map_err(|e| Error::Model(e.clone()))
    }

    fn run_flow_match<E>(
        &self,
        pass: FlowPass<'_>,
        encode: impl FnOnce() -> std::result::Result<Vec<f32>, E>,
        mut step: impl FnMut(&[f32], usize, usize, f32) -> std::result::Result<Vec<f32>, E>,
        decode: impl FnOnce(&[f32], usize, usize) -> std::result::Result<Vec<f32>, E>,
    ) -> std::result::Result<Vec<f32>, E> {
        let (width, height) = pass.size;
        let (lh, lw) = (height / 16, width / 16);
        let n_lat = lh * lw;
        let ch = self.cfg.in_channels;
        let report = |done: u64| {
            if let Some(cb) = pass.on_progress {
                cb(done, 100);
            }
        };
        let image_latents = encode()?;
        report(14);
        let sigmas = scheduler::flow_match_sigmas(n_lat, self.steps);
        let noise = scheduler::seeded_randn(pass.seed, n_lat * ch);
        let mut latents = noise.clone();
        let mut combined = vec![0.0f32; 2 * n_lat * ch];
        combined[n_lat * ch..].copy_from_slice(&image_latents);

        for i in 0..self.steps {
            combined[..n_lat * ch].copy_from_slice(&latents);
            let v_pred = step(&combined, lh, lw, sigmas[i])?;
            let dt = sigmas[i + 1] - sigmas[i];
            let s_next = sigmas[i + 1];
            for tok in 0..n_lat {
                let m = pass.mask_lat[tok];
                let inv_m = 1.0 - m;
                let base = tok * ch;
                for c in 0..ch {
                    let k = base + c;
                    let stepped = latents[k] + dt * v_pred[k];
                    let proper = if i + 1 < self.steps { s_next * noise[k] + (1.0 - s_next) * image_latents[k] } else { image_latents[k] };
                    latents[k] = inv_m * proper + m * stepped;
                }
            }
            // Denoising spans 14%..95% proportionally across `self.steps`.
            let pct = 14 + (((i + 1) as u64) * 81) / (self.steps as u64);
            report(pct);
        }
        let out = decode(&latents, lh, lw)?;
        report(100);
        Ok(out)
    }

    fn run_gpu_pass(&self, accel: &dyn InpaintAccel, rgb_neg1_1: &[f32], pass: FlowPass<'_>) -> std::result::Result<Vec<f32>, String> {
        let (w, h) = pass.size;
        self.run_flow_match(
            pass,
            || accel.vae_encode(rgb_neg1_1, w, h),
            |combined, lh, lw, sigma| accel.transformer_step(combined, lh, lw, sigma),
            |latents, lh, lw| accel.vae_decode(latents, lh, lw),
        )
    }

    fn run_cpu_pass(&self, rgb_neg1_1: &[f32], pass: FlowPass<'_>) -> Result<Vec<f32>> {
        let cpu = self.cpu_backend()?;
        let (w, h) = pass.size;
        self.run_flow_match(
            pass,
            || cpu.vae.encode(rgb_neg1_1, w, h),
            |combined, lh, lw, sigma| cpu.transformer.step(combined, lh, lw, sigma),
            |latents, lh, lw| cpu.vae.decode(latents, lh, lw),
        )
    }
}

#[cfg(not(target_arch = "wasm32"))]
#[derive(Clone, Copy)]
struct FlowPass<'a> {
    mask_lat: &'a [f32],
    size: (usize, usize),
    seed: u64,
    on_progress: Option<&'a (dyn Fn(u64, u64) + Send + Sync)>,
}

#[cfg(not(target_arch = "wasm32"))]
/// Bilinearly downsample binary mask `[h, w]` to `[lh, lw]` (matching `Flux2KleinInpaintPipeline`).
fn downsample_mask_bilinear(mask: &[f32], w: usize, h: usize, lw: usize, lh: usize) -> Vec<f32> {
    let mut out = vec![0.0f32; lw * lh];
    for y in 0..lh {
        let sy = ((y as f32 + 0.5) * (h as f32 / lh as f32) - 0.5).clamp(0.0, (h - 1) as f32);
        let y0 = sy.floor() as usize;
        let y1 = (y0 + 1).min(h - 1);
        let fy = sy - y0 as f32;
        for x in 0..lw {
            let sx = ((x as f32 + 0.5) * (w as f32 / lw as f32) - 0.5).clamp(0.0, (w - 1) as f32);
            let x0 = sx.floor() as usize;
            let x1 = (x0 + 1).min(w - 1);
            let fx = sx - x0 as f32;
            let p00 = if mask[y0 * w + x0] >= 0.5 { 1.0 } else { 0.0 };
            let p10 = if mask[y0 * w + x1] >= 0.5 { 1.0 } else { 0.0 };
            let p01 = if mask[y1 * w + x0] >= 0.5 { 1.0 } else { 0.0 };
            let p11 = if mask[y1 * w + x1] >= 0.5 { 1.0 } else { 0.0 };
            let top = p00 + (p10 - p00) * fx;
            let bot = p01 + (p11 - p01) * fx;
            out[y * lw + x] = (top + (bot - top) * fy).clamp(0.0, 1.0);
        }
    }
    out
}

#[cfg(not(target_arch = "wasm32"))]
impl InpaintProvider for Flux2Klein {
    fn id(&self) -> &str {
        "flux2-klein-4b-fp8"
    }

    fn supports_variations(&self) -> bool {
        true
    }

    fn inpaint(&self, req: &InpaintRequest<'_>) -> Result<InpaintOutput> {
        let (w, h) = (req.width, req.height);
        if w == 0 || h == 0 || !w.is_multiple_of(16) || !h.is_multiple_of(16) {
            return Err(Error::InvalidInput(format!("FLUX.2-klein dimensions {w}x{h} must be non-zero multiples of 16")));
        }
        let hw = w * h;
        if req.rgb_chw.len() != 3 * hw || req.mask.len() != hw {
            return Err(Error::InvalidInput("rgb_chw or mask length does not match width*height".into()));
        }

        // Prefill masked region with smooth harmonic interpolation so reference tokens never copy
        // the masked object back into the hole, then map [0, 1] -> [-1, 1] for AutoencoderKLFlux2.
        let prefilled = prefill::prefill_masked_rgb(req.rgb_chw, req.mask, w, h);
        let rgb_neg1_1: Vec<f32> = prefilled.into_iter().map(|v| v.clamp(0.0, 1.0) * 2.0 - 1.0).collect();
        let mask_lat = downsample_mask_bilinear(req.mask, w, h, w / 16, h / 16);
        let seed = req.seed.unwrap_or(42);

        let pass = FlowPass { mask_lat: &mask_lat, size: (w, h), seed, on_progress: req.on_progress };

        // Try GPU accelerator first; automatically fall back to Candle CPU on any GPU error.
        let gpu_try = {
            let mut guard = self.accel.lock().unwrap_or_else(PoisonError::into_inner);
            if let Some(accel) = guard.as_ref() {
                if accel.closing() {
                    return Err(Error::Model("LightCraft is closing".into()));
                }
                match self.run_gpu_pass(accel.as_ref(), &rgb_neg1_1, pass) {
                    Ok(out) => Some(out),
                    Err(why) => {
                        log::warn!("ai-inpaint: GPU failed ({why}); falling back to CPU");
                        *self.fallback.lock().unwrap_or_else(PoisonError::into_inner) = Some(why);
                        *guard = None;
                        if let Some(cb) = req.on_progress {
                            cb(8, 100);
                        }
                        None
                    }
                }
            } else {
                None
            }
        };

        let rgb_chw = match gpu_try {
            Some(out) => out,
            None => self.run_cpu_pass(&rgb_neg1_1, pass)?,
        };
        Ok(InpaintOutput { rgb_chw, width: w, height: h })
    }
}

#[cfg(test)]
mod tests {
    use super::{Flux2Config, Flux2Klein, InpaintProvider, InpaintRequest, snapped_size, weights};
    use candle_core::Device;
    use std::sync::Arc;

    #[test]
    fn snapped_size_preserves_aspect_in_multiples_of_16() {
        assert_eq!(snapped_size(768, 768, 768), (768, 768));
        assert_eq!(snapped_size(1200, 800, 768), (768, 512));
        assert_eq!(snapped_size(300, 200, 768), (304, 208));
        assert_eq!(snapped_size(64, 64, 768), (128, 128));
    }

    #[test]
    fn copy_and_sha256_matches_streaming_digest() {
        let dir = std::env::temp_dir().join(format!("lc-ai-inpaint-copy-{}", std::process::id()));
        let _ = std::fs::create_dir_all(&dir);
        let src = dir.join("src.bin");
        let dst = dir.join("dst.bin");
        let payload: Vec<u8> = (0..150_000usize).map(|i| (i * 31 % 251) as u8).collect();
        std::fs::write(&src, &payload).unwrap();
        let copied_sha = super::copy_and_sha256(&src, &dst).unwrap();
        assert_eq!(std::fs::read(&dst).unwrap(), payload);
        assert_eq!(copied_sha, super::sha256_file(&src).unwrap());
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn synthetic_tiny_flux2_cpu_end_to_end_produces_finite_rgb() {
        let w = Arc::new(weights::synthetic_weights(Flux2Config::TINY_TEST, 7));
        let model = Flux2Klein::from_weights(w, Device::Cpu).with_steps(2);
        let (width, height) = (32, 32);
        let hw = width * height;
        let rgb: Vec<f32> = (0..3 * hw).map(|i| (i % 97) as f32 / 97.0).collect();
        let mut mask = vec![0.0f32; hw];
        for y in 8..24 {
            for x in 8..24 {
                mask[y * width + x] = 1.0;
            }
        }
        let ticks = std::sync::Mutex::new(Vec::<(u64, u64)>::new());
        let on_progress = |done: u64, total: u64| {
            ticks.lock().unwrap().push((done, total));
        };
        let out =
            model.inpaint(&InpaintRequest { rgb_chw: &rgb, mask: &mask, width, height, seed: Some(123), on_progress: Some(&on_progress) }).unwrap();
        assert_eq!(out.rgb_chw.len(), 3 * hw);
        assert!(out.rgb_chw.iter().all(|v| v.is_finite() && *v >= 0.0 && *v <= 1.0));
        let ticks = ticks.into_inner().unwrap();
        // Expect encode + 2 denoising steps + decode = 4 monotonically increasing ticks ending at 100%.
        assert_eq!(ticks.len(), 4);
        assert!(ticks.windows(2).all(|w| w[0].0 < w[1].0 && w[0].1 == w[1].1));
        assert_eq!(ticks.last().copied(), Some((100, 100)));
    }
}
