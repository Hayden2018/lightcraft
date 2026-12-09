//! Pure-Rust local AI object removal (inpainting) for LightCraft (L3).
//!
//! Phase 1 implements **Big-LaMa** (`FFCResNetGenerator`, Apache-2.0, ~195 MiB) in pure Rust:
//! - CPU execution everywhere via `candle-core` + pure-Rust radix-2 2D RFFT/IRFFT (`fft.rs`).
//! - Metal GPU execution on macOS via `candle-core`'s Metal backend.
//! - Cross-platform GPU execution on Windows DX12 / Linux Vulkan / macOS Metal through the
//!   [`InpaintAccel`] trait implemented in `lightcraft-gpu` (mirroring `BackboneAccel` in
//!   `lightcraft-segment`).
//! - Behind the provider-agnostic [`InpaintProvider`] trait so generative Phase 2 backends can
//!   plug into the same pipeline, `.lcinp` cache, and UI later.
//!
//! Zero `unsafe` code, zero C/C++ runtime dependencies.
#![forbid(unsafe_code)]
#![deny(clippy::unwrap_used, clippy::expect_used, clippy::panic, clippy::unimplemented, clippy::todo, clippy::unreachable)]

#[cfg(not(target_arch = "wasm32"))]
pub mod fetch;
#[cfg(not(target_arch = "wasm32"))]
pub mod fft;
#[cfg(not(target_arch = "wasm32"))]
pub mod lama;
#[cfg(not(target_arch = "wasm32"))]
pub mod weights;

use std::path::{Path, PathBuf};
#[cfg(not(target_arch = "wasm32"))]
use std::sync::{Arc, Mutex, OnceLock, PoisonError};

#[cfg(not(target_arch = "wasm32"))]
pub use candle_core::Device;
#[cfg(not(target_arch = "wasm32"))]
pub use weights::{FoldedBlock, FoldedConv, FoldedConvTranspose, FoldedFfc, FoldedLama, FoldedSpectral, LamaConfig, Weights};

/// Model weights filename inside the Big-LaMa model directory.
pub const WEIGHTS_FILE: &str = "big-lama.safetensors";

/// Maximum side (pixels) for Big-LaMa crops before downscaling.
pub const MAX_SIDE: usize = 1024;

/// Minimum side (pixels) for Big-LaMa crops (bottleneck 8×8).
pub const MIN_SIDE: usize = 64;

#[derive(Debug, thiserror::Error)]
pub enum Error {
    #[error("AI Remove model: {0}")]
    Model(String),
    #[error("AI Remove model files not found in {0} (expected big-lama.safetensors)")]
    Missing(PathBuf),
    #[error("invalid inpaint input: {0}")]
    InvalidInput(String),
    #[cfg(not(target_arch = "wasm32"))]
    #[error(transparent)]
    Candle(#[from] candle_core::Error),
}

pub type Result<T> = std::result::Result<T, Error>;

/// Whether `dir` contains a Big-LaMa weights file.
pub fn is_model_dir(dir: &Path) -> bool {
    dir.join(WEIGHTS_FILE).is_file()
}

/// Snap `(w, h)` upward to valid Big-LaMa power-of-two-bottleneck dimensions in
/// `{64, 128, 256, 512, 1024}`, clamped to `max_side` (default `1024`).
pub fn snapped_size(w: usize, h: usize, max_side: usize) -> (usize, usize) {
    let cap = max_side.clamp(MIN_SIDE, MAX_SIDE);
    let snap = |v: usize| -> usize {
        let mut s = MIN_SIDE;
        while s < v && s * 2 <= cap {
            s *= 2;
        }
        s
    };
    (snap(w), snap(h))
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
    let digest = hasher.finalize();
    let mut hex = String::with_capacity(64);
    for b in digest {
        use std::fmt::Write;
        let _ = write!(&mut hex, "{b:02x}");
    }
    Ok(hex)
}

/// Provider-agnostic inpainting request (sRGB `[0, 1]` CHW + binary mask `[H, W]`).
pub struct InpaintRequest<'a> {
    /// sRGB `[0, 1]` CHW `[3, height, width]`.
    pub rgb_chw: &'a [f32],
    /// Binary mask `[height, width]` (`>= 0.5` = region to inpaint, `< 0.5` = keep).
    pub mask: &'a [f32],
    pub width: usize,
    pub height: usize,
    /// Optional variation seed (ignored by deterministic Phase 1 Big-LaMa; used by generative Phase 2 providers).
    pub seed: Option<u64>,
}

/// Provider-agnostic inpainting output (sRGB `[0, 1]` CHW).
pub struct InpaintOutput {
    pub rgb_chw: Vec<f32>,
    pub width: usize,
    pub height: usize,
}

/// Engine-level abstraction for local (or loopback) AI object removal backends.
///
/// Phase 1 implements [`BigLama`] (`supports_variations() == false`); Phase 2 diffusion backends
/// can implement this trait without touching the pipeline, `.lcinp` cache, or UI.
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
/// GPU accelerator interface for Big-LaMa (implemented by `lightcraft-gpu` using `wgpu` WGSL compute).
pub trait InpaintAccel: Send + Sync {
    /// Execute the full Big-LaMa generator on `input` (`[4, height, width]` CHW:
    /// `[r*(1-m), g*(1-m), b*(1-m), m]`). Returns `[3, height, width]` CHW in `[0, 1]`.
    fn forward(&self, input: &[f32], width: usize, height: usize) -> std::result::Result<Vec<f32>, String>;
    /// Human-readable adapter description for Settings and logs.
    fn device(&self) -> String;
    /// True while LightCraft is shutting down so errors do not trigger CPU fallback during exit.
    fn closing(&self) -> bool {
        false
    }
}

#[cfg(not(target_arch = "wasm32"))]
/// Pack `[3, H, W]` sRGB and `[H, W]` mask into Big-LaMa's `[4, H, W]` input tensor:
/// `channels 0..3 = rgb * (1 - binary_mask)`, `channel 3 = binary_mask`.
pub fn pack_input(rgb_chw: &[f32], mask: &[f32], width: usize, height: usize) -> Result<Vec<f32>> {
    let hw = width.checked_mul(height).ok_or_else(|| Error::InvalidInput("dimensions overflow".into()))?;
    if rgb_chw.len() != hw * 3 || mask.len() != hw {
        return Err(Error::InvalidInput(format!(
            "buffer size mismatch for {width}x{height}: rgb={}, mask={}",
            rgb_chw.len(),
            mask.len()
        )));
    }
    let mut input = vec![0.0f32; hw * 4];
    for c in 0..3 {
        let src = &rgb_chw[c * hw..(c + 1) * hw];
        let dst = &mut input[c * hw..(c + 1) * hw];
        for i in 0..hw {
            let m = if mask[i] >= 0.5 { 1.0f32 } else { 0.0f32 };
            dst[i] = src[i].clamp(0.0, 1.0) * (1.0 - m);
        }
    }
    let m_dst = &mut input[3 * hw..4 * hw];
    for i in 0..hw {
        m_dst[i] = if mask[i] >= 0.5 { 1.0f32 } else { 0.0f32 };
    }
    Ok(input)
}

#[cfg(not(target_arch = "wasm32"))]
/// Loaded Big-LaMa inpainting model with optional external GPU accelerator and automatic CPU fallback.
pub struct BigLama {
    folded: Arc<FoldedLama>,
    device: Device,
    candle_gen: OnceLock<lama::Generator>,
    accel: Mutex<Option<Box<dyn InpaintAccel>>>,
    fallback: Mutex<Option<String>>,
}

#[cfg(not(target_arch = "wasm32"))]
impl BigLama {
    /// Load Big-LaMa from `dir` on [`best_device`] (Metal on macOS, CPU elsewhere).
    pub fn load(dir: &Path) -> Result<Self> {
        Self::load_on(dir, best_device())
    }

    /// Load Big-LaMa from `dir` strictly on CPU.
    pub fn load_cpu(dir: &Path) -> Result<Self> {
        Self::load_on(dir, Device::Cpu)
    }

    /// Load Big-LaMa from `dir` on `device`.
    pub fn load_on(dir: &Path, device: Device) -> Result<Self> {
        let file = dir.join(WEIGHTS_FILE);
        if !file.is_file() {
            return Err(Error::Missing(dir.to_path_buf()));
        }
        let weights = Weights::open(&file)?;
        let folded = Arc::new(FoldedLama::from_weights(&weights)?);
        let generator = lama::Generator::from_folded(&folded, &device)?;
        let cell = OnceLock::new();
        let _ = cell.set(generator);
        Ok(Self { folded, device, candle_gen: cell, accel: Mutex::new(None), fallback: Mutex::new(None) })
    }

    /// Load Big-LaMa with a GPU accelerator (`lightcraft-gpu` wgpu). The Candle CPU generator is
    /// constructed lazily only if the accelerator fails at runtime.
    pub fn load_accelerated(folded: Arc<FoldedLama>, accel: Box<dyn InpaintAccel>) -> Self {
        Self { folded, device: Device::Cpu, candle_gen: OnceLock::new(), accel: Mutex::new(Some(accel)), fallback: Mutex::new(None) }
    }

    /// Construct directly from pre-folded weights on `device` (useful for tests).
    pub fn from_folded(folded: Arc<FoldedLama>, device: Device) -> Result<Self> {
        let generator = lama::Generator::from_folded(&folded, &device)?;
        let cell = OnceLock::new();
        let _ = cell.set(generator);
        Ok(Self { folded, device, candle_gen: cell, accel: Mutex::new(None), fallback: Mutex::new(None) })
    }

    /// Open and fold a checkpoint from a model directory (so callers can pass the folded weights
    /// to an accelerator before calling [`Self::load_accelerated`]).
    pub fn open_folded(dir: &Path) -> Result<Arc<FoldedLama>> {
        let file = dir.join(WEIGHTS_FILE);
        if !file.is_file() {
            return Err(Error::Missing(dir.to_path_buf()));
        }
        let weights = Weights::open(&file)?;
        Ok(Arc::new(FoldedLama::from_weights(&weights)?))
    }

    /// Human-readable name of the active compute device.
    pub fn device_name(&self) -> String {
        if let Some(a) = self.accel.lock().unwrap_or_else(PoisonError::into_inner).as_ref() {
            return a.device();
        }
        match &self.device {
            Device::Cpu => "CPU".into(),
            #[cfg(target_os = "macos")]
            Device::Metal(_) => "Metal GPU".into(),
            _ => format!("{:?}", self.device),
        }
    }

    /// Runtime name (`"wgpu"` or `"candle"`).
    pub fn runtime_name(&self) -> &'static str {
        if self.accel.lock().unwrap_or_else(PoisonError::into_inner).is_some() { "wgpu" } else { "candle" }
    }

    /// Reason the accelerator fell back to CPU, if it did.
    pub fn fallback_reason(&self) -> Option<String> {
        self.fallback.lock().unwrap_or_else(PoisonError::into_inner).clone()
    }

    /// Run raw `[4, height, width]` CHW input through the active backend (with automatic fallback
    /// from GPU accelerator to CPU if an accelerator call fails outside shutdown).
    pub fn forward_packed(&self, input: &[f32], width: usize, height: usize) -> Result<Vec<f32>> {
        lama::validate_input_dims(width, height, input.len())?;
        {
            let mut guard = self.accel.lock().unwrap_or_else(PoisonError::into_inner);
            if let Some(accel) = guard.as_ref() {
                match accel.forward(input, width, height) {
                    Ok(out) => return Ok(out),
                    Err(e) if accel.closing() => return Err(Error::Model(e)),
                    Err(e) => {
                        log::warn!("ai-inpaint: GPU accelerator failed ({e}); falling back to CPU");
                        *self.fallback.lock().unwrap_or_else(PoisonError::into_inner) = Some(e);
                        *guard = None;
                    }
                }
            }
        }
        let generator = match self.candle_gen.get() {
            Some(g) => g,
            None => {
                let g = lama::Generator::from_folded(&self.folded, &self.device)?;
                let _ = self.candle_gen.set(g);
                self.candle_gen.get().ok_or_else(|| Error::Model("failed to initialize CPU generator".into()))?
            }
        };
        generator.forward(input, width, height)
    }
}

#[cfg(not(target_arch = "wasm32"))]
impl InpaintProvider for BigLama {
    fn id(&self) -> &str {
        "big-lama"
    }

    fn supports_variations(&self) -> bool {
        false
    }

    fn inpaint(&self, req: &InpaintRequest<'_>) -> Result<InpaintOutput> {
        let input = pack_input(req.rgb_chw, req.mask, req.width, req.height)?;
        let rgb_chw = self.forward_packed(&input, req.width, req.height)?;
        Ok(InpaintOutput { rgb_chw, width: req.width, height: req.height })
    }
}

#[cfg(test)]
mod tests {
    use super::{BigLama, Device, FoldedLama, InpaintAccel, InpaintProvider, InpaintRequest, LamaConfig, MAX_SIDE, snapped_size, weights};
    use std::sync::Arc;

    #[test]
    fn snapped_size_picks_powers_of_two_bottleneck() {
        assert_eq!(snapped_size(20, 30, MAX_SIDE), (64, 64));
        assert_eq!(snapped_size(64, 100, MAX_SIDE), (64, 128));
        assert_eq!(snapped_size(300, 600, MAX_SIDE), (512, 1024));
        assert_eq!(snapped_size(2000, 1500, MAX_SIDE), (1024, 1024));
    }

    struct FailingAccel;
    impl InpaintAccel for FailingAccel {
        fn forward(&self, _: &[f32], _: usize, _: usize) -> std::result::Result<Vec<f32>, String> {
            Err("simulated GPU error".into())
        }
        fn device(&self) -> String {
            "Mock GPU".into()
        }
    }

    #[test]
    fn provider_falls_back_to_cpu_when_accelerator_errors() {
        let w = weights::synthetic_weights(LamaConfig::TINY_TEST, 99);
        let folded = Arc::new(FoldedLama::from_weights_with_config(&w, LamaConfig::TINY_TEST).unwrap());
        let model = BigLama::load_accelerated(folded, Box::new(FailingAccel));
        assert_eq!(model.id(), "big-lama");
        assert!(!model.supports_variations());
        assert_eq!(model.runtime_name(), "wgpu");

        let (width, height) = (64, 64);
        let rgb = vec![0.4f32; 3 * width * height];
        let mut mask = vec![0.0f32; width * height];
        mask[32 * width + 32] = 1.0;
        let out = model.inpaint(&InpaintRequest { rgb_chw: &rgb, mask: &mask, width, height, seed: None }).unwrap();
        assert_eq!((out.width, out.height, out.rgb_chw.len()), (width, height, 3 * width * height));
        assert_eq!(model.runtime_name(), "candle");
        assert!(model.fallback_reason().is_some_and(|s| s.contains("simulated GPU error")));
        let _ = Device::Cpu;
    }
}
