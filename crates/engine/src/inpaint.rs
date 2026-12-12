//! Local AI object removal (inpainting): FLUX.2-klein-4B FP8 model management, non-destructive
//! `.lcinp` patch caching, background inference queue, and synchronous export generation.
//!
//! Nothing in LightCraft requires the model: without it, AI Remove reports
//! [`crate::ErrorKind::ModelMissing`] with [`crate::AiModel::Flux2Klein`], and every other feature
//! (including renders of photos with already-cached `.lcinp` patches) works normally.

pub mod cache;
#[cfg(feature = "ai-inpaint")]
pub(crate) mod worker;

use std::collections::{HashMap, HashSet};
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex, PoisonError};

use lightcraft_catalog::{Photo, PhotoId};
use lightcraft_develop::{DevelopSettings, SpotMode};
use lightcraft_pipeline::SourceInfo;
use lightcraft_pipeline::spots::{AiPatch, AiPatches};
use lightcraft_preview::Hasher128;

use crate::Session;
#[cfg(feature = "ai-inpaint")]
use crate::activity::Cancel;
use crate::media::{SourceLevel, SourceRef};

/// Combined download size of the pinned FLUX.2-klein-4B FP8 model files (~3.96 GiB).
#[cfg(feature = "ai-inpaint")]
pub const MODEL_BYTES: u64 = lightcraft_ai_inpaint::fetch::TOTAL_MODEL_BYTES;
#[cfg(not(feature = "ai-inpaint"))]
pub const MODEL_BYTES: u64 = 4_070_624_520 + 168_120_878 + 15_729_104;

/// Exact byte length of `flux-2-klein-4b-fp8.safetensors`.
#[cfg(feature = "ai-inpaint")]
const TRANSFORMER_BYTES: u64 = lightcraft_ai_inpaint::fetch::TRANSFORMER_SIZE;
#[cfg(not(feature = "ai-inpaint"))]
const TRANSFORMER_BYTES: u64 = 4_070_624_520;

/// SHA-256 of `flux-2-klein-4b-fp8.safetensors`.
#[cfg(feature = "ai-inpaint")]
pub const MODEL_SHA256: &str = lightcraft_ai_inpaint::fetch::TRANSFORMER_SHA256;
#[cfg(not(feature = "ai-inpaint"))]
pub const MODEL_SHA256: &str = "97ed34fe0567e436200f2faee3939b88f2b5d99f8af2a4dc16532c4245c0ccb6";

/// Model filenames inside the FLUX.2-klein directory.
#[cfg(feature = "ai-inpaint")]
const MODEL_FILES: [&str; 3] = [lightcraft_ai_inpaint::TRANSFORMER_FILE, lightcraft_ai_inpaint::VAE_FILE, lightcraft_ai_inpaint::EMBED_FILE];
#[cfg(not(feature = "ai-inpaint"))]
const MODEL_FILES: [&str; 3] = ["flux-2-klein-4b-fp8.safetensors", "vae.safetensors", "remove_and_fill.safetensors"];
/// Licence name shown before downloading.
pub const LICENSE_NAME: &str = "Apache-2.0 (FLUX.2-klein-4B)";
pub const LICENSE_URL: &str = "https://huggingface.co/black-forest-labs/FLUX.2-klein-4b-fp8/blob/main/LICENSE";
/// Prefix for missing-model errors (frontends match [`crate::ErrorKind::ModelMissing`]).
pub const NOT_INSTALLED: &str = "The AI Remove model (FLUX.2-klein-4B FP8) is not installed";
/// Reported in `inpaint.model.status` → `backend.fallback` when CPU is selected in Settings.
pub const CPU_CHOSEN: &str = "the CPU is chosen in Settings (AI Remove)";
/// Number of patches kept in RAM.
const IN_MEMORY: usize = 32;
/// Maximum size accepted by `inpaint.model.install`.
#[cfg(feature = "ai-inpaint")]
const MAX_MODEL_BYTES: u64 = 6 << 30;

/// Where AI Remove runs (Settings ▸ Performance ▸ AI Remove; `inpaint.settings {runOn}`).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum RunOn {
    #[default]
    Auto,
    Cpu,
}

impl RunOn {
    pub fn parse(name: &str) -> Option<Self> {
        match name {
            "auto" => Some(Self::Auto),
            "cpu" => Some(Self::Cpu),
            _ => None,
        }
    }

    pub fn name(self) -> &'static str {
        match self {
            Self::Auto => "auto",
            Self::Cpu => "cpu",
        }
    }
}

#[derive(Default, serde::Serialize, serde::Deserialize)]
#[serde(default, rename_all = "camelCase")]
struct Settings {
    run_on: Option<String>,
}

/// Download progress status (also available without the `ai-inpaint` feature).
pub use crate::download::DownloadStatus;

/// What [`Session::inpaint_poll`] did on this frame.
#[derive(Debug, Default)]
pub struct Polled {
    pub changed: bool,
    pub messages: Vec<String>,
}

/// What a render job needs for AI Remove spots (`RenderJob::ai_inpaint`).
#[derive(Clone)]
pub enum ForRender {
    Ready(Arc<AiPatches>),
    Make(Box<ExportRecipe>),
}

impl ForRender {
    pub fn key(&self) -> u64 {
        match self {
            Self::Ready(p) => p.key,
            Self::Make(r) => r.key,
        }
    }

    /// Resolve all AI Remove patches for this render (instant for `Ready`, synchronous FLUX.2-klein build for `Make`).
    pub fn resolve(&self) -> Result<Arc<AiPatches>, String> {
        match self {
            Self::Ready(p) => Ok(p.clone()),
            Self::Make(r) => r.make(),
        }
    }
}

/// Detached recipe for building missing AI Remove patches synchronously during export.
#[derive(Clone)]
pub struct ExportRecipe {
    pub key: u64,
    pub dir: PathBuf,
    pub cpu: bool,
    pub source: SourceRef,
    pub info: SourceInfo,
    pub settings: Arc<DevelopSettings>,
    pub spot_keys: Vec<Option<(u64, Option<PathBuf>)>>,
    pub ready: Vec<Option<Arc<AiPatch>>>,
    pub epoch: Arc<Mutex<u64>>,
    pub epoch_at: u64,
}

impl ExportRecipe {
    #[cfg(feature = "ai-inpaint")]
    fn make(&self) -> Result<Arc<AiPatches>, String> {
        let (model, _) = worker::load_model(&self.dir, self.cpu)?;
        let mut patches = self.ready.clone();
        for (idx, entry) in self.spot_keys.iter().enumerate() {
            let Some((key, cache_path)) = entry else { continue };
            if patches.get(idx).and_then(|p| p.as_ref()).is_some() {
                continue;
            }
            let prior = Arc::new(AiPatches { key: *key, patches: patches.clone() });
            let patch = worker::compute_patch_from_source(model.as_ref(), &self.source, &self.info, &self.settings, idx, Some(&prior))?;
            if let Some(path) = cache_path {
                let _ = cache::write_patch(path, *key, &patch, &self.epoch, self.epoch_at);
            }
            if let Some(slot) = patches.get_mut(idx) {
                *slot = Some(Arc::new(patch));
            }
        }
        Ok(Arc::new(AiPatches { key: self.key, patches }))
    }

    #[cfg(not(feature = "ai-inpaint"))]
    fn make(&self) -> Result<Arc<AiPatches>, String> {
        Err("this build of LightCraft does not include local AI Remove inference".into())
    }
}

/// Session-owned AI Remove state.
pub struct Inpainter {
    /// Directory containing FLUX.2-klein model files (`<config>/models/flux2-klein` in desktop app).
    pub dir: Option<PathBuf>,
    /// Optional user mirror list (`<config>/models/inpaint-mirrors.txt`).
    pub mirrors_file: Option<PathBuf>,
    /// Settings file storing [`RunOn`] (`<config>/models/inpaint-settings.json`).
    pub settings_file: Option<PathBuf>,
    run_on: RunOn,
    /// Run inference in the background (desktop app) vs synchronously (CLI, MCP, tests).
    pub background: bool,
    /// Cached model file identity tag (`sha256` or file length+mtime fallback).
    model_tag: Option<(PathBuf, u64, String)>,
    ready: Vec<(u64, Arc<AiPatch>)>,
    in_flight: HashSet<u64>,
    failed: HashMap<u64, String>,
    epoch: Arc<Mutex<u64>>,
    pub generation: u64,
    #[cfg(feature = "ai-inpaint")]
    worker: worker::Worker,
    #[cfg(feature = "ai-inpaint")]
    download: crate::download::Downloader,
    #[cfg(feature = "ai-inpaint")]
    results: (std::sync::mpsc::Sender<worker::Outcome>, std::sync::mpsc::Receiver<worker::Outcome>),
}

impl Default for Inpainter {
    fn default() -> Self {
        Self {
            dir: None,
            mirrors_file: None,
            settings_file: None,
            run_on: RunOn::Auto,
            background: false,
            model_tag: None,
            ready: Vec::new(),
            in_flight: HashSet::new(),
            failed: HashMap::new(),
            epoch: Arc::new(Mutex::new(1)),
            generation: 0,
            #[cfg(feature = "ai-inpaint")]
            worker: worker::Worker::default(),
            #[cfg(feature = "ai-inpaint")]
            download: crate::download::Downloader::default(),
            #[cfg(feature = "ai-inpaint")]
            results: std::sync::mpsc::channel(),
        }
    }
}

impl Inpainter {
    /// Whether this build includes local FLUX.2-klein inference.
    pub const AVAILABLE: bool = cfg!(feature = "ai-inpaint");

    pub fn run_on(&self) -> RunOn {
        self.run_on
    }

    pub fn load_settings(&mut self) {
        let read = self.settings_file.as_deref().and_then(|f| crate::denoise::read_capped(f, 4096));
        let st: Settings = read.and_then(|b| serde_json::from_slice(&b).ok()).unwrap_or_default();
        self.run_on = st.run_on.as_deref().and_then(RunOn::parse).unwrap_or_default();
    }

    pub fn set_run_on(&mut self, run_on: RunOn) -> Result<(), String> {
        if let Some(f) = &self.settings_file {
            if let Some(parent) = f.parent() {
                std::fs::create_dir_all(parent).map_err(|e| format!("could not create {}: {e}", parent.display()))?;
            }
            let st = Settings { run_on: Some(run_on.name().to_string()) };
            crate::denoise::write_atomic(f, &serde_json::to_vec_pretty(&st).map_err(|e| e.to_string())?)?;
        }
        self.run_on = run_on;
        Ok(())
    }

    pub fn installed(&self) -> bool {
        #[cfg(feature = "ai-inpaint")]
        if let Some(dir) = &self.dir {
            return lightcraft_ai_inpaint::is_model_dir(dir);
        }
        false
    }

    pub fn busy(&self) -> bool {
        #[cfg(feature = "ai-inpaint")]
        return self.worker.pending() > 0 || !self.in_flight.is_empty();
        #[cfg(not(feature = "ai-inpaint"))]
        false
    }

    pub fn loaded(&self) -> bool {
        #[cfg(feature = "ai-inpaint")]
        return self.worker.loaded();
        #[cfg(not(feature = "ai-inpaint"))]
        false
    }

    pub fn backend(&self) -> serde_json::Value {
        #[cfg(feature = "ai-inpaint")]
        {
            let mut b = self.worker.backend();
            if b.device.is_none() {
                b.fallback = match self.run_on {
                    RunOn::Cpu => Some(CPU_CHOSEN.into()),
                    RunOn::Auto if cfg!(target_os = "macos") => lightcraft_gpu::env_off_reason().map(Into::into),
                    RunOn::Auto => lightcraft_gpu::switched_off(),
                };
            }
            serde_json::to_value(b).unwrap_or_default()
        }
        #[cfg(not(feature = "ai-inpaint"))]
        serde_json::Value::Null
    }

    pub fn mirrors(&self) -> Vec<String> {
        #[cfg(feature = "ai-inpaint")]
        {
            let env = std::env::var(lightcraft_ai_inpaint::fetch::MIRRORS_ENV).ok();
            lightcraft_ai_inpaint::fetch::mirrors(env.as_deref(), self.mirrors_file.as_deref())
        }
        #[cfg(not(feature = "ai-inpaint"))]
        Vec::new()
    }

    pub fn download_status(&self) -> DownloadStatus {
        #[cfg(feature = "ai-inpaint")]
        {
            self.download.status()
        }
        #[cfg(not(feature = "ai-inpaint"))]
        DownloadStatus::default()
    }

    pub fn cancel_download(&self) -> bool {
        #[cfg(feature = "ai-inpaint")]
        return self.download.cancel();
        #[cfg(not(feature = "ai-inpaint"))]
        false
    }

    /// Typed missing-model error naming the required FLUX.2-klein files and configured folder.
    pub(crate) fn missing_model_error(&self) -> crate::EngineError {
        let dir_hint = self.dir.as_ref().map(|d| d.display().to_string()).unwrap_or_default();
        crate::EngineError::ModelMissing {
            model: crate::AiModel::Flux2Klein,
            msg: format!(
                "{NOT_INSTALLED}. Place {}, {}, and {} (~3.96 GiB, {LICENSE_NAME}) in {dir_hint}.",
                MODEL_FILES[0], MODEL_FILES[1], MODEL_FILES[2]
            ),
        }
    }

    /// Stable model tag used in `.lcinp` cache keys (recomputed if the transformer file size changes).
    pub(crate) fn model_tag(&mut self) -> String {
        let Some(dir) = &self.dir else { return "flux2-klein".into() };
        let file = dir.join(MODEL_FILES[0]);
        let len = std::fs::metadata(&file).map(|m| m.len()).unwrap_or(0);
        if len == 0 {
            return "flux2-klein".into();
        }
        if let Some((p, l, tag)) = &self.model_tag
            && p == &file
            && *l == len
        {
            return tag.clone();
        }
        let tag = if len == TRANSFORMER_BYTES {
            MODEL_SHA256.to_string()
        } else {
            #[cfg(feature = "ai-inpaint")]
            {
                lightcraft_ai_inpaint::sha256_file(&file).unwrap_or_else(|_| format!("len-{len}"))
            }
            #[cfg(not(feature = "ai-inpaint"))]
            {
                format!("len-{len}")
            }
        };
        self.model_tag = Some((file, len, tag.clone()));
        tag
    }

    pub(crate) fn keep(&mut self, key: u64, patch: Arc<AiPatch>) {
        if let Some(pos) = self.ready.iter().position(|(k, _)| *k == key) {
            self.ready.remove(pos);
        }
        self.ready.push((key, patch));
        while self.ready.len() > IN_MEMORY {
            self.ready.remove(0);
        }
    }

    pub(crate) fn get_mem(&mut self, key: u64) -> Option<Arc<AiPatch>> {
        let pos = self.ready.iter().position(|(k, _)| *k == key)?;
        let item = self.ready.remove(pos);
        self.ready.push(item.clone());
        Some(item.1)
    }

    pub(crate) fn clear_mem(&mut self) {
        self.ready.clear();
        self.failed.clear();
        self.in_flight.clear();
        self.model_tag = None;
        let mut e = self.epoch.lock().unwrap_or_else(PoisonError::into_inner);
        *e = e.wrapping_add(1);
        self.generation = self.generation.wrapping_add(1);
    }

    pub fn cached_count(&self) -> usize {
        self.ready.len()
    }
}

impl Session {
    fn inpaint_cache_dir(&self) -> Option<PathBuf> {
        self.library.as_ref().map(|l| l.dir.join(cache::DIR))
    }

    fn inpaint_patch_path(&self, key: u64) -> Option<PathBuf> {
        self.inpaint_cache_dir().map(|d| d.join(format!("{key:016x}.lcinp")))
    }

    fn inpaint_get(&mut self, key: u64) -> Option<Arc<AiPatch>> {
        if let Some(p) = self.inpainter.get_mem(key) {
            return Some(p);
        }
        let path = self.inpaint_patch_path(key)?;
        let patch = Arc::new(cache::read_patch(&path, key)?);
        self.inpainter.keep(key, patch.clone());
        Some(patch)
    }

    /// Salt mixed into view/thumbnail cache keys when ready AI Remove patches exist in memory for `p`.
    pub(crate) fn inpaint_salt(&self, p: &Photo) -> u64 {
        if !p.develop.spots.iter().any(|sp| sp.mode == SpotMode::AiRemove) {
            return 0;
        }
        let tag = self.inpainter.model_tag.as_ref().map_or("flux2-klein", |(_, _, t)| t.as_str());
        let mut h = Hasher128::new();
        let mut any = false;
        for (i, sp) in p.develop.spots.iter().enumerate() {
            if sp.mode == SpotMode::AiRemove {
                let k = cache::spot_key(p, &p.develop, i, tag);
                if self.inpainter.ready.iter().any(|(rk, _)| *rk == k) {
                    h.u64(k);
                    any = true;
                }
            }
        }
        if any { h.finish().0 as u64 | 1 } else { 0 }
    }

    /// Resolve AI Remove patches for a render or export of `p` with `settings`.
    ///
    /// When `make == false` (interactive previews/loupe/thumbnails), returns whatever patches are
    /// ready without blocking. When `make == true` (exports), missing patches either build
    /// synchronously with the installed model or return an explicit missing-model error (never
    /// silently exporting unedited pixels).
    pub(crate) fn inpaint_for_render(&mut self, p: &Photo, settings: &DevelopSettings, make: bool) -> Result<Option<ForRender>, String> {
        if !settings.spots.iter().any(|sp| sp.mode == SpotMode::AiRemove) {
            return Ok(None);
        }
        let tag = self.inpainter.model_tag();
        let mut patches: Vec<Option<Arc<AiPatch>>> = Vec::with_capacity(settings.spots.len());
        let mut spot_keys: Vec<Option<(u64, Option<PathBuf>)>> = Vec::with_capacity(settings.spots.len());
        let mut missing = false;
        let mut any_ready = false;
        let mut h = Hasher128::new();
        for (i, sp) in settings.spots.iter().enumerate() {
            if sp.mode == SpotMode::AiRemove {
                let k = cache::spot_key(p, settings, i, &tag);
                let path = self.inpaint_patch_path(k);
                spot_keys.push(Some((k, path)));
                if let Some(patch) = self.inpaint_get(k) {
                    h.u64(k);
                    patches.push(Some(patch));
                    any_ready = true;
                } else {
                    missing = true;
                    patches.push(None);
                }
            } else {
                spot_keys.push(None);
                patches.push(None);
            }
        }
        let combined_key = h.finish().0 as u64 | 1;
        if !missing {
            return Ok(Some(ForRender::Ready(Arc::new(AiPatches { key: combined_key, patches }))));
        }
        if !make {
            return Ok(any_ready.then(|| ForRender::Ready(Arc::new(AiPatches { key: combined_key, patches }))));
        }
        if !Inpainter::AVAILABLE {
            return Err(format!("{}: this build of LightCraft cannot generate missing AI Remove patches", p.file_name));
        }
        if !self.inpainter.installed() {
            return Err(format!("{}: {NOT_INSTALLED}; download or install it before exporting AI Remove edits", p.file_name));
        }
        let dir = self.inpainter.dir.clone().ok_or_else(|| format!("{}: no AI Remove model folder configured", p.file_name))?;
        let epoch_at = *self.inpainter.epoch.lock().unwrap_or_else(PoisonError::into_inner);
        let recipe = ExportRecipe {
            key: combined_key,
            dir,
            cpu: self.inpainter.run_on == RunOn::Cpu,
            source: self.media.source_ref_uncached(p, SourceLevel::Full),
            info: crate::media::source_info(p),
            settings: Arc::new(settings.clone()),
            spot_keys,
            ready: patches,
            epoch: self.inpainter.epoch.clone(),
            epoch_at,
        };
        Ok(Some(ForRender::Make(Box::new(recipe))))
    }

    /// Clear every cached `.lcinp` file in the library and in memory.
    pub fn inpaint_clear_cache(&mut self) -> (usize, u64) {
        self.inpainter.clear_mem();
        let Some(dir) = self.inpaint_cache_dir() else { return (0, 0) };
        let mut files = 0usize;
        let mut bytes = 0u64;
        if let Ok(entries) = std::fs::read_dir(&dir) {
            for e in entries.flatten() {
                let p = e.path();
                if p.extension().and_then(|x| x.to_str()) == Some("lcinp") {
                    bytes += e.metadata().map(|m| m.len()).unwrap_or(0);
                    if std::fs::remove_file(&p).is_ok() {
                        files += 1;
                    }
                }
            }
        }
        (files, bytes)
    }

    /// Clear failure state for the active photo's AI Remove spots so they can retry.
    pub fn inpaint_retry_active(&mut self) {
        self.inpainter.failed.clear();
    }

    /// Start downloading FLUX.2-klein-4B FP8 model files in the background after user consent.
    pub fn inpaint_start_download(&mut self) -> Result<bool, String> {
        #[cfg(not(feature = "ai-inpaint"))]
        {
            Err("AI Remove is not available in this build".into())
        }
        #[cfg(feature = "ai-inpaint")]
        {
            if self.inpainter.installed() {
                return Ok(false);
            }
            let dir = self.inpainter.dir.clone().ok_or("no folder is configured for the AI Remove model")?;
            let mirrors = self.inpainter.mirrors();
            if mirrors.is_empty() {
                return Err("no download mirror is configured for the AI Remove model".into());
            }
            self.inpainter.download.start(crate::download::StartSpec {
                thread_name: "lc-inpaint-dl",
                log_label: "FLUX.2-klein",
                files: lightcraft_ai_inpaint::fetch::FLUX2_KLEIN_FILES,
                mirrors,
                dir,
                opts: lightcraft_ai_inpaint::fetch::options(),
                activity: &self.activity,
                detail: "Downloading AI Remove model (FLUX.2-klein-4B FP8)",
            })
        }
    }

    /// Install a local FLUX.2-klein `.safetensors` file (transformer, VAE, or prompt embedding)
    /// after verifying its safetensors header without reading all 4 GB into memory.
    pub fn inpaint_install_file(&mut self, src: &Path) -> Result<String, String> {
        #[cfg(not(feature = "ai-inpaint"))]
        {
            let _ = src;
            Err("AI Remove is not available in this build".into())
        }
        #[cfg(feature = "ai-inpaint")]
        {
            let dir = self.inpainter.dir.clone().ok_or("no folder is configured for the AI Remove model")?;
            let meta = std::fs::metadata(src).map_err(|e| format!("{}: {e}", src.display()))?;
            if meta.len() == 0 || meta.len() > MAX_MODEL_BYTES {
                return Err(format!("{} is not a valid FLUX.2-klein weights file (size {} B)", src.display(), meta.len()));
            }
            let target_name = lightcraft_ai_inpaint::classify_model_file(src).map_err(|e| format!("not a FLUX.2-klein model file: {e}"))?;
            let sha = lightcraft_ai_inpaint::sha256_file(src).map_err(|e| e.to_string())?;
            std::fs::create_dir_all(&dir).map_err(|e| e.to_string())?;
            let dst = dir.join(target_name);
            let tmp = dir.join(format!("installing-{}.tmp", std::process::id()));
            std::fs::copy(src, &tmp).map_err(|e| e.to_string())?;
            if let Err(e) = std::fs::rename(&tmp, &dst) {
                let _ = std::fs::remove_file(&tmp);
                return Err(e.to_string());
            }
            self.inpainter.model_tag = None;
            self.inpainter.failed.clear();
            Ok(sha)
        }
    }

    /// Remove the installed FLUX.2-klein model files (existing `.lcinp` patches stay cached).
    pub fn inpaint_remove_model(&mut self) -> Result<bool, String> {
        let Some(dir) = &self.inpainter.dir else { return Ok(false) };
        let mut removed = false;
        for name in MODEL_FILES {
            let file = dir.join(name);
            if file.is_file() {
                std::fs::remove_file(&file).map_err(|e| e.to_string())?;
                removed = true;
            }
        }
        if removed {
            self.inpainter.model_tag = None;
        }
        Ok(removed)
    }

    /// Ensure an AI Remove spot's patch is built: in background mode queues it on the worker;
    /// in synchronous mode (CLI/MCP/tests) computes it immediately and stores it in cache.
    pub fn inpaint_schedule_or_run(&mut self, id: PhotoId, spot_idx: usize) -> Result<bool, crate::EngineError> {
        if !Inpainter::AVAILABLE {
            return Err(crate::EngineError::Other("AI Remove is not available in this build".into()));
        }
        if !self.inpainter.installed() {
            return Err(self.inpainter.missing_model_error());
        }
        #[cfg(feature = "ai-inpaint")]
        {
            let p = self.catalog.photo(id).ok_or_else(|| crate::EngineError::Other("no such photo".into()))?.clone();
            let settings = p.develop.clone();
            let tag = self.inpainter.model_tag();
            let key = cache::spot_key(&p, &settings, spot_idx, &tag);
            if self.inpaint_get(key).is_some() {
                return Ok(true);
            }
            let dir = self.inpainter.dir.clone().ok_or_else(|| crate::EngineError::Other("no AI Remove model folder".into()))?;
            let prior_ai = self.inpaint_for_render(&p, &settings, false).ok().flatten().and_then(|f| match f {
                ForRender::Ready(a) => Some(a),
                ForRender::Make(_) => None,
            });
            let epoch_at = *self.inpainter.epoch.lock().unwrap_or_else(PoisonError::into_inner);
            let cache_path = self.inpaint_patch_path(key);
            if !self.inpainter.background {
                let (model, _) = worker::load_model(&dir, self.inpainter.run_on == RunOn::Cpu).map_err(crate::EngineError::Other)?;
                let source = self.media.source_ref(&p, SourceLevel::Full);
                let info = crate::media::source_info(&p);
                let patch = worker::compute_patch_from_source(model.as_ref(), &source, &info, &settings, spot_idx, prior_ai.as_deref())
                    .map_err(crate::EngineError::Other)?;
                if let Some(path) = &cache_path {
                    let _ = cache::write_patch(path, key, &patch, &self.inpainter.epoch, epoch_at);
                }
                self.inpainter.keep(key, Arc::new(patch));
                self.inpainter.generation = self.inpainter.generation.wrapping_add(1);
                return Ok(true);
            }
            if self.inpainter.in_flight.contains(&key) {
                return Ok(false);
            }
            let task = self.activity.start("inpaint", "AI Remove", Cancel::No);
            let job = worker::Job {
                spot_idx,
                key,
                dir,
                cpu: self.inpainter.run_on == RunOn::Cpu,
                source: self.media.source_ref(&p, SourceLevel::Full),
                info: crate::media::source_info(&p),
                settings,
                prior_ai,
                cache_path,
                epoch: self.inpainter.epoch.clone(),
                epoch_at,
                reply: self.inpainter.results.0.clone(),
                _task: Some(task),
            };
            self.inpainter.worker.enqueue(job).map_err(crate::EngineError::Other)?;
            self.inpainter.in_flight.insert(key);
            Ok(false)
        }
        #[cfg(not(feature = "ai-inpaint"))]
        {
            let _ = (id, spot_idx);
            Err(crate::EngineError::Other("AI Remove is not available in this build".into()))
        }
    }

    /// Advance background AI Remove jobs and queue missing patches for the active photo (called per frame by UI).
    pub fn inpaint_poll(&mut self) -> Polled {
        #[cfg(feature = "ai-inpaint")]
        {
            let mut polled = Polled::default();
            while let Ok(out) = self.inpainter.results.1.try_recv() {
                self.inpainter.in_flight.remove(&out.key);
                match out.result {
                    Ok(patch) => {
                        self.inpainter.failed.remove(&out.key);
                        self.inpainter.keep(out.key, Arc::new(patch));
                        self.inpainter.generation = self.inpainter.generation.wrapping_add(1);
                        polled.changed = true;
                    }
                    Err(e) => {
                        self.inpainter.failed.insert(out.key, e.clone());
                        polled.messages.push(format!("AI Remove failed: {e}"));
                    }
                }
            }
            // Queue the first missing AI Remove spot on the active photo when idle and model is installed.
            if self.inpainter.background
                && self.interaction.is_none()
                && self.inpainter.installed()
                && self.inpainter.in_flight.is_empty()
                && let Some(id) = self.active()
                && let Some(p) = self.catalog.photo(id).cloned()
            {
                let tag = self.inpainter.model_tag();
                for (i, sp) in p.develop.spots.iter().enumerate() {
                    if sp.mode != SpotMode::AiRemove {
                        continue;
                    }
                    let k = cache::spot_key(&p, &p.develop, i, &tag);
                    if self.inpaint_get(k).is_none() && !self.inpainter.failed.contains_key(&k) {
                        let _ = self.inpaint_schedule_or_run(id, i);
                        break;
                    }
                }
            }
            polled
        }
        #[cfg(not(feature = "ai-inpaint"))]
        Polled::default()
    }
}

#[cfg(test)]
mod tests {
    use std::path::PathBuf;
    use std::sync::Arc;

    use lightcraft_catalog::{Op, Photo, Source};
    use lightcraft_develop::{Spot, SpotMode};
    use lightcraft_geom::Point;
    use lightcraft_pipeline::{OutputDepth, OutputSpace};
    use lightcraft_raster::Rgb32f;
    use serde_json::json;

    use crate::{AiModel, ErrorKind, Selection, Session, SourceLevel};

    struct TempDir(PathBuf);

    impl TempDir {
        fn new(tag: &str) -> Self {
            Self(crate::tests_xmp::temp_dir(tag))
        }

        fn path(&self) -> &std::path::Path {
            &self.0
        }
    }

    impl Drop for TempDir {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.0);
        }
    }

    fn demo_session(dir: &std::path::Path) -> (Session, lightcraft_catalog::PhotoId) {
        let mut s = Session::new();
        s.inpainter.dir = Some(dir.join("flux2-klein"));
        s.inpainter.settings_file = Some(dir.join("inpaint-settings.json"));
        let id = s.catalog.alloc_photo_id();
        s.catalog
            .apply(Op::AddPhoto { photo: Box::new(Photo::new(id, Source::Demo { scene: 0 }, "test.jpg", "JPEG", 64, 64, "2026-12-10T00:00:00")) })
            .unwrap();
        s.selection = Selection::single(id);
        for level in [SourceLevel::Thumb, SourceLevel::Preview, SourceLevel::Full] {
            s.media.insert(id, level, Arc::new(Rgb32f::filled(64, 64, [0.3, 0.3, 0.3])));
        }
        (s, id)
    }

    #[test]
    fn inpaint_commands_status_settings_consent_and_missing_model() {
        let tmp = TempDir::new("inpaint-cmd");
        let (mut s, id) = demo_session(tmp.path());

        let status = s.execute("inpaint.model.status", &json!({})).unwrap();
        assert_eq!(status["installed"], false);
        assert_eq!(status["runOn"], "auto");
        assert_eq!(status["license"], super::LICENSE_NAME);

        // Settings roundtrip and invalid rejection
        assert_eq!(s.execute("inpaint.settings", &json!({"runOn": "cpu"})).unwrap()["runOn"], "cpu");
        assert!(s.execute("inpaint.settings", &json!({"runOn": "tpu"})).is_err());
        s.inpainter.run_on = super::RunOn::Auto;
        s.inpainter.load_settings();
        assert_eq!(s.inpainter.run_on(), super::RunOn::Cpu);

        // Download refuses without explicit acknowledgement
        assert!(s.execute("inpaint.model.download", &json!({})).is_err());
        assert!(s.execute("inpaint.model.install", &json!({"path": "nope.safetensors"})).is_err());

        // Missing model returns typed ModelMissing(Flux2Klein) and leaves photo unchanged
        let err = s.execute("spot.aiRemove", &json!({"points": [[0.5, 0.5]]})).unwrap_err();
        if super::Inpainter::AVAILABLE {
            assert_eq!(err.kind(), ErrorKind::ModelMissing(AiModel::Flux2Klein));
        }
        assert!(s.develop_of(id).unwrap().spots.is_empty());

        let err2 = s.execute("spot.add", &json!({"mode": "airemove", "points": [[0.5, 0.5]]})).unwrap_err();
        if super::Inpainter::AVAILABLE {
            assert_eq!(err2.kind(), ErrorKind::ModelMissing(AiModel::Flux2Klein));
        }
        assert!(s.develop_of(id).unwrap().spots.is_empty());
    }

    #[test]
    fn export_refuses_ai_remove_without_patch_or_model() {
        let tmp = TempDir::new("inpaint-exp");
        let (mut s, id) = demo_session(tmp.path());
        let mut d = (*s.develop_of(id).unwrap()).clone();
        d.spots.push(Spot {
            mode: SpotMode::AiRemove,
            points: vec![Point::new(0.5, 0.5)],
            size: 0.05,
            feather: 25.0,
            opacity: 100.0,
            source_offset: None,
            mask: None,
        });
        s.set_develop(id, d, "Add AI Remove spot").unwrap();
        let err = match s.export_job(id, 64, 64, OutputSpace::Srgb, OutputDepth::U8) {
            Ok(_) => panic!("export must refuse when AI Remove patch and model are unavailable"),
            Err(e) => e,
        };
        assert!(err.contains("AI Remove"), "unexpected export error: {err}");
    }

    #[test]
    fn inpaint_cache_clear_removes_lcinp_files() {
        let tmp = TempDir::new("inpaint-cache");
        let (mut s, _) = demo_session(tmp.path());
        s.open_library(tmp.path().join("lib"), false).unwrap();
        let cache_dir = s.inpaint_cache_dir().unwrap();
        std::fs::create_dir_all(&cache_dir).unwrap();
        let patch = lightcraft_pipeline::spots::AiPatch { rect: [0.0, 0.0, 0.5, 0.5], width: 4, height: 4, data: vec![[0.2, 0.3, 0.4]; 16] };
        let epoch = std::sync::Arc::new(std::sync::Mutex::new(1u64));
        let file = cache_dir.join("0000000000000042.lcinp");
        super::cache::write_patch(&file, 0x42, &patch, &epoch, 1).unwrap();
        assert!(file.is_file());
        let cleared = s.execute("inpaint.cache.clear", &json!({})).unwrap();
        assert_eq!(cleared["deleted"], 1);
        assert!(!file.is_file());
    }
}
