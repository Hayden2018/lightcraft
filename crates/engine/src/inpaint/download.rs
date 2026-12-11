//! Background FLUX.2-klein model downloader with Activity Stack progress and cancellation.

use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Mutex, PoisonError};

use lightcraft_ai_inpaint::fetch::{self, Options, Progress};

use crate::activity::{Activity, Cancel, Unit};

/// Download status surfaced by `inpaint.model.status`.
#[derive(Clone, Debug, Default, PartialEq, Eq, serde::Serialize)]
pub struct Status {
    pub running: bool,
    pub done: u64,
    pub total: u64,
    pub file: String,
    pub error: Option<String>,
    pub cancelled: bool,
    pub finished: bool,
}

#[derive(Default)]
struct Text {
    file: String,
    error: Option<String>,
    cancelled: bool,
}

#[derive(Default)]
struct Shared {
    running: AtomicBool,
    cancel: Arc<AtomicBool>,
    finished: AtomicBool,
    done: AtomicU64,
    total: AtomicU64,
    text: Mutex<Text>,
}

struct Running(Arc<Shared>);

impl Drop for Running {
    fn drop(&mut self) {
        self.0.running.store(false, Ordering::SeqCst);
    }
}

#[derive(Default)]
pub struct Downloader {
    shared: Arc<Shared>,
    last: Mutex<Text>,
}

fn lock(m: &Mutex<Text>) -> std::sync::MutexGuard<'_, Text> {
    m.lock().unwrap_or_else(PoisonError::into_inner)
}

impl Downloader {
    pub fn status(&self) -> Status {
        let s = &self.shared;
        if let Ok(t) = s.text.try_lock()
            && let Ok(mut last) = self.last.try_lock()
        {
            last.file.clone_from(&t.file);
            last.error.clone_from(&t.error);
            last.cancelled = t.cancelled;
        }
        let (file, error, cancelled) = self.last.try_lock().map(|l| (l.file.clone(), l.error.clone(), l.cancelled)).unwrap_or_default();
        Status {
            running: s.running.load(Ordering::SeqCst),
            done: s.done.load(Ordering::SeqCst),
            total: s.total.load(Ordering::SeqCst),
            file,
            error,
            cancelled,
            finished: s.finished.load(Ordering::SeqCst),
        }
    }

    pub fn running(&self) -> bool {
        self.shared.running.load(Ordering::SeqCst)
    }

    pub fn cancel(&self) -> bool {
        let running = self.running();
        if running {
            self.shared.cancel.store(true, Ordering::SeqCst);
        }
        running
    }

    pub fn start(
        &self,
        files: &'static [fetch::FileSpec],
        mirrors: Vec<String>,
        dir: PathBuf,
        opts: Options,
        activity: &Activity,
        name: &str,
    ) -> Result<bool, String> {
        let s = self.shared.clone();
        if s.running.swap(true, Ordering::SeqCst) {
            return Ok(false);
        }
        s.cancel.store(false, Ordering::SeqCst);
        s.finished.store(false, Ordering::SeqCst);
        s.done.store(0, Ordering::SeqCst);
        let total: u64 = files.iter().filter_map(|f| f.size).sum();
        s.total.store(total, Ordering::SeqCst);
        {
            let mut t = lock(&s.text);
            t.file.clear();
            t.error = None;
            t.cancelled = false;
        }
        let task = activity.start("download", "Downloading model", Cancel::Flag(s.cancel.clone()));
        task.set_unit(Unit::Bytes);
        task.detail(name);
        task.progress(0, total);
        let guard = Running(s.clone());
        let spawned = std::thread::Builder::new().name("lc-inpaint-dl".into()).spawn(move || {
            let s = guard.0.clone();
            let mut last_file = String::new();
            let mut on_progress = |p: &Progress| {
                s.done.store(p.done, Ordering::SeqCst);
                s.total.store(p.total, Ordering::SeqCst);
                task.progress(p.done, p.total);
                if p.file != last_file {
                    last_file.clone_from(&p.file);
                    lock(&s.text).file.clone_from(&p.file);
                }
            };
            let r =
                std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| fetch::download(files, &mirrors, &dir, &opts, &s.cancel, &mut on_progress)));
            let cancelled = matches!(r, Ok(Err(fetch::DownloadError::Cancelled)));
            let error = match r {
                Ok(Ok(())) => {
                    s.finished.store(true, Ordering::SeqCst);
                    log::info!("FLUX.2-klein model downloaded to {}", dir.display());
                    None
                }
                Ok(Err(e)) => Some(e.to_string()),
                Err(_) => Some("the download failed unexpectedly".to_string()),
            };
            if let Some(e) = &error {
                log::warn!("AI Remove download: {e}");
            }
            let mut text = lock(&s.text);
            text.cancelled = cancelled;
            text.error = error;
            drop(text);
            drop(guard);
        });
        match spawned {
            Ok(_) => Ok(true),
            Err(e) => Err(format!("could not start the download: {e}")),
        }
    }
}
