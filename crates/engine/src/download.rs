//! Background model downloader shared by local AI features (`segment`, `inpaint`).
//!
//! Progress lives in atomics and status messages behind a mutex only ever `try_lock`ed by the
//! session so UI polls never block on the download thread.

/// What the session sees of a model download (`segment.model.*`, `inpaint.model.*`).
#[derive(Clone, Debug, Default, PartialEq, Eq, serde::Serialize)]
pub struct DownloadStatus {
    pub running: bool,
    pub done: u64,
    pub total: u64,
    /// The file being fetched.
    pub file: String,
    /// The last download's error (cleared when a new one starts).
    pub error: Option<String>,
    /// The last download was cancelled (it resumes next time): decide on this, not on `error`'s text.
    pub cancelled: bool,
    /// The last download finished and the files are in place.
    pub finished: bool,
}

#[cfg(all(not(target_arch = "wasm32"), any(feature = "sam", feature = "ai-inpaint")))]
mod native {
    use std::path::PathBuf;
    use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
    use std::sync::{Arc, Mutex, PoisonError};

    use lightcraft_fetch::{self as fetch, FileSpec, Options, Progress};

    use super::DownloadStatus;
    use crate::activity::{Activity, Cancel, Unit};

    /// Parameters for starting a background model download.
    pub(crate) struct StartSpec<'a> {
        pub thread_name: &'static str,
        pub log_label: &'static str,
        pub files: &'static [FileSpec<'static>],
        pub mirrors: Vec<String>,
        pub dir: PathBuf,
        pub opts: Options,
        pub activity: &'a Activity,
        pub detail: &'a str,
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

    /// Clears `running` when the download thread ends, however it ends.
    struct Running(Arc<Shared>);

    impl Drop for Running {
        fn drop(&mut self) {
            self.0.running.store(false, Ordering::SeqCst);
        }
    }

    #[derive(Default)]
    pub(crate) struct Downloader {
        shared: Arc<Shared>,
        /// The last text seen (when the download thread held the lock at that moment).
        last: Mutex<Text>,
    }

    fn lock(m: &Mutex<Text>) -> std::sync::MutexGuard<'_, Text> {
        m.lock().unwrap_or_else(PoisonError::into_inner)
    }

    impl Downloader {
        pub(crate) fn status(&self) -> DownloadStatus {
            let s = &self.shared;
            if let Ok(t) = s.text.try_lock()
                && let Ok(mut last) = self.last.try_lock()
            {
                last.file.clone_from(&t.file);
                last.error.clone_from(&t.error);
                last.cancelled = t.cancelled;
            }
            let (file, error, cancelled) = self.last.try_lock().map(|l| (l.file.clone(), l.error.clone(), l.cancelled)).unwrap_or_default();
            DownloadStatus {
                running: s.running.load(Ordering::SeqCst),
                done: s.done.load(Ordering::SeqCst),
                total: s.total.load(Ordering::SeqCst),
                file,
                error,
                cancelled,
                finished: s.finished.load(Ordering::SeqCst),
            }
        }

        pub(crate) fn running(&self) -> bool {
            self.shared.running.load(Ordering::SeqCst)
        }

        /// Ask a running download to stop (it keeps its partial files to resume later).
        pub(crate) fn cancel(&self) -> bool {
            let running = self.running();
            if running {
                self.shared.cancel.store(true, Ordering::SeqCst);
            }
            running
        }

        /// Start downloading `spec.files` from `spec.mirrors` into `spec.dir` on a background
        /// thread, shown in the activity stack under `spec.detail`. Returns `Ok(false)` when a
        /// download is already running.
        pub(crate) fn start(&self, spec: StartSpec<'_>) -> Result<bool, String> {
            let s = self.shared.clone();
            if s.running.swap(true, Ordering::SeqCst) {
                return Ok(false);
            }
            s.cancel.store(false, Ordering::SeqCst);
            s.finished.store(false, Ordering::SeqCst);
            s.done.store(0, Ordering::SeqCst);
            let total: u64 = spec.files.iter().filter_map(|f| f.size).sum();
            s.total.store(total, Ordering::SeqCst);
            // nothing else runs while `running` was false
            *lock(&s.text) = Text::default();
            *lock(&self.last) = Text::default();
            let task = spec.activity.start("download", "Downloading model", Cancel::Flag(s.cancel.clone()));
            task.set_unit(Unit::Bytes);
            task.detail(spec.detail);
            task.progress(0, total);
            let guard = Running(s.clone());
            let StartSpec { thread_name, log_label, files, mirrors, dir, opts, .. } = spec;
            let spawned = std::thread::Builder::new().name(thread_name.into()).spawn(move || {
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
                let r = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                    fetch::download(files, &mirrors, &dir, &opts, &s.cancel, &mut on_progress)
                }));
                let cancelled = matches!(r, Ok(Err(fetch::DownloadError::Cancelled)));
                let error = match r {
                    Ok(Ok(())) => {
                        s.finished.store(true, Ordering::SeqCst);
                        log::info!("{log_label} model downloaded to {}", dir.display());
                        None
                    }
                    Ok(Err(e)) => Some(e.to_string()),
                    Err(_) => Some("the download failed unexpectedly".to_string()),
                };
                if let Some(e) = &error {
                    log::warn!("{log_label} download: {e}");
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
}

#[cfg(all(not(target_arch = "wasm32"), any(feature = "sam", feature = "ai-inpaint")))]
pub(crate) use native::{Downloader, StartSpec};
