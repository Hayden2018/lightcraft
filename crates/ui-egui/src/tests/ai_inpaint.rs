//! Headless UI tests for AI Remove (FLUX.2-klein-4B FP8): model consent dialog, error handling,
//! folder opener command, and Settings ▸ Performance controls.

use std::sync::{Arc, Mutex};

use lightcraft_engine::inpaint::{DownloadStatus, Inpainter};
use lightcraft_engine::{AiModel, ErrorKind};
use serde_json::json;

use crate::headless::Headless;
use crate::state::Dialog;
use crate::{CommandError, LightcraftApp, Services};

fn demo() -> Headless {
    let mut s = lightcraft_engine::Session::with_demo();
    let dir = std::env::temp_dir().join(format!("lc-ui-ai-inpaint-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    s.inpainter.dir = Some(dir.join("flux2-klein"));
    let app = LightcraftApp::new(s, Services { png: None, ..Default::default() });
    Headless::new(app, [1200.0, 800.0], 1.0)
}

#[test]
fn missing_inpaint_model_opens_consent_dialog_without_downloading() {
    let mut h = demo();
    let ctx = h.view.ctx.clone();
    let missing = CommandError { message: "FLUX.2-klein nicht installiert".into(), kind: ErrorKind::ModelMissing(AiModel::Flux2Klein) };
    h.app.ai_error(&ctx, missing, None);
    if Inpainter::AVAILABLE {
        assert_eq!(h.app.ui.dialog, Some(Dialog::InpaintModel { error: None }));
    } else {
        assert_eq!(h.app.ui.dialog, None);
    }
    assert!(!h.app.session.inpainter.download_status().running, "never downloads without explicit consent");

    // Rendering the consent dialog produces no errors and leaves download stopped.
    h.app.ui.dialog = Some(Dialog::InpaintModel { error: None });
    h.step();
    assert!(!h.app.session.inpainter.download_status().running);

    // Calling spot.aiRemove without the model opens Dialog::InpaintModel automatically via run_typed.
    h.app.ui.dialog = None;
    let err = h.app.run_typed("spot.aiRemove", json!({"points": [[0.5, 0.5]]})).unwrap_err();
    if Inpainter::AVAILABLE {
        assert_eq!(err.kind, ErrorKind::ModelMissing(AiModel::Flux2Klein));
        assert_eq!(h.app.ui.dialog, Some(Dialog::InpaintModel { error: None }));
    }
    assert!(!h.app.session.inpainter.download_status().running);
}

#[test]
fn inpaint_download_ended_reports_cancel_error_and_completion() {
    let cancelled = crate::dialogs::inpaint_model::inpaint_download_ended(&DownloadStatus {
        error: Some("aborted".into()),
        cancelled: true,
        ..DownloadStatus::default()
    })
    .unwrap();
    assert!(!cancelled.1 && cancelled.0.starts_with("AI Remove model download stopped"), "{}", cancelled.0);

    let failed = crate::dialogs::inpaint_model::inpaint_download_ended(&DownloadStatus {
        error: Some("connection reset".into()),
        cancelled: false,
        ..DownloadStatus::default()
    })
    .unwrap();
    assert!(failed.1 && failed.0.starts_with("The AI Remove model download failed: "), "{}", failed.0);

    let done = crate::dialogs::inpaint_model::inpaint_download_ended(&DownloadStatus { finished: true, ..DownloadStatus::default() }).unwrap();
    assert!(!done.1 && done.0.contains("FLUX.2-klein"), "{}", done.0);

    assert_eq!(crate::dialogs::inpaint_model::inpaint_download_ended(&DownloadStatus::default()), None);
}

#[test]
fn open_inpaint_model_folder_command_checks_availability() {
    let opened: Arc<Mutex<Vec<String>>> = Arc::new(Mutex::new(Vec::new()));
    let opened_log = opened.clone();
    let dir = std::env::temp_dir().join(format!("lc-ui-ai-inpaint-folder-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    let mut s = lightcraft_engine::Session::new();
    s.inpainter.dir = Some(dir.join("flux2-klein"));
    let services = Services {
        png: None,
        open_with: Some(Box::new(move |path, _| {
            opened_log.lock().unwrap().push(path.to_string());
            Ok(())
        })),
        ..Default::default()
    };
    let mut app = LightcraftApp::new(s, services);
    assert!(crate::menus::ui_commands().any(|c| c.0 == "app.openInpaintModelFolder"));
    assert!(crate::menus::ui_enabled(&app, "app.openInpaintModelFolder"));
    let reply = app.run("app.openInpaintModelFolder", json!({})).unwrap();
    assert_eq!(reply["path"].as_str(), dir.join("flux2-klein").to_str());
    assert_eq!(opened.lock().unwrap().len(), 1);
    assert!(dir.join("flux2-klein").is_dir());

    app.services.open_with = None;
    assert!(!crate::menus::ui_enabled(&app, "app.openInpaintModelFolder"));
    assert!(app.run("app.openInpaintModelFolder", json!({})).is_err());

    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn settings_performance_renders_ai_remove_section() {
    let mut h = demo();
    h.app.ui.dialog = Some(Dialog::Settings { tab: "performance".into() });
    h.step();
    h.step();
    // Dialog remains cleanly open and responsive.
    assert!(matches!(h.app.ui.dialog, Some(Dialog::Settings { ref tab }) if tab == "performance"));
}
