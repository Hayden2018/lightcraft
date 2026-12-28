use super::{LightcraftApp, Tokens, json};
use craft::ui::buttons::{Button, Link};
use craft::ui::contract::{Props as _, Show as _};

fn measuring(ui: &egui::Ui) -> bool {
    ui.is_sizing_pass() || craft::ui::runtime::measure::active(ui.ctx())
}

fn register(ui: &egui::Ui, id: &str, response: &egui::Response) {
    if !measuring(ui) {
        crate::widgets::register_response(id, response.rect, response);
    }
}

fn inpaint_link(ui: &mut egui::Ui, id: &str, label: &str, url: &str) -> bool {
    let shown = Link::new(crate::i18n::tr(label).to_owned()).id_salt(id).show(ui);
    let clicked = !measuring(ui) && shown.clicked();
    let response = shown.response.on_hover_text(url);
    register(ui, id, &response);
    clicked
}

fn inpaint_button(ui: &mut egui::Ui, id: &str, label: &str) -> bool {
    let shown = Button::new(crate::i18n::tr(label).to_owned()).id_salt(id).show(ui);
    register(ui, id, &shown.response);
    !measuring(ui) && shown.clicked()
}

fn inpaint_download(ui: &mut egui::Ui, d: &lightcraft_engine::inpaint::DownloadStatus) -> bool {
    let mb = |b: u64| b as f64 / (1024.0 * 1024.0);
    let text = format!("{:.1} / {:.1} MB · {}", mb(d.done), mb(d.total.max(1)), d.file);
    let mut progress = crate::progress::Progress::new(crate::progress::fraction_of(d.done, d.total)).label(text);
    if !measuring(ui) {
        progress = progress.widget("progress:inpaintDownload");
    }
    progress.show(ui);
    let cancel = inpaint_button(ui, "button:inpaintCancel", "Cancel Download");
    ui.label(
        egui::RichText::new(crate::i18n::tr("You can close this: the download continues, and resumes if interrupted."))
            .color(Tokens::get(ui.ctx()).text_dim),
    );
    if !measuring(ui) {
        ui.ctx().request_repaint_after(std::time::Duration::from_millis(250));
    }
    cancel
}

/// No FLUX.2-klein model, no download running and nowhere to download it from: manual install only.
pub(super) fn inpaint_by_hand(inp: &lightcraft_engine::inpaint::Inpainter) -> bool {
    !inp.installed() && !inp.download_status().running && inp.mirrors().is_empty()
}

/// Open the configured AI Remove model folder in the OS file manager.
pub(crate) fn show_inpaint_model_folder(app: &mut LightcraftApp) -> Result<serde_json::Value, String> {
    let dir = app.session.inpainter.dir.as_ref().ok_or("no folder is set for the AI Remove model")?;
    let path = dir.to_str().ok_or("the model folder path is not valid UTF-8")?;
    let open = app.services.open_with.as_mut().ok_or("opening model folders is not available here")?;
    std::fs::create_dir_all(dir).map_err(|e| format!("{}: {e}", dir.display()))?;
    #[cfg(target_os = "linux")]
    if let Some(open_folder) = app.services.open_model_folder.clone() {
        let path = path.to_string();
        let folder = path.clone();
        crate::tasks::spawn(
            app,
            "Show in File Manager",
            Some("openInpaintModelFolder"),
            move || open_folder(&folder),
            |app, ctx, result| {
                if let Err(e) = result {
                    app.toast_error(ctx, e);
                }
            },
        )?;
        return Ok(json!({"path": path, "background": true}));
    }
    open(path, "")?;
    Ok(json!({"path": path}))
}

/// The AI Remove (FLUX.2-klein-4B FP8) model dialog: what the model is, its size and Apache-2.0
/// licence, download progress, install-from-file, and remove controls.
pub(super) fn inpaint_model_body(app: &mut LightcraftApp, ui: &mut egui::Ui, error: Option<&str>) {
    use lightcraft_engine::inpaint::{LICENSE_NAME, LICENSE_URL, MODEL_BYTES};
    let t = Tokens::get(ui.ctx());
    let inp = &app.session.inpainter;
    let d = inp.download_status();
    let dir = inp.dir.as_ref().map(|p| p.display().to_string()).unwrap_or_default();
    if inp.installed() {
        ui.label(crate::i18n::tr("The AI Remove model (FLUX.2-klein-4B FP8) is installed and ready."));
        if !dir.is_empty() {
            ui.label(egui::RichText::new(format!("{} {dir}", crate::i18n::tr("Saved in"))).color(t.text_dim));
        }
        ui.add_space(6.0);
        ui.horizontal_wrapped(|ui| {
            if crate::menus::ui_enabled(app, "app.openInpaintModelFolder")
                && inpaint_button(ui, "button:inpaintFolder", crate::menus::reveal_label())
                && let Err(e) = app.run("app.openInpaintModelFolder", json!({}))
            {
                app.toast_error(ui.ctx(), e);
            }
            if inpaint_button(ui, "button:inpaintRemove", "Remove Model") {
                match app.run("inpaint.model.remove", json!({})) {
                    Ok(_) => app.toast(ui.ctx(), crate::i18n::tr("AI Remove model removed")),
                    Err(e) => app.toast_error(ui.ctx(), e),
                }
            }
        });
        ui.label(egui::RichText::new(crate::i18n::tr("Removing the model frees disk space while keeping cached edits intact.")).color(t.text_dim));
        return;
    }
    let gib = MODEL_BYTES as f64 / (1024.0 * 1024.0 * 1024.0);
    ui.label(crate::i18n::tr(
        "AI Remove uses FLUX.2-klein-4B FP8, an open-source 4-step distilled local inpainting model. It runs on your computer and everything else in LightCraft works without it.",
    ));
    ui.label(format!("{} {:.2} GB, {} {dir}", crate::i18n::tr("Model files total about"), gib, crate::i18n::tr("saved in")));
    ui.label(
        egui::RichText::new(format!(
            "{} {LICENSE_NAME} — {}",
            crate::i18n::tr("Licence:"),
            crate::i18n::tr("Weights are verified by SHA-256 after downloading.")
        ))
        .color(t.text_label),
    );
    if inpaint_link(ui, "link:inpaintLicense", "Read the FLUX.2-klein License", LICENSE_URL) {
        let _ = crate::links::open(app, LICENSE_URL);
    }
    if d.running {
        ui.add_space(4.0);
        if inpaint_download(ui, &d) {
            app.session.inpainter.cancel_download();
        }
        return;
    }
    if app.session.inpainter.mirrors().is_empty() {
        ui.label(
            egui::RichText::new(crate::i18n::tr(
                "Place flux-2-klein-4b-fp8.safetensors, vae.safetensors, and remove_and_fill.safetensors in the folder above, or install them via Install from File….",
            ))
            .color(t.text_dim),
        );
    }
    ui.add_space(4.0);
    const INSTALL_TASK: &str = "Installing AI Remove model";
    let installing = app.tasks.is_running(INSTALL_TASK);
    if installing {
        ui.label(egui::RichText::new(crate::i18n::tr("Installing AI Remove model…")).color(t.text_dim));
    }
    ui.horizontal_wrapped(|ui| {
        if !installing
            && app.services.pick_inpaint_model.is_some()
            && inpaint_button(ui, "button:inpaintInstallFile", "Install from File…")
            && let Some(path) = app.services.pick_inpaint_model.as_mut().and_then(|f| f().into_iter().next())
        {
            if let Some(dir) = app.session.inpainter.dir.clone() {
                let src = std::path::PathBuf::from(path);
                let spawned = crate::tasks::spawn(
                    app,
                    INSTALL_TASK,
                    Some("inpaintInstall"),
                    move || lightcraft_engine::inpaint::install_model_file(&src, &dir),
                    |app, ctx, res| match res {
                        Ok(_) => {
                            app.session.inpaint_finish_install();
                            app.toast(
                                ctx,
                                if app.session.inpainter.installed() {
                                    crate::i18n::tr("The AI Remove model (FLUX.2-klein-4B FP8) is installed and ready.")
                                } else {
                                    crate::i18n::tr("Model file installed. Install the remaining FLUX.2-klein files to finish setup.")
                                },
                            );
                        }
                        Err(e) => app.toast_error(ctx, e),
                    },
                );
                if let Err(e) = spawned {
                    app.toast_error(ui.ctx(), e);
                }
            } else {
                app.toast_error(ui.ctx(), "no folder is configured for the AI Remove model");
            }
        }
        if app.session.inpainter.dir.is_some()
            && crate::menus::ui_enabled(app, "app.openInpaintModelFolder")
            && inpaint_button(ui, "button:inpaintFolder", crate::menus::reveal_label())
            && let Err(e) = app.run("app.openInpaintModelFolder", json!({}))
        {
            app.toast_error(ui.ctx(), e);
        }
    });
    if let Some(e) = error.map(str::to_string).or(d.error) {
        ui.label(egui::RichText::new(format!("{} {e}", crate::i18n::tr("The download didn't work:"))).color(egui::Color32::from_rgb(230, 90, 80)));
    }
}

pub(super) fn inpaint_title(app: &LightcraftApp) -> &'static str {
    let inp = &app.session.inpainter;
    if inp.installed() {
        "AI Remove Model"
    } else if inpaint_by_hand(inp) {
        "Install the AI Remove Model"
    } else {
        "Download the AI Remove Model?"
    }
}

pub(super) fn inpaint_cancel_label(app: &LightcraftApp) -> &'static str {
    let inp = &app.session.inpainter;
    if inp.download_status().running || inp.installed() || inpaint_by_hand(inp) { "Close" } else { "Not Now" }
}

pub(super) fn inpaint_ok_label(app: &LightcraftApp, error: Option<&str>) -> &'static str {
    let inp = &app.session.inpainter;
    let dl = inp.download_status();
    if inp.installed() || dl.running || inpaint_by_hand(inp) {
        ""
    } else if error.is_some() || dl.error.is_some() {
        "Try Again"
    } else {
        "Download"
    }
}

pub(super) fn confirm_inpaint_dialog(app: &mut LightcraftApp) -> Result<serde_json::Value, String> {
    if app.session.inpainter.installed() {
        return Ok(serde_json::Value::Null);
    }
    let r = app.run("inpaint.model.download", json!({"acknowledged": true}));
    if r.is_ok() {
        app.ui.inpaint_downloading = true;
    }
    r
}

/// What to say when a FLUX.2-klein (AI Remove) download ended while its dialog was closed.
pub(crate) fn inpaint_download_ended(download: &lightcraft_engine::inpaint::DownloadStatus) -> Option<(String, bool)> {
    match &download.error {
        Some(_) if download.cancelled => {
            Some((crate::i18n::tr("AI Remove model download stopped: it resumes where it left off next time.").to_string(), false))
        }
        Some(e) => Some((crate::i18n::tr_format!("The AI Remove model download failed: {e}", e = e), true)),
        None if download.finished => Some((crate::i18n::tr("The AI Remove model (FLUX.2-klein-4B FP8) is installed and ready.").to_string(), false)),
        None => None,
    }
}

impl LightcraftApp {
    /// AI Remove: apply finished background inpainting patches, surface errors, and watch model download.
    pub(crate) fn ai_inpaint_tick(&mut self, ctx: &egui::Context) {
        let polled = self.session.inpaint_poll();
        if polled.changed {
            ctx.request_repaint();
        }
        if let Some(e) = polled.messages.into_iter().last() {
            self.toast_error(ctx, e);
        }
        let inp = &self.session.inpainter;
        if inp.busy() {
            ctx.request_repaint_after(std::time::Duration::from_millis(50));
        }
        let download = inp.download_status();
        if download.running {
            ctx.request_repaint_after(std::time::Duration::from_millis(250));
        }
        if self.ui.inpaint_downloading && !download.running {
            self.ui.inpaint_downloading = false;
            let open = matches!(self.ui.dialog, Some(crate::state::Dialog::InpaintModel { .. }));
            match inpaint_download_ended(&download) {
                _ if open => {}
                Some((text, true)) => self.toast_error(ctx, text),
                Some((text, false)) => self.toast(ctx, text),
                None => {}
            }
        }
    }

    /// Open the dialog offering the FLUX.2-klein (AI Remove) model setup (never downloads by itself).
    pub fn offer_inpaint_download(&mut self) {
        if self.ui.dialog.is_none() || matches!(self.ui.dialog, Some(crate::state::Dialog::InpaintModel { .. })) {
            self.ui.dialog = Some(crate::state::Dialog::InpaintModel { error: None });
        }
    }
}

/// Masking panel action converting the active mask into an AI Remove spot.
pub(crate) fn mask_remove_object_button(app: &mut LightcraftApp, ui: &mut egui::Ui, mask_id: u32) {
    if !lightcraft_engine::inpaint::Inpainter::AVAILABLE {
        return;
    }
    ui.add_space(4.0);
    if crate::widgets::text_button(ui, "maskRemoveObject", crate::i18n::tr("Remove Object"), false)
        .on_hover_text(crate::i18n::tr("Remove the masked region with AI Remove"))
        .clicked()
    {
        match app.run("spot.aiRemove", json!({"maskId": mask_id})) {
            Ok(_) => {
                app.ui.right = crate::state::RightPanel::Remove;
                let msg = if app.session.inpainter.busy() {
                    crate::i18n::tr("Removing masked object…")
                } else {
                    crate::i18n::tr("Removed masked object")
                };
                app.toast(ui.ctx(), msg);
            }
            Err(e) if app.ui.dialog.is_none() => app.toast_error(ui.ctx(), e),
            Err(_) => {}
        }
    }
}

/// Remove panel status indicator / model setup button for AI Remove.
pub(crate) fn remove_panel_status(app: &mut LightcraftApp, ui: &mut egui::Ui, d: &lightcraft_develop::DevelopSettings, interactive: bool) {
    let show_ai_note = app.ui.tool == "airemove" || d.spots.iter().any(|s| s.mode == lightcraft_develop::SpotMode::AiRemove);
    if !show_ai_note || !lightcraft_engine::inpaint::Inpainter::AVAILABLE {
        return;
    }
    ui.add_space(4.0);
    if app.session.inpainter.busy() {
        let msg =
            if app.session.inpainter.loaded() { crate::i18n::tr("Computing AI Remove…") } else { crate::i18n::tr("Loading AI Remove model…") };
        ui.label(egui::RichText::new(msg).color(Tokens::get(ui.ctx()).text_dim));
        ui.ctx().request_repaint_after(std::time::Duration::from_millis(100));
    } else if !app.session.inpainter.installed()
        && crate::widgets::text_button(ui, "removeSetupAiModel", crate::i18n::tr("Set Up AI Remove Model…"), false).clicked()
        && interactive
    {
        app.offer_inpaint_download();
    }
}
