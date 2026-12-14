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
