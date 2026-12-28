//! Settings ▸ Performance ▸ AI Remove (FLUX.2-klein-4B FP8).

use super::{LightcraftApp, RichText, Tokens, choices, heading, hint, json, register, row};

pub(super) fn section(app: &mut LightcraftApp, ui: &mut egui::Ui, t: &Tokens) {
    if !lightcraft_engine::inpaint::Inpainter::AVAILABLE {
        return;
    }
    heading(ui, t, "AI Remove");
    let current = app.session.inpainter.run_on().name();
    let mut run_on = current;
    if row(ui, t, "Run on", |ui| choices(ui, "settingsAiRemoveRunOn", &[("auto", "Automatic (GPU when available)"), ("cpu", "CPU")], &mut run_on))
        && let Err(e) = app.run("inpaint.settings", json!({"runOn": run_on}))
    {
        app.toast(ui.ctx(), e);
    }
    let inp = &app.session.inpainter;
    let b = inp.backend();
    let device = b["device"].as_str().map_or_else(|| crate::i18n::tr("Not loaded yet").to_string(), str::to_string);
    let text = match b["fallback"].as_str() {
        Some(why) => format!("{device} ({why})"),
        None => device,
    };
    row(ui, t, "Device", |ui| {
        let r = ui.add(egui::Label::new(RichText::new(text.clone()).color(t.text)).truncate()).on_hover_text(text);
        register(ui, "settings:aiRemoveDevice", r.rect);
    });
    let took = match b["lastMs"].as_u64() {
        Some(ms) if ms >= 1000 => crate::i18n::tr_format!("{s:.1} s", s = ms as f64 / 1000.0),
        Some(ms) => crate::i18n::tr_format!("{ms} ms", ms = ms),
        None => "—".to_string(),
    };
    row(ui, t, "Last spot", |ui| {
        let r = ui.label(RichText::new(took).color(t.text));
        register(ui, "settings:aiRemoveTime", r.rect);
    });
    let status = if inp.installed() {
        crate::i18n::tr("Installed (FLUX.2-klein-4B FP8)")
    } else if inp.download_status().running {
        crate::i18n::tr("Downloading…")
    } else {
        crate::i18n::tr("Not installed (~3.96 GB)")
    };
    row(ui, t, "Model", |ui| {
        let r = ui.label(RichText::new(status).color(t.text));
        register(ui, "settings:aiRemoveModel", r.rect);
        if super::super::controls::button(ui, "settingsAiRemoveModel", "Manage Model…", true) {
            app.ui.dialog = Some(crate::state::Dialog::InpaintModel { error: None });
        }
        if super::super::controls::button(ui, "settingsAiRemoveClearCache", "Clear Cache", true) {
            match app.run("inpaint.cache.clear", json!({})) {
                Ok(v) => {
                    let n = v["deleted"].as_u64().unwrap_or(0);
                    let msg = if n == 0 {
                        crate::i18n::tr("AI Remove cache is already empty").to_string()
                    } else {
                        crate::i18n::tr_format!("Cleared {n} AI Remove patch{}", if n == 1 { "" } else { "es" }, n = n)
                    };
                    app.toast(ui.ctx(), msg);
                }
                Err(e) => app.toast_error(ui.ctx(), e),
            }
        }
    });
    hint(
        ui,
        t,
        crate::i18n::tr(if cfg!(target_os = "macos") {
            "Automatic runs FLUX.2-klein-4B FP8 on the Mac's graphics card. Choose CPU if AI Remove fails there."
        } else {
            "AI Remove runs FLUX.2-klein-4B FP8 locally on the graphics card unless CPU is chosen or “Use the GPU for rendering” is off."
        }),
    );
}
