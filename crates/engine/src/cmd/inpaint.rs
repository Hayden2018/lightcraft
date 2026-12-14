//! AI Remove (inpainting) commands: `spot.aiRemove`, `inpaint.model.*`, `inpaint.settings`,
//! `inpaint.cache.clear`, and `inpaint.pump`.

use std::path::Path;

use lightcraft_develop::{MaskShape, SegMask, Spot, SpotMode};
use lightcraft_geom::Point;
use serde_json::{Value, json};

use super::{CommandSpec, always, bad, bool_or, cmd, f64_or, has_active, str_param};
use crate::inpaint::{Inpainter, LICENSE_NAME, LICENSE_URL, MODEL_BYTES, MODEL_SHA256, RunOn};
use crate::{Result, Session};

const SPOT_SIZE: (f64, f64) = (0.002, 0.25);

fn mask_to_seg(s: &mut Session, id: lightcraft_catalog::PhotoId, mask_id: u32) -> Result<(SegMask, Point)> {
    let d = s.develop_of(id).ok_or_else(|| bad("spot.aiRemove", "no such photo"))?.clone();
    let mask = d.masks.iter().find(|m| m.id == mask_id).ok_or_else(|| bad("spot.aiRemove", "no such mask"))?.clone();
    // Prefer an existing SAM 3 SegMask directly when the mask has a single non-inverted Object/Prompt component.
    if !mask.invert
        && mask.components.len() == 1
        && !mask.components[0].invert
        && let Some(seg) = match &mask.components[0].shape {
            MaskShape::Object { seg, detail, .. } | MaskShape::Prompt { seg, detail, .. } => {
                if detail.len() == 1 {
                    detail.first().cloned()
                } else {
                    seg.clone()
                }
            }
            _ => None,
        }
    {
        let center = seg_centroid(&seg).unwrap_or(Point::new(0.5, 0.5));
        return Ok((seg, center));
    }
    // General fallback: evaluate the mask on the real photo in canonical uncropped, unflipped
    // oriented space (preserving aspect ratio, lens/perspective warp, white-balanced pixels,
    // log-luminance, and embedded mattes) and resample onto a square SegMask logit grid.
    let p = s.catalog.photo(id).ok_or_else(|| bad("spot.aiRemove", "no such photo"))?.clone();
    let (src_img, info) = match s.media.source_ref(&p, crate::media::SourceLevel::Preview).load_source() {
        Ok(decoded) => {
            let info = decoded.info_or(crate::media::source_info(&p));
            (decoded.image, info)
        }
        Err(_) => {
            let pw = usize::try_from(p.width.max(1)).unwrap_or(256).min(256);
            let ph = usize::try_from(p.height.max(1)).unwrap_or(256).min(256);
            (std::sync::Arc::new(lightcraft_raster::Rgb32f::new(pw, ph)), crate::media::source_info(&p))
        }
    };
    let alpha = lightcraft_pipeline::evaluate_mask_canonical(&src_img, &info, &d, &mask, 256);
    let side = alpha.width.max(alpha.height).clamp(64, 256);
    let mut logits = Vec::with_capacity(side * side);
    let mut sx = 0.0f64;
    let mut sy = 0.0f64;
    let mut count = 0.0f64;
    let (aw, ah) = (alpha.width.max(1), alpha.height.max(1));
    for y in 0..side {
        let fy = ((y as f64 + 0.5) / side as f64) * ah as f64 - 0.5;
        let y0 = fy.floor().clamp(0.0, (ah - 1) as f64) as usize;
        let y1 = (y0 + 1).min(ah - 1);
        let ty = (fy - y0 as f64).clamp(0.0, 1.0) as f32;
        for x in 0..side {
            let fx = ((x as f64 + 0.5) / side as f64) * aw as f64 - 0.5;
            let x0 = fx.floor().clamp(0.0, (aw - 1) as f64) as usize;
            let x1 = (x0 + 1).min(aw - 1);
            let tx = (fx - x0 as f64).clamp(0.0, 1.0) as f32;
            let p00 = alpha.get(x0, y0);
            let p10 = alpha.get(x1, y0);
            let p01 = alpha.get(x0, y1);
            let p11 = alpha.get(x1, y1);
            let a = ((p00 + (p10 - p00) * tx) * (1.0 - ty) + (p01 + (p11 - p01) * tx) * ty).clamp(0.0, 1.0);
            let l = if a >= 0.999 {
                8.0
            } else if a <= 0.001 {
                -8.0
            } else {
                (a / (1.0 - a)).ln().clamp(-8.0, 8.0)
            };
            logits.push(l);
            if a > 0.5 {
                sx += (x as f64 + 0.5) / side as f64;
                sy += (y as f64 + 0.5) / side as f64;
                count += 1.0;
            }
        }
    }
    if count == 0.0 {
        return Err(bad("spot.aiRemove", "the selected mask is empty"));
    }
    Ok((SegMask::from_logits(side, &logits), Point::new(sx / count, sy / count)))
}

fn seg_centroid(seg: &SegMask) -> Option<Point> {
    let bounds = seg.bounds()?;
    let logits = seg.logits()?;
    let side = seg.side as usize;
    let (mut sx, mut sy, mut n) = (0.0f64, 0.0f64, 0.0f64);
    for y in 0..side {
        for x in 0..side {
            if logits[y * side + x] > 0.0 {
                sx += bounds[0] + ((x as f64 + 0.5) / side as f64) * (bounds[2] - bounds[0]);
                sy += bounds[1] + ((y as f64 + 0.5) / side as f64) * (bounds[3] - bounds[1]);
                n += 1.0;
            }
        }
    }
    (n > 0.0).then(|| Point::new(sx / n, sy / n))
}

fn spot_ai_remove(s: &mut Session, p: &Value) -> Result<Value> {
    const C: &str = "spot.aiRemove";
    let id = s.active().ok_or_else(|| bad(C, "no active photo"))?;
    if !Inpainter::AVAILABLE {
        return Err(crate::EngineError::Other("AI Remove is not available in this build".into()));
    }
    if !s.inpainter.installed() {
        return Err(s.inpainter.missing_model_error());
    }
    let d_def = Spot::default();
    let feather = f64_or(p, "feather", 25.0).clamp(0.0, 100.0);
    let opacity = f64_or(p, "opacity", d_def.opacity).clamp(0.0, 100.0);
    let size = f64_or(p, "size", d_def.size).clamp(SPOT_SIZE.0, SPOT_SIZE.1);

    let spot = if let Some(mask_id) = p.get("maskId").and_then(Value::as_u64) {
        let (seg, center) = mask_to_seg(s, id, mask_id as u32)?;
        Spot { mode: SpotMode::AiRemove, points: vec![center], size, feather, opacity, source_offset: None, mask: Some(seg) }
    } else {
        let pts: Vec<Point> = p
            .get("points")
            .and_then(Value::as_array)
            .map(|a| a.iter().filter_map(|q| Some(Point::new(q.get(0)?.as_f64()?, q.get(1)?.as_f64()?))).collect())
            .unwrap_or_default();
        if pts.is_empty() {
            return Err(bad(C, "provide `points` or `maskId`"));
        }
        Spot { mode: SpotMode::AiRemove, points: pts, size, feather, opacity, source_offset: None, mask: None }
    };

    let mut dd = (*s.develop_of(id).unwrap_or_default()).clone();
    dd.spots.push(spot);
    let idx = dd.spots.len() - 1;
    s.set_develop(id, dd, "AI Remove")?;
    s.active_spot = Some(idx);
    let ready = s.inpaint_schedule_or_run(id, idx)?;
    Ok(json!({"index": idx, "ready": ready}))
}

fn model_status(s: &mut Session, _: &Value) -> Result<Value> {
    let dl = s.inpainter.download_status();
    Ok(json!({
        "available": Inpainter::AVAILABLE,
        "installed": s.inpainter.installed(),
        "dir": s.inpainter.dir.as_ref().map(|d| d.display().to_string()),
        "loaded": s.inpainter.loaded(),
        "busy": s.inpainter.busy(),
        "runOn": s.inpainter.run_on().name(),
        "backend": s.inpainter.backend(),
        "sizeBytes": MODEL_BYTES,
        "sha256": MODEL_SHA256,
        "license": LICENSE_NAME,
        "licenseUrl": LICENSE_URL,
        "mirrors": s.inpainter.mirrors(),
        "download": dl,
        "cache": {
            "patches": s.inpainter.cached_count(),
            "generation": s.inpainter.generation,
        }
    }))
}

fn model_download(s: &mut Session, p: &Value) -> Result<Value> {
    const C: &str = "inpaint.model.download";
    if !bool_or(p, "acknowledged", false) {
        return Err(bad(C, "show the user the model size and Apache-2.0 licence first, then pass `acknowledged: true`"));
    }
    if s.inpainter.installed() {
        return Ok(json!({"started": false, "installed": true, "downloading": false}));
    }
    let started = s.inpaint_start_download().map_err(|e| bad(C, e))?;
    Ok(json!({"started": started, "installed": false, "downloading": true}))
}

fn model_cancel(s: &mut Session, _: &Value) -> Result<Value> {
    let cancelled = s.inpainter.cancel_download();
    Ok(json!({"cancelled": cancelled}))
}

fn model_install(s: &mut Session, p: &Value) -> Result<Value> {
    const C: &str = "inpaint.model.install";
    let path = str_param(p, "path").ok_or_else(|| bad(C, "`path` is required"))?;
    if !bool_or(p, "acknowledged", false) {
        return Err(bad(C, "confirm installation with `acknowledged: true`"));
    }
    let sha = s.inpaint_install_file(Path::new(path)).map_err(|e| bad(C, e))?;
    Ok(json!({"installed": true, "sha256": sha}))
}

fn model_remove(s: &mut Session, _: &Value) -> Result<Value> {
    let removed = s.inpaint_remove_model().map_err(|e| bad("inpaint.model.remove", e))?;
    Ok(json!({"removed": removed}))
}

fn settings(s: &mut Session, p: &Value) -> Result<Value> {
    const C: &str = "inpaint.settings";
    if let Some(v) = p.get("runOn") {
        let name = v.as_str().ok_or_else(|| bad(C, "`runOn` must be `auto` or `cpu`"))?;
        let run_on = RunOn::parse(name).ok_or_else(|| bad(C, "`runOn` must be `auto` or `cpu`"))?;
        s.inpainter.set_run_on(run_on).map_err(|e| bad(C, e))?;
    }
    Ok(json!({"runOn": s.inpainter.run_on().name()}))
}

fn cache_clear(s: &mut Session, _: &Value) -> Result<Value> {
    let (deleted, bytes) = s.inpaint_clear_cache();
    Ok(json!({"deleted": deleted, "bytes": bytes}))
}

fn pump(s: &mut Session, _: &Value) -> Result<Value> {
    let polled = s.inpaint_poll();
    Ok(json!({"changed": polled.changed, "messages": polled.messages, "generation": s.inpainter.generation}))
}

pub fn specs() -> Vec<CommandSpec> {
    vec![
        cmd!(
            "spot.aiRemove",
            "AI Remove",
            [],
            None,
            "{points?: [[x,y],…], size?, feather?, opacity?, maskId?: mask id (converts a mask such as SAM 3 Object/Describe into an AI Remove spot)} → {index, ready} — non-destructive local AI object removal (FLUX.2-klein-4B FP8)",
            has_active,
            spot_ai_remove
        ),
        cmd!(
            query "inpaint.model.status",
            "AI Remove Model Status",
            [],
            None,
            "{} → {available, installed, dir, loaded, busy, runOn, backend, sizeBytes, sha256, license, licenseUrl, mirrors, download, cache}",
            always,
            model_status
        ),
        cmd!(
            query "inpaint.model.download",
            "Download AI Remove Model",
            [],
            None,
            "{acknowledged: true} → {started, installed, downloading} — download FLUX.2-klein-4B FP8 (~3.96 GiB, Apache-2.0) in the background with SHA-256 verification",
            always,
            model_download
        ),
        cmd!(
            query "inpaint.model.cancel",
            "Cancel AI Remove Model Download",
            [],
            None,
            "{} → {cancelled} — cancel an active FLUX.2-klein model download (resumes later)",
            always,
            model_cancel
        ),
        cmd!(
            query "inpaint.model.install",
            "Install AI Remove Model from File",
            [],
            None,
            "{path, acknowledged: true} → {installed, sha256} — validate and install a local FLUX.2-klein .safetensors file (transformer, VAE, or prompt embedding)",
            always,
            model_install
        ),
        cmd!(
            query "inpaint.model.remove",
            "Remove AI Remove Model",
            [],
            None,
            "{} → {removed} — delete the installed FLUX.2-klein model files (cached patches stay until cleared)",
            always,
            model_remove
        ),
        cmd!(
            query "inpaint.settings",
            "AI Remove Settings",
            [],
            None,
            "{runOn?: auto | cpu} → {runOn} — choose where FLUX.2-klein runs (Settings ▸ Performance ▸ AI Remove)",
            always,
            settings
        ),
        cmd!(
            query "inpaint.cache.clear",
            "Clear AI Remove Cache",
            [],
            None,
            "{} → {deleted, bytes} — delete cached .lcinp patches for this library",
            always,
            cache_clear
        ),
        cmd!(
            query "inpaint.pump",
            "Pump AI Remove Queue",
            [],
            None,
            "{} → {changed, messages, generation} — apply finished background AI Remove patches and queue pending ones on the active photo",
            always,
            pump
        ),
    ]
}
