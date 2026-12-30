//! Non-destructive `.lcinp` binary patch cache (`<library>/inpaint/<key>.lcinp`).
//!
//! Stores scene-linear Rec.2020 (pre-WB) AI removal crops as compressed IEEE-754 half-floats
//! with an FNV-1a checksum and strict hostile-input bounds.

use std::path::Path;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, PoisonError};

use lightcraft_catalog::Photo;
use lightcraft_develop::{DevelopSettings, Spot};
use lightcraft_pipeline::spots::AiPatch;
use lightcraft_preview::Hasher128;

fn fnv(b: &[u8]) -> u64 {
    b.iter().fold(0xcbf2_9ce4_8422_2325u64, |h, &v| (h ^ u64::from(v)).wrapping_mul(0x0100_0000_01b3))
}

fn f16_bits(v: f32) -> u16 {
    let b = v.to_bits();
    let sign = ((b >> 16) & 0x8000) as u16;
    let e = ((b >> 23) & 0xff) as i32 - 127 + 15;
    let m = b & 0x7f_ffff;
    if e >= 31 {
        return sign | 0x7bff;
    }
    if e <= 0 {
        let shift = 14 - e;
        if shift >= 25 {
            return sign;
        }
        let s = m | 0x80_0000;
        let round = (s >> (shift - 1)) & 1;
        return sign | (((s >> shift) + round) as u16);
    }
    let r = ((e as u32) << 10) + (m >> 13) + ((m >> 12) & 1);
    sign | r.min(0x7bff) as u16
}

fn f16_value(b: u16) -> f32 {
    let (sign, e, m) = (b >> 15, i32::from((b >> 10) & 31), f32::from(b & 1023));
    let v = if e == 0 { m / 1024.0 * 2f32.powi(-14) } else { (1.0 + m / 1024.0) * 2f32.powi(e - 15) };
    if sign == 1 { -v } else { v }
}

/// Subfolder inside the library directory holding cached AI removal patches.
pub const DIR: &str = "inpaint";
/// Cache algorithm/format version; bump to invalidate cached patches cleanly.
const VERSION: &str = "ai-inpaint-5";
/// Previous cache version kept for read-only stand-in fallback while existing spots upgrade to v5.
const LEGACY_VERSION_V4: &str = "ai-inpaint-4";
const MAGIC: &[u8; 8] = b"LCINP1\0\0";
/// Header length in bytes: magic(8) + key(8) + w(8) + h(8) + rect(32) + body_len(8) + checksum(8).
const HEADER_LEN: usize = 80;
/// Maximum pixels accepted from a `.lcinp` file (hostile-input guard).
const MAX_PATCH_PIXELS: usize = 4096 * 4096;

/// Stable 64-bit cache key for AI Remove spot `spot_idx` on `photo` with `settings` and `model_tag`.
///
/// Intentionally excludes crop, white balance, exposure, tone, color grading, and `spot_idx`'s own
/// `opacity`, so interactive slider drags never invalidate or recompute the AI patch.
pub fn spot_key(p: &Photo, settings: &DevelopSettings, spot_idx: usize, model_tag: &str) -> u64 {
    let mut h = Hasher128::new();
    h.str(VERSION).str(model_tag).str(&crate::media::content_key(p)).u64(crate::media::lens_key(p));
    // Orientation and lens/perspective warp affect transformed normalized coordinates and gain.
    h.u64(settings.orientation as u64);
    h.str(&serde_json::to_string(&settings.geometry).unwrap_or_default());
    let optics_on = settings.section_enabled("optics");
    h.u64(u64::from(optics_on));
    if optics_on {
        let o = &settings.optics;
        h.u64(o.distortion.to_bits());
        h.u64(o.vignetting.to_bits());
        h.u64(o.vignetting_midpoint.to_bits());
        h.u64(u64::from(o.lens_profile));
        h.u64(o.profile_distortion.to_bits());
        h.u64(o.profile_vignetting.to_bits());
        h.u64(u64::from(o.remove_ca));
        h.u64(o.ca_red.to_bits());
        h.u64(o.ca_blue.to_bits());
    }
    // Pre-WB source decode and local tone stages that feed `inpaint_tap`.
    h.u64(u64::from(settings.profile.camera_local_tone));
    if crate::cmd::dcp_profiles::is_dcp_id(&settings.profile.id) || lightcraft_pipeline::looks::is_look_profile(&settings.profile.id) {
        h.str("decode-profile").str(&settings.profile.id);
    }
    if settings.infrared {
        h.str("infrared");
    }
    if settings.removes_hot_pixels() {
        h.str("hot-pixels");
    }
    let denoise_amt = settings.denoise_amount();
    if denoise_amt > 0.0 {
        let thousandths = (denoise_amt * 1000.0).round().clamp(1.0, 1000.0) as u64;
        h.str("ai-denoise").u64(thousandths).str(&serde_json::to_string(&settings.enhance.denoise_model).unwrap_or_default());
    }
    // Convert Negative runs before `inpaint_tap` and changes the positive image AI Remove sees.
    if lightcraft_pipeline::negative::enabled(settings) {
        h.str("negative").str(&serde_json::to_string(&settings.negative).unwrap_or_default());
    }
    // Preceding spots affect the pixels under `spot_idx`; hash them completely, and hash `spot_idx`
    // with its feather (which sets the outer masked band) but without opacity so opacity stays instant.
    for (i, sp) in settings.spots.iter().enumerate().take(spot_idx + 1) {
        hash_spot(&mut h, sp, i < spot_idx);
    }
    h.finish().0 as u64 | 1
}

/// Legacy `ai-inpaint-4` cache key for read-only stand-in lookup and post-upgrade cleanup.
pub fn spot_key_v4(p: &Photo, settings: &DevelopSettings, spot_idx: usize, model_tag: &str) -> u64 {
    let mut h = Hasher128::new();
    h.str(LEGACY_VERSION_V4).str(model_tag).str(&crate::media::content_key(p)).u64(crate::media::lens_key(p));
    h.u64(settings.orientation as u64);
    h.str(&serde_json::to_string(&settings.geometry).unwrap_or_default());
    h.str(&serde_json::to_string(&settings.optics.distortion.to_bits()).unwrap_or_default());
    h.u64(u64::from(settings.optics.lens_profile));
    h.u64(u64::from(settings.optics.remove_ca));
    if lightcraft_pipeline::negative::enabled(settings) {
        h.str("negative").str(&serde_json::to_string(&settings.negative).unwrap_or_default());
    }
    for (i, sp) in settings.spots.iter().enumerate().take(spot_idx + 1) {
        hash_spot(&mut h, sp, i < spot_idx);
    }
    h.finish().0 as u64 | 1
}

fn hash_spot(h: &mut Hasher128, sp: &Spot, include_opacity: bool) {
    h.u64(sp.mode as u64);
    h.u64(sp.size.to_bits());
    h.u64(sp.feather.to_bits());
    h.u64(sp.points.len() as u64);
    for pt in &sp.points {
        h.u64(pt.x.to_bits());
        h.u64(pt.y.to_bits());
    }
    if let Some(o) = sp.source_offset {
        h.u64(1);
        h.u64(o.x.to_bits());
        h.u64(o.y.to_bits());
    } else {
        h.u64(0);
    }
    if let Some(m) = &sp.mask {
        h.u64(u64::from(m.side));
        h.str(&m.data);
        if let Some(r) = m.rect {
            for v in r {
                h.u64(v.to_bits());
            }
        }
    }
    if include_opacity {
        h.u64(sp.opacity.to_bits());
    }
}

/// Write `patch` atomically to `path` if `epoch` still equals `at`.
pub fn write_patch(path: &Path, key: u64, patch: &AiPatch, epoch: &Arc<Mutex<u64>>, at: u64) -> Result<(), String> {
    let mut body = Vec::with_capacity(patch.data.len() * 6);
    for p in &patch.data {
        for &c in p {
            body.extend_from_slice(&f16_bits(c).to_le_bytes());
        }
    }
    let packed = miniz_oxide::deflate::compress_to_vec(&body, 6);
    let mut bytes = Vec::with_capacity(HEADER_LEN + packed.len());
    bytes.extend_from_slice(MAGIC);
    bytes.extend_from_slice(&key.to_le_bytes());
    bytes.extend_from_slice(&(patch.width as u64).to_le_bytes());
    bytes.extend_from_slice(&(patch.height as u64).to_le_bytes());
    for r in patch.rect {
        bytes.extend_from_slice(&r.to_bits().to_le_bytes());
    }
    bytes.extend_from_slice(&(body.len() as u64).to_le_bytes());
    bytes.extend_from_slice(&fnv(&body).to_le_bytes());
    bytes.extend_from_slice(&packed);

    if let Some(dir) = path.parent() {
        std::fs::create_dir_all(dir).map_err(|e| e.to_string())?;
    }
    static NEXT: AtomicUsize = AtomicUsize::new(0);
    let tmp = path.with_extension(format!("{}-{}.tmp", std::process::id(), NEXT.fetch_add(1, Ordering::Relaxed)));
    std::fs::write(&tmp, &bytes).map_err(|e| e.to_string())?;
    let guard = epoch.lock().unwrap_or_else(PoisonError::into_inner);
    let res = if *guard != at {
        Err("AI Remove cache was cleared while computing this patch".into())
    } else {
        match std::fs::rename(&tmp, path) {
            Ok(()) => Ok(()),
            Err(_) if read_patch(path, key).is_some() => Ok(()),
            Err(e) => Err(e.to_string()),
        }
    };
    drop(guard);
    let _ = std::fs::remove_file(&tmp);
    res
}

/// Read and verify a `.lcinp` patch for `key`. Returns `None` on missing, corrupt, or hostile files.
pub fn read_patch(path: &Path, key: u64) -> Option<AiPatch> {
    let b = std::fs::read(path).ok()?;
    if b.len() < HEADER_LEN || b.get(..8)? != MAGIC {
        return None;
    }
    let word = |idx: usize| -> Option<u64> {
        let start = 8 + idx * 8;
        b.get(start..start + 8)?.try_into().ok().map(u64::from_le_bytes)
    };
    if word(0)? != key {
        return None;
    }
    let width = usize::try_from(word(1)?).ok()?;
    let height = usize::try_from(word(2)?).ok()?;
    let rect = [f64::from_bits(word(3)?), f64::from_bits(word(4)?), f64::from_bits(word(5)?), f64::from_bits(word(6)?)];
    let body_len = usize::try_from(word(7)?).ok()?;
    let checksum = word(8)?;

    let pixels = width.checked_mul(height)?;
    if pixels == 0 || pixels > MAX_PATCH_PIXELS || body_len != pixels.checked_mul(6)? {
        return None;
    }
    if !rect.iter().all(|v| v.is_finite()) || rect[2] <= rect[0] || rect[3] <= rect[1] {
        return None;
    }
    let body = miniz_oxide::inflate::decompress_to_vec_with_limit(b.get(HEADER_LEN..)?, body_len).ok()?;
    if body.len() != body_len || fnv(&body) != checksum {
        return None;
    }
    let mut data = Vec::with_capacity(pixels);
    for px in body.as_chunks::<6>().0 {
        let c = |k: usize| f16_value(u16::from_le_bytes([px[2 * k], px[2 * k + 1]]));
        let rgb = [c(0), c(1), c(2)];
        if !rgb.iter().all(|v| v.is_finite()) {
            return None;
        }
        data.push(rgb);
    }
    Some(AiPatch { rect, width, height, data })
}

#[cfg(test)]
mod tests {
    use super::{read_patch, write_patch};
    use lightcraft_pipeline::spots::AiPatch;
    use std::sync::{Arc, Mutex};

    #[test]
    fn lcinp_roundtrip_preserves_hdr_and_rejects_corruption() {
        let dir = std::env::temp_dir().join(format!("lc-inpaint-cache-{}", std::process::id()));
        let path = dir.join("test.lcinp");
        let patch = AiPatch {
            rect: [0.1, 0.2, 0.5, 0.6],
            width: 4,
            height: 2,
            data: vec![
                [0.0, 0.25, 0.5],
                [1.0, 2.5, 12.0],
                [0.1, 0.2, 0.3],
                [0.4, 0.5, 0.6],
                [0.0; 3],
                [0.7, 0.8, 0.9],
                [3.0, 1.5, 0.2],
                [0.05, 0.1, 0.15],
            ],
        };
        let epoch = Arc::new(Mutex::new(1u64));
        write_patch(&path, 42, &patch, &epoch, 1).unwrap();
        let got = read_patch(&path, 42).unwrap();
        assert_eq!((got.width, got.height, got.rect), (patch.width, patch.height, patch.rect));
        for (a, b) in patch.data.iter().zip(&got.data) {
            for c in 0..3 {
                assert!((a[c] - b[c]).abs() <= a[c].abs() * 2e-3 + 1e-4, "{a:?} vs {b:?}");
            }
        }
        // Wrong key or corrupted tail is rejected cleanly
        assert!(read_patch(&path, 43).is_none());
        let mut raw = std::fs::read(&path).unwrap();
        if let Some(last) = raw.last_mut() {
            *last ^= 0xff;
        }
        std::fs::write(&path, &raw).unwrap();
        assert!(read_patch(&path, 42).is_none());
        let _ = std::fs::remove_dir_all(dir);
    }

    #[test]
    fn spot_key_tracks_convert_negative_changes_and_stays_stable_when_disabled() {
        let p = lightcraft_catalog::Photo::new(
            lightcraft_catalog::PhotoId(1),
            lightcraft_catalog::Source::Demo { scene: 0 },
            "scan.tif",
            "TIFF",
            64,
            64,
            "2026-12-10T00:00:00",
        );
        let mut ds = lightcraft_develop::DevelopSettings::default();
        ds.spots.push(lightcraft_develop::Spot {
            mode: lightcraft_develop::SpotMode::AiRemove,
            points: vec![lightcraft_geom::Point::new(0.5, 0.5)],
            ..Default::default()
        });
        let base_key = super::spot_key(&p, &ds, 0, "tag");
        let mut disabled = ds.clone();
        disabled.negative.exposure = 1.5;
        assert_eq!(super::spot_key(&p, &disabled, 0, "tag"), base_key, "disabled Convert Negative must not perturb ordinary cache keys");

        let mut neg = ds.clone();
        neg.negative.enabled = true;
        let neg_key = super::spot_key(&p, &neg, 0, "tag");
        assert_ne!(neg_key, base_key, "enabling Convert Negative must invalidate pre-conversion patches");

        neg.negative.exposure = 1.0;
        assert_ne!(super::spot_key(&p, &neg, 0, "tag"), neg_key, "changing Convert Negative parameters must invalidate cached patches");
    }

    #[test]
    fn spot_key_tracks_pre_spot_settings_and_ignores_post_spot_edits() {
        let p = lightcraft_catalog::Photo::new(
            lightcraft_catalog::PhotoId(2),
            lightcraft_catalog::Source::Demo { scene: 0 },
            "raw.dng",
            "DNG",
            128,
            128,
            "2026-12-30T00:00:00",
        );
        let mut ds = lightcraft_develop::DevelopSettings::default();
        ds.spots.push(lightcraft_develop::Spot {
            mode: lightcraft_develop::SpotMode::AiRemove,
            points: vec![lightcraft_geom::Point::new(0.5, 0.5)],
            ..Default::default()
        });
        let base = super::spot_key(&p, &ds, 0, "tag");
        assert_ne!(base, super::spot_key_v4(&p, &ds, 0, "tag"), "v5 key must stay distinct from legacy v4 key");

        // Post-spot edits must keep the cached patch valid for instant interactive sliders.
        let mut post = ds.clone();
        post.wb.temp = 7200.0;
        post.wb.tint = 15.0;
        post.light.exposure = 1.75;
        post.light.shadows = 65.0;
        post.color.saturation = 30.0;
        post.profile.id = "lc.vivid".into();
        post.spots[0].opacity = 60.0;
        assert_eq!(super::spot_key(&p, &post, 0, "tag"), base, "post-spot edits must not invalidate spot_key");

        // Pre-spot settings that alter `inpaint_tap` or RAW decoding must invalidate the key.
        let mut vig = ds.clone();
        vig.optics.vignetting = 40.0;
        assert_ne!(super::spot_key(&p, &vig, 0, "tag"), base, "optics vignetting must invalidate spot_key");

        let mut lt = ds.clone();
        lt.profile.camera_local_tone = !ds.profile.camera_local_tone;
        assert_ne!(super::spot_key(&p, &lt, 0, "tag"), base, "camera_local_tone must invalidate spot_key");

        let mut dcp = ds.clone();
        dcp.profile.id = "dcp:custom-camera".into();
        assert_ne!(super::spot_key(&p, &dcp, 0, "tag"), base, "DCP camera profile must invalidate spot_key");

        let mut dn = ds.clone();
        dn.enhance.denoise = 50.0;
        dn.enhance.denoise_on = Some(true);
        assert_ne!(super::spot_key(&p, &dn, 0, "tag"), base, "AI Denoise amount must invalidate spot_key");
    }
}
