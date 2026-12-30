# Local Changes vs. Upstream

This document summarizes the local features carried in this repository on top of upstream (`storytold/lightcraft`).

- **Active local branch:** `local-main`
- **Synced upstream commit (`storytold/lightcraft` `main`):** `154ee4b97` (2026-12-28)
- **Active local feature:** Local AI Object Removal (`feat/ai-inpaint` — pure-Rust FLUX.2-klein-4B FP8)
- **Previously local fix dropped (fixed upstream):** `fix/preset-dock` — upstream fixed collapsed flyout scrolling / scrollbar-`NaN` in PR #6028 (`bd3699591`) and `61cf0f9b5`, with acceptance tests covering Tools, Presets, and Library flyouts.
- **Code diff vs. upstream `154ee4b97` (excluding this file):** 70 files changed (24 added, 46 modified, 0 deleted; +10,125 / -56 lines). **~95% of added lines (+9,643)** live in 24 local-only files; existing upstream files carry only **+482 / -56 lines** of thin integration hooks.

---

## 1. Local AI Object Removal / Inpainting

Adds fully local, non-destructive AI object removal (**AI Remove**) built in pure Rust with zero `unsafe` code and no Python or C/C++ runtime dependencies.

### Highlights

- **Pure-Rust FLUX.2-klein-4B FP8 inference (`crates/ai-inpaint`):**
  - Implements **FLUX.2 [klein] 4B FP8** (4-step distilled, Apache-2.0) without needing a Qwen3 text encoder at runtime by using a precomputed ~15 MiB removal prompt embedding (`remove_and_fill.safetensors`), alongside `flux-2-klein-4b-fp8.safetensors` (~3.79 GiB) and `vae.safetensors` (~160 MiB).
  - Includes streaming FP8/BF16 safetensors loading, `AutoencoderKLFlux2`, 5 double-stream + 20 single-stream MMDiT blocks with 4-axis RoPE, `FlowMatchEulerDiscreteScheduler`, and multi-scale harmonic prefill.
  - Supports CPU execution via `candle-core`, Metal on macOS, and cross-platform GPU acceleration through the `InpaintAccel` trait.
- **Cross-platform `wgpu` WGSL GPU accelerator (`crates/gpu`):**
  - Implements `Flux2Accelerator` across Windows DX12, Linux Vulkan, and macOS Metal with 5 dedicated WGSL compute shaders.
  - Keeps transformer weights packed in FP8 on GPU with L2-swizzled GEMM, head-major Flash Attention, bounded staging upload flushes, non-blocking TDR-safe command submission, crash sentinel / shutdown gate guards, and automatic CPU fallback on GPU error.
- **Non-destructive pipeline & `.lcinp` cache (`crates/develop`, `crates/pipeline`, `crates/engine`):**
  - Adds `SpotMode::AiRemove` and optional `Spot.mask: Option<SegMask>` so AI Remove works both with painted brush strokes (continuous polyline distance + resolution-scaled outside feathering) and mask-backed selections (e.g., SAM 3 Object / Describe masks).
  - Runs inference via an invertible working-view scene-linear Rec.2020 ↔ sRGB transfer (`CropTransfer` with live WB/exposure normalization, invertible wide-gamut chroma compression, ratio-preserving HDR highlight rolloff, and signed shadow preservation) followed by smooth low-frequency perceptual OkLab harmonization (`harmonize_ai_patch`) against the unmasked dilation ring. Stores cached scene-linear pre-WB patches in `<library>/inpaint/<key>.lcinp` (compressed IEEE-754 f16 with FNV-1a checksum and hostile-input bounds, cache version `ai-inpaint-5` with seamless read-only `ai-inpaint-4` stand-in fallback and automatic cleanup on upgrade, complete pre-spot `spot_key` hashing, and AI Denoise source parity), and composites patches in both CPU and GPU render pipelines so post-removal WB, exposure, tone, crop, and opacity edits stay instant.
  - Runs interactive patches in a background worker with real stage-level progress reporting and model-loading feedback, and resolves uncached patches synchronously on export.
  - Configures model directory via `$LIGHTCRAFT_INPAINT_DIR` (default `<config>/models/flux2-klein`), mirrors via `LIGHTCRAFT_INPAINT_MIRRORS` / `inpaint-mirrors.txt`, and device settings in `inpaint-settings.json`.
  - Registers engine commands: `spot.aiRemove`, `inpaint.model.status`, `inpaint.model.download`, `inpaint.model.cancel`, `inpaint.model.install`, `inpaint.model.remove`, `inpaint.settings`, `inpaint.cache.clear`, and `inpaint.pump`.
- **Desktop UI & App Wiring (`crates/ui-egui`, `apps/`):**
  - Adds **AI Remove** mode to the Remove panel (with loading/computing status indicator and model setup button) and brush interaction in Detail retouch view.
  - Adds a **Remove Object** action in the Masking panel (below the 4-icon shape bar) to turn an active mask (including SAM 3 masks) into an `AiRemove` spot.
  - Adds `Dialog::InpaintModel` (licence/size notice, resumable download progress, install from local `.safetensors` file, open folder via `app.openInpaintModelFolder`, remove model) and **Settings ▸ Performance ▸ AI Remove** (Auto/CPU selection, active device & fallback info, last spot timing, model management, Clear Cache).
  - Enabled by default in `apps/lightcraft`, gated behind the optional `ai-inpaint` Cargo feature in `apps/lightcraft-cli`, and stubbed on `apps/lightcraft-web`.

### Merge-Friendly Architecture Choices

To keep future upstream syncs low-friction, local code is structured to avoid mutating high-churn upstream internals wherever possible:

1. **No catalog format `VERSION` bump (`crates/catalog` is 100% untouched):** Upstream bumps `catalog::journal::VERSION` frequently (v17 → v37 in two weeks). Keeping `crates/catalog` untouched avoids daily merge conflicts and prevents local builds from stealing upstream format version numbers on disk. `Spot.mask` uses `#[serde(default, skip_serializing_if = "Option::is_none")]`, and `Catalog.grids` deduplication works automatically via `DevelopSettings::visit_seg_masks(_mut)`.
2. **Scoped `AiSpotsGuard` instead of extending `SourceInfo`:** Precomputed `AiPatches` are bound for the render call via a panic-safe RAII thread-local guard (`lightcraft_pipeline::spots::AiSpotsGuard::enter`) read once during `Plan` creation, leaving `SourceInfo` 100% upstream-identical (zero edits to `files/load.rs`, `smart.rs`, `apps/lightcraft-web/src/wire.rs`, etc.).
3. **Self-contained engine modules (`crates/engine/src/inpaint/`):** AI Remove keeps its own `inpaint/download.rs` and local `fnv`/`f16` helpers in `inpaint/cache.rs`, leaving upstream's `segment.rs`, `segment/download.rs`, and `aidefringe.rs` 100% untouched.
4. **Quarantined UI modules:** App tick/download handling, dialog labels/body/confirm, Masking panel button, and Remove panel status live in `crates/ui-egui/src/dialogs/inpaint_model.rs`, and the Settings section lives in `crates/ui-egui/src/dialogs/settings/ai_remove.rs`. Upstream UI files (`app.rs`, `control.rs`, `dialogs/confirm.rs`, `dialogs/settings/performance.rs`, `panels/masking.rs`, etc.) only carry 1–7 line delegation hooks, and `crates/ui-egui/src/lib.rs` is untouched.
5. **Preserved upstream spot paths:** `spots::apply_with_alpha_ai` delegates verbatim to upstream's `spots::apply_with_alpha` whenever no `SpotMode::AiRemove` spot is present; GPU `spots` preserves upstream's `orig` snapshot / `single_fill` optimization and isolates AI compositing in a small `apply_ai_spot` helper.

---

## 2. Files Touched (70 code files + `LOCAL_CHANGES.md`)

### Workspace, Tooling & Apps (8 files)
| Status | File | Summary |
| --- | --- | --- |
| Modified | `Cargo.toml` | Register `lightcraft-ai-inpaint` workspace crate. |
| Modified | `Cargo.lock` | Lockfile updates for `lightcraft-ai-inpaint`. |
| Modified | `xtask/src/layers.rs` | Place `ai-inpaint` in Layer 3 and allow `ai-inpaint` → `gpu` intra-layer order. |
| Modified | `apps/lightcraft/Cargo.toml` | Enable `lightcraft-engine/ai-inpaint` feature in desktop app. |
| Modified | `apps/lightcraft/src/main.rs` | Wire `.with_default_inpaint_model()` during desktop session startup. |
| Modified | `apps/lightcraft/src/session.rs` | Wire `pick_inpaint_model` native `.safetensors` file picker service. |
| Modified | `apps/lightcraft-cli/Cargo.toml` | Expose optional `ai-inpaint` feature forwarding to `lightcraft-engine/ai-inpaint`. |
| Modified | `apps/lightcraft-web/src/web.rs` | Set `pick_inpaint_model: None` in web service table. |

### New Crate: `crates/ai-inpaint` (L3, 9 files)
| Status | File | Summary |
| --- | --- | --- |
| Added | `crates/ai-inpaint/Cargo.toml` | Crate manifest (`candle-core`, `safetensors`, `lightcraft-fetch`, `sha2`, etc.). |
| Added | `crates/ai-inpaint/NOTICE` | Attribution and Apache-2.0 model/architecture notices for FLUX.2-klein-4B FP8. |
| Added | `crates/ai-inpaint/src/fetch.rs` | Pinned FLUX.2-klein file specs, exact sizes, SHA-256 checksums, and mirror resolution. |
| Added | `crates/ai-inpaint/src/lib.rs` | Crate root, `InpaintAccel` trait, model helpers, inference orchestration, and stage-level progress reporting. |
| Added | `crates/ai-inpaint/src/prefill.rs` | Multi-scale harmonic prefill for masked regions prior to diffusion. |
| Added | `crates/ai-inpaint/src/scheduler.rs` | `FlowMatchEulerDiscreteScheduler` (4-step distilled schedule). |
| Added | `crates/ai-inpaint/src/transformer.rs` | `Flux2Transformer2DModel` (5 double + 20 single MMDiT blocks, 4-axis RoPE, timestep embeddings). |
| Added | `crates/ai-inpaint/src/vae.rs` | `AutoencoderKLFlux2` encoder/decoder. |
| Added | `crates/ai-inpaint/src/weights.rs` | Streaming FP8 (`F8_E4M3`) / BF16 safetensors loader, weight structs, file classifier, and header validation. |

### Data Model (`crates/develop`, 1 file)
| Status | File | Summary |
| --- | --- | --- |
| Modified | `crates/develop/src/settings.rs` | Add `SpotMode::AiRemove`, optional `Spot.mask: Option<SegMask>`, and visit spot masks in `visit_seg_masks(_mut)`. |

### Rendering Pipeline & GPU (`crates/pipeline`, `crates/gpu`, 16 files)
| Status | File | Summary |
| --- | --- | --- |
| Added | `crates/pipeline/src/spots/ai.rs` | `AiPatch`, `AiPatches`, `AiSpotsGuard` scoped binding, invertible working-view wide-gamut/HDR `CropTransfer`, smooth low-frequency OkLab `harmonize_ai_patch`, mask/polyline rasterization, elliptical dilation, and `apply_ai_spot` compositing. |
| Modified | `crates/pipeline/src/lib.rs` | Read `spots::current_ai_spots()` into `Plan`, mix into `pre_nr_key`, pass AI patches to `spots::apply_with_alpha_ai`, and expose canonical mask evaluation + `inpaint_tap`. |
| Modified | `crates/pipeline/src/spots.rs` | Re-export `harmonize_ai_patch`, skip `AiRemove` in `layout()`, add `apply_with_alpha_ai` wrapper preserving upstream `apply_with_alpha`, and add `mask: None` to test `Spot` literals. |
| Modified | `crates/pipeline/src/spots/pinned.rs` | Add `mask: None` to test `Spot` literal. |
| Modified | `crates/pipeline/src/tests_signed_retouch.rs` | Add `mask: None` to test `Spot` literal. |
| Modified | `crates/pipeline/src/tests_window.rs` | Add `mask: None` to test `Spot` literals. |
| Modified | `crates/gpu/Cargo.toml` | Add optional `lightcraft-ai-inpaint` dependency and `ai-inpaint` feature. |
| Added | `crates/gpu/src/inpaint.rs` | `wgpu` WGSL `Flux2Accelerator` implementation, device lifecycle, upload flushing, timeout, and CPU fallback tracking. |
| Added | `crates/gpu/src/wgsl/flux2_attn.wgsl` | Head-major Flash Attention WGSL compute shader. |
| Added | `crates/gpu/src/wgsl/flux2_matmul.wgsl` | FP8 (`F8_E4M3`) and F32 tiled L2-swizzled GEMM compute shaders. |
| Added | `crates/gpu/src/wgsl/flux2_ops.wgsl` | LayerNorm/modulation, QKV norm + RoPE, SwiGLU, and 2D copy compute kernels. |
| Added | `crates/gpu/src/wgsl/flux2_vae.wgsl` | VAE convolution compute shader. |
| Added | `crates/gpu/src/wgsl/flux2_vae_ops.wgsl` | VAE GroupNorm+SiLU, upsample, layout conversion, and patchify/unpatchify kernels. |
| Modified | `crates/gpu/src/lib.rs` | Export `inpaint` module behind `ai-inpaint` feature. |
| Modified | `crates/gpu/src/render.rs` | Interleave `SpotMode::AiRemove` via `apply_ai_spot` helper while preserving upstream `orig` snapshot / `single_fill` logic. |
| Modified | `crates/gpu/tests/it/equivalence.rs` | Add `mask: None` to two test `Spot` literals. |

### Engine (`crates/engine`, 16 files)
| Status | File | Summary |
| --- | --- | --- |
| Modified | `crates/engine/Cargo.toml` | Add optional `ai-inpaint` feature wiring `lightcraft-ai-inpaint` and `lightcraft-gpu/ai-inpaint`. |
| Added | `crates/engine/src/inpaint.rs` | `Inpainter` state, model management, settings persistence, patch resolution (with read-only `v4` stand-in fallback), scheduling, polling, and export build recipe (`ForRender`). |
| Added | `crates/engine/src/inpaint/cache.rs` | `.lcinp` binary patch cache reader/writer (`ai-inpaint-5` + `v4` stand-in key), self-contained `fnv`/`f16` helpers, pre-spot `spot_key` hashing, and atomic writes. |
| Added | `crates/engine/src/inpaint/download.rs` | Self-contained background model downloader for FLUX.2-klein (leaving `segment/download.rs` untouched). |
| Added | `crates/engine/src/inpaint/worker.rs` | Background inference worker thread, AI Denoise source parity, working-view + OkLab patch computation, superseded `v4` cache cleanup, and stage-level activity progress updates. |
| Added | `crates/engine/src/cmd/inpaint.rs` | Engine commands: `spot.aiRemove`, `inpaint.model.*`, `inpaint.settings`, `inpaint.cache.clear`, and `inpaint.pump`. |
| Modified | `crates/engine/src/cmd.rs` | Register `cmd::inpaint` module and specs. |
| Modified | `crates/engine/src/cmd/film_defects.rs` | Add `mask: None` to `Spot` literal. |
| Modified | `crates/engine/src/cmd/masks.rs` | Handle `SpotMode::AiRemove` in `spot.add` / `spot.update` / `spot.refreshSource` and initialize `mask: None`. |
| Modified | `crates/engine/src/config.rs` | Add `default_inpaint_dir()` and `Session::with_default_inpaint_model()`. |
| Modified | `crates/engine/src/errors.rs` | Add `AiModel::Flux2Klein`. |
| Modified | `crates/engine/src/import/job.rs` | Initialize `ai_inpaint: None` on import `RenderJob`. |
| Modified | `crates/engine/src/lib.rs` | Export `inpaint` module and add `inpainter` field to `Session`. |
| Modified | `crates/engine/src/media/render.rs` | Add `ai_inpaint` to `RenderJob` and bind resolved patches via `AiSpotsGuard::enter`. |
| Modified | `crates/engine/src/media/session.rs` | Attach `ForRender` AI patches to renders/exports and mix into cache keys. |
| Modified | `crates/engine/src/tests/film_defects.rs` | Add `mask: None` to two test `Spot` literals. |

### UI (`crates/ui-egui`, 20 files)
| Status | File | Summary |
| --- | --- | --- |
| Added | `crates/ui-egui/src/dialogs/inpaint_model.rs` | AI Remove model dialog, app tick/offer/toast methods, confirm/label helpers, Masking panel button, and Remove panel status widget. |
| Added | `crates/ui-egui/src/dialogs/settings/ai_remove.rs` | **Settings ▸ Performance ▸ AI Remove** UI section. |
| Added | `crates/ui-egui/src/tests/ai_inpaint.rs` | Headless UI tests for AI Remove consent dialog, download reporting, folder command, and Settings section. |
| Modified | `crates/ui-egui/src/app.rs` | Thin hooks: enable background inpainting on session and open consent dialog on `ErrorKind::ModelMissing(Flux2Klein)` (7 lines). |
| Modified | `crates/ui-egui/src/app/frame.rs` | Poll `self.ai_inpaint_tick(ctx)` on each UI frame (1 line). |
| Modified | `crates/ui-egui/src/control.rs` | Add `Dialog::InpaintModel` to `dialog_stays_open` (1 line). |
| Modified | `crates/ui-egui/src/dialogs.rs` | Delegate `Dialog::InpaintModel` title, labels, body, and keep-open checks to `inpaint_model` (keeping `SamState` upstream-identical). |
| Modified | `crates/ui-egui/src/dialogs/confirm.rs` | Delegate `Dialog::InpaintModel` confirmation to `inpaint_model::confirm_inpaint_dialog` (1 line). |
| Modified | `crates/ui-egui/src/dialogs/settings/performance.rs` | Include `ai_remove` submodule and call `ai_remove::section(app, ui, t)` (4 lines). |
| Modified | `crates/ui-egui/src/menus.rs` | Enablement check for `app.openInpaintModelFolder` (1 line). |
| Modified | `crates/ui-egui/src/menus/run.rs` | Dispatch `app.openInpaintModelFolder` to `show_inpaint_model_folder` (1 line). |
| Modified | `crates/ui-egui/src/menus/ui_commands.rs` | Register `app.openInpaintModelFolder` UI command metadata (1 line). |
| Modified | `crates/ui-egui/src/panels/detail/retouch.rs` | Handle `"airemove"` brush tool stroke collection and dashed bounding box for mask-backed spots using theme tokens. |
| Modified | `crates/ui-egui/src/panels/masking.rs` | Call `inpaint_model::mask_remove_object_button(app, ui, m.id)` below the 4-icon shape bar (1 line). |
| Modified | `crates/ui-egui/src/panels/right/crop.rs` | Add **AI Remove** mode in Remove dropdown, call `inpaint_model::remove_panel_status`, and hide Refresh Source on AI spots. |
| Modified | `crates/ui-egui/src/panels/right/remove_controls_flow_tests.rs` | Add `mask: None` to test `Spot` literals. |
| Modified | `crates/ui-egui/src/services.rs` | Add `pick_inpaint_model: Option<PickFiles>` to `Services`. |
| Modified | `crates/ui-egui/src/state.rs` | Add `inpaint_downloading` flag to `UiState`. |
| Modified | `crates/ui-egui/src/state/dialog.rs` | Add `Dialog::InpaintModel { error }` variant. |
| Modified | `crates/ui-egui/src/tests.rs` | Register `mod ai_inpaint`. |

---

## 3. Remaining Touchpoints on Future Upstream Syncs

1. **New upstream `Spot { ... }` literals without `..Default::default()`:** Because `Spot` carries `mask: Option<SegMask>`, any newly added upstream `Spot { ... }` struct literal that omits `..Default::default()` will need `mask: None`.
2. **Core spot & render wiring:** `crates/pipeline/src/spots.rs`, `crates/gpu/src/render.rs`, `crates/engine/src/media/session.rs`, and `crates/engine/src/cmd/masks.rs` are the main shared files where upstream evolves spot/render caching.
3. **Upstream AI inpainting:** Watch `storytold/lightcraft` for any future native AI inpainting / `SpotMode` additions.

---

## 4. Upstream Sync SOP (For AI Agents)

Follow this procedure when syncing `upstream/main` into `local-main`.

### Guardrails
- **Never push** to `origin`/`upstream`, force-push, or delete branches unless the user explicitly asks.
- **Stop and ask the user** if upstream introduces a **fundamental feature conflict** (e.g., native AI inpainting, conflicting `SpotMode`, or incompatible pipeline rewrite).
- Always report honestly which checks/tests ran and passed vs. which did not run.

### Step 1 — Pre-Flight & Dry-Run (Read-Only)
1. Confirm current branch is `local-main` and working tree is clean (`git status -s`).
2. Read `LOCAL_CHANGES.md` to load active local features and merge-friendly invariants.
3. Fetch upstream and **pin an explicit commit SHA** (prevents background IDE auto-fetch from moving `upstream/main` mid-sync):
   ```powershell
   git fetch upstream main
   $TARGET = git rev-parse FETCH_HEAD
   ```
4. Check for overlapping upstream features or upstream fixes that supersede local fixes:
   ```powershell
   git log --oneline HEAD..$TARGET --grep="inpaint|AI Remove|SpotMode|flux|lama" -i
   ```
   Also inspect upstream logs on files touched by any local bugfixes; if upstream already fixed a bug, drop the local fix cleanly.
5. Run a read-only dry-run merge to preview exact conflicts:
   ```powershell
   git merge-tree --write-tree --name-only HEAD $TARGET
   ```
   If a fundamental feature conflict appears, stop and report before editing the working tree.

### Step 2 — Merge & Resolve Conflicts
1. Start the merge without committing:
   ```powershell
   git merge --no-commit --no-ff $TARGET
   ```
2. Reset `Cargo.lock` to upstream first so Cargo regenerates only the minimal local delta:
   ```powershell
   git checkout $TARGET -- Cargo.lock
   ```
3. Restore any superseded local fixes or protected upstream files verbatim to `$TARGET` (`git checkout $TARGET -- <paths>`).
4. **Preserve merge-friendly invariants while resolving conflicts:**
   - **Keep `crates/catalog/` 100% upstream** — never bump `catalog::journal::VERSION` locally.
   - **Keep `SourceInfo` 100% upstream** — pass AI Remove patches via RAII `lightcraft_pipeline::spots::AiSpotsGuard`, never by adding fields to `SourceInfo` (keeps `files/load.rs`, `smart.rs`, `apps/lightcraft-web/src/wire.rs` untouched).
   - **Keep `segment.rs`, `segment/download.rs`, and `aidefringe.rs` 100% upstream** — keep `inpaint/download.rs` and `inpaint/cache.rs` self-contained.
   - **Keep `crates/ui-egui/src/lib.rs` 100% upstream** and keep UI logic quarantined in `dialogs/inpaint_model.rs` and `dialogs/settings/ai_remove.rs` (1–7 line hooks only in upstream UI files).
   - **Preserve upstream spot/render behavior** — when no `SpotMode::AiRemove` spot is present, CPU (`spots::apply_with_alpha_ai`) and GPU (`gpu/src/render.rs`) must match upstream identically.
5. Proactively scan for new upstream `Spot { ... }` struct literals missing `..Default::default()` and add `mask: None` before compiling.

### Step 3 — Verify (Windows Memory-Safe)
1. Check free Windows virtual commit charge before running Cargo:
   ```powershell
   Get-CimInstance Win32_OperatingSystem | Select-Object FreePhysicalMemory, FreeVirtualMemory
   ```
   Use `-j 1` if `FreeVirtualMemory` < 10 GB, or `-j 2` if 10–40 GB (avoids `rustc`/`link.exe` commit-charge OOM `os error 1455` / `LNK1102`).
2. Run fast static and compile gates:
   ```powershell
   git diff --check
   cargo fmt --check
   cargo xtask layers
   cargo xtask roots
   cargo xtask assets
   cargo check -j 2 -p lightcraft-develop -p lightcraft-catalog -p lightcraft-pipeline -p lightcraft-ai-inpaint -p lightcraft-gpu -p lightcraft-engine -p lightcraft-ui-egui -p lightcraft -p lightcraft-cli --features lightcraft-cli/ai-inpaint
   ```
   Also verify `lightcraft-engine` compiles **without** `ai-inpaint` (default features) so `#[cfg(feature = "ai-inpaint")]` gates stay valid.
3. Run fast targeted tests (and broader tests if requested/budgeted):
   ```powershell
   cargo test -j 2 -p lightcraft-ai-inpaint -p lightcraft-develop -p lightcraft-catalog
   cargo test -j 2 -p lightcraft-pipeline --lib spots
   ```

### Step 4 — Audit Diff, Update `LOCAL_CHANGES.md`, and Commit
1. Audit staged changes strictly against the **pinned `$TARGET`** (not floating `upstream/main`):
   ```powershell
   git add -A; git reset -- LOCAL_CHANGES.md
   git diff --cached --name-status $TARGET
   git diff --cached --stat $TARGET
   ```
   Confirm 0 deleted upstream files and 0 unintended drift in protected upstream files (`crates/catalog/*`, `segment*`, `aidefringe.rs`, `files/load.rs`, `smart.rs`, `ui-egui/src/lib.rs`).
2. Update `LOCAL_CHANGES.md` with the new synced SHA, date, any dropped fixes, and updated file table, verifying 0 missing files against `git diff --cached --name-only $TARGET`.
3. Create two clean commits on `local-main`:
   - **Commit 1 (code merge):** `Merge upstream/main (<short-sha>) into local-main`
   - **Commit 2 (docs):** `docs: update LOCAL_CHANGES.md for upstream sync (<short-sha>)`
4. Report to the user: synced SHA, any upstream fixes that superseded local changes, any new conflicts/touchpoints, and exact checks/tests run vs. not run.
