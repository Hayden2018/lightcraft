//! Downloading the FLUX.2-klein-4B FP8 AI Remove model files, only when the user asks for it.
//!
//! Built on `lightcraft-fetch` (resumable HTTPS downloads, SHA-256 verification, configurable
//! mirrors). Nothing in LightCraft requires the model: without it, AI Remove reports that the
//! model is not installed and every other feature works.

pub use lightcraft_fetch::*;

use std::path::Path;

/// Exact byte length of `flux-2-klein-4b-fp8.safetensors` (~3.79 GiB, Apache-2.0).
pub const TRANSFORMER_SIZE: u64 = 4_070_624_520;
/// SHA-256 of `flux-2-klein-4b-fp8.safetensors`.
pub const TRANSFORMER_SHA256: &str = "97ed34fe0567e436200f2faee3939b88f2b5d99f8af2a4dc16532c4245c0ccb6";

/// Exact byte length of `vae.safetensors` (`AutoencoderKLFlux2`, ~160 MiB, Apache-2.0).
pub const VAE_SIZE: u64 = 168_120_878;
/// SHA-256 of `vae.safetensors`.
pub const VAE_SHA256: &str = "ca70d2202afe6415bdbcb8793ba8cd99fd159cfe6192381504d6c4d3036e0f04";

/// Exact byte length of `remove_and_fill.safetensors` (precomputed Qwen3 removal prompt embedding, ~15 MiB).
pub const EMBED_SIZE: u64 = 15_729_104;
/// SHA-256 of `remove_and_fill.safetensors`.
pub const EMBED_SHA256: &str = "447a2832cf5ea74665342a9e8f4441300a3b6c5610bf82ed7d6cfbed6a29820c";

/// Combined download size of all FLUX.2-klein-4B FP8 model files (~3.96 GiB).
pub const TOTAL_MODEL_BYTES: u64 = TRANSFORMER_SIZE + VAE_SIZE + EMBED_SIZE;

/// Model files required inside the FLUX.2-klein model directory.
pub const FLUX2_KLEIN_FILES: &[FileSpec] = &[
    FileSpec { name: crate::TRANSFORMER_FILE, size: Some(TRANSFORMER_SIZE), sha256: Some(TRANSFORMER_SHA256), max: 5 << 30 },
    FileSpec { name: crate::VAE_FILE, size: Some(VAE_SIZE), sha256: Some(VAE_SHA256), max: 512 << 20 },
    FileSpec { name: crate::EMBED_FILE, size: Some(EMBED_SIZE), sha256: Some(EMBED_SHA256), max: 64 << 20 },
];

/// Default mirrors (empty until a combined mirror hosts all three files; users can set
/// `LIGHTCRAFT_INPAINT_MIRRORS` or `inpaint-mirrors.txt`, or place the files in the model folder).
pub const DEFAULT_MIRRORS: &[&str] = &[];

/// Environment variable with extra mirrors (base URLs separated by commas, spaces or newlines),
/// tried before [`DEFAULT_MIRRORS`].
pub const MIRRORS_ENV: &str = "LIGHTCRAFT_INPAINT_MIRRORS";

/// Optional bearer token environment variable for private mirrors.
pub const TOKEN_ENV: &str = "LIGHTCRAFT_INPAINT_TOKEN";

/// The mirrors to try for FLUX.2-klein, in order: environment variable, mirrors file, defaults.
pub fn mirrors(env: Option<&str>, file: Option<&Path>) -> Vec<String> {
    lightcraft_fetch::mirrors(env, file, DEFAULT_MIRRORS)
}

/// Download settings for FLUX.2-klein.
pub fn options() -> Options {
    Options { token_env: Some(TOKEN_ENV), ..Options::default() }
}

#[cfg(test)]
mod tests {
    use super::{DEFAULT_MIRRORS, MIRRORS_ENV, mirrors};
    use std::path::Path;

    #[test]
    fn mirrors_include_env_before_defaults() {
        let m = mirrors(Some("https://a.example/models/"), Some(Path::new("/nonexistent/inpaint-mirrors.txt")));
        assert_eq!(m.len(), 1 + DEFAULT_MIRRORS.len());
        assert_eq!(m[0], "https://a.example/models");
        assert!(!MIRRORS_ENV.is_empty());
    }
}
