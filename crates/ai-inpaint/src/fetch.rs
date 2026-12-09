//! Downloading the Big-LaMa model, only when the user asks for it.
//!
//! Built on `lightcraft-fetch` (resumable HTTPS downloads, SHA-256 verification, configurable
//! mirrors). Nothing in LightCraft requires the model: without it, AI Remove reports that the
//! model is not installed and every other feature works.

pub use lightcraft_fetch::*;

use std::path::Path;

/// Official converted Big-LaMa generator checkpoint (`big-lama.safetensors`, ~195 MiB, Apache-2.0).
/// Pinned by exact byte length and SHA-256.
pub const BIG_LAMA_FILES: &[FileSpec] = &[FileSpec {
    name: crate::WEIGHTS_FILE,
    size: Some(BIG_LAMA_WEIGHTS_SIZE),
    sha256: Some(BIG_LAMA_SHA256),
    max: 256 << 20,
}];

/// Exact size of the pinned `big-lama.safetensors` (~195 MiB).
pub const BIG_LAMA_WEIGHTS_SIZE: u64 = 204_342_884;

/// SHA-256 of the pinned `big-lama.safetensors`.
pub const BIG_LAMA_SHA256: &str = "326ae1889b92d07c8819c35eaf561f8b290d057536eeb12524b72997f31005ec";

/// Default ungated mirror for Big-LaMa (Apache-2.0 generator weights).
pub const DEFAULT_MIRRORS: &[&str] = &["https://huggingface.co/michaelgold/big-lama/resolve/main"];

/// Environment variable with extra mirrors (base URLs separated by commas, spaces or newlines),
/// tried before [`DEFAULT_MIRRORS`].
pub const MIRRORS_ENV: &str = "LIGHTCRAFT_INPAINT_MIRRORS";

/// Optional bearer token environment variable for private mirrors.
pub const TOKEN_ENV: &str = "LIGHTCRAFT_INPAINT_TOKEN";

/// The mirrors to try for Big-LaMa, in order: environment variable, mirrors file, defaults.
pub fn mirrors(env: Option<&str>, file: Option<&Path>) -> Vec<String> {
    lightcraft_fetch::mirrors(env, file, DEFAULT_MIRRORS)
}

/// Download settings for Big-LaMa.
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
