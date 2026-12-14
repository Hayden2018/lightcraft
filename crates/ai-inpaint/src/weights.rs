//! Streaming safetensors loader for FLUX.2-klein-4B FP8 (`F8_E4M3` + `BF16` + `F32`),
//! `AutoencoderKLFlux2`, and precomputed Qwen3 prompt embeddings (`remove_and_fill.safetensors`).
//!
//! Reads tensor-by-tensor via `File::seek` + `read_exact` so peak load RAM stays near the FP8
//! checkpoint footprint (~4.2 GB) instead of duplicating or expanding to 16 GB F32.

use std::collections::HashMap;
use std::fs::File;
use std::io::{Read, Seek, SeekFrom};
use std::path::Path;

use rayon::prelude::*;

use crate::{Error, Result};

/// Hyperparameters for `Flux2Transformer2DModel` + `AutoencoderKLFlux2`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Flux2Config {
    pub hidden_dim: usize,
    pub num_heads: usize,
    pub head_dim: usize,
    pub num_double_layers: usize,
    pub num_single_layers: usize,
    pub mlp_hidden_dim: usize,
    pub in_channels: usize,
    pub joint_attention_dim: usize,
    pub timestep_channels: usize,
    pub axes_dims: [usize; 4],
    pub rope_theta: f64,
    pub eps: f32,
    pub vae_channels: [usize; 4],
    pub vae_latent_ch: usize,
    pub vae_groups: usize,
    pub vae_bn_eps: f32,
    pub text_seq_len: usize,
}

impl Flux2Config {
    /// Production `black-forest-labs/FLUX.2-klein-4b-fp8` + `AutoencoderKLFlux2`.
    pub const KLEIN_4B: Self = Self {
        hidden_dim: 3072,
        num_heads: 24,
        head_dim: 128,
        num_double_layers: 5,
        num_single_layers: 20,
        mlp_hidden_dim: 9216,
        in_channels: 128,
        joint_attention_dim: 7680,
        timestep_channels: 256,
        axes_dims: [32, 32, 32, 32],
        rope_theta: 2000.0,
        eps: 1e-6,
        vae_channels: [128, 256, 512, 512],
        vae_latent_ch: 32,
        vae_groups: 32,
        vae_bn_eps: 1e-4,
        text_seq_len: 512,
    };

    /// Tiny synthetic config for fast CPU ↔ GPU equivalence unit tests.
    pub const TINY_TEST: Self = Self {
        hidden_dim: 64,
        num_heads: 2,
        head_dim: 32,
        num_double_layers: 1,
        num_single_layers: 1,
        mlp_hidden_dim: 128,
        in_channels: 16,
        joint_attention_dim: 32,
        timestep_channels: 32,
        axes_dims: [8, 8, 8, 8],
        rope_theta: 2000.0,
        eps: 1e-6,
        vae_channels: [32, 32, 64, 64],
        vae_latent_ch: 4,
        vae_groups: 8,
        vae_bn_eps: 1e-4,
        text_seq_len: 8,
    };
}

/// OCP FP8 E4M3FN (`1` sign, `4` exp bias `7`, `3` mantissa; `0x7f`/`0xff` = NaN → `0.0`) decode.
#[inline]
pub const fn fp8_e4m3fn_to_f32(b: u8) -> f32 {
    let sign = (b >> 7) & 1;
    let exp = (b >> 3) & 0x0f;
    let mant = b & 0x07;
    if exp == 0x0f && mant == 0x07 {
        return 0.0;
    }
    let val = if exp == 0 {
        (mant as f32) * (1.0 / 512.0)
    } else {
        let bits = ((exp as u32 + 120) << 23) | ((mant as u32) << 20);
        f32::from_bits(bits)
    };
    if sign != 0 { -val } else { val }
}

/// Compile-time 256-entry OCP FP8 E4M3FN lookup table.
pub const FP8_E4M3_LUT: [f32; 256] = {
    let mut lut = [0.0f32; 256];
    let mut i = 0usize;
    while i < 256 {
        lut[i] = fp8_e4m3fn_to_f32(i as u8);
        i += 1;
    }
    lut
};

#[inline]
pub fn bf16_to_f32(bits: u16) -> f32 {
    f32::from_bits(u32::from(bits) << 16)
}

#[inline]
fn f16_to_f32(bits: u16) -> f32 {
    let sign = (bits >> 15) & 1;
    let exp = ((bits >> 10) & 0x1f) as i32;
    let mant = (bits & 0x03ff) as f32;
    let v = if exp == 0 {
        mant * (1.0 / 1024.0) * 2f32.powi(-14)
    } else if exp == 31 {
        0.0
    } else {
        (1.0 + mant * (1.0 / 1024.0)) * 2f32.powi(exp - 15)
    };
    if sign != 0 { -v } else { v }
}

/// Compact FP8 E4M3FN linear weight `[out_dim, in_dim]` (row-major) + per-tensor scale.
#[derive(Clone, Debug)]
pub struct Fp8Linear {
    pub weight: Vec<u8>,
    pub weight_scale: f32,
    pub out_dim: usize,
    pub in_dim: usize,
}

impl Fp8Linear {
    /// Dequantize into `[out_dim, in_dim]` row-major `f32` (for CPU/Metal layer execution).
    pub fn dequantize_f32(&self) -> Vec<f32> {
        let s = self.weight_scale;
        let mut out = vec![0.0f32; self.weight.len()];
        out.par_iter_mut().zip(self.weight.par_iter()).for_each(|(dst, &b)| {
            *dst = FP8_E4M3_LUT[usize::from(b)] * s;
        });
        out
    }
}

/// Dense F32 linear weight without bias (`[out_dim, in_dim]`, row-major).
#[derive(Clone, Debug)]
pub struct F32Linear {
    pub weight: Vec<f32>,
    pub out_dim: usize,
    pub in_dim: usize,
}

/// Dense F32 linear weight with bias (`[out_dim, in_dim]`, row-major).
#[derive(Clone, Debug)]
pub struct LinearBiasW {
    pub weight: Vec<f32>,
    pub bias: Vec<f32>,
    pub out_dim: usize,
    pub in_dim: usize,
}

/// Conv2d weight `[out_c, in_c, k, k]` (OIHW) + bias `[out_c]`.
#[derive(Clone, Debug)]
pub struct Conv2dW {
    pub weight: Vec<f32>,
    pub bias: Vec<f32>,
    pub out_c: usize,
    pub in_c: usize,
    pub k: usize,
}

/// GroupNorm affine parameters `[c]`.
#[derive(Clone, Debug)]
pub struct GroupNormW {
    pub weight: Vec<f32>,
    pub bias: Vec<f32>,
    pub c: usize,
}

#[derive(Clone, Debug)]
pub struct DoubleBlockW {
    pub img_q_norm: Vec<f32>,
    pub img_k_norm: Vec<f32>,
    pub img_qkv: Fp8Linear,
    pub img_proj: Fp8Linear,
    pub img_mlp_in: Fp8Linear,
    pub img_mlp_out: Fp8Linear,
    pub txt_q_norm: Vec<f32>,
    pub txt_k_norm: Vec<f32>,
    pub txt_qkv: Fp8Linear,
    pub txt_proj: Fp8Linear,
    pub txt_mlp_in: Fp8Linear,
    pub txt_mlp_out: Fp8Linear,
}

#[derive(Clone, Debug)]
pub struct SingleBlockW {
    pub q_norm: Vec<f32>,
    pub k_norm: Vec<f32>,
    /// Fused `[3 * hidden_dim + 2 * mlp_hidden_dim, hidden_dim]`: Q | K | V | SwiGLU_gate | SwiGLU_up.
    pub linear1: Fp8Linear,
    /// Fused `[hidden_dim, hidden_dim + mlp_hidden_dim]`: attn_out | mlp_out.
    pub linear2: Fp8Linear,
}

#[derive(Clone, Debug)]
pub struct VaeResnetW {
    pub norm1: GroupNormW,
    pub conv1: Conv2dW,
    pub norm2: GroupNormW,
    pub conv2: Conv2dW,
    pub shortcut: Option<Conv2dW>,
}

#[derive(Clone, Debug)]
pub struct VaeAttnW {
    pub group_norm: GroupNormW,
    pub to_q: LinearBiasW,
    pub to_k: LinearBiasW,
    pub to_v: LinearBiasW,
    pub to_out: LinearBiasW,
}

#[derive(Clone, Debug)]
pub struct VaeDownBlockW {
    pub resnets: Vec<VaeResnetW>,
    pub downsample: Option<Conv2dW>,
}

#[derive(Clone, Debug)]
pub struct VaeUpBlockW {
    pub resnets: Vec<VaeResnetW>,
    pub upsample: Option<Conv2dW>,
}

#[derive(Clone, Debug)]
pub struct VaeWeights {
    pub bn_mean: Vec<f32>,
    pub bn_std: Vec<f32>,
    pub quant_conv: Conv2dW,
    pub post_quant_conv: Conv2dW,
    pub enc_conv_in: Conv2dW,
    pub enc_down: Vec<VaeDownBlockW>,
    pub enc_mid_res0: VaeResnetW,
    pub enc_mid_attn: VaeAttnW,
    pub enc_mid_res1: VaeResnetW,
    pub enc_norm_out: GroupNormW,
    pub enc_conv_out: Conv2dW,
    pub dec_conv_in: Conv2dW,
    pub dec_mid_res0: VaeResnetW,
    pub dec_mid_attn: VaeAttnW,
    pub dec_mid_res1: VaeResnetW,
    pub dec_up: Vec<VaeUpBlockW>,
    pub dec_norm_out: GroupNormW,
    pub dec_conv_out: Conv2dW,
}

/// Complete FLUX.2-klein-4B FP8 weights + VAE + pre-projected removal prompt context.
#[derive(Clone, Debug)]
pub struct Flux2Weights {
    pub config: Flux2Config,
    /// Pre-projected `txt_in(prompt_embeds)` of shape `[text_seq_len * hidden_dim]`.
    pub prompt_ctx: Vec<f32>,
    pub img_in: F32Linear,
    pub time_in_1: F32Linear,
    pub time_in_2: F32Linear,
    pub double_mod_img: F32Linear,
    pub double_mod_txt: F32Linear,
    pub single_mod: F32Linear,
    pub double_blocks: Vec<DoubleBlockW>,
    pub single_blocks: Vec<SingleBlockW>,
    /// Final AdaLN shift linear `[hidden_dim, hidden_dim]` (first half of BFL `final_layer.adaLN_modulation.1`).
    pub final_mod_shift: F32Linear,
    /// Final AdaLN scale linear `[hidden_dim, hidden_dim]` (second half of BFL `final_layer.adaLN_modulation.1`).
    pub final_mod_scale: F32Linear,
    pub final_linear: F32Linear,
    pub vae: VaeWeights,
}

// ---------------------------------------------------------------------------------------------------------------------
// Streaming safetensors reader (supports F8_E4M3, BF16, F16, F32, I64)

#[derive(Clone, Debug)]
struct TensorMeta {
    dtype: String,
    shape: Vec<usize>,
    start: u64,
    end: u64,
}

struct SafetensorsFile {
    file: File,
    data_start: u64,
    tensors: HashMap<String, TensorMeta>,
}

const MAX_HEADER_BYTES: u64 = 64 << 20;

impl SafetensorsFile {
    fn open(path: &Path) -> Result<Self> {
        let mut file = File::open(path).map_err(|e| Error::Model(format!("{}: {e}", path.display())))?;
        let file_len = file.metadata().map_err(|e| Error::Model(format!("{}: {e}", path.display())))?.len();
        if file_len < 8 {
            return Err(Error::Model(format!("{}: truncated safetensors file", path.display())));
        }
        let mut len_buf = [0u8; 8];
        file.read_exact(&mut len_buf).map_err(|e| Error::Model(format!("{}: {e}", path.display())))?;
        let header_len = u64::from_le_bytes(len_buf);
        if header_len == 0 || header_len > MAX_HEADER_BYTES || 8 + header_len > file_len {
            return Err(Error::Model(format!("{}: invalid safetensors header length {header_len}", path.display())));
        }
        let mut header_bytes = vec![0u8; header_len as usize];
        file.read_exact(&mut header_bytes).map_err(|e| Error::Model(format!("{}: {e}", path.display())))?;
        let header: serde_json::Value =
            serde_json::from_slice(&header_bytes).map_err(|e| Error::Model(format!("{}: invalid header JSON: {e}", path.display())))?;
        let obj = header.as_object().ok_or_else(|| Error::Model(format!("{}: header is not a JSON object", path.display())))?;
        let data_start = 8 + header_len;
        let data_len = file_len - data_start;
        let mut tensors = HashMap::with_capacity(obj.len());
        for (k, v) in obj {
            if k == "__metadata__" {
                continue;
            }
            let dtype = v.get("dtype").and_then(|d| d.as_str()).ok_or_else(|| Error::Model(format!("missing dtype for `{k}`")))?.to_string();
            let shape: Vec<usize> = v
                .get("shape")
                .and_then(|s| s.as_array())
                .ok_or_else(|| Error::Model(format!("missing shape for `{k}`")))?
                .iter()
                .map(|x| x.as_u64().and_then(|u| usize::try_from(u).ok()).ok_or_else(|| Error::Model(format!("bad shape dim in `{k}`"))))
                .collect::<Result<Vec<_>>>()?;
            let offsets = v.get("data_offsets").and_then(|o| o.as_array()).ok_or_else(|| Error::Model(format!("missing data_offsets for `{k}`")))?;
            let start = offsets.first().and_then(|x| x.as_u64()).ok_or_else(|| Error::Model(format!("bad start offset for `{k}`")))?;
            let end = offsets.get(1).and_then(|x| x.as_u64()).ok_or_else(|| Error::Model(format!("bad end offset for `{k}`")))?;
            if end < start || end > data_len {
                return Err(Error::Model(format!("out-of-bounds tensor `{k}` ({start}..{end} > {data_len})")));
            }
            tensors.insert(k.clone(), TensorMeta { dtype, shape, start, end });
        }
        Ok(Self { file, data_start, tensors })
    }

    fn has(&self, key: &str) -> bool {
        self.tensors.contains_key(key)
    }

    fn meta(&self, key: &str) -> Result<&TensorMeta> {
        self.tensors.get(key).ok_or_else(|| Error::Model(format!("missing tensor `{key}`")))
    }

    fn read_raw(&mut self, key: &str) -> Result<(TensorMeta, Vec<u8>)> {
        let m = self.meta(key)?.clone();
        let nbytes = usize::try_from(m.end - m.start).map_err(|_| Error::Model(format!("tensor `{key}` too large")))?;
        self.file.seek(SeekFrom::Start(self.data_start + m.start)).map_err(|e| Error::Model(format!("seek `{key}`: {e}")))?;
        let mut buf = vec![0u8; nbytes];
        self.file.read_exact(&mut buf).map_err(|e| Error::Model(format!("read `{key}`: {e}")))?;
        Ok((m, buf))
    }

    fn read_f32(&mut self, key: &str, expected_shape: &[usize]) -> Result<Vec<f32>> {
        let (m, buf) = self.read_raw(key)?;
        if m.shape != expected_shape {
            return Err(Error::Model(format!("tensor `{key}` shape {:?} != expected {expected_shape:?}", m.shape)));
        }
        let n: usize = expected_shape.iter().product();
        match m.dtype.as_str() {
            "F32" => {
                if buf.len() != n * 4 {
                    return Err(Error::Model(format!("tensor `{key}` byte length mismatch")));
                }
                Ok(buf.as_chunks::<4>().0.iter().map(|c| f32::from_le_bytes(*c)).collect())
            }
            "BF16" => {
                if buf.len() != n * 2 {
                    return Err(Error::Model(format!("tensor `{key}` byte length mismatch")));
                }
                Ok(buf.as_chunks::<2>().0.iter().map(|c| bf16_to_f32(u16::from_le_bytes(*c))).collect())
            }
            "F16" => {
                if buf.len() != n * 2 {
                    return Err(Error::Model(format!("tensor `{key}` byte length mismatch")));
                }
                Ok(buf.as_chunks::<2>().0.iter().map(|c| f16_to_f32(u16::from_le_bytes(*c))).collect())
            }
            "F8_E4M3" => {
                if buf.len() != n {
                    return Err(Error::Model(format!("tensor `{key}` byte length mismatch")));
                }
                Ok(buf.into_iter().map(|b| FP8_E4M3_LUT[usize::from(b)]).collect())
            }
            other => Err(Error::Model(format!("unsupported dtype `{other}` for `{key}`"))),
        }
    }

    fn read_scalar_f32(&mut self, key: &str) -> Result<f32> {
        let (m, buf) = self.read_raw(key)?;
        let n: usize = m.shape.iter().product();
        if n != 1 {
            return Err(Error::Model(format!("expected scalar for `{key}`, got {:?}", m.shape)));
        }
        match m.dtype.as_str() {
            "F32" if buf.len() == 4 => Ok(f32::from_le_bytes([buf[0], buf[1], buf[2], buf[3]])),
            "BF16" if buf.len() == 2 => Ok(bf16_to_f32(u16::from_le_bytes([buf[0], buf[1]]))),
            "F16" if buf.len() == 2 => Ok(f16_to_f32(u16::from_le_bytes([buf[0], buf[1]]))),
            other => Err(Error::Model(format!("unsupported scalar dtype `{other}` for `{key}`"))),
        }
    }

    fn read_fp8_linear(&mut self, prefix: &str, out_dim: usize, in_dim: usize) -> Result<Fp8Linear> {
        let w_key = format!("{prefix}.weight");
        let s_key = format!("{prefix}.weight_scale");
        let (m, buf) = self.read_raw(&w_key)?;
        if m.shape != [out_dim, in_dim] {
            return Err(Error::Model(format!("tensor `{w_key}` shape {:?} != [{out_dim}, {in_dim}]", m.shape)));
        }
        if m.dtype != "F8_E4M3" {
            return Err(Error::Model(format!("expected F8_E4M3 for `{w_key}`, got `{}`", m.dtype)));
        }
        if buf.len() != out_dim * in_dim {
            return Err(Error::Model(format!("tensor `{w_key}` byte length mismatch")));
        }
        let weight_scale = self.read_scalar_f32(&s_key)?;
        if !weight_scale.is_finite() {
            return Err(Error::Model(format!("non-finite weight_scale in `{s_key}`")));
        }
        Ok(Fp8Linear { weight: buf, weight_scale, out_dim, in_dim })
    }

    fn read_f32_linear(&mut self, key: &str, out_dim: usize, in_dim: usize) -> Result<F32Linear> {
        let weight = self.read_f32(key, &[out_dim, in_dim])?;
        Ok(F32Linear { weight, out_dim, in_dim })
    }

    fn read_linear_bias(&mut self, prefix: &str, out_dim: usize, in_dim: usize) -> Result<LinearBiasW> {
        let weight = self.read_f32(&format!("{prefix}.weight"), &[out_dim, in_dim])?;
        let bias = self.read_f32(&format!("{prefix}.bias"), &[out_dim])?;
        Ok(LinearBiasW { weight, bias, out_dim, in_dim })
    }

    fn read_conv2d(&mut self, prefix: &str, out_c: usize, in_c: usize, k: usize) -> Result<Conv2dW> {
        let weight = self.read_f32(&format!("{prefix}.weight"), &[out_c, in_c, k, k])?;
        let bias = self.read_f32(&format!("{prefix}.bias"), &[out_c])?;
        Ok(Conv2dW { weight, bias, out_c, in_c, k })
    }

    fn read_gn(&mut self, prefix: &str, c: usize) -> Result<GroupNormW> {
        let weight = self.read_f32(&format!("{prefix}.weight"), &[c])?;
        let bias = self.read_f32(&format!("{prefix}.bias"), &[c])?;
        Ok(GroupNormW { weight, bias, c })
    }

    fn read_resnet(&mut self, prefix: &str, in_c: usize, out_c: usize) -> Result<VaeResnetW> {
        let norm1 = self.read_gn(&format!("{prefix}.norm1"), in_c)?;
        let conv1 = self.read_conv2d(&format!("{prefix}.conv1"), out_c, in_c, 3)?;
        let norm2 = self.read_gn(&format!("{prefix}.norm2"), out_c)?;
        let conv2 = self.read_conv2d(&format!("{prefix}.conv2"), out_c, out_c, 3)?;
        let sc_key = format!("{prefix}.conv_shortcut.weight");
        let shortcut = if self.has(&sc_key) { Some(self.read_conv2d(&format!("{prefix}.conv_shortcut"), out_c, in_c, 1)?) } else { None };
        Ok(VaeResnetW { norm1, conv1, norm2, conv2, shortcut })
    }

    fn read_vae_attn(&mut self, prefix: &str, c: usize) -> Result<VaeAttnW> {
        Ok(VaeAttnW {
            group_norm: self.read_gn(&format!("{prefix}.group_norm"), c)?,
            to_q: self.read_linear_bias(&format!("{prefix}.to_q"), c, c)?,
            to_k: self.read_linear_bias(&format!("{prefix}.to_k"), c, c)?,
            to_v: self.read_linear_bias(&format!("{prefix}.to_v"), c, c)?,
            to_out: self.read_linear_bias(&format!("{prefix}.to_out.0"), c, c)?,
        })
    }
}

fn validate_transformer(st: &SafetensorsFile) -> Result<()> {
    let cfg = Flux2Config::KLEIN_4B;
    for (k, shape) in [
        ("img_in.weight", vec![cfg.hidden_dim, cfg.in_channels]),
        ("txt_in.weight", vec![cfg.hidden_dim, cfg.joint_attention_dim]),
        ("double_blocks.0.img_attn.qkv.weight", vec![3 * cfg.hidden_dim, cfg.hidden_dim]),
        ("single_blocks.0.linear1.weight", vec![3 * cfg.hidden_dim + 2 * cfg.mlp_hidden_dim, cfg.hidden_dim]),
        ("final_layer.linear.weight", vec![cfg.in_channels, cfg.hidden_dim]),
    ] {
        let m = st.meta(k)?;
        if m.shape != shape {
            return Err(Error::Model(format!("unexpected shape for `{k}`: {:?} != {shape:?}", m.shape)));
        }
    }
    Ok(())
}

/// Validate a model file's safetensors header without reading all 4 GB into memory.
pub fn validate_transformer_header(path: &Path) -> Result<()> {
    let st = SafetensorsFile::open(path)?;
    validate_transformer(&st)
}

/// Inspect a `.safetensors` header (without reading tensor payloads) and return which FLUX.2-klein
/// model filename it corresponds to (`TRANSFORMER_FILE`, `VAE_FILE`, or `EMBED_FILE`).
pub fn classify_model_file(path: &Path) -> Result<&'static str> {
    let st = SafetensorsFile::open(path)?;
    let cfg = Flux2Config::KLEIN_4B;
    if st.has("img_in.weight") && st.has("double_blocks.0.img_attn.qkv.weight") {
        validate_transformer(&st)?;
        return Ok(crate::TRANSFORMER_FILE);
    }
    if st.has("bn.running_mean") && st.has("encoder.conv_in.weight") && st.has("decoder.conv_out.weight") {
        let m = st.meta("bn.running_mean")?;
        if m.shape != [cfg.vae_latent_ch * 4] {
            return Err(Error::Model(format!("unexpected VAE bn.running_mean shape {:?}", m.shape)));
        }
        return Ok(crate::VAE_FILE);
    }
    if st.has("prompt_embeds") {
        let m = st.meta("prompt_embeds")?;
        if m.shape != [1, cfg.text_seq_len, cfg.joint_attention_dim] {
            return Err(Error::Model(format!("unexpected prompt_embeds shape {:?}", m.shape)));
        }
        return Ok(crate::EMBED_FILE);
    }
    Err(Error::Model("unrecognized safetensors file (expected FLUX.2-klein-4B FP8 transformer, VAE, or prompt embedding)".into()))
}

impl Flux2Weights {
    /// Load FLUX.2-klein-4B FP8 transformer, VAE, and precomputed removal embedding from `dir`.
    pub fn load_dir(dir: &Path) -> Result<Self> {
        let tf_path = dir.join(crate::TRANSFORMER_FILE);
        let vae_path = dir.join(crate::VAE_FILE);
        let emb_path = dir.join(crate::EMBED_FILE);
        if !tf_path.is_file() || !vae_path.is_file() || !emb_path.is_file() {
            return Err(Error::Missing(dir.to_path_buf()));
        }
        Self::load_files(&tf_path, &vae_path, &emb_path, Flux2Config::KLEIN_4B)
    }

    /// Load FLUX.2-klein-4B FP8 from explicit file paths.
    pub fn load_files(tf_path: &Path, vae_path: &Path, emb_path: &Path, cfg: Flux2Config) -> Result<Self> {
        let mut tf = SafetensorsFile::open(tf_path)?;
        let mut emb = SafetensorsFile::open(emb_path)?;

        let h = cfg.hidden_dim;
        let m = cfg.mlp_hidden_dim;
        let hd = cfg.head_dim;

        // Pre-project `prompt_embeds` [1, S, J] through `txt_in.weight` [H, J] once at load time,
        // freeing the 90 MB `txt_in` weight and 15 MB raw embedding immediately.
        let txt_in = tf.read_f32("txt_in.weight", &[h, cfg.joint_attention_dim])?;
        let raw_emb = emb.read_f32("prompt_embeds", &[1, cfg.text_seq_len, cfg.joint_attention_dim])?;
        let prompt_ctx = project_prompt(&raw_emb, &txt_in, cfg.text_seq_len, cfg.joint_attention_dim, h);
        drop(txt_in);
        drop(raw_emb);

        let img_in = tf.read_f32_linear("img_in.weight", h, cfg.in_channels)?;
        let time_in_1 = tf.read_f32_linear("time_in.in_layer.weight", h, cfg.timestep_channels)?;
        let time_in_2 = tf.read_f32_linear("time_in.out_layer.weight", h, h)?;
        let double_mod_img = tf.read_f32_linear("double_stream_modulation_img.lin.weight", 6 * h, h)?;
        let double_mod_txt = tf.read_f32_linear("double_stream_modulation_txt.lin.weight", 6 * h, h)?;
        let single_mod = tf.read_f32_linear("single_stream_modulation.lin.weight", 3 * h, h)?;

        let mut double_blocks = Vec::with_capacity(cfg.num_double_layers);
        for i in 0..cfg.num_double_layers {
            let p = format!("double_blocks.{i}");
            double_blocks.push(DoubleBlockW {
                img_q_norm: tf.read_f32(&format!("{p}.img_attn.norm.query_norm.scale"), &[hd])?,
                img_k_norm: tf.read_f32(&format!("{p}.img_attn.norm.key_norm.scale"), &[hd])?,
                img_qkv: tf.read_fp8_linear(&format!("{p}.img_attn.qkv"), 3 * h, h)?,
                img_proj: tf.read_fp8_linear(&format!("{p}.img_attn.proj"), h, h)?,
                img_mlp_in: tf.read_fp8_linear(&format!("{p}.img_mlp.0"), 2 * m, h)?,
                img_mlp_out: tf.read_fp8_linear(&format!("{p}.img_mlp.2"), h, m)?,
                txt_q_norm: tf.read_f32(&format!("{p}.txt_attn.norm.query_norm.scale"), &[hd])?,
                txt_k_norm: tf.read_f32(&format!("{p}.txt_attn.norm.key_norm.scale"), &[hd])?,
                txt_qkv: tf.read_fp8_linear(&format!("{p}.txt_attn.qkv"), 3 * h, h)?,
                txt_proj: tf.read_fp8_linear(&format!("{p}.txt_attn.proj"), h, h)?,
                txt_mlp_in: tf.read_fp8_linear(&format!("{p}.txt_mlp.0"), 2 * m, h)?,
                txt_mlp_out: tf.read_fp8_linear(&format!("{p}.txt_mlp.2"), h, m)?,
            });
        }

        let mut single_blocks = Vec::with_capacity(cfg.num_single_layers);
        for i in 0..cfg.num_single_layers {
            let p = format!("single_blocks.{i}");
            single_blocks.push(SingleBlockW {
                q_norm: tf.read_f32(&format!("{p}.norm.query_norm.scale"), &[hd])?,
                k_norm: tf.read_f32(&format!("{p}.norm.key_norm.scale"), &[hd])?,
                linear1: tf.read_fp8_linear(&format!("{p}.linear1"), 3 * h + 2 * m, h)?,
                linear2: tf.read_fp8_linear(&format!("{p}.linear2"), h, h + m)?,
            });
        }

        // BFL `final_layer.adaLN_modulation.1.weight` stores `[shift; scale]` (each `[H, H]`).
        let final_mod = tf.read_f32("final_layer.adaLN_modulation.1.weight", &[2 * h, h])?;
        let final_mod_shift = F32Linear { weight: final_mod[..h * h].to_vec(), out_dim: h, in_dim: h };
        let final_mod_scale = F32Linear { weight: final_mod[h * h..].to_vec(), out_dim: h, in_dim: h };
        let final_linear = tf.read_f32_linear("final_layer.linear.weight", cfg.in_channels, h)?;

        let vae = load_vae(vae_path, cfg)?;
        Ok(Self {
            config: cfg,
            prompt_ctx,
            img_in,
            time_in_1,
            time_in_2,
            double_mod_img,
            double_mod_txt,
            single_mod,
            double_blocks,
            single_blocks,
            final_mod_shift,
            final_mod_scale,
            final_linear,
            vae,
        })
    }
}

fn project_prompt(raw: &[f32], w: &[f32], seq: usize, in_d: usize, out_d: usize) -> Vec<f32> {
    let mut out = vec![0.0f32; seq * out_d];
    out.par_chunks_mut(out_d).enumerate().for_each(|(t, dst)| {
        let x = &raw[t * in_d..(t + 1) * in_d];
        for (o, slot) in dst.iter_mut().enumerate() {
            let row = &w[o * in_d..(o + 1) * in_d];
            let mut acc = 0.0f32;
            for k in 0..in_d {
                acc += x[k] * row[k];
            }
            *slot = acc;
        }
    });
    out
}

fn load_vae(path: &Path, cfg: Flux2Config) -> Result<VaeWeights> {
    let mut st = SafetensorsFile::open(path)?;
    let ch = cfg.vae_channels;
    let lch = cfg.vae_latent_ch;
    let pch = lch * 4;

    let bn_mean = st.read_f32("bn.running_mean", &[pch])?;
    let bn_var = st.read_f32("bn.running_var", &[pch])?;
    let bn_std: Vec<f32> = bn_var.into_iter().map(|v| (v + cfg.vae_bn_eps).sqrt()).collect();

    let quant_conv = st.read_conv2d("quant_conv", 2 * lch, 2 * lch, 1)?;
    let post_quant_conv = st.read_conv2d("post_quant_conv", lch, lch, 1)?;

    // Encoder: conv_in(3->c0), 4 down blocks (2 resnets each; blocks 0..3 have downsamplers), mid, out
    let enc_conv_in = st.read_conv2d("encoder.conv_in", ch[0], 3, 3)?;
    let mut enc_down = Vec::with_capacity(4);
    let mut prev_c = ch[0];
    for (bi, &out_c) in ch.iter().enumerate() {
        let mut resnets = Vec::with_capacity(2);
        for ri in 0..2 {
            let in_c = if ri == 0 { prev_c } else { out_c };
            resnets.push(st.read_resnet(&format!("encoder.down_blocks.{bi}.resnets.{ri}"), in_c, out_c)?);
        }
        let downsample = if bi < 3 { Some(st.read_conv2d(&format!("encoder.down_blocks.{bi}.downsamplers.0.conv"), out_c, out_c, 3)?) } else { None };
        enc_down.push(VaeDownBlockW { resnets, downsample });
        prev_c = out_c;
    }
    let enc_mid_res0 = st.read_resnet("encoder.mid_block.resnets.0", ch[3], ch[3])?;
    let enc_mid_attn = st.read_vae_attn("encoder.mid_block.attentions.0", ch[3])?;
    let enc_mid_res1 = st.read_resnet("encoder.mid_block.resnets.1", ch[3], ch[3])?;
    let enc_norm_out = st.read_gn("encoder.conv_norm_out", ch[3])?;
    let enc_conv_out = st.read_conv2d("encoder.conv_out", 2 * lch, ch[3], 3)?;

    // Decoder: conv_in(L->c3), mid, 4 up blocks (reversed channels, 3 resnets each; blocks 0..3 have upsamplers), out
    let dec_conv_in = st.read_conv2d("decoder.conv_in", ch[3], lch, 3)?;
    let dec_mid_res0 = st.read_resnet("decoder.mid_block.resnets.0", ch[3], ch[3])?;
    let dec_mid_attn = st.read_vae_attn("decoder.mid_block.attentions.0", ch[3])?;
    let dec_mid_res1 = st.read_resnet("decoder.mid_block.resnets.1", ch[3], ch[3])?;
    let rev = [ch[3], ch[2], ch[1], ch[0]];
    let mut dec_up = Vec::with_capacity(4);
    let mut prev_c = ch[3];
    for (bi, &out_c) in rev.iter().enumerate() {
        let mut resnets = Vec::with_capacity(3);
        for ri in 0..3 {
            let in_c = if ri == 0 { prev_c } else { out_c };
            resnets.push(st.read_resnet(&format!("decoder.up_blocks.{bi}.resnets.{ri}"), in_c, out_c)?);
        }
        let upsample = if bi < 3 { Some(st.read_conv2d(&format!("decoder.up_blocks.{bi}.upsamplers.0.conv"), out_c, out_c, 3)?) } else { None };
        dec_up.push(VaeUpBlockW { resnets, upsample });
        prev_c = out_c;
    }
    let dec_norm_out = st.read_gn("decoder.conv_norm_out", ch[0])?;
    let dec_conv_out = st.read_conv2d("decoder.conv_out", 3, ch[0], 3)?;

    Ok(VaeWeights {
        bn_mean,
        bn_std,
        quant_conv,
        post_quant_conv,
        enc_conv_in,
        enc_down,
        enc_mid_res0,
        enc_mid_attn,
        enc_mid_res1,
        enc_norm_out,
        enc_conv_out,
        dec_conv_in,
        dec_mid_res0,
        dec_mid_attn,
        dec_mid_res1,
        dec_up,
        dec_norm_out,
        dec_conv_out,
    })
}

/// Deterministic synthetic weights for fast unit and CPU↔GPU parity tests (no disk files needed).
pub fn synthetic_weights(cfg: Flux2Config, seed: u64) -> Flux2Weights {
    struct Rng(u64);
    impl Rng {
        fn next(&mut self) -> u64 {
            self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
            let mut z = self.0;
            z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
            z ^ (z >> 31)
        }
        fn f32(&mut self, scale: f32) -> f32 {
            let u = ((self.next() >> 40) as f32) / ((1u32 << 24) as f32) * 2.0 - 1.0;
            u * scale
        }
        fn vec(&mut self, n: usize, scale: f32) -> Vec<f32> {
            (0..n).map(|_| self.f32(scale)).collect()
        }
        fn fp8(&mut self, out_dim: usize, in_dim: usize, scale: f32) -> Fp8Linear {
            // Avoid NaN encodings (0x7f, 0xff) and extreme exponents so test values stay well-conditioned.
            let weight: Vec<u8> = (0..out_dim * in_dim)
                .map(|_| {
                    let v = self.next();
                    let sign = ((v & 1) as u8) << 7;
                    let exp = (3 + ((v >> 1) % 6) as u8) << 3;
                    let mant = ((v >> 5) & 7) as u8;
                    sign | exp | mant
                })
                .collect();
            Fp8Linear { weight, weight_scale: scale, out_dim, in_dim }
        }
        fn lin(&mut self, out_dim: usize, in_dim: usize, scale: f32) -> F32Linear {
            F32Linear { weight: self.vec(out_dim * in_dim, scale), out_dim, in_dim }
        }
        fn lin_b(&mut self, out_dim: usize, in_dim: usize, scale: f32) -> LinearBiasW {
            LinearBiasW { weight: self.vec(out_dim * in_dim, scale), bias: self.vec(out_dim, scale * 0.5), out_dim, in_dim }
        }
        fn conv(&mut self, out_c: usize, in_c: usize, k: usize, scale: f32) -> Conv2dW {
            Conv2dW { weight: self.vec(out_c * in_c * k * k, scale), bias: self.vec(out_c, scale * 0.5), out_c, in_c, k }
        }
        fn gn(&mut self, c: usize) -> GroupNormW {
            GroupNormW { weight: (0..c).map(|_| 1.0 + self.f32(0.05)).collect(), bias: self.vec(c, 0.05), c }
        }
        fn resnet(&mut self, in_c: usize, out_c: usize) -> VaeResnetW {
            let s = 0.05;
            VaeResnetW {
                norm1: self.gn(in_c),
                conv1: self.conv(out_c, in_c, 3, s),
                norm2: self.gn(out_c),
                conv2: self.conv(out_c, out_c, 3, s),
                shortcut: (in_c != out_c).then(|| self.conv(out_c, in_c, 1, s)),
            }
        }
        fn attn(&mut self, c: usize) -> VaeAttnW {
            let s = 0.05;
            VaeAttnW {
                group_norm: self.gn(c),
                to_q: self.lin_b(c, c, s),
                to_k: self.lin_b(c, c, s),
                to_v: self.lin_b(c, c, s),
                to_out: self.lin_b(c, c, s),
            }
        }
    }

    let mut rng = Rng(seed);
    let h = cfg.hidden_dim;
    let m = cfg.mlp_hidden_dim;
    let hd = cfg.head_dim;
    let ch = cfg.vae_channels;
    let lch = cfg.vae_latent_ch;
    let s = 0.04;

    let double_blocks = (0..cfg.num_double_layers)
        .map(|_| DoubleBlockW {
            img_q_norm: (0..hd).map(|_| 1.0 + rng.f32(0.05)).collect(),
            img_k_norm: (0..hd).map(|_| 1.0 + rng.f32(0.05)).collect(),
            img_qkv: rng.fp8(3 * h, h, s),
            img_proj: rng.fp8(h, h, s),
            img_mlp_in: rng.fp8(2 * m, h, s),
            img_mlp_out: rng.fp8(h, m, s),
            txt_q_norm: (0..hd).map(|_| 1.0 + rng.f32(0.05)).collect(),
            txt_k_norm: (0..hd).map(|_| 1.0 + rng.f32(0.05)).collect(),
            txt_qkv: rng.fp8(3 * h, h, s),
            txt_proj: rng.fp8(h, h, s),
            txt_mlp_in: rng.fp8(2 * m, h, s),
            txt_mlp_out: rng.fp8(h, m, s),
        })
        .collect();

    let single_blocks = (0..cfg.num_single_layers)
        .map(|_| SingleBlockW {
            q_norm: (0..hd).map(|_| 1.0 + rng.f32(0.05)).collect(),
            k_norm: (0..hd).map(|_| 1.0 + rng.f32(0.05)).collect(),
            linear1: rng.fp8(3 * h + 2 * m, h, s),
            linear2: rng.fp8(h, h + m, s),
        })
        .collect();

    let mut enc_down = Vec::with_capacity(4);
    let mut prev_c = ch[0];
    for (bi, &out_c) in ch.iter().enumerate() {
        let resnets = vec![rng.resnet(prev_c, out_c), rng.resnet(out_c, out_c)];
        let downsample = (bi < 3).then(|| rng.conv(out_c, out_c, 3, 0.05));
        enc_down.push(VaeDownBlockW { resnets, downsample });
        prev_c = out_c;
    }

    let rev = [ch[3], ch[2], ch[1], ch[0]];
    let mut dec_up = Vec::with_capacity(4);
    let mut prev_c = ch[3];
    for (bi, &out_c) in rev.iter().enumerate() {
        let resnets = vec![rng.resnet(prev_c, out_c), rng.resnet(out_c, out_c), rng.resnet(out_c, out_c)];
        let upsample = (bi < 3).then(|| rng.conv(out_c, out_c, 3, 0.05));
        dec_up.push(VaeUpBlockW { resnets, upsample });
        prev_c = out_c;
    }

    let vae = VaeWeights {
        bn_mean: rng.vec(lch * 4, 0.1),
        bn_std: (0..lch * 4).map(|_| 1.0 + rng.f32(0.1)).collect(),
        quant_conv: rng.conv(2 * lch, 2 * lch, 1, 0.05),
        post_quant_conv: rng.conv(lch, lch, 1, 0.05),
        enc_conv_in: rng.conv(ch[0], 3, 3, 0.05),
        enc_down,
        enc_mid_res0: rng.resnet(ch[3], ch[3]),
        enc_mid_attn: rng.attn(ch[3]),
        enc_mid_res1: rng.resnet(ch[3], ch[3]),
        enc_norm_out: rng.gn(ch[3]),
        enc_conv_out: rng.conv(2 * lch, ch[3], 3, 0.05),
        dec_conv_in: rng.conv(ch[3], lch, 3, 0.05),
        dec_mid_res0: rng.resnet(ch[3], ch[3]),
        dec_mid_attn: rng.attn(ch[3]),
        dec_mid_res1: rng.resnet(ch[3], ch[3]),
        dec_up,
        dec_norm_out: rng.gn(ch[0]),
        dec_conv_out: rng.conv(3, ch[0], 3, 0.05),
    };

    Flux2Weights {
        config: cfg,
        prompt_ctx: rng.vec(cfg.text_seq_len * h, 0.1),
        img_in: rng.lin(h, cfg.in_channels, 0.05),
        time_in_1: rng.lin(h, cfg.timestep_channels, 0.05),
        time_in_2: rng.lin(h, h, 0.05),
        double_mod_img: rng.lin(6 * h, h, 0.03),
        double_mod_txt: rng.lin(6 * h, h, 0.03),
        single_mod: rng.lin(3 * h, h, 0.03),
        double_blocks,
        single_blocks,
        final_mod_shift: rng.lin(h, h, 0.03),
        final_mod_scale: rng.lin(h, h, 0.03),
        final_linear: rng.lin(cfg.in_channels, h, 0.05),
        vae,
    }
}

#[cfg(test)]
mod tests {
    use super::FP8_E4M3_LUT;

    #[test]
    fn fp8_e4m3fn_lut_matches_ocp_spec() {
        assert_eq!(FP8_E4M3_LUT[0x00], 0.0);
        assert_eq!(FP8_E4M3_LUT[0x80], -0.0);
        assert_eq!(FP8_E4M3_LUT[0x38], 1.0); // exp=7, mant=0 -> 1.0
        assert_eq!(FP8_E4M3_LUT[0xb8], -1.0);
        assert_eq!(FP8_E4M3_LUT[0x7e], 448.0); // max finite E4M3FN: exp=15, mant=6 -> 1.75 * 2^8 = 448
        assert_eq!(FP8_E4M3_LUT[0xfe], -448.0);
        assert_eq!(FP8_E4M3_LUT[0x01], 1.0 / 512.0); // smallest positive subnormal: 2^-9
        assert_eq!(FP8_E4M3_LUT[0x7f], 0.0); // NaN mapped to 0.0
    }
}
