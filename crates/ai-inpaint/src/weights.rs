//! Safetensors weights (positional reads, zero `unsafe`) and load-time BatchNorm folding
//! for Big-LaMa (`FFCResNetGenerator`).
//!
//! Folding every `BatchNorm2d` into its preceding `Conv2d` / `ConvTranspose2d` eliminates all 117
//! runtime normalization ops on both CPU and GPU while staying mathematically identical.

use std::collections::HashMap;
use std::fs::File;
use std::io::{Read, Seek, SeekFrom};
use std::path::Path;
use std::sync::{Arc, Mutex, PoisonError};

use crate::{Error, Result};

/// PyTorch `BatchNorm2d` default epsilon.
const BN_EPS: f32 = 1e-5;

/// Architecture hyperparameters for `FFCResNetGenerator`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct LamaConfig {
    /// Base channel count after the head convolution (`64` in Big-LaMa).
    pub ngf: usize,
    /// Number of stride-2 downsampling stages (`3` in Big-LaMa, spatial `/ 8`).
    pub n_downsampling: usize,
    /// Number of FFC residual blocks in the bottleneck (`18` in Big-LaMa).
    pub n_blocks: usize,
    /// Global branch channel count in the bottleneck (`384` in Big-LaMa, `0.75 * 512`).
    pub global_ch: usize,
    /// Local branch channel count in the bottleneck (`128` in Big-LaMa, `0.25 * 512`).
    pub local_ch: usize,
}

impl LamaConfig {
    /// Official Big-LaMa configuration (`ngf=64`, 3 downsamples, 18 FFC blocks, 75% global).
    pub const BIG_LAMA: Self = Self { ngf: 64, n_downsampling: 3, n_blocks: 18, global_ch: 384, local_ch: 128 };

    /// Small synthetic configuration with identical layer topology and multiple-of-4 channel counts
    /// for fast unit and CPU↔GPU equivalence tests.
    pub const TINY_TEST: Self = Self { ngf: 8, n_downsampling: 3, n_blocks: 2, global_ch: 48, local_ch: 16 };

    /// Total bottleneck channels (`local_ch + global_ch`).
    pub const fn bottleneck_ch(self) -> usize {
        self.local_ch + self.global_ch
    }
}

enum Source {
    File { file: Mutex<File>, entries: HashMap<String, Entry>, data_start: u64 },
    Memory(HashMap<String, (Vec<usize>, Vec<f32>)>),
}

struct Entry {
    is_f32: bool,
    dtype_name: String,
    shape: Vec<usize>,
    start: u64,
    end: u64,
}

/// Open safetensors checkpoint (positional reads, no memory mapping) or in-memory tensor map.
pub struct Weights {
    source: Source,
    prefix: String,
}

impl Weights {
    /// Open a `.safetensors` file and verify its header and byte bounds against file length.
    pub fn open(path: &Path) -> Result<Arc<Self>> {
        let mut file = File::open(path).map_err(|e| Error::Model(format!("{}: {e}", path.display())))?;
        let file_len = file.metadata().map_err(|e| Error::Model(format!("{}: {e}", path.display())))?.len();
        let mut len_bytes = [0u8; 8];
        file.read_exact(&mut len_bytes).map_err(|e| Error::Model(format!("{}: {e}", path.display())))?;
        let header_len = u64::from_le_bytes(len_bytes);
        if header_len > 64 << 20 || header_len.saturating_add(8) > file_len {
            return Err(Error::Model(format!("{}: not a safetensors file (header of {header_len} bytes)", path.display())));
        }
        let mut header_buf = vec![0u8; header_len as usize];
        file.read_exact(&mut header_buf).map_err(|e| Error::Model(format!("{}: {e}", path.display())))?;
        let header: serde_json::Map<String, serde_json::Value> =
            serde_json::from_slice(&header_buf).map_err(|e| Error::Model(format!("{}: bad header: {e}", path.display())))?;
        let mut entries = HashMap::new();
        for (name, v) in header {
            if name == "__metadata__" {
                continue;
            }
            let dtype_name = v.get("dtype").and_then(|d| d.as_str()).unwrap_or("unknown").to_string();
            let is_f32 = dtype_name == "F32";
            let shape: Vec<usize> = v
                .get("shape")
                .and_then(|s| s.as_array())
                .map(|a| a.iter().filter_map(|x| x.as_u64().map(|x| x as usize)).collect())
                .unwrap_or_default();
            let offsets: Vec<u64> =
                v.get("data_offsets").and_then(|s| s.as_array()).map(|a| a.iter().filter_map(|x| x.as_u64()).collect()).unwrap_or_default();
            let [start, end] = offsets[..] else {
                return Err(Error::Model(format!("{name}: bad data_offsets")));
            };
            if is_f32 {
                let want = shape.iter().try_fold(4usize, |a, d| a.checked_mul(*d));
                if end.checked_sub(start) != want.map(|w| w as u64) {
                    return Err(Error::Model(format!("{name}: byte size does not match shape {shape:?}")));
                }
            }
            if (8 + header_len).checked_add(end).is_none_or(|e| e > file_len) {
                return Err(Error::Model(format!("{}: tensor {name} lies outside the file (incomplete download?)", path.display())));
            }
            entries.insert(name, Entry { is_f32, dtype_name, shape, start, end });
        }
        let prefix = detect_prefix(entries.keys().map(String::as_str));
        Ok(Arc::new(Self { source: Source::File { file: Mutex::new(file), entries, data_start: 8 + header_len }, prefix }))
    }

    /// Construct from an in-memory map of `(shape, f32 data)` (for unit tests).
    pub fn from_memory(tensors: HashMap<String, (Vec<usize>, Vec<f32>)>) -> Arc<Self> {
        let prefix = detect_prefix(tensors.keys().map(String::as_str));
        Arc::new(Self { source: Source::Memory(tensors), prefix })
    }

    /// Prefix detected in this checkpoint (`"generator.model."` or `"model."`).
    pub fn prefix(&self) -> &str {
        &self.prefix
    }

    /// Read tensor `name` (exact key) and verify its shape equals `expected_shape`.
    pub fn read_f32(&self, name: &str, expected_shape: &[usize]) -> Result<Vec<f32>> {
        match &self.source {
            Source::Memory(map) => {
                let (shape, data) = map.get(name).ok_or_else(|| Error::Model(format!("missing tensor `{name}`")))?;
                if shape.as_slice() != expected_shape {
                    return Err(Error::Model(format!("tensor `{name}` shape mismatch: expected {expected_shape:?}, got {shape:?}")));
                }
                Ok(data.clone())
            }
            Source::File { file, entries, data_start } => {
                let e = entries.get(name).ok_or_else(|| Error::Model(format!("missing tensor `{name}`")))?;
                if !e.is_f32 {
                    return Err(Error::Model(format!("tensor `{name}` has unsupported dtype {} (expected F32)", e.dtype_name)));
                }
                if e.shape.as_slice() != expected_shape {
                    return Err(Error::Model(format!("tensor `{name}` shape mismatch: expected {expected_shape:?}, got {:?}", e.shape)));
                }
                let len = usize::try_from(e.end.saturating_sub(e.start)).map_err(|_| Error::Model(format!("tensor `{name}` too large")))?;
                let mut bytes = vec![0u8; len];
                {
                    let mut f = file.lock().unwrap_or_else(PoisonError::into_inner);
                    f.seek(SeekFrom::Start(data_start + e.start)).map_err(|err| Error::Model(format!("{name}: {err}")))?;
                    f.read_exact(&mut bytes).map_err(|err| Error::Model(format!("{name}: {err}")))?;
                }
                Ok(bytes.as_chunks::<4>().0.iter().map(|c| f32::from_le_bytes(*c)).collect())
            }
        }
    }

    /// Read optional bias tensor; returns zeros of length `len` if absent.
    fn read_optional_bias(&self, name: &str, len: usize) -> Result<Vec<f32>> {
        let present = match &self.source {
            Source::Memory(m) => m.contains_key(name),
            Source::File { entries, .. } => entries.contains_key(name),
        };
        if present { self.read_f32(name, &[len]) } else { Ok(vec![0.0f32; len]) }
    }
}

fn detect_prefix<'a>(mut keys: impl Iterator<Item = &'a str>) -> String {
    if keys.any(|k| k.starts_with("generator.model.")) { "generator.model.".into() } else { "model.".into() }
}

/// BatchNorm2d parameters read from a checkpoint.
struct BnParams {
    scale: Vec<f32>,
    bias: Vec<f32>,
    mean: Vec<f32>,
    beta: Vec<f32>,
}

impl BnParams {
    fn read(w: &Weights, prefix: &str, ch: usize) -> Result<Self> {
        let weight = w.read_f32(&format!("{prefix}.weight"), &[ch])?;
        let beta = w.read_f32(&format!("{prefix}.bias"), &[ch])?;
        let mean = w.read_f32(&format!("{prefix}.running_mean"), &[ch])?;
        let var = w.read_f32(&format!("{prefix}.running_var"), &[ch])?;
        let mut scale = Vec::with_capacity(ch);
        let mut bias = Vec::with_capacity(ch);
        for c in 0..ch {
            let s = weight[c] / (var[c].max(0.0) + BN_EPS).sqrt();
            scale.push(s);
            bias.push(beta[c] - mean[c] * s);
        }
        Ok(Self { scale, bias, mean, beta })
    }

    fn fold_bias(&self, conv_bias: &[f32]) -> Vec<f32> {
        conv_bias.iter().enumerate().map(|(c, &b)| (b - self.mean[c]) * self.scale[c] + self.beta[c]).collect()
    }
}

/// Scale `Conv2d` weights `[out_c, in_c, k, k]` by per-output-channel `scale[out_c]`.
fn scale_conv2d(weight: &mut [f32], scale: &[f32], out_c: usize) {
    let per_out = weight.len() / out_c.max(1);
    for (co, &s) in scale.iter().enumerate() {
        let row = &mut weight[co * per_out..(co + 1) * per_out];
        for v in row {
            *v *= s;
        }
    }
}

/// Scale `ConvTranspose2d` weights `[in_c, out_c, k, k]` by per-output-channel `scale[out_c]`.
fn scale_conv_transpose2d(weight: &mut [f32], scale: &[f32], in_c: usize, out_c: usize, k: usize) {
    let kk = k * k;
    for ci in 0..in_c {
        for (co, &s) in scale.iter().enumerate() {
            let start = (ci * out_c + co) * kk;
            for v in &mut weight[start..start + kk] {
                *v *= s;
            }
        }
    }
}

/// A 2D convolution with BatchNorm already folded into `(weight, bias)`.
/// Weight layout is OIHW `[out_c, in_c, k, k]`.
#[derive(Clone, Debug)]
pub struct FoldedConv {
    pub out_c: usize,
    pub in_c: usize,
    pub k: usize,
    pub weight: Vec<f32>,
    pub bias: Vec<f32>,
}

/// A 2D transposed convolution with BatchNorm already folded into `(weight, bias)`.
/// Weight layout is IOHW `[in_c, out_c, k, k]` (matching PyTorch / Candle).
#[derive(Clone, Debug)]
pub struct FoldedConvTranspose {
    pub in_c: usize,
    pub out_c: usize,
    pub k: usize,
    pub weight: Vec<f32>,
    pub bias: Vec<f32>,
}

/// `SpectralTransform` inside `convg2g` (all BNs folded; `conv2` carries `bn_g` scale, zero bias).
#[derive(Clone, Debug)]
pub struct FoldedSpectral {
    /// `conv1` (1×1 `global_ch -> global_ch/2` + folded `conv1.1` BN).
    pub conv1: FoldedConv,
    /// `fu.conv_layer` (1×1 `global_ch -> global_ch` + folded `fu.bn` BN).
    pub fu_conv: FoldedConv,
    /// `conv2` (1×1 `global_ch/2 -> global_ch`, scaled by outer `bn_g`, bias = 0).
    pub conv2: FoldedConv,
}

/// One `FFC_BN_ACT` layer inside an `FFCResnetBlock` with `bn_l` and `bn_g` folded into all 4 branches.
#[derive(Clone, Debug)]
pub struct FoldedFfc {
    /// Local→local 3×3 (scaled by `bn_l`, carries `bn_l` bias).
    pub convl2l: FoldedConv,
    /// Global→local 3×3 (scaled by `bn_l`, bias = 0).
    pub convg2l: FoldedConv,
    /// Local→global 3×3 (scaled by `bn_g`, carries `bn_g` bias).
    pub convl2g: FoldedConv,
    /// Global→global spectral transform (`conv2` scaled by `bn_g`, bias = 0).
    pub convg2g: FoldedSpectral,
}

/// One `FFCResnetBlock` (`conv1` → `conv2` + residual).
#[derive(Clone, Debug)]
pub struct FoldedBlock {
    pub conv1: FoldedFfc,
    pub conv2: FoldedFfc,
}

/// Complete BN-folded Big-LaMa generator weights, shared by both Candle (CPU/Metal) and wgpu (DX12/Vulkan/Metal).
#[derive(Clone, Debug)]
pub struct FoldedLama {
    pub config: LamaConfig,
    /// `model.1`: 4 -> ngf, k=7, reflect pad 3.
    pub head: FoldedConv,
    /// `model.2`: ngf -> 2*ngf, k=3, s=2, reflect pad 1.
    pub down1: FoldedConv,
    /// `model.3`: 2*ngf -> 4*ngf, k=3, s=2, reflect pad 1.
    pub down2: FoldedConv,
    /// `model.4` local split: 4*ngf -> local_ch, k=3, s=2, reflect pad 1.
    pub down3_l: FoldedConv,
    /// `model.4` global split: 4*ngf -> global_ch, k=3, s=2, reflect pad 1.
    pub down3_g: FoldedConv,
    /// `model.5 .. model.(5 + n_blocks)`: FFC residual blocks.
    pub blocks: Vec<FoldedBlock>,
    /// `model.24` (+ `model.25` BN): bottleneck -> 4*ngf, ConvTranspose2d(k=3, s=2, p=1, out_p=1).
    pub up1: FoldedConvTranspose,
    /// `model.27` (+ `model.28` BN): 4*ngf -> 2*ngf.
    pub up2: FoldedConvTranspose,
    /// `model.30` (+ `model.31` BN): 2*ngf -> ngf.
    pub up3: FoldedConvTranspose,
    /// `model.34`: ngf -> 3, k=7, reflect pad 3, followed by Sigmoid.
    pub tail: FoldedConv,
}

impl FoldedLama {
    /// Load official Big-LaMa weights from `w` and fold all BatchNorm2d layers.
    pub fn from_weights(w: &Weights) -> Result<Self> {
        Self::from_weights_with_config(w, LamaConfig::BIG_LAMA)
    }

    /// Load weights for `config` from `w` and fold all BatchNorm2d layers.
    pub fn from_weights_with_config(w: &Weights, cfg: LamaConfig) -> Result<Self> {
        let p = w.prefix();
        let c1 = cfg.ngf;
        let c2 = cfg.ngf * 2;
        let c4 = cfg.ngf * 4;
        let c8 = cfg.bottleneck_ch();

        let head = load_conv_bn(w, &format!("{p}1.ffc.convl2l"), &format!("{p}1.bn_l"), c1, 4, 7)?;
        let down1 = load_conv_bn(w, &format!("{p}2.ffc.convl2l"), &format!("{p}2.bn_l"), c2, c1, 3)?;
        let down2 = load_conv_bn(w, &format!("{p}3.ffc.convl2l"), &format!("{p}3.bn_l"), c4, c2, 3)?;
        let down3_l = load_conv_bn(w, &format!("{p}4.ffc.convl2l"), &format!("{p}4.bn_l"), cfg.local_ch, c4, 3)?;
        let down3_g = load_conv_bn(w, &format!("{p}4.ffc.convl2g"), &format!("{p}4.bn_g"), cfg.global_ch, c4, 3)?;

        let mut blocks = Vec::with_capacity(cfg.n_blocks);
        for i in 0..cfg.n_blocks {
            let idx = 5 + i;
            let conv1 = load_ffc(w, &format!("{p}{idx}.conv1"), cfg.local_ch, cfg.global_ch)?;
            let conv2 = load_ffc(w, &format!("{p}{idx}.conv2"), cfg.local_ch, cfg.global_ch)?;
            blocks.push(FoldedBlock { conv1, conv2 });
        }

        // After `ConcatTupleLayer` at index `5 + n_blocks` (23 in Big-LaMa):
        let up_base = 6 + cfg.n_blocks;
        let up1 = load_conv_t_bn(w, &format!("{p}{up_base}"), &format!("{p}{}", up_base + 1), c8, c4, 3)?;
        let up2 = load_conv_t_bn(w, &format!("{p}{}", up_base + 3), &format!("{p}{}", up_base + 4), c4, c2, 3)?;
        let up3 = load_conv_t_bn(w, &format!("{p}{}", up_base + 6), &format!("{p}{}", up_base + 7), c2, c1, 3)?;
        let tail_idx = up_base + 10; // model.34 in Big-LaMa (after ReLU at 32 and ReflectionPad2d at 33)
        let tail_w = w.read_f32(&format!("{p}{tail_idx}.weight"), &[3, c1, 7, 7])?;
        let tail_b = w.read_f32(&format!("{p}{tail_idx}.bias"), &[3])?;
        let tail = FoldedConv { out_c: 3, in_c: c1, k: 7, weight: tail_w, bias: tail_b };

        Ok(Self { config: cfg, head, down1, down2, down3_l, down3_g, blocks, up1, up2, up3, tail })
    }
}

fn load_conv_bn(w: &Weights, conv: &str, bn_prefix: &str, out_c: usize, in_c: usize, k: usize) -> Result<FoldedConv> {
    let mut weight = w.read_f32(&format!("{conv}.weight"), &[out_c, in_c, k, k])?;
    let conv_b = w.read_optional_bias(&format!("{conv}.bias"), out_c)?;
    let bn = BnParams::read(w, bn_prefix, out_c)?;
    scale_conv2d(&mut weight, &bn.scale, out_c);
    let bias = bn.fold_bias(&conv_b);
    Ok(FoldedConv { out_c, in_c, k, weight, bias })
}

fn load_conv_t_bn(w: &Weights, conv: &str, bn_prefix: &str, in_c: usize, out_c: usize, k: usize) -> Result<FoldedConvTranspose> {
    let mut weight = w.read_f32(&format!("{conv}.weight"), &[in_c, out_c, k, k])?;
    let conv_b = w.read_optional_bias(&format!("{conv}.bias"), out_c)?;
    let bn = BnParams::read(w, bn_prefix, out_c)?;
    scale_conv_transpose2d(&mut weight, &bn.scale, in_c, out_c, k);
    let bias = bn.fold_bias(&conv_b);
    Ok(FoldedConvTranspose { in_c, out_c, k, weight, bias })
}

fn load_ffc(w: &Weights, prefix: &str, local_ch: usize, global_ch: usize) -> Result<FoldedFfc> {
    let bn_l = BnParams::read(w, &format!("{prefix}.bn_l"), local_ch)?;
    let bn_g = BnParams::read(w, &format!("{prefix}.bn_g"), global_ch)?;
    let mid = global_ch / 2;

    let mut l2l_w = w.read_f32(&format!("{prefix}.ffc.convl2l.weight"), &[local_ch, local_ch, 3, 3])?;
    scale_conv2d(&mut l2l_w, &bn_l.scale, local_ch);
    let convl2l = FoldedConv { out_c: local_ch, in_c: local_ch, k: 3, weight: l2l_w, bias: bn_l.bias };

    let mut g2l_w = w.read_f32(&format!("{prefix}.ffc.convg2l.weight"), &[local_ch, global_ch, 3, 3])?;
    scale_conv2d(&mut g2l_w, &bn_l.scale, local_ch);
    let convg2l = FoldedConv { out_c: local_ch, in_c: global_ch, k: 3, weight: g2l_w, bias: vec![0.0; local_ch] };

    let mut l2g_w = w.read_f32(&format!("{prefix}.ffc.convl2g.weight"), &[global_ch, local_ch, 3, 3])?;
    scale_conv2d(&mut l2g_w, &bn_g.scale, global_ch);
    let convl2g = FoldedConv { out_c: global_ch, in_c: local_ch, k: 3, weight: l2g_w, bias: bn_g.bias };

    let g2g = format!("{prefix}.ffc.convg2g");
    let spec_conv1 = load_conv_bn(w, &format!("{g2g}.conv1.0"), &format!("{g2g}.conv1.1"), mid, global_ch, 1)?;
    let fu_conv = load_conv_bn(w, &format!("{g2g}.fu.conv_layer"), &format!("{g2g}.fu.bn"), global_ch, global_ch, 1)?;
    let mut conv2_w = w.read_f32(&format!("{g2g}.conv2.weight"), &[global_ch, mid, 1, 1])?;
    scale_conv2d(&mut conv2_w, &bn_g.scale, global_ch);
    let spec_conv2 = FoldedConv { out_c: global_ch, in_c: mid, k: 1, weight: conv2_w, bias: vec![0.0; global_ch] };

    Ok(FoldedFfc { convl2l, convg2l, convl2g, convg2g: FoldedSpectral { conv1: spec_conv1, fu_conv, conv2: spec_conv2 } })
}

struct SynthBuilder {
    map: HashMap<String, (Vec<usize>, Vec<f32>)>,
    st: u64,
}

impl SynthBuilder {
    fn new(seed: u64) -> Self {
        Self { map: HashMap::new(), st: seed.wrapping_add(0x9e37_79b9_7f4a_7c15) }
    }

    fn next_f32(&mut self, scale: f32) -> f32 {
        self.st = self.st.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        let u = ((self.st >> 40) as f32) / ((1u32 << 24) as f32);
        (u * 2.0 - 1.0) * scale
    }

    fn insert_w(&mut self, name: String, shape: Vec<usize>, scale: f32) {
        let n: usize = shape.iter().product();
        let data: Vec<f32> = (0..n).map(|_| self.next_f32(scale)).collect();
        self.map.insert(name, (shape, data));
    }

    fn insert_bn(&mut self, prefix: String, ch: usize) {
        let weight: Vec<f32> = (0..ch).map(|_| 0.8 + self.next_f32(0.2)).collect();
        let bias: Vec<f32> = (0..ch).map(|_| self.next_f32(0.05)).collect();
        let mean: Vec<f32> = (0..ch).map(|_| self.next_f32(0.05)).collect();
        let var: Vec<f32> = (0..ch).map(|_| 0.9 + self.next_f32(0.2)).collect();
        self.map.insert(format!("{prefix}.weight"), (vec![ch], weight));
        self.map.insert(format!("{prefix}.bias"), (vec![ch], bias));
        self.map.insert(format!("{prefix}.running_mean"), (vec![ch], mean));
        self.map.insert(format!("{prefix}.running_var"), (vec![ch], var));
    }
}

/// Build deterministic synthetic weights matching `cfg` (for unit and CPU↔GPU equivalence tests).
pub fn synthetic_weights(cfg: LamaConfig, seed: u64) -> Arc<Weights> {
    let mut b = SynthBuilder::new(seed);
    let p = "generator.model.";
    let (c1, c2, c4, c8) = (cfg.ngf, cfg.ngf * 2, cfg.ngf * 4, cfg.bottleneck_ch());
    let s = 0.08;
    b.insert_w(format!("{p}1.ffc.convl2l.weight"), vec![c1, 4, 7, 7], s);
    b.insert_bn(format!("{p}1.bn_l"), c1);
    b.insert_w(format!("{p}2.ffc.convl2l.weight"), vec![c2, c1, 3, 3], s);
    b.insert_bn(format!("{p}2.bn_l"), c2);
    b.insert_w(format!("{p}3.ffc.convl2l.weight"), vec![c4, c2, 3, 3], s);
    b.insert_bn(format!("{p}3.bn_l"), c4);
    b.insert_w(format!("{p}4.ffc.convl2l.weight"), vec![cfg.local_ch, c4, 3, 3], s);
    b.insert_bn(format!("{p}4.bn_l"), cfg.local_ch);
    b.insert_w(format!("{p}4.ffc.convl2g.weight"), vec![cfg.global_ch, c4, 3, 3], s);
    b.insert_bn(format!("{p}4.bn_g"), cfg.global_ch);

    let mid = cfg.global_ch / 2;
    for i in 0..cfg.n_blocks {
        let idx = 5 + i;
        for sub in ["conv1", "conv2"] {
            let base = format!("{p}{idx}.{sub}");
            b.insert_w(format!("{base}.ffc.convl2l.weight"), vec![cfg.local_ch, cfg.local_ch, 3, 3], s);
            b.insert_w(format!("{base}.ffc.convg2l.weight"), vec![cfg.local_ch, cfg.global_ch, 3, 3], s);
            b.insert_w(format!("{base}.ffc.convl2g.weight"), vec![cfg.global_ch, cfg.local_ch, 3, 3], s);
            b.insert_w(format!("{base}.ffc.convg2g.conv1.0.weight"), vec![mid, cfg.global_ch, 1, 1], s);
            b.insert_bn(format!("{base}.ffc.convg2g.conv1.1"), mid);
            b.insert_w(format!("{base}.ffc.convg2g.fu.conv_layer.weight"), vec![cfg.global_ch, cfg.global_ch, 1, 1], s);
            b.insert_bn(format!("{base}.ffc.convg2g.fu.bn"), cfg.global_ch);
            b.insert_w(format!("{base}.ffc.convg2g.conv2.weight"), vec![cfg.global_ch, mid, 1, 1], s);
            b.insert_bn(format!("{base}.bn_l"), cfg.local_ch);
            b.insert_bn(format!("{base}.bn_g"), cfg.global_ch);
        }
    }

    let up_base = 6 + cfg.n_blocks;
    for (off, (ic, oc)) in [(0, (c8, c4)), (3, (c4, c2)), (6, (c2, c1))] {
        b.insert_w(format!("{p}{}.weight", up_base + off), vec![ic, oc, 3, 3], s);
        b.insert_w(format!("{p}{}.bias", up_base + off), vec![oc], 0.02);
        b.insert_bn(format!("{p}{}", up_base + off + 1), oc);
    }
    let tail_idx = up_base + 10;
    b.insert_w(format!("{p}{tail_idx}.weight"), vec![3, c1, 7, 7], s);
    b.insert_w(format!("{p}{tail_idx}.bias"), vec![3], 0.02);

    Weights::from_memory(b.map)
}

#[cfg(test)]
mod tests {
    use super::{FoldedLama, LamaConfig, Weights, synthetic_weights};

    #[test]
    fn synthetic_tiny_weights_load_and_fold_cleanly() {
        let w = synthetic_weights(LamaConfig::TINY_TEST, 7);
        let folded = FoldedLama::from_weights_with_config(&w, LamaConfig::TINY_TEST).unwrap();
        assert_eq!(folded.blocks.len(), LamaConfig::TINY_TEST.n_blocks);
        assert_eq!(folded.head.out_c, LamaConfig::TINY_TEST.ngf);
        assert_eq!(folded.tail.out_c, 3);
    }

    #[test]
    fn hostile_safetensors_headers_fail_cleanly() {
        let p = std::env::temp_dir().join(format!("lc-lama-hostile-{}.safetensors", std::process::id()));
        // Truncated header
        std::fs::write(&p, 1000u64.to_le_bytes()).unwrap();
        assert!(Weights::open(&p).is_err());
        // Out-of-bounds offsets
        let hdr = r#"{"a":{"dtype":"F32","shape":[4],"data_offsets":[0,16]}}"#;
        let mut buf = (hdr.len() as u64).to_le_bytes().to_vec();
        buf.extend_from_slice(hdr.as_bytes());
        buf.extend_from_slice(&[0u8; 8]); // only 8 bytes, claims 16
        std::fs::write(&p, &buf).unwrap();
        assert!(Weights::open(&p).is_err());
        let _ = std::fs::remove_file(&p);
    }
}
