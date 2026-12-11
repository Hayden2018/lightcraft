//! Pure-Rust `Flux2Transformer2DModel` (5 double-stream + 20 single-stream MMDiT blocks)
//! on `candle-core` (CPU and macOS Metal), dequantizing FP8 E4M3FN weights layer-by-layer.

use std::sync::Arc;

use candle_core::{DType, Device, Tensor};
use candle_nn::ops::{silu, softmax_last_dim};

use crate::Result;
use crate::weights::{F32Linear, Flux2Config, Flux2Weights, Fp8Linear};

/// Timestep sinusoidal embedding (`flip_sin_to_cos = true`, `downscale_freq_shift = 0`).
pub fn timestep_embedding(t_1000: f32, dim: usize) -> Vec<f32> {
    let half = dim / 2;
    let mut out = vec![0.0f32; dim];
    let log_max = (10_000.0f64).ln();
    let t = f64::from(t_1000);
    for i in 0..half {
        let freq = (-log_max * (i as f64) / (half as f64)).exp();
        let arg = t * freq;
        out[i] = arg.cos() as f32;
        out[half + i] = arg.sin() as f32;
    }
    out
}

/// Build 4-axis interleaved RoPE `(cos, sin)` tables of shape `[S * head_dim]` for
/// `[txt (0,0,0,l), noisy_latents (0,y,x,0), ref_latents (10,y,x,0)]`.
pub fn build_rope_tables(cfg: Flux2Config, latent_h: usize, latent_w: usize) -> (Vec<f32>, Vec<f32>) {
    let n_txt = cfg.text_seq_len;
    let n_lat = latent_h * latent_w;
    let total = n_txt + 2 * n_lat;
    let hd = cfg.head_dim;
    let mut cos_all = vec![0.0f32; total * hd];
    let mut sin_all = vec![0.0f32; total * hd];

    // Precompute per-axis frequencies in f64 (matching diffusers `freqs_dtype=float64`).
    let mut axis_freqs: Vec<Vec<f64>> = Vec::with_capacity(4);
    for &d_a in &cfg.axes_dims {
        let half = d_a / 2;
        let freqs: Vec<f64> = (0..half).map(|j| 1.0 / cfg.rope_theta.powf((2 * j) as f64 / d_a as f64)).collect();
        axis_freqs.push(freqs);
    }

    let fill_row = |dst_c: &mut [f32], dst_s: &mut [f32], coords: [f64; 4]| {
        let mut off = 0usize;
        for (a, &pos) in coords.iter().enumerate() {
            for &f in &axis_freqs[a] {
                let ang = pos * f;
                let c = ang.cos() as f32;
                let s = ang.sin() as f32;
                dst_c[off] = c;
                dst_c[off + 1] = c;
                dst_s[off] = s;
                dst_s[off + 1] = s;
                off += 2;
            }
        }
    };

    for l in 0..n_txt {
        fill_row(&mut cos_all[l * hd..(l + 1) * hd], &mut sin_all[l * hd..(l + 1) * hd], [0.0, 0.0, 0.0, l as f64]);
    }
    for y in 0..latent_h {
        for x in 0..latent_w {
            let idx = y * latent_w + x;
            let row0 = n_txt + idx;
            fill_row(&mut cos_all[row0 * hd..(row0 + 1) * hd], &mut sin_all[row0 * hd..(row0 + 1) * hd], [0.0, y as f64, x as f64, 0.0]);
            let row1 = n_txt + n_lat + idx;
            fill_row(&mut cos_all[row1 * hd..(row1 + 1) * hd], &mut sin_all[row1 * hd..(row1 + 1) * hd], [10.0, y as f64, x as f64, 0.0]);
        }
    }
    (cos_all, sin_all)
}

/// Pure-Rust `Flux2Transformer2DModel` running on Candle CPU or macOS Metal.
pub struct Flux2Transformer {
    weights: Arc<Flux2Weights>,
    device: Device,
}

impl Flux2Transformer {
    pub fn new(weights: Arc<Flux2Weights>, device: Device) -> Self {
        Self { weights, device }
    }

    /// Compute one flow-matching velocity prediction `[N_lat * in_channels]` given
    /// `img_tokens` (`[2 * N_lat, in_channels]`) at noise level `sigma in [0, 1]`.
    pub fn step(&self, img_tokens: &[f32], latent_h: usize, latent_w: usize, sigma: f32) -> Result<Vec<f32>> {
        let w = &self.weights;
        let cfg = w.config;
        let h = cfg.hidden_dim;
        let m = cfg.mlp_hidden_dim;
        let n_txt = cfg.text_seq_len;
        let n_lat = latent_h * latent_w;
        let n_img = 2 * n_lat;

        // 1. Timestep embedding and shared modulations
        let t_proj = Tensor::from_vec(timestep_embedding(sigma * 1000.0, cfg.timestep_channels), (1, cfg.timestep_channels), &self.device)?;
        let temb = self.lin_f32(&silu(&self.lin_f32(&t_proj, &w.time_in_1)?)?, &w.time_in_2)?;
        let temb_silu = silu(&temb)?;
        let mod_img = self.lin_f32(&temb_silu, &w.double_mod_img)?;
        let mod_txt = self.lin_f32(&temb_silu, &w.double_mod_txt)?;
        let mod_sng = self.lin_f32(&temb_silu, &w.single_mod)?;
        let final_shift = self.lin_f32(&temb_silu, &w.final_mod_shift)?;
        let final_scale = self.lin_f32(&temb_silu, &w.final_mod_scale)?;

        let img_msa = split3(&mod_img, 0, h)?;
        let img_mlp = split3(&mod_img, 3 * h, h)?;
        let txt_msa = split3(&mod_txt, 0, h)?;
        let txt_mlp = split3(&mod_txt, 3 * h, h)?;
        let sng_mod = split3(&mod_sng, 0, h)?;

        // 2. Embed image tokens and load pre-projected text context
        let img_in_t = Tensor::from_slice(img_tokens, (n_img, cfg.in_channels), &self.device)?;
        let mut hidden = self.lin_f32(&img_in_t, &w.img_in)?;
        let mut ctx = Tensor::from_slice(&w.prompt_ctx, (n_txt, h), &self.device)?;

        // 3. 4-axis RoPE tables `[S, head_dim]`
        let (cos_v, sin_v) = build_rope_tables(cfg, latent_h, latent_w);
        let seq_total = n_txt + n_img;
        let rope_cos = Tensor::from_vec(cos_v, (seq_total, 1, cfg.head_dim), &self.device)?;
        let rope_sin = Tensor::from_vec(sin_v, (seq_total, 1, cfg.head_dim), &self.device)?;

        // 4. Double-stream blocks
        for blk in &w.double_blocks {
            let h_norm = self.layer_norm_mod(&hidden, &img_msa.0, &img_msa.1)?;
            let c_norm = self.layer_norm_mod(&ctx, &txt_msa.0, &txt_msa.1)?;

            let iqkv = self.lin_fp8(&h_norm, &blk.img_qkv)?;
            let cqkv = self.lin_fp8(&c_norm, &blk.txt_qkv)?;

            let (iq, ik, iv) = self.split_qkv_norm(&iqkv, n_img, &blk.img_q_norm, &blk.img_k_norm)?;
            let (cq, ck, cv) = self.split_qkv_norm(&cqkv, n_txt, &blk.txt_q_norm, &blk.txt_k_norm)?;

            let q = apply_rope(&Tensor::cat(&[&cq, &iq], 0)?, &rope_cos, &rope_sin)?;
            let k = apply_rope(&Tensor::cat(&[&ck, &ik], 0)?, &rope_cos, &rope_sin)?;
            let v = Tensor::cat(&[&cv, &iv], 0)?;

            let attn_all = self.mha(&q, &k, &v)?;
            let ctx_attn = attn_all.narrow(0, 0, n_txt)?.contiguous()?;
            let img_attn = attn_all.narrow(0, n_txt, n_img)?.contiguous()?;

            let img_out = self.lin_fp8(&img_attn, &blk.img_proj)?;
            hidden = (hidden + img_out.broadcast_mul(&img_msa.2)?)?;
            let h_mlp = self.layer_norm_mod(&hidden, &img_mlp.0, &img_mlp.1)?;
            let h_ff = self.lin_fp8(&swiglu(&self.lin_fp8(&h_mlp, &blk.img_mlp_in)?)?, &blk.img_mlp_out)?;
            hidden = (hidden + h_ff.broadcast_mul(&img_mlp.2)?)?;

            let ctx_out = self.lin_fp8(&ctx_attn, &blk.txt_proj)?;
            ctx = (ctx + ctx_out.broadcast_mul(&txt_msa.2)?)?;
            let c_mlp = self.layer_norm_mod(&ctx, &txt_mlp.0, &txt_mlp.1)?;
            let c_ff = self.lin_fp8(&swiglu(&self.lin_fp8(&c_mlp, &blk.txt_mlp_in)?)?, &blk.txt_mlp_out)?;
            ctx = (ctx + c_ff.broadcast_mul(&txt_mlp.2)?)?;
        }

        // 5. Concatenate `[ctx, hidden]` -> 20 single-stream blocks
        let mut x = Tensor::cat(&[&ctx, &hidden], 0)?;
        for blk in &w.single_blocks {
            let xn = self.layer_norm_mod(&x, &sng_mod.0, &sng_mod.1)?;
            let proj = self.lin_fp8(&xn, &blk.linear1)?;
            let qkv = proj.narrow(1, 0, 3 * h)?.contiguous()?;
            let mlp_in = proj.narrow(1, 3 * h, 2 * m)?.contiguous()?;

            let (q, k, v) = self.split_qkv_norm(&qkv, seq_total, &blk.q_norm, &blk.k_norm)?;
            let q = apply_rope(&q, &rope_cos, &rope_sin)?;
            let k = apply_rope(&k, &rope_cos, &rope_sin)?;
            let attn_out = self.mha(&q, &k, &v)?;
            let mlp_act = swiglu(&mlp_in)?;
            let fused = Tensor::cat(&[&attn_out, &mlp_act], 1)?;
            let out = self.lin_fp8(&fused, &blk.linear2)?;
            x = (x + out.broadcast_mul(&sng_mod.2)?)?;
        }

        // 6. Final AdaLayerNormContinuous + linear on the first `N_lat` image tokens only
        let img_only = x.narrow(0, n_txt, n_lat)?.contiguous()?;
        let normed = self.layer_norm_mod(&img_only, &final_shift, &final_scale)?;
        let out = self.lin_f32(&normed, &w.final_linear)?;
        Ok(out.to_dtype(DType::F32)?.flatten_all()?.to_vec1::<f32>()?)
    }

    fn lin_f32(&self, x: &Tensor, l: &F32Linear) -> Result<Tensor> {
        let wt = Tensor::from_slice(&l.weight, (l.out_dim, l.in_dim), &self.device)?;
        Ok(x.matmul(&wt.t()?)?)
    }

    fn lin_fp8(&self, x: &Tensor, l: &Fp8Linear) -> Result<Tensor> {
        let deq = l.dequantize_f32();
        let wt = Tensor::from_vec(deq, (l.out_dim, l.in_dim), &self.device)?;
        Ok(x.matmul(&wt.t()?)?)
    }

    fn layer_norm_mod(&self, x: &Tensor, shift: &Tensor, scale: &Tensor) -> Result<Tensor> {
        let mean = x.mean_keepdim(1)?;
        let diff = x.broadcast_sub(&mean)?;
        let var = diff.sqr()?.mean_keepdim(1)?;
        let inv_std = (var + f64::from(self.weights.config.eps))?.sqrt()?.recip()?;
        let normed = diff.broadcast_mul(&inv_std)?;
        let one_plus = (scale + 1.0)?;
        Ok(normed.broadcast_mul(&one_plus)?.broadcast_add(shift)?)
    }

    fn rms_norm_head(&self, x: &Tensor, weight: &[f32]) -> Result<Tensor> {
        let hd = self.weights.config.head_dim;
        let ms = x.sqr()?.mean_keepdim(2)?;
        let inv_rms = (ms + f64::from(self.weights.config.eps))?.sqrt()?.recip()?;
        let w = Tensor::from_slice(weight, (1, 1, hd), &self.device)?;
        Ok(x.broadcast_mul(&inv_rms)?.broadcast_mul(&w)?)
    }

    fn split_qkv_norm(&self, qkv: &Tensor, seq: usize, q_w: &[f32], k_w: &[f32]) -> Result<(Tensor, Tensor, Tensor)> {
        let cfg = self.weights.config;
        let h = cfg.hidden_dim;
        let q = qkv.narrow(1, 0, h)?.contiguous()?.reshape((seq, cfg.num_heads, cfg.head_dim))?;
        let k = qkv.narrow(1, h, h)?.contiguous()?.reshape((seq, cfg.num_heads, cfg.head_dim))?;
        let v = qkv.narrow(1, 2 * h, h)?.contiguous()?.reshape((seq, cfg.num_heads, cfg.head_dim))?;
        Ok((self.rms_norm_head(&q, q_w)?, self.rms_norm_head(&k, k_w)?, v))
    }

    fn mha(&self, q: &Tensor, k: &Tensor, v: &Tensor) -> Result<Tensor> {
        let (seq, heads, hd) = q.dims3()?;
        // (seq, heads, hd) -> (heads, seq, hd)
        let qt = q.transpose(0, 1)?.contiguous()?;
        let kt = k.transpose(0, 1)?.contiguous()?;
        let vt = v.transpose(0, 1)?.contiguous()?;
        let scale = 1.0 / (hd as f64).sqrt();
        let scores = (qt.matmul(&kt.transpose(1, 2)?.contiguous()?)? * scale)?;
        let probs = softmax_last_dim(&scores)?;
        let ctx = probs.matmul(&vt)?;
        Ok(ctx.transpose(0, 1)?.contiguous()?.reshape((seq, heads * hd))?)
    }
}

fn split3(t: &Tensor, offset: usize, dim: usize) -> Result<(Tensor, Tensor, Tensor)> {
    Ok((t.narrow(1, offset, dim)?.contiguous()?, t.narrow(1, offset + dim, dim)?.contiguous()?, t.narrow(1, offset + 2 * dim, dim)?.contiguous()?))
}

fn swiglu(x: &Tensor) -> Result<Tensor> {
    let cols = x.dim(1)?;
    let half = cols / 2;
    let gate = silu(&x.narrow(1, 0, half)?.contiguous()?)?;
    let val = x.narrow(1, half, half)?.contiguous()?;
    Ok((gate * val)?)
}

/// Apply interleaved real RoPE to `x: [S, heads, D]` using `cos, sin: [S, 1, D]`.
fn apply_rope(x: &Tensor, cos: &Tensor, sin: &Tensor) -> Result<Tensor> {
    let (seq, heads, d) = x.dims3()?;
    let pairs = x.reshape((seq, heads, d / 2, 2))?;
    let xr = pairs.narrow(3, 0, 1)?;
    let xi = pairs.narrow(3, 1, 1)?;
    let neg_xi = xi.neg()?;
    let x_rot = Tensor::cat(&[&neg_xi, &xr], 3)?.reshape((seq, heads, d))?;
    Ok((x.broadcast_mul(cos)? + x_rot.broadcast_mul(sin)?)?)
}
