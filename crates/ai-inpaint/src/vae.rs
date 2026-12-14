//! Pure-Rust `AutoencoderKLFlux2` (encode + decode) on `candle-core` (CPU and macOS Metal).

use candle_core::{DType, Device, Tensor};
use candle_nn::ops::{silu, softmax_last_dim};

use crate::Result;
use crate::weights::{Conv2dW, Flux2Config, GroupNormW, LinearBiasW, VaeAttnW, VaeResnetW, VaeWeights};

/// Pure-Rust `AutoencoderKLFlux2` running on a Candle `Device` (CPU or macOS Metal).
pub struct Flux2Vae {
    cfg: Flux2Config,
    weights: VaeWeights,
    device: Device,
}

impl Flux2Vae {
    pub fn new(cfg: Flux2Config, weights: VaeWeights, device: Device) -> Self {
        Self { cfg, weights, device }
    }

    /// Encode `rgb_chw` (`[3, height, width]` in `[-1, 1]`) into patchified, BN-normalized latents
    /// of shape `[N_lat * 4 * latent_ch]` (`N_lat = (height/16) * (width/16)`).
    pub fn encode(&self, rgb_chw: &[f32], width: usize, height: usize) -> Result<Vec<f32>> {
        let mut x = Tensor::from_slice(rgb_chw, (1, 3, height, width), &self.device)?;
        x = self.conv2d(&x, &self.weights.enc_conv_in, 1, 1)?;
        for blk in &self.weights.enc_down {
            for r in &blk.resnets {
                x = self.resnet(&x, r)?;
            }
            if let Some(ds) = &blk.downsample {
                // Diffusers Downsample2D: asymmetric pad (left=0, right=1, top=0, bottom=1), stride 2, pad 0.
                x = x.pad_with_zeros(3, 0, 1)?.pad_with_zeros(2, 0, 1)?;
                x = self.conv2d(&x, ds, 2, 0)?;
            }
        }
        x = self.resnet(&x, &self.weights.enc_mid_res0)?;
        x = self.mid_attn(&x, &self.weights.enc_mid_attn)?;
        x = self.resnet(&x, &self.weights.enc_mid_res1)?;
        x = self.group_norm(&x, &self.weights.enc_norm_out)?;
        x = silu(&x)?;
        x = self.conv2d(&x, &self.weights.enc_conv_out, 1, 1)?;
        x = self.conv2d(&x, &self.weights.quant_conv, 1, 0)?;

        // Posterior mode (`sample_mode="argmax"`): first `latent_ch` channels of `[1, 2*L, H/8, W/8]`.
        let lch = self.cfg.vae_latent_ch;
        let mean = x.narrow(1, 0, lch)?.contiguous()?;
        let (_, _, mh, mw) = mean.dims4()?;
        let (lh, lw) = (mh / 2, mw / 2);
        // Patchify 2x2: (1, L, lh, 2, lw, 2) -> (1, L, 2, 2, lh, lw) -> (1, 4*L, lh, lw).
        let patched = mean.reshape((1, lch, lh, 2, lw, 2))?.permute((0, 1, 3, 5, 2, 4))?.contiguous()?.reshape((lch * 4, lh * lw))?;
        let data = patched.to_dtype(DType::F32)?.to_vec2::<f32>()?;
        // Normalize with BN stats and pack to `[lh * lw, 4 * L]`.
        let pch = lch * 4;
        let n_lat = lh * lw;
        let mut out = vec![0.0f32; n_lat * pch];
        for c in 0..pch {
            let m = self.weights.bn_mean[c];
            let inv_s = 1.0 / self.weights.bn_std[c];
            let row = &data[c];
            for i in 0..n_lat {
                out[i * pch + c] = (row[i] - m) * inv_s;
            }
        }
        Ok(out)
    }

    /// Decode patchified, BN-normalized latents (`[lh * lw * 4 * latent_ch]`) to `[3, lh*16, lw*16]` in `[0, 1]`.
    pub fn decode(&self, latents: &[f32], latent_h: usize, latent_w: usize) -> Result<Vec<f32>> {
        let lch = self.cfg.vae_latent_ch;
        let pch = lch * 4;
        let n_lat = latent_h * latent_w;
        // Unpack `[n_lat, pch]` -> `[pch, latent_h, latent_w]` and denormalize BN stats.
        let mut denorm = vec![0.0f32; pch * n_lat];
        for c in 0..pch {
            let m = self.weights.bn_mean[c];
            let s = self.weights.bn_std[c];
            let dst = &mut denorm[c * n_lat..(c + 1) * n_lat];
            for i in 0..n_lat {
                dst[i] = latents[i * pch + c] * s + m;
            }
        }
        // Unpatchify 2x2: (1, L, 2, 2, lh, lw) -> (1, L, lh, 2, lw, 2) -> (1, L, lh*2, lw*2).
        let mut x = Tensor::from_vec(denorm, (1, lch, 2, 2, latent_h, latent_w), &self.device)?
            .permute((0, 1, 4, 2, 5, 3))?
            .contiguous()?
            .reshape((1, lch, latent_h * 2, latent_w * 2))?;

        x = self.conv2d(&x, &self.weights.post_quant_conv, 1, 0)?;
        x = self.conv2d(&x, &self.weights.dec_conv_in, 1, 1)?;
        x = self.resnet(&x, &self.weights.dec_mid_res0)?;
        x = self.mid_attn(&x, &self.weights.dec_mid_attn)?;
        x = self.resnet(&x, &self.weights.dec_mid_res1)?;
        for blk in &self.weights.dec_up {
            for r in &blk.resnets {
                x = self.resnet(&x, r)?;
            }
            if let Some(us) = &blk.upsample {
                let (_, _, cur_h, cur_w) = x.dims4()?;
                x = x.upsample_nearest2d(cur_h * 2, cur_w * 2)?;
                x = self.conv2d(&x, us, 1, 1)?;
            }
        }
        x = self.group_norm(&x, &self.weights.dec_norm_out)?;
        x = silu(&x)?;
        x = self.conv2d(&x, &self.weights.dec_conv_out, 1, 1)?;
        let out = x.squeeze(0)?.to_dtype(DType::F32)?.flatten_all()?.to_vec1::<f32>()?;
        Ok(out.into_iter().map(|v| (v * 0.5 + 0.5).clamp(0.0, 1.0)).collect())
    }

    fn conv2d(&self, x: &Tensor, w: &Conv2dW, stride: usize, pad: usize) -> Result<Tensor> {
        let wt = Tensor::from_slice(&w.weight, (w.out_c, w.in_c, w.k, w.k), &self.device)?;
        let b = Tensor::from_slice(&w.bias, (1, w.out_c, 1, 1), &self.device)?;
        let y = x.conv2d(&wt, pad, stride, 1, 1)?;
        Ok(y.broadcast_add(&b)?)
    }

    fn group_norm(&self, x: &Tensor, g: &GroupNormW) -> Result<Tensor> {
        let (b, c, h, w) = x.dims4()?;
        let groups = self.cfg.vae_groups.min(c);
        let cpg = c / groups;
        let xr = x.reshape((b, groups, cpg * h * w))?;
        let mean = xr.mean_keepdim(2)?;
        let diff = xr.broadcast_sub(&mean)?;
        let var = diff.sqr()?.mean_keepdim(2)?;
        let inv_std = (var + f64::from(self.cfg.eps))?.sqrt()?.recip()?;
        let normed = diff.broadcast_mul(&inv_std)?.reshape((b, c, h, w))?;
        let wt = Tensor::from_slice(&g.weight, (1, c, 1, 1), &self.device)?;
        let bs = Tensor::from_slice(&g.bias, (1, c, 1, 1), &self.device)?;
        Ok(normed.broadcast_mul(&wt)?.broadcast_add(&bs)?)
    }

    fn linear_bias(&self, x: &Tensor, l: &LinearBiasW) -> Result<Tensor> {
        let wt = Tensor::from_slice(&l.weight, (l.out_dim, l.in_dim), &self.device)?;
        let b = Tensor::from_slice(&l.bias, (1, l.out_dim), &self.device)?;
        Ok(x.matmul(&wt.t()?)?.broadcast_add(&b)?)
    }

    fn resnet(&self, x: &Tensor, r: &VaeResnetW) -> Result<Tensor> {
        let mut h = self.group_norm(x, &r.norm1)?;
        h = silu(&h)?;
        h = self.conv2d(&h, &r.conv1, 1, 1)?;
        h = self.group_norm(&h, &r.norm2)?;
        h = silu(&h)?;
        h = self.conv2d(&h, &r.conv2, 1, 1)?;
        let skip = match &r.shortcut {
            Some(sc) => self.conv2d(x, sc, 1, 0)?,
            None => x.clone(),
        };
        Ok((h + skip)?)
    }

    fn mid_attn(&self, x: &Tensor, a: &VaeAttnW) -> Result<Tensor> {
        let (_, c, h, w) = x.dims4()?;
        let hw = h * w;
        let n = self.group_norm(x, &a.group_norm)?;
        // (1, C, H, W) -> (H*W, C)
        let flat = n.squeeze(0)?.reshape((c, hw))?.t()?.contiguous()?;
        let q = self.linear_bias(&flat, &a.to_q)?;
        let k = self.linear_bias(&flat, &a.to_k)?;
        let v = self.linear_bias(&flat, &a.to_v)?;
        let scale = 1.0 / (c as f64).sqrt();
        let scores = (q.matmul(&k.t()?)? * scale)?;
        let probs = softmax_last_dim(&scores)?;
        let ctx = probs.matmul(&v)?;
        let out = self.linear_bias(&ctx, &a.to_out)?;
        let out_4d = out.t()?.contiguous()?.reshape((1, c, h, w))?;
        Ok((x + out_4d)?)
    }
}
