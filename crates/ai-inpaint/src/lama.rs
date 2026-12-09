//! Pure-Rust Big-LaMa (`FFCResNetGenerator`) forward pass on `candle-core` (CPU + macOS Metal).

use candle_core::{DType, Device, Tensor};
use candle_nn::ops::sigmoid;

use crate::fft::{irfft2_ortho, rfft2_ortho};
use crate::weights::{FoldedBlock, FoldedConv, FoldedConvTranspose, FoldedFfc, FoldedLama, FoldedSpectral};
use crate::{Error, Result};

struct Conv2dLayer {
    weight: Tensor,
    bias: Tensor,
    stride: usize,
    pad: usize,
}

impl Conv2dLayer {
    fn from_folded(f: &FoldedConv, stride: usize, pad: usize, dev: &Device) -> Result<Self> {
        let weight = Tensor::from_slice(&f.weight, (f.out_c, f.in_c, f.k, f.k), dev)?;
        let bias = Tensor::from_slice(&f.bias, (1, f.out_c, 1, 1), dev)?;
        Ok(Self { weight, bias, stride, pad })
    }

    fn forward_reflect(&self, x: &Tensor) -> Result<Tensor> {
        let padded = if self.pad > 0 { reflect_pad2d(x, self.pad)? } else { x.clone() };
        let y = padded.conv2d(&self.weight, 0, self.stride, 1, 1)?;
        Ok(y.broadcast_add(&self.bias)?)
    }

    fn forward_reflect_no_bias(&self, x: &Tensor) -> Result<Tensor> {
        let padded = if self.pad > 0 { reflect_pad2d(x, self.pad)? } else { x.clone() };
        Ok(padded.conv2d(&self.weight, 0, self.stride, 1, 1)?)
    }

    fn forward_1x1(&self, x: &Tensor) -> Result<Tensor> {
        let y = x.conv2d(&self.weight, 0, 1, 1, 1)?;
        Ok(y.broadcast_add(&self.bias)?)
    }

    fn forward_1x1_no_bias(&self, x: &Tensor) -> Result<Tensor> {
        Ok(x.conv2d(&self.weight, 0, 1, 1, 1)?)
    }
}

struct ConvTranspose2dLayer {
    weight: Tensor,
    bias: Tensor,
}

impl ConvTranspose2dLayer {
    fn from_folded(f: &FoldedConvTranspose, dev: &Device) -> Result<Self> {
        let weight = Tensor::from_slice(&f.weight, (f.in_c, f.out_c, f.k, f.k), dev)?;
        let bias = Tensor::from_slice(&f.bias, (1, f.out_c, 1, 1), dev)?;
        Ok(Self { weight, bias })
    }

    fn forward(&self, x: &Tensor) -> Result<Tensor> {
        // Big-LaMa upsample: ConvTranspose2d(k=3, stride=2, padding=1, output_padding=1)
        let y = x.conv_transpose2d(&self.weight, 1, 1, 2, 1)?;
        Ok(y.broadcast_add(&self.bias)?)
    }
}

struct SpectralLayer {
    conv1: Conv2dLayer,
    fu_conv: Conv2dLayer,
    conv2: Conv2dLayer,
}

impl SpectralLayer {
    fn from_folded(f: &FoldedSpectral, dev: &Device) -> Result<Self> {
        Ok(Self {
            conv1: Conv2dLayer::from_folded(&f.conv1, 1, 0, dev)?,
            fu_conv: Conv2dLayer::from_folded(&f.fu_conv, 1, 0, dev)?,
            conv2: Conv2dLayer::from_folded(&f.conv2, 1, 0, dev)?,
        })
    }

    fn forward(&self, x_g: &Tensor) -> Result<Tensor> {
        let s = self.conv1.forward_1x1(x_g)?.relu()?;
        let (b, c, h, w) = s.dims4()?;
        if b != 1 {
            return Err(Error::InvalidInput(format!("expected batch size 1, got {b}")));
        }
        let dev = s.device().clone();
        let s_vec = s.flatten_all()?.to_vec1::<f32>()?;
        let freq_vec = rfft2_ortho(&s_vec, c, h, w)
            .ok_or_else(|| Error::InvalidInput(format!("bottleneck size ({h}x{w}) must be powers of two >= 2")))?;
        let w_half = w / 2 + 1;
        let freq = Tensor::from_vec(freq_vec, (1, c * 2, h, w_half), &dev)?;
        let freq_out = self.fu_conv.forward_1x1(&freq)?.relu()?;
        let freq_out_vec = freq_out.flatten_all()?.to_vec1::<f32>()?;
        let spat_vec = irfft2_ortho(&freq_out_vec, c, h, w)
            .ok_or_else(|| Error::InvalidInput(format!("irfft2 failed for ({h}x{w})")))?;
        let spat = Tensor::from_vec(spat_vec, (1, c, h, w), &dev)?;
        let merged = (s + spat)?;
        self.conv2.forward_1x1_no_bias(&merged)
    }
}

struct FfcLayer {
    convl2l: Conv2dLayer,
    convg2l: Conv2dLayer,
    convl2g: Conv2dLayer,
    convg2g: SpectralLayer,
}

impl FfcLayer {
    fn from_folded(f: &FoldedFfc, dev: &Device) -> Result<Self> {
        Ok(Self {
            convl2l: Conv2dLayer::from_folded(&f.convl2l, 1, 1, dev)?,
            convg2l: Conv2dLayer::from_folded(&f.convg2l, 1, 1, dev)?,
            convl2g: Conv2dLayer::from_folded(&f.convl2g, 1, 1, dev)?,
            convg2g: SpectralLayer::from_folded(&f.convg2g, dev)?,
        })
    }

    fn forward(&self, x_l: &Tensor, x_g: &Tensor) -> Result<(Tensor, Tensor)> {
        let out_l = (self.convl2l.forward_reflect(x_l)? + self.convg2l.forward_reflect_no_bias(x_g)?)?.relu()?;
        let out_g = (self.convl2g.forward_reflect(x_l)? + self.convg2g.forward(x_g)?)?.relu()?;
        Ok((out_l, out_g))
    }
}

struct ResnetBlock {
    conv1: FfcLayer,
    conv2: FfcLayer,
}

impl ResnetBlock {
    fn from_folded(f: &FoldedBlock, dev: &Device) -> Result<Self> {
        Ok(Self { conv1: FfcLayer::from_folded(&f.conv1, dev)?, conv2: FfcLayer::from_folded(&f.conv2, dev)? })
    }

    fn forward(&self, x_l: &Tensor, x_g: &Tensor) -> Result<(Tensor, Tensor)> {
        let (y_l, y_g) = self.conv1.forward(x_l, x_g)?;
        let (y_l, y_g) = self.conv2.forward(&y_l, &y_g)?;
        Ok(((x_l + y_l)?, (x_g + y_g)?))
    }
}

/// Loaded `FFCResNetGenerator` running on a Candle [`Device`] (CPU or macOS Metal).
pub struct Generator {
    device: Device,
    head: Conv2dLayer,
    down1: Conv2dLayer,
    down2: Conv2dLayer,
    down3_l: Conv2dLayer,
    down3_g: Conv2dLayer,
    blocks: Vec<ResnetBlock>,
    up1: ConvTranspose2dLayer,
    up2: ConvTranspose2dLayer,
    up3: ConvTranspose2dLayer,
    tail: Conv2dLayer,
}

impl Generator {
    /// Upload BN-folded weights onto `device`.
    pub fn from_folded(f: &FoldedLama, device: &Device) -> Result<Self> {
        let blocks = f.blocks.iter().map(|b| ResnetBlock::from_folded(b, device)).collect::<Result<Vec<_>>>()?;
        Ok(Self {
            device: device.clone(),
            head: Conv2dLayer::from_folded(&f.head, 1, 3, device)?,
            down1: Conv2dLayer::from_folded(&f.down1, 2, 1, device)?,
            down2: Conv2dLayer::from_folded(&f.down2, 2, 1, device)?,
            down3_l: Conv2dLayer::from_folded(&f.down3_l, 2, 1, device)?,
            down3_g: Conv2dLayer::from_folded(&f.down3_g, 2, 1, device)?,
            blocks,
            up1: ConvTranspose2dLayer::from_folded(&f.up1, device)?,
            up2: ConvTranspose2dLayer::from_folded(&f.up2, device)?,
            up3: ConvTranspose2dLayer::from_folded(&f.up3, device)?,
            tail: Conv2dLayer::from_folded(&f.tail, 1, 3, device)?,
        })
    }

    /// Run `input` (`[4, height, width]` CHW) through the generator, returning `[3, height, width]` CHW in `[0, 1]`.
    pub fn forward(&self, input: &[f32], width: usize, height: usize) -> Result<Vec<f32>> {
        validate_input_dims(width, height, input.len())?;
        let x = Tensor::from_slice(input, (1, 4, height, width), &self.device)?.to_dtype(DType::F32)?;
        let x = self.head.forward_reflect(&x)?.relu()?;
        let x = self.down1.forward_reflect(&x)?.relu()?;
        let x = self.down2.forward_reflect(&x)?.relu()?;
        let mut x_l = self.down3_l.forward_reflect(&x)?.relu()?;
        let mut x_g = self.down3_g.forward_reflect(&x)?.relu()?;
        for block in &self.blocks {
            let (nl, ng) = block.forward(&x_l, &x_g)?;
            x_l = nl;
            x_g = ng;
        }
        let x = Tensor::cat(&[&x_l, &x_g], 1)?;
        let x = self.up1.forward(&x)?.relu()?;
        let x = self.up2.forward(&x)?.relu()?;
        let x = self.up3.forward(&x)?.relu()?;
        let x = sigmoid(&self.tail.forward_reflect(&x)?)?;
        Ok(x.flatten_all()?.to_vec1::<f32>()?)
    }
}

/// Validate that `(width, height)` are multiples of 8 whose `/ 8` are powers of two (`>= 2`) and
/// `len == 4 * width * height`.
pub fn validate_input_dims(width: usize, height: usize, len: usize) -> Result<()> {
    let ok_side = |s: usize| s >= 16 && s.is_multiple_of(8) && (s / 8).is_power_of_two();
    if !ok_side(width) || !ok_side(height) {
        return Err(Error::InvalidInput(format!(
            "Big-LaMa input size {width}x{height} must have sides in {{16, 32, 64, 128, 256, 512, 1024}}"
        )));
    }
    let want = 4usize.checked_mul(width).and_then(|v| v.checked_mul(height)).ok_or_else(|| Error::InvalidInput("input size overflow".into()))?;
    if len != want {
        return Err(Error::InvalidInput(format!("expected {want} input floats for 4x{height}x{width}, got {len}")));
    }
    Ok(())
}

/// 2D reflection padding matching PyTorch `nn.ReflectionPad2d(pad)` / `padding_mode='reflect'`.
fn reflect_pad2d(x: &Tensor, pad: usize) -> Result<Tensor> {
    if pad == 0 {
        return Ok(x.clone());
    }
    let (_b, _c, h, w) = x.dims4()?;
    if pad >= h || pad >= w {
        return Err(Error::InvalidInput(format!("reflect pad {pad} exceeds spatial size {h}x{w}")));
    }
    let dev = x.device();
    // Reflect along H (dim 2)
    let mut h_idx = Vec::with_capacity(h + 2 * pad);
    for i in (1..=pad).rev() {
        h_idx.push(i as u32);
    }
    for i in 0..h {
        h_idx.push(i as u32);
    }
    for i in 0..pad {
        h_idx.push((h - 2 - i) as u32);
    }
    let h_idx = Tensor::from_vec(h_idx, (h + 2 * pad,), dev)?;
    let x = x.index_select(&h_idx, 2)?;
    // Reflect along W (dim 3)
    let mut w_idx = Vec::with_capacity(w + 2 * pad);
    for i in (1..=pad).rev() {
        w_idx.push(i as u32);
    }
    for i in 0..w {
        w_idx.push(i as u32);
    }
    for i in 0..pad {
        w_idx.push((w - 2 - i) as u32);
    }
    let w_idx = Tensor::from_vec(w_idx, (w + 2 * pad,), dev)?;
    Ok(x.index_select(&w_idx, 3)?)
}

#[cfg(test)]
mod tests {
    use super::{Generator, reflect_pad2d};
    use crate::weights::{FoldedLama, LamaConfig, synthetic_weights};
    use candle_core::{Device, Tensor};

    #[test]
    fn reflect_pad2d_mirrors_without_repeating_border() {
        let data: Vec<f32> = (0..16).map(|v| v as f32).collect();
        let t = Tensor::from_vec(data, (1, 1, 4, 4), &Device::Cpu).unwrap();
        let p = reflect_pad2d(&t, 1).unwrap();
        assert_eq!(p.dims(), &[1, 1, 6, 6]);
        let v = p.flatten_all().unwrap().to_vec1::<f32>().unwrap();
        // Row 0 mirrors row 1: [5, 4, 5, 6, 7, 6]
        assert_eq!(&v[0..6], &[5.0, 4.0, 5.0, 6.0, 7.0, 6.0]);
        // Row 1 is padded row 0: [1, 0, 1, 2, 3, 2]
        assert_eq!(&v[6..12], &[1.0, 0.0, 1.0, 2.0, 3.0, 2.0]);
    }

    #[test]
    fn tiny_generator_runs_deterministically_in_unit_range() {
        let w = synthetic_weights(LamaConfig::TINY_TEST, 123);
        let folded = FoldedLama::from_weights_with_config(&w, LamaConfig::TINY_TEST).unwrap();
        let generator = Generator::from_folded(&folded, &Device::Cpu).unwrap();
        let (width, height) = (64usize, 64usize);
        let input: Vec<f32> = (0..4 * width * height).map(|i| ((i % 97) as f32) / 97.0).collect();
        let a = generator.forward(&input, width, height).unwrap();
        let b = generator.forward(&input, width, height).unwrap();
        assert_eq!(a.len(), 3 * width * height);
        assert_eq!(a, b);
        assert!(a.iter().all(|v| v.is_finite() && *v >= 0.0 && *v <= 1.0));
    }
}
