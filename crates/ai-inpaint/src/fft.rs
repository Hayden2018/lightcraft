//! Pure-Rust radix-2 Cooley-Tukey 2D real FFT / inverse real FFT (`norm="ortho"`).
//!
//! Designed for Big-LaMa's `FourierUnit`: bottleneck feature maps have exact power-of-two spatial
//! dimensions `(H', W')` (because cropped/padded inputs are multiples of 8 whose `/ 8` are powers
//! of two: 8, 16, 32, 64, 128). Zero external FFT crates required.

use rayon::prelude::*;
use std::f32::consts::TAU;

/// One complex number `(re, im)`.
#[derive(Clone, Copy, Debug, Default)]
struct Complex {
    re: f32,
    im: f32,
}

impl Complex {
    #[inline]
    fn new(re: f32, im: f32) -> Self {
        Self { re, im }
    }

    #[inline]
    fn add(self, o: Self) -> Self {
        Self { re: self.re + o.re, im: self.im + o.im }
    }

    #[inline]
    fn sub(self, o: Self) -> Self {
        Self { re: self.re - o.re, im: self.im - o.im }
    }

    #[inline]
    fn mul(self, o: Self) -> Self {
        Self { re: self.re * o.re - self.im * o.im, im: self.re * o.im + self.im * o.re }
    }

    #[inline]
    fn conj(self) -> Self {
        Self { re: self.re, im: -self.im }
    }
}

/// Precomputed bit-reversal permutation and stage twiddles for one power-of-two 1D FFT length.
struct Plan1d {
    n: usize,
    bitrev: Vec<usize>,
    /// Forward twiddles (`exp(-i * 2pi * j / len)`) laid out stage by stage.
    twiddles_fwd: Vec<Complex>,
    /// Inverse twiddles (`exp(+i * 2pi * j / len)`).
    twiddles_inv: Vec<Complex>,
}

impl Plan1d {
    fn new(n: usize) -> Option<Self> {
        if n == 0 || !n.is_power_of_two() {
            return None;
        }
        let bits = n.trailing_zeros();
        let bitrev: Vec<usize> = (0..n).map(|i| i.reverse_bits().wrapping_shr(usize::BITS - bits)).collect();
        let mut twiddles_fwd = Vec::with_capacity(n);
        let mut twiddles_inv = Vec::with_capacity(n);
        let mut half = 1usize;
        while half < n {
            let len = half * 2;
            let step = TAU / len as f32;
            for j in 0..half {
                let a = step * j as f32;
                let (s, c) = a.sin_cos();
                twiddles_fwd.push(Complex::new(c, -s));
                twiddles_inv.push(Complex::new(c, s));
            }
            half = len;
        }
        Some(Self { n, bitrev, twiddles_fwd, twiddles_inv })
    }

    fn execute(&self, buf: &mut [Complex], inverse: bool) {
        let n = self.n;
        if n <= 1 {
            return;
        }
        for (i, &j) in self.bitrev.iter().enumerate() {
            if i < j {
                buf.swap(i, j);
            }
        }
        let twiddles = if inverse { &self.twiddles_inv } else { &self.twiddles_fwd };
        let mut half = 1usize;
        let mut tw_off = 0usize;
        while half < n {
            let len = half * 2;
            let tw = &twiddles[tw_off..tw_off + half];
            let mut start = 0usize;
            while start < n {
                for j in 0..half {
                    let u = buf[start + j];
                    let v = buf[start + j + half].mul(tw[j]);
                    buf[start + j] = u.add(v);
                    buf[start + j + half] = u.sub(v);
                }
                start += len;
            }
            tw_off += half;
            half = len;
        }
    }
}

/// 2D real-to-complex FFT (`norm="ortho"`) matching PyTorch `torch.fft.rfft2(x, norm="ortho")`
/// followed by Big-LaMa's `(B, C, H, W/2+1, 2) -> permute(0, 1, 4, 2, 3) -> reshape(B, 2*C, H, W/2+1)`.
///
/// - `input`: CHW `[channels, h, w]` where `h` and `w` are powers of two (`>= 2`).
/// - Returns CHW `[2 * channels, h, w / 2 + 1]` with channel `2 * c` = real, `2 * c + 1` = imag.
pub fn rfft2_ortho(input: &[f32], channels: usize, h: usize, w: usize) -> Option<Vec<f32>> {
    let plan_w = Plan1d::new(w)?;
    let plan_h = Plan1d::new(h)?;
    let plane_in = h.checked_mul(w)?;
    if input.len() != channels.checked_mul(plane_in)? {
        return None;
    }
    let w_half = w / 2 + 1;
    let plane_out = h.checked_mul(w_half)?;
    let scale = 1.0 / (plane_in as f32).sqrt();
    let mut out = vec![0.0f32; channels.checked_mul(2)?.checked_mul(plane_out)?];

    out.par_chunks_mut(2 * plane_out).enumerate().for_each(|(c, dst)| {
        let src = &input[c * plane_in..(c + 1) * plane_in];
        let mut row_buf = vec![Complex::default(); w];
        let mut grid = vec![Complex::default(); plane_out];
        // Row-wise 1D RFFT (keep 0..=w/2)
        for y in 0..h {
            let row = &src[y * w..(y + 1) * w];
            for x in 0..w {
                row_buf[x] = Complex::new(row[x], 0.0);
            }
            plan_w.execute(&mut row_buf, false);
            grid[y * w_half..(y + 1) * w_half].copy_from_slice(&row_buf[..w_half]);
        }
        // Column-wise 1D FFT + ortho scale + split into [re_plane, im_plane]
        let (re_plane, im_plane) = dst.split_at_mut(plane_out);
        let mut col_buf = vec![Complex::default(); h];
        for x in 0..w_half {
            for y in 0..h {
                col_buf[y] = grid[y * w_half + x];
            }
            plan_h.execute(&mut col_buf, false);
            for y in 0..h {
                let idx = y * w_half + x;
                re_plane[idx] = col_buf[y].re * scale;
                im_plane[idx] = col_buf[y].im * scale;
            }
        }
    });
    Some(out)
}

/// Inverse 2D complex-to-real FFT (`norm="ortho"`) matching Big-LaMa's `FourierUnit` inverse path:
/// unpacks interleaved `[2 * channels, h, w / 2 + 1]` (channel `2*c` = Re, `2*c+1` = Im) and runs
/// `torch.fft.irfft2(..., s=(h, w), norm="ortho")`.
///
/// - Returns CHW `[channels, h, w]`.
pub fn irfft2_ortho(freq: &[f32], channels: usize, h: usize, w: usize) -> Option<Vec<f32>> {
    let plan_w = Plan1d::new(w)?;
    let plan_h = Plan1d::new(h)?;
    let w_half = w / 2 + 1;
    let plane_in = h.checked_mul(w_half)?;
    let plane_out = h.checked_mul(w)?;
    if freq.len() != channels.checked_mul(2)?.checked_mul(plane_in)? {
        return None;
    }
    let scale = 1.0 / (plane_out as f32).sqrt();
    let mut out = vec![0.0f32; channels.checked_mul(plane_out)?];

    out.par_chunks_mut(plane_out).enumerate().for_each(|(c, dst)| {
        let src = &freq[c * 2 * plane_in..(c + 1) * 2 * plane_in];
        let (re_plane, im_plane) = src.split_at(plane_in);
        let mut grid = vec![Complex::default(); plane_in];
        let mut col_buf = vec![Complex::default(); h];
        // Column-wise inverse 1D FFT (unnormalized sum exp(+2pi i))
        for x in 0..w_half {
            for y in 0..h {
                let idx = y * w_half + x;
                col_buf[y] = Complex::new(re_plane[idx], im_plane[idx]);
            }
            plan_h.execute(&mut col_buf, true);
            for y in 0..h {
                grid[y * w_half + x] = col_buf[y];
            }
        }
        // Row-wise inverse 1D RFFT using Hermitian symmetry (conj of 1..w/2; DC/Nyquist imag drops in Re())
        let mut row_buf = vec![Complex::default(); w];
        for y in 0..h {
            let row_in = &grid[y * w_half..(y + 1) * w_half];
            row_buf[0] = Complex::new(row_in[0].re, 0.0);
            for k in 1..w / 2 {
                row_buf[k] = row_in[k];
                row_buf[w - k] = row_in[k].conj();
            }
            row_buf[w / 2] = Complex::new(row_in[w / 2].re, 0.0);
            plan_w.execute(&mut row_buf, true);
            let row_out = &mut dst[y * w..(y + 1) * w];
            for x in 0..w {
                row_out[x] = row_buf[x].re * scale;
            }
        }
    });
    Some(out)
}

#[cfg(test)]
mod tests {
    use super::{irfft2_ortho, rfft2_ortho};

    fn det_signal(len: usize) -> Vec<f32> {
        (0..len)
            .map(|i| {
                let t = i as f32 * 0.37;
                t.sin() * 0.7 + (t * 2.3).cos() * 0.3
            })
            .collect()
    }

    #[test]
    fn roundtrip_and_parseval_square_and_rect() {
        for (c, h, w) in [(1, 8, 8), (3, 16, 32), (4, 64, 64), (2, 32, 16)] {
            let x = det_signal(c * h * w);
            let f = rfft2_ortho(&x, c, h, w).unwrap();
            let y = irfft2_ortho(&f, c, h, w).unwrap();
            assert_eq!(y.len(), x.len());
            let max_err = x.iter().zip(&y).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
            assert!(max_err < 1e-4, "roundtrip ({c},{h},{w}) max_err={max_err}");

            // Parseval energy conservation for ortho 2D RFFT:
            // DC (x=0) and Nyquist (x=w/2) count once; interior frequencies count twice.
            let w_half = w / 2 + 1;
            let plane_in = h * w;
            let plane_f = h * w_half;
            for ch in 0..c {
                let spatial_e: f32 = x[ch * plane_in..(ch + 1) * plane_in].iter().map(|v| v * v).sum();
                let re = &f[ch * 2 * plane_f..ch * 2 * plane_f + plane_f];
                let im = &f[ch * 2 * plane_f + plane_f..(ch + 1) * 2 * plane_f];
                let mut freq_e = 0.0f32;
                for row in 0..h {
                    for col in 0..w_half {
                        let idx = row * w_half + col;
                        let mult = if col == 0 || col == w / 2 { 1.0 } else { 2.0 };
                        freq_e += mult * (re[idx] * re[idx] + im[idx] * im[idx]);
                    }
                }
                assert!(
                    (spatial_e - freq_e).abs() <= spatial_e.max(1.0) * 1e-4,
                    "Parseval ({c},{h},{w}) ch={ch}: {spatial_e} vs {freq_e}"
                );
            }
        }
    }

    #[test]
    fn irfft2_matches_direct_dft_on_non_hermitian_dc_and_nyquist() {
        // After Conv1x1+BN+ReLU in frequency space, DC/Nyquist columns have arbitrary non-zero imag parts.
        let (h, w) = (8usize, 8usize);
        let w_half = w / 2 + 1;
        let freq = det_signal(2 * h * w_half);
        let got = irfft2_ortho(&freq, 1, h, w).unwrap();
        let (re, im) = freq.split_at(h * w_half);
        // Reference: exact 1D inverse DFT on columns, then Hermitian 1D inverse DFT on rows, * 1/sqrt(h*w)
        let mut col_re = vec![0.0f64; h * w_half];
        let mut col_im = vec![0.0f64; h * w_half];
        for x in 0..w_half {
            for y in 0..h {
                let mut sr = 0.0f64;
                let mut si = 0.0f64;
                for ky in 0..h {
                    let a = std::f64::consts::TAU * (ky * y) as f64 / h as f64;
                    let (s, c) = a.sin_cos();
                    let r = f64::from(re[ky * w_half + x]);
                    let m = f64::from(im[ky * w_half + x]);
                    sr += r * c - m * s;
                    si += r * s + m * c;
                }
                col_re[y * w_half + x] = sr;
                col_im[y * w_half + x] = si;
            }
        }
        let scale = 1.0 / ((h * w) as f64).sqrt();
        for y in 0..h {
            for x in 0..w {
                let mut sum = col_re[y * w_half];
                let nyq_sign = if x % 2 == 0 { 1.0 } else { -1.0 };
                sum += col_re[y * w_half + w / 2] * nyq_sign;
                for kx in 1..w / 2 {
                    let a = std::f64::consts::TAU * (kx * x) as f64 / w as f64;
                    let (s, c) = a.sin_cos();
                    let r = col_re[y * w_half + kx];
                    let m = col_im[y * w_half + kx];
                    // kx and w-kx conjugate pair contributes 2 * Re((r + i m) * (c + i s))
                    sum += 2.0 * (r * c - m * s);
                }
                let expected = (sum * scale) as f32;
                let diff = (got[y * w + x] - expected).abs();
                assert!(diff < 1e-4, "mismatch at ({y},{x}): got={} expected={expected}", got[y * w + x]);
            }
        }
    }
}
