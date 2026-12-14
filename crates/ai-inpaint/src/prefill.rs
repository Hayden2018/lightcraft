//! Multi-scale harmonic boundary prefill for masked regions before VAE encoding.
//!
//! Neutralizes the masked object with a smooth Laplace interpolation of its surrounding pixels so
//! FLUX.2-klein's reference image tokens (`t = 10`) never see — or copy back — the masked object.

/// Fill pixels where `mask[y * w + x] >= 0.5` in `rgb_chw` (`[3, h, w]`, `[0, 1]`) with a smooth
/// multi-scale harmonic interpolation of the surrounding unmasked pixels.
pub fn prefill_masked_rgb(rgb_chw: &[f32], mask: &[f32], w: usize, h: usize) -> Vec<f32> {
    let hw = w * h;
    if hw == 0 || rgb_chw.len() != 3 * hw || mask.len() != hw {
        return rgb_chw.to_vec();
    }
    let hole: Vec<bool> = mask.iter().map(|&m| m >= 0.5).collect();
    if !hole.iter().any(|&b| b) {
        return rgb_chw.to_vec();
    }
    // Solve each channel on a multi-scale pyramid so large holes converge cleanly in < 5 ms.
    let mut out = rgb_chw.to_vec();
    for c in 0..3 {
        let plane = solve_harmonic_multiscale(&rgb_chw[c * hw..(c + 1) * hw], &hole, w, h);
        out[c * hw..(c + 1) * hw].copy_from_slice(&plane);
    }
    out
}

fn solve_harmonic_multiscale(src: &[f32], hole: &[bool], w: usize, h: usize) -> Vec<f32> {
    let mut vals = src.to_vec();
    if w > 32 && h > 32 {
        let cw = w.div_ceil(2);
        let ch = h.div_ceil(2);
        let mut c_src = vec![0.0f32; cw * ch];
        let mut c_hole = vec![true; cw * ch];
        for cy in 0..ch {
            for cx in 0..cw {
                let mut sum = 0.0f32;
                let mut cnt = 0u32;
                for dy in 0..2 {
                    let sy = cy * 2 + dy;
                    if sy >= h {
                        continue;
                    }
                    for dx in 0..2 {
                        let sx = cx * 2 + dx;
                        if sx >= w {
                            continue;
                        }
                        let idx = sy * w + sx;
                        if !hole[idx] {
                            sum += src[idx];
                            cnt += 1;
                        }
                    }
                }
                if cnt > 0 {
                    c_src[cy * cw + cx] = sum / cnt as f32;
                    c_hole[cy * cw + cx] = false;
                }
            }
        }
        let coarse = solve_harmonic_multiscale(&c_src, &c_hole, cw, ch);
        // Bilinearly initialize holes from coarse harmonic solution.
        for y in 0..h {
            let fy = ((y as f32 + 0.5) * 0.5 - 0.5).clamp(0.0, (ch - 1) as f32);
            let y0 = fy.floor() as usize;
            let y1 = (y0 + 1).min(ch - 1);
            let ty = fy - y0 as f32;
            for x in 0..w {
                let idx = y * w + x;
                if !hole[idx] {
                    continue;
                }
                let fx = ((x as f32 + 0.5) * 0.5 - 0.5).clamp(0.0, (cw - 1) as f32);
                let x0 = fx.floor() as usize;
                let x1 = (x0 + 1).min(cw - 1);
                let tx = fx - x0 as f32;
                let p00 = coarse[y0 * cw + x0];
                let p10 = coarse[y0 * cw + x1];
                let p01 = coarse[y1 * cw + x0];
                let p11 = coarse[y1 * cw + x1];
                let top = p00 + (p10 - p00) * tx;
                let bot = p01 + (p11 - p01) * tx;
                vals[idx] = top + (bot - top) * ty;
            }
        }
    } else {
        // Base level: initialize holes to the mean of unmasked pixels (or 0.5 if all masked).
        let (mut sum, mut cnt) = (0.0f64, 0usize);
        for (&v, &is_h) in src.iter().zip(hole) {
            if !is_h {
                sum += f64::from(v);
                cnt += 1;
            }
        }
        let fill = if cnt > 0 { (sum / cnt as f64) as f32 } else { 0.5 };
        for (v, &is_h) in vals.iter_mut().zip(hole) {
            if is_h {
                *v = fill;
            }
        }
    }

    // Smooth Gauss-Seidel SOR relaxation on hole pixels only.
    let iters = if w <= 32 && h <= 32 { 48 } else { 12 };
    let omega = 1.6f32;
    for _ in 0..iters {
        for y in 0..h {
            let row = y * w;
            for x in 0..w {
                let idx = row + x;
                if !hole[idx] {
                    continue;
                }
                let mut acc = 0.0f32;
                let mut n = 0.0f32;
                if x > 0 {
                    acc += vals[idx - 1];
                    n += 1.0;
                }
                if x + 1 < w {
                    acc += vals[idx + 1];
                    n += 1.0;
                }
                if y > 0 {
                    acc += vals[idx - w];
                    n += 1.0;
                }
                if y + 1 < h {
                    acc += vals[idx + w];
                    n += 1.0;
                }
                if n > 0.0 {
                    let avg = acc / n;
                    vals[idx] = (vals[idx] + omega * (avg - vals[idx])).clamp(0.0, 1.0);
                }
            }
        }
    }
    vals
}

#[cfg(test)]
mod tests {
    use super::prefill_masked_rgb;

    #[test]
    fn prefill_erases_masked_object_with_surrounding_color() {
        let (w, h) = (128, 128);
        let hw = w * h;
        let sky = [0.2f32, 0.5, 0.85];
        let sign = [0.95f32, 0.85, 0.05];
        let mut rgb = vec![0.0f32; 3 * hw];
        let mut mask = vec![0.0f32; hw];
        for y in 0..h {
            for x in 0..w {
                let i = y * w + x;
                let inside = (40..88).contains(&x) && (40..88).contains(&y);
                let col = if inside { sign } else { sky };
                rgb[i] = col[0];
                rgb[hw + i] = col[1];
                rgb[2 * hw + i] = col[2];
                if inside {
                    mask[i] = 1.0;
                }
            }
        }
        let filled = prefill_masked_rgb(&rgb, &mask, w, h);
        let c = 64 * w + 64;
        for ch in 0..3 {
            assert!((filled[ch * hw + c] - sky[ch]).abs() < 1e-3, "channel {ch} leaked sign: {}", filled[ch * hw + c]);
        }
        // Unmasked pixels remain bit-identical.
        assert_eq!(filled[0], sky[0]);
    }
}
