//! `FlowMatchEulerDiscreteScheduler` and deterministic Gaussian noise sampling for FLUX.2-klein.

/// Empirical time-shift parameter `mu` from `Flux2KleinInpaintPipeline::compute_empirical_mu`.
pub fn compute_empirical_mu(image_seq_len: usize, num_steps: usize) -> f64 {
    let seq = image_seq_len as f64;
    let steps = num_steps as f64;
    let (a1, b1) = (8.738_095_24e-5_f64, 1.898_333_33_f64);
    let (a2, b2) = (0.000_169_27_f64, 0.456_666_66_f64);
    if image_seq_len > 4300 {
        return a2 * seq + b2;
    }
    let m_200 = a2 * seq + b2;
    let m_10 = a1 * seq + b1;
    let a = (m_200 - m_10) / 190.0;
    let b = m_200 - 200.0 * a;
    a * steps + b
}

/// Exponential time-shift: `exp(mu) / (exp(mu) + (1/t - 1))`.
fn time_shift_exponential(mu: f64, t: f64) -> f64 {
    if t >= 1.0 {
        return 1.0;
    }
    if t <= 0.0 {
        return 0.0;
    }
    let e = mu.exp();
    e / (e + (1.0 / t - 1.0))
}

/// Compute `num_steps + 1` Euler flow-matching sigmas (ending with `0.0`) for `image_seq_len`.
pub fn flow_match_sigmas(image_seq_len: usize, num_steps: usize) -> Vec<f32> {
    let steps = num_steps.max(1);
    let mu = compute_empirical_mu(image_seq_len, steps);
    let mut sigmas = Vec::with_capacity(steps + 1);
    for i in 0..steps {
        let t = if steps == 1 { 1.0 } else { 1.0 - (i as f64) * (1.0 - 1.0 / steps as f64) / (steps - 1) as f64 };
        sigmas.push(time_shift_exponential(mu, t) as f32);
    }
    sigmas.push(0.0);
    sigmas
}

/// Deterministic standard normal (`N(0, 1)`) vector of length `len` using SplitMix64 + Box-Muller.
pub fn seeded_randn(seed: u64, len: usize) -> Vec<f32> {
    let mut state = seed.wrapping_add(0x9e37_79b9_7f4a_7c15);
    let mut next_u64 = || -> u64 {
        state = state.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = state;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^ (z >> 31)
    };
    let mut next_u01 = || -> f64 {
        // Uniform in (0, 1] using top 53 bits so ln(u1) never sees 0.
        let v = (next_u64() >> 11) as f64 * (1.0 / ((1u64 << 53) as f64));
        v.max(1e-15)
    };
    let mut out = Vec::with_capacity(len);
    let tau = std::f64::consts::TAU;
    while out.len() < len {
        let u1 = next_u01();
        let u2 = next_u01();
        let r = (-2.0 * u1.ln()).sqrt();
        let theta = tau * u2;
        out.push((r * theta.cos()) as f32);
        if out.len() < len {
            out.push((r * theta.sin()) as f32);
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::{compute_empirical_mu, flow_match_sigmas, seeded_randn};

    #[test]
    fn four_step_768_sigmas_match_diffusers() {
        let mu = compute_empirical_mu(48 * 48, 4);
        assert!((mu - 2.139_227_285_5).abs() < 1e-6, "mu={mu}");
        let s = flow_match_sigmas(48 * 48, 4);
        assert_eq!(s.len(), 5);
        let expected = [1.0f32, 0.962_233_7, 0.894_657_8, 0.738_968_7, 0.0];
        for (a, b) in s.iter().zip(expected) {
            assert!((a - b).abs() < 1e-5, "got {s:?}, expected {expected:?}");
        }
    }

    #[test]
    fn seeded_randn_has_zero_mean_unit_variance_and_is_repeatable() {
        let a = seeded_randn(42, 4096);
        let b = seeded_randn(42, 4096);
        assert_eq!(a, b);
        let mean: f64 = a.iter().map(|&v| f64::from(v)).sum::<f64>() / a.len() as f64;
        let var: f64 = a.iter().map(|&v| (f64::from(v) - mean).powi(2)).sum::<f64>() / a.len() as f64;
        assert!(mean.abs() < 0.08, "mean={mean}");
        assert!((var - 1.0).abs() < 0.12, "var={var}");
    }
}
