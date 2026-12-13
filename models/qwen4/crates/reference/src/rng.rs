//! Deterministic seeded Gaussian generator (xoshiro256++ with Box–Muller).
//!
//! Not cryptographic; it only produces reproducible kernel test data.

use crate::bf16;

/// Deterministic pseudo-random generator for reference test data.
#[derive(Debug, Clone)]
pub struct Rng {
    state: [u64; 4],
    spare: Option<f32>,
}

impl Rng {
    /// Creates a generator from a seed (expanded with `SplitMix64`).
    #[must_use]
    pub fn new(seed: u64) -> Self {
        let mut sm = seed;
        let mut next = || {
            sm = sm.wrapping_add(0x9E37_79B9_7F4A_7C15);
            let mut z = sm;
            z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
            z ^ (z >> 31)
        };
        Self {
            state: [next(), next(), next(), next()],
            spare: None,
        }
    }

    /// Next raw 64-bit output (xoshiro256++).
    pub fn next_u64(&mut self) -> u64 {
        let [s0, s1, s2, s3] = self.state;
        let result = s0.wrapping_add(s3).rotate_left(23).wrapping_add(s0);
        let t = s1 << 17;
        let mut s = [s0, s1, s2 ^ s0, s3 ^ s1];
        s[1] ^= s[2];
        s[0] ^= s[3];
        s[2] ^= t;
        s[3] = s[3].rotate_left(45);
        self.state = s;
        result
    }

    /// Uniform sample in the open interval `(0, 1)`.
    pub fn uniform(&mut self) -> f64 {
        // 53 random mantissa bits (exactly representable), offset by half an ulp so 0 is never
        // produced.
        const TWO_POW_53: f64 = 9_007_199_254_740_992.0;
        #[allow(clippy::cast_precision_loss, reason = "value < 2^53 is exact in f64")]
        let u = (self.next_u64() >> 11) as f64;
        (u + 0.5) / TWO_POW_53
    }

    /// One standard-normal sample.
    #[allow(clippy::cast_possible_truncation)]
    pub fn standard_normal(&mut self) -> f32 {
        if let Some(v) = self.spare.take() {
            return v;
        }
        let r = (-2.0 * self.uniform().ln()).sqrt();
        let theta = std::f64::consts::TAU * self.uniform();
        self.spare = Some((r * theta.sin()) as f32);
        (r * theta.cos()) as f32
    }

    /// `len` samples from `N(0, std²)`, each rounded to a bf16-representable value so the
    /// f32 reference and the bf16 GPU upload see identical inputs.
    ///
    /// ```
    /// let v = qwen4_rs_reference::Rng::new(1).normal(8, 0.5);
    /// assert_eq!(v.len(), 8);
    /// ```
    pub fn normal(&mut self, len: usize, std: f32) -> Vec<f32> {
        (0..len)
            .map(|_| bf16::round(self.standard_normal() * std))
            .collect()
    }
}

#[cfg(test)]
mod tests {
    use super::Rng;

    #[test]
    fn test_should_be_deterministic_per_seed() {
        assert_eq!(Rng::new(3).normal(16, 1.0), Rng::new(3).normal(16, 1.0));
        assert_ne!(Rng::new(3).normal(16, 1.0), Rng::new(4).normal(16, 1.0));
    }

    #[test]
    fn test_should_produce_roughly_standard_moments() {
        let v = Rng::new(11).normal(200_000, 2.0);
        #[allow(clippy::cast_precision_loss)]
        let n = v.len() as f64;
        let mean = v.iter().map(|&x| f64::from(x)).sum::<f64>() / n;
        let var = v
            .iter()
            .map(|&x| (f64::from(x) - mean).powi(2))
            .sum::<f64>()
            / n;
        assert!(mean.abs() < 0.02, "mean={mean}");
        assert!((var.sqrt() - 2.0).abs() < 0.02, "std={}", var.sqrt());
    }
}
