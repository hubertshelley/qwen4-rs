//! Deterministic `splitmix64` n-gram hash layout for Qwen4 PLE (Per-Layer Embedding) tables.
//!
//! Matches `ml-explore/mlx-lm` `mlx_lm/models/qwen4_exp/layers.py` bit-for-bit.

const GAMMA: u64 = 0x9E37_79B9_7F4A_7C15;
const M1: u64 = 0xBF58_476D_1CE4_E5B9;
const M2: u64 = 0x94D0_49BB_1331_11EB;
const PRIME_1: u64 = 10_007;

/// Precomputed prime vocabulary sizes, shard offsets, and odd hash multipliers for one PLE layer.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct NgramLayout {
    /// Total n-gram heads: `(ngram_size - 1) * heads_per_ngram`.
    pub ngram_heads: usize,
    /// Per-head prime vocabulary sizes.
    pub head_vocab_sizes: Vec<i64>,
    /// Cumulative row offsets of each head table inside a flat sharded table.
    pub head_offsets: Vec<i64>,
    /// Odd hash multipliers (one per n-gram position `0..ngram_size`), bounded so `token * mult`
    /// fits in signed `i64`.
    pub multipliers: Vec<i64>,
}

impl NgramLayout {
    /// Reconstructs the deterministic PLE n-gram layout from `config.json` parameters.
    #[must_use]
    pub fn build(
        vocab_size: usize,
        ngram_size: usize,
        heads_per_ngram: usize,
        ngram_vocab_size_base: u64,
        seed: u64,
        ple_layer_index: usize,
    ) -> Self {
        let ngram_heads = ngram_size.saturating_sub(1).saturating_mul(heads_per_ngram);
        let mut head_vocab_sizes = Vec::with_capacity(ngram_heads);
        let mut head_offsets = Vec::with_capacity(ngram_heads);
        let mut total: i64 = 0;

        for h in 0..ngram_heads {
            let g = ple_layer_index
                .saturating_mul(ngram_heads)
                .saturating_add(h);
            let size =
                nth_prime_after(ngram_vocab_size_base.saturating_sub(1), g.saturating_add(1));
            let size_i64 = i64::try_from(size).unwrap_or(i64::MAX);
            head_vocab_sizes.push(size_i64);
            head_offsets.push(total);
            total = total.saturating_add(size_i64);
        }

        let layer_seed = seed.wrapping_add(PRIME_1.wrapping_mul(ple_layer_index as u64));
        let multipliers = ngram_multipliers(vocab_size, ngram_size, layer_seed);

        Self {
            ngram_heads,
            head_vocab_sizes,
            head_offsets,
            multipliers,
        }
    }
}

/// Standard `splitmix64` mixing function.
#[must_use]
pub const fn splitmix64(mut v: u64) -> u64 {
    v = v.wrapping_add(GAMMA);
    v = (v ^ (v >> 30)).wrapping_mul(M1);
    v = (v ^ (v >> 27)).wrapping_mul(M2);
    v ^ (v >> 31)
}

/// Computes odd hash multipliers small enough that `token * multiplier` fits in `i64`.
#[must_use]
pub fn ngram_multipliers(vocab_size: usize, ngram_size: usize, seed: u64) -> Vec<i64> {
    let max_i64 = i64::MAX as u64;
    let denom = (vocab_size.max(1) as u64).saturating_mul(2);
    let half = (max_i64 / denom).max(1);

    (0..ngram_size)
        .map(|i| {
            let input = seed.wrapping_add(GAMMA.wrapping_mul(i.saturating_add(1) as u64));
            let val = 2_u64
                .saturating_mul(splitmix64(input) % half)
                .saturating_add(1);
            i64::try_from(val).unwrap_or(1)
        })
        .collect()
}

/// Returns the `count`-th prime strictly greater than `start`.
#[must_use]
pub fn nth_prime_after(start: u64, count: usize) -> u64 {
    let mut p = start;
    for _ in 0..count {
        p = p.saturating_add(1);
        while !is_prime(p) {
            p = p.saturating_add(1);
        }
    }
    p
}

fn is_prime(v: u64) -> bool {
    if v < 2 {
        return false;
    }
    if v == 2 {
        return true;
    }
    if v.is_multiple_of(2) {
        return false;
    }
    let limit = v.isqrt();
    let mut d = 3_u64;
    while d <= limit {
        if v.is_multiple_of(d) {
            return false;
        }
        d = d.saturating_add(2);
    }
    true
}

#[cfg(test)]
mod tests {
    use super::{NgramLayout, nth_prime_after};

    #[test]
    fn test_should_compute_primes_and_ngram_layout_deterministically() {
        assert_eq!(nth_prime_after(1, 1), 2);
        assert_eq!(nth_prime_after(10_000_000 - 1, 1), 10_000_019);

        let layout = NgramLayout::build(248_320, 3, 8, 10_000_000, 1234, 0);
        assert_eq!(layout.ngram_heads, 16);
        assert_eq!(layout.head_vocab_sizes.len(), 16);
        assert_eq!(layout.multipliers.len(), 3);
        assert_eq!(layout.head_vocab_sizes.first().copied(), Some(10_000_019));
        // Every multiplier must be positive and odd.
        assert!(layout.multipliers.iter().all(|&m| m > 0 && m % 2 == 1));
    }
}
