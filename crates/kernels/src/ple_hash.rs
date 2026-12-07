//! GPU-resident PLE n-gram hash kernel eliminating CPU syncs during autoregressive decoding.

use std::cell::RefCell;

use mlx_rs::{
    Array, Dtype,
    fast::{
        MetalKernel, MetalKernelApplyOptions, MetalKernelOptions, MetalKernelOutput, TemplateArg,
    },
};

use crate::error::{KernelError, Result};

const PLE_HASH_SRC: &str = include_str!("../metal/ple_ngram_hash.metal");

thread_local! {
    static PLE_HASH_KERNEL: RefCell<Option<MetalKernel>> = const { RefCell::new(None) };
}

fn with_ple_hash_kernel<R>(f: impl FnOnce(&MetalKernel) -> Result<R>) -> Result<R> {
    PLE_HASH_KERNEL.with(|cell| {
        let mut guard = cell.borrow_mut();
        if guard.is_none() {
            let kernel = MetalKernel::new(
                "ple_ngram_hash",
                &["history", "mults", "sizes", "eos", "S"],
                &["rows"],
                PLE_HASH_SRC,
                MetalKernelOptions {
                    header: String::new(),
                    ensure_row_contiguous: true,
                    atomic_outputs: false,
                },
            )?;
            *guard = Some(kernel);
        }
        let Some(ref kernel) = *guard else {
            return Err(KernelError::InvalidArgs {
                kernel: "ple_ngram_hash",
                reason: "kernel cache unexpectedly empty".to_owned(),
            });
        };
        f(kernel)
    })
}

/// Computes per-head PLE n-gram table row indices `[ngram_heads, B, S]` (`Int32`) directly on GPU.
///
/// Expected shapes:
/// - `history`: `[B, (ngram_size - 1) + S]` (`Int32`, `B >= 1`)
/// - `mults`: `[ngram_size]` (`Int64`)
/// - `sizes`: `[ngram_heads]` (`Int64`), where `ngram_heads = (ngram_size - 1) * heads_per_ngram`
///
/// # Errors
///
/// Returns [`KernelError::InvalidArgs`] on precondition mismatch or [`KernelError::Mlx`] on
/// GPU execution failure.
pub fn ple_ngram_hash(
    history: &Array,
    mults: &Array,
    sizes: &Array,
    eos_token_id: i64,
    ngram_size: i32,
    heads_per_ngram: i32,
) -> Result<Array> {
    const NAME: &str = "ple_ngram_hash";

    let hist_shape = history.shape();
    let batch = *hist_shape.first().unwrap_or(&0);
    if hist_shape.len() != 2 || batch <= 0 {
        return Err(KernelError::InvalidArgs {
            kernel: NAME,
            reason: format!("expected history shape [B, prev+S] with B>=1, got {hist_shape:?}"),
        });
    }
    let total_len = *hist_shape.get(1).unwrap_or(&0);
    let prev = ngram_size - 1;
    let seq_len = total_len - prev;
    let ngram_heads = prev * heads_per_ngram;
    if ngram_size < 2 || heads_per_ngram <= 0 || seq_len <= 0 {
        return Err(KernelError::InvalidArgs {
            kernel: NAME,
            reason: format!(
                "invalid dims: ngram_size={ngram_size}, heads_per_ngram={heads_per_ngram}, \
                 seq_len={seq_len}"
            ),
        });
    }
    if mults.shape() != [ngram_size] || sizes.shape() != [ngram_heads] {
        return Err(KernelError::InvalidArgs {
            kernel: NAME,
            reason: format!(
                "expected mults=[{ngram_size}] sizes=[{ngram_heads}], got mults={:?} sizes={:?}",
                mults.shape(),
                sizes.shape()
            ),
        });
    }

    let hist_i32 = history.as_dtype(Dtype::Int32)?;
    let mults_i64 = mults.as_dtype(Dtype::Int64)?;
    let sizes_i64 = sizes.as_dtype(Dtype::Int64)?;
    let eos_arr = Array::from_slice(&[eos_token_id], &[]);
    let s_arr = Array::from_int(seq_len);

    let tg_x = seq_len.min(64);
    let outputs = [MetalKernelOutput {
        shape: vec![ngram_heads, batch, seq_len],
        dtype: Dtype::Int32,
    }];
    let options = MetalKernelApplyOptions {
        template_args: vec![
            ("NGRAM_SIZE".to_owned(), TemplateArg::Int(ngram_size)),
            (
                "HEADS_PER_NGRAM".to_owned(),
                TemplateArg::Int(heads_per_ngram),
            ),
            ("NGRAM_HEADS".to_owned(), TemplateArg::Int(ngram_heads)),
        ],
        init_value: None,
        verbose: false,
    };

    with_ple_hash_kernel(|kernel| {
        let inputs = [&hist_i32, &mults_i64, &sizes_i64, &eos_arr, &s_arr];
        // SAFETY:
        // - All inputs are row-contiguous (`ensure_row_contiguous: true`) with validated shapes:
        //   `history` `[B, prev + S]`, `mults` `[NGRAM_SIZE]`, `sizes` `[NGRAM_HEADS]`.
        // - Each thread `(pos, bi)` with `pos < S, bi < B` writes disjoint output elements `rows[(h
        //   * B + bi) * S + pos]` matching output shape `[NGRAM_HEADS, B, S]` (`Int32`).
        #[allow(unsafe_code)]
        let mut results = unsafe {
            kernel.apply(
                &inputs,
                &outputs,
                (seq_len, batch, 1),
                (tg_x, 1, 1),
                options,
            )?
        };
        results.pop().ok_or_else(|| KernelError::InvalidArgs {
            kernel: NAME,
            reason: "kernel did not return rows output".to_owned(),
        })
    })
}

#[cfg(test)]
mod tests {
    use anyhow::Result;
    use mlx_rs::{Array, transforms};

    use super::ple_ngram_hash;

    #[test]
    fn test_should_match_cpu_splitmix_ngram_hashes() -> Result<()> {
        let eos: i64 = 248_044;
        let mults_host: [i64; 3] = [123_456_789_011, 987_654_321_013, 555_555_555_017];
        let sizes_host: [i64; 4] = [10_000_019, 10_000_079, 10_000_103, 10_000_121];
        // history = [eos, eos, 7734, 264, 61446]
        let hist_host: [i32; 5] = [248_044, 248_044, 7734, 264, 61446];

        let history = Array::from_slice(&hist_host, &[1, 5]);
        let mults = Array::from_slice(&mults_host, &[3]);
        let sizes = Array::from_slice(&sizes_host, &[4]);

        let rows = ple_ngram_hash(&history, &mults, &sizes, eos, 3, 2)?;
        transforms::eval([&rows])?;
        assert_eq!(rows.shape(), &[4, 1, 3]);
        let gpu_vals = rows.as_slice::<i32>();

        // Independent CPU reference
        for pos in 0..3_usize {
            let t0 = i64::from(hist_host[2 + pos]);
            let t1 = i64::from(hist_host[1 + pos]);
            let t2 = if t1 == eos {
                eos
            } else {
                i64::from(hist_host[pos])
            };
            let h2 = (t0 * mults_host[0]) ^ (t1 * mults_host[1]);
            let h3 = h2 ^ (t2 * mults_host[2]);
            assert_eq!(gpu_vals[pos], i32::try_from(h2.rem_euclid(sizes_host[0]))?);
            assert_eq!(
                gpu_vals[3 + pos],
                i32::try_from(h2.rem_euclid(sizes_host[1]))?
            );
            assert_eq!(
                gpu_vals[6 + pos],
                i32::try_from(h3.rem_euclid(sizes_host[2]))?
            );
            assert_eq!(
                gpu_vals[9 + pos],
                i32::try_from(h3.rem_euclid(sizes_host[3]))?
            );
        }

        // Batched B=2 parity test (`clade:REV-57` P5)
        let hist2_host: [i32; 10] = [248_044, 248_044, 7734, 264, 61446, 11, 22, 33, 44, 55];
        let history2 = Array::from_slice(&hist2_host, &[2, 5]);
        let rows2 = ple_ngram_hash(&history2, &mults, &sizes, eos, 3, 2)?;
        transforms::eval([&rows2])?;
        assert_eq!(rows2.shape(), &[4, 2, 3]);
        let vals2 = rows2.as_slice::<i32>();
        // Batch row 0 must match the B=1 output identically across all 4 heads.
        for h in 0..4_usize {
            for pos in 0..3_usize {
                assert_eq!(vals2[(h * 2) * 3 + pos], gpu_vals[h * 3 + pos]);
            }
        }
        Ok(())
    }
}
