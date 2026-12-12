//! Error type for the CPU reference oracle.

use thiserror::Error;

/// Result alias for reference computations.
pub type Result<T> = std::result::Result<T, ReferenceError>;

/// Errors raised when reference inputs have inconsistent shapes or unsupported parameters.
#[derive(Debug, Error, PartialEq, Eq)]
#[non_exhaustive]
pub enum ReferenceError {
    /// A buffer length does not match the declared shape.
    #[error("{what}: expected {expected} elements, got {actual}")]
    ShapeMismatch {
        /// Which operand is malformed.
        what: &'static str,
        /// Element count implied by the shape.
        expected: usize,
        /// Element count actually supplied.
        actual: usize,
    },
    /// Quantization parameters outside the supported MLX affine set.
    #[error("unsupported affine quantization: {reason}")]
    UnsupportedQuant {
        /// Human-readable explanation.
        reason: String,
    },
    /// An index or count is out of range for the operand.
    #[error("{what}: {value} out of range (limit {limit})")]
    OutOfRange {
        /// Which parameter is out of range.
        what: &'static str,
        /// Supplied value.
        value: usize,
        /// Exclusive upper bound.
        limit: usize,
    },
}

/// Checks that `actual == expected`, naming the operand on failure.
pub(crate) fn check_len(what: &'static str, expected: usize, actual: usize) -> Result<()> {
    if expected == actual {
        Ok(())
    } else {
        Err(ReferenceError::ShapeMismatch {
            what,
            expected,
            actual,
        })
    }
}
