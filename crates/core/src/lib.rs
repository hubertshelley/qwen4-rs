//! Core library for qwen4-rs.

/// Crate version, taken from `Cargo.toml` at compile time.
///
/// # Examples
///
/// ```
/// assert!(!qwen4_rs_core::VERSION.is_empty());
/// ```
pub const VERSION: &str = env!("CARGO_PKG_VERSION");

#[cfg(test)]
mod tests {
    use super::VERSION;

    #[test]
    fn test_should_expose_package_version() {
        assert_eq!(VERSION, env!("CARGO_PKG_VERSION"));
    }
}
