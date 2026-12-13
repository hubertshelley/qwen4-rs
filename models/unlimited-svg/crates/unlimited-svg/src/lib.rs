//! Zero-MLX Native Apple Metal 4 image-to-SVG inference engine for `baidu/Unlimited-SVG`
//! (`clade:DES-401`).
//!
//! # Quick Start
//!
//! ```no_run
//! use std::path::Path;
//! use unlimited_svg::{EngineConfig, SvgEngine, TraceOptions};
//!
//! # fn main() -> unlimited_svg::Result<()> {
//! let mut engine = SvgEngine::from_local(EngineConfig::default())?;
//! let result = engine.trace_file(Path::new("logo.png"), &TraceOptions::default())?;
//! if let Some(svg) = result.svg {
//!     std::fs::write("logo.svg", svg)?;
//! }
//! # Ok(())
//! # }
//! ```

pub mod bicubic;
pub mod engine;
pub mod error;
pub mod hub;
pub mod llm;
pub mod vision;

pub use engine::{EngineConfig, EngineDiagnostics, SvgEngine};
pub use error::{EngineError, Result};
pub use unlimited_svg_core::{
    CANVAS_SIZE, DEFAULT_MODEL_REPO, Precision, PreprocessedImage, StreamEvent, SvgStats,
    TraceMetrics, TraceOptions, TraceResult, extract_and_validate_svg, extract_svg,
    preprocess_bytes, preprocess_file, validate_and_analyze_svg,
};
