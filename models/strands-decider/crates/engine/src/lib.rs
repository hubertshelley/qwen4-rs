//! Native Metal 4 / CUDA Gemma 4 Strands Decider v2 System-1 structured decision engine
//! (`E2B` / `E4B` / `12B` / `31B`) for `tensa` (`clade:RFC-135`).
#![forbid(unsafe_code)]

pub mod codes;
pub mod config;
pub mod error;
pub mod kernels;
pub mod model;
pub mod params;
pub mod prompt;
pub mod readout;
pub mod request;
pub mod vision;

pub use config::{
    DecisionConfig, Gemma4DeciderTextConfig, Gemma4VisionConfig, LayerAttentionType,
    StrandsDeciderConfig,
};
pub use error::{Result, StrandsDeciderError};
pub use kernels::{Gemma4DeciderKernels, StrandsDeciderBackend};
pub use model::StrandsDeciderModel;
pub use prompt::{RenderedQuestion, RenderedRequest, render_content, render_request};
pub use readout::{code_probabilities, derive_confidence, derive_score_confidence, format_answer};
pub use request::{
    CriteriaValue, DecideRequest, DecideResponse, DecideUsage, DecisionAnswer, NormalisedQuestion,
    OrderedMap, QuestionKind, QuestionSpec,
};
pub use vision::{PreparedImage, decode_and_prepare_image, resized_size, soft_tokens};
