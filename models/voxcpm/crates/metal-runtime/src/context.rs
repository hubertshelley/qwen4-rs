//! Thin model-specific Metal context wrapper reusing [`tensa_metal::model_runtime`]
//! (`clade:RFC-109`).

use std::{ops::Deref, sync::Arc};

pub use tensa_core::PodElement;
use tensa_metal::ModelMetalRuntime;
pub use tensa_metal::{
    AtomicScratchArena as ScratchArena, BufferSlice, ComputePipeline,
    ResidencyBuilder as MetalResidencySet, ScopedBatch as CommandBatch,
    SharedBuffer as MetalBuffer,
};

use crate::{MetalError, VOXCPM_METALLIB};

/// Active embedded AOT Metal shader tier selected at runtime for the host GPU and macOS version.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[non_exhaustive]
pub enum MetalTier {
    /// Metal 4.0 NAX tensor matmul fast path (Apple M5+, macOS 26.0+).
    Metal4Nax,
    /// Metal 3.1 native `bfloat` + `simdgroup_matrix` acceleration (Apple M1–M5, macOS 14.0+).
    Metal3,
    /// Metal 2.4 software BF16 + `simdgroup_matrix` compatibility path (Apple M1–M5, macOS 12.0+).
    Metal2Compat,
}

impl MetalTier {
    /// Human-readable description of the active shader tier.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Metal4Nax => "Metal 4 NAX",
            Self::Metal3 => "Metal 3.1 (simdgroup_matrix + native BF16)",
            Self::Metal2Compat => "Metal 2.4 (macOS 12/13 compat + simdgroup_matrix)",
        }
    }
}

impl From<tensa_core::MetalTier> for MetalTier {
    fn from(tier: tensa_core::MetalTier) -> Self {
        match tier {
            tensa_core::MetalTier::Metal4 => Self::Metal4Nax,
            tensa_core::MetalTier::Metal3 => Self::Metal3,
            tensa_core::MetalTier::Metal2 => Self::Metal2Compat,
        }
    }
}

impl std::fmt::Display for MetalTier {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(self.as_str())
    }
}

/// Shared Metal GPU context paired with VoxCPM2's namespace-isolated AOT shader library.
#[derive(Debug)]
pub struct MetalContext {
    rt: ModelMetalRuntime,
}

impl Deref for MetalContext {
    type Target = ModelMetalRuntime;

    fn deref(&self) -> &Self::Target {
        &self.rt
    }
}

impl MetalContext {
    /// Initializes a standalone default Metal context (honoring `VOXCPM_METAL_TIER`) and loads
    /// VoxCPM2's embedded `.metallib`.
    ///
    /// # Errors
    /// Returns [`MetalError`] if Metal initialization or library loading fails.
    pub fn new() -> Result<Self, MetalError> {
        Ok(Self {
            rt: ModelMetalRuntime::open(&VOXCPM_METALLIB, "", Some("VOXCPM_METAL_TIER"))?,
        })
    }

    /// Initializes a standalone Metal GPU context forcing portable Metal 3.1.
    ///
    /// # Errors
    /// Returns [`MetalError`] if Metal initialization or library loading fails.
    pub fn new_metal3() -> Result<Self, MetalError> {
        Ok(Self {
            rt: ModelMetalRuntime::open_metal3(&VOXCPM_METALLIB, "")?,
        })
    }

    /// Initializes a standalone Metal GPU context forcing Metal 2.4 compatibility.
    ///
    /// # Errors
    /// Returns [`MetalError`] if Metal initialization or library loading fails.
    pub fn new_metal2() -> Result<Self, MetalError> {
        Ok(Self {
            rt: ModelMetalRuntime::open_metal2(&VOXCPM_METALLIB, "")?,
        })
    }

    /// Binds VoxCPM2's shader library onto a shared [`tensa_metal::MetalContext`].
    ///
    /// # Errors
    /// Returns [`MetalError`] if shader library loading fails.
    pub fn from_shared(shared: Arc<tensa_metal::MetalContext>) -> Result<Self, MetalError> {
        Ok(Self {
            rt: ModelMetalRuntime::from_shared(shared, &VOXCPM_METALLIB, "")?,
        })
    }

    /// Active embedded AOT Metal shader tier.
    #[must_use]
    pub fn tier(&self) -> MetalTier {
        MetalTier::from(self.rt.tier())
    }

    /// Creates a new incremental [`MetalResidencySet`] builder.
    ///
    /// # Errors
    /// Never fails locally; wiring errors surface on [`MetalResidencySet::commit`].
    pub fn new_residency_set(
        &self,
        initial_capacity: usize,
    ) -> Result<MetalResidencySet, MetalError> {
        Ok(self.rt.new_residency_set(initial_capacity))
    }

    /// Commits and attaches `residency` to the shared command queue.
    pub fn attach_residency_set(&self, residency: &mut MetalResidencySet) {
        residency.commit();
    }

    /// Detaches and releases `residency` from the shared command queue.
    pub fn detach_residency_set(&self, residency: &mut MetalResidencySet) {
        residency.end_residency();
    }
}
