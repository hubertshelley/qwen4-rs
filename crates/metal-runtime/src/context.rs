//! Native Apple Metal 4 device, command queue, embedded AOT library, and cached compute pipeline
//! manager (`clade:DES-398` Phase M0).

use std::{collections::HashMap, fmt, sync::RwLock};

use dispatch2::DispatchData;
use objc2::{rc::Retained, runtime::ProtocolObject};
use objc2_foundation::NSString;
use objc2_metal::{
    MTLAllocation, MTLCommandQueue, MTLComputePipelineState, MTLCreateSystemDefaultDevice,
    MTLDevice, MTLGPUFamily, MTLLibrary, MTLResidencySet, MTLResidencySetDescriptor,
};

use crate::{
    arena::ScratchArena,
    buffer::{MetalBuffer, StorageMode},
    encoder::CommandBatch,
    error::{MetalError, Result},
};

/// Embedded AOT-compiled Metal 4 shader library (`build.rs` -> `xcrun metal -std=metal4.0`).
const AOT_METALLIB_BYTES: &[u8] =
    include_bytes!(concat!(env!("OUT_DIR"), "/qwen4_metal4.metallib"));

/// Cached compute pipeline handle (thin cloneable wrapper over
/// `Retained<MTLComputePipelineState>`).
pub struct ComputePipeline {
    raw: Retained<ProtocolObject<dyn MTLComputePipelineState>>,
    max_threads_per_tg: usize,
    simd_width: usize,
}

impl fmt::Debug for ComputePipeline {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("ComputePipeline")
            .field("max_threads_per_tg", &self.max_threads_per_tg)
            .field("simd_width", &self.simd_width)
            .finish()
    }
}

// SAFETY: `MTLComputePipelineState` is immutable after creation and safe to share across threads.
#[allow(unsafe_code)]
unsafe impl Send for ComputePipeline {}
#[allow(unsafe_code)]
unsafe impl Sync for ComputePipeline {}

impl ComputePipeline {
    /// Raw Objective-C pipeline state for binding to an `MTLComputeCommandEncoder`.
    #[must_use]
    pub fn raw(&self) -> &ProtocolObject<dyn MTLComputePipelineState> {
        &self.raw
    }

    /// Hardware maximum total threads per threadgroup for this pipeline.
    #[must_use]
    pub const fn max_threads_per_tg(&self) -> usize {
        self.max_threads_per_tg
    }

    /// Hardware SIMD width (32 on Apple Silicon).
    #[must_use]
    pub const fn simd_width(&self) -> usize {
        self.simd_width
    }
}

/// Native Metal 4 GPU residency set keeping model weight buffers permanently resident and wired
/// in the command queue's GPU page tables (eliminating per-command-buffer `IOAccelerator`
/// wire/unwire churn across ~1,000+ model buffers).
pub struct MetalResidencySet {
    raw: Retained<ProtocolObject<dyn MTLResidencySet>>,
    queue: Retained<ProtocolObject<dyn MTLCommandQueue>>,
    allocated_bytes: u64,
    buffer_count: usize,
}

impl fmt::Debug for MetalResidencySet {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("MetalResidencySet")
            .field("buffer_count", &self.buffer_count)
            .field("allocated_mib", &(self.allocated_bytes / (1024 * 1024)))
            .finish()
    }
}

// SAFETY: `MTLResidencySet` and `MTLCommandQueue` are thread-safe Metal runtime objects.
#[allow(unsafe_code)]
unsafe impl Send for MetalResidencySet {}
#[allow(unsafe_code)]
unsafe impl Sync for MetalResidencySet {}

impl Drop for MetalResidencySet {
    fn drop(&mut self) {
        self.queue.removeResidencySet(&self.raw);
        self.raw.endResidency();
    }
}

impl MetalResidencySet {
    /// Total bytes wired by this residency set.
    #[must_use]
    pub const fn allocated_bytes(&self) -> u64 {
        self.allocated_bytes
    }

    /// Number of distinct GPU buffers registered in this residency set.
    #[must_use]
    pub const fn buffer_count(&self) -> usize {
        self.buffer_count
    }
}

/// Detected Apple Silicon GPU hardware capability profile used to tune dispatch occupancy
/// across M1–M5 base/Pro/Max/Ultra dies and report accurate engine telemetry.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct GpuProfile {
    /// Whether the GPU supports Apple10 (M5+) hardware NAX tensor ops (`MTLGPUFamily::Apple10`).
    pub has_nax: bool,
    /// Whether the GPU has native hardware `bfloat16` ALU support (Apple8 / M2+ and newer).
    /// Apple7 (M1 family) emulates `bfloat16` via software bit manipulation.
    pub has_native_bf16: bool,
    /// Whether this is a wide-GPU die (`Max` or `Ultra`, 30–80 GPU cores) that benefits from
    /// narrower `NR=1` QMV tiling on medium-`N` projections to keep all GPU cores saturated.
    pub is_wide_gpu: bool,
    /// Maximum output dimension `N` eligible for `NR=1` (`qmv_narrow`) during `M == 1` decode:
    /// - Base / Pro (10–20 cores): `512` (with `K >= 4096`)
    /// - Max (30–40 cores): `1024`
    /// - Ultra (48–80 cores): `2048`
    pub narrow_qmv_max_n: u32,
}

impl GpuProfile {
    /// Pure capability classifier from Metal GPU family support flags and device brand string.
    #[must_use]
    pub fn from_device_caps(
        device_name: &str,
        supports_apple8: bool,
        supports_apple10: bool,
    ) -> Self {
        let upper = device_name.to_ascii_uppercase();
        let is_ultra = upper.contains("ULTRA");
        let is_max = upper.contains("MAX");
        let is_wide_gpu = is_ultra || is_max;
        let has_nax = supports_apple10 || upper.contains("M5");
        let narrow_qmv_max_n = if is_ultra {
            2048
        } else if is_max {
            1024
        } else {
            512
        };
        Self {
            has_nax,
            has_native_bf16: supports_apple8 || has_nax,
            is_wide_gpu,
            narrow_qmv_max_n,
        }
    }

    /// Probes the live Metal device for Apple GPU family capabilities and die width.
    #[must_use]
    pub fn detect(device: &ProtocolObject<dyn MTLDevice>, device_name: &str) -> Self {
        // Apple GPU family raw enum values: Apple7=1007 (M1), Apple8=1008 (M2),
        // Apple9=1009 (M3/M4), Apple10=1010 (M5 with NAX).
        let supports_apple8 = device.supportsFamily(MTLGPUFamily::Apple8);
        let supports_apple10 = device.supportsFamily(MTLGPUFamily(1010));
        Self::from_device_caps(device_name, supports_apple8, supports_apple10)
    }

    /// Returns `true` if `M == 1` QMV should use `qmv_narrow` (`NR = 1`) instead of `qmv_affine`
    /// (`NR = 4`) for a `[N, K]` weight matrix.
    #[must_use]
    pub const fn should_use_narrow_qmv(self, out_dim: u32, in_dim: u32) -> bool {
        if self.is_wide_gpu {
            out_dim <= self.narrow_qmv_max_n
        } else {
            out_dim <= self.narrow_qmv_max_n && in_dim >= 4096
        }
    }
}

/// Top-level native Metal 4 execution context owning the GPU device, command queue, AOT shader
/// library, and compiled compute pipeline cache.
pub struct MetalContext {
    device: Retained<ProtocolObject<dyn MTLDevice>>,
    queue: Retained<ProtocolObject<dyn MTLCommandQueue>>,
    library: Retained<ProtocolObject<dyn MTLLibrary>>,
    device_name: String,
    gpu_profile: GpuProfile,
    pipelines: RwLock<HashMap<String, Retained<ProtocolObject<dyn MTLComputePipelineState>>>>,
}

impl fmt::Debug for MetalContext {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("MetalContext")
            .field("device_name", &self.device_name)
            .field("aot_metallib_kb", &(AOT_METALLIB_BYTES.len() / 1024))
            .finish()
    }
}

// SAFETY: `MTLDevice`, `MTLCommandQueue`, and `MTLLibrary` are thread-safe Apple Metal objects;
// `pipelines` is synchronized via `RwLock`.
#[allow(unsafe_code)]
unsafe impl Send for MetalContext {}
#[allow(unsafe_code)]
unsafe impl Sync for MetalContext {}

impl MetalContext {
    /// Initializes the system default Apple Silicon Metal device, command queue, and embedded AOT
    /// Metal 4 `.metallib` with zero runtime shader compilation.
    ///
    /// # Errors
    ///
    /// Returns [`MetalError`] if no Metal GPU is present or the embedded library fails to load.
    pub fn new() -> Result<Self> {
        let device = MTLCreateSystemDefaultDevice().ok_or(MetalError::NoDevice)?;
        let device_name = device.name().to_string();
        let gpu_profile = GpuProfile::detect(&device, &device_name);

        let queue = device
            .newCommandQueue()
            .ok_or_else(|| MetalError::CreationFailed("newCommandQueue returned nil".to_owned()))?;

        let data = DispatchData::from_bytes(AOT_METALLIB_BYTES);
        let library =
            device
                .newLibraryWithData_error(&data)
                .map_err(|err| MetalError::Pipeline {
                    name: "qwen4_metal4.metallib".to_owned(),
                    reason: err.localizedDescription().to_string(),
                })?;

        tracing::info!(
            device = %device_name,
            metallib_kb = AOT_METALLIB_BYTES.len() / 1024,
            has_nax = gpu_profile.has_nax,
            has_native_bf16 = gpu_profile.has_native_bf16,
            is_wide_gpu = gpu_profile.is_wide_gpu,
            narrow_qmv_max_n = gpu_profile.narrow_qmv_max_n,
            "initialized native Metal 4 AOT runtime"
        );
        if !gpu_profile.has_native_bf16 {
            tracing::warn!(
                device = %device_name,
                "Apple7 GPU detected (no hardware bfloat16/NAX); enabled wide-GPU NR=1 QMV \
                 occupancy tuning"
            );
        }

        Ok(Self {
            device,
            queue,
            library,
            device_name,
            gpu_profile,
            pipelines: RwLock::new(HashMap::new()),
        })
    }

    /// Host GPU name (e.g. `"Apple M5 Pro"`).
    #[must_use]
    pub fn device_name(&self) -> &str {
        &self.device_name
    }

    /// Detected hardware capability and occupancy tuning profile for this GPU.
    #[must_use]
    pub const fn gpu_profile(&self) -> GpuProfile {
        self.gpu_profile
    }

    /// Raw `MTLDevice` protocol object.
    #[must_use]
    pub fn device(&self) -> &ProtocolObject<dyn MTLDevice> {
        &self.device
    }

    /// Raw `MTLCommandQueue` protocol object.
    #[must_use]
    pub fn queue(&self) -> &ProtocolObject<dyn MTLCommandQueue> {
        &self.queue
    }

    /// Size in bytes of the embedded AOT Metal 4 library.
    #[must_use]
    pub const fn aot_metallib_bytes(&self) -> usize {
        AOT_METALLIB_BYTES.len()
    }

    /// Current GPU memory allocated by this Metal device in bytes
    /// (`MTLDevice::currentAllocatedSize`).
    #[must_use]
    pub fn current_allocated_bytes(&self) -> usize {
        self.device.currentAllocatedSize()
    }

    /// Apple Silicon recommended maximum GPU working-set size in bytes.
    #[must_use]
    pub fn recommended_max_working_set_bytes(&self) -> u64 {
        self.device.recommendedMaxWorkingSetSize()
    }

    /// Allocates a [`MetalBuffer`] on this device.
    ///
    /// # Errors
    ///
    /// Propagates Metal allocation errors.
    pub fn alloc_buffer(&self, len_bytes: usize, mode: StorageMode) -> Result<MetalBuffer> {
        MetalBuffer::alloc(&self.device, len_bytes, mode)
    }

    /// Allocates a [`StorageMode::Shared`] buffer populated from `data`.
    ///
    /// # Errors
    ///
    /// Propagates Metal allocation errors.
    pub fn buffer_from_slice<T: Copy>(&self, data: &[T]) -> Result<MetalBuffer> {
        MetalBuffer::from_slice(&self.device, data)
    }

    /// Allocates a static 256-byte-aligned [`ScratchArena`].
    ///
    /// # Errors
    ///
    /// Propagates Metal allocation errors.
    pub fn alloc_arena(&self, capacity_bytes: usize, mode: StorageMode) -> Result<ScratchArena> {
        ScratchArena::new(&self.device, capacity_bytes, mode)
    }

    /// Opens a single-encoder serial [`CommandBatch`] for recording tightly packed GPU dispatches.
    ///
    /// # Errors
    ///
    /// Returns [`MetalError::CreationFailed`] if Metal cannot create a command buffer or compute
    /// encoder.
    pub fn begin_batch(&self) -> Result<CommandBatch> {
        CommandBatch::new(&self.queue)
    }

    /// Opens a single-encoder `MTLDispatchType::Concurrent` [`CommandBatch`] (`clade:RFC-69`)
    /// with optional `commandBufferWithUnretainedReferences` to overlap independent GPU dispatches
    /// and cut host ARC retain/release overhead.
    ///
    /// # Errors
    ///
    /// Returns [`MetalError::CreationFailed`] if Metal cannot create a command buffer or compute
    /// encoder.
    pub fn begin_concurrent_batch(&self, unretained: bool) -> Result<CommandBatch> {
        CommandBatch::with_options(&self.queue, true, unretained)
    }

    /// Opens a serial [`CommandBatch`] using `commandBufferWithUnretainedReferences`.
    ///
    /// # Errors
    ///
    /// Returns [`MetalError::CreationFailed`] if Metal cannot create a command buffer or compute
    /// encoder.
    pub fn begin_unretained_batch(&self) -> Result<CommandBatch> {
        CommandBatch::with_options(&self.queue, false, true)
    }

    /// Creates a native Metal 4 [`MetalResidencySet`], registers all `buffers`, commits and
    /// requests GPU residency, and attaches the set to this context's command queue.
    ///
    /// # Errors
    ///
    /// Returns [`MetalError::CreationFailed`] if Metal refuses residency-set creation.
    pub fn wire_buffers(&self, buffers: &[&MetalBuffer]) -> Result<MetalResidencySet> {
        let desc = MTLResidencySetDescriptor::new();
        let label = NSString::from_str("qwen4_metal4_weights");
        desc.setLabel(Some(&label));
        // SAFETY: `buffers.len()` is a valid non-negative `NSUInteger` initial capacity hint.
        #[allow(unsafe_code)]
        unsafe {
            desc.setInitialCapacity(buffers.len());
        }
        let set = self
            .device
            .newResidencySetWithDescriptor_error(&desc)
            .map_err(|err| {
                MetalError::CreationFailed(format!(
                    "newResidencySetWithDescriptor failed: {}",
                    err.localizedDescription()
                ))
            })?;
        for buf in buffers {
            let alloc: &ProtocolObject<dyn MTLAllocation> = ProtocolObject::from_ref(buf.raw());
            set.addAllocation(alloc);
        }
        set.commit();
        set.requestResidency();
        self.queue.addResidencySet(&set);
        let allocated_bytes = set.allocatedSize();
        tracing::info!(
            buffers = buffers.len(),
            wired_mib = allocated_bytes / (1024 * 1024),
            "committed native Metal 4 MTLResidencySet to command queue"
        );
        Ok(MetalResidencySet {
            raw: set,
            queue: self.queue.clone(),
            allocated_bytes,
            buffer_count: buffers.len(),
        })
    }

    /// Fetches (or lazily creates and caches) a compiled [`ComputePipeline`] for kernel `fn_name`
    /// from the embedded AOT library.
    ///
    /// # Errors
    ///
    /// Returns [`MetalError::Pipeline`] if `fn_name` is missing or fails pipeline state creation.
    pub fn pipeline(&self, fn_name: &str) -> Result<ComputePipeline> {
        if let Ok(guard) = self.pipelines.read()
            && let Some(cached) = guard.get(fn_name)
        {
            return Ok(ComputePipeline {
                max_threads_per_tg: cached.maxTotalThreadsPerThreadgroup(),
                simd_width: cached.threadExecutionWidth(),
                raw: cached.clone(),
            });
        }

        let ns_name = NSString::from_str(fn_name);
        let function =
            self.library
                .newFunctionWithName(&ns_name)
                .ok_or_else(|| MetalError::Pipeline {
                    name: fn_name.to_owned(),
                    reason: "kernel function not found in AOT metallib".to_owned(),
                })?;

        let state = self
            .device
            .newComputePipelineStateWithFunction_error(&function)
            .map_err(|err| MetalError::Pipeline {
                name: fn_name.to_owned(),
                reason: err.localizedDescription().to_string(),
            })?;

        let p = ComputePipeline {
            max_threads_per_tg: state.maxTotalThreadsPerThreadgroup(),
            simd_width: state.threadExecutionWidth(),
            raw: state.clone(),
        };

        if let Ok(mut guard) = self.pipelines.write() {
            guard.insert(fn_name.to_owned(), state);
        }
        Ok(p)
    }
}

/// Host Apple Silicon hardware & OS summary for `qwen4 doctor` and `/v1/health` (Zero-MLX).
#[derive(Debug, Clone)]
pub struct HostSystemInfo {
    /// Apple Silicon GPU / chip brand reported by Metal (e.g. `"Apple M5 Pro"`).
    pub chip_brand: String,
    /// Total unified memory in bytes (`sysctl -n hw.memsize`).
    pub unified_memory_bytes: u64,
    /// Metal recommended max GPU working set in bytes.
    pub recommended_working_set_bytes: u64,
    /// Embedded AOT Metal 4 shader library size in bytes.
    pub aot_metallib_bytes: usize,
    /// macOS version string (e.g. `"26.3"`), if available.
    pub macos_version: Option<String>,
}

impl HostSystemInfo {
    /// Detects host Apple Silicon hardware and embedded Metal 4 runtime capabilities.
    ///
    /// # Errors
    ///
    /// Returns [`MetalError`] if no Metal GPU is present or the embedded library fails to load.
    #[allow(clippy::disallowed_types)]
    pub fn detect() -> Result<Self> {
        let ctx = MetalContext::new()?;
        let unified_memory_bytes = std::process::Command::new("sysctl")
            .args(["-n", "hw.memsize"])
            .output()
            .ok()
            .and_then(|o| String::from_utf8(o.stdout).ok())
            .and_then(|s| s.trim().parse::<u64>().ok())
            .unwrap_or_else(|| ctx.recommended_max_working_set_bytes());
        let macos_version = std::process::Command::new("sw_vers")
            .arg("-productVersion")
            .output()
            .ok()
            .and_then(|o| String::from_utf8(o.stdout).ok())
            .map(|s| s.trim().to_owned())
            .filter(|s| !s.is_empty());

        Ok(Self {
            chip_brand: ctx.device_name().to_owned(),
            unified_memory_bytes,
            recommended_working_set_bytes: ctx.recommended_max_working_set_bytes(),
            aot_metallib_bytes: ctx.aot_metallib_bytes(),
            macos_version,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::GpuProfile;

    #[test]
    fn test_should_classify_apple_silicon_gpu_profiles_accurately() {
        let m1_ultra = GpuProfile::from_device_caps("Apple M1 Ultra", false, false);
        assert!(!m1_ultra.has_nax);
        assert!(!m1_ultra.has_native_bf16);
        assert!(m1_ultra.is_wide_gpu);
        assert_eq!(m1_ultra.narrow_qmv_max_n, 2048);
        assert!(m1_ultra.should_use_narrow_qmv(2048, 2048));
        assert!(m1_ultra.should_use_narrow_qmv(512, 2048));
        assert!(!m1_ultra.should_use_narrow_qmv(4096, 2048));

        let m2_max = GpuProfile::from_device_caps("Apple M2 Max", true, false);
        assert!(!m2_max.has_nax);
        assert!(m2_max.has_native_bf16);
        assert!(m2_max.is_wide_gpu);
        assert_eq!(m2_max.narrow_qmv_max_n, 1024);
        assert!(m2_max.should_use_narrow_qmv(1024, 2048));
        assert!(!m2_max.should_use_narrow_qmv(2048, 2048));

        let m5_pro = GpuProfile::from_device_caps("Apple M5 Pro", true, true);
        assert!(m5_pro.has_nax);
        assert!(m5_pro.has_native_bf16);
        assert!(!m5_pro.is_wide_gpu);
        assert_eq!(m5_pro.narrow_qmv_max_n, 512);
        assert!(m5_pro.should_use_narrow_qmv(260, 8192));
        assert!(!m5_pro.should_use_narrow_qmv(512, 2048));
        assert!(!m5_pro.should_use_narrow_qmv(2048, 4096));
    }
}
