//! Managed Metal GPU buffers (`StorageModeShared` / `StorageModePrivate`)
//! and lightweight zero-allocation [`BufferView`] slices (`clade:DES-398` Phase M0).

use std::{fmt, marker::PhantomData};

use objc2::{rc::Retained, runtime::ProtocolObject};
use objc2_metal::{MTLBuffer, MTLDevice, MTLResourceOptions};

use crate::error::{MetalError, Result};

/// Storage placement for a [`MetalBuffer`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum StorageMode {
    /// Unified CPU+GPU shared memory (zero-copy host read/write on Apple Silicon).
    Shared,
    /// GPU-private memory (highest hardware compression & bandwidth for scratchpad / KV cache).
    Private,
    /// GPU-private memory with `MTLResourceHazardTrackingModeUntracked` (`clade:RFC-69`):
    /// disables Metal's coarse whole-buffer hazard tracking on [`crate::ScratchArena`] so
    /// independent dispatches writing disjoint arena slots overlap cleanly inside a
    /// `MTLDispatchType::Concurrent` encoder with explicit `memoryBarrierWithScope(Buffers)`.
    PrivateUntracked,
}

impl StorageMode {
    const fn to_mtl_options(self) -> MTLResourceOptions {
        match self {
            Self::Shared => MTLResourceOptions::StorageModeShared,
            Self::Private => MTLResourceOptions::StorageModePrivate,
            Self::PrivateUntracked => MTLResourceOptions::StorageModePrivate
                .union(MTLResourceOptions::HazardTrackingModeUntracked),
        }
    }
}

/// Owned Metal GPU memory buffer.
pub struct MetalBuffer {
    raw: Retained<ProtocolObject<dyn MTLBuffer>>,
    base_offset: usize,
    len_bytes: usize,
    mode: StorageMode,
}

impl fmt::Debug for MetalBuffer {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("MetalBuffer")
            .field("base_offset", &self.base_offset)
            .field("len_bytes", &self.len_bytes)
            .field("mode", &self.mode)
            .finish()
    }
}

// SAFETY: `MTLBuffer` on Apple Silicon is thread-safe for concurrent GPU reads; mutable host
// slices require `&mut self` (or exclusive synchronization via GPU completion barriers).
#[allow(unsafe_code)]
unsafe impl Send for MetalBuffer {}
#[allow(unsafe_code)]
unsafe impl Sync for MetalBuffer {}

impl MetalBuffer {
    /// Allocates an uninitialized (or zeroed by Metal) GPU buffer of `len_bytes`.
    ///
    /// # Errors
    ///
    /// Returns [`MetalError::Allocation`] if Metal refuses the allocation.
    pub fn alloc(
        device: &ProtocolObject<dyn MTLDevice>,
        len_bytes: usize,
        mode: StorageMode,
    ) -> Result<Self> {
        let alloc_len = len_bytes.max(16);
        let raw = device
            .newBufferWithLength_options(alloc_len, mode.to_mtl_options())
            .ok_or_else(|| {
                MetalError::Allocation(format!("failed to allocate {alloc_len} bytes ({mode:?})"))
            })?;
        Ok(Self {
            raw,
            base_offset: 0,
            len_bytes,
            mode,
        })
    }

    /// Allocates a [`StorageMode::Shared`] GPU buffer initialized from a host typed slice.
    ///
    /// # Errors
    ///
    /// Returns [`MetalError::Allocation`] if Metal refuses the allocation.
    pub fn from_slice<T: Copy>(device: &ProtocolObject<dyn MTLDevice>, data: &[T]) -> Result<Self> {
        let len_bytes = std::mem::size_of_val(data);
        let mut buf = Self::alloc(device, len_bytes, StorageMode::Shared)?;
        if len_bytes > 0 {
            let dst = buf.as_mut_bytes()?;
            // SAFETY: `T: Copy` has valid initialized bytes for `len_bytes`; `dst` is a distinct
            // newly-allocated shared Metal buffer of size >= `len_bytes`.
            #[allow(unsafe_code)]
            unsafe {
                std::ptr::copy_nonoverlapping(
                    data.as_ptr().cast::<u8>(),
                    dst.as_mut_ptr(),
                    len_bytes,
                );
            }
        }
        Ok(buf)
    }

    /// Returns a zero-copy owned [`MetalBuffer`] sharing the same underlying `MTLBuffer` at
    /// `rel_offset..rel_offset + len_bytes` (only an ARC retain bump, zero memory copied).
    ///
    /// # Errors
    ///
    /// Returns [`MetalError::InvalidArgs`] if the range exceeds `self.len_bytes`.
    pub fn slice_owned(&self, rel_offset: usize, len_bytes: usize) -> Result<Self> {
        if rel_offset
            .checked_add(len_bytes)
            .is_none_or(|end| end > self.len_bytes)
        {
            return Err(MetalError::InvalidArgs {
                kernel: "MetalBuffer::slice_owned",
                reason: format!(
                    "slice [{rel_offset}..+{len_bytes}] out of bounds for buffer of {} bytes",
                    self.len_bytes
                ),
            });
        }
        let base_offset =
            self.base_offset
                .checked_add(rel_offset)
                .ok_or_else(|| MetalError::InvalidArgs {
                    kernel: "MetalBuffer::slice_owned",
                    reason: format!("base_offset overflow: {} + {rel_offset}", self.base_offset),
                })?;
        Ok(Self {
            raw: self.raw.clone(),
            base_offset,
            len_bytes,
            mode: self.mode,
        })
    }

    /// Base byte offset inside the underlying `MTLBuffer`.
    #[must_use]
    pub const fn base_offset(&self) -> usize {
        self.base_offset
    }

    /// Total logical length in bytes.
    #[must_use]
    pub const fn len_bytes(&self) -> usize {
        self.len_bytes
    }

    /// Storage mode (`Shared` or `Private`).
    #[must_use]
    pub const fn mode(&self) -> StorageMode {
        self.mode
    }

    /// Raw Objective-C `MTLBuffer` protocol reference for encoder binding.
    #[must_use]
    pub fn raw(&self) -> &ProtocolObject<dyn MTLBuffer> {
        &self.raw
    }

    /// Returns a zero-offset [`BufferView`] covering the entire buffer.
    #[must_use]
    pub fn view(&self) -> BufferView<'_> {
        BufferView {
            raw: &self.raw,
            offset: self.base_offset,
            len_bytes: self.len_bytes,
            _marker: PhantomData,
        }
    }

    /// Returns a validated sub-range [`BufferView`] at `offset..offset + len_bytes`.
    ///
    /// # Errors
    ///
    /// Returns [`MetalError::InvalidArgs`] if the slice exceeds buffer bounds.
    pub fn slice(&self, offset: usize, len_bytes: usize) -> Result<BufferView<'_>> {
        if offset
            .checked_add(len_bytes)
            .is_none_or(|end| end > self.len_bytes)
        {
            return Err(MetalError::InvalidArgs {
                kernel: "MetalBuffer::slice",
                reason: format!(
                    "slice [{offset}..+{len_bytes}] out of bounds for buffer of {} bytes",
                    self.len_bytes
                ),
            });
        }
        let view_offset =
            self.base_offset
                .checked_add(offset)
                .ok_or_else(|| MetalError::InvalidArgs {
                    kernel: "MetalBuffer::slice",
                    reason: format!("base_offset overflow: {} + {offset}", self.base_offset),
                })?;
        Ok(BufferView {
            raw: &self.raw,
            offset: view_offset,
            len_bytes,
            _marker: PhantomData,
        })
    }

    /// Immutable byte view into a [`StorageMode::Shared`] buffer (caller must ensure prior GPU
    /// writes have completed).
    ///
    /// # Errors
    ///
    /// Returns [`MetalError::InvalidArgs`] if the buffer is [`StorageMode::Private`].
    pub fn as_bytes(&self) -> Result<&[u8]> {
        if self.mode != StorageMode::Shared {
            return Err(MetalError::InvalidArgs {
                kernel: "MetalBuffer::as_bytes",
                reason: "cannot read host bytes from StorageMode::Private buffer".to_owned(),
            });
        }
        if self.len_bytes == 0 {
            return Ok(&[]);
        }
        // SAFETY: `self.mode == Shared`, `self.base_offset + self.len_bytes` is bounds-checked at
        // construction time against the backing `MTLBuffer`.
        #[allow(unsafe_code)]
        let ptr = unsafe {
            self.raw
                .contents()
                .as_ptr()
                .cast::<u8>()
                .add(self.base_offset)
        };
        #[allow(unsafe_code)]
        Ok(unsafe { std::slice::from_raw_parts(ptr, self.len_bytes) })
    }

    /// Mutable byte view into a [`StorageMode::Shared`] buffer.
    ///
    /// # Errors
    ///
    /// Returns [`MetalError::InvalidArgs`] if the buffer is private.
    pub fn as_mut_bytes(&mut self) -> Result<&mut [u8]> {
        if self.mode != StorageMode::Shared {
            return Err(MetalError::InvalidArgs {
                kernel: "MetalBuffer::as_mut_bytes",
                reason: "mutable host access requires owned StorageMode::Shared buffer".to_owned(),
            });
        }
        if self.len_bytes == 0 {
            return Ok(&mut []);
        }
        // SAFETY: `&mut self` guarantees exclusive access; `base_offset + len_bytes` is
        // bounds-checked.
        #[allow(unsafe_code)]
        let ptr = unsafe {
            self.raw
                .contents()
                .as_ptr()
                .cast::<u8>()
                .add(self.base_offset)
        };
        #[allow(unsafe_code)]
        Ok(unsafe { std::slice::from_raw_parts_mut(ptr, self.len_bytes) })
    }

    /// Copies the contents of a [`StorageMode::Shared`] buffer into a host `Vec<T>`.
    ///
    /// # Errors
    ///
    /// Returns [`MetalError::InvalidArgs`] if the buffer is private or not sized to a multiple of
    /// `size_of::<T>()`.
    pub fn to_vec<T: Copy + Default>(&self) -> Result<Vec<T>> {
        let bytes = self.as_bytes()?;
        let elem_sz = std::mem::size_of::<T>();
        if elem_sz == 0 || !bytes.len().is_multiple_of(elem_sz) {
            return Err(MetalError::InvalidArgs {
                kernel: "MetalBuffer::to_vec",
                reason: format!(
                    "buffer byte len {} is not a multiple of elem size {elem_sz}",
                    bytes.len()
                ),
            });
        }
        let count = bytes.len() / elem_sz;
        let mut out = vec![T::default(); count];
        if !bytes.is_empty() {
            // SAFETY: `T: Copy`, `out` has `count * elem_sz == bytes.len()` bytes.
            #[allow(unsafe_code)]
            unsafe {
                std::ptr::copy_nonoverlapping(
                    bytes.as_ptr(),
                    out.as_mut_ptr().cast::<u8>(),
                    bytes.len(),
                );
            }
        }
        Ok(out)
    }

    /// Writes `data` directly into the prefix of this [`StorageMode::Shared`] buffer with zero
    /// Metal allocations (caller must ensure no in-flight GPU work is reading this buffer).
    ///
    /// # Errors
    ///
    /// Returns [`MetalError::InvalidArgs`] if the buffer is private or smaller than `data`.
    pub fn write_slice<T: Copy>(&mut self, data: &[T]) -> Result<()> {
        let len_bytes = std::mem::size_of_val(data);
        let dst = self.as_mut_bytes()?;
        if len_bytes > dst.len() {
            return Err(MetalError::InvalidArgs {
                kernel: "MetalBuffer::write_slice",
                reason: format!(
                    "write of {len_bytes} bytes exceeds buffer capacity {} bytes",
                    dst.len()
                ),
            });
        }
        if len_bytes > 0 {
            // SAFETY: `T: Copy`, `len_bytes <= dst.len()`, non-overlapping host slice & GPU buf.
            #[allow(unsafe_code)]
            unsafe {
                std::ptr::copy_nonoverlapping(
                    data.as_ptr().cast::<u8>(),
                    dst.as_mut_ptr(),
                    len_bytes,
                );
            }
        }
        Ok(())
    }

    /// Reads a single `T` element at `index` from a [`StorageMode::Shared`] buffer with zero
    /// heap allocation.
    ///
    /// # Errors
    ///
    /// Returns [`MetalError::InvalidArgs`] if the buffer is private or `index` is out of bounds.
    pub fn read_scalar<T: Copy + Default>(&self, index: usize) -> Result<T> {
        let bytes = self.as_bytes()?;
        let elem_sz = std::mem::size_of::<T>();
        let byte_off = index
            .checked_mul(elem_sz)
            .ok_or_else(|| MetalError::InvalidArgs {
                kernel: "MetalBuffer::read_scalar",
                reason: format!("index overflow: {index}"),
            })?;
        let end = byte_off
            .checked_add(elem_sz)
            .ok_or_else(|| MetalError::InvalidArgs {
                kernel: "MetalBuffer::read_scalar",
                reason: format!("byte range overflow at {byte_off}"),
            })?;
        if end > bytes.len() {
            return Err(MetalError::InvalidArgs {
                kernel: "MetalBuffer::read_scalar",
                reason: format!(
                    "element {index} ({byte_off}..{end}) out of bounds for {} bytes",
                    bytes.len()
                ),
            });
        }
        let mut out = T::default();
        if elem_sz > 0 {
            // SAFETY: `T: Copy`, `[byte_off..end]` is within `bytes`.
            #[allow(unsafe_code)]
            unsafe {
                std::ptr::copy_nonoverlapping(
                    bytes.as_ptr().add(byte_off),
                    std::ptr::addr_of_mut!(out).cast::<u8>(),
                    elem_sz,
                );
            }
        }
        Ok(out)
    }

    /// Copies the first `dst.len()` elements from a [`StorageMode::Shared`] buffer into `dst`
    /// with zero heap allocation.
    ///
    /// # Errors
    ///
    /// Returns [`MetalError::InvalidArgs`] if the buffer is private or smaller than `dst`.
    pub fn read_into<T: Copy>(&self, dst: &mut [T]) -> Result<()> {
        let len_bytes = std::mem::size_of_val(dst);
        let src = self.as_bytes()?;
        if len_bytes > src.len() {
            return Err(MetalError::InvalidArgs {
                kernel: "MetalBuffer::read_into",
                reason: format!(
                    "read of {len_bytes} bytes exceeds buffer capacity {} bytes",
                    src.len()
                ),
            });
        }
        if len_bytes > 0 {
            // SAFETY: `T: Copy`, `len_bytes <= src.len()`, non-overlapping.
            #[allow(unsafe_code)]
            unsafe {
                std::ptr::copy_nonoverlapping(
                    src.as_ptr(),
                    dst.as_mut_ptr().cast::<u8>(),
                    len_bytes,
                );
            }
        }
        Ok(())
    }
}

/// Borrowed GPU buffer slice (`MTLBuffer` + byte offset + byte length) used to bind static
/// [`crate::ScratchArena`] slots and weight views with zero heap allocations.
#[derive(Clone, Copy)]
pub struct BufferView<'a> {
    raw: &'a ProtocolObject<dyn MTLBuffer>,
    offset: usize,
    len_bytes: usize,
    _marker: PhantomData<&'a ()>,
}

impl fmt::Debug for BufferView<'_> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("BufferView")
            .field("offset", &self.offset)
            .field("len_bytes", &self.len_bytes)
            .finish()
    }
}

impl<'a> BufferView<'a> {
    /// Raw Objective-C `MTLBuffer` reference.
    #[must_use]
    pub const fn raw(&self) -> &'a ProtocolObject<dyn MTLBuffer> {
        self.raw
    }

    /// Byte offset inside the backing `MTLBuffer`.
    #[must_use]
    pub const fn offset(&self) -> usize {
        self.offset
    }

    /// Byte length of this view.
    #[must_use]
    pub const fn len_bytes(&self) -> usize {
        self.len_bytes
    }

    /// Sub-slices this view at `rel_offset..rel_offset + len_bytes`.
    ///
    /// # Errors
    ///
    /// Returns [`MetalError::InvalidArgs`] if the sub-slice exceeds `self.len_bytes`.
    pub fn subslice(&self, rel_offset: usize, len_bytes: usize) -> Result<Self> {
        if rel_offset
            .checked_add(len_bytes)
            .is_none_or(|end| end > self.len_bytes)
        {
            return Err(MetalError::InvalidArgs {
                kernel: "BufferView::subslice",
                reason: format!(
                    "subslice [{rel_offset}..+{len_bytes}] exceeds view of {} bytes",
                    self.len_bytes
                ),
            });
        }
        let offset =
            self.offset
                .checked_add(rel_offset)
                .ok_or_else(|| MetalError::InvalidArgs {
                    kernel: "BufferView::subslice",
                    reason: format!("view offset overflow: {} + {rel_offset}", self.offset),
                })?;
        Ok(Self {
            raw: self.raw,
            offset,
            len_bytes,
            _marker: PhantomData,
        })
    }
}

#[cfg(test)]
mod tests {
    use anyhow::Result;

    use super::{MetalBuffer, StorageMode};
    use crate::{MetalContext, MetalError};

    #[test]
    fn test_should_reject_base_offset_overflow_in_slice_and_slice_owned() -> Result<()> {
        let ctx = MetalContext::new()?;
        let mut buf = MetalBuffer::alloc(ctx.device(), 64, StorageMode::Shared)?;

        assert!(matches!(
            buf.slice_owned(usize::MAX, 1),
            Err(MetalError::InvalidArgs {
                kernel: "MetalBuffer::slice_owned",
                ..
            })
        ));
        assert!(matches!(
            buf.slice(usize::MAX, 1),
            Err(MetalError::InvalidArgs {
                kernel: "MetalBuffer::slice",
                ..
            })
        ));

        buf.base_offset = usize::MAX - 4;
        assert!(matches!(
            buf.slice_owned(8, 4),
            Err(MetalError::InvalidArgs {
                kernel: "MetalBuffer::slice_owned",
                ..
            })
        ));
        assert!(matches!(
            buf.slice(8, 4),
            Err(MetalError::InvalidArgs {
                kernel: "MetalBuffer::slice",
                ..
            })
        ));

        let view = buf.view();
        assert!(matches!(
            view.subslice(8, 4),
            Err(MetalError::InvalidArgs {
                kernel: "BufferView::subslice",
                ..
            })
        ));
        Ok(())
    }
}
