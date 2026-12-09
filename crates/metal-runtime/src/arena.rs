//! Static 256-byte-aligned GPU scratchpad arena (`clade:DES-398` Phase M0).
//!
//! Pre-allocates one contiguous [`MetalBuffer`] for all intermediate layer activations so decode
//! and speculative verify execute with **zero per-step GPU memory allocations**.

use objc2::runtime::ProtocolObject;
use objc2_metal::MTLDevice;

use crate::{
    buffer::{BufferView, MetalBuffer, StorageMode},
    error::{MetalError, Result},
};

/// Hardware cache-line / Metal buffer alignment for sub-allocations (256 bytes).
pub const ARENA_ALIGN: usize = 256;

/// Handle describing a pre-carved slot inside a [`ScratchArena`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ArenaSlot {
    /// Byte offset from the base of the backing [`MetalBuffer`].
    pub offset: usize,
    /// Logical byte size requested by the caller.
    pub len_bytes: usize,
}

/// Static GPU scratchpad arena backed by a single [`MetalBuffer`].
#[derive(Debug)]
pub struct ScratchArena {
    buf: MetalBuffer,
    cursor: usize,
    peak: usize,
}

impl ScratchArena {
    /// Allocates a new scratchpad arena of `capacity_bytes` (rounded up to [`ARENA_ALIGN`]).
    ///
    /// # Errors
    ///
    /// Returns [`MetalError::Allocation`] if aligning `capacity_bytes` overflows or Metal
    /// allocation fails.
    pub fn new(
        device: &ProtocolObject<dyn MTLDevice>,
        capacity_bytes: usize,
        mode: StorageMode,
    ) -> Result<Self> {
        let cap =
            checked_align_up(capacity_bytes.max(ARENA_ALIGN), ARENA_ALIGN).ok_or_else(|| {
                MetalError::Allocation(format!(
                    "ScratchArena capacity overflow: requested {capacity_bytes}B"
                ))
            })?;
        let buf = MetalBuffer::alloc(device, cap, mode)?;
        Ok(Self {
            buf,
            cursor: 0,
            peak: 0,
        })
    }

    /// Reserves a 256-byte-aligned slot of `len_bytes` from the arena.
    ///
    /// # Errors
    ///
    /// Returns [`MetalError::Allocation`] if alignment/cursor arithmetic overflows or the arena
    /// runs out of space.
    pub fn reserve(&mut self, len_bytes: usize) -> Result<ArenaSlot> {
        let start = checked_align_up(self.cursor, ARENA_ALIGN)
            .ok_or_else(|| MetalError::Allocation("ScratchArena cursor overflow".to_owned()))?;
        let aligned_len = checked_align_up(len_bytes.max(16), ARENA_ALIGN).ok_or_else(|| {
            MetalError::Allocation(format!(
                "ScratchArena allocation size overflow: requested {len_bytes}B"
            ))
        })?;
        let end = start
            .checked_add(aligned_len)
            .ok_or_else(|| MetalError::Allocation("ScratchArena cursor overflow".to_owned()))?;
        if end > self.buf.len_bytes() {
            return Err(MetalError::Allocation(format!(
                "ScratchArena exhausted: requested {len_bytes}B at {start}, capacity {}B",
                self.buf.len_bytes()
            )));
        }
        self.cursor = end;
        if end > self.peak {
            self.peak = end;
        }
        Ok(ArenaSlot {
            offset: start,
            len_bytes,
        })
    }

    /// Saves the current bump cursor so non-overlapping execution phases can alias the same
    /// arena memory via [`Self::rewind_to`].
    #[must_use]
    pub const fn checkpoint(&self) -> usize {
        self.cursor
    }

    /// Rewinds the bump cursor to a prior [`Self::checkpoint`] mark while preserving `peak`.
    pub const fn rewind_to(&mut self, mark: usize) {
        self.cursor = mark;
    }

    /// Resets the bump cursor to zero so slots can be re-carved for a new layout.
    pub const fn reset(&mut self) {
        self.cursor = 0;
        self.peak = 0;
    }

    /// Peak bytes reserved across all overlaid phases in this arena.
    #[must_use]
    pub const fn used_bytes(&self) -> usize {
        self.peak
    }

    /// Total capacity in bytes.
    #[must_use]
    pub const fn capacity_bytes(&self) -> usize {
        self.buf.len_bytes()
    }

    /// Resolves a previously reserved [`ArenaSlot`] into a zero-cost [`BufferView`].
    ///
    /// # Errors
    ///
    /// Returns [`MetalError::InvalidArgs`] if `slot` does not fit within the arena buffer.
    pub fn view(&self, slot: ArenaSlot) -> Result<BufferView<'_>> {
        self.buf.slice(slot.offset, slot.len_bytes)
    }

    /// Access to the underlying [`MetalBuffer`] (for residency registration or debug host
    /// readback).
    #[must_use]
    pub const fn buffer(&self) -> &MetalBuffer {
        &self.buf
    }
}

#[inline]
const fn checked_align_up(val: usize, align: usize) -> Option<usize> {
    if align == 0 || !align.is_power_of_two() {
        return None;
    }
    let mask = align - 1;
    match val.checked_add(mask) {
        Some(sum) => Some(sum & !mask),
        None => None,
    }
}

#[cfg(test)]
mod tests {
    use anyhow::Result;

    use super::{ARENA_ALIGN, ScratchArena, checked_align_up};
    use crate::{MetalContext, MetalError, StorageMode};

    #[test]
    fn test_should_reject_invalid_align_and_overflow_in_checked_align_up() {
        assert_eq!(checked_align_up(0, 0), None);
        assert_eq!(checked_align_up(128, 0), None);
        assert_eq!(checked_align_up(128, 3), None);
        assert_eq!(checked_align_up(128, 6), None);

        let max_aligned = usize::MAX - (ARENA_ALIGN - 1);
        assert_eq!(checked_align_up(0, ARENA_ALIGN), Some(0));
        assert_eq!(checked_align_up(1, ARENA_ALIGN), Some(ARENA_ALIGN));
        assert_eq!(
            checked_align_up(ARENA_ALIGN, ARENA_ALIGN),
            Some(ARENA_ALIGN)
        );
        assert_eq!(
            checked_align_up(ARENA_ALIGN + 1, ARENA_ALIGN),
            Some(ARENA_ALIGN * 2)
        );
        assert_eq!(checked_align_up(usize::MAX, 1), Some(usize::MAX));
        assert_eq!(
            checked_align_up(max_aligned, ARENA_ALIGN),
            Some(max_aligned)
        );
        assert_eq!(checked_align_up(max_aligned + 1, ARENA_ALIGN), None);
        assert_eq!(checked_align_up(usize::MAX, ARENA_ALIGN), None);
    }

    #[test]
    fn test_should_return_allocation_error_on_arena_new_and_reserve_overflow() -> Result<()> {
        let ctx = MetalContext::new()?;

        let new_overflow = ScratchArena::new(ctx.device(), usize::MAX, StorageMode::Shared);
        assert!(matches!(new_overflow, Err(MetalError::Allocation(_))));

        let mut arena = ScratchArena::new(ctx.device(), 1024, StorageMode::Shared)?;
        assert!(matches!(
            arena.reserve(usize::MAX),
            Err(MetalError::Allocation(_))
        ));

        arena.rewind_to(usize::MAX);
        assert!(matches!(arena.reserve(16), Err(MetalError::Allocation(_))));

        arena.rewind_to(usize::MAX - (ARENA_ALIGN - 1));
        assert!(matches!(arena.reserve(16), Err(MetalError::Allocation(_))));
        Ok(())
    }
}
