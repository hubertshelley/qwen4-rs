//! Static 256-byte-aligned GPU scratchpad arena delegated to [`tensa_core::ScratchArena`].

pub use tensa_core::{ARENA_ALIGN, ArenaSlot};

/// Static GPU scratchpad arena backed by a single [`tensa_metal::MetalBuffer`].
pub type ScratchArena = tensa_core::ScratchArena<tensa_metal::MetalContext>;
