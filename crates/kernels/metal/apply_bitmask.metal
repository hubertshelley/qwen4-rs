// Applies a compact u32 grammar bitmask (from `llguidance` SimpleVob) to `[1, VOCAB]` logits
// directly on Metal GPU in <15 microseconds without expanding 248K floats on CPU.
//
// Inputs:
//   logits: [VOCAB]      (Float32 or T -> output Float32 for numerically stable sampling)
//   mask:   [MASK_WORDS] (Uint32, bit (i & 31) of mask[i >> 5] == 1 means token i is allowed)
// Output:
//   out:    [VOCAB]      (Float32, disallowed entries set to -INFINITY)
//
// Grid: (VOCAB, 1, 1), Threadgroup: (min(VOCAB, 256), 1, 1)

int i = static_cast<int>(thread_position_in_grid.x);
if (i >= VOCAB) return;

int word_idx = i >> 5;
uint32_t allowed = (word_idx < MASK_WORDS) ? ((mask[word_idx] >> (i & 31)) & 1u) : 0u;
out[i] = allowed ? static_cast<float>(logits[i]) : -INFINITY;
