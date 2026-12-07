// GPU n-gram hash kernel for Qwen4 PLE (Per-Layer Embedding).
// Computes exact 64-bit XOR-multiply-mod hashes for all 16 heads across batch `B` without any CPU
// sync, enabling both single-stream async_eval pipelining and B>1 continuous batched decode.
//
// Inputs:
//   history: [B, prev + S] (Int32, where prev = NGRAM_SIZE - 1)
//   mults:   [NGRAM_SIZE]  (Int64)
//   sizes:   [NGRAM_HEADS] (Int64)
//   eos:     scalar Int64
//   S:       scalar Int32
// Output:
//   rows:    [NGRAM_HEADS, B, S] (Int32)
//
// Grid: (S, B, 1), Threadgroup: (min(S, 64), 1, 1).

int pos = static_cast<int>(thread_position_in_grid.x);
int bi = static_cast<int>(thread_position_in_grid.y);
int b_size = static_cast<int>(history_shape[0]);
if (pos >= S || bi >= b_size) {
  return;
}

constexpr int PREV = NGRAM_SIZE - 1;
int row_base = bi * (PREV + S);

long t0 = static_cast<long>(history[row_base + PREV + pos]);
long mixed = t0 * mults[0];
long prev_tok = t0;

for (int order = 1; order < NGRAM_SIZE; ++order) {
  long raw_older = static_cast<long>(history[row_base + PREV + pos - order]);
  long tok = (order >= 2 && prev_tok == eos) ? eos : raw_older;
  prev_tok = tok;
  mixed = mixed ^ (tok * mults[order]);

  int lo = (order - 1) * HEADS_PER_NGRAM;
  for (int h_off = 0; h_off < HEADS_PER_NGRAM; ++h_off) {
    int h = lo + h_off;
    long sz = sizes[h];
    long r = mixed % sz;
    if (r < 0) {
      r += sz;
    }
    rows[(h * b_size + bi) * S + pos] = static_cast<int>(r);
  }
}
