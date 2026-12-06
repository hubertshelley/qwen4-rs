// GPU n-gram hash kernel for Qwen4 PLE (Per-Layer Embedding).
// Computes exact 64-bit XOR-multiply-mod hashes for all 16 heads without any CPU sync,
// enabling full double-buffered async_eval pipelining across decode steps.
//
// Inputs:
//   history: [1, prev + S] (Int32, where prev = NGRAM_SIZE - 1)
//   mults:   [NGRAM_SIZE]  (Int64)
//   sizes:   [NGRAM_HEADS] (Int64)
//   eos:     scalar Int64
//   S:       scalar Int32
// Output:
//   rows:    [NGRAM_HEADS, 1, S] (Int32)
//
// Grid: (S, 1, 1), Threadgroup: (min(S, 64), 1, 1).

int pos = static_cast<int>(thread_position_in_grid.x);
if (pos >= S) {
  return;
}

constexpr int PREV = NGRAM_SIZE - 1;
long t0 = static_cast<long>(history[PREV + pos]);
long mixed = t0 * mults[0];
long prev_tok = t0;

for (int order = 1; order < NGRAM_SIZE; ++order) {
  long raw_older = static_cast<long>(history[PREV + pos - order]);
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
    rows[h * S + pos] = static_cast<int>(r);
  }
}
