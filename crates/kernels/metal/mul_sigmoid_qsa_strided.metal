// Zero-copy QSA output gating reading interleaved `gate` directly from fused `in_proj` output
// `[N, IN_STRIDE]` (head `h`, dim `d` lives at `h * 2 * D + D + d`), eliminating `split_equal`
// and `gate` Copy kernels (`clade:DES-397` Phase 1).
//
// Inputs:
//   x:        [N, HQ * D]    (T, row-contiguous attention output)
//   proj_all: [N, IN_STRIDE] (T, row-contiguous QSA fused input projection)
// Output:
//   out:      [N, HQ * D]    (T)
//
// Grid: (HQ * D, N, 1), Threadgroup: (min(HQ * D, 256), 1, 1).

int col = static_cast<int>(thread_position_in_grid.x);
int n = static_cast<int>(thread_position_in_grid.y);
if (col >= HQ * D) {
  return;
}

int h = col / D;
int d = col - h * D;

long x_idx = static_cast<long>(n) * (HQ * D) + col;
long g_idx = static_cast<long>(n) * IN_STRIDE + static_cast<long>(h) * (2 * D) + D + d;

float xv = static_cast<float>(x[x_idx]);
float gv = static_cast<float>(proj_all[g_idx]);
out[x_idx] = static_cast<T>(xv / (1.0f + exp(-gv)));
