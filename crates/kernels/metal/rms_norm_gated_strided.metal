// Stride-aware fused Gated RMSNorm for Gated DeltaNet output (`Dv == 128`), reading `gate` (`z`)
// directly from the fused `in_proj` output `[N_TOK, IN_STRIDE]` with zero intermediate copy
// (`clade:DES-397` Phase 1).
//
// Inputs:
//   x:        [N_TOK * HV, D]    (T, row-contiguous)
//   proj_all: [N_TOK, IN_STRIDE] (T, row-contiguous; gate `z` lives at offset `GATE_OFF`)
//   w:        [D]                (T)
// Output:
//   out:      [N_TOK * HV, D]    (T)
//
// Grid: (32, N_TOK * HV, 1), Threadgroup: (32, min(N_TOK * HV, 8), 1).

int lane = static_cast<int>(thread_index_in_simdgroup);
int row = static_cast<int>(thread_position_in_grid.y);
int tok = row / HV;
int hv = row - tok * HV;

auto x_row = x + static_cast<long>(row) * D;
auto g_row = proj_all + static_cast<long>(tok) * IN_STRIDE + GATE_OFF + static_cast<long>(hv) * D;
auto o_row = out + static_cast<long>(row) * D;

constexpr int ELEMS = D / 32;
float xv[ELEMS];
float sum_sq = 0.0f;
for (int i = 0; i < ELEMS; ++i) {
  int d = lane + i * 32;
  float v = static_cast<float>(x_row[d]);
  xv[i] = v;
  sum_sq += v * v;
}
float inv_rms = rsqrt(simd_sum(sum_sq) / static_cast<float>(D) + EPS);

for (int i = 0; i < ELEMS; ++i) {
  int d = lane + i * 32;
  float gv = static_cast<float>(g_row[d]);
  float sig = 1.0f / (1.0f + exp(-gv));
  float act = USE_SIGMOID ? sig : (gv * sig);
  float normed = xv[i] * inv_rms * static_cast<float>(w[d]);
  o_row[d] = static_cast<T>(normed * act);
}
