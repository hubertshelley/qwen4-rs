// Fused Gated RMSNorm for Gated DeltaNet output (`Dv == 128`, 1 simdgroup per (row, head)).
// Computes: out[r, d] = rms_norm(x[r], w, EPS)[d] * act(gate[r, d])
// where act is sigmoid (USE_SIGMOID == true) or silu (USE_SIGMOID == false).
//
// Inputs: x [N_ROWS, D] (T), gate [N_ROWS, D] (T), w [D] (T)
// Output: out [N_ROWS, D] (T)
// Grid: (32, N_ROWS, 1), Threadgroup: (32, min(N_ROWS, 8), 1).

int lane = static_cast<int>(thread_index_in_simdgroup);
int row = static_cast<int>(thread_position_in_grid.y);

auto x_row = x + static_cast<long>(row) * D;
auto g_row = gate + static_cast<long>(row) * D;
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
