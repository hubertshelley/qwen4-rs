// Fused Hyper-Connections residual injection kernel (80x/token).
// Computes: out[n, c, d] = hyper[n, c, d] + x[n, d] * inject[n, c]
//
// Inputs:
//   hyper:  [N, HC * D] (T)
//   x:      [N, D]      (T)
//   inject: [N, HC]     (T)
// Output:
//   out:    [N, HC * D] (T)
//
// Grid: (D, N, 1), Threadgroup: (min(D, 256), 1, 1).

int d = static_cast<int>(thread_position_in_grid.x);
int n = static_cast<int>(thread_position_in_grid.y);
if (d >= D) {
  return;
}

float xv = static_cast<float>(x[static_cast<long>(n) * D + d]);
auto h_row = hyper + static_cast<long>(n) * (HC * D);
auto inj_row = inject + static_cast<long>(n) * HC;
auto o_row = out + static_cast<long>(n) * (HC * D);

for (int c = 0; c < HC; ++c) {
  int idx = c * D + d;
  float hv = static_cast<float>(h_row[idx]);
  float iv = static_cast<float>(inj_row[c]);
  o_row[idx] = static_cast<T>(hv + xv * iv);
}
