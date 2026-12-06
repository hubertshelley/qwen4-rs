// Fused Hyper-Connections post-mix kernel (81x/token).
// Computes:
//   mixed[n, d] = (1 / HC) * sum_{c=0..HC-1} sigmoid(up[n, c, d]) * normed[n, c, d]
//   inject[n, c] = 2 * sigmoid(down[n, LOWRANK + c] / HC)   (when USE_COMBINE == true)
//
// Inputs:
//   up:     [N, HC * D] (T)
//   normed: [N, HC * D] (T)
//   down:   [N, DOWN_DIM] (T, where DOWN_DIM = LOWRANK + (USE_COMBINE ? HC : 0))
// Outputs:
//   mixed:  [N, D] (T)
//   inject: [N, HC] (T)
//
// Grid: (D, N, 1), Threadgroup: (min(D, 256), 1, 1).

int d = static_cast<int>(thread_position_in_grid.x);
int n = static_cast<int>(thread_position_in_grid.y);
if (d >= D) {
  return;
}

auto up_row = up + static_cast<long>(n) * (HC * D);
auto nm_row = normed + static_cast<long>(n) * (HC * D);

float acc = 0.0f;
for (int c = 0; c < HC; ++c) {
  int idx = c * D + d;
  float u = static_cast<float>(up_row[idx]);
  float sig = 1.0f / (1.0f + exp(-u));
  acc += sig * static_cast<float>(nm_row[idx]);
}
mixed[static_cast<long>(n) * D + d] = static_cast<T>(acc * (1.0f / static_cast<float>(HC)));

if (USE_COMBINE && d < HC) {
  float raw = static_cast<float>(down[static_cast<long>(n) * DOWN_DIM + LOWRANK + d]);
  float scaled = raw * (1.0f / static_cast<float>(HC));
  float inj = 2.0f / (1.0f + exp(-scaled));
  inject[static_cast<long>(n) * HC + d] = static_cast<T>(inj);
}
