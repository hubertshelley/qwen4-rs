// Fused elementwise output gate (`x * sigmoid(gate)`) for QSA attention output gating.
//
// Inputs:
//   x:    [N] (T)
//   gate: [N] (T)
// Output:
//   out:  [N] (T)
//
// Grid: (N, 1, 1), Threadgroup: (min(N, 256), 1, 1)

long i = static_cast<long>(thread_position_in_grid.x);
if (i >= static_cast<long>(x_shape[0])) return;

float xv = static_cast<float>(x[i]);
float gv = static_cast<float>(gate[i]);
out[i] = static_cast<T>(xv / (1.0f + exp(-gv)));
