// Fused elementwise output gate (`x * sigmoid(gate)`) for QSA attention output gating.
//
// Inputs:
//   x:    [TOTAL] (T)
//   gate: [TOTAL] (T)
// Output:
//   out:  [TOTAL] (T)
//
// Grid: (TOTAL, 1, 1), Threadgroup: (min(TOTAL, 256), 1, 1)

int i = static_cast<int>(thread_position_in_grid.x);
if (i >= TOTAL) return;

float xv = static_cast<float>(x[i]);
float gv = static_cast<float>(gate[i]);
out[i] = static_cast<T>(xv / (1.0f + exp(-gv)));
