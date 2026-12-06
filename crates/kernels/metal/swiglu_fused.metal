// Fused SwiGLU elementwise kernel: out[i] = silu(gate[i]) * up[i] (80x/token).
// Inputs: gate [N] (T), up [N] (T)
// Output: out [N] (T)
// Grid: (N, 1, 1), Threadgroup: (min(N, 256), 1, 1).

long i = static_cast<long>(thread_position_in_grid.x);
if (i >= static_cast<long>(gate_shape[0])) {
  return;
}
float gv = static_cast<float>(gate[i]);
float silu_g = gv / (1.0f + exp(-gv));
out[i] = static_cast<T>(silu_g * static_cast<float>(up[i]));
