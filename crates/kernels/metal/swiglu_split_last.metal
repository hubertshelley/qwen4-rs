// Fused SwiGLU directly over a concatenated `[..., 2 * INTER]` gate_up tensor,
// avoiding separate slice/contiguous copies before elementwise activation.
//
// Input:
//   gate_up: [N_ROWS, 2 * INTER] (T)
// Output:
//   out:     [N_ROWS, INTER]     (T)
//
// Grid: (INTER, N_ROWS, 1), Threadgroup: (min(INTER, 256), 1, 1)

int j = static_cast<int>(thread_position_in_grid.x);
int row = static_cast<int>(thread_position_in_grid.y);
if (j >= INTER) return;

auto r = gate_up + static_cast<long>(row) * (2 * INTER);
float g = static_cast<float>(r[j]);
float u = static_cast<float>(r[j + INTER]);
float silu_g = g / (1.0f + exp(-g));
out[static_cast<long>(row) * INTER + j] = static_cast<T>(silu_g * u);
