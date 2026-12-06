// Fused Hyper-Connections down-projection slice + 1/HC scale + SiLU activation.
// Replaces slice([.., .., ..LOWRANK]) + multiply(1/HC) + silu in a single launch (81x/token).
//
// Input:
//   down: [N, DOWN_DIM] (T)
// Output:
//   out:  [N, LOWRANK]  (T)
//
// Grid: (LOWRANK, N, 1), Threadgroup: (min(LOWRANK, 256), 1, 1)

int j = static_cast<int>(thread_position_in_grid.x);
int n = static_cast<int>(thread_position_in_grid.y);
if (j >= LOWRANK) return;

auto row = down + static_cast<long>(n) * DOWN_DIM;
float v = static_cast<float>(row[j]) * (1.0f / static_cast<float>(HC));
float s = v / (1.0f + exp(-v));
out[static_cast<long>(n) * LOWRANK + j] = static_cast<T>(s);
