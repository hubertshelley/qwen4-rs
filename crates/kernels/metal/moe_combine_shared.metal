// Fused MoE routed-expert weighted reduction + sigmoid-gated shared-expert addition
// (`clade:DES-397` Phase 1). Replaces 6 ops (multiply, sum_axis, as_dtype, sigmoid, multiply, add)
// per layer (240 launches/token across 40 layers).
//
// Inputs:
//   routed:      [N, TOP_K, D] (T)
//   weights:     [N, TOP_K]    (float32)
//   shared_out:  [N, D]        (T)
//   shared_gate: [N, 1]        (T, pre-sigmoid logit)
// Output:
//   out:         [N, D]        (T)
//
// Grid: (D, N, 1), Threadgroup: (min(D, 256), 1, 1).

int d = static_cast<int>(thread_position_in_grid.x);
int n = static_cast<int>(thread_position_in_grid.y);
if (d >= D) {
  return;
}

auto r_base = routed + static_cast<long>(n) * (TOP_K * D) + d;
auto w_base = weights + static_cast<long>(n) * TOP_K;

float acc = 0.0f;
for (int k = 0; k < TOP_K; ++k) {
  acc += static_cast<float>(r_base[static_cast<long>(k) * D]) * w_base[k];
}

float sg_logit = static_cast<float>(shared_gate[n]);
float sg = 1.0f / (1.0f + exp(-sg_logit));
float sh = static_cast<float>(shared_out[static_cast<long>(n) * D + d]);

out[static_cast<long>(n) * D + d] = static_cast<T>(acc + sg * sh);
