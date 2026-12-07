// Fused MoE Top-K router + Softmax kernel for E=256 experts (`clade:DES-397` Phase 1).
// Replaces neg + argpartition + slice + take_along_axis + softmax (5 launches -> 1 launch, 40x/tok).
//
// Inputs:
//   logits: [N, E] (float32, E % 32 == 0, E <= 512)
// Outputs:
//   top_idx:     [N, TOP_K] (int32)
//   top_weights: [N, TOP_K] (float32, normalized softmax over selected top-K logits)
//
// Grid: (32, N, 1), Threadgroup: (32, min(N, 8), 1).

int lane = static_cast<int>(thread_index_in_simdgroup);
int n = static_cast<int>(thread_position_in_grid.y);

constexpr int ELEMS = E / 32;
auto row = logits + static_cast<long>(n) * E;

float vals[ELEMS];
for (int i = 0; i < ELEMS; ++i) {
  vals[i] = row[lane + i * 32];
}

int picked_idx[TOP_K];
float picked_val[TOP_K];

for (int k = 0; k < TOP_K; ++k) {
  float local_max = -INFINITY;
  int local_pos = 0;
  for (int i = 0; i < ELEMS; ++i) {
    if (vals[i] > local_max) {
      local_max = vals[i];
      local_pos = i;
    }
  }
  float global_max = simd_max(local_max);
  int cand_idx = (local_max == global_max) ? (lane + local_pos * 32) : E;
  int winner = simd_min(cand_idx);

  picked_idx[k] = winner;
  picked_val[k] = global_max;

  if (cand_idx == winner) {
    vals[local_pos] = -INFINITY;
  }
}

if (lane == 0) {
  float m = picked_val[0];
  float sum_exp = 0.0f;
  float exps[TOP_K];
  for (int k = 0; k < TOP_K; ++k) {
    float e = exp(picked_val[k] - m);
    exps[k] = e;
    sum_exp += e;
  }
  float inv_sum = 1.0f / sum_exp;
  device int32_t* out_i = top_idx + static_cast<long>(n) * TOP_K;
  device float* out_w = top_weights + static_cast<long>(n) * TOP_K;
  for (int k = 0; k < TOP_K; ++k) {
    out_i[k] = picked_idx[k];
    out_w[k] = exps[k] * inv_sum;
  }
}
