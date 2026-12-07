// Stride-aware fused Gated DeltaNet `(g, beta)` kernel reading `a` and `b` directly from
// fused `in_proj` output `[N, IN_STRIDE]` without any `split_at_indices` hidden Copy kernel
// (`clade:DES-397` Phase 1).
//
// Inputs:
//   proj_all: [N, IN_STRIDE] (T, row-contiguous)
//   a_log:    [HV]           (float32)
//   dt_bias:  [HV]           (T)
// Outputs:
//   g:    [N, HV] (float32)
//   beta: [N, HV] (float32)
//
// Grid: (HV, N, 1), Threadgroup: (min(HV, 32), 1, 1).

int h = static_cast<int>(thread_position_in_grid.x);
int n = static_cast<int>(thread_position_in_grid.y);
if (h >= HV) {
  return;
}

long row_base = static_cast<long>(n) * IN_STRIDE;
long out_idx = static_cast<long>(n) * HV + h;

float av = static_cast<float>(proj_all[row_base + A_OFF + h]) + static_cast<float>(dt_bias[h]);
float sp = (av > 20.0f) ? av : log(1.0f + exp(av));
float a_exp = exp(static_cast<float>(a_log[h]));
g[out_idx] = exp(-a_exp * sp);

float bv = static_cast<float>(proj_all[row_base + B_OFF + h]);
beta[out_idx] = 1.0f / (1.0f + exp(-bv));
