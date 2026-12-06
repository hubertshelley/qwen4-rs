// Fused Gated DeltaNet gate & step-size kernel (30x/token, replaces 8 float32 ops).
// Computes:
//   g[n, h]    = exp(-exp(A_log[h]) * softplus(a[n, h] + dt_bias[h]))
//   beta[n, h] = sigmoid(b[n, h])
//
// Inputs: a [N, HV], b [N, HV], a_log [HV], dt_bias [HV]
// Outputs: g [N, HV] (float32), beta [N, HV] (float32)
// Grid: (HV, N, 1), Threadgroup: (min(HV, 32), 1, 1).

int h = static_cast<int>(thread_position_in_grid.x);
int n = static_cast<int>(thread_position_in_grid.y);
if (h >= HV) {
  return;
}

long idx = static_cast<long>(n) * HV + h;
float av = static_cast<float>(a[idx]) + static_cast<float>(dt_bias[h]);
// Numerically stable softplus(av) = max(av, 0) + log(1 + exp(-|av|))
float sp = (av > 20.0f) ? av : log(1.0f + exp(av));
float a_exp = exp(static_cast<float>(a_log[h]));
g[idx] = exp(-a_exp * sp);

float bv = static_cast<float>(b[idx]);
beta[idx] = 1.0f / (1.0f + exp(-bv));
