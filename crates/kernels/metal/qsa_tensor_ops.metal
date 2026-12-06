// Metal 4 tensor ops: one 16x32x16 matmul2d per step (Apple M5+ / macOS 26.2+).
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>

struct SmlaFrag {
  SMLA_CONST short kSize = 16;
  SMLA_CONST short kRows = 2;
  SMLA_CONST short kCols = 4;
  template <typename U>
  using frag = vec<U, kRows * kCols>;

  SMLA_CONST short kStep = 16;
  SMLA_CONST short kKeys = 4;
  SMLA_CONST short kQVals = 4;
  SMLA_CONST short kKVals = 4;

  METAL_FUNC static short key(short n, short fn, short fm) {
    return (n / 2) * 16 + fm + 8 * (n % 2);
  }
  METAL_FUNC static short q_offset(short fn) { return fn; }
  METAL_FUNC static short k_offset(short fn, short fm) { return fn; }
  METAL_FUNC static short out_col(short c, short fn) {
    return SmlaTile<SmlaFrag, 32>::col(c, fn);
  }

  template <bool TB, typename AT, typename BT>
  METAL_FUNC static void mma(
      thread frag<float>& c0,
      thread frag<float>& c1,
      const thread frag<AT>& a,
      const thread frag<BT>& b0,
      const thread frag<BT>& b1) {
    constexpr auto desc = mpp::tensor_ops::matmul2d_descriptor(
        16, 32, 16, false, TB, true,
        mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate);
    mpp::tensor_ops::matmul2d<desc, metal::execution_simdgroup> op;
    auto ca = op.template get_left_input_cooperative_tensor<AT, BT, float>();
    auto cb = op.template get_right_input_cooperative_tensor<AT, BT, float>();
    auto cc = op.template get_destination_cooperative_tensor<
        metal::remove_addrspace_t<decltype(ca)>,
        metal::remove_addrspace_t<decltype(cb)>,
        float>();
    SMLA_UNROLL for (short i = 0; i < 8; i++) {
      ca[i] = a[i];
      cb[i] = b0[i];
      cb[8 + i] = b1[i];
      cc[i] = c0[i];
      cc[8 + i] = c1[i];
    }
    op.run(ca, cb, cc);
    SMLA_UNROLL for (short i = 0; i < 8; i++) {
      c0[i] = cc[i];
      c1[i] = cc[8 + i];
    }
  }

  template <typename T>
  METAL_FUNC static void score(
      thread SmlaTile<SmlaFrag, 32>& s,
      const thread vec<T, 4> (&q)[2],
      const thread vec<T, 4> (&k)[4]) {
    frag<T> a, b0, b1;
    SMLA_UNROLL for (short i = 0; i < 2; i++) {
      SMLA_UNROLL for (short j = 0; j < 4; j++) {
        a[i * 4 + j] = q[i][j];
        b0[i * 4 + j] = k[i][j];
        b1[i * 4 + j] = k[2 + i][j];
      }
    }
    mma<true>(s.f[0][0], s.f[0][1], a, b0, b1);
  }

  template <typename T, short N>
  METAL_FUNC static void accumulate(
      thread frag<float> (&o)[1][N],
      short n0,
      const thread frag<float> (&p)[1],
      const thread frag<T> (&v)[2]) {
    mma<false>(o[0][n0], o[0][n0 + 1], p[0], v[0], v[1]);
  }
};
