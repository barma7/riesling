#pragma once

#include "expsemi.hpp"
#include "tophat.hpp"

#include "../tensors.hpp"

namespace rl {

template <int ND, int W> struct FixedSize
{
};

template <int W> struct FixedSize<1, W>
{
  using T = Eigen::Sizes<W>;
};

template <int W> struct FixedSize<2, W>
{
  using T = Eigen::Sizes<W, W>;
};

template <int W> struct FixedSize<3, W>
{
  using T = Eigen::Sizes<W, W, W>;
};

template <typename T, int ND, int SZ> using FixedTensor = Eigen::TensorFixedSize<T, typename FixedSize<ND, SZ>::T>;

/*
 * The loops over the taps of an axis must stay scalar. In a file compiled with -ffast-math the compiler may vectorize
 * them with the C library's vector exp, which is several ulp less accurate than the scalar one: at width 4 the centre
 * tap changes by 4e-7 and the kernel scale by 1e-6, depending on how the surrounding code was inlined.
 */
#if defined(__GNUC__) && !defined(__clang__) && __GNUC__ >= 14
#define RL_KERNEL_NOVECTOR _Pragma("GCC novector")
#elif defined(__clang__)
#define RL_KERNEL_NOVECTOR _Pragma("clang loop vectorize(disable)")
#else
#define RL_KERNEL_NOVECTOR
#endif

namespace {
template <typename Func> inline auto K(Func const f, float const p) -> FixedTensor<float, 1, Func::FullWidth>
{
  constexpr float HW = Func::Width / 2.f;
  constexpr float L = 0.5f - Func::FullWidth / 2.f;

  FixedTensor<float, 1, Func::FullWidth> k;
  RL_KERNEL_NOVECTOR
  for (Index ii = 0; ii < Func::FullWidth; ii++) {
    k[ii] = f(((ii + L) - p) / HW);
  }
  return k;
}

template <typename Func> inline auto KS(Func const f, float const p, float const s) -> FixedTensor<float, 1, Func::FullWidth>
{
  constexpr float HW = Func::Width / 2.f;
  constexpr float L = 0.5f - Func::FullWidth / 2.f;

  FixedTensor<float, 1, Func::FullWidth> k;
  RL_KERNEL_NOVECTOR
  for (Index ii = 0; ii < Func::FullWidth; ii++) {
    k[ii] = f(((ii + L) - p) / HW) * s;
  }
  return k;
}

} // namespace

template <int ND, typename Func> struct Kernel
{
  static constexpr int Width = Func::Width;
  static constexpr int FullWidth = Func::FullWidth;

  using Array = Eigen::Array<float, FullWidth, 1>;
  using Tensor = FixedTensor<float, ND, Func::FullWidth>;
  using Point = Eigen::Matrix<float, ND, 1>;

  Func  f;
  float scale;

  Kernel(float const osamp)
    : f(osamp)
    , scale{1.f}
  {
    static_assert(ND < 4);
    scale = 1. / Norm<false>(this->operator()());
    Log::Print("Kernel", "Width {} Scale {}", Func::Width, scale);
  }

  inline auto operator()(Point const p = Point::Zero()) const -> Tensor
  {
    auto const k0 = KS<Func>(f, p[0], scale);
    if constexpr (ND == 1) {
      return k0;
    } else {
      Tensor     k;
      auto const k1 = K<Func>(f, p[1]);
      if constexpr (ND == 2) {
        for (Index i1 = 0; i1 < Func::FullWidth; i1++) {
          for (Index i0 = 0; i0 < Func::FullWidth; i0++) {
            k(i0, i1) = k0(i0) * k1(i1);
          }
        }
      } else if constexpr (ND == 3) {
        auto const k2 = K<Func>(f, p[2]);
        for (Index i2 = 0; i2 < Func::FullWidth; i2++) {
          for (Index i1 = 0; i1 < Func::FullWidth; i1++) {
            float const k12 = k1(i1) * k2(i2);
            for (Index i0 = 0; i0 < Func::FullWidth; i0++) {
              k(i0, i1, i2) = k0(i0) * k12;
            }
          }
        }
      }
      return k;
    }
  }

  /*
   * The same weights in separable form, for gridding: weight = k[0][i0] * k[1][i1] * ..., with i_d in [lo[d], hi[d]).
   *
   * A kernel of even width W is evaluated on W + 1 taps, so that a sample on the grid gets both end taps (|z| = 1). A
   * sample off the grid on an axis has one end tap outside the support, where the weight is exactly zero, and with it a
   * whole plane of the (W + 1)^ND stencil. [lo, hi) leaves out the end taps of each axis whose weight is exactly zero
   * (tested on the values, whatever the kernel), so a loop over it adds what a loop over all taps adds, in the same
   * order: for almost every sample of a non-Cartesian trajectory W^ND taps instead of (W + 1)^ND.
   */
  struct Taps
  {
    float k[ND][FullWidth];
    int   lo[ND], hi[ND];
  };

  inline auto taps(Point const p) const -> Taps
  {
    Taps t;
    for (int d = 0; d < ND; d++) {
      auto const kd = d == 0 ? KS<Func>(f, p[0], scale) : K<Func>(f, p[d]);
      for (int ii = 0; ii < FullWidth; ii++) {
        t.k[d][ii] = kd[ii];
      }
      t.lo[d] = 0;
      t.hi[d] = FullWidth;
      while (t.hi[d] - t.lo[d] > 1 && t.k[d][t.lo[d]] == 0.f) {
        t.lo[d]++;
      }
      while (t.hi[d] - t.lo[d] > 1 && t.k[d][t.hi[d] - 1] == 0.f) {
        t.hi[d]--;
      }
    }
    return t;
  }
};

} // namespace rl