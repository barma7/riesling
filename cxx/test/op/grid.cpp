#include "rl/op/grid.hpp"
#include "rl/kernel/tophat.hpp"
#include "rl/log/log.hpp"
#include "rl/tensors.hpp"

#include <catch2/catch_approx.hpp>
#include <catch2/catch_template_test_macros.hpp>
#include <catch2/catch_test_macros.hpp>
#include <catch2/generators/catch_generators.hpp>

#include <cfenv>
#include <cmath>
#include <vector>

using namespace rl;
using namespace Catch;

TEST_CASE("Grid1", "[op]")
{
  // Log::SetDisplayLevel(Log::Display::High);
  Threads::SetGlobalThreadCount(1);
  Index const M = GENERATE(16, 32);
  auto const  matrix = Sz1{M};
  Re3         points(1, 3, 1);
  points.setZero();
  points(0, 0, 0) = -0.4f * M;
  points(0, 2, 0) = 0.4f * M;
  TrajectoryN<1> const traj(points, matrix);

  float const osamp = GENERATE(1.3f, 2.f);
  auto        grid = TOps::Grid<1, ExpSemi<6>>::Make(GridOpts<1>{.osamp = osamp}, traj, 1);
  Cx3         noncart(grid->oshape);
  Cx3         cart(grid->ishape);
  noncart.setConstant(1.f);
  cart = grid->adjoint(noncart);
  INFO("M " << M << " OS " << osamp);
  INFO("noncart\n" << noncart);
  INFO("cart\n" << cart);
  auto const cs = std::sqrt(cart.size());
  CHECK((Norm<false>(cart) - Norm<false>(noncart)) / cs == Approx(0.f).margin(3e-4f));
  noncart = grid->forward(cart);
  INFO("noncart\n" << noncart);
  CHECK((Norm<false>(cart) - Norm<false>(noncart)) / cs == Approx(0.f).margin(3e-4f));
}

TEST_CASE("Grid2", "[op]")
{
  // Log::SetDisplayLevel(Log::Display::High);
  Threads::SetGlobalThreadCount(1);
  Index const M = GENERATE(16, 32);
  auto const  matrix = Sz2{M, M};
  Re3         points(2, 3, 1);
  points.setZero();
  points(0, 0, 0) = -0.4f * M;
  points(1, 0, 0) = -0.4f * M;
  points(0, 2, 0) = 0.4f * M;
  points(1, 2, 0) = 0.4f * M;
  TrajectoryN<2> const traj(points, matrix);

  float const osamp = GENERATE(1.3f, 2.f);
  auto        grid = TOps::Grid<2, ExpSemi<6>>::Make(GridOpts<2>{.osamp = osamp}, traj, 1);
  Cx3         noncart(grid->oshape);
  Cx4         cart(grid->ishape);
  noncart.setConstant(1.f);
  cart = grid->adjoint(noncart);
  INFO("M " << M << " OS " << osamp);
  INFO("noncart\n" << noncart);
  INFO("cart\n" << cart);
  auto const cs = std::sqrt(cart.size());
  CHECK((Norm<false>(cart) - Norm<false>(noncart)) / cs == Approx(0.f).margin(2e-4f));
  noncart = grid->forward(cart);
  INFO("noncart\n" << noncart);
  CHECK((Norm<false>(cart) - Norm<false>(noncart)) / cs == Approx(0.f).margin(2e-4f));
}

TEST_CASE("Grid3", "[op]")
{
  // Log::SetDisplayLevel(Log::Display::High);
  Threads::SetGlobalThreadCount(1);
  Index const M = GENERATE(16, 32);
  auto const  matrix = Sz3{M, M, M};
  Re3         points(3, 3, 1);
  points.setZero();
  points(0, 0, 0) = -0.4f * M;
  points(1, 0, 0) = -0.4f * M;
  points(2, 0, 0) = -0.4f * M;
  points(0, 2, 0) = 0.4f * M;
  points(1, 2, 0) = 0.4f * M;
  points(2, 2, 0) = 0.4f * M;
  TrajectoryN<3> const traj(points, matrix);

  float const osamp = GENERATE(1.3f, 2.f);
  auto        grid = TOps::Grid<3>::Make(GridOpts<3>{.osamp = osamp}, traj, 1);
  Cx3         noncart(grid->oshape);
  Cx5         cart(grid->ishape);
  noncart.setConstant(1.f);
  cart = grid->adjoint(noncart);
  INFO("M " << M << " OS " << osamp);
  // INFO("noncart\n" << noncart);
  // INFO("cart\n" << cart);
  auto const cs = std::sqrt(cart.size());
  CHECK((Norm<false>(cart) - Norm<false>(noncart)) / cs == Approx(0.f).margin(2e-4f));
  noncart = grid->forward(cart);
  // INFO("noncart\n" << noncart);
  CHECK((Norm<false>(cart) - Norm<false>(noncart)) / cs == Approx(0.f).margin(2e-4f));
}

TEST_CASE("Grid3-Basis-Channels", "[op]")
{
  Threads::SetGlobalThreadCount(GENERATE(1, 4));
  Index const M = 24, nC = 3, nS = 16, nT = 8, nB = 3;
  Re3         points(3, nS, nT);
  points.setRandom();
  points = points * (0.45f * M); // Some points near the edge, so the wrapped copies are used too
  TrajectoryN<3> const traj(points, Sz3{M, M, M});

  Basis basis(nB, 1, nT);
  basis.B.setRandom();
  basis.B(1, 0, 0) = 0.f; // Traces 0 and 1 have zero basis entries, which are skipped
  basis.B(0, 0, 1) = 0.f;
  basis.B(2, 0, 1) = 0.f;

  auto grid = TOps::Grid<3>::Make(GridOpts<3>{.osamp = 1.3f}, traj, nC, &basis);
  Cx5  x(grid->ishape), yx(grid->ishape);
  Cx3  y(grid->oshape), xy(grid->oshape);
  x.setRandom();
  y.setRandom();
  xy = grid->forward(x);
  yx = grid->adjoint(y);
  auto const xx = Dot<false>(x, yx);
  auto const yy = Dot<false>(xy, y);
  CHECK(std::abs((yy - xx) / (yy + xx)) == Approx(0).margin(1.e-5));

  // Same as gridding each channel and basis vector on its own, without a basis
  auto      grid1 = TOps::Grid<3>::Make(GridOpts<3>{.osamp = 1.3f}, traj, 1);
  Sz5 const sz1 = AddBack(FirstN<3>(grid->ishape), 1, 1);
  Cx3       ref(grid->oshape);
  ref.setZero();
  for (Index ic = 0; ic < nC; ic++) {
    for (Index ib = 0; ib < nB; ib++) {
      Cx5 const x1 = x.slice(Sz5{0, 0, 0, ib, ic}, sz1);
      Cx3 const y1 = grid1->forward(x1);
      for (Index it = 0; it < nT; it++) {
        for (Index is = 0; is < nS; is++) {
          ref(ic, is, it) += y1(0, is, it) * basis.entry(ib, is, it);
        }
      }
    }
  }
  Cx3 const diff = xy - ref;
  CHECK(Norm<false>(diff) / Norm<false>(ref) == Approx(0).margin(1.e-5));
}

TEST_CASE("GridB", "[op]")
{
  Threads::SetGlobalThreadCount(1);
  Index const M = 6;
  auto const  matrix = Sz1{M};
  Re3         points(1, 6, 1);
  points.setZero();
  points(0, 0, 0) = -3.f;
  points(0, 1, 0) = -2.f;
  points(0, 2, 0) = -1.f;
  points(0, 3, 0) = 0;
  points(0, 4, 0) = 1.f;
  points(0, 5, 0) = 2.f;
  TrajectoryN<1> const traj(points, matrix);

  Basis basis(2, 6, 1);
  basis.B.setZero();
  basis.B(0, 0, 0) = 1.f;
  basis.B(0, 1, 0) = 1.f;
  basis.B(0, 2, 0) = 1.f;
  basis.B(1, 3, 0) = 1.f;
  basis.B(1, 4, 0) = 1.f;
  basis.B(1, 5, 0) = 1.f;
  using GType = TOps::Grid<1, rl::TopHat<1>>;
  auto grid = GType::Make(GridOpts<1>{.osamp = 1.f}, traj, 1, &basis);
  Cx3  noncart(grid->oshape);
  noncart.setConstant(1.f);
  Cx3 cart = grid->adjoint(noncart);
  INFO("GRID\n" << cart);
  CHECK(cart(0, 0, 0).real() == Approx(1.f).margin(1e-2f));
  CHECK(cart(1, 0, 0).real() == Approx(1.f).margin(1e-2f));
  CHECK(cart(2, 0, 0).real() == Approx(1.f).margin(1e-2f));
  CHECK(cart(3, 0, 0).real() == Approx(0.f).margin(1e-2f));
  CHECK(cart(4, 0, 0).real() == Approx(0.f).margin(1e-2f));
  CHECK(cart(5, 0, 0).real() == Approx(0.f).margin(1e-2f));
  CHECK(cart(0, 1, 0).real() == Approx(0.f).margin(1e-2f));
  CHECK(cart(1, 1, 0).real() == Approx(0.f).margin(1e-2f));
  CHECK(cart(2, 1, 0).real() == Approx(0.f).margin(1e-2f));
  CHECK(cart(3, 1, 0).real() == Approx(1.f).margin(1e-2f));
  CHECK(cart(4, 1, 0).real() == Approx(1.f).margin(1e-2f));
  CHECK(cart(5, 1, 0).real() == Approx(1.f).margin(1e-2f));
  Cx3 nc2 = grid->forward(cart);
  INFO("NC\n" << nc2);
  CHECK(Norm<false>(nc2 - noncart) == Approx(0.f).margin(1e-2f));
}

/*
 * The gridding skips the end taps of each axis whose kernel weight is exactly zero (Kernel::taps): the far tap of an
 * even-width kernel for a sample off the grid on that axis. Against sums over all taps of the full kernel tensor, for
 * samples on the grid on three, two, one and no axes, half a cell and a float's rounding away from a grid point, and
 * at the edges of the grid (wrapped taps).
 */
TEMPLATE_TEST_CASE("Grid3-Zero-Taps", "[op]", (ExpSemi<4>), (ExpSemi<6>), (ExpSemi<8>), (TopHat<1>))
{
  using KF = TestType;
  constexpr int FW = KF::FullWidth;
  Threads::SetGlobalThreadCount(GENERATE(1, 4));
  Index const M = 16, nC = 2, nB = 2;

  // Every combination of these offsets on the three axes, around grid points in the middle and at both edges
  std::vector<float> const offs{0.f, 0.5f, -0.5f, 0.25f, -0.25f, 2.e-6f, -2.e-6f, 0.4999f};
  Index const              nO = offs.size(), nS = nO * nO * nO, nT = 2;
  float const              centres[5] = {0.f, -8.f, 7.f, 3.f, -5.f};
  Re3                      points(3, nS, nT);
  points.setRandom();
  points = points * (0.5f * M); // Trace 1: anywhere on the grid
  for (Index i2 = 0, is = 0; i2 < nO; i2++) {
    for (Index i1 = 0; i1 < nO; i1++) {
      for (Index i0 = 0; i0 < nO; i0++, is++) {
        points(0, is, 0) = centres[is % 5] + offs[i0];
        points(1, is, 0) = centres[(is / 5) % 5] + offs[i1];
        points(2, is, 0) = centres[(is / 25) % 5] + offs[i2];
      }
    }
  }
  TrajectoryN<3> const traj(points, Sz3{M, M, M});
  Basis                basis(nB, 1, nT);
  basis.B.setRandom();
  auto grid = TOps::Grid<3, KF>::Make(GridOpts<3>{.osamp = 1.f}, traj, nC, &basis);
  REQUIRE(grid->ishape == Sz5{M, M, M, nB, nC});

  Cx5 x(grid->ishape);
  Cx3 y(grid->oshape);
  x.setRandom();
  y.setRandom();
  Cx3 const ax = grid->forward(x);
  Cx5 const ahy = grid->adjoint(y);

  // Reference: all FW^3 taps of the full tensor, sample placement as Trajectory::toCoordLists
  std::fesetround(FE_TONEAREST);
  Eigen::Tensor<std::complex<double>, 3> axRef(grid->oshape);
  Eigen::Tensor<std::complex<double>, 5> ahyRef(grid->ishape);
  Re2                                    axAbs(nS, nT); // Sum of |terms| of a sample, the size its error is judged by
  axRef.setZero();
  ahyRef.setZero();
  axAbs.setZero();
  Index nValid = 0, nSkipping = 0, nFull = 0, wrongCount = 0, droppedNonZero = 0;
  double worstWeight = 0.;
  for (Index it = 0; it < nT; it++) {
    for (Index is = 0; is < nS; is++) {
      Eigen::Array3f const pt = traj.point(is, it).array(); // NaN if the trajectory discarded it (outside the matrix)
      Eigen::Array3f       k, ki;
      for (Index d = 0; d < 3; d++) {
        k[d] = pt[d] + M / 2.f;
        ki[d] = std::nearbyint(k[d]);
      }
      if ((pt != pt).any() || (ki < 0.f).any() || (ki >= (float)M).any()) { continue; } // Ignored by the operator
      nValid++;
      Eigen::Vector3f const off = (k - ki).matrix();
      auto const            kt = grid->kernel(off);
      auto const            taps = grid->kernel.taps(off);
      Index                 kept = 1;
      for (Index d = 0; d < 3; d++) {
        kept *= taps.hi[d] - taps.lo[d];
        // An even width is evaluated on W + 1 taps, and needs all of them only on the grid
        Index const expected = (FW == KF::Width + 1 && off[d] != 0.f) ? KF::Width : FW;
        if (taps.hi[d] - taps.lo[d] != expected) { wrongCount++; }
      }
      if (kept < FW * FW * FW) { nSkipping++; }
      if (kept == FW * FW * FW) { nFull++; }
      for (Index i2 = 0; i2 < FW; i2++) {
        for (Index i1 = 0; i1 < FW; i1++) {
          for (Index i0 = 0; i0 < FW; i0++) {
            float const w = kt(i0, i1, i2);
            bool const  in = i0 >= taps.lo[0] && i0 < taps.hi[0] && i1 >= taps.lo[1] && i1 < taps.hi[1] && i2 >= taps.lo[2] &&
                            i2 < taps.hi[2];
            if (in) {
              worstWeight = std::max(worstWeight, std::abs((double)taps.k[0][i0] * taps.k[1][i1] * taps.k[2][i2] - w) / kt(FW / 2, FW / 2, FW / 2));
            } else if (w != 0.f) {
              droppedNonZero++;
            }
            Index const g0 = Wrap<Index>((Index)ki[0] + i0 - FW / 2, M), g1 = Wrap<Index>((Index)ki[1] + i1 - FW / 2, M),
                        g2 = Wrap<Index>((Index)ki[2] + i2 - FW / 2, M);
            for (Index ib = 0; ib < nB; ib++) {
              std::complex<double> const b = basis.entry(ib, is, it);
              for (Index ic = 0; ic < nC; ic++) {
                std::complex<double> const t = (double)w * b * std::complex<double>(x(g0, g1, g2, ib, ic));
                axRef(ic, is, it) += t;
                axAbs(is, it) += std::abs(t);
                ahyRef(g0, g1, g2, ib, ic) += (double)w * std::conj(b) * std::complex<double>(y(ic, is, it));
              }
            }
          }
        }
      }
    }
  }
  CHECK(nValid > nS / 2);
  CHECK(wrongCount == 0);
  CHECK(droppedNonZero == 0); // Only exact zeros are left out
  CHECK(worstWeight < 1.e-6);  // The separable weights are the tensor's
  if (FW > 1) {
    CHECK(nSkipping > nS / 2); // Both kinds of sample are in the test
    CHECK(nFull >= 1);
  }

  // Forward, sample by sample: a missing plane of taps of one sample must not hide among the others
  double worst = 0.;
  for (Index it = 0; it < nT; it++) {
    for (Index is = 0; is < nS; is++) {
      if (axAbs(is, it) == 0.f) { // Ignored samples stay zero
        for (Index ic = 0; ic < nC; ic++) {
          if (ax(ic, is, it) != Cx(0.f)) { worst = 1.; }
        }
        continue;
      }
      for (Index ic = 0; ic < nC; ic++) {
        worst = std::max(worst, std::abs(std::complex<double>(ax(ic, is, it)) - axRef(ic, is, it)) / axAbs(is, it));
      }
    }
  }
  CHECK(worst < 2.e-6);
  // Adjoint, grid point by grid point against the largest value
  double worstAdj = 0., maxAdj = 0.;
  for (Index ii = 0; ii < ahy.size(); ii++) {
    worstAdj = std::max(worstAdj, std::abs(std::complex<double>(ahy.data()[ii]) - ahyRef.data()[ii]));
    maxAdj = std::max(maxAdj, std::abs(ahyRef.data()[ii]));
  }
  CHECK(worstAdj / maxAdj < 2.e-6);
}
