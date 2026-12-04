#include "rl/gpu/pdhg.hpp"
#include "rl/op/grad.hpp"
#include "rl/op/laplacian.hpp"
#include "rl/op/ops.hpp"
#include "rl/op/wavelets.hpp"
#include "rl/prox/l1-wavelets.hpp"
#include "rl/prox/llr.hpp"
#include "rl/prox/norms.hpp"
#include "rl/tensors.hpp"

#include <catch2/catch_approx.hpp>
#include <catch2/catch_test_macros.hpp>
#include <catch2/generators/catch_generators.hpp>

using namespace rl;
using namespace Catch;

/*
 * The GPU PDHG's regularizer steps against the CPU's: the dual step with the conjugate prox, y = prox*(y + σ T x̂), and
 * the primal step X += a Tᴴ y, for the transforms and proxes riesling/regularizers.cpp builds. Non-cubic sizes.
 */
namespace {
Index const nx = 12, ny = 10, nz = 8, nb = 2, nt = 3;
using Vector = Ops::Op::Vector;

auto RelDiff(Vector const &a, Vector const &b) -> float { return (a - b).norm() / b.norm(); }

struct Dev
{
  gpu::DeviceBuffer d;
  explicit Dev(Vector const &v)
    : d(v.size() * sizeof(Cx))
  {
    d.upload(v.data(), v.size() * sizeof(Cx));
  }
  auto p() const -> gpu::Cxf * { return d.as<gpu::Cxf>(); }
  auto get(Index const n) const -> Vector
  {
    Vector v(n);
    d.download(v.data(), n * sizeof(Cx));
    return v;
  }
};

auto Setup(bool const tgv) -> gpu::PDHGSetup
{
  gpu::PDHGSetup s;
  s.nx = nx, s.ny = ny, s.nz = nz, s.nB = nb, s.nT = nt;
  s.tgv = tgv;
  return s;
}
} // namespace

TEST_CASE("PDHG-GPU-terms", "[gpu]")
{
  Sz5 const   sh5{nx, ny, nz, nb, nt};
  Index const n = Product(sh5);
  auto        grad = TOps::Grad<5, 3>::Make(sh5, Sz3{0, 1, 2});
  auto        gradt = TOps::Grad<5, 1>::Make(sh5, Sz1{4});
  auto        gv = TOps::GradVec<6, 3>::Make(grad->oshape, Sz3{0, 1, 2});
  auto        ext_x = std::make_shared<Ops::Extract>(4 * n, 0, n);
  auto        ext_v = std::make_shared<Ops::Extract>(4 * n, n, 3 * n);
  auto        tgv1 = Ops::Sub(Ops::Mul(grad, ext_x), ext_v);
  auto        tgv2 = Ops::Mul(gv, ext_v);
  auto        lap = TOps::IsoΔ3D<5>::Make(sh5);

  auto const  T = GENERATE(gpu::Transform::Identity, gpu::Transform::Grad, gpu::Transform::GradT, gpu::Transform::TGV1,
                          gpu::Transform::TGV2, gpu::Transform::Lap);
  bool const  tgv = T == gpu::Transform::TGV1 || T == gpu::Transform::TGV2;
  Index const nX = tgv ? 4 * n : n;
  Ops::Op::Ptr F = T == gpu::Transform::Grad    ? Ops::Op::Ptr(grad)
                   : T == gpu::Transform::GradT ? Ops::Op::Ptr(gradt)
                   : T == gpu::Transform::TGV1  ? tgv1
                   : T == gpu::Transform::TGV2  ? tgv2
                   : T == gpu::Transform::Lap   ? Ops::Op::Ptr(lap)
                                                : Ops::Op::Ptr(nullptr);
  Index const  nY = F ? F->rows() : n;
  Index const  G = nY / n;
  Sz6 const    sh6{nx, ny, nz, nb, nt, G};
  INFO("transform " << int(T));

  Vector xh = Vector::Random(nX), y = Vector::Random(nY), X0 = Vector::Random(nX);
  float const σ = 0.37f, λ = 0.6f, a = -0.45f;
  Vector      u = y;
  if (F) {
    F->iforward(xh, u, σ);
  } else {
    u += σ * xh;
  }

  auto s = Setup(tgv);
  // Proxes: L1, L1I, L2 over b, g, b + g, t, b + t + g
  struct Case
  {
    gpu::ProxKind  P;
    unsigned       mask;
    Proxs::Prox::Ptr cpu;
  };
  std::vector<Case> cases{{gpu::ProxKind::L1, 0, Proxs::L1::Make(λ, nY)}, {gpu::ProxKind::L1I, 0, Proxs::L1I::Make(λ, nY)}};
  cases.push_back({gpu::ProxKind::L2, 1u << 3, Proxs::L2<6, 1>::Make(λ, sh6, Sz1{3})});
  cases.push_back({gpu::ProxKind::L2, 1u << 4, Proxs::L2<6, 1>::Make(λ, sh6, Sz1{4})});
  cases.push_back({gpu::ProxKind::L2, 1u << 3 | 1u << 4, Proxs::L2<6, 2>::Make(λ, sh6, Sz2{3, 4})});
  if (G > 1) {
    cases.push_back({gpu::ProxKind::L2, 1u << 5, Proxs::L2<6, 1>::Make(λ, sh6, Sz1{5})});
    cases.push_back({gpu::ProxKind::L2, 1u << 3 | 1u << 5, Proxs::L2<6, 2>::Make(λ, sh6, Sz2{3, 5})});
    cases.push_back({gpu::ProxKind::L2, 1u << 3 | 1u << 4 | 1u << 5, Proxs::L2<6, 3>::Make(λ, sh6, Sz3{3, 4, 5})});
  }
  for (auto const &c : cases) {
    INFO("prox " << int(c.P) << " mask " << c.mask);
    Vector e = u;
    c.cpu->conj(σ, e);
    gpu::Term const t{.T = T, .P = c.P, .lambda = λ, .normMask = c.mask};
    Dev             dx(xh), dy(y);
    gpu::TermDual(t, s, dx.p(), dy.p(), σ);
    CHECK(RelDiff(dy.get(nY), e) == Approx(0).margin(1.e-6));
  }

  // Primal step: X += a Tᴴ y
  Vector eX = X0;
  if (F) {
    F->iadjoint(y, eX, a);
  } else {
    eX += a * y;
  }
  gpu::Term const t{.T = T};
  Dev             dX(X0), dy(y);
  gpu::TermAdjoint(t, s, dy.p(), dX.p(), a, a);
  CHECK(RelDiff(dX.get(nX), eX) == Approx(0).margin(1.e-6));
}

TEST_CASE("PDHG-GPU-LLR", "[gpu]")
{
  Sz5 const   sh5{nx, ny, nz, nb, nt};
  Index const n = Product(sh5);
  Index const patch = GENERATE(3, 5), window = GENERATE(1, 3);
  if (window > patch) { return; }
  INFO("patch " << patch << " window " << window);
  float const σ = 0.37f;
  Vector      xh = Vector::Random(n), y = Vector::Random(n);
  // λ (scaled by the CPU prox as there) in the range of the singular values, so some are clipped and some not
  Proxs::LLR<5> cpu(0.08f, patch, window, false, sh5);
  Vector        e = y + σ * xh;
  cpu.conj(σ, e);
  gpu::Term const t{.T = gpu::Transform::Identity, .P = gpu::ProxKind::LLR, .lambda = cpu.λ, .llrPatch = int(patch),
                    .llrWindow = int(window)};
  Dev       dx(xh), dy(y), dz(Vector::Zero(n));
  int const shift[3] = {0, 0, 0};
  gpu::LLRDual(t, Setup(false), dx.p(), dy.p(), dz.p(), σ, shift);
  Vector const r = dz.get(n);
  INFO("scaled λ " << cpu.λ << " |u| " << (y + σ * xh).norm() << " |e| " << e.norm());
  CHECK((e - (y + σ * xh)).norm() > 1.e-2f * e.norm()); // The projection did clip
  CHECK(RelDiff(r, e) == Approx(0).margin(2.e-6));
}

TEST_CASE("PDHG-GPU-wavelets", "[gpu]")
{
  Sz5 const   sh5{nx, ny, nz, nb, nt};
  Index const n = Product(sh5);
  Index const width = GENERATE(4, 6, 8);
  bool const  withB = GENERATE(false, true); // Also transform dimension 3 (b, size 2: no level of 4 or more)
  std::vector<Index> dims{0, 1, 2};
  if (withB) { dims.push_back(3); }
  INFO("width " << width << " dims " << dims.size());
  unsigned mask = 0;
  for (auto const d : dims) {
    mask |= 1u << d;
  }
  gpu::Term const t{.T = gpu::Transform::Identity, .P = gpu::ProxKind::Wavelets, .lambda = 0.6f, .waveWidth = int(width),
                    .waveDims = mask};
  auto const      s = Setup(false);

  // The transform and its adjoint
  TOps::Wavelets<5> W(sh5, width, dims);
  Vector const      v = Vector::Random(n);
  Dev               dv(v);
  gpu::WaveletTransform(t, s, dv.p(), false);
  CHECK(RelDiff(dv.get(n), W.forward(v)) == Approx(0).margin(1.e-6));
  Dev dw(v);
  gpu::WaveletTransform(t, s, dw.p(), true);
  CHECK(RelDiff(dw.get(n), W.adjoint(v)) == Approx(0).margin(1.e-6));

  // Dual step with the conjugate prox
  float const σ = 0.37f;
  Vector      xh = Vector::Random(n), y = Vector::Random(n);
  Vector      e = y + σ * xh;
  Proxs::L1Wavelets(t.lambda, sh5, width, dims).conj(σ, e);
  Dev dx(xh), dy(y);
  gpu::WaveletDual(t, s, dx.p(), dy.p(), σ);
  CHECK((e - (y + σ * xh)).norm() > 1.e-2f * e.norm()); // The clip did act
  CHECK(RelDiff(dy.get(n), e) == Approx(0).margin(1.e-6));
}

/*
 * Guided TGV (Transform::TGV1G): T [x; v] = D (∇x - v), D = I - ξ ξᵀ per voxel, the same ξ for every basis image and time
 * point. Against the CPU's ∇x - v with D applied here; the adjoint by the dot test; ξ = 0 against the plain term.
 */
TEST_CASE("PDHG-GPU-guided-TGV", "[gpu]")
{
  Sz5 const   sh5{nx, ny, nz, nb, nt};
  Index const n = Product(sh5), N = nx * ny * nz, nX = 4 * n, nY = 3 * n;
  Sz6 const   sh6{nx, ny, nz, nb, nt, 3};
  auto        grad = TOps::Grad<5, 3>::Make(sh5, Sz3{0, 1, 2});
  auto        ext_x = std::make_shared<Ops::Extract>(4 * n, 0, n);
  auto        ext_v = std::make_shared<Ops::Extract>(4 * n, n, 3 * n);
  auto        tgv1 = Ops::Sub(Ops::Mul(grad, ext_x), ext_v);

  // ξ: random directions with |ξ| in [0, 1]; a third of the voxels exactly 0, a third exactly unit length
  Eigen::VectorXf xi = Eigen::VectorXf::Random(3 * N);
  for (Index v = 0; v < N; v++) {
    Eigen::Vector3f q(xi[v], xi[N + v], xi[2 * N + v]);
    float const     len = v % 3 == 0 ? 0.f : (v % 3 == 1 ? 1.f : 0.5f * (1.f + Eigen::VectorXf::Random(1)[0]));
    q = q.normalized() * len;
    xi[v] = q[0], xi[N + v] = q[1], xi[2 * N + v] = q[2];
  }
  gpu::DeviceBuffer dxi(3 * N * sizeof(float));
  dxi.upload(xi.data(), 3 * N * sizeof(float));
  auto const D = [&](Vector const &e) { // D e, e of shape sh6
    Vector r(nY);
    for (Index bt = 0; bt < nb * nt; bt++) {
      for (Index v = 0; v < N; v++) {
        Index const at = v + N * bt;
        Cx const    s = xi[v] * e[at] + xi[N + v] * e[n + at] + xi[2 * N + v] * e[2 * n + at];
        for (Index d = 0; d < 3; d++) {
          r[d * n + at] = e[d * n + at] - xi[d * N + v] * s;
        }
      }
    }
    return r;
  };

  Vector const xh = Vector::Random(nX), x = Vector::Random(nX), y = Vector::Random(nY), X0 = Vector::Random(nX);
  float const  σ = 0.37f, λ = 0.6f, a = -0.45f, av = 0.8f;
  auto const   s = Setup(true);
  Vector const Txh = D(tgv1->forward(xh));
  Vector const u = y + σ * Txh;

  SECTION("Dual step and residual")
  {
    struct Case
    {
      gpu::ProxKind    P;
      unsigned         mask;
      Proxs::Prox::Ptr cpu;
    };
    std::vector<Case> cases{{gpu::ProxKind::L1, 0, Proxs::L1::Make(λ, nY)},
                            {gpu::ProxKind::L2, 1u << 3, Proxs::L2<6, 1>::Make(λ, sh6, Sz1{3})},
                            {gpu::ProxKind::L2, 1u << 5, Proxs::L2<6, 1>::Make(λ, sh6, Sz1{5})},
                            {gpu::ProxKind::L2, 1u << 3 | 1u << 5, Proxs::L2<6, 2>::Make(λ, sh6, Sz2{3, 5})}};
    for (auto const &c : cases) {
      INFO("prox " << int(c.P) << " mask " << c.mask);
      Vector e = u;
      c.cpu->conj(σ, e);
      gpu::Term const t{.T = gpu::Transform::TGV1G, .P = c.P, .lambda = λ, .normMask = c.mask};
      Dev             dx(xh), dy(y), dxo(x);
      gpu::DeviceBuffer dres(sizeof(double));
      dres.zero();
      gpu::TermDual(t, s, dx.p(), dy.p(), σ, dxo.p(), dres.as<double>(), dxi.as<float>());
      CHECK(RelDiff(dy.get(nY), e) == Approx(0).margin(1.e-6));
      // Dual residual |(y_old - y_new) / σ + T (x̂ - x)|² with the guided T
      double res = 0.;
      dres.download(&res, sizeof(double));
      Vector const r = (y - e) / σ + D(tgv1->forward(Vector(xh - x)));
      CHECK(res == Approx(double(r.squaredNorm())).epsilon(1.e-5));
      CHECK_THROWS(gpu::TermDual(t, s, dx.p(), dy.p(), σ)); // No field
    }
  }

  SECTION("Adjoint")
  {
    gpu::Term const t{.T = gpu::Transform::TGV1G};
    // Against the CPU: X += Tᴴ y = [∇ᴴ; -I] D y, scaled by a on x and av on v
    Vector       eX = X0;
    Vector const TH = tgv1->adjoint(D(y));
    eX.head(n) += a * TH.head(n);
    eX.tail(3 * n) += av * TH.tail(3 * n);
    Dev dX(X0), dy(y);
    gpu::TermAdjoint(t, s, dy.p(), dX.p(), a, av, dxi.as<float>());
    CHECK(RelDiff(dX.get(nX), eX) == Approx(0).margin(1.e-6));

    // Dot test on the device operators alone: <T x, y> = <x, Tᴴ y>. T x from the dual step from y = 0 with σ = 1 and a
    // radius the prox never reaches
    gpu::Term const big{.T = gpu::Transform::TGV1G, .P = gpu::ProxKind::L1, .lambda = 1.e9f};
    Dev             dx(xh), dT(Vector::Zero(nY)), dA(Vector::Zero(nX));
    gpu::TermDual(big, s, dx.p(), dT.p(), 1.f, nullptr, nullptr, dxi.as<float>());
    gpu::TermAdjoint(t, s, dy.p(), dA.p(), 1.f, 1.f, dxi.as<float>());
    Eigen::VectorXcd const Tx = dT.get(nY).cast<std::complex<double>>(), yd = y.cast<std::complex<double>>();
    Eigen::VectorXcd const THy = dA.get(nX).cast<std::complex<double>>(), xd = xh.cast<std::complex<double>>();
    std::complex<double> const lhs = yd.dot(Tx), rhs = THy.dot(xd); // <y, T x>, <Tᴴ y, x>
    INFO("<y, Tx> " << lhs << " <Tᴴy, x> " << rhs);
    CHECK(std::abs(lhs - rhs) / std::abs(lhs) < 1.e-5);
    CHECK(std::abs(lhs) > 1.); // Not a comparison of two zeros
  }

  SECTION("Zero field is the plain term")
  {
    gpu::DeviceBuffer dz(3 * N * sizeof(float));
    dz.zero();
    for (auto const P : {gpu::ProxKind::L1, gpu::ProxKind::L2}) {
      gpu::Term const tg{.T = gpu::Transform::TGV1G, .P = P, .lambda = λ, .normMask = 1u << 3 | 1u << 5};
      gpu::Term const tp{.T = gpu::Transform::TGV1, .P = P, .lambda = λ, .normMask = 1u << 3 | 1u << 5};
      Dev             dx(xh), dyg(y), dyp(y);
      gpu::TermDual(tg, s, dx.p(), dyg.p(), σ, nullptr, nullptr, dz.as<float>());
      gpu::TermDual(tp, s, dx.p(), dyp.p(), σ);
      CHECK((dyg.get(nY) - dyp.get(nY)).cwiseAbs().maxCoeff() == 0.f);
    }
    Dev dXg(X0), dXp(X0), dy(y);
    gpu::TermAdjoint({.T = gpu::Transform::TGV1G}, s, dy.p(), dXg.p(), a, av, dz.as<float>());
    gpu::TermAdjoint({.T = gpu::Transform::TGV1}, s, dy.p(), dXp.p(), a, av);
    CHECK((dXg.get(nX) - dXp.get(nX)).cwiseAbs().maxCoeff() == 0.f);
  }

  SECTION("Unit field removes the component along ξ")
  {
    // x a ramp along i, v = 0, ξ = e_i everywhere: T x = 0 although ∇x is not
    Eigen::VectorXf xu = Eigen::VectorXf::Zero(3 * N);
    xu.head(N).setOnes();
    gpu::DeviceBuffer du(3 * N * sizeof(float));
    du.upload(xu.data(), 3 * N * sizeof(float));
    Vector ramp = Vector::Zero(nX);
    for (Index e = 0; e < n; e++) {
      ramp[e] = Cx(float(e % nx), 0.5f * float(e % nx));
    }
    gpu::Term const big{.T = gpu::Transform::TGV1G, .P = gpu::ProxKind::L1, .lambda = 1.e9f};
    gpu::Term const bigP{.T = gpu::Transform::TGV1, .P = gpu::ProxKind::L1, .lambda = 1.e9f};
    Dev             dx(ramp), dg(Vector::Zero(nY)), dp(Vector::Zero(nY));
    gpu::TermDual(big, s, dx.p(), dg.p(), 1.f, nullptr, nullptr, du.as<float>());
    gpu::TermDual(bigP, s, dx.p(), dp.p(), 1.f);
    CHECK(dg.get(nY).norm() == Approx(0).margin(1.e-6));
    CHECK(dp.get(nY).norm() > 1.f);
  }
}
