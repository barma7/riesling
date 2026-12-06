#pragma once

#include "snufft.hpp"

#include <functional>
#include <memory>
#include <string>
#include <vector>

/*
 * PDHG with all of its vectors on a CUDA device (rl/gpu/pdhg.cu). Plain C++ interface, like snufft.hpp.
 *
 * min_x D(Ax - b) + Σ_i g_i(T_i x): the data term D through the operator's fused dual step (SNUFFT::dataDualD), the
 * regularizers g_i(T_i x) as the CPU's (riesling/regularizers.cpp): the same transforms (rl/op/grad.cpp, scaled the
 * same way, circular boundaries) and the same conjugate proxes (rl/prox). With TGV the unknowns are [x; v].
 *
 * Layout: x is (nx, ny, nz, nB, nT), the first dimension fastest; v and the transforms' outputs add a last dimension of
 * G components (6D: nx, ny, nz, nB, nT, G), as the CPU tensors.
 */
namespace rl::gpu {

enum class Transform : int
{
  Identity, // T x = x (G = 1)
  Grad,     // ∇x over the three spatial dimensions (TOps::Grad<5, 3>, G = 3)
  GradT,    // Difference along the time dimension (TOps::Grad<5, 1> on dimension 4, G = 1)
  TGV1,     // ∇x - v (G = 3)
  TGV2,     // Symmetrized gradient of v (TOps::GradVec<6, 3>, G = 6)
  Lap,      // Isotropic 27-point Laplacian at the interior points (TOps::IsoΔ3D<5>, G = 1; --tv2)
  TGV1G     // D (∇x - v), D = I - ξ ξᵀ per voxel with the guide field ξ (PDHGSetup::guide): guided TGV (G = 3)
};

enum class ProxKind : int
{
  L1,  // λ|·|₁ (Proxs::L1)
  L1I, // λ|Im ·|₁ (Proxs::L1I)
  L2,  // λ Σ_blocks |·|₂ over the dimensions in normMask (Proxs::L2)
  LLR, // λ Σ_patches |·|_* over (nB, nT) (Proxs::LLR, λ already scaled as there)
  Wavelets // λ |W ·|₁, W the periodic Daubechies wavelet transform over waveDims (Proxs::L1Wavelets, TOps::Wavelets)
};

struct Term
{
  Transform T = Transform::Identity;
  ProxKind  P = ProxKind::L1;
  float     lambda = 0.f;
  unsigned  normMask = 0; // L2: bit d set = dimension d of the 6D shape is normed (only 3 = b, 4 = t, 5 = g)
  int       llrPatch = 5, llrWindow = 3;
  bool      llrShift = false; // Random window shift per application, as the CPU option
  float     norm2 = 1.f;      // Upper bound of λmax(T'T), for the step sizes
  float     normX = 1.f;      // Upper bounds of the norms of T's blocks on x and on v (TGV), for the per-term steps
  float     normV = 0.f;
  int       waveWidth = 6;    // Wavelets: 4, 6 or 8 coefficients
  unsigned  waveDims = 7u;    // Wavelets: bit d = transform along dimension d of (i, j, k, b, t)
};

struct PDHGSetup
{
  int64_t           nx = 0, ny = 0, nz = 0, nB = 1, nT = 1;
  bool              tgv = false; // Unknowns [x; v], v with 3 components
  std::vector<Term> terms;
  DataDual          data = DataDual::LS;
  int64_t           maxIts = 100;
  float             tol = 1.e-4f;  // Stop when |Δx| / |x| < tol
  float             lambdaE = 0.f; // λmax(Aᴴ W A); <= 0: estimate it (Lanczos on the device, 2% margin)
  int               lanczosIts = 24;
  float             ratio = 1.f;  // τ / σ (primal over dual step); στ = 1/L
  bool              termSteps = false; // Per-term steps (Pock & Chambolle 2011, block form) instead of σ, τ for all
  int64_t           checkEvery = 0; // > 0: primal and dual residuals every so many iterations, stop when both < tol
  bool              autoRatio = false; // Start ratio from the data, then adapt to (|x|/|y|)² at 50, 100, ... (RunPDHG)
  /* Guide field ξ of Transform::TGV1G terms (host): 3 nx ny nz reals, component d of voxel (i, j, k) at
   * i + nx (j + ny k) + nx ny nz d, |ξ| <= 1 per voxel (the caller checks). The same field for every basis image and time
   * point. The term penalises D (∇x - v) with D = I - ξ ξᵀ: the part of ∇x - v along ξ is penalised (1 - |ξ|²) times as
   * much, not at all for |ξ| = 1 (directional TV of Ehrhardt & Betcke 2016, on TGV's first term). Component d multiplies
   * the forward difference x[n + e_d] - x[n] of Transform::Grad. |D| <= 1, so the norm bounds of TGV1 hold.
   */
  std::shared_ptr<std::vector<float> const> guide;
  /* Coil sketching (RunPDHGSketch in pdhg.cu): sketchCoils > 0 estimates the gradient of the data term with that many
   * channels, the first sketchFixed of the data's (< 0: sketchCoils - 1) and random ±1 combinations of the others, around
   * the gradient with all channels taken every sketchIts iterations. Same problem, same solution; data term WLS only.
   * The data dual is then kept in the image domain (no k-space vectors on the device); sketchIts = 1 is the plain
   * iteration in that form. Residuals and stopping at the all-channel iterations only.
   */
  int      sketchCoils = 0;
  int      sketchFixed = -1;
  int64_t  sketchIts = 20;
  int64_t  sketchUntil = 0;      // Sketches during the first so many iterations only, all channels after (0: throughout)
  int64_t  sketchDraw = 0;       // A new sketch every so many iterations (0: after each all-channel iteration)
  bool     sketchNorm = true;    // Sketched maps scaled per voxel to the root-sum-of-squares of all the maps
  unsigned sketchSeed = 1;
  int      sketchEig = 1;        // Sketches whose λmax(A_SᴴWA_S) is estimated for the step sizes (the largest counts)
  bool     sketchGap = false;    // Diagnosis: also log λmax(AᴴWA - 2 A_SᴴWA_S) and λmax(AᴴWA - A_SᴴWA_S) of those sketches
};

struct PDHGStatus
{
  int64_t it;
  float   normx, normdx;          // |[x; v]| and |Δ[x; v]| after the iteration
  float   primal = -1.f, dual = -1.f; // Relative residuals at check iterations (checkEvery), else -1
  // Check iterations only, for diagnosis: the parts of the above. dual² = dualData² + Σ dualTerms², relative to the same
  // |b|_W; the image x alone, without TGV's v
  float              dualData = -1.f;
  std::vector<float> dualTerms;
  float              normxx = -1.f, normdxx = -1.f;
};

// Size of the transform's output for an image of n = nx ny nz nB nT elements
auto TermRows(Transform const T, int64_t const n) -> int64_t;
// Device memory the solver allocates (bytes), beyond the operator's
auto PDHGDeviceBytes(PDHGSetup const &s, int64_t nC, int64_t nK) -> size_t;

/*
 * Runs PDHG. A: the operator of one time point (nx, ny, nz, nB images, nC channels); b: the data of each time point in
 * the operator's host layout (nC, nSamp, nTrace). x: the result (nx, ny, nz, nB, nT, host). After every iteration
 * status() is called (logging, stopping: return false to stop) and, every debugEvery iterations, debug() with the host
 * copy of [x; v] (nullptr: none). log() gets the step sizes and the estimate of λE.
 */
void RunPDHG(SNUFFT const                                        &A,
             PDHGSetup const                                     &s,
             std::vector<Cxf const *> const                      &b,
             Cxf                                                 *x,
             std::function<bool(PDHGStatus const &)> const        &status,
             std::function<void(int64_t, Cxf const *)> const     &debug,
             int64_t                                              debugEvery,
             std::function<void(std::string const &)> const      &log);

/*
 * Building blocks, exposed for the tests (device pointers). xh: [x; v] (v only with TGV), y: the term's dual.
 * TermDual: y = conj prox_σ(y + σ T xh) for L1, L1I and L2 terms; LLRDual: the same for LLR terms (identity transform),
 * both optionally adding |(y_old - y_new) / σ + T (xh - x)|² (the dual residual) to *res (device);
 * written to z (the patches overlap neighbouring windows, so not in place). TermAdjoint: X += Tᴴ y scaled by ax on the
 * x part and by av on the v part (TGV). xi: the guide field on the device (layout of PDHGSetup::guide), for TGV1G terms.
 */
void TermDual(Term const &t, PDHGSetup const &s, Cxf const *xh, Cxf *y, float sigma, Cxf const *x = nullptr,
              double *res = nullptr, float const *xi = nullptr);
void LLRDual(Term const &t, PDHGSetup const &s, Cxf const *xh, Cxf const *y, Cxf *z, float sigma, int const shift[3],
             Cxf const *x = nullptr, double *res = nullptr);
// Wavelets: y = Wᴴ clip_λ(W (y + σ xh)) in place; with res, yold must hold a copy of y from before (the residual)
void WaveletDual(Term const &t, PDHGSetup const &s, Cxf const *xh, Cxf *y, float sigma, Cxf const *x = nullptr,
                 Cxf const *yold = nullptr, double *res = nullptr);
// The transform itself (tests): forward or adjoint (inverse) in place
void WaveletTransform(Term const &t, PDHGSetup const &s, Cxf *y, bool adjoint);
void TermAdjoint(Term const &t, PDHGSetup const &s, Cxf const *y, Cxf *X, float ax, float av, float const *xi = nullptr);

} // namespace rl::gpu
