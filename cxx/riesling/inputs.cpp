#include "inputs.hpp"

#include "rl/basis/basis.hpp"
#include "rl/io/hd5.hpp"
#include "rl/log/log.hpp"
#include "rl/sys/threads.hpp"
#include "rl/tensors.hpp"

#include <algorithm>
#include <cstdlib>

using namespace rl;

template <int ND> CoreArgs<ND>::CoreArgs(args::Subparser &parser)
  : iname(parser, "FILE", "Input HD5 file")
  , oname(parser, "FILE", "Output HD5 file")
  , dset(parser, "D", "Dataset name", {"dset", 'd'}, HD5::Keys::Data)
  , basisFile(parser, "B", "Read basis from file", {"basis", 'b'})
  , matrix(parser, "M", "Override matrix size", {"matrix", 'm'}, Sz<ND>())
  , residual(parser, "R", "Output k-space residual", {"resid", 'r'})
{
}

template struct CoreArgs<2>;
template struct CoreArgs<3>;

template <int ND> GridArgs<ND>::GridArgs(args::Subparser &parser)
  : fov(parser, "FOV", "Grid FoV in mm (x,y,z)", {"fov", 'f'}, Eigen::Array<float, ND, 1>::Zero())
  , osamp(parser, "O", "Grid oversampling factor (1.3)", {"osamp", 'o'}, 1.3f)
  , tophat(parser, "T", "Use a top hat (NN) kernel", {"tophat"})
  , kW(parser, "W", "ExpSemi kernel width", {"kwidth"}, 4)
{
}

template <int ND> auto GridArgs<ND>::Get() -> rl::GridOpts<ND>
{
  return typename rl::GridOpts<ND>{.fov = fov.Get(), .osamp = osamp.Get(), .tophat = tophat.Get(), .kW = kW.Get()};
}

template struct GridArgs<2>;
template struct GridArgs<3>;

ReconArgs::ReconArgs(args::Subparser &parser)
  : decant(parser, "D", "Direct Virtual Coil (SENSE via convolution)", {"decant"})
  , lowmem(parser, "L", "Low memory mode", {"lowmem", 'l'})
  , gpu(parser, "G", "SENSE + NUFFT on a CUDA GPU (3D, one slab)", {"gpu"})
{
}

auto ReconArgs::Get() -> rl::ReconOpts
{
  return rl::ReconOpts{.decant = decant.Get(), .lowmem = lowmem.Get(), .gpu = gpu.Get()};
}

PreconArgs::PreconArgs(args::Subparser &parser)
  : noBasis(parser, "N", "Ignore the temporal basis when generating weights", {"precon-no-basis"})
  , type(parser, "P", "Preconditioner (none/single/multi/filename)", {"precon", 'p'}, "single")
  , λ(parser, "λ", "Preconditioner regularization (0)", {"precon-l"}, 0.f)
{
}

auto PreconArgs::Get() -> rl::PreconOpts { return rl::PreconOpts{.type = type.Get(), .λ = λ.Get(), .basis = !noBasis.Get()}; }

LSMRArgs::LSMRArgs(args::Subparser &parser)
  : its(parser, "N", "Max iterations (4)", {"max-its", 'i'}, 4)
  , atol(parser, "A", "Tolerance on A (1e-6)", {"atol"}, 1.e-6f)
  , btol(parser, "B", "Tolerance on b (1e-6)", {"btol"}, 1.e-6f)
  , ctol(parser, "C", "Tolerance on cond(A) (1e-6)", {"ctol"}, 1.e-6f)
  , λ(parser, "λ", "Tikhonov parameter (default 0)", {"lambda"}, 0.f)
{
}

auto LSMRArgs::Get() -> rl::LSMR::Opts
{
  return rl::LSMR::Opts{.imax = its.Get(), .aTol = atol.Get(), .bTol = btol.Get(), .cTol = ctol.Get(), .λ = λ.Get()};
}

PDHGArgs::PDHGArgs(args::Subparser &parser)
  : adaptive(parser, "A", "Adaptive step sizes", {"adaptive"})
  , lad(parser, "L", "Least Absolute Deviations, PDHG only", {"lad", 'l'})
  , weighted(parser, "W", "PDHG: weight the data term by the k-space weights (ADMM's objective), not only the dual steps",
             {"pdhg-weighted"})
  , its(parser, "N", "Max iterations (128)", {"max-its", 'i'}, 128)
  , check(parser, "N", "PDHG: residuals every N iterations, stop when both < --pdhg-tol (0: off; GPU only)", {"pdhg-check"}, 0)
  , tol(parser, "B", "PDHG: stop when |Δx|/|x| < tol, with --pdhg-check when both relative residuals are (1e-4; 0: never)",
        {"pdhg-tol", 't'}, 1.e-4f)
  , λE(parser, "λE", "Max eigenvalue of the preconditioned encoding operator (default: estimated)", {"lambda-E", 'e'}, 0.f)
  , ratio(parser, "R", "PDHG: primal over dual step size, τ/σ (default 1; στ = 1/L either way)", {"pdhg-ratio"}, 1.f)
  , autoRatio(parser, "A", "PDHG: choose τ/σ automatically (from the data, then from the iterates); overrides --pdhg-ratio",
              {"pdhg-auto-ratio"})
  , termSteps(parser, "T", "PDHG: per-term step sizes (Pock & Chambolle 2011) instead of one σ and τ; GPU only",
              {"pdhg-term-steps"})
  , sketch(parser, "C", "PDHG: coil sketching, the data term's gradient from C channels (the first C-1 of the data and a "
                        "random combination of the others) around an all-channel gradient every --sketch-its iterations; "
                        "same problem. GPU, --pdhg-weighted, PCA-compressed data (0: off)",
           {"sketch"}, 0)
  , sketchFixed(parser, "V", "Coil sketching: channels kept as they are (default: all but one)", {"sketch-fixed"}, -1)
  , sketchIts(parser, "N", "Coil sketching: all channels every N iterations (20; 1: always, the plain iteration)",
              {"sketch-its"}, 20)
  , sketchDraw(parser, "M", "Coil sketching: a new random combination every M iterations (0: after each all-channel one)",
               {"sketch-redraw"}, 0)
  , sketchSeed(parser, "S", "Coil sketching: seed of the random combinations (1)", {"sketch-seed"}, 1)
  , sketchEig(parser, "N", "Coil sketching: sketches whose largest eigenvalue can raise the one for the step sizes (1)",
              {"sketch-eig"}, 1)
  , sketchUntil(parser, "N", "Coil sketching: sketch during the first N iterations only, all channels after (0: throughout)",
                {"sketch-until"}, 0)
  , sketchNoNorm(parser, "", "Coil sketching: do not scale the sketched maps to the root-sum-of-squares of all the maps",
                 {"sketch-no-norm"})
  , sketchGap(parser, "", "Coil sketching: log how far the sketched curvature is below the full one (--sketch-eig sketches)",
              {"sketch-gap"})
{
}

auto PDHGArgs::Get() -> rl::PDHG::Opts
{
  if (lad && weighted) { throw rl::Log::Failure("PDHG", "--lad and --pdhg-weighted exclude each other"); }
  if (!(ratio.Get() > 0.f)) { throw rl::Log::Failure("PDHG", "--pdhg-ratio must be positive"); }
  return rl::PDHG::Opts{
    .adaptive = adaptive, .lad = lad, .weighted = weighted, .imax = its.Get(), .tol = tol.Get(), .λE = λE.Get(),
    .ratio = ratio.Get(), .checkEvery = check.Get(), .termSteps = termSteps, .autoRatio = autoRatio,
    .sketchCoils = sketch.Get(), .sketchFixed = sketchFixed.Get(), .sketchIts = sketchIts.Get(),
    .sketchDraw = sketchDraw.Get(), .sketchSeed = sketchSeed.Get(), .sketchEig = sketchEig.Get(),
    .sketchUntil = sketchUntil.Get(),
    .sketchNorm = !sketchNoNorm, .sketchGap = sketchGap};
}

ADMMArgs::ADMMArgs(args::Subparser &parser)
  : in_its0(parser, "ITS", "Initial inner iterations (12)", {"max-its0"}, 12)
  , in_its1(parser, "ITS", "Subsequent inner iterations (12)", {"max-its1"}, 12)
  , atol(parser, "A", "Tolerance on A", {"atol"}, 1.e-6f)
  , btol(parser, "B", "Tolerance on b", {"btol"}, 1.e-6f)
  , ctol(parser, "C", "Tolerance on cond(A)", {"ctol"}, 1.e-6f)
  , out_its(parser, "ITS", "ADMM max iterations (64)", {"max-outer-its"}, 64)
  , ρ(parser, "ρ", "ADMM starting penalty parameter ρ (default 1)", {"rho"}, 1.f)
  , ε(parser, "ε", "ADMM convergence tolerance (1e-3)", {"eps"}, 1.e-3f)
  , μ(parser, "μ", "Residual balancing tolerance (default 10)", {"mu"}, 10.f)
  , τ(parser, "τ", "Residual balancing ratio limit (default 10)", {"tau"}, 10.f)
  , ɑ(parser, "ɑ", "Over-relaxation parameter (choose 1<ɑ<2)", {"alpha"}, 0.f)
  , inner(parser, "S", "ADMM x-update solver (cg/lsmr, default cg)", {"admm-inner"}, "cg")
{
}

auto ADMMArgs::Get() -> rl::ADMM::Opts
{
  if (inner.Get() != "lsmr" && inner.Get() != "cg") {
    throw rl::Log::Failure("ADMM", "--admm-inner must be lsmr or cg, not {}", inner.Get());
  }
  return rl::ADMM::Opts{.iters0 = in_its0.Get(),
                        .iters1 = in_its1.Get(),
                        .aTol = atol.Get(),
                        .bTol = btol.Get(),
                        .cTol = ctol.Get(),
                        .outerLimit = out_its.Get(),
                        .ε = ε.Get(),
                        .ρ = ρ.Get(),
                        .balance = !ρ,
                        .μ = μ.Get(),
                        .τmax = τ.Get(),
                        .ɑ = ɑ.Get(),
                        .cg = inner.Get() == "cg"};
}

template <int ND> SENSEArgs<ND>::SENSEArgs(args::Subparser &parser)
  : type(parser, "T", "SENSE type (auto/file.h5)", {"sense", 's'}, "auto")
  , tp(parser, "T", "SENSE calibration timepoint (first)", {"sense-tp"}, 0)
  , kWidth(parser, "K", "SENSE kernel width (10)", {"sense-width"}, 10)
  , its(parser, "I", "SENSE recon max iterations (8)", {"sense-its"}, 8)
  , res(parser, "R", "SENSE calibration res (6,6,6)", {"sense-res"}, Eigen::Array<float, ND, 1>::Constant(6.f))
  , l(parser, "L", "SENSE Sobolev parameter (4)", {"sense-l"}, 4.f)
  , λ(parser, "L", "SENSE Regularization (1e-4)", {"sense-lambda"}, 1.e-4f)
  , renorm(parser, "N", "SENSE Renormalization (RSS/none)", {"sense-renorm"}, SENSE::NormMap, SENSE::Normalization::RSS)
{
}

template <int ND> auto SENSEArgs<ND>::Get() -> rl::SENSE::Opts<ND>
{
  return rl::SENSE::Opts<ND>{.type = type.Get(),
                             .tp = tp.Get(),
                             .kWidth = kWidth.Get(),
                             .its = its.Get(),
                             .res = res.Get(),
                             .l = l.Get(),
                             .λ = λ.Get(),
                             .renorm = renorm.Get()};
}

template struct SENSEArgs<2>;
template struct SENSEArgs<3>;

f0Args::f0Args(args::Subparser &parser)
  : τ0(parser, "τ", "ACQ start time", {"t0"})
  , τacq(parser, "τ", "Total ACQ time", {"tacq"})
  , Nτ(parser, "N", "Number of timesteps for f0 correction", {"Nt"})
{
}

auto f0Args::Get() -> rl::f0Opts { return rl::f0Opts{.τ0 = τ0.Get(), .τacq = τacq.Get(), .Nτ = Nτ.Get()}; }
