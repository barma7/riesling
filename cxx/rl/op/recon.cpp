#include "recon.hpp"

#include "compose.hpp"
#include "f0.hpp"
#include "loop.hpp"
#include "multiplex.hpp"
#include "ndft.hpp"
#include "nufft-decant.hpp"
#include "nufft-lowmem.hpp"
#include "nufft.hpp"
#include "reshape.hpp"
#include "sense-nufft-gpu.hpp"
#include "sense-nufft.hpp"
#include "sense.hpp"

namespace rl {

namespace {

template <int ND>
auto Single(GridOpts<ND> const &gridOpts, TrajectoryN<ND> const &traj, Index const nSlab, Index const nTime, Basis::CPtr b)
  -> TOps::TOp<5, 5>::Ptr
{
  auto nufft = TOps::MakeNUFFT<ND>(gridOpts, traj, 1, b);
  if constexpr (ND == 2) {
    auto                 ri = TOps::MakeReshapeInput(nufft, FirstN<3>(nufft->ishape));
    TOps::TOp<4, 4>::Ptr sliceLoop = TOps::MakeLoop<2, 3>(ri, nSlab);
    TOps::TOp<5, 5>::Ptr timeLoop = TOps::MakeLoop<4, 4>(sliceLoop, nTime);
    return timeLoop;
  } else {
    if (nSlab > 1) { throw Log::Failure("Recon", "Multislab and 1 channel not supported right now"); }
    auto ri = TOps::MakeReshapeInput(nufft, FirstN<4>(nufft->ishape));
    auto ro = TOps::MakeReshapeOutput(ri, AddBack(ri->oshape, 1));
    auto timeLoop = TOps::MakeLoop<4, 4>(ro, nTime);
    return timeLoop;
  }
}

auto LowmemSENSE(
  GridOpts<3> const &gridOpts, Trajectory const &traj, Index const nSlab, Index const nTime, Basis::CPtr b, Cx5 const &skern)
  -> TOps::TOp<5, 5>::Ptr
{
  auto nufft = TOps::NUFFTLowmem<3>::Make(gridOpts, traj, skern, b);
  if (nSlab > 1) {
    throw Log::Failure("Recon", "Lowmem and multislab not supported yet");
  } else {
    auto rn = TOps::MakeReshapeOutput(nufft, AddBack(nufft->oshape, 1));
    return TOps::MakeLoop<4, 4>(rn, nTime);
  }
}

auto Decant(
  GridOpts<3> const &gridOpts, Trajectory const &traj, Index const nSlab, Index const nTime, Basis::CPtr b, Cx5 const &skern)
  -> TOps::TOp<5, 5>::Ptr
{
  auto nufft = TOps::NUFFTDecant<3>::Make(gridOpts, traj, skern, b);
  if (nSlab > 1) {
    throw Log::Failure("Decant", "Not yet");
  } else {
    auto rn = TOps::MakeReshapeOutput(nufft, AddBack(nufft->oshape, 1));
    return TOps::MakeLoop<4, 4>(rn, nTime);
  }
  return nullptr;
}

// The SENSE-NUFFT operator on the GPU (one slab) for nTime time points: A, Aᴴ M A in one device pass (N), and G
void GPUOperators(GridOpts<3> const          &gridOpts,
                  Trajectory const           &traj,
                  Cx5 const                  &maps,
                  Basis::CPtr                 b,
                  TOps::TOp<5, 5>::Ptr const &M,
                  Index const                 nTime,
                  TOps::TOp<5, 5>::Ptr       &A,
                  TOps::TOp<5, 5>::Ptr       &N,
                  std::shared_ptr<TOps::SENSENUFFTGPU> &G)
{
  auto NS = TOps::MakeSENSENUFFTGPU(gridOpts, traj, maps, b, TOps::KSpaceWeights(M));
  auto NN = NS->normal();
  G = NS;
  if (nTime > 1) {
    A = TOps::MakeLoop<4, 4>(TOps::MakeReshapeOutput(NS, AddBack(NS->oshape, 1)), nTime);
    N = TOps::MakeLoop<4, 4>(NN, nTime);
  } else {
    auto NS2 = TOps::MakeReshapeOutput(NS, AddBack(NS->oshape, 1, 1));
    A = TOps::MakeReshapeInput(NS2, AddBack(NS2->ishape, 1));
    N = TOps::MakeReshapeOutput(TOps::MakeReshapeInput(NN, AddBack(NN->ishape, 1)), AddBack(NN->oshape, 1));
  }
}
} // namespace

template <int ND> Recon<ND>::Recon(ReconOpts const       &rOpts,
                                   PreconOpts const      &pOpts,
                                   GridOpts<ND> const    &gridOpts,
                                   SENSE::Opts<ND> const &senseOpts,
                                   TrajectoryN<ND> const &traj,
                                   Basis::CPtr            b,
                                   Cx5 const             &noncart)
{
  Index const nChan = noncart.dimension(0);
  Index const nSlab = noncart.dimension(3);
  Index const nTime = noncart.dimension(4);
  if (rOpts.gpu && (ND != 3 || nSlab > 1 || rOpts.decant || rOpts.lowmem)) {
    throw Log::Failure("Recon", "--gpu is only implemented for 3D recons with one slab, without --decant/--lowmem");
  }
  if constexpr (ND == 3) {
    if (rOpts.gpu && nChan == 1) {
      /* One channel on the GPU: the SENSE-NUFFT operator with one map of ones, i.e. the plain NUFFT, the same operator
       * as Single() on the CPU (to rounding). No SENSE options are used, as on the CPU, and the k-space weights are
       * those of Single(). The image keeps the phase of the data. */
      Log::Print("Recon", "1 channel: GPU operator with a map of ones (no SENSE)");
      M = MakeKSpacePrecon(pOpts, gridOpts, traj, b, 1, Sz2{nSlab, nTime});
      Cx5 maps(AddBack(traj.matrixForFOV(gridOpts.fov), 1, 1));
      maps.setConstant(Cx(1.f));
      GPUOperators(gridOpts, traj, maps, b, M, nTime, A, N, G);
      return;
    }
  }
  if (nChan == 1) {
    A = Single(gridOpts, traj, nSlab, nTime, b);
    M = MakeKSpacePrecon(pOpts, gridOpts, traj, b, 1, Sz2{nSlab, nTime});
  } else {
    auto const skern = SENSE::Choose(senseOpts, gridOpts, traj, noncart);
    if (rOpts.decant) {
      if constexpr (ND == 2) {
        throw(Log::Failure("recon", "DECANTER in 2D makes no SENSE (👏)"));
      } else {
        A = Decant(gridOpts, traj, nSlab, nTime, b, skern);
        M = MakeKSpacePrecon(pOpts, gridOpts, traj, b, nChan, Sz2{nSlab, nTime});
      }
    } else if (rOpts.lowmem) {
      if constexpr (ND == 2) {
        throw(Log::Failure("recon", "Lowmem in 2D not supported yet"));
      } else {
        A = LowmemSENSE(gridOpts, traj, nSlab, nTime, b, skern);
        M = MakeKSpacePrecon(pOpts, gridOpts, traj, b, nChan, Sz2{nSlab, nTime});
      }
    } else {
      if constexpr (ND == 2) {
        auto sense =
          TOps::MakeSENSE(SENSE::KernelsToMaps<ND>(skern, traj.matrixForFOV(gridOpts.fov), gridOpts.osamp), b ? b->nB() : 1);
        auto nufft = TOps::MakeNUFFT(gridOpts, traj, sense->nChannels(), b);
        auto slices = TOps::MakeLoop<2, 3>(nufft, nSlab);
        auto ss = TOps::MakeCompose(sense, slices);
        auto time = TOps::MakeLoop<4, 4>(ss, nTime);
        A = time;
        M = MakeKSpacePrecon(pOpts, gridOpts, traj, b, nChan, Sz2{nSlab, nTime});
      } else {
        if (nSlab > 1) {
          throw(Log::Failure("Recon", "Not supported right now"));
        } else {
          // Same operator as Compose(SENSEOp, NUFFT), without the channel images in between
          Cx5 const maps = SENSE::KernelsToMaps<ND>(skern, traj.matrixForFOV(gridOpts.fov), gridOpts.osamp);
          M = MakeKSpacePrecon(pOpts, gridOpts, traj, b, maps, Sz2{nSlab, nTime});
          if (rOpts.gpu) { // Same operator on the GPU, and Aᴴ M A in one device pass
            GPUOperators(gridOpts, traj, maps, b, M, nTime, A, N, G);
            return;
          }
          auto NS = TOps::MakeSENSENUFFT(gridOpts, traj, maps, b);
          if (nTime > 1) {
            auto NS2 = TOps::MakeReshapeOutput(NS, AddBack(NS->oshape, 1));
            A = TOps::MakeLoop<4, 4>(NS2, nTime);
          } else {
            auto NS2 = TOps::MakeReshapeOutput(NS, AddBack(NS->oshape, 1, 1));
            A = TOps::MakeReshapeInput(NS2, AddBack(NS2->ishape, 1));
          }
        }
      }
    }
  }
}

template <int ND> Recon<ND>::Recon(ReconOpts const       &rOpts,
                                   PreconOpts const      &pOpts,
                                   GridOpts<ND> const    &gridOpts,
                                   SENSE::Opts<ND> const &senseOpts,
                                   TrajectoryN<ND> const &traj,
                                   f0Opts const          &f0opts,
                                   Cx5 const             &noncart,
                                   Re3 const             &f0map)
{
  if (rOpts.gpu) { throw Log::Failure("Recon", "--gpu does not support off-resonance correction"); }
  Index const nSamp = noncart.dimension(1);
  Index const nSlice = noncart.dimension(3);
  Index const nTime = noncart.dimension(4);
  auto const  skern = SENSE::Choose(senseOpts, gridOpts, traj, noncart);
  auto        F = std::make_shared<TOps::f0Segment>(f0map, f0opts.τ0, f0opts.τacq, f0opts.Nτ, nSamp);
  auto        b = F->basis();
  auto        S = TOps::MakeSENSE(SENSE::KernelsToMaps<ND>(skern, traj.matrixForFOV(gridOpts.fov), gridOpts.osamp), b->nB());
  auto        SF = TOps::MakeCompose(F, S);
  auto        N = TOps::MakeNUFFT<ND>(gridOpts, traj, S->nChannels(), b);
  if constexpr (ND == 2) {
    auto NL = TOps::MakeLoop<2, 3>(N, nSlice);
    auto NLSF = TOps::MakeCompose(SF, NL);
    auto NLSFT = TOps::MakeLoop<4, 4>(NLSF, nTime);
    A = NLSFT;
    M = MakeKSpacePrecon(pOpts, gridOpts, traj, b, S->nChannels(), Sz2{nSlice, nTime});
  } else {
    if (nSlice > 1) {
      throw(Log::Failure("Recon", "Not supported right now"));
    } else {
      auto NSF = TOps::MakeCompose(SF, N);
      if (nTime > 1) {
        auto NSF2 = TOps::MakeReshapeOutput(NSF, AddBack(NSF->oshape, 1));
        A = TOps::MakeLoop<4, 4>(NSF2, nTime);
      } else {
        auto NSF2 = TOps::MakeReshapeOutput(NSF, AddBack(NSF->oshape, 1, 1));
        A = TOps::MakeReshapeInput(NSF2, AddBack(NSF2->ishape, 1));
      }
      M = MakeKSpacePrecon(pOpts, gridOpts, traj, b, S->maps(), Sz2{nSlice, nTime});
    }
  }
}

template struct Recon<2>;
template struct Recon<3>;

} // namespace rl