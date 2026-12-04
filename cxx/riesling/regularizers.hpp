#pragma once

#include "args.hpp"

#include "rl/algo/regularizer.hpp"
#include "rl/gpu/pdhg.hpp"

#include <variant>

namespace rl {

struct RegOpts
{
  RegOpts(args::Subparser &parser);

  args::ValueFlag<std::string> iso;

  args::ValueFlag<float> l1;
  args::ValueFlag<float> l1i;
  args::ValueFlag<float> tv;
  args::ValueFlag<float> tv2;
  args::ValueFlag<float> tgv;
  args::ValueFlag<std::string> tgvGuide;
  args::ValueFlag<float> tvt;

  args::ValueFlag<float> llr;
  args::ValueFlag<Index> llrPatch;
  args::ValueFlag<Index> llrWin;
  args::Flag             llrShift;

  args::ValueFlag<float>                                   wavelets;
  args::ValueFlag<std::vector<Index>, VectorReader<Index>> waveDims;
  args::ValueFlag<Index>                                   waveWidth;
};

struct Regularizers_t
{
  std::vector<Regularizer> regs;
  Ops::Op::Ptr             A;
  Ops::Op::Ptr             ext_x;
};

auto Regularizers(RegOpts &regOpts, TOps::TOp<5, 5>::Ptr const &A) -> Regularizers_t;

/* The same regularizers for the GPU PDHG (rl/gpu/pdhg.hpp): the same transforms, proxes, λ and norm bounds as
 * Regularizers(), for all of its options (TGV, TV, TV + Laplacian, TVT, wavelets, LLR, L1, L1I; also combined). --tv2 is
 * built as two terms (gradient and Laplacian), the same problem as the CPU's stacked term. tgv: the unknowns are [x; v].
 */
struct GPURegularizers_t
{
  std::vector<gpu::Term> terms;
  bool                   tgv = false;
};
auto GPURegularizers(RegOpts &regOpts, Sz5 const shape) -> GPURegularizers_t;

/* The guide field ξ of --tgv-guide for the GPU PDHG (gpu::PDHGSetup::guide). Reads dataset "guide" of the file: real,
 * tensor (i, j, k, 3) on the grid of the written image (h5py shape (3, k, j, i)), component d along image dimension d.
 * Zero-pads it to the solver grid, centred as the output crop (TOps::Pad). Throws if the shape is not cropShape, if a
 * value is not finite or if |ξ| > 1 (beyond rounding, which is rescaled to 1).
 */
auto LoadTGVGuide(std::string const &fname, Sz3 const cropShape, Sz3 const solverShape)
  -> std::shared_ptr<std::vector<float> const>;

} // namespace rl
