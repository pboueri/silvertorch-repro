// Fused Int8 scoring + Bloom match — CUDA kernels (warp-level).
//
// This is the GPU artifact mirroring the paper's design. It requires an NVIDIA
// toolchain (nvcc) and CANNOT be compiled on a MacBook Air — it is provided as
// the faithful kernel and is built only when CUDA is available (see kernels.py).
//
// Two ideas from the paper are implemented here:
//   1. Fused index-matmul: one *warp per candidate* streams that item's Int8 row
//      with coalesced loads and reduces the dot product via __shfl_down_sync — no
//      (M, D) gather temporary is ever materialized.
//   2. Bloom match via 64-bit AND: each thread ANDs the item's signature words
//      against the query's (the analogue of the paper's PTX `and.b64`, "each
//      thread processes 64 items with a single instruction").

#include <torch/extension.h>
#include <cuda.h>
#include <cuda_runtime.h>

#ifndef WARP_SIZE
#define WARP_SIZE 32
#endif

// ----- Fused Int8 scoring: out[m] = (codes[cand[m]] . query) * scale ----------
__global__ void fused_score_kernel(const int8_t* __restrict__ codes,
                                   const int64_t* __restrict__ cand,
                                   const float* __restrict__ query,
                                   float scale, float* __restrict__ out,
                                   int M, int D) {
  int warp_id = (blockIdx.x * blockDim.x + threadIdx.x) / WARP_SIZE;
  int lane = threadIdx.x % WARP_SIZE;
  if (warp_id >= M) return;

  const int8_t* row = codes + cand[warp_id] * (int64_t)D;
  float acc = 0.f;
  // Each lane strides over the embedding dim → coalesced reads across the warp.
  for (int d = lane; d < D; d += WARP_SIZE)
    acc += (float)row[d] * query[d];

  // Warp-reduce the partial dot products.
  for (int offset = WARP_SIZE / 2; offset > 0; offset >>= 1)
    acc += __shfl_down_sync(0xffffffff, acc, offset);

  if (lane == 0) out[warp_id] = acc * scale;
}

torch::Tensor fused_score_cuda(torch::Tensor codes, torch::Tensor cand,
                               torch::Tensor query, double scale) {
  auto q = query.contiguous().to(torch::kFloat32);
  const int M = cand.numel();
  const int D = codes.size(1);
  auto out = torch::empty({M}, torch::dtype(torch::kFloat32).device(codes.device()));

  const int warps_per_block = 8;                  // 256 threads/block
  const int threads = warps_per_block * WARP_SIZE;
  const int blocks = (M + warps_per_block - 1) / warps_per_block;
  fused_score_kernel<<<blocks, threads>>>(
      codes.data_ptr<int8_t>(), cand.data_ptr<int64_t>(),
      q.data_ptr<float>(), (float)scale, out.data_ptr<float>(), M, D);
  return out;
}

// ----- Bloom match: keep[m] = all_w( (sig[id,w] & qb[w]) == qb[w] ) -----------
// One thread per candidate; the per-word AND is the `and.b64` the paper packs
// 64 items into. (A production kernel transposes the bit matrix so one warp ANDs
// a contiguous tile of items per instruction; this is the readable equivalent.)
__global__ void bloom_match_kernel(const int64_t* __restrict__ sig,
                                   const int64_t* __restrict__ qb,
                                   const int64_t* __restrict__ item_ids,
                                   bool* __restrict__ keep, int M, int W) {
  int m = blockIdx.x * blockDim.x + threadIdx.x;
  if (m >= M) return;
  const int64_t* s = sig + item_ids[m] * (int64_t)W;
  bool ok = true;
  for (int w = 0; w < W; ++w) {
    int64_t bits = qb[w];
    if ((s[w] & bits) != bits) { ok = false; break; }  // and.b64 + compare
  }
  keep[m] = ok;
}

torch::Tensor bloom_match_cuda(torch::Tensor sig, torch::Tensor qb,
                               torch::Tensor item_ids) {
  const int M = item_ids.numel();
  const int W = sig.size(1);
  auto keep = torch::empty({M}, torch::dtype(torch::kBool).device(sig.device()));
  const int threads = 256;
  const int blocks = (M + threads - 1) / threads;
  bloom_match_kernel<<<blocks, threads>>>(
      sig.data_ptr<int64_t>(), qb.data_ptr<int64_t>(),
      item_ids.data_ptr<int64_t>(), keep.data_ptr<bool>(), M, W);
  return keep;
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("fused_score", &fused_score_cuda, "Fused Int8 candidate scoring (CUDA)");
  m.def("bloom_match", &bloom_match_cuda, "Bloom AND match (CUDA)");
}
