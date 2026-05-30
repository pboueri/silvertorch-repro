// Fused Int8 candidate scoring — CPU reference implementation.
//
// Computes  out[m] = (codes[cand[m]] · query) * scale  for each candidate,
// streaming the Int8 item rows straight from the embedding table without ever
// materializing the (M, D) float "gather" temporary that the pure-PyTorch path
// (`codes.index_select(0, cand).to(float32)`) allocates. This is the CPU analogue
// of the paper's fused index-matmul kernel ("streams item embeddings directly
// from the embedding table ... avoiding intermediate tensor construction").
//
// This file compiles and runs on any platform with a C++ toolchain (incl. the
// MacBook Air). The CUDA warp-tiled version lives in fused_score_cuda.cu.

#include <torch/extension.h>
#include <ATen/Parallel.h>

torch::Tensor fused_score(torch::Tensor codes,   // (N, D) int8, row-major
                          torch::Tensor cand,    // (M,) int64 candidate ids
                          torch::Tensor query,   // (D,) float32
                          double scale) {
  TORCH_CHECK(codes.dtype() == torch::kInt8, "codes must be int8");
  TORCH_CHECK(codes.dim() == 2 && codes.is_contiguous(), "codes must be 2D contiguous");
  TORCH_CHECK(cand.dtype() == torch::kInt64, "cand must be int64");

  auto q = query.contiguous().to(torch::kFloat32);
  const int64_t M = cand.numel();
  const int64_t D = codes.size(1);

  auto out = torch::empty({M}, torch::dtype(torch::kFloat32).device(torch::kCPU));
  const int8_t* codes_p = codes.data_ptr<int8_t>();
  const int64_t* cand_p = cand.data_ptr<int64_t>();
  const float* q_p = q.data_ptr<float>();
  float* out_p = out.data_ptr<float>();
  const float s = static_cast<float>(scale);

  at::parallel_for(0, M, 256, [&](int64_t begin, int64_t end) {
    for (int64_t m = begin; m < end; ++m) {
      const int8_t* row = codes_p + cand_p[m] * D;  // stream this item's Int8 row
      float acc = 0.f;
      for (int64_t d = 0; d < D; ++d) acc += static_cast<float>(row[d]) * q_p[d];
      out_p[m] = acc * s;
    }
  });
  return out;
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("fused_score", &fused_score,
        "Fused Int8 candidate scoring (CPU): (codes[cand] . query) * scale");
}
