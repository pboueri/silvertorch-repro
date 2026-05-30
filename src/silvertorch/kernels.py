"""Optional fused native kernels for candidate scoring.

JIT-compiles a C++/CUDA extension (``csrc/``) on first use:

* **CUDA** present → builds ``fused_score_cuda.cu`` (warp-per-candidate Int8 dot
  products + ``and.b64`` bloom), mirroring the paper's fused kernels.
* otherwise → builds ``fused_score.cpp`` (CPU, ``at::parallel_for``), which
  compiles and runs on a MacBook Air.

Both avoid the ``(M, D)`` float "gather temporary" the pure-PyTorch path
allocates. If no compiler is available, everything falls back to PyTorch, so the
rest of the system never depends on this module.

Note: the C++ path requires **CPU** tensors and the CUDA path **CUDA** tensors;
there is no Metal/MPS kernel here, so on MPS use the PyTorch path.
"""

from __future__ import annotations

from pathlib import Path

import torch

_CSRC = Path(__file__).resolve().parents[2] / "csrc"
_ext = None
_load_error: Exception | None = None
_backend = "pytorch"


def _try_load() -> None:
    global _ext, _load_error, _backend
    if _ext is not None or _load_error is not None:
        return
    try:
        from torch.utils.cpp_extension import load

        if torch.cuda.is_available():
            _ext = load(
                name="silvertorch_fused_cuda",
                sources=[str(_CSRC / "fused_score_cuda.cu")],
                extra_cuda_cflags=["-O3"],
                verbose=False,
            )
            _backend = "cuda"
        else:
            # -O3/-march=native let clang auto-vectorize the Int8 dot products;
            # without them the scalar loop loses badly to PyTorch's BLAS GEMV.
            _ext = load(
                name="silvertorch_fused_cpu",
                sources=[str(_CSRC / "fused_score.cpp")],
                extra_cflags=["-O3", "-march=native", "-funroll-loops", "-ffast-math"],
                verbose=False,
            )
            _backend = "cpp"
    except Exception as e:  # no compiler / build failure → PyTorch fallback
        _load_error = e


def backend() -> str:
    """Which scoring backend is active: 'cuda', 'cpp', or 'pytorch'."""
    _try_load()
    return _backend if _ext is not None else "pytorch"


def available() -> bool:
    _try_load()
    return _ext is not None


def _pytorch_score(codes, cand, query, scale):
    return (codes.index_select(0, cand).to(torch.float32) @ query.to(torch.float32)) * scale


def fused_score(codes: torch.Tensor, cand: torch.Tensor, query: torch.Tensor, scale: float):
    """out[m] = (codes[cand[m]] · query) * scale, via the native kernel if usable."""
    _try_load()
    if _ext is None:
        return _pytorch_score(codes, cand, query, scale)
    # The native kernels require the tensors on the backend's device.
    on_cuda = codes.is_cuda
    if (_backend == "cuda") == on_cuda:
        return _ext.fused_score(codes.contiguous(), cand, query, float(scale))
    return _pytorch_score(codes, cand, query, scale)  # device mismatch → fallback
