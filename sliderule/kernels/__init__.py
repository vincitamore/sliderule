"""Portable Triton (CUDA + ROCm) and torch.compile kernels for symbolic residual fusion."""

from sliderule.kernels.triton_symbolic_residual import (
    FusedSymbolicResidualHookHandle,
    FusedSymbolicResidualLayer,
    KernelBenchRow,
    SYMBOLIC_RESIDUAL_CONFIGS,
    TRITON_AVAILABLE,
    attach_fused_symbolic_residual_hook,
    check_numerical_parity,
    is_gpu_triton_available,
    render_benchmark_markdown,
    run_benchmark_suite,
)

__all__ = [
    "FusedSymbolicResidualHookHandle",
    "FusedSymbolicResidualLayer",
    "KernelBenchRow",
    "SYMBOLIC_RESIDUAL_CONFIGS",
    "TRITON_AVAILABLE",
    "attach_fused_symbolic_residual_hook",
    "check_numerical_parity",
    "is_gpu_triton_available",
    "render_benchmark_markdown",
    "run_benchmark_suite",
]
