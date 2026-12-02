"""Pure-PyTorch CUDA/ROCm-portable ActGRA optimizer and 4-bit/8-bit BF16 remainders."""

from sliderule.optim.actgra import (
    ActGRAOptimizer,
    QuantizedRemainderBF16,
    bf16_half_ulp,
    bf16_ulp,
    compute_subspace_retention,
)

__all__ = [
    "ActGRAOptimizer",
    "QuantizedRemainderBF16",
    "bf16_half_ulp",
    "bf16_ulp",
    "compute_subspace_retention",
]
