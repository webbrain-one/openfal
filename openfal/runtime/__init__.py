"""
Real PyTorch / Diffusers / Transformers inference runtime with Strata 3-Tier Offloading,
ConvRot (INT8 Hadamard), and Scaled FP8 (E4M3) layers.
"""

__all__ = [
    "StrataBlockOffloadManager",
    "StrataConvRotEmbedding",
    "StrataConvRotLinear",
    "StrataFP8ScaledLinear",
    "build_hadamard_matrix",
    "quantized_module_swap_from_state_dict",
]


def __getattr__(name: str):
    # Image clients using standalone Vulkan executables do not need torch.
    if name in __all__:
        from importlib import import_module

        return getattr(import_module("openfal.runtime.quant"), name)
    raise AttributeError(name)
