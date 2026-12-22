"""Shared loading and compilation options for RKM's emitted JAX modules."""
import importlib.util
from pathlib import Path
import sys

import jax

from rkm_storage import file_digest

# Columns of a chain's running moments, as `_STREAM_MOMENTS` in src/streaming.jl.
STREAM_MOMENTS = 6


def load_module(path):
    path = Path(path)
    name = "rkm_export_" + file_digest(path)
    if name not in sys.modules:
        spec = importlib.util.spec_from_file_location(name, path)
        module = importlib.util.module_from_spec(spec)
        sys.modules[name] = module
        try:
            spec.loader.exec_module(module)
        except BaseException:
            del sys.modules[name]
            raise
    return sys.modules[name]


def compiler_options(platform=None):
    # Public XLA determinism controls: reproducible kernel selection plus
    # deterministic lowering. An unsupported operation fails compilation.
    return dict(xla_gpu_exclude_nondeterministic_ops=True, xla_gpu_autotune_level=0) \
        if (platform or jax.default_backend()) == "gpu" else {}


def allocator_budget(device):
    """Remaining bytes in this process's allocator, with headroom for rounding."""
    stats = device.memory_stats() or {}
    if "bytes_limit" in stats and "bytes_in_use" in stats:
        return max(0, (int(stats["bytes_limit"]) - int(stats["bytes_in_use"])) * 9 // 10)
    return None


def allocation_error(error):
    message = str(error).lower()
    return isinstance(error, MemoryError) or (
        isinstance(error, jax.errors.JaxRuntimeError)
        and any(s in message for s in ("out of memory", "failed to allocate", "cuda_error_out_of_memory")))
