"""Shared loading and compilation options for RKM's emitted JAX modules."""
import importlib.util
from pathlib import Path
import sys

import jax

from rkm_storage import file_digest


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
