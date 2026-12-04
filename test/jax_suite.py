"""Run the JAX acceptance surface on one provisioned backend."""
import sys

# Imports may read installed Julia package trees; never add bytecode there.
sys.dont_write_bytecode = True

import os
from pathlib import Path
import runpy
import jax

if os.environ.get("RKM_REQUIRE_GPU") == "1":
    assert jax.default_backend() == "gpu", jax.devices()

for script in ("jax_parity.py", "adaptive_parity.py", "blackjax_sampling.py"):
    runpy.run_path(str(Path(__file__).with_name(script)), run_name="__main__")
