"""Put the emitted sampler modules and the NUTS support modules on the import path."""
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
for directory in (ROOT / "generated" / "samplers" / "jax", ROOT / "python"):
    sys.path.insert(0, str(directory))
