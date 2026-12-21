"""CPU-only exported-bundle contract checks; no sampler or generated fixtures."""
import sys

# Imports may read installed Julia package trees; never add bytecode there.
sys.dont_write_bytecode = True

import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "python"))

import jax
import numpy as np

from rkm_bundle import ExportBundle, WarmupHMCBundle
from rkm_replica import ReplicaExchangeBundle

jax.config.update("jax_enable_x64", True)

MODEL = """
def prepare_data(**inputs):
    return inputs

def dimension(data):
    return len(data['floating'])

def log_prior(position, **data):
    return 0

log_likelihood = log_jacobian = log_prior
"""


class BundleContract(unittest.TestCase):
    def test_export_loading_identity_and_preparation(self):
        for kind, centered in (("fixed_dense", False), ("centering", True),
                               ("warmuphmc", False), ("warmuphmc", True)):
            for dtype in ("float32", "float64"):
                with self.subTest(kind=kind, centered=centered, dtype=dtype), TemporaryDirectory() as tmp:
                    path = Path(tmp)
                    metadata = dict(kind=kind, names=["a", "b"], dtype=dtype,
                        start=[0, 0], indices=[1] if centered else [], state_spec={},
                        segment_length=5, settings=dict(segment_evaluations=3, n_draws=5))
                    (path / "export.json").write_text(json.dumps(metadata))
                    (path / "model.py").write_text(MODEL)
                    (path / "method.py").write_text("QUANTITIES = ('trace_count',)\n")
                    if centered:
                        (path / "centering.py").write_text(
                            "def map(q, control):\n    return q, 0\n\ndef inverse(q, control):\n    return q\n")

                    def load():
                        return (WarmupHMCBundle(path, chains=2, init="start") if kind == "warmuphmc"
                                else ExportBundle(path, kind=kind, chains=2))

                    bundle, other = load(), load()
                    expected_files = {"export.json", "model.py", "method.py"}
                    if centered:
                        expected_files.add("centering.py")
                    checksums = {name: hashlib.sha256((path / name).read_bytes()).hexdigest()
                                 for name in expected_files}
                    self.assertEqual(bundle.identity, dict(sources=checksums, coordinates=("a", "b"),
                        frame="model", dtype=np.dtype(dtype).str, settings=bundle.settings))
                    self.assertEqual(bundle.identity, other.identity)
                    self.assertIs(bundle.model, other.model)
                    self.assertIs(bundle.module, other.module)
                    self.assertEqual(bundle.maps is not None, centered)
                    bundle.executables["sentinel"] = object()
                    self.assertEqual(other.executables, {})

                    inputs = dict(floating=np.array([1.25, 2.5], dtype="float64"),
                        nested=(np.array([3], dtype="int32"), {"flag": np.array([True])}))
                    prepared = bundle.prepare(inputs)
                    self.assertEqual(jax.tree.structure(prepared), jax.tree.structure(inputs))
                    self.assertEqual(prepared["floating"].dtype, np.dtype(dtype))
                    self.assertEqual(prepared["nested"][0].dtype, np.dtype("int32"))
                    self.assertEqual(prepared["nested"][1]["flag"].dtype, np.dtype("bool"))
                    for actual, expected in zip(jax.tree.leaves(prepared), jax.tree.leaves(inputs)):
                        np.testing.assert_array_equal(actual, expected)
                    self.assertEqual(inputs["floating"].dtype, np.dtype("float64"))
                    changed = dict(inputs, floating=np.array([4.5, 6.25]))
                    np.testing.assert_array_equal(bundle.prepare(changed)["floating"], changed["floating"])
                    with self.assertRaisesRegex(ValueError, "coordinate layout"):
                        bundle.prepare(dict(inputs, floating=np.zeros(3)))

                    if kind == "warmuphmc":
                        for name in ("hmc", "pair", "kernels"):
                            (path / f"replica_{name}.py").write_text(f"DTYPE = {dtype!r}\n")
                        replica = ReplicaExchangeBundle(path, temperatures=[0, 1], chains=2, init="start")
                        self.assertEqual(replica.identity["coordinates"], ("a", "b"))
                        self.assertTrue(expected_files.issubset(replica.identity["sources"]))
                        self.assertIn("replica_kernels.py", replica.identity["sources"])
                        self.assertIn("replica_exchange", replica.identity["settings"])
                        np.testing.assert_array_equal(replica.prepare(inputs)["floating"], inputs["floating"])

                    if centered:
                        (path / "centering.py").unlink()
                        with self.assertRaises(FileNotFoundError):
                            load()

    def test_export_bundle_requires_a_kind(self):
        # No kind is chosen for the caller: "centering" runs fixed windows of
        # transitions, which is not WarmupHMC's warm-up (todo 06b9old). The
        # refusal comes before the export is read.
        with TemporaryDirectory() as tmp:
            with self.assertRaisesRegex(ValueError, r'^choose kind="centering" .* run a WarmupHMCBundle$'):
                ExportBundle(tmp)
            with self.assertRaisesRegex(ValueError, r"^unknown exported method kind 'warmuphmc'; choose"):
                ExportBundle(tmp, kind="warmuphmc")


if __name__ == "__main__":
    unittest.main()
