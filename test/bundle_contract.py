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
import jax.numpy as jnp
import numpy as np

from rkm_bundle import ExportBundle, FitJob, WarmupHMCBundle, export_sources
from rkm_fits import fit_key, fit_ledger, run_fits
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

# Stands in for both of the starts that Julia writes: it returns what it was given. A start is usable where the density
# is finite at the given position. Its first coordinate holds the low 16 bits of the stream's key, and its second the
# number of paths; the metric is the position plus the stored numbers.
START = """
import jax
import jax.numpy as jnp
from types import SimpleNamespace

INPUTS = ('control', 'position', 'n_paths', 'rng', 'history[].rate')
OUTPUTS = ('usable', 'elbo', 'position', 'inverse_mass')

def bind(value_and_gradient):
    def transition(control, position, n_paths, rng, rates):
        value, gradient = value_and_gradient(position, control)
        key = rng['key']
        low = key if jnp.issubdtype(key.dtype, jnp.integer) else jax.random.key_data(key)[1]
        word = ((low & 0xFFFF) + rng['counter']).astype(position.dtype)
        return (jnp.isfinite(value), value, jnp.stack([word, n_paths.astype(position.dtype)]), position + rates)
    return SimpleNamespace(transition=transition)
"""

METHOD = "QUANTITIES = ('trace_count',)\nSYNC_WHEN = 0\n"


def bundle_of(directory, kind, method):
    """The bundle of an export of two coordinates whose method.py has the text `method`."""
    path = Path(directory)
    (path / "export.json").write_text(json.dumps(dict(kind=kind, names=["a", "b"], dtype="float64",
        start=[0, 0], indices=[], state_spec={}, segment_length=5,
        settings=dict(segment_evaluations=3, n_draws=5))))
    (path / "model.py").write_text(MODEL)
    (path / "method.py").write_text(method)
    return (WarmupHMCBundle(path, chains=2, init="start") if kind == "warmuphmc"
            else ExportBundle(path, kind=kind, chains=2))


class BundleContract(unittest.TestCase):
    def test_export_loading_identity_and_preparation(self):
        for kind, centered in (("fixed_dense", False), ("warmuphmc", False), ("warmuphmc", True)):
            for dtype in ("float32", "float64"):
                with self.subTest(kind=kind, centered=centered, dtype=dtype), TemporaryDirectory() as tmp:
                    path = Path(tmp)
                    metadata = dict(kind=kind, names=["a", "b"], dtype=dtype,
                        start=[0, 0], indices=[1] if centered else [], state_spec={},
                        segment_length=5, settings=dict(segment_evaluations=3, n_draws=5))
                    (path / "export.json").write_text(json.dumps(metadata))
                    (path / "model.py").write_text(MODEL)
                    (path / "method.py").write_text("QUANTITIES = ('trace_count',)\nSYNC_WHEN = 0\n")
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
                    self.assertEqual(export_sources(tmp, kind=kind), checksums)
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
                        self.assertEqual(export_sources(path, kind=kind), checksums)
                        self.assertIn("replica_exchange", replica.identity["settings"])
                        np.testing.assert_array_equal(replica.prepare(inputs)["floating"], inputs["floating"])

                    if centered:
                        (path / "centering.py").unlink()
                        with self.assertRaises(FileNotFoundError):
                            export_sources(path, kind=kind)
                        with self.assertRaises(FileNotFoundError):
                            load()

    def test_a_module_with_its_own_target_is_refused(self):
        # Its `bind` ignores a target, so a fit would sample the module's own and not model.py.
        for kind in ("fixed_dense", "warmuphmc"):
            with self.subTest(kind=kind), TemporaryDirectory() as tmp:
                with self.assertRaisesRegex(ValueError, "would not sample model.py"):
                    bundle_of(tmp, kind, METHOD + "\nTARGET_BINDING = None\n")

    def test_a_module_with_data_of_its_own_is_refused(self):
        # The bundle gives a fit's data to model.py, and nothing would give this module its own.
        for kind in ("fixed_dense", "warmuphmc"):
            with self.subTest(kind=kind), TemporaryDirectory() as tmp:
                with self.assertRaisesRegex(ValueError, "takes data of its own \\(data\\)"):
                    bundle_of(tmp, kind, METHOD + '\nDATA = ("data",)\n')

    def test_the_model_is_bound_under_the_name_that_the_module_takes(self):
        # `bind` ignores a name that the module does not ask for, so the name has to be the module's.
        method = METHOD + "\ndef bind(**bindings):\n    return bindings\n"
        for mark, name in (("", "value_and_gradient"), ('\nTARGET_BINDING = "posterior"\n', "posterior")):
            for kind in ("fixed_dense", "warmuphmc"):
                with self.subTest(kind=kind, name=name), TemporaryDirectory() as tmp:
                    self.assertEqual(list(bundle_of(tmp, kind, method + mark).bind({})), [name])

    def test_an_earlier_module_that_does_not_ask_for_the_model_is_refused(self):
        # Up to 0.1.95 a module with a kernel inside said nothing. Its text shows which functions it asks for.
        header = "# Generated by ReactiveKernelMethods. Do not edit.\n"
        body = METHOD + "\ndef bind(**bindings):\n    return bindings.get(%s, None)\n"
        for kind in ("fixed_dense", "warmuphmc"):
            with self.subTest(kind=kind), TemporaryDirectory() as tmp:
                bundle_of(tmp, kind, header + body % '"value_and_gradient"')
            with self.subTest(kind=kind, asks="another function"), TemporaryDirectory() as tmp:
                with self.assertRaisesRegex(ValueError, "would not sample model.py"):
                    bundle_of(tmp, kind, header + body % '"refresh_factor"')
            # What a module written by hand asks for is not read from its text.
            with self.subTest(kind=kind, written="by hand"), TemporaryDirectory() as tmp:
                bundle_of(tmp, kind, body % '"refresh_factor"')

    def test_level_frame_starts_and_overrides(self):
        for mode in ("fixed", "adapt"):
            with self.subTest(mode=mode), TemporaryDirectory() as tmp:
                path = Path(tmp)
                shares = mode == "adapt"
                starts = [0.0, 1.0] + ([0.0] if shares else [])
                metadata = dict(kind="warmuphmc", names=["a", "b"], dtype="float64",
                    start=[0.6, 0.2], indices=[1, 2], state_spec={}, n_states=1,
                    initial_control=starts, segment_length=5,
                    settings=dict(segment_evaluations=3, n_draws=5, centering=mode))
                (path / "export.json").write_text(json.dumps(metadata))
                (path / "model.py").write_text(MODEL)
                (path / "method.py").write_text("QUANTITIES = ('trace_count',)\nSYNC_WHEN = 0\n")
                (path / "centering.py").write_text(
                    "def inverse(q, control):\n    return q - control[:2]\n")
                for c in (None, 0.0, 0.25, 1.0):
                    wanted = starts if c is None else [c, c] + ([1-c] if shares else [])
                    bundle = WarmupHMCBundle(path, chains=2, init="start", initial_control=c)
                    initial = bundle.initial_values(FitJob("start", {}, 5), {})
                    np.testing.assert_array_equal(initial["control"], [wanted, wanted])
                    point = np.asarray(metadata["start"]) - np.asarray(wanted[:2])
                    np.testing.assert_allclose(initial["position"], [point, point])
                    given = dict(position=np.ones((2, 2)), inverse_mass=np.ones((2, 2)))
                    direct = bundle.initial_values(FitJob("direct", {}, 5, given), {})
                    np.testing.assert_array_equal(direct["position"], given["position"])

    def test_cell_starts_and_overrides_without_walk_states(self):
        # Centring cells and no walk states. The export records the controls
        # its method starts at, and the exported start, a point of the model,
        # goes into the sampler's frame at the controls the chains start with:
        # the recorded ones, or the one given here. An export from before the
        # record has none: its chains start at zero, and its start is mapped
        # there like any other. The cells of this model are compiled at a
        # control of one, so the map moves a point at zero too, and a start
        # that was left as given would show.
        start = [0.6, 0.2]
        for mode in ("fixed", "adapt"):
            for recorded in ([0.5, 0.25], None):
                with self.subTest(mode=mode, recorded=recorded), TemporaryDirectory() as tmp:
                    path = Path(tmp)
                    metadata = dict(kind="warmuphmc", names=["a", "b"], dtype="float64",
                        start=start, indices=[1, 2], state_spec={}, segment_length=5,
                        settings=dict(segment_evaluations=3, n_draws=5, centering=mode))
                    if recorded is not None:
                        metadata["initial_control"] = recorded
                    (path / "export.json").write_text(json.dumps(metadata))
                    (path / "model.py").write_text(MODEL)
                    (path / "method.py").write_text("QUANTITIES = ('trace_count',)\nSYNC_WHEN = 0\n")
                    (path / "centering.py").write_text("def inverse(q, control):\n    return q + 1.0 - control\n")
                    for c in (None, 0.0, 0.25, 1.0):
                        wanted = (recorded or [0.0, 0.0]) if c is None else [c, c]
                        bundle = WarmupHMCBundle(path, chains=2, init="start", initial_control=c)
                        self.assertEqual(bundle.n_controls, 2)
                        initial = bundle.initial_values(FitJob("start", {}, 5), {})
                        np.testing.assert_array_equal(initial["control"], [wanted, wanted])
                        point = np.asarray(start) + 1.0 - np.asarray(wanted)
                        np.testing.assert_allclose(initial["position"], [point, point])
                        given = dict(position=np.ones((2, 2)), inverse_mass=np.ones((2, 2)))
                        direct = bundle.initial_values(FitJob("direct", {}, 5, given), {})
                        np.testing.assert_array_equal(direct["position"], given["position"])
                    if recorded is None:
                        # No control and a control of zero are one start.
                        starts = [WarmupHMCBundle(path, chains=2, init="start", initial_control=c)
                                  .initial_values(FitJob("start", {}, 5), {}) for c in (None, 0.0)]
                        np.testing.assert_array_equal(starts[0]["position"], starts[1]["position"])
                        np.testing.assert_array_equal(starts[0]["control"], np.zeros((2, 2)))
                        self.assertFalse(np.allclose(starts[0]["position"], [start, start]))

    def start_export(self, directory, dtype="float64", mark="", **changes):
        """An export of two coordinates with starts from Pathfinder, whose density is -|x - floating|^2."""
        path = Path(directory)
        inputs = [dict(name="n_paths", kind="int", value=4),
                  dict(name="history[].rate", kind="float", shape=[2], fill=3.0)]
        metadata = dict(kind="warmuphmc", names=["a", "b"], dtype=dtype, start=[0.5, 1.0], indices=[], state_spec={},
            segment_length=5, settings=dict(segment_evaluations=3, n_draws=5),
            pathfinder={"start.py": inputs, "start_at_point.py": inputs})
        (path / "export.json").write_text(json.dumps(dict(metadata, **changes)))
        (path / "model.py").write_text(MODEL + "\ndef log_density(position, floating):\n"
                                       "    return -((position - floating) ** 2).sum()\n")
        (path / "method.py").write_text(METHOD)
        for name in ("start.py", "start_at_point.py"):
            (path / name).write_text(START + mark)
        return path

    def check_ledger_sources(self, bundle, sources):
        self.assertEqual(sources, bundle.identity["sources"])
        # An empty job list commits the runner's real identity without sampling.
        with TemporaryDirectory() as output:
            run_fits(bundle, [], output, batch_size=1, segment_draws=5)
            self.assertEqual(sources, fit_ledger(output)["identity"]["bundle"]["sources"])

    def test_export_sources_match_the_ledger(self):
        for mode, cells in (("fixed", []), ("fixed", [1]), ("adapt", [1])):
            with self.subTest(mode=mode, cells=cells), TemporaryDirectory() as tmp:
                path = self.start_export(tmp, indices=cells,
                    settings=dict(segment_evaluations=3, n_draws=5, centering=mode))
                (path / "centering.py").write_text("def inverse(q, control):\n    return q\n")
                names = {"export.json", "model.py", "method.py", "start.py", "start_at_point.py"}
                if cells:
                    names.add("centering.py")
                expected = {name: hashlib.sha256((path / name).read_bytes()).hexdigest() for name in names}
                sources = export_sources(path, kind="warmuphmc")
                self.assertEqual(sources, expected)
                self.check_ledger_sources(WarmupHMCBundle(path, init="start"), sources)

    def test_export_sources_follow_the_declared_starts(self):
        with TemporaryDirectory() as tmp:
            path = self.start_export(tmp)
            original = export_sources(path, kind="warmuphmc")
            for name in ("start.py", "start_at_point.py"):
                with self.subTest(name=name):
                    (path / name).write_text(START + "# changed\n")
                    changed = export_sources(path, kind="warmuphmc")
                    self.assertEqual({key for key in original if changed[key] != original[key]}, {name})
                    self.assertEqual(changed, WarmupHMCBundle(path).sources)
                    (path / name).write_text(START)
            # A custom export may declare a different set and leave old files behind.
            path = self.start_export(tmp, pathfinder={"custom.py": []})
            with self.assertRaises(FileNotFoundError):
                export_sources(path, kind="warmuphmc")
            (path / "custom.py").write_text(START)
            sources = export_sources(path, kind="warmuphmc")
            self.assertEqual(set(sources), {"model.py", "method.py", "export.json", "custom.py"})
            self.assertEqual(sources, WarmupHMCBundle(path, init="start").sources)

    def test_export_sources_do_not_load_the_model(self):
        with TemporaryDirectory() as tmp:
            path = self.start_export(tmp)
            (path / "model.py").write_text("raise RuntimeError('model imported')\n")
            sources = export_sources(path, kind="warmuphmc")
            self.assertEqual(sources["model.py"], hashlib.sha256((path / "model.py").read_bytes()).hexdigest())
            with self.assertRaisesRegex(RuntimeError, "model imported"):
                WarmupHMCBundle(path)
            with self.assertRaisesRegex(ValueError, "kind differs"):
                export_sources(path, kind="fixed_dense")
            with self.assertRaisesRegex(ValueError, "unknown export kind"):
                export_sources(path, kind="other")

    def test_export_sources_of_legacy_dense_export(self):
        with TemporaryDirectory() as tmp:
            path = self.start_export(tmp, indices=[1])
            metadata = json.loads((path / "export.json").read_text())
            del metadata["kind"]
            (path / "export.json").write_text(json.dumps(metadata))
            sources = export_sources(path, kind="fixed_dense")
            self.assertEqual(set(sources), {"model.py", "method.py", "export.json"})
            self.check_ledger_sources(ExportBundle(path, kind="fixed_dense"), sources)
            with self.assertRaisesRegex(ValueError, "not a warmuphmc method"):
                export_sources(path, kind="warmuphmc")

    def test_starts_from_pathfinder_take_the_exports_modules(self):
        for dtype in ("float32", "float64"):
            with self.subTest(dtype=dtype), TemporaryDirectory() as tmp:
                path = self.start_export(tmp, dtype)
                default = WarmupHMCBundle(path, chains=2)
                for name in ("start.py", "start_at_point.py"):
                    self.assertEqual(default.sources[name], hashlib.sha256((path / name).read_bytes()).hexdigest())
                prepared = default.prepare(dict(floating=np.zeros(2)))
                # Both precisions read one key as the same 64 bits, and each chain has a key of its own.
                words = [int(jax.random.key_data(fit_key(5, "fit", c, "initialization"))[1]) & 0xFFFF for c in (0, 1)]
                self.assertNotEqual(*words)

                def starts(bundle, **given):
                    initial = bundle.initial_values(FitJob("fit", {}, 5, given), prepared)
                    self.assertEqual({v.dtype for v in initial.values()}, {np.dtype(dtype)})
                    return initial["position"], initial["inverse_mass"]

                def check(got, paths, metric):
                    np.testing.assert_array_equal(got[0], [[word, paths] for word in words])
                    np.testing.assert_array_equal(got[1], metric)

                # Paths from points that they draw: as many as the export says, or as the caller does.
                check(starts(default), 4, np.full((2, 2), 3.0))
                check(starts(WarmupHMCBundle(path, chains=2, pathfinder_paths=2)), 2, np.full((2, 2), 3.0))
                # One path from the exported start, or from a point of each chain in either mode.
                shared = WarmupHMCBundle(path, chains=2, init="pathfinder_from_start")
                check(starts(shared), 4, [[3.5, 4.0]] * 2)
                points = np.array([[0.0, 1.0], [2.0, 3.0]])
                for bundle in (shared, default):
                    check(starts(bundle, position=points), 4, points + 3)
                # A metric that is given stays.
                check(starts(shared, inverse_mass=np.full((2, 2), 2.5)), 4, np.full((2, 2), 2.5))
                # Chains without a start are named.
                points[1, 0] = np.nan
                with self.assertRaisesRegex(ValueError, r"nonfinite .*chains \[2\]"):
                    starts(default, position=points)
                prepared = default.prepare(dict(floating=np.full(2, np.nan)))
                with self.assertRaisesRegex(ValueError, r"found no finite start for chains \[1 2\]"):
                    starts(default)

    def test_an_export_without_starts_or_with_wrong_settings_is_refused(self):
        with TemporaryDirectory() as tmp:
            path = self.start_export(tmp)
            for paths in (0, 1.5, True):
                with self.subTest(paths=paths), self.assertRaisesRegex(ValueError, "must be a positive integer"):
                    WarmupHMCBundle(path, chains=2, pathfinder_paths=paths)
            for init in ("start", "pathfinder_from_start"):
                with self.subTest(init=init), self.assertRaisesRegex(ValueError, "whose points are drawn"):
                    WarmupHMCBundle(path, chains=2, init=init, pathfinder_paths=2)
        with TemporaryDirectory() as tmp:
            # The runner maps the start and the method over the chains in one way.
            path = self.start_export(tmp, mark="\nRUNTIME_CHECKS = 'checkify'\n")
            with self.assertRaisesRegex(ValueError, r"start\.py was emitted with runtime_checks = :checkify"):
                WarmupHMCBundle(path, chains=2)
        with TemporaryDirectory() as tmp:
            # An export of 0.1.96 or earlier has no starts.
            path = self.start_export(tmp, pathfinder={})
            for init in ("pathfinder", "pathfinder_from_start"):
                with self.subTest(init=init), self.assertRaisesRegex(ValueError, "export it again.*init=\"start\""):
                    WarmupHMCBundle(path, chains=2, init=init)
            sources = export_sources(path, kind="warmuphmc")
            self.assertEqual(set(sources), {"model.py", "method.py", "export.json"})
            self.assertEqual(sources, WarmupHMCBundle(path, chains=2, init="start").sources)

    def test_malformed_exports_are_refused_alike(self):
        cases = ((dict(kind="other"), "kind differs|not a warmuphmc method"),
                 (dict(names=[]), "nonempty and unique"), (dict(names=["a", "a"]), "nonempty and unique"),
                 (dict(dtype="float16"), "float32 or float64"), (dict(dtype="int32"), "float32 or float64"))
        for kind, bundle in (("fixed_dense", ExportBundle), ("warmuphmc", WarmupHMCBundle)):
            for change, message in cases:
                with self.subTest(kind=kind, change=change), TemporaryDirectory() as tmp:
                    metadata = dict(kind=kind, names=["a", "b"], dtype="float64", start=[0, 0], state_spec={},
                        segment_length=5, settings=dict(segment_evaluations=3, n_draws=5))
                    (Path(tmp) / "export.json").write_text(json.dumps(dict(metadata, **change)))
                    options = dict(kind=kind) if bundle is ExportBundle else {}
                    with self.assertRaisesRegex(ValueError, message):
                        bundle(tmp, **options)

    def test_export_bundle_requires_a_kind(self):
        with TemporaryDirectory() as tmp:
            with self.assertRaisesRegex(ValueError, r'^choose kind="fixed_dense" .* run a WarmupHMCBundle$'):
                ExportBundle(tmp)
            with self.assertRaisesRegex(ValueError, r"^unknown exported method kind 'warmuphmc'. Please choose"):
                ExportBundle(tmp, kind="warmuphmc")
            migration = r"retired.*kind=:warmuphmc.*warmuphmc=\(; centering=:adapt\).*WarmupHMCBundle"
            for settings in ({}, dict(window_length=100, min_completed=3)):
                with self.assertRaisesRegex(ValueError, migration):
                    ExportBundle(tmp, kind="centering", **settings)

    def test_dense_rejects_unused_settings(self):
        # A dense fit keeps every chain. Silently accepting min_completed=1
        # would promise a quorum the runner cannot honor.
        with TemporaryDirectory() as tmp:
            for setting in ("window_length", "max_windows", "min_completed", "initial_control",
                            "variance_cond_target", "thresholds", "typo"):
                with self.subTest(setting=setting), self.assertRaisesRegex(TypeError, setting):
                    ExportBundle(tmp, kind="fixed_dense", **{setting: 1})


if __name__ == "__main__":
    unittest.main()
