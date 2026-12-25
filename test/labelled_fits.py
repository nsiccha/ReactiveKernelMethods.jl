"""Fits whose prepared data hold an array of strings, for test/fit_edges.py.

A resume must look for a batch in the folder that the first call gave it, also
in another process. ``check_labelled_fits`` makes the first call. Run as a
script, this file is the other process:

Usage: python3 -B test/labelled_fits.py <export> <output>

No fit runs. Each call stops where its first batch would start.
"""
import sys

# Imports may read installed Julia package trees; never add bytecode there.
sys.dont_write_bytecode = True

from pathlib import Path
import shutil
import subprocess
from unittest.mock import patch

sys.path[:0] = [str(Path(__file__).resolve().parents[1] / "python")]
import jax
jax.config.update("jax_enable_x64", True)
import numpy as np
from rkm_bundle import ExportBundle, FitJob
from rkm_fits import _signature, fit_ledger, run_fits
from rkm_storage import Store, canonical

# ReactiveKernels returns an array of strings as a static value: JAX keeps it in
# the structure of the prepared data, by a key that is equal for equal contents
# and has no text of its own (`StaticArray` and `_RKStaticKey` there).
LABELS = '''

class _Key:
    def __init__(self, value):
        self.value, self.items = value, tuple(value.tolist())

    def __hash__(self):
        return hash(self.items)

    def __eq__(self, other):
        return isinstance(other, _Key) and self.items == other.items


class _Labels(np.ndarray):
    pass


def _labels(key):
    array = key.value.view(_Labels)
    array.key = key
    return array


jax.tree_util.register_pytree_node(_Labels, lambda a: ((), a.key), lambda key, _: _labels(key))
_numbers, _density = prepare_data, log_density


def prepare_data(shift, scale, labels):
    return PreparedData({**_numbers(shift, scale), "labels": _labels(_Key(np.array(labels, dtype=object)))})


def log_density(position, labels, **prepared):
    return _density(position, **prepared)
'''


class Started(Exception):
    """The first batch would run now."""


def call(export, output, resume, start):
    """``run_fits`` on five fits, with ``start`` in the place of a batch's run."""
    bundle = ExportBundle(export, kind="fixed_dense", chains=2, draws=5, warmup=20, max_tree_depth=3)
    jobs = [FitJob(name, dict(shift=np.full(3, shift), scale=np.ones(3), labels=labels), 40)
            for name, shift, labels in (("a", 0.0, ["north", "south"]), ("b", 1.0, ["north", "south"]),
                                        ("c", 0.0, ["north", "west"]),
                                        ("d", 0.0, ["north", float("nan")]), ("e", 1.0, ["north", float("nan")]))]
    try:
        with patch("rkm_fits._run_group_lanes", side_effect=start):
            run_fits(bundle, jobs, output, batch_size=2, segment_draws=20, resume=resume)
    except Started:
        return bundle, jobs
    raise AssertionError("no batch was started")


def check_labelled_fits(export, output):
    """``export`` is a stored dense export; the fits' folders go into the new ``output``."""
    output.mkdir()
    labelled, run = output / "export", output / "run"
    shutil.copytree(export, labelled)
    with (labelled / "model.py").open("a") as source:
        source.write(LABELS)
    bundle, jobs = call(labelled, run, False, Started)
    prepared = bundle.prepare(jobs[0].inputs)
    assert b" at 0x" not in canonical(_signature("a", prepared, bundle.initial_values(jobs[0], prepared)))
    # `b` differs from `a` in a number and shares its batch. `c` differs in one
    # string alone, which is static to JAX, so it cannot. `d` and `e` have a NaN
    # among their strings, each its own, and JAX calls no two of those equal.
    ledger = fit_ledger(run)
    group = {name: attempt["group"] for name, attempt in ledger["attempts"].items()}
    assert group["a"] == group["b"] and len(set(group.values())) == 4, group
    subprocess.run([sys.executable, "-B", __file__, str(labelled), str(run)], check=True)
    # Any other difference of the names is refused, before a batch is started.
    ledger = fit_ledger(run)
    ledger["attempts"]["c"]["group"] = "0" * 64
    Store(run).commit(ledger)
    with np.testing.assert_raises_regex(ValueError, "batch folders of the fits c"):
        call(labelled, run, True, Started)


if __name__ == "__main__":
    export, run = map(Path, sys.argv[1:])
    attempts = fit_ledger(run)["attempts"]

    def start(bundle, batch, prepared, initials, store, *_):
        recorded = {attempts[job.fit_id]["group"] for job in batch}
        assert recorded == {store.directory.name}, (recorded, store.directory.name)
        raise Started

    call(export, run, True, start)
