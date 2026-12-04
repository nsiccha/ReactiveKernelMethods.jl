"""Run directly or with the emitted model + native Float32 output from reader.jl."""
import sys

# Imports may read installed Julia package trees; never add bytecode there.
sys.dont_write_bytecode = True

import os
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "python"))
import jax
import numpy as np
from rkm_fits import run_reader
from rkm_jax import load_module
from rkm_reader import _Reader


def check(directory, fixture):
    n = 11
    x = np.arange(1, 2*n + 1, dtype="float32").reshape((n, 2), order="F")
    effect = np.arange(2, 4*n + 1, 2, dtype="float32").reshape((2, n), order="F")
    scale = np.array([2, 3], dtype="float32")
    expected = x.T * scale[:, None] + effect
    if fixture:
        module = load_module(fixture / "model.py")
        read, data = module.replay, module.prepare_data(scale=scale)
        np.testing.assert_array_equal(expected, np.fromfile(fixture / "native.f32", "float32").reshape(n, 2).T)
    else:
        def read(position, effect, scale):
            return position * scale + effect
        data = dict(scale=scale)

    out = np.lib.format.open_memmap(directory / "dense.npy", "w+", dtype="float32", shape=expected.shape)
    calls = []

    def sink(index, block):
        assert index.start == (calls[-1][1] if calls else 0)
        assert block.dtype == np.float32 and block.shape[-1] == index.stop - index.start
        out[..., index] = block
        calls.append((index.start, index.stop))

    def run(**options):
        calls.clear()
        return run_reader(read, (x, effect), data, sink, in_axes=(0, 1), max_block_size=4, **options)

    stats = run()
    assert stats.draws == 11 and calls == [(0, 4), (4, 8), (8, 11)]
    np.testing.assert_array_equal(out, expected)
    serial = run(memory_budget_bytes=stats.working_bytes)
    assert not serial.overlap and serial.block_size == 4
    np.testing.assert_array_equal(out, expected)
    smaller = run(memory_budget_bytes=stats.working_bytes - 1)
    assert smaller.retries > 0 and smaller.block_size < 4
    np.testing.assert_array_equal(out, expected)

    def reduction(value, offset):
        return {"sum": value.sum() + offset, "first": value[0]}

    reduced = []
    stats = run_reader(read, (x, effect), data, lambda i, y: reduced.append(y),
                       in_axes=(0, 1), reduce=reduction, reduction_data=dict(offset=np.float32(5)),
                       max_block_size=4, tune=True)
    np.testing.assert_array_equal(np.concatenate([a["sum"] for a in reduced]), expected.sum(0) + 5)
    np.testing.assert_array_equal(np.concatenate([a["first"] for a in reduced]), expected[0])
    assert stats.draws == n
    assert run_reader(None, (x[:0], effect[:, :0]), {}, None, in_axes=(0, 1)).blocks == 0

    compile_plan = _Reader.plan
    def limited_compile(self, size):
        if size > 2:
            raise jax.errors.JaxRuntimeError("RESOURCE_EXHAUSTED: out of memory during compilation")
        return compile_plan(self, size)
    # Use a different reduction so this call has no size history.
    result = []
    with patch.object(_Reader, "plan", limited_compile):
        retry = run_reader(read, (x, effect), data, lambda i, y: result.append(y),
                           in_axes=(0, 1), max_block_size=4, reduce=lambda y: y + 1)
    assert retry.retries == 1 and retry.block_size == 2
    np.testing.assert_array_equal(np.concatenate(result, axis=-1), expected + 1)

    # Fail an already-selected shape after the first callback. Smaller reads
    # must restart at the first undelivered draw even with a copy in flight.
    launch = _Reader.launch
    def limited(self, plan, start):
        if start and plan.size > 1:
            raise jax.errors.JaxRuntimeError("RESOURCE_EXHAUSTED: out of memory")
        return launch(self, plan, start)
    with patch.object(_Reader, "launch", limited):
        stats = run()
        assert stats.retries and stats.draws == n and stats.block_size == 1
        np.testing.assert_array_equal(out, expected)

    calls.clear()
    def broken_sink(index, block):
        calls.append(index.start)
        if len(calls) == 2:
            raise MemoryError("sink could not allocate")
    try:
        run_reader(read, (x, effect), data, broken_sink, in_axes=(0, 1), max_block_size=4)
    except MemoryError as error:
        assert str(error) == "sink could not allocate" and len(calls) == 2
    else:
        raise AssertionError("sink failure was lost")


if __name__ == "__main__":
    with TemporaryDirectory() as tmp:
        os.environ["XDG_CACHE_HOME"] = tmp
        check(Path(tmp), Path(sys.argv[1]) if len(sys.argv) > 1 else None)
    print("posterior reader checks passed")
