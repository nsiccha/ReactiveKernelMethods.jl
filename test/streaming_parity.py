"""Streamed quorum decisions, epoch retention and non-executable checkpoints."""
import sys

# Imports may read installed Julia package trees; never add bytecode there.
sys.dont_write_bytecode = True

import json
from pathlib import Path
import tempfile

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "python"), str(ROOT / "test"), str(ROOT / "test" / "generated")]
import jax
jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp
import numpy as np
import streaming_centering
from quorum_fixture import BINDINGS
from rkm_state import centering_state, quorum_thresholds, chain_batch, chain_report, value
from rkm_trace import PrefixIndex, trace_block
from rkm_storage import Store

method = streaming_centering.bind(**BINDINGS)
begin, advance = jax.jit(method.begin_quorum), jax.jit(method.round_quorum)


@jax.jit
def judge(carry, endpoints, counts):
    states = jax.vmap(method.WRITERS[method.QUANTITIES.index("mass_prefix")])(carry.states, endpoints)
    states = jax.vmap(method.WRITERS[method.QUANTITIES.index("mass_prefix_count")])(states, counts)
    return method.judge_quorum(carry._replace(states=states))


expected = json.loads((ROOT / "test" / "generated" / "quorum_expected.json").read_text())
for name in ("restart", "awaiting", "low_mass", "divergence", "stepsize", "unfinished"):
    case = expected[name]
    template = centering_state(method, key=1, model_position=[0.3,1.2,-0.5], control=[0.4],
        indices=[1], window_length=10, n_draws=20, max_windows=6)
    carry = begin(chain_batch(method, template, jnp.asarray(case["keys"])),
                  case["min_completed"], quorum_thresholds())
    index = PrefixIndex(len(case["keys"]))
    traces = []
    with tempfile.TemporaryDirectory() as directory:
        store = Store(directory)
        while not bool(carry.finished):
            pending = advance(carry)
            block = trace_block(method, jax.device_get(pending.states))
            index.append(block)
            traces.append(store.write_arrays(block))
            counts = np.asarray(value(method, pending.states, "draw_index"))
            epochs = np.asarray(value(method, pending.states, "restarts"))
            carry = judge(pending, jnp.asarray(index.endpoints(epochs, counts, np.float64)),
                          jnp.asarray(counts))
            checkpoint = store.checkpoint(carry)
            restored = store.restore(checkpoint, carry)
            for a,b in zip(jax.tree.leaves(carry), jax.tree.leaves(restored)):
                np.testing.assert_array_equal(a,b)
            carry = restored
        assert [r["status"] for r in chain_report(method, carry.states)] == case["statuses"]
        for c, epoch in enumerate(np.asarray(value(method, carry.states, "restarts"))):
            pieces = []
            for reference in traces:
                block = store.read_arrays(reference)
                if block["epoch"][c] == epoch:
                    pieces.append(block["draws"][c, :, :int(block["count"][c])])
            actual = np.concatenate(pieces, axis=1)
            wanted = np.asarray(case["draws"][c]).T[:, :case["draw_index"][c]]
            np.testing.assert_allclose(actual, wanted, rtol=1e-12, atol=1e-12)
        if name == "restart":
            assert len(index.chains[1][0]) == 11 and len(index.chains[1][1]) == 21
        # Orphaned blocks cannot become committed draws, and corruption fails closed.
        store.commit(dict(checkpoint=checkpoint, traces=traces))
        store.write_arrays(dict(orphan=np.ones(7)))
        assert store.manifest()["traces"] == traces
        path = store.directory / checkpoint["block"]["file"]
        with path.open("r+b") as stream:
            stream.seek(12)
            stream.write(b"corrupt")
        try:
            store.restore(checkpoint, carry)
            raise AssertionError("corrupted checkpoint accepted")
        except ValueError as error:
            assert "checksum" in str(error)
    print("streaming case passed", name, flush=True)
print("Streaming epochs, summaries and storage passed on", jax.default_backend())
