"""Actual CUDA sampler parity with Treebars callbacks, without Julia or BRM."""
import os
import json
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "generated"), str(ROOT / "python"), str(ROOT / "examples")]
import jax
jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp
import numpy as np
import treebars as tb
import adaptive_centering
from rkm_blackjax import make_adaptive_nuts
from rkm_progress import SamplerProgress
from rkm_state import centering_state, value
from brm_sample import sample

if os.environ.get("RKM_REQUIRE_GPU") == "1":
    assert jax.default_backend() == "gpu", jax.devices()


def factory(control):
    def density(position):
        z = (position[0] - control[0] * position[1]) * jnp.exp(-control[0] * position[2])
        return -0.5 * (z*z + position[1]**2 + position[2]**2) - control[0] * position[2]
    return density


bindings = make_adaptive_nuts(factory, window_length=20)
plain = adaptive_centering.bind(**bindings)
reporter = SamplerProgress()
observed = adaptive_centering.bind(**reporter.bind(bindings))
state = centering_state(plain, key=jax.random.key(31),
                        model_position=[0.3, 1.2, -0.5], control=[0.4], indices=[1],
                        n_windows=1, window_length=20, n_draws=12)
writer = plain.WRITERS[plain.QUANTITIES.index("key")]
batch = jax.vmap(lambda key: writer(state, key))(jax.random.split(jax.random.key(8), 2))
expected = jax.jit(jax.vmap(plain.run))(batch)
jax.block_until_ready(expected)
with tempfile.TemporaryDirectory() as directory:
    path = Path(os.environ.get("KB_PROGRESS_FILE", Path(directory) / "progress.txt"))
    with tb.with_progress("state", description="Sampler progress parity", snapshot=path) as root:
        with tb.with_prepared_phases(root, ["Compile", "Sample"]) as (compile_phase, sample_phase):
            with tb.with_prepared_progress(compile_phase):
                executable = jax.jit(jax.vmap(observed.run)).lower(batch).compile()
            with tb.with_prepared_progress(sample_phase):
                with reporter.track(sample_phase, 104):
                    result = executable(batch)
                    jax.block_until_ready(result)
                text = tb.render_text(root)
                assert "104/104" in text, text
                assert "Sampling" in text, text
    snapshot = path.read_text()
    assert snapshot.startswith("treebars snapshot · final"), snapshot
    assert "✓ Sampler progress parity" in snapshot, snapshot
    assert "104/104" in snapshot, snapshot
    for quantity in ("draws", "control_history", "control", "warmup_divergences", "sampling_divergences"):
        np.testing.assert_array_equal(value(observed, result, quantity), value(plain, expected, quantity))
print("Treebars progress: 104 transitions, final snapshot, exact draws/controls/divergence parity on",
      jax.default_backend(), jax.devices(), flush=True)

with tempfile.TemporaryDirectory() as directory:
    output = Path(directory)
    args = SimpleNamespace(output=output, window_length=20, target_acceptance=0.8,
                           initial_control=0.0, windows=1, draws=12, chains=2, seeds=[31, 97])
    snapshot = output / "driver.progress"
    with tb.with_progress("state", description="Driver seed loop", snapshot=snapshot) as root:
        sample(args, dict(start=[0.3, 1.2, -0.5], indices=[1]), factory,
               adaptive_centering, {}, {}, root)
    reports = json.loads((output / "runs.json").read_text())
    assert [report["seed"] for report in reports] == [31, 97]
    for report in reports:
        assert report["shape"] == [12, 2, 3], report
        assert len(report["warmup_divergences"]) == len(report["sampling_divergences"]) == 2
        assert report["sampling_seconds"] > 0
        assert (output / f"draws-{report['seed']}.f64").stat().st_size == 12 * 2 * 3 * 8
        assert np.load(output / f"controls-{report['seed']}.npy").shape == (2, 1, 1)
    text = snapshot.read_text()
    assert "✓ Driver seed loop" in text, text
    assert text.count("104/104") == 2, text
    assert "↺ Compile" in text, text
print("Standalone driver seed loop, saved arrays, counts and cached compilation passed", flush=True)
