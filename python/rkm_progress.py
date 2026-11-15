"""Treebars reporting around opaque sampler transitions; no sampling math."""
from contextlib import contextmanager
import threading

import jax
import treebars as tb


class SamplerProgress:
    """Wrap a sampler binding once, then reuse its JIT across tracked runs.

    Track one run at a time. Counts include every chain's transitions under
    vmap. Callback effects are drained before the progress node is closed.
    """

    def __init__(self):
        self._node = None
        self._phase = None
        self._lock = threading.Lock()

    def _record(self, adapting, divergent):
        # The divergence result makes this callback depend on the NUTS step.
        del divergent
        with self._lock:
            if self._node is None:
                return
            phase = "Warm-up" if bool(adapting) else "Sampling"
            if phase != self._phase:
                tb.update_progress(self._node, phase)
                self._phase = phase
            tb.update_progress(self._node, tb.IncrementBy(1))

    def bind(self, bindings):
        step = bindings["sampler_step"]

        def observed_step(key, state, control, adapting, window_end):
            result = step(key, state, control, adapting, window_end)
            jax.debug.callback(self._record, adapting, result[4], ordered=True)
            return result

        return dict(bindings, sampler_step=observed_step)

    @contextmanager
    def track(self, parent, transitions, *, description="All-chain transitions"):
        with tb.with_progress(parent, transitions, description=description) as node:
            with self._lock:
                self._node, self._phase = node, None
            try:
                yield node
            finally:
                try:
                    jax.effects_barrier()
                finally:
                    with self._lock:
                        self._node, self._phase = None, None
