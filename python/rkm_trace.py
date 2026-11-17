"""Host indexing of append-only sampling epochs; numerical summaries live in RK.

All coordinates are in the exported model frame. A later epoch invalidates an
earlier epoch for posterior use, but every recorded draw remains in its block.
Density prefixes are produced by the emitted method, never re-summed here.
"""
import numpy as np
from rkm_state import value


def trace_block(method, states):
    """Copy one fit's bounded output (chains × coordinates × capacity)."""
    fields = dict(draws="draws", log_density="log_densities", prefix="trace_prefix",
                  divergent="trace_divergent", count="trace_count", epoch="trace_epoch",
                  start="trace_start", transition_start="trace_transition_start",
                  phase_after_round="phase", verdict_before_judging="verdict")
    return {name: np.asarray(value(method, states, quantity)) for name, quantity in fields.items()}


class PrefixIndex:
    """A host-only index of device-produced prefixes, rebuilt from committed blocks.

    Lists grow with total draws on the host. Device state is independent of the
    total target count. Each chain's epochs have separate prefix sequences.
    """
    def __init__(self, chains):
        self.chains = [dict() for _ in range(chains)]

    def append(self, block):
        if len(block["count"]) != len(self.chains):
            raise ValueError("trace chain count mismatch")
        for chain, epochs in enumerate(self.chains):
            count = int(block["count"][chain])
            if count == 0:
                continue
            epoch, start = int(block["epoch"][chain]), int(block["start"][chain])
            if count < 0 or count > block["draws"].shape[-1] or start < 0 or epoch < 0:
                raise ValueError("invalid trace offsets")
            prefixes = epochs.setdefault(epoch, [block["prefix"].dtype.type(0)])
            if start != len(prefixes) - 1:
                raise ValueError("non-contiguous or duplicate committed trace")
            prefixes.extend(block["prefix"][chain, :count])

    def endpoints(self, epochs, counts, dtype):
        result = np.zeros((len(self.chains), 21), dtype=dtype)
        for chain, (epoch, count) in enumerate(zip(epochs, counts)):
            count = int(count)
            if not count:
                continue
            prefixes = self.chains[chain].get(int(epoch))
            if prefixes is None or len(prefixes) - 1 != count:
                raise ValueError("trace does not match the carry's current epoch")
            size = max(1, count // 20)
            batches = min(20, count // size)
            for b in range(batches + 1):
                result[chain, b] = prefixes[b * size]
        return result


def posterior_blocks(store, manifest, *, include_excluded=False):
    """Yield unthinned current-epoch draws, with explicit admitted-chain selection.

    Admission is data dependent and can bias a pooled posterior. Inspect every
    chain's outcome and the complete trace before using this convenience view.
    """
    outcomes = manifest["outcomes"]
    for reference in manifest["traces"]:
        block = store.read_arrays(reference)
        for chain, outcome in enumerate(outcomes):
            if not include_excluded and outcome["status"] != "admitted":
                continue
            if int(block["epoch"][chain]) != outcome["restarts"]:
                continue
            n = int(block["count"][chain])
            if n:
                yield chain, block["draws"][chain, :, :n].T
