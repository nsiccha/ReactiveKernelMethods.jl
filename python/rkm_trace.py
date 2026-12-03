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
    store.require_raw(manifest["traces"])
    outcomes = manifest["outcomes"]
    for reference in manifest["traces"]:
        block = store.read_arrays(reference)
        for chain, outcome in enumerate(outcomes):
            if not include_excluded and outcome["status"] != "admitted":
                continue
            n = int(block["count"][chain])
            # A quorum can settle before a queued chain starts. Its empty
            # sparse row has no epoch to read from the chain's outcome.
            if not n:
                continue
            if int(block["epoch"][chain]) != outcome["restarts"]:
                continue
            yield chain, block["draws"][chain, :, :n].T


def retained_trace(store, fit_id, fit, *, diagnostics=False):
    """Read admitted final epochs in chain order, optionally auditing every recorded block."""
    store.require_raw(fit["traces"])
    outcomes = fit["outcomes"]
    chains = [c for c, o in enumerate(outcomes) if o.get("status") == "admitted"]
    # Copy the retained slices so the block's discarded epochs, excluded
    # chains and diagnostic arrays can be released before reading the next.
    pieces = {c: [] for c in chains}
    dimension = divergences = 0
    finite = True
    for reference in fit["traces"]:
        block = store.read_arrays(reference)
        dimension = block["draws"].shape[1]
        for c, count in enumerate(block["count"]):
            n = int(count)
            if not 0 <= n <= min(block["draws"].shape[-1], block["log_density"].shape[-1]):
                raise ValueError(f"chain {c} of fit {fit_id!r}: invalid trace count {n}")
            if diagnostics:
                finite &= bool(np.isfinite(block["draws"][c, :, :n]).all() and
                               np.isfinite(block["log_density"][c, :n]).all())
            if c not in pieces:
                continue
            if n > 0 and int(block["epoch"][c]) == int(outcomes[c]["restarts"]):
                if diagnostics:
                    divergences += int(np.count_nonzero(block["divergent"][c, :n]))
                pieces[c].append((int(block["start"][c]), block["draws"][c, :, :n].T.copy(),
                                  block["log_density"][c, :n].copy()))
    draws, densities, lengths = [], [], []
    for c in chains:
        offset = 0
        for start, positions, log_density in sorted(pieces[c], key=lambda piece: piece[0]):
            if start != offset:
                raise ValueError(f"chain {c} of fit {fit_id!r}: trace block at {start}, expected {offset}")
            draws.append(positions)
            densities.append(log_density)
            offset += len(positions)
        if offset != int(outcomes[c].get("retained_draws", offset)):
            raise ValueError(f"chain {c} of fit {fit_id!r}: trace length differs from its recorded total")
        lengths.append(offset)
    return dict(
        draws=np.concatenate(draws) if draws else np.zeros((0, dimension)),
        log_density=np.concatenate(densities) if densities else np.zeros(0),
        chains=chains, lengths=lengths), finite, divergences
