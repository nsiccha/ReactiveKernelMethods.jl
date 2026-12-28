"""Host indexing of append-only sampling epochs; numerical summaries live in RK.

All coordinates are in the exported model frame. A later epoch invalidates an
earlier epoch for posterior use, but every recorded draw remains in its block.
A chain's score is summed up by the emitted method on the device, in blocks of
its draws. The host keeps no sums of its own.
"""
import numpy as np
from rkm_state import value


def trace_block(method, states):
    """Copy one fit's bounded output (chains × coordinates × capacity)."""
    fields = dict(draws="draws", log_density="log_densities",
                  divergent="trace_divergent", count="trace_count", epoch="trace_epoch",
                  start="trace_start", transition_start="trace_transition_start",
                  phase_after_round="phase", verdict_before_judging="verdict")
    return {name: np.asarray(value(method, states, quantity)) for name, quantity in fields.items()}


class TraceIndex:
    """How many draws the committed blocks hold, per chain and epoch.

    Host only, and rebuilt from the committed blocks. A block must continue
    its chain's epoch where the block before it ended: a gap or a repeat means
    that a round's trace was lost or written twice.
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
            recorded = epochs.get(epoch, 0)
            if start != recorded:
                raise ValueError("non-contiguous or duplicate committed trace")
            epochs[epoch] = recorded + count

    def check(self, chain, epoch, count):
        """Refuse a chain whose state holds `count` draws of `epoch` while its
        committed blocks hold another number. A chain is scored from what its
        state carries, so this is the last point before a verdict where a
        lost or foreign round of its trace can be seen."""
        count = int(count)
        if count and self.chains[chain].get(int(epoch), 0) != count:
            raise ValueError("trace does not match the carry's current epoch")


def restore_history(saved, store, ids, indices, timing):
    """Rebuild each fit's index and give the resumed run its own lists and reports."""
    traces, reports = {}, {}
    for fit_id, index in zip(ids, indices, strict=True):
        # A run appends references and updates individual chain reports.
        # The references themselves describe immutable blocks.
        traces[fit_id] = list(saved["traces"][fit_id])
        reports[fit_id] = [report.copy() for report in saved["reports"][fit_id]]
        for reference in traces[fit_id]:
            index.append(store.read_arrays(reference))
    for name in timing:
        timing[name] += saved["timing"][name]
    return traces, reports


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
    """Read admitted final epochs in chain order, optionally auditing every recorded block.

    With ``diagnostics`` the trace also has ``left_out``: for each chain that
    was not admitted its status and how many draws its current epoch holds and
    how many of them diverged. A chain left out ``unfinished`` was judged on
    nothing but its time, so these draws come with it, to be compared with the
    admitted chains' (``rkm_diagnostics.compare``).
    """
    store.require_raw(fit["traces"])
    outcomes = fit["outcomes"]
    chains = [c for c, o in enumerate(outcomes) if o.get("status") == "admitted"]
    unfinished = [c for c, o in enumerate(outcomes) if diagnostics and o.get("status") == "unfinished"]
    # Copy the retained slices so the block's discarded epochs, excluded
    # chains and diagnostic arrays can be released before reading the next.
    pieces = {c: [] for c in (*chains, *unfinished)}
    current = [dict(draws=0, divergences=0) for _ in outcomes]
    dimension = 0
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
            elif c not in pieces:
                continue
            if n > 0 and int(block["epoch"][c]) == int(outcomes[c]["restarts"]):
                if diagnostics:
                    current[c]["draws"] += n
                    current[c]["divergences"] += int(np.count_nonzero(block["divergent"][c, :n]))
                if c in pieces:
                    pieces[c].append((int(block["start"][c]), block["draws"][c, :, :n].T.copy(),
                                      block["log_density"][c, :n].copy()))

    def joined(selected):
        draws, densities, lengths = [], [], []
        for c in selected:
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
        return dict(draws=np.concatenate(draws) if draws else np.zeros((0, dimension)),
                    log_density=np.concatenate(densities) if densities else np.zeros(0),
                    chains=list(selected), lengths=lengths)

    trace = joined(chains)
    if diagnostics:
        trace["left_out"] = [dict(current[c], chain=c, status=o.get("status"),
                                  trace=joined([c]) if c in unfinished else None)
                             for c, o in enumerate(outcomes) if c not in chains]
    return trace, finite, sum(current[c]["divergences"] for c in chains)
