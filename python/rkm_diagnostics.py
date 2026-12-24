"""Agreement of a fit's chains, in exported model coordinates.

R-hat and the ESS are those of the admitted chains' final epochs. A chain that
the quorum left out unfinished is compared with them by its own draws.
"""
import numpy as np

from rkm_trace import retained_trace
from rkm_storage import CompactedTraceError


def _extreme(values, names, *, largest):
    valid = np.flatnonzero(~np.isnan(values))
    if not len(valid):
        return None, None
    choose = np.argmax if largest else np.argmin
    index = int(valid[choose(values[valid])])
    value = float(values[index])
    where = dict(coordinate=names[index]) if index < len(names) else dict(quantity="log_density")
    return ("Infinity" if np.isposinf(value) else value), where


def agreement(trace, names, threshold, *, on_block=None):
    """Summarize equally long retained chains. Never drop a short or stuck chain."""
    from arviz_stats.base import array_stats

    lengths = trace["lengths"]
    report = dict(rhat_threshold=threshold, admitted_chains=trace["chains"], lengths=lengths,
                  max_rhat=None, min_bulk_ess=None, min_tail_ess=None, worst={})
    if len(lengths) < 2 or min(lengths) < 4 or len(set(lengths)) != 1:
        return dict(report, status="unavailable",
                    reason="requires at least two admitted chains of equal length with four or more draws each")
    if not np.isfinite(trace["draws"]).all() or not np.isfinite(trace["log_density"]).all():
        return dict(report, status="nonfinite", reason="nonfinite retained draws")
    nchain, ndraw = len(lengths), lengths[0]
    draws = trace["draws"].reshape(nchain, ndraw, len(names))
    density = trace["log_density"].reshape(nchain, ndraw)
    metrics = (("max_rhat", array_stats.rhat, dict(method="rank")),
               ("min_bulk_ess", array_stats.ess, dict(method="bulk")),
               ("min_tail_ess", array_stats.ess, dict(method="tail", prob=(0.05, 0.95))))
    estimates = {field: np.empty(len(names) + 1) for field, _, _ in metrics}
    with np.errstate(invalid="ignore", divide="ignore"):
        # ArviZ ranks one quantity at a time. Keep its chain/draw slices
        # contiguous and reuse the same bounded copy for all three metrics.
        for start in range(0, len(names), 32):
            stop = min(start + 32, len(names))
            if on_block is not None:
                on_block(start, stop)
            block = np.ascontiguousarray(draws[:, :, start:stop].transpose(2, 0, 1))
            for field, function, kwargs in metrics:
                estimates[field][start:stop] = function(block, chain_axis=1, draw_axis=2, **kwargs)
        for field, function, kwargs in metrics:
            values = estimates[field]
            values[-1] = function(density, chain_axis=0, draw_axis=1, **kwargs)
            report[field], report["worst"][field] = _extreme(values, names, largest=field == "max_rhat")
            undefined = np.flatnonzero(np.isnan(values))
            if len(undefined):
                first = int(undefined[0])
                report.setdefault("undefined", {})[field] = dict(count=len(undefined),
                    first=dict(coordinate=names[first]) if first < len(names) else dict(quantity="log_density"))
    rhat = report["max_rhat"]
    if rhat is not None and float(rhat) > threshold:
        return dict(report, status="disagree")
    return dict(report, status="unavailable" if "undefined" in report else "ok")


# When an unfinished chain disagrees with the admitted ones (`compare`). A
# coordinate is judged where the chain's scores have an ESS of at least 25: the
# mean of 25 independent standard normal scores has a standard error of 0.2, so
# a shift of more than 1 is more than five of them, and the chain is not said to
# agree.
#
# The ESS is an estimate. Of a slow chain some come out far too large, and
# effects that share a slow scale or mean look settled when the scale and the
# mean are not. So one coordinate speaks against the admitted chains only if the
# chain has settled as a whole: 80 % of the locations are judged, and none has
# an ESS below 10 by the correlation of neighbouring draws. That one is steady
# enough to be asked of every coordinate, but blind to a slow part under noise.
# A few effects with a slow part that is no coordinate itself pass both. It moves
# them a little and another mode moves them far, so a chain disagrees only by a
# shift of more than 1.5.
_LARGEST_SHIFT = 1.0
_PROVEN_SHIFT = 1.5
_SMALLEST_ESS = 25.0
_SETTLED_SHARE = 0.8
_SLOWEST_ESS = 10.0
_FEWEST_DRAWS = 8


def _normal_scores(admitted, values):
    """Normal scores of ``values`` (coordinates × draws) by their ranks among ``admitted``.

    A standard normal sample where both have one distribution. A tie counts half.
    """
    from scipy.special import ndtri
    twice = np.stack([np.searchsorted(a, v, "left") + np.searchsorted(a, v, "right")
                      for a, v in zip(np.sort(admitted, axis=1), values)])
    return ndtri((twice + 1) / (2 * (admitted.shape[1] + 1)))


def _neighbours_ess(scores):
    """The ESS of each row's mean if the row were an AR(1) with the correlation of its neighbouring draws."""
    centred = scores - scores.mean(axis=1, keepdims=True)
    correlation = (centred[:, 1:] * centred[:, :-1]).sum(axis=1) / (centred**2).sum(axis=1)
    # Equal scores have none: a chain that never moves, or one that lies
    # outside all admitted draws.
    correlation[scores.min(axis=1) == scores.max(axis=1)] = 0
    return scores.shape[1] * np.minimum((1 - correlation) / (1 + correlation), 1)


def _shifts(admitted, values):
    """How far ``values`` lie from ``admitted``, with the ESS by ArviZ and by neighbouring draws: (3, 2, coordinates).

    Each comes for the location and for the spread. The location's shift is the
    mean normal score of the values, the spread's that of their distances from
    the admitted draws' median. The scores are bounded, so a heavy tail does not
    decide them.
    """
    from arviz_stats.base import array_stats
    median = np.median(admitted, axis=1)[:, None]
    found = []
    for a, v in ((admitted, values), (np.abs(admitted - median), np.abs(values - median))):
        scores = _normal_scores(a, v)
        found.append((scores.mean(axis=1),
                      array_stats.ess(scores[:, None, :], chain_axis=1, draw_axis=2, method="mean"),
                      _neighbours_ess(scores)))
    return np.stack(found, axis=1)


def compare(admitted, chain, names, *, on_block=None):
    """Compare one chain that was left out unfinished with the admitted chains' draws.

    ``admitted`` and ``chain`` hold ``draws`` (draws × coordinates) and
    ``log_density``. The location or the spread of a coordinate, or of the log
    density, may be shifted (``_shifts``). The ``result`` is

    - ``disagrees`` where one that is judged is shifted by more than 1.5 and the
      chain has settled as a whole (``_SETTLED_SHARE`` and ``_SLOWEST_ESS``);
    - ``unchecked`` where one is shifted by more than 1 otherwise, or where fewer
      than half of the locations are judged;
    - ``agrees`` otherwise.

    ``not_judged`` counts the others, the log density among them.

    A chain that drifts through the admitted draws has a small ESS and is
    ``unchecked``. One that lies outside all of them ``disagrees``, also while
    it moves: its draws cannot tell whether it would have arrived.
    """
    total = len(names) + 1
    unchecked = dict(result="unchecked", not_judged=dict(location=total, spread=total), worst=None)
    if (len(chain["draws"]) < _FEWEST_DRAWS or not len(admitted["draws"]) or
            not all(np.isfinite(t[k]).all() for t in (admitted, chain) for k in ("draws", "log_density"))):
        return unchecked
    found = np.empty((3, 2, total))
    with np.errstate(invalid="ignore", divide="ignore"):
        for start in range(0, len(names), 32):
            stop = min(start + 32, len(names))
            if on_block is not None:
                on_block(start, stop)
            found[..., start:stop] = _shifts(np.ascontiguousarray(admitted["draws"][:, start:stop].T),
                                             np.ascontiguousarray(chain["draws"][:, start:stop].T))
        found[..., -1:] = _shifts(admitted["log_density"][None], chain["log_density"][None])
    shift, neighbours = found[0], found[2]
    size = np.minimum(found[1], neighbours)
    # Effects with a slow scale in common look narrow or wide together, under
    # noise that hides the scale. The log density moves with it.
    size[1] = np.minimum(size[1], size[0, -1])
    judged = size >= _SMALLEST_ESS
    location, spread = (int(n) for n in np.count_nonzero(~judged, axis=1))
    settled = judged[0].mean() >= _SETTLED_SHARE and neighbours[0].min() >= _SLOWEST_ESS
    result = ("disagrees" if settled and (judged & (np.abs(shift) > _PROVEN_SHIFT)).any() else
              "unchecked" if (np.abs(shift) > _LARGEST_SHIFT).any() or 2 * location > total else "agrees")
    # The largest shift, of those that are judged where one of them decided.
    among = judged if result == "disagrees" else np.ones_like(judged)
    measure, index = np.unravel_index(np.argmax(np.where(among, np.abs(shift), -1)), shift.shape)
    where = dict(coordinate=names[index]) if index < len(names) else dict(quantity="log_density")
    ess = float(size[measure, index])
    return dict(result=result, not_judged=dict(location=location, spread=spread),
                worst=dict(where, measure=("location", "spread")[measure], shift=float(shift[measure, index]),
                           ess=ess if np.isfinite(ess) else None))


def _left_out(trace, names, on_block):
    """The report's entry for each chain that was not admitted. Only an unfinished one is compared."""
    return [dict(dict(chain=left["chain"], status=left["status"], draws=left["draws"],
                      divergent_percent=100 * left["divergences"] / left["draws"] if left["draws"] else None),
                 **(dict(result=None) if left["trace"] is None else
                    compare(trace, left["trace"], names, on_block=on_block)))
            for left in trace["left_out"]]


def fit_diagnostics(store, fit_id, fit, bundle):
    """Audit all recorded epochs, summarize the admitted chains' retained draws and compare an unfinished chain's."""
    return diagnose_retained(store, fit_id, fit, bundle.coordinates, bundle.settings["rhat_threshold"])


def diagnose_retained(store, fit_id, fit, coordinates, rhat_threshold, *, on_block=None):
    try:
        trace, finite, divergences = retained_trace(store, fit_id, fit, diagnostics=True)
        result = agreement(trace, coordinates, rhat_threshold, on_block=on_block)
        count = sum(trace["lengths"])
        left_out = _left_out(trace, coordinates, on_block)
        result.update(scope="finite over all chains and epochs; agreement and divergences over admitted final epochs; "
                            "left_out over each other chain's current epoch",
                      finite=finite, divergences=divergences,
                      divergent_percent=100 * divergences / count if count else None, left_out=left_out)
        # The admitted chains can agree because the chain in another mode was
        # the slowest. `ok` says that no chain contradicts them.
        found = {left["result"] for left in left_out}
        if not finite:
            result["status"] = "nonfinite"
        elif "disagrees" in found and result["status"] in ("ok", "unavailable"):
            result["status"] = "disagree"
            result.pop("reason", None)
        elif "unchecked" in found and result["status"] == "ok":
            result["status"] = "unchecked"
        return result
    except (OSError, CompactedTraceError):
        raise
    except Exception as error:
        return dict(status="error", error_type=type(error).__name__, error=str(error))
