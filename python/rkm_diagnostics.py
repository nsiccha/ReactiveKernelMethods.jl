"""Agreement of the admitted chains' final epochs, in exported model coordinates."""
import numpy as np

from rkm_trace import retained_trace


def _extreme(values, names, *, largest):
    valid = np.flatnonzero(~np.isnan(values))
    if not len(valid):
        return None, None
    choose = np.argmax if largest else np.argmin
    index = int(valid[choose(values[valid])])
    value = float(values[index])
    where = dict(coordinate=names[index]) if index < len(names) else dict(quantity="log_density")
    return ("Infinity" if np.isposinf(value) else value), where


def agreement(trace, names, threshold):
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
    # Evaluate density separately so the coordinate matrix needs no appended copy.
    with np.errstate(invalid="ignore", divide="ignore"):
        for field, function, method in (("max_rhat", array_stats.rhat, "rank"),
                                        ("min_bulk_ess", array_stats.ess, "bulk"),
                                        ("min_tail_ess", array_stats.ess, "tail")):
            kwargs = dict(chain_axis=0, draw_axis=1, method=method)
            if method == "tail":
                kwargs["prob"] = (0.05, 0.95)
            values = np.append(function(draws, **kwargs), function(density, **kwargs))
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


def fit_diagnostics(store, fit_id, fit, bundle):
    """Audit all recorded epochs and summarize only admitted, retained draws."""
    try:
        trace, finite, divergences = retained_trace(store, fit_id, fit, diagnostics=True)
        result = agreement(trace, bundle.coordinates, bundle.settings["rhat_threshold"])
        count = sum(trace["lengths"])
        result.update(scope="finite over all chains and epochs; agreement and divergences over admitted final epochs",
                      finite=finite, divergences=divergences,
                      divergent_percent=100 * divergences / count if count else None)
        if not finite:
            result["status"] = "nonfinite"
        return result
    except OSError:
        raise
    except Exception as error:
        return dict(status="error", error_type=type(error).__name__, error=str(error))
