"""Quorum thresholds and reading for an emitted method."""
import numpy as np
import jax.numpy as jnp


def quorum_thresholds(stuck_stepsize_ratio=10.0, max_admitted_divergent_fraction=0.1,
                      max_admitted_log_mass_gap=25.0, log_mass_gap_standard_errors=4.0,
                      warmup_stepsize_margin=10.0, running_reference=True):
    """The admission kernel's threshold vector, as `CHAIN_VERDICT_DEFAULTS` in src/quorum.jl.

    The defaults are WarmupHMC's completion quorum's. Inf, 1 and Inf switch the
    first three checks off, and `warmup_stepsize_margin=inf` the early stop of a
    chain whose step size collapsed. With `running_reference=False` only finished
    chains are the reference of a score, as in WarmupHMC.
    """
    if not stuck_stepsize_ratio >= 1:
        raise ValueError("stuck_stepsize_ratio must be at least 1 (inf switches it off)")
    if not 0 <= max_admitted_divergent_fraction <= 1:
        raise ValueError("max_admitted_divergent_fraction must lie in [0, 1]")
    if not max_admitted_log_mass_gap >= 0:
        raise ValueError("max_admitted_log_mass_gap must be nonnegative (inf switches it off)")
    if not 0 <= log_mass_gap_standard_errors < np.inf:
        raise ValueError("log_mass_gap_standard_errors must be nonnegative and finite")
    if not warmup_stepsize_margin >= 1:
        raise ValueError("warmup_stepsize_margin must be at least 1 (inf switches the early stop off)")
    return jnp.asarray([stuck_stepsize_ratio, max_admitted_divergent_fraction,
                        max_admitted_log_mass_gap, log_mass_gap_standard_errors,
                        warmup_stepsize_margin, 1.0 if running_reference else 0.0], dtype=float)


def value(method, state, name):
    """Read a valid output, including a leading batch produced by vmap."""
    index = method.QUANTITIES.index(name)
    if not np.all(np.asarray(state[1][..., index])):
        raise ValueError(f"{name} is not materialized; use its generated reader")
    return state[0][index]
