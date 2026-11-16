"""BlackJAX target binding. The method and its mathematics are emitted from Julia.

Pass ``make_nuts(logdensity_factory)`` as the method's ``nuts`` binding.
The density factory takes current centring controls and returns a log density.
Both targets expose one retained draw per transition as scoring evidence.
"""
import blackjax
import jax
import jax.numpy as jnp
from typing import NamedTuple


def nuts_step(*args):
    raise ValueError("bind nuts with rkm_blackjax.make_nuts(logdensity_factory)")


def make_nuts(logdensity_factory, max_tree_depth=10):
    kernel = blackjax.nuts.build_kernel()

    def step(key, position, stepsize, inverse_mass, control):
        with jax.enable_x64(position.dtype == jnp.float64):
            logdensity = logdensity_factory(control)
            next_key, step_key = jax.random.split(key)
            state = blackjax.nuts.init(position, logdensity)
            state, info = kernel(
                step_key, state, logdensity, stepsize, inverse_mass,
                max_num_doublings=max_tree_depth,
            )
            return (next_key, state.position, state.logdensity_grad,
                    info.acceptance_rate, info.is_divergent)

    return step


def sampler_init(*args):
    raise ValueError("bind sampler_init with make_adaptive_nuts(logdensity_factory)")


def sampler_step(*args):
    raise ValueError("bind sampler_step with make_adaptive_nuts(logdensity_factory)")


def sampler_tuning(*args):
    raise ValueError("bind sampler_tuning with make_adaptive_nuts(logdensity_factory)")


class AdaptiveState(NamedTuple):
    chain: object
    adaptation: object
    step: object


def make_adaptive_nuts(logdensity_factory, *, window_length=100,
                       target_acceptance_rate=0.8, max_tree_depth=10,
                       is_mass_matrix_diagonal=True):
    """Bind BlackJAX NUTS and its public incremental window adaptation.

    Each centring window runs a complete BlackJAX tuning schedule that starts
    from the step size and inverse mass matrix the method passes in:
    the values the previous window ended with. The method consumes one retained
    draw per transition for nonlinear scoring; it does not claim access to
    BlackJAX's internal trajectory leaves. ``window_length`` is static for this
    binding and must match the method. Metrics are diagonal by default;
    ``is_mass_matrix_diagonal=False`` selects dense window adaptation.
    Sampler defaults follow the position precision in a public JAX context;
    the caller's x64 setting is restored on return. Initial opaque leaves are
    materialized in that context so a surrounding scan has stable dtypes.
    """
    from blackjax.adaptation.window_adaptation import base, build_schedule

    if window_length < 3:
        raise ValueError("window_length must be at least three")
    adapt_init, adapt_update, adapt_final = base(is_mass_matrix_diagonal, target_acceptance_rate)
    with jax.enable_x64(False):
        schedule = build_schedule(window_length)
    kernel = blackjax.nuts.build_kernel()

    def check_window(length):
        if length != window_length:
            raise ValueError("method and sampler window lengths differ")

    def initialize(key, position, control, length, step_size, inverse_mass):
        with jax.enable_x64(position.dtype == jnp.float64):
            jax.debug.callback(check_window, length)
            chain = blackjax.nuts.init(position, logdensity_factory(control))
            adaptation = adapt_init(position, jnp.asarray(step_size, position.dtype))
            inverse_mass = jnp.asarray(inverse_mass, position.dtype)
            # Warm start: the public state fields carry the previous window's metric.
            adaptation = adaptation._replace(
                inverse_mass_matrix=inverse_mass,
                imm_state=adaptation.imm_state._replace(inverse_mass_matrix=inverse_mass))
            return jax.tree.map(jnp.asarray, AdaptiveState(
                chain, adaptation, jnp.asarray(0, dtype=jnp.int32)))

    def step(key, state, control, adapting, window_end):
        with jax.enable_x64(state.chain.position.dtype == jnp.float64):
            next_key, step_key = jax.random.split(key)
            chain, info = kernel(
                step_key, state.chain, logdensity_factory(control),
                state.adaptation.step_size, state.adaptation.inverse_mass_matrix,
                max_num_doublings=max_tree_depth,
            )

            def tune(adaptation):
                updated = adapt_update(adaptation, schedule[state.step],
                                       chain.position, info.acceptance_rate)

                def finish(value):
                    step_size, inverse_mass_matrix = adapt_final(value)
                    return value._replace(step_size=step_size,
                                          inverse_mass_matrix=inverse_mass_matrix)

                return jax.lax.cond(window_end, finish, lambda x: x, updated)

            adaptation = jax.lax.cond(adapting, tune, lambda x: x, state.adaptation)
            next_state = AdaptiveState(chain, adaptation, state.step + adapting)
            return (next_key, next_state, chain.position, chain.logdensity_grad,
                    chain.logdensity, info.is_divergent)

    def tuning(state):
        return state.adaptation.step_size, state.adaptation.inverse_mass_matrix

    return dict(sampler_init=initialize, sampler_step=step, sampler_tuning=tuning)
