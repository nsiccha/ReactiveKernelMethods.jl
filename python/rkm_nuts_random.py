"""JAX random bindings for a single reactive NUTS transition."""
import jax
import jax.numpy as jnp
from jax.scipy.linalg import cholesky, solve_triangular


def _factor(metric):
    lower = cholesky(metric, lower=True)
    identity = jnp.broadcast_to(jnp.eye(metric.shape[-1], dtype=metric.dtype), metric.shape)
    return solve_triangular(lower, identity, lower=True, trans="T")


@jax.custom_batching.custom_vmap
def refresh_factor(metric, factor, changed):
    """Reuse the momentum transform between dense metric updates."""
    return jax.lax.cond(changed, lambda: _factor(metric), lambda: factor)


@refresh_factor.def_vmap
def _refresh_lanes(size, batched, metric, factor, changed):
    # vmap of a per-lane cond computes both branches on every leapfrog
    # step. Put the expensive factorization behind a single batch test.
    metric, factor, changed = (x if mapped else jnp.broadcast_to(x, (size,) + x.shape)
                               for mapped, x in zip(batched, (metric, factor, changed)))
    def update():
        return jnp.where(changed[:, None, None], _factor(metric), factor)
    return jax.lax.cond(jnp.any(changed), update, lambda: factor), True


def momentum_and_tree(step_key, position, inverse_mass):
    """Draw Gaussian momentum and return the key for trajectory expansion."""
    if position.ndim != 1:
        raise ValueError("position must be a vector")
    momentum_key, tree_key = jax.random.split(step_key)
    noise = jax.random.normal(momentum_key, position.shape, position.dtype)
    if inverse_mass.shape == position.shape:
        momentum = (1 / jnp.sqrt(inverse_mass)) * noise
    elif inverse_mass.shape == (position.size, position.size):
        # BlackJAX forms the inverse factor before the matvec. Solving with
        # noise as the RHS rounds differently for the same transition key.
        factor = _factor(inverse_mass)
        momentum = jnp.dot(factor, noise, precision=jax.lax.Precision.HIGHEST)
    else:
        raise ValueError("inverse mass must be a diagonal vector or a square matrix matching position")
    return momentum, tree_key


def doubling(tree_key, depth0):
    """Draw the expansion direction and split the two proposal-choice streams."""
    level_key = jax.random.fold_in(tree_key, depth0)
    direction_key, subtree_key, choice_key = jax.random.split(level_key, 3)
    return jax.random.bernoulli(direction_key), subtree_key, choice_key


def choose_leaf(subtree_key, leaf0, probability):
    return jax.random.bernoulli(jax.random.fold_in(subtree_key, leaf0), probability)


def choose_doubling(choice_key, probability):
    return jax.random.bernoulli(choice_key, probability)
