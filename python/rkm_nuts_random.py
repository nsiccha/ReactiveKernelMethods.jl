"""JAX random bindings for a single reactive NUTS transition."""
import jax
import jax.numpy as jnp
from jax.scipy.linalg import cholesky, solve_triangular


def momentum_and_tree(step_key, position, inverse_mass):
    """Draw Gaussian momentum and return the key for trajectory expansion."""
    if position.ndim != 1:
        raise ValueError("position must be a vector")
    momentum_key, tree_key = jax.random.split(step_key)
    noise = jax.random.normal(momentum_key, position.shape, position.dtype)
    if inverse_mass.shape == position.shape:
        momentum = (1 / jnp.sqrt(inverse_mass)) * noise
    elif inverse_mass.shape == (position.size, position.size):
        lower = cholesky(inverse_mass, lower=True)
        # BlackJAX forms the inverse factor before the matvec. Solving with
        # noise as the RHS rounds differently for the same transition key.
        identity = jnp.eye(position.size, dtype=inverse_mass.dtype)
        factor = solve_triangular(lower, identity, lower=True, trans="T")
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
