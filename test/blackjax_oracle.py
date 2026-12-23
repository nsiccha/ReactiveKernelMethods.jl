"""Same-key NUTS transition oracle for BlackJAX 1.7.1.

Run with python3 -B test/blackjax_oracle.py --backend cpu or with
python3 -B test/blackjax_oracle.py --backend cuda in a GPU slot.
Use --candidate module:factory to test an emission. Put the module on PYTHONPATH.
factory(logdensity_fn, *, max_num_doublings) returns a single-chain function
step(key, state, step_size, inverse_mass) -> (state, info). Bind any fixed
controls in the adapter. State and info must expose the BlackJAX named fields,
including the endpoints. By default its public algorithm is the self-test.

With a diagonal metric the comparison is exact. On an x86 CPU it runs without
fused multiply-add: XLA decides per program where to fuse a product into a sum,
so two programs with the same arithmetic can differ in the last bit of an
energy.

With a dense metric the counts and flags are compared exactly and the floats
to rounding (ROUNDING). BlackJAX moves the position along the gradient of
dot(M p, p) / 2, which it differentiates in both occurrences of p: the sum of
two halved products. A candidate may make the one product M p.

A difference of rounding can change a decision that sits at its threshold: a
turn, a divergence, the choice of the draw. Such a transition then differs in
a count, a flag or a float beyond the bound though nothing is wrong. The
oracle prints every dense transition that is apart and fails only if more
than AT_THRESHOLD of the dense cases of a precision are: a wrong sampler is
apart in nearly all of them.
"""
import sys

# Imports may read installed Julia package trees; never add bytecode there.
sys.dont_write_bytecode = True

import argparse
import os
import platform
from importlib import import_module
from itertools import product

# Importing BlackJAX starts the backend, which reads its flags then.
if platform.machine() == 'x86_64':
    os.environ['XLA_FLAGS'] = os.environ.get('XLA_FLAGS', '') + ' --xla_cpu_max_isa=SSE4_2'

import blackjax
import jax
import jax.numpy as jnp
import numpy as np
from blackjax.mcmc import metrics
from jax import random

from blackjax_gradient_work import check_gradient_work, check_unequal_trajectories


SEEDS = (17, 93, 216)
STEP_SIZES = (0.03125, 0.65, 8.0)
DEPTH = 4
# Largest difference of a float under a dense metric, as a fraction of the
# larger of 1 and the expected value. On the CPU the emitted sampler's one
# product gave no difference at all (23 December 2026): halving is exact, and
# XLA summed the two halved products in the order of the one.
ROUNDING = {'float32': 1e-3, 'float64': 1e-9}
# How many of the 18 dense cases of a precision may be apart by more than that.
AT_THRESHOLD = 1


def transition_keys(key):
    """Momentum key, tree key."""
    return random.split(key, 2)


def doubling_keys(tree_key, doubling):
    """Direction key, subtree key, biased proposal key (zero-based doubling)."""
    return random.split(random.fold_in(tree_key, doubling), 3)


def leaf_key(subtree_key, leaf):
    """Progressive uniform choice key (zero-based leaf; leaf zero is taken)."""
    return random.fold_in(subtree_key, leaf)


def reference(logdensity_fn, *, max_num_doublings):
    kernel = blackjax.nuts.build_kernel()

    def step(key, state, step_size, inverse_mass):
        return kernel(key, state, logdensity_fn, step_size, inverse_mass,
                      max_num_doublings=max_num_doublings)
    return step


def public_algorithm(logdensity_fn, *, max_num_doublings):
    def step(key, state, step_size, inverse_mass):
        sampler = blackjax.nuts(logdensity_fn, step_size, inverse_mass,
                                max_num_doublings=max_num_doublings)
        return sampler.step(key, state)
    return step


def gaussian(q):
    return -0.5 * jnp.vdot(q, q)


def banana(q):
    residual = q[1] - 0.4 * (q[0] ** 2 - 1)
    return -0.5 * (q[0] ** 2 + 2 * residual ** 2 + 0.5 * q[2] ** 2)


def compare(expected, actual, path, rounding=0):
    """Compare names, structure, shapes, dtypes and values.

    Without `rounding` the values are compared raw, which tells the sign of a
    zero and the payload of a NaN. With `rounding`, floats may differ by that
    fraction of the larger of 1 and the expected value, and a value that is not
    finite must be the same one; everything else stays exact. Returns the
    largest such fraction found.
    """
    if hasattr(expected, '_fields'):
        if expected._fields != getattr(actual, '_fields', None):
            raise AssertionError(f"{path}: expected fields {expected._fields}, got {type(actual)}")
        return max((compare(getattr(expected, name), getattr(actual, name), f"{path}.{name}", rounding)
                    for name in expected._fields), default=0.0)
    a, b = np.asarray(expected), np.asarray(actual)
    if a.shape != b.shape or a.dtype != b.dtype:
        raise AssertionError(f"{path}: expected {a.shape} {a.dtype}, got {b.shape} {b.dtype}")
    if rounding and a.dtype.kind == 'f':
        finite = np.isfinite(a)
        same = np.where(finite, np.isfinite(b), (a == b) | (np.isnan(a) & np.isnan(b)))
        with np.errstate(invalid='ignore', over='ignore'):
            fraction = np.where(finite & same, np.abs(b - a) / np.maximum(1, np.abs(a)), 0)
        different = ~same | (fraction > rounding)
        if np.any(different):
            index = tuple(int(dim) for dim in np.argwhere(different)[0])
            raise AssertionError(f"{path}{index}: expected {a[index]!r}, got {b[index]!r}, "
                                 f"apart by more than {rounding:g}")
        return float(np.max(fraction, initial=0.0))
    # Unsigned view also distinguishes NaN payloads and the sign of a zero.
    word = np.dtype(f'u{a.dtype.itemsize}')
    different = a.view(word) != b.view(word)
    if np.any(different):
        index = tuple(int(dim) for dim in np.argwhere(different)[0])
        raise AssertionError(f"{path}{index}: expected {a[index]!r} ({a.view(word)[index]:#x}), "
                             f"got {b[index]!r} ({b.view(word)[index]:#x})")
    return 0.0


def compare_transition(expected, actual, case, rounding=0):
    if not isinstance(actual, tuple) or len(actual) != 2:
        raise AssertionError(f"{case}: expected (state, info)")
    return max(compare(expected[0], actual[0], f"{case} state", rounding),
               compare(expected[1], actual[1], f"{case} info", rounding))


def check_keys():
    key = random.key(17, impl='threefry2x32')
    momentum, tree = transition_keys(key)
    direction, subtree, biased = doubling_keys(tree, 2)
    # Raw words pin the two splits, zero-based indices and all stream roles.
    words = [[1410583977, 344060510], [677216225, 3396477011],
             [3465101723, 3031248285], [145752283, 1904449748],
             [3932281401, 2048518044], [1879870990, 3625017097]]
    for actual, expected in zip((momentum, tree, direction, subtree, biased,
                                 leaf_key(subtree, 3)), words, strict=True):
        np.testing.assert_array_equal(random.key_data(actual), expected)

    # A flat potential has constant momentum and cannot U-turn. Its endpoints
    # and chosen leaf can be decoded as integer offsets in units of one step.
    flat = lambda q: jnp.sum(q * 0)
    q = jnp.zeros(1)
    mass = jnp.ones_like(q)
    state = blackjax.nuts.init(q, flat)
    step_size = 0.125
    kernel = jax.jit(reference(flat, max_num_doublings=DEPTH))
    for seed in SEEDS:
        key = random.key(seed, impl='threefry2x32')
        momentum_key, tree = transition_keys(key)
        p = metrics.default_metric(mass).sample_momentum(momentum_key, q)
        draw, info = kernel(key, state, step_size, mass)
        compare(p, info.momentum, f"seed={seed} info.momentum")
        left = right = chosen = 0
        for depth in range(DEPTH):
            direction, subtree, _ = doubling_keys(tree, depth)
            sign = 1 if random.bernoulli(direction) else -1
            start = right if sign == 1 else left
            # Equal weights in this fixture. The two equal-size trees always
            # accept the incoming subtree at the outer biased choice.
            chosen = start + sign
            for i in range(1, 2 ** depth):
                if random.bernoulli(leaf_key(subtree, i), 1 / (i + 1)):
                    chosen = start + sign * (i + 1)
            if sign == 1:
                right += 2 ** depth
            else:
                left -= 2 ** depth
        def offset(position):
            return round(float((position / (step_size * p))[0]))
        assert int(info.num_integration_steps) == 2 ** DEPTH - 1
        assert (offset(info.trajectory_leftmost_state.position),
                offset(info.trajectory_rightmost_state.position),
                offset(draw.position)) == (left, right, chosen), seed


def check_comparator(state, info):
    """The comparison refuses a changed value, and to rounding it accepts a small difference only."""
    def refused(expected, other, field, rounding=0):
        try:
            compare_transition(expected, other, "control", rounding)
        except AssertionError as exc:
            if field not in str(exc):
                raise
        else:
            raise AssertionError(f"oracle accepted a changed {field}")

    left = info.trajectory_leftmost_state
    flipped = info._replace(is_turning=~info.is_turning)
    refused((state, info), (state._replace(position=state.position + 1), info), 'state.position')
    refused((state, info), (state, flipped), 'info.is_turning')
    refused((state, info), (state, info._replace(trajectory_leftmost_state=left._replace(momentum=-left.momentum))),
            'info.trajectory_leftmost_state.momentum')

    # To rounding: a value that is not finite must be the same one, a flag is
    # still exact, and a float may move by less than the bound and no further.
    rounding = ROUNDING[np.asarray(state.position).dtype.name]
    scale = np.maximum(1, np.abs(state.position))
    density = lambda value: state._replace(logdensity=np.full_like(state.logdensity, value))
    refused((state, info), (density(np.nan), info), 'state.logdensity', rounding)
    refused((density(np.nan), info), (state, info), 'state.logdensity', rounding)
    refused((density(np.inf), info), (density(-np.inf), info), 'state.logdensity', rounding)
    refused((state, info), (state, flipped), 'info.is_turning', rounding)
    refused((state, info), (state._replace(position=state.position + 4 * rounding * scale), info),
            'state.position', rounding)
    near = state._replace(position=state.position + rounding * scale / 4)
    refused((state, info), (near, info), 'state.position')
    assert 0 < compare_transition((state, info), (near, info), "control", rounding) <= rounding
    assert compare_transition((density(np.nan), info), (density(np.nan), info), "control", rounding) == 0


def check_parity(candidate, dtype):
    grid = list(product(SEEDS, STEP_SIZES))
    keys = jnp.stack([random.key(seed, impl='threefry2x32') for seed, _ in grid])
    sizes = jnp.array([eps for _, eps in grid], dtype=dtype)
    positions = jnp.array([[0.3 + 0.001 * seed, -0.7, 0.5] for seed, _ in grid], dtype=dtype)
    masses = {'diag': [0.5, 1.5, 0.8],
              'dense': [[1.3, 0.25, -0.1], [0.25, 0.85, 0.2], [-0.1, 0.2, 0.7]]}
    seen = set()
    count = 0
    apart = 0.0
    beyond = {}
    for target in (gaussian, banana):
        states = jax.vmap(lambda q: blackjax.nuts.init(q, target))(positions)
        steps = [factory(target, max_num_doublings=DEPTH) for factory in (reference, candidate)]
        scalar = [jax.jit(step) for step in steps]
        batched = [jax.jit(jax.vmap(step, in_axes=(0, 0, 0, None))) for step in steps]
        for label, values in masses.items():
            mass = jnp.array(values, dtype)
            rounding = ROUNDING[dtype.__name__] if label == 'dense' else 0
            batch_results = [jax.device_get(step(keys, states, sizes, mass)) for step in batched]
            for i, (seed, eps) in enumerate(grid):
                state = jax.tree.map(lambda x: x[i], states)
                one = [jax.device_get(step(keys[i], state, sizes[i], mass)) for step in scalar]
                batch = [jax.tree.map(lambda x: x[i], result) for result in batch_results]
                case = f"{dtype.__name__} {target.__name__} {label} seed={seed} step_size={eps}"
                for layout, (ref, result) in (('scalar', one), ('vmap', batch)):
                    try:
                        apart = max(apart, compare_transition(ref, result, f"{case} {layout}", rounding))
                    except AssertionError as error:
                        if not rounding:
                            raise
                        beyond.setdefault(case, []).append(str(error))
                    info = ref[1]
                    if info.is_divergent:
                        seen.add('divergent')
                    if info.is_turning:
                        seen.add('turning')
                    if info.num_integration_steps == 2 ** DEPTH - 1:
                        seen.add('full tree')
                    count += 1
                if count == 2:
                    check_comparator(*one[0])
    assert seen == {'divergent', 'turning', 'full tree'}, seen
    for found in beyond.values():
        for text in found:
            print(f"apart: {text}", flush=True)
    if len(beyond) > AT_THRESHOLD:
        raise AssertionError(f"{len(beyond)} dense cases are apart by more than rounding; "
                             f"at most {AT_THRESHOLD} can be a decision at its threshold")
    print(f"{dtype.__name__}: {count} keyed transitions, bitwise with a diagonal metric and "
          f"within {ROUNDING[dtype.__name__]:g} with a dense one (largest difference {apart:.1e}, "
          f"{len(beyond)} dense cases apart at a threshold); "
          "turning, divergence and full trees exercised", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--backend', choices=('cpu', 'cuda'), required=True)
    parser.add_argument('--candidate', metavar='MODULE:FACTORY')
    args = parser.parse_args()
    if blackjax.__version__ != '1.7.1':
        raise RuntimeError(f"oracle requires BlackJAX 1.7.1, found {blackjax.__version__}")
    device = jax.devices()[0]
    if device.platform != ('gpu' if args.backend == 'cuda' else 'cpu') or (
            args.backend == 'cuda' and 'cuda' not in device.client.platform_version.lower()):
        raise RuntimeError(f"requested {args.backend}, got {device} {device.client.platform_version}")
    candidate = public_algorithm
    if args.candidate:
        module, name = args.candidate.split(':')
        candidate = getattr(import_module(module), name)
    print(f"BlackJAX {blackjax.__version__}, JAX {jax.__version__}, {device.device_kind}, "
          f"candidate={args.candidate or 'BlackJAX public API (self-test)'}", flush=True)
    for dtype in (jnp.float32, jnp.float64):
        with jax.enable_x64(dtype == jnp.float64):
            check_keys()
            check_parity(candidate, dtype)
            check_gradient_work(candidate, dtype)
            if dtype == jnp.float32:
                check_unequal_trajectories(reference, candidate)


if __name__ == '__main__':
    main()
