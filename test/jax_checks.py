"""Runtime checks and branches under a map over chains: the helper, the modules of jax_checks.jl and the drivers' sites.

Usage: python test/jax_checks.py [directory written by test/jax_checks.jl]
"""
import sys

# Imports may read installed Julia package trees; never add bytecode there.
sys.dont_write_bytecode = True

import ast
from collections import Counter
from functools import partial
import importlib
from itertools import permutations
from pathlib import Path

import jax

jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp
from jax.experimental import checkify
import numpy as np

PYTHON = Path(__file__).resolve().parents[1] / "python"
sys.path.insert(0, str(PYTHON))
from rkm_checks import Checks, collected, compiled, guarded, lanes
import rkm_svi

BOUNDS = "BoundsError: index outside array axis 1"


def raises(call, error, text):
    try:
        jax.block_until_ready(call())
    except error as raised:
        assert text in str(raised), raised
        return
    raise AssertionError(f"expected {error.__name__}: {text}")


def equal(actual, expected):
    assert np.shape(actual) == np.shape(expected), (np.shape(actual), np.shape(expected))
    np.testing.assert_array_equal(actual, expected)


def kernel(x, i):
    """A kernel as ReactiveKernels emits it with runtime_checks = :checkify: it collects its own check."""
    def body():
        checkify.check((i >= 0) & (i < x.shape[0]), BOUNDS)
        return x[jnp.clip(i, 0, x.shape[0] - 1)]
    error, value = checkify.checkify(body)()
    checkify.check_error(error)
    return value


def test_helper():
    xs = jnp.arange(6.0).reshape(2, 3)
    inside, outside = jnp.array([1, 2]), jnp.array([1, 7])
    every, first = jnp.array([True, True]), jnp.array([True, False])

    # One chain of a fit: a loop that runs as long as the chain needs, and a
    # branch that only some chains take.
    def chain(x, n, i, take):
        def body(carry):
            k, total = carry
            return k + 1, total + jax.lax.cond(take, lambda: kernel(x, i), lambda: jnp.zeros((), x.dtype))
        return jax.lax.while_loop(lambda c: c[0] < n, body, (jnp.asarray(0), jnp.zeros((), x.dtype)))[1]

    n = jnp.array([3, 1])
    run = compiled(lambda x, n, i, take: lanes(chain)(x, n, i, take))
    equal(run(xs, n, inside, every), [3., 5.])
    # The second chain's index is outside the array in the branch it does not take.
    equal(run(xs, n, outside, first), [3., 0.])
    # It takes the branch: the check fails, and the call raises on the host.
    raises(lambda: run(xs, n, outside, every), checkify.JaxRuntimeError, BOUNDS)
    # checkify around the map reports the branch nobody took, and refuses the loop.
    one = lambda x, i, take: jax.lax.cond(take, lambda: kernel(x, i), lambda: jnp.zeros((), x.dtype))
    false_error, _ = jax.jit(checkify.checkify(jax.vmap(one)))(xs, outside, first)
    raises(false_error.throw, checkify.JaxRuntimeError, BOUNDS)
    raises(lambda: jax.jit(checkify.checkify(jax.vmap(chain)))(xs, n, inside, every), ValueError, "batched while")

    # What the drivers ask of a compiled program besides calling it.
    lowered = run.lower(xs, n, inside, every)
    assert lowered.out_info.shape == (2,) and lowered.as_text()
    executable = lowered.compile()
    assert executable.memory_analysis() is not None or jax.default_backend() != "cpu"
    equal(executable(xs, n, inside, every), [3., 5.])
    raises(lambda: executable(xs, n, outside, every), checkify.JaxRuntimeError, BOUNDS)

    # The replica driver's shape: a ladder per fit, a scan whose step maps the
    # temperatures, and under a gradient a branch on the temperature.
    export = collected(kernel)

    def density(x, i, beta):
        return jax.lax.cond(beta == 0, lambda: jnp.sum(x), lambda: beta * export(x, i))

    def replica(x, i, beta):
        value, gradient = jax.value_and_grad(density)(x, i, beta)
        return value + jnp.sum(gradient)

    def ladder(x, i, betas, width):
        def step(carry, t):
            values = lanes(replica, in_axes=(None, 0, 0))(x, i, betas)
            return carry + jnp.sum(values), values
        return jax.lax.scan(step, jnp.zeros((), x.dtype), jnp.arange(width))

    segments = compiled(lanes(ladder, in_axes=(0, 0, None, None)), static_argnums=3)
    betas = jnp.array([0., .5, 1.])
    fine = jnp.array([[0, 0, 0], [0, 0, 0]])
    cold = jnp.array([[9, 0, 0], [0, 0, 0]])   # outside only where beta is zero: never read
    warm = jnp.array([[0, 0, 0], [0, 9, 0]])
    equal(segments(xs, fine, betas, 2)[0], [15., 42.])
    equal(segments(xs, cold, betas, 2)[0], [15., 42.])
    raises(lambda: segments(xs, warm, betas, 2), checkify.JaxRuntimeError, BOUNDS)

    # An exported function at the top of a compiled program, with a donated argument.
    branch = collected(one)
    top = compiled(lambda x, i, take: branch(x, i, take) + 1, donate_argnums=0)
    equal(top(xs[0] + 0, 1, True), 2.)
    equal(top(xs[0] + 0, 7, False), 1.)
    raises(lambda: top(xs[0] + 0, 7, True), checkify.JaxRuntimeError, BOUNDS)
    equal(compiled(lambda x: x + 1)(xs), xs + 1)

    # Called directly, a failed check raises; jax.jit has no place for it.
    equal(branch(xs[0], 1, True), 1.)
    raises(lambda: branch(xs[0], 7, True), checkify.JaxRuntimeError, BOUNDS)
    equal(lanes(chain)(xs, n, inside, every), [3., 5.])
    raises(lambda: lanes(chain)(xs, n, outside, every), checkify.JaxRuntimeError, BOUNDS)
    for staged in (lambda: jax.jit(branch)(xs[0], 7, True), lambda: jax.jit(lanes(chain))(xs, n, inside, every)):
        raises(staged, ValueError, "not functionalized")

    # A map inside a branch of the compiled program cannot hand its checks out.
    def branchy(x, n, i, take, go):
        return jax.lax.cond(go, lambda: lanes(chain)(x, n, i, take), lambda: jnp.zeros(2, x.dtype))
    raises(lambda: compiled(branchy)(xs, n, inside, every, True), ValueError, "rkm_checks.collected")

    # An export whose own branch maps chains, as the emitted quorum operations
    # do. JAX's checkify allows it where no mapped loop depends on the chain.
    def quorum(x, i, take, go):
        return jax.lax.cond(go, lambda: lanes(one)(x, i, take), lambda: jnp.zeros(2, x.dtype))
    rounds = compiled(collected(quorum))
    equal(rounds(xs, inside, every, True), [1., 5.])
    equal(rounds(xs, outside, first, True), [1., 0.])
    equal(rounds(xs, outside, every, False), [0., 0.])
    raises(lambda: rounds(xs, outside, every, True), checkify.JaxRuntimeError, BOUNDS)
    # Where one depends on the chain, a JAX either refuses the program or runs it with these values: the loop holds no
    # check of its own, since `lanes` has collected them inside the map.
    depends = compiled(collected(branchy))
    try:
        values = depends(xs, n, inside, every, True)
    except ValueError as refused:
        assert "batched while" in str(refused), refused
    else:
        equal(values, [3., 5.])
        equal(depends(xs, n, outside, first, True), [3., 0.])
        equal(depends(xs, n, outside, every, False), [0., 0.])
        raises(lambda: depends(xs, n, outside, every, True), checkify.JaxRuntimeError, BOUNDS)

    # A module emitted with the default :raise needs neither.
    assert Checks("raise").lanes is jax.vmap and Checks("raise").compiled is jax.jit
    assert Checks("checkify").lanes is lanes and Checks("checkify").compiled is compiled
    raises(lambda: Checks("nan"), ValueError, "runtime_checks is one of")
    raises(lambda: Checks("debug_check"), ValueError, "would not see its failed checks")
    print("rkm_checks: a failed check raises under the map; a branch a chain never took does not")


def names_array(program, shape, *args):
    """Whether the traced ``program`` names an array of ``shape``, with its axes in any order."""
    text = str(jax.make_jaxpr(program)(*args))
    return any("f64[" + ",".join(map(str, axes)) + "]" in text for axes in permutations(shape))


def same_bits(actual, expected):
    for a, b in zip(jax.tree.leaves(actual), jax.tree.leaves(expected), strict=True):
        if jax.dtypes.issubdtype(a.dtype, jax.dtypes.prng_key):
            a, b = jax.random.key_data(a), jax.random.key_data(b)
        a, b = np.asarray(a), np.asarray(b)
        assert a.dtype == b.dtype and a.shape == b.shape and a.tobytes() == b.tobytes(), (a, b)


close = partial(np.testing.assert_allclose, rtol=1e-12, atol=1e-12)
# A target's data, shared by the chains. The products with `HALVES` are exact, whatever the order of a sum. Those with
# `TENTHS` are not, and one matrix for all chains may be summed in another order than a copy for each.
HALVES = jnp.asarray(np.tile(np.eye(4) / 2, (4, 1)))
TENTHS = jnp.asarray((1 + np.arange(28).reshape(7, 4) % 7) / 10)
POINTS = jnp.asarray(np.arange(1., 13).reshape(3, 4) / 8)
MIXED = jnp.array([True, False, True])


def chain_of(branch, W, active, inner, x, key, group, rounds=3):
    """One chain: a loop whose branch, with another in it, evaluates a target that closes over ``W`` and ``group``."""
    def target(x):
        checkify.check(jnp.all(jnp.isfinite(x)), "the point is not finite")
        gradient = -(W.T @ (W @ x)) + x[group]
        return jnp.vdot(x, gradient) / 2, gradient

    def round(_, state):
        x, density, count, seen, key = state

        def step():
            # The keys are split inside the branch, as a transition splits its own.
            following, draw = jax.random.split(key)
            moved = x + jax.random.randint(draw, x.shape, 0, 8) / 8
            density_there, gradient = target(moved)
            return moved + gradient / 8, density_there, count + 1, ~seen, following
        keep = lambda: (x, density, count, seen, key)
        return branch(active, lambda: branch(inner, step, keep), keep)
    return jax.lax.fori_loop(0, rounds, round, (x, jnp.zeros(()), jnp.asarray(0), jnp.asarray(False), key))


def plain(x):
    x = jax.random.key_data(x) if jax.dtypes.issubdtype(x.dtype, jax.dtypes.prng_key) else x
    return np.asarray(x, dtype=int) if x.dtype == bool else np.asarray(x)


def all_close(actual, expected):
    jax.tree.map(lambda a, b: close(plain(a), plain(b)), actual, expected)


def test_guarded():
    C = len(POINTS)
    keys = jax.random.split(jax.random.key(5), C)
    inner, groups = jnp.array([True, True, False]), jnp.array([[0, 1, 2, 3], [3, 3, 0, 0], [1, 0, 3, 2]])

    # Each kind of value that differs between chains, read by an arm that was not given it. `custom_vmap` refuses one
    # that a function closes over, so the helper has to find them all. This part comes first: a helper that leaves one
    # behind stops every later part too, with less clear words.
    reads = {
        "a point": (POINTS[:, 0], lambda v: v + 1),
        "a counter": (jnp.arange(C), lambda v: v + 1),
        "a flag": (~MIXED, lambda v: ~v),
        "a key": (keys, lambda v: jax.random.split(v)[0]),
        "a key's words": (jax.random.key_data(keys), lambda v: v[::-1]),
        "a stream's key": (jnp.arange(C, dtype=jnp.uint64) + np.uint64(2**63), lambda v: v ^ 1),
        "the rows of a chain's data": (groups, lambda v: v[::-1]),
    }
    for kind, (values, change) in reads.items():
        one = lambda branch: jax.vmap(lambda on, v: branch(on, lambda: change(v), lambda: v))
        try:
            result = one(guarded)(MIXED, values)
        except Exception as refused:
            raise AssertionError(f"rkm_checks.guarded does not hand {kind} that differs between chains to its arms: "
                                 "`_opened` has to return every traced value that an arm reads") from refused
        same_bits(result, one(jax.lax.cond)(MIXED, values))
    # Arms that read nothing of a chain, and a condition that is one value.
    equal(jax.vmap(lambda on: guarded(on, lambda: TENTHS[0, 0], lambda: jnp.zeros(())))(MIXED), [.1, 0., .1])
    equal(guarded(True, lambda: jnp.asarray(1), lambda: jnp.asarray(2)), 1)
    raises(lambda: guarded(True, lambda: jnp.asarray(1), lambda: jnp.asarray(2.)), TypeError, "")

    # Data that all chains share stay one array, and so do those of each of two fits. JAX's own branch copies them.
    for W, agree in ((HALVES, same_bits), (TENTHS, all_close)):
        chains = lambda branch: lanes(partial(chain_of, branch), in_axes=(None, 0, 0, 0, 0, 0))
        args = (W, MIXED, inner, POINTS, keys, groups)
        today, proposed = compiled(chains(jax.lax.cond)), compiled(chains(guarded))
        assert names_array(today.executable, (C, *W.shape), *args), "jax.lax.cond copies nothing: is the guard needed?"
        assert not names_array(proposed.executable, (C, *W.shape), *args)
        expected, result = today(*args), proposed(*args)
        agree(result, expected)
        same_bits(result[2:], expected[2:])    # counters, flags and keys
        equal(result[2], [3, 0, 0])
        moved = np.any(plain(result[4]) != plain(keys), axis=1)
        equal(moved, [True, False, False])

        both = (jnp.stack([W, 2 * W]), *(jnp.stack([a, a[::-1]]) for a in args[1:]))
        fits = compiled(lanes(chains(guarded)))
        assert not names_array(fits.executable, (2, C, *W.shape), *both)
        agree(jax.tree.map(lambda a: a[0], fits(*both)), result)

    # One condition for all chains stays a branch, and what no chain changes stays one value: `out_axes` refuses others.
    def shared(on, x, n):
        return guarded(on, lambda: (x - TENTHS.T @ (TENTHS @ x), n + 1), lambda: (x, n))
    together = jax.vmap(shared, in_axes=(None, 0, None), out_axes=(0, None))
    assert "cond[" in str(jax.make_jaxpr(together)(jnp.asarray(True), POINTS, jnp.asarray(4)))
    assert not names_array(together, (C, *TENTHS.shape), jnp.asarray(True), POINTS, jnp.asarray(4))
    for on, count in ((True, 5), (False, 4)):
        points, n = together(jnp.asarray(on), POINTS, jnp.asarray(4))
        equal(n, count)
        close(points, POINTS - POINTS @ TENTHS.T @ TENTHS if on else POINTS)

    # A check fails for the chains that take its arm, and for no other.
    check = compiled(lanes(partial(chain_of, guarded, rounds=1), in_axes=(None, 0, 0, 0, 0, 0)))
    broken = POINTS.at[1].set(jnp.nan)
    equal(check(TENTHS, MIXED, inner, broken, keys, groups)[2], [1, 0, 0])
    raises(lambda: check(TENTHS, ~MIXED, inner, broken, keys, groups), checkify.JaxRuntimeError, "not finite")
    other = compiled(lanes(lambda on, x, i: guarded(on, lambda: x[0], lambda: kernel(x, i))))
    equal(other(MIXED, POINTS, jnp.array([9, 1, 9])), [POINTS[0, 0], POINTS[1, 1], POINTS[2, 0]])
    raises(lambda: other(MIXED, POINTS, jnp.array([0, 9, 0])), checkify.JaxRuntimeError, BOUNDS)

    # Derivatives. The second chain's square root is invalid, in the arm that it does not take. By hand, with the root
    # in either arm.
    x, w = jnp.array([3., -2., 8.]), jnp.asarray(1.)
    root, product = lambda x, w: jnp.sqrt(x + w), lambda x, w: x * w
    for on, first, second in ((MIXED, root, product), (~MIXED, product, root)):
        one = lambda on, x, w: guarded(on, lambda: first(x, w), lambda: second(x, w))
        whole = lambda x, w: jnp.sum(jax.vmap(one, in_axes=(0, 0, None))(on, x, w))
        by_chain = jax.vmap(jax.grad(one, argnums=(1, 2)), in_axes=(0, 0, None))(on, x, w)
        for in_x, in_w in (jax.grad(whole, argnums=(0, 1))(x, w), (by_chain[0], jnp.sum(by_chain[1]))):
            close(in_x, [1 / 4, 1, 1 / 6])
            close(in_w, -19 / 12)
        close(jax.jvp(lambda w: whole(x, w), (w,), (w,))[1], -19 / 12)

    def total(branch, W, points):
        run = lanes(partial(chain_of, branch), in_axes=(None, 0, 0, 0, 0, 0))
        error, state = checkify.checkify(run)(W, MIXED, inner, points, keys, groups)
        return jnp.sum(state[0]) + jnp.sum(state[1]), (error, state[2])
    (expected, _), (actual, (error, count)) = (
        jax.grad(partial(total, branch), argnums=(0, 1), has_aux=True)(TENTHS, POINTS) for branch in (jax.lax.cond, guarded))
    error.throw()
    equal(count, [3, 0, 0])
    assert np.any(np.asarray(expected[0]))
    all_close(actual, expected)
    print("guarded: a branch around the target copies nothing that chains share, and gives what jax.lax.cond gives")


def test_emitted(directory):
    sys.path.insert(0, directory)
    raising, checked = importlib.import_module("raising"), importlib.import_module("checked")
    kernels, slices = importlib.import_module("checked_kernels"), importlib.import_module("checked_slices")
    assert not hasattr(raising, "RUNTIME_CHECKS") and Checks.of(raising).mode == "raise"
    for module in (checked, checked.bind(), kernels, slices):
        assert module.RUNTIME_CHECKS == "checkify" and Checks.of(module).mode == "checkify"
    checks = Checks.of(checked, "checked.py")
    checks.require(kernels, "checked_kernels.py")
    raises(lambda: checks.require(raising, "raising.py"), ValueError,
           "raising.py was emitted with runtime_checks = :raise and checked.py with :checkify")

    x = jnp.array([[1., 2., 3.], [4., 5., 6.]])
    y = jnp.array([.5, .25])
    inside, outside = jnp.array([2, 3]), jnp.array([2, 7])
    every, first = jnp.array([True, True]), jnp.array([True, False])
    step = checks.compiled(checks.lanes(checked.transition))
    equal(step(x, inside, every, y)[0], [2., 6.])
    equal(step(x, outside, first, y)[0], [2., .25])
    raises(lambda: step(x, outside, every, y), checkify.JaxRuntimeError, BOUNDS)
    # The default module under the same map: its check calls the host, also
    # for the chain that never took the branch.
    plain = jax.jit(jax.vmap(raising.transition))
    equal(plain(x, inside, every, y)[0], [2., 6.])
    raises(lambda: plain(x, outside, first, y), Exception, "BoundsError")

    # Called directly and compiled without a map.
    equal(checked.transition(x[0], 2, True, .5)[0], 2.)
    raises(lambda: checked.transition(x[0], 7, True, .5), checkify.JaxRuntimeError, BOUNDS)
    alone = checks.compiled(checked.transition)
    equal(alone(x[0], 7, False, .5)[0], .5)
    raises(lambda: alone(x[0], 7, True, .5), checkify.JaxRuntimeError, BOUNDS)
    raises(lambda: jax.jit(checked.transition)(x[0], 2, True, .5), ValueError, "not functionalized")

    # A function of a kernel module, and a mapped kernel's slices.
    equal(kernels.pick(x[0], 3), 3.)
    raises(lambda: kernels.pick(x[0], 7), checkify.JaxRuntimeError, BOUNDS)
    pick = checks.compiled(checks.lanes(kernels.pick))
    equal(pick(x, inside), [2., 6.])
    raises(lambda: pick(x, outside), checkify.JaxRuntimeError, BOUNDS)
    # A caller's own jax.jit(jax.vmap(f)) around a function of a :checkify
    # module. JAX refuses a function that runs a check, whether this package
    # collected it (`pick`) or ReactiveKernels alone did (`_kernel_1`, the form
    # of a bundle's model density). A function that runs no check compiles and
    # runs as it did before, `collected` or not.
    own = lambda function: jax.jit(jax.vmap(function))
    raises(lambda: own(kernels.pick)(x, inside), ValueError, "not functionalized")
    raises(lambda: own(kernels._kernel_1)(x, inside), ValueError, "not functionalized")
    equal(own(kernels.double)(y), [1., .5])
    equal(own(kernels._kernel_2)(y), [1., .5])
    # Compiled without a map, such a function is wrapped in `collected`:
    # `compiled` raises what was collected, it does not collect.
    raises(lambda: checks.compiled(kernels._kernel_1)(x[0], 2), ValueError, "not functionalized")
    density = checks.compiled(collected(kernels._kernel_1))
    equal(density(x[0], 2), 2.)
    raises(lambda: density(x[0], 7), checkify.JaxRuntimeError, BOUNDS)
    columns = checks.compiled(slices.transition)
    equal(columns(x.T, inside)[0], [2., 6.])
    raises(lambda: columns(x.T, outside), checkify.JaxRuntimeError, BOUNDS)
    # An SVI block runs its stations one after another, each under a branch, and
    # raises a failed check after the call.
    def stations(bound, carry, rows, settings, *, history, polish):
        def station(row):
            i, used = row
            return jax.lax.cond(used, lambda: kernels.pick(bound, i), lambda: 0.)
        return carry + settings * jnp.sum(jax.lax.map(station, rows))
    block = rkm_svi.Block(rkm_svi._compiled_block(stations), x[0])
    run = block.lower(1., (inside, every), 2., history=True, polish=False).compile()
    equal(run(1., (inside, every), 2.), 11.)
    equal(run(1., (outside, first), 2.), 5.)
    raises(lambda: run(1., (outside, every), 2.), checkify.JaxRuntimeError, BOUNDS)
    assert "callback" not in block.lower(1., (inside, every), 2., history=True, polish=False).as_text()
    print("emitted modules: :checkify raises only for the branch a chain took; :raise is the module of before")


def test_emitted_branch(directory):
    """The module of `guarded_steps` in jax_checks.jl, beside the same text with JAX's branch in the place of the helper's."""
    text = Path(directory, "guarded_steps.py").read_text()
    Path(directory, "copying_steps.py").write_text(text.replace("rkm_checks.guarded(", "jax.lax.cond("))
    sys.path.insert(0, directory)
    module, copying = importlib.import_module("guarded_steps"), importlib.import_module("copying_steps")
    C = len(POINTS)
    keys = jax.random.split(jax.random.key(11), C)

    def draw(key, q):
        following, now = jax.random.split(key)
        return following, jax.random.randint(now, q.shape, 0, 8) / 8

    def chains(module, W):
        def target(q):
            gradient = -(W.T @ (W @ q))
            return jnp.vdot(q, gradient) / 2, gradient

        def one(q, key, active, late):
            density, gradient = target(q)
            values = dict(q=q, logdensity=density, gradient=gradient, key=key, evaluations=jnp.asarray(0),
                          rounds=jnp.asarray(0), active=active, late=late, steps=jnp.asarray(3))
            bound = module.bind(value_and_gradient=target, draw=draw)
            return dict(zip(bound.OUTPUTS, bound.transition(*(values[name] for name in bound.INPUTS)), strict=True))
        return lanes(one)

    for W, agree in ((HALVES, same_bits), (TENTHS, all_close)):
        args = (W, POINTS, keys, MIXED, ~MIXED)
        run = lambda module: compiled(lambda W, *chain: chains(module, W)(*chain))
        assert names_array(run(copying).executable, (C, *W.shape), *args)
        assert not names_array(run(module).executable, (C, *W.shape), *args)
        result, expected = run(module)(*args), run(copying)(*args)
        agree(result, expected)
        same_bits({n: result[n] for n in ("key", "evaluations", "rounds")},
                  {n: expected[n] for n in ("key", "evaluations", "rounds")})
        equal(result["evaluations"], [3, 0, 3])
        equal(result["rounds"], [0, 3, 0])
        equal(np.any(plain(result["key"]) != plain(keys), axis=1), MIXED)
        equal(result["q"][1], POINTS[1])
    print("an emitted branch around the target copies nothing that chains share, and draws with each chain's key")


# The drivers that name jax.vmap or jax.jit themselves, and why they may.
# Every other map of a driver is `lanes`, or `unchecked` for a function that
# runs no check, and every other compilation is `compiled`.
OWN_SITES = {
    # The helper.
    "rkm_checks.py": None,
    # One `collected` holds a whole SVI block, and the maps in it are jax.vmap. A
    # check in a branch of such a map still fails for a lane that did not take
    # the branch, as it does with :raise. The model's module is exported with
    # :raise. The rewrite of the SVI drivers from RKM source removes this
    # exception (design/svi-source.md, point 15).
    "rkm_svi.py": None, "rkm_svi_fields.py": None, "rkm_svi_sweep.py": None,
    # `_take_lanes` gathers rows of arrays; no emitted function runs in it.
    "rkm_replica.py": Counter(jit=1),
}


def test_sites():
    for path in sorted(PYTHON.glob("*.py")):
        found = Counter(node.attr for node in ast.walk(ast.parse(path.read_text()))
                        if isinstance(node, ast.Attribute) and node.attr in ("vmap", "jit")
                        and isinstance(node.value, ast.Name) and node.value.id == "jax")
        allowed = OWN_SITES.get(path.name, Counter())
        assert allowed is None or found == allowed, (
            f"{path.name} names jax.vmap or jax.jit {dict(found)}, expected {dict(allowed)}: map with "
            "bundle.checks.lanes and compile with bundle.checks.compiled, or rkm_checks.unchecked for a "
            "function that runs no check")
    print("drivers: every map and compilation goes through rkm_checks")


if __name__ == "__main__":
    test_helper()
    test_guarded()
    test_sites()
    if len(sys.argv) > 1:
        test_emitted(sys.argv[1])
        test_emitted_branch(sys.argv[1])
