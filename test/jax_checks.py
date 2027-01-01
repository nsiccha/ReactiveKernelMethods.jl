"""Runtime checks under a map over chains: the helper, the modules of jax_checks.jl and the drivers' sites.

Usage: python test/jax_checks.py [directory written by test/jax_checks.jl]
"""
import sys

# Imports may read installed Julia package trees; never add bytecode there.
sys.dont_write_bytecode = True

import ast
from collections import Counter
import importlib
from pathlib import Path

import jax

jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp
from jax.experimental import checkify
import numpy as np

PYTHON = Path(__file__).resolve().parents[1] / "python"
sys.path.insert(0, str(PYTHON))
from rkm_checks import Checks, collected, compiled, lanes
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
    print("rkm_checks: a failed check raises under the map; a branch a chain never took does not")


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
    test_sites()
    if len(sys.argv) > 1:
        test_emitted(sys.argv[1])
