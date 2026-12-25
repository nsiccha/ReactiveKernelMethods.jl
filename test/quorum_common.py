"""Run the emitted quorum drivers of quorum_common.jl: a batch's common count is one value, and a batch that differs in it is refused."""
import sys

# Imports may read installed Julia package trees; never add bytecode there.
sys.dont_write_bytecode = True

import importlib

import jax
import jax.numpy as jnp
import numpy as np

jax.config.update("jax_enable_x64", True)
sys.path.insert(0, sys.argv[1])

THRESHOLDS = np.array([10.0, 0.1, 25.0, 4.0, 10.0, 1.0])  # `CHAIN_VERDICT_DEFAULTS`


def batch(module, steps):
    start = lambda clock, count: module.initialize(clock=clock, steps=count,
                                                  verdict=np.array([0.0, np.nan, np.nan, np.nan]))
    return jax.vmap(start)(np.arange(len(steps)), np.array(steps))


def read(module, name, states):
    return np.asarray(jax.vmap(module.READERS[module.QUANTITIES.index(name)])(states)[1])


def loop_tests(jaxpr):
    """The shape of each loop's test in a traced program, its branches included: () is one test
    for the batch, (chains,) one test per chain, for which JAX selects what the loop carries."""
    shapes = []
    for equation in jaxpr.eqns:
        if equation.primitive.name == "while":
            shapes.append(tuple(equation.params["cond_jaxpr"].jaxpr.outvars[0].aval.shape))
        for parameter in equation.params.values():
            for inner in parameter if isinstance(parameter, (tuple, list)) else (parameter,):
                inner = getattr(inner, "jaxpr", inner)
                if hasattr(inner, "eqns"):
                    shapes += loop_tests(inner)
    return shapes


def refusal(call):
    try:
        jax.block_until_ready(call())
    except Exception as error:  # a host callback's error reaches the caller in JAX's own type
        return str(error)
    return None


for counted, plain in (("counted", "plain"), ("cached_counted", "cached_plain")):
    counted, plain = importlib.import_module(counted), importlib.import_module(plain)
    rounds = {}
    for module in (counted, plain):
        carry = jax.jit(module.begin_quorum)(batch(module, [3, 3, 3, 3]), 4, THRESHOLDS)
        after = jax.jit(module.round_quorum)(carry)
        np.testing.assert_array_equal(read(module, "clock", after.states), [3, 4, 5, 6])
        np.testing.assert_array_equal(read(module, "steps", after.states), [3, 3, 3, 3])
        done = jax.jit(module.run_quorum)(batch(module, [3, 3, 3, 3]), 4, THRESHOLDS)
        rounds[module.__name__] = (after, done, loop_tests(jax.make_jaxpr(module.round_quorum)(carry).jaxpr))
    # The statement changes no result of a batch that agrees.
    for a, b in zip(rounds[counted.__name__][:2], rounds[plain.__name__][:2]):
        for x, y in zip(jax.tree.leaves(a), jax.tree.leaves(b)):
            np.testing.assert_array_equal(np.asarray(x), np.asarray(y))
    # The round's loop has one test with a common count, and one per chain without.
    assert rounds[counted.__name__][2] == [()], rounds[counted.__name__][2]
    assert rounds[plain.__name__][2] == [(4,)], rounds[plain.__name__][2]

    # A batch that differs in the count: refused where the method names it, run chain by chain where not.
    for compiled in (lambda f: f, jax.jit):
        message = refusal(lambda: compiled(counted.begin_quorum)(batch(counted, [3, 3, 2, 3]), 4, THRESHOLDS))
        assert message is not None and "the chains of a batch must hold the same steps" in message, message
        assert refusal(lambda: compiled(counted.begin_quorum)(batch(counted, [3, 3, 3, 3]), 4, THRESHOLDS)) is None
    own = jax.jit(plain.round_quorum)(jax.jit(plain.begin_quorum)(batch(plain, [3, 3, 2, 3]), 4, THRESHOLDS))
    np.testing.assert_array_equal(read(plain, "clock", own.states), [3, 4, 4, 6])
    print("quorum_common:", counted.__name__, "and", plain.__name__, "agree on a batch with one count;",
          "the first refuses a batch with two")
