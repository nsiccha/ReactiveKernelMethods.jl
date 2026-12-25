"""Run the emitted updates of update_syntax.jl under jit, against the values stated there."""
import sys

# Imports may read installed Julia package trees; never add bytecode there.
sys.dont_write_bytecode = True

import importlib

import jax
import jax.numpy as jnp
import numpy as np

sys.path.insert(0, sys.argv[1])
jax.config.update("jax_enable_x64", True)


def target(q):
    return -jnp.sum(q * q) / 2, -q


# What this script gives a case from outside, under the name that its text calls.
GIVEN = {"target": target}


def bound(module, takes):
    """The module of a case with its target, where its program calls one.

    `takes` are the names of the black boxes that the program of the case
    calls, as update_syntax.jl read them off the program. The module's
    `BINDINGS` has to hold the same names. `bind` refuses a name that the
    module does not take, so a case without a target is given none, and a
    module that has lost the read of its target does not pass.
    """
    assert module.BINDINGS == takes, f"bind takes {module.BINDINGS}, and the program calls {takes}"
    return module.bind(**{name: GIVEN[name] for name in takes if name in GIVEN})


failures = []
CASES = importlib.import_module("cases").CASES
# `assert_allclose` broadcasts, so an array of one entry passes for a number. A set of cases that says
# `SHAPES = True` has the shape of each result compared as well.
SHAPES = getattr(importlib.import_module("cases"), "SHAPES", False)
TAKES = {name: takes for name, _, _, takes in CASES}
for name, inputs, expected, takes in CASES:
    try:
        module = importlib.import_module(f"case_{name}")
        transition = bound(module, takes).transition
        actual, returned = jax.tree_util.tree_flatten(jax.jit(transition)(*inputs))
        expected, wanted = jax.tree_util.tree_flatten(expected)
        assert returned == wanted, f"returned {returned}, expected {wanted}"
        for a, e in zip(actual, expected, strict=True):
            assert not SHAPES or np.shape(a) == np.shape(e), f"shape {np.shape(a)}, expected {np.shape(e)}"
            np.testing.assert_allclose(a, e, rtol=1e-13, atol=1e-13)
    except Exception as error:
        failures.append(f"{name}: {type(error).__name__}: {error}")
# A method that decided a branch by a size when it was built refuses, while
# it is traced, the sizes that decide the branch the other way.
for name, inputs, text in getattr(importlib.import_module("cases"), "REFUSED", ()):
    try:
        module = importlib.import_module(f"case_{name}")
        jax.jit(bound(module, TAKES[name]).transition)(*inputs)
    except ValueError as error:
        if text not in str(error):
            failures.append(f"{name}: refused with {error!r}, expected {text!r}")
    except Exception as error:
        failures.append(f"{name}: {type(error).__name__}: {error}")
    else:
        failures.append(f"{name}: ran with sizes that it is to refuse ({text})")
# The module of a method's state (`jax_source` of the method) refuses them too.
for name, values, text in getattr(importlib.import_module("cases"), "STATE_REFUSED", ()):
    try:
        module = importlib.import_module(f"state_{name}")
        jax.jit(module.run)(module.initialize(**values))
    except ValueError as error:
        if text not in str(error):
            failures.append(f"state {name}: refused with {error!r}, expected {text!r}")
    except Exception as error:
        failures.append(f"state {name}: {type(error).__name__}: {error}")
    else:
        failures.append(f"state {name}: ran with entries that it is to refuse ({text})")
print("\n".join(failures))
sys.exit(bool(failures))
