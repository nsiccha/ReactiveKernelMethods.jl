"""Import and execute the small modules emitted by jax_names.jl."""
import sys

# Imports may read installed Julia package trees; never add bytecode there.
sys.dont_write_bytecode = True

import importlib
from pathlib import Path
from types import ModuleType

import jax.numpy as jnp
import numpy as np


def refused(bind, **bindings):
    """The message of the `TypeError` that `bind` raises for `bindings`."""
    try:
        bind(**bindings)
    except TypeError as error:
        return str(error)
    raise AssertionError(f"bind took {sorted(bindings)}")


def main(directory):
    sys.path.insert(0, str(directory))
    package = ModuleType("class")
    package.__path__ = []
    sys.modules["class"] = package
    for name in ("rkm_name_fixture", "class.from"):
        fixture = ModuleType(name)
        for alias in ("negate", "class", "def"):
            setattr(fixture, alias, jnp.negative)
        sys.modules[name] = fixture

    for path in directory.glob("*.py"):
        compile(path.read_text(), str(path), "exec")
    for name in ("ordinary", "keyword_function", "keyword_module", "keyword_both"):
        module = importlib.import_module(name)
        x = jnp.array([2.0, -3.0])
        state = module.initialize(x=x, y=jnp.zeros_like(x))
        np.testing.assert_array_equal(module.run(state)[0][1], -x)
        bound = module.bind(negate=lambda value: value + 1)
        np.testing.assert_array_equal(bound.run(state)[0][1], x + 1)
        np.testing.assert_array_equal(state[0][0], x)
        np.testing.assert_array_equal(state[0][1], jnp.zeros_like(x))
        # The module says the names that its `bind` takes. A name that it does not take is refused with
        # those names, whatever else is bound.
        assert module.BINDINGS == ("negate",), module.BINDINGS
        for wrong in (dict(negat=jnp.negative), dict(negate=jnp.negative, other=jnp.negative)):
            message = refused(module.bind, **wrong)
            unknown = sorted(set(wrong) - {"negate"})
            assert message == (f"bind() got {unknown[0]!r}, which this module does not take. "
                               "It takes 'negate'"), message

    # A module that calls no black box takes none, and says so.
    closed = importlib.import_module("closed")
    x = jnp.array(2.0)
    np.testing.assert_array_equal(closed.run(closed.initialize(x=x, y=jnp.zeros_like(x)))[0][1], x + 1)
    assert closed.BINDINGS == (), closed.BINDINGS
    assert closed.bind().QUANTITIES == closed.QUANTITIES
    message = refused(closed.bind, negate=jnp.negative)
    assert message == ("bind() got 'negate', which this module does not take. "
                       "It takes nothing: what it calls is inside it"), message

    exports = importlib.import_module("exports")
    for name, wanted in (("_kernel_2", 4), ("ordinary", 2),
                         ("_build_kernel_3", 4), ("match", 2),
                         ("case", 4), ("type", 2)):
        assert float(getattr(exports, name)(3.0)) == wanted, name
    importlib.import_module("empty")
    print("JAX name fixtures: 4 callback modules, binding overrides and refusals, a module without a callback, "
          "6 exports, empty module passed")


if __name__ == "__main__":
    main(Path(sys.argv[1]))
