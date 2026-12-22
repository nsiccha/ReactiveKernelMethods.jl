"""Runtime checks of emitted JAX programs: the one map over chains and the one host raise.

An export written with ``runtime_checks = :checkify`` reports a failed runtime
check as a ``jax.experimental.checkify`` check of the program that calls it. One
written with the default ``:raise`` calls the host from inside the compiled
program instead.

Under ``jax.vmap`` JAX runs both arms of a ``jax.lax.cond`` and the finished
lanes of a ``jax.lax.while_loop`` for every lane. A host callback cannot tell,
so it raises for a lane that never took the arm. A ``checkify`` check is a
value, which JAX selects with the arm's other results, provided it was
functionalized **inside** the map. Around the map, the false error is back.

- ``lanes(one, ...)`` is ``jax.vmap(one, ...)`` with each lane's checks
  functionalized inside the map.
- ``compiled(function, ...)`` is ``jax.jit(function, ...)`` whose compiled
  program returns the failed check with its result. The call raises it on the
  host. The program runs no host callback.
- ``collected(function)`` is how an emitted module exports a function that
  runs kernels inside its own branches and loops.
- ``unchecked(one, ...)`` is ``jax.vmap(one, ...)`` for a function that runs
  no check.

``Checks(mode)`` gives the map and the compilation for an export of either
mode, as a bundle's ``export.json`` records it in ``runtime_checks``.
"""
import functools

import jax
import jax.numpy as jnp
from jax.experimental import checkify

MODES = ("raise", "checkify")

unchecked = jax.vmap


def collected(function):
    """``function``, with its failed checks collected into one check of its caller.

    A direct call raises the first failed check. Inside ``lanes`` or
    ``compiled``, or the caller's own ``checkify.checkify``, the check is theirs.
    Plain ``jax.jit`` of the result is refused by JAX: compile it with ``compiled``.
    """
    checked = checkify.checkify(function)

    @functools.wraps(function)
    def call(*args, **kwargs):
        error, result = checked(*args, **kwargs)
        checkify.check_error(error)
        return result
    return call


def lanes(one, in_axes=0, out_axes=0):
    """``jax.vmap(one, in_axes, out_axes)`` for a function that can run a check.

    Each lane's checks are functionalized inside the map, so a lane fails only
    on a branch it takes. The failure is a check of the calling program.
    """
    return jax.vmap(collected(one), in_axes=in_axes, out_axes=out_axes)


def _raise_failed(failed, error, result):
    if failed:
        error.throw()
    return result


class _Compiled:
    """A compiled program of ``compiled``: called, it raises a failed check on the host."""

    def __init__(self, executable):
        self.executable = executable

    def __call__(self, *args, **kwargs):
        return _raise_failed(*self.executable(*args, **kwargs))

    def __getattr__(self, name):
        return getattr(self.executable, name)


class _Lowered:
    """A lowered program of ``compiled``; ``out_info`` is that of the function's result."""

    def __init__(self, lowered):
        self.lowered = lowered

    def compile(self, *args, **kwargs):
        return _Compiled(self.lowered.compile(*args, **kwargs))

    @property
    def out_info(self):
        return self.lowered.out_info[2]

    def __getattr__(self, name):
        return getattr(self.lowered, name)


class compiled:
    """``jax.jit(function, **options)`` whose call raises a failed check on the host.

    The compiled program returns the checks of ``function`` as a value, so it
    runs no host callback, and one flag saying whether any failed. Reading that
    flag is the only transfer a passing call adds. ``lower`` and the lowered
    program's ``compile`` are those of ``jax.jit``, with the same raise.
    """

    def __init__(self, function, **options):
        checked = checkify.checkify(function)

        @functools.wraps(function)
        def program(*args, **kwargs):
            error, result = checked(*args, **kwargs)
            return jnp.any(error.has_error()), error, result

        self.program = jax.jit(program, **options)

    def __call__(self, *args, **kwargs):
        return _raise_failed(*self.program(*args, **kwargs))

    def lower(self, *args, **kwargs):
        return _Lowered(self.program.lower(*args, **kwargs))


class Checks:
    """The map over chains and the compilation for an export of ``mode``.

    ``"checkify"``: ``lanes`` and ``compiled`` of this module. ``"raise"``:
    ``jax.vmap`` and ``jax.jit``, since such an export raises through its own
    host callbacks and has no check to functionalize.
    """

    def __init__(self, mode):
        if mode not in MODES:
            raise ValueError(f"runtime_checks is one of {MODES}; got {mode!r}")
        self.mode = mode
        self.lanes, self.compiled = (lanes, compiled) if mode == "checkify" else (jax.vmap, jax.jit)

    def require(self, module, name):
        """Refuse a module emitted in another mode than the export records."""
        emitted = getattr(module, "RUNTIME_CHECKS", "raise")
        if emitted != self.mode:
            raise ValueError(
                f"{name} was emitted with runtime_checks = :{emitted}, but the export records "
                f":{self.mode}. Write both in one mode: export the bundle again, with "
                "runtime_checks = :checkify for batched lanes")
