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
JAX's ``checkify`` also refuses a program that maps a loop whose trip count
differs between lanes, so a map's checks leave it as a value and no
``checkify`` encloses the map.

- ``lanes(one, ...)`` is ``jax.vmap(one, ...)`` with each lane's checks
  functionalized inside the map.
- ``compiled(function, ...)`` is ``jax.jit(function, ...)`` whose compiled
  program returns the failed checks of its maps and calls with its result. The
  call raises them on the host. No check calls the host from the program.
- ``collected(function)`` is how an emitted module exports a function: its
  checks, those in its own branches and loops too, fail as one.
- ``unchecked(one, ...)`` is ``jax.vmap(one, ...)`` for a function that runs
  no check.

A check that fails inside ``lanes`` or ``collected`` goes to the ``compiled``
program that runs them at its top level. Inside another ``lanes`` or
``collected``, or a caller's own ``checkify.checkify``, it is a check of that
function. Called directly, it raises.

An emitted module says its mode in ``RUNTIME_CHECKS`` (absent for ``:raise``),
and so does what its ``bind`` returns. ``Checks.of(module)`` gives the map and
the compilation for it: these, or ``jax.vmap`` and ``jax.jit`` for ``:raise``.
"""
from contextlib import contextmanager
from contextvars import ContextVar
import functools

import jax
import jax.numpy as jnp
from jax.experimental import checkify

MODES = ("raise", "checkify")

unchecked = jax.vmap

# The failed checks of the `compiled` program being traced, in program order.
# `None` inside a function whose checks are being functionalized, and outside
# any `compiled` program.
_PROGRAM = ContextVar("rkm_checks_program", default=None)


def _report(error):
    errors = _PROGRAM.get()
    if errors is None:
        checkify.check_error(error)
    else:
        errors.append(error)


def _functionalized(function):
    """``checkify.checkify(function)``; the checks beneath it are its own."""
    def inside(*args, **kwargs):
        token = _PROGRAM.set(None)
        try:
            return function(*args, **kwargs)
        finally:
            _PROGRAM.reset(token)
    return checkify.checkify(inside)


def collected(function):
    """``function``, with its failed checks collected into one.

    Plain ``jax.jit`` of the result is refused by JAX: compile it with ``compiled``.
    """
    checked = _functionalized(function)

    @functools.wraps(function)
    def call(*args, **kwargs):
        error, result = checked(*args, **kwargs)
        _report(error)
        return result
    return call


def lanes(one, in_axes=0, out_axes=0):
    """``jax.vmap(one, in_axes, out_axes)`` for a function that can run a check.

    Each lane's checks are functionalized inside the map, so a lane fails only
    on a branch it takes. A lane may itself map with ``lanes``, as long as no
    loop inside that map runs a different number of times in its lanes.
    """
    checked = jax.vmap(_functionalized(one), in_axes=in_axes, out_axes=(0, out_axes))

    @functools.wraps(one)
    def mapped(*args, **kwargs):
        error, result = checked(*args, **kwargs)
        _report(error)
        return result
    return mapped


def _raise_failed(failed, errors, result):
    if failed:
        for error in errors:
            error.throw()
    return result


@contextmanager
def _traced():
    # JAX reports a value that left a branch, a loop or a map when the trace ends.
    try:
        yield
    except jax.errors.UnexpectedTracerError as escaped:
        raise ValueError(
            "a value left a branch, a loop or a map of the compiled program. If that branch or loop "
            "maps with rkm_checks.lanes or calls a collected function, their checks cannot leave it: "
            "wrap the function that holds it in rkm_checks.collected") from escaped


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


class compiled(_Compiled):
    """``jax.jit(function, **options)`` whose call raises a failed check on the host.

    The compiled program returns the checks that ``lanes`` and ``collected``
    functionalized at its top level, and one flag saying whether any failed.
    Reading that flag is the only transfer a passing call adds. ``lower`` and
    the lowered program's ``compile`` are those of ``jax.jit``, with the same
    raise. A check that is neither under ``lanes`` nor in a ``collected``
    function is refused by JAX when the program is traced.
    """

    def __init__(self, function, **options):
        @functools.wraps(function)
        def program(*args, **kwargs):
            errors = []
            token = _PROGRAM.set(errors)
            try:
                result = function(*args, **kwargs)
            finally:
                _PROGRAM.reset(token)
            failed = functools.reduce(jnp.logical_or, [jnp.any(e.has_error()) for e in errors],
                                      jnp.asarray(False))
            return failed, tuple(errors), result

        super().__init__(jax.jit(program, **options))

    def __call__(self, *args, **kwargs):
        with _traced():
            return super().__call__(*args, **kwargs)

    def lower(self, *args, **kwargs):
        with _traced():
            return _Lowered(self.executable.lower(*args, **kwargs))


class Checks:
    """The map over chains and the compilation for modules emitted in ``mode``.

    ``"checkify"``: ``lanes`` and ``compiled`` of this module. ``"raise"``:
    ``jax.vmap`` and ``jax.jit``, since such a module raises through its own
    host callbacks and has no check to functionalize.
    """

    def __init__(self, mode, name="the module"):
        if mode not in MODES:
            raise ValueError(f"runtime_checks is one of {MODES}; got {mode!r}")
        self.mode, self.name = mode, name
        self.lanes, self.compiled = (lanes, compiled) if mode == "checkify" else (jax.vmap, jax.jit)

    @classmethod
    def of(cls, module, name="the module"):
        """The checks of an emitted module, or of what its ``bind`` returns."""
        return cls(getattr(module, "RUNTIME_CHECKS", "raise"), name)

    def require(self, module, name):
        """Refuse a module emitted in another mode than the one it runs with."""
        emitted = getattr(module, "RUNTIME_CHECKS", "raise")
        if emitted != self.mode:
            raise ValueError(
                f"{name} was emitted with runtime_checks = :{emitted} and {self.name} with "
                f":{self.mode}. One program maps both over chains, so emit them in one mode: "
                "export again with runtime_checks = :checkify")
