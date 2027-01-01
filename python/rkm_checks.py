"""Runtime checks of emitted JAX programs: the one map over chains, its branches around the target, and the one host raise.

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
- ``guarded(pred, yes, no)`` is ``jax.lax.cond(pred, yes, no)`` that does not
  copy the data that chains share. An emitted module writes it for a branch that
  evaluates the target.

A check that fails inside ``lanes`` or ``collected`` goes to the ``compiled``
program that runs them at its top level. Inside another ``lanes`` or
``collected``, or a caller's own ``checkify.checkify``, it is a check of that
function. Called directly, it raises.

An emitted module says its mode in ``RUNTIME_CHECKS`` (absent for ``:raise``),
and so does what its ``bind`` returns. ``Checks.of(module)`` gives the map and
the compilation for it: these, or ``jax.vmap`` and ``jax.jit`` for ``:raise``.
It refuses a module of ``:debug_check``, whose failed checks nobody would see:
map and compile such a module yourself, and collect its checks where you want
them, as in ``jax.vmap(checkify.checkify(module.transition))``.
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


def guarded(pred, yes, no):
    """``jax.lax.cond(pred, yes, no)`` that keeps one copy of what the lanes of a map share.

    Where ``pred`` differs between lanes, the rule of ``jax.lax.cond`` first
    copies every value that an arm reads once per lane, also the data of a
    target that all lanes share. This one maps each arm over the values that
    differ between lanes, and then selects. Where all lanes share ``pred`` it
    stays a branch, of which one arm runs.

    The arms take no argument. They may read any value around them, traced or
    not: a point, a counter, a flag, a key, or an array that a target closes
    over. A derivative runs both arms, and each gets the tangents of the lanes
    that take it. An arm's checks fail only for the lanes that take it.
    """
    (on, read_on, checks_on), (off, read_off, checks_off) = _opened(yes), _opened(no)
    passed = functools.partial(jax.tree.map, lambda x: jnp.zeros(x.shape, x.dtype))

    # Both arms return the checks of both, so that their results are of one structure.
    def take_on(read):
        error, result = on(read[0])
        return error, passed(checks_off), result

    def take_off(read):
        error, result = off(read[1])
        return passed(checks_on), error, result

    error_on, error_off, result = _guard(take_on, take_off, jnp.asarray(pred), (read_on, read_off))
    _report(error_on)
    _report(error_off)
    return result


def _opened(arm):
    """``arm`` as a function of the traced values it reads, those values, and the shapes of its checks.

    The function returns its checks and its result. ``custom_vmap`` has no rule
    in ``checkify``, so the checks are values before it sees them. It also
    refuses a mapped value that a function closes over, so every traced value is
    handed over. ``jax.closure_convert`` would leave the integers, flags and
    keys behind.

    Only this function uses ``jax.core.eval_jaxpr``. JAX calls ``jax.core`` a
    legacy module that exposes private functions, and can remove one after a
    short notice. Replace it here if it goes.
    """
    program, shapes = jax.make_jaxpr(_functionalized(arm), return_shape=True)()
    traced = [i for i, value in enumerate(program.consts) if isinstance(value, jax.core.Tracer)]

    def opened(read):
        values = list(program.consts)
        for i, value in zip(traced, read):
            values[i] = value
        return jax.tree.unflatten(jax.tree.structure(shapes), jax.core.eval_jaxpr(program.jaxpr, values))
    return opened, tuple(program.consts[i] for i in traced), shapes[0]


def _guard(on, off, pred, read):
    """``jax.lax.cond(pred, on, off, read)`` with the rules of ``guarded``. The arms close over no traced value."""
    @jax.custom_batching.custom_vmap
    def call(pred, read):
        return jax.lax.cond(pred, on, off, read)

    @call.def_vmap
    def mapped(size, in_mapped, pred, read):
        pred_mapped, read_mapped = in_mapped
        axes = _axes(read_mapped)
        if pred_mapped:
            on_lanes, off_lanes = (jax.vmap(arm, in_axes=(axes,), axis_size=size)(read) for arm in (on, off))
            out = jax.tree.map(functools.partial(_pick, pred), on_lanes, off_lanes)
            return out, jax.tree.map(lambda _: True, out)
        # A result that no lane changes stays one value: a later loop may count to it. An outer map can still map
        # `pred`, so the mapped arms are guarded again.
        out_mapped = jax.tree.map(lambda a, b: a or b, *(_results_mapped(arm, axes, size, read) for arm in (on, off)))
        on_lanes, off_lanes = (jax.vmap(arm, in_axes=(axes,), out_axes=_axes(out_mapped), axis_size=size)
                               for arm in (on, off))
        return _guard(on_lanes, off_lanes, pred, read), out_mapped

    @jax.custom_jvp
    def guard(pred, read):
        return call(pred, read)

    # `jax.lax.cond` masks the values that an arm reads. Here the tangents are masked: a lane's cotangent of zero times
    # the invalid derivative of the arm that it does not take would be NaN. The mask gives the tangent of a shared
    # value an axis for the lanes, so a program that is differentiated in such a value pays for the copies.
    @functools.partial(guard.defjvp, symbolic_zeros=True)
    def _(primals, tangents):
        (pred, read), (_, moved) = primals, tangents
        leaves, tree = jax.tree.flatten(read)
        moved = jax.tree.leaves(moved)
        at = [i for i, tangent in enumerate(moved)
              if _moves(leaves[i]) and not isinstance(tangent, jax.custom_derivatives.SymbolicZero)]

        def derived(arm, taken):
            def run(values):
                full = list(leaves)
                for i, value in zip(at, values):
                    full[i] = value
                return arm(jax.tree.unflatten(tree, full))
            masked = [_pick(taken, moved[i], jnp.zeros_like(moved[i])) for i in at]
            return jax.jvp(run, ([leaves[i] for i in at],), (masked,))

        (value_on, d_on), (value_off, d_off) = derived(on, pred), derived(off, ~pred)
        out = jax.tree.map(functools.partial(_pick, pred), value_on, value_off)
        return out, jax.tree.map(
            lambda x, a, b: _pick(pred, a, b) if _moves(x)
            else jax.custom_derivatives.zero_from_primal(x, symbolic_zeros=True), out, d_on, d_off)

    return guard(pred, read)


def _axes(mapped):
    return jax.tree.map(lambda m: 0 if m else None, mapped)


def _results_mapped(arm, axes, size, read):
    """Which results of ``arm`` differ between the lanes of a map of ``read`` over ``axes``."""
    found = []

    @jax.custom_batching.custom_vmap
    def probe(result):
        return result

    @probe.def_vmap
    def _(size, in_mapped, result):
        found.append(in_mapped[0])
        return result, in_mapped[0]

    shapes = jax.eval_shape(jax.vmap(lambda read: probe(arm(read)), in_axes=(axes,), axis_size=size), read)
    return found[0] if found else jax.tree.map(lambda _: False, shapes)


def _moves(x):
    return jnp.issubdtype(x.dtype, jnp.inexact)


def _pick(pred, on, off):
    return jnp.where(pred.reshape(pred.shape + (1,) * (on.ndim - pred.ndim)), on, off)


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
            unseen = " (a fit would not see its failed checks)" if mode == "debug_check" else ""
            raise ValueError(f"runtime_checks is one of {MODES} for {name}; got {mode!r}{unseen}")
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
