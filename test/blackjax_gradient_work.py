"""Gradient-work probe for compiled scalar and vmapped NUTS test transitions.

Inspect the callback-free StableHLO fed to XLA. A tagged tanh uniquely marks
the probe derivative. Count call sites with their while/case regions and flag
a gradient used only as a select arm (through elementwise scales and shape
changes). Selecting a proposal or masking a completed vmap lane also uses
selects, so a total select count alone cannot diagnose speculative gradients.

Separately execute the JIT with a debug callback on each derivative. Identical
chains in the work probe make the physical lane count comparable to the sum
of logical leapfrog steps. Heterogeneous chains can require lockstep padding.
"""
from collections import Counter
from dataclasses import dataclass, field

import blackjax
import jax
import jax.numpy as jnp
import numpy as np
from jax.experimental.xla_metadata import set_xla_metadata


def value(q):
    return -jnp.sum(jnp.logaddexp(q, -q))


def marked_target(record=None):
    density = jax.custom_vjp(value)

    def backward(q, cotangent):
        if record is not None:
            jax.debug.callback(record, q[0])
        negative_q = -q
        with set_xla_metadata(rkm_oracle='gradient'):
            gradient = jnp.tanh(negative_q)
        return (cotangent * gradient,)

    density.defvjp(lambda q: (value(q), q), backward)
    return density


def only_select_arms(value, functions, callers):
    """Follow elementwise uses, entering helpers such as jnp.where at this call."""
    uses = list(value.uses)
    for use in uses:
        op = use.owner.operation
        index = use.operand_number
        if op.name == 'func.call':
            block = functions[op.attributes['callee'].value].regions[0].blocks[0]
            if only_select_arms(block.arguments[index], functions, (*callers, op)):
                continue
            return False
        if op.name == 'func.return' and callers:
            if only_select_arms(callers[-1].results[index], functions, callers[:-1]):
                continue
            return False
        if op.name == 'stablehlo.select' and index in (1, 2):
            if op.operands[1] != op.operands[2]:
                continue
        elif op.name not in ('stablehlo.broadcast_in_dim', 'stablehlo.reshape',
                             'stablehlo.convert', 'stablehlo.multiply', 'stablehlo.negate'):
            return False
        if not only_select_arms(op.results[0], functions, callers):
            return False
    return bool(uses)


@dataclass
class GradientWork:
    sites: list = field(default_factory=list)
    selects: int = 0

    def check(self):
        if len(self.sites) != 1:
            raise AssertionError(f"expected one gradient site, found {len(self.sites)}: {self.sites}")
        regions, masked = self.sites[0]
        if 'while.body' not in regions or any(r != 'while.body' for r in regions):
            raise AssertionError(f"gradient outside unconditional loop body: {regions}")
        if masked:
            raise AssertionError("gradient used only as a select arm")


def inspect_work(lowered):
    """Visit reachable StableHLO regions, counting a callee once per call site."""
    module = lowered.compiler_ir(dialect='stablehlo')
    functions = {fn.sym_name.value: fn for fn in module.body.operations}
    report = GradientWork()

    def visit(region, context, callers):
        for block in region.blocks:
            for node in block.operations:
                op = node.operation
                if op.name == 'func.call':
                    visit(functions[node.callee.value].regions[0], context, (*callers, op))
                elif op.name == 'stablehlo.select':
                    report.selects += 1
                elif op.name == 'stablehlo.tanh':
                    attrs = op.attributes
                    if ('mhlo.frontend_attributes' in attrs and
                            'rkm_oracle' in attrs['mhlo.frontend_attributes']):
                        masked = only_select_arms(op.results[0], functions, callers)
                        report.sites.append((context, masked))
                for i, child in enumerate(op.regions):
                    label = op.name
                    if label == 'stablehlo.while':
                        label = ('while.cond', 'while.body')[i]
                    visit(child, (*context, label), callers)
    visit(functions['main'].regions[0], (), ())
    return report


def check_controls(q):
    """One legitimate use, and defects that a site count alone cannot detect."""
    gradient = jax.grad(marked_target())

    def loop(mode):
        def run(q, valid):
            def body(carry):
                i, x = carry
                if mode == 'cached':
                    update = jax.lax.cond(valid, lambda x: x, gradient, x)
                elif mode == 'eager':
                    update = jnp.where(valid, x, gradient(x))
                elif mode == 'twice':
                    update = gradient(x) + gradient(2 * x)
                else:
                    update = gradient(x)
                return i + 1, x + update
            return jax.lax.while_loop(lambda carry: carry[0] < 3, body, (0, q))[1]
        return run

    report = inspect_work(jax.jit(loop('once')).lower(q, True))
    report.check()
    batched_q = jnp.stack((q, q))
    flags = jnp.array([True, False])
    for name, fn, args, reason in (
        ('duplicate', loop('twice'), (q, True), 'one gradient site'),
        ('outside loop', gradient, (q,), 'outside unconditional loop body'),
        ('conditional read', loop('cached'), (q, True), 'outside unconditional loop body'),
        ('batched conditional read', jax.vmap(loop('cached')), (batched_q, flags), 'select arm'),
        ('explicit select', loop('eager'), (q, True), 'select arm'),
    ):
        report = inspect_work(jax.jit(fn).lower(*args))
        try:
            report.check()
        except AssertionError as exc:
            if reason not in str(exc):
                raise AssertionError(f"{name}: unexpected diagnostic: {exc}") from exc
        else:
            raise AssertionError(f"accepted bad gradient placement: {name} {report}")

    # A scalar cache hit skips the derivative. Its vmapped cond computes
    # both arms even with every lane marked valid.
    calls = Counter()
    def record(_):
        calls['grad'] += 1
    gradient = jax.grad(marked_target(record))
    for fn, args, expected in ((loop('once'), (q, True), 3),
                               (loop('cached'), (q, True), 0),
                               (jax.vmap(loop('cached')), (batched_q, jnp.ones(2, bool)), 6)):
        calls.clear()
        jax.block_until_ready(jax.jit(fn)(*args))
        jax.effects_barrier()
        assert calls['grad'] == expected, (calls, expected)


def check_gradient_work(candidate, dtype):
    q = jnp.array([0.2, -0.3, 0.6], dtype)
    check_controls(q)
    initial = blackjax.nuts.init(q, marked_target())
    key = jax.random.key(93, impl='threefry2x32')
    masses = (jnp.array([1.5, 0.8, 0.6], dtype),
              jnp.array([[1.5, 0.2, 0.1], [0.2, 0.8, 0.0], [0.1, 0.0, 0.6]], dtype))
    for mass in masses:
        for layout in ('scalar', 'vmap'):
            keys, states = key, initial
            if layout == 'vmap':
                keys = jnp.stack((key, key))
                states = jax.tree.map(lambda x: jnp.stack((x, x)), initial)

            def transition(target):
                step = candidate(target, max_num_doublings=3)
                if layout == 'vmap':
                    step = jax.vmap(step, in_axes=(0, 0, None, None))
                return jax.jit(step)

            lowered = transition(marked_target()).lower(keys, states, dtype(0.25), mass)
            report = inspect_work(lowered)
            report.check()
            plain = lowered.compile()
            calls = Counter()
            def record(_):
                calls['grad'] += 1
            counted = transition(marked_target(record))
            counts = []
            for eps in (0.25, 2.0, 100.0):  # full tree, early turn, divergence
                args = (keys, states, dtype(eps), mass)
                _, expected = plain(*args)
                calls.clear()
                _, info = jax.block_until_ready(counted(*args))
                jax.effects_barrier()
                np.testing.assert_array_equal(info.num_integration_steps,
                                              expected.num_integration_steps)
                steps = int(np.sum(expected.num_integration_steps))
                assert calls['grad'] == steps > 0, (layout, eps, calls, steps)
                counts.append(steps)
            metric = 'diagonal' if mass.ndim == 1 else 'dense'
            regions, _ = report.sites[0]
            print(f"{dtype.__name__} {metric} {layout}: gradients = steps {counts}, "
                  f"one site in {'/'.join(regions)}, {report.selects} selects", flush=True)


def check_unequal_trajectories(reference, candidate):
    """Count actual derivative calls when nested vmapped loops stop at different leaves."""
    dtype = jnp.float32
    position = jnp.array([0.4, -0.2], dtype)
    density = lambda q: -0.5 * jnp.vdot(q, q)
    state = blackjax.nuts.init(position, density)
    states = jax.tree.map(lambda x: jnp.stack((x, x)), state)
    keys = jax.random.split(jax.random.key(63, impl='threefry2x32'), 2)
    sizes = jnp.array([0.8, 0.6], dtype)
    mass = jnp.ones_like(position)

    def measure(factory):
        calls = []
        counted = jax.custom_vjp(density)

        def pullback(q, cotangent):
            jax.debug.callback(calls.append, q[0])
            return (-q * cotangent,)

        counted.defvjp(lambda q: (density(q), q), pullback)
        step = factory(counted, max_num_doublings=5)
        batch = jax.jit(jax.vmap(step, in_axes=(0, 0, 0, None)))
        results = jax.block_until_ready(batch(keys, states, sizes, mass))
        jax.effects_barrier()
        return jax.device_get(results), len(calls)

    expected, reference_calls = measure(reference)
    actual, candidate_calls = measure(candidate)
    for want, got in zip(jax.tree.leaves(expected), jax.tree.leaves(actual), strict=True):
        np.testing.assert_array_equal(want, got)
    steps = tuple(map(int, expected[1].num_integration_steps))
    assert reference_calls > sum(steps), (reference_calls, steps)
    assert sum(steps) <= candidate_calls <= reference_calls, (candidate_calls, reference_calls, steps)
    print(f"unequal trajectories: logical steps {steps}, evaluated gradient lanes "
          f"{candidate_calls} (BlackJAX {reference_calls})", flush=True)
