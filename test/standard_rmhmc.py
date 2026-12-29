"""Compare the generated JAX transition to independent analytic dynamics and SciPy roots."""
import sys

# Imports may read installed Julia package trees; never add bytecode there.
sys.dont_write_bytecode = True

import importlib
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
from same_shape import close, equal
from scipy.optimize import root

sys.path.insert(0, str(Path(sys.argv[1])))
jax.config.update("jax_enable_x64", True)


def metric_and_jacobian(q, _control):
    def metric(x):
        return jnp.eye(x.size, dtype=x.dtype) + jnp.outer(x, x)

    return metric(q), jax.jacfwd(metric)(q)


def density(q, _control):
    return -jnp.dot(q, q)/2, -q


def hamiltonian(q, p):
    den = 1 + q @ q
    return (q @ q + np.log(den) + p @ p - (q @ p)**2/den)/2


def velocity(q, p):
    return p - q * (q @ p)/(1 + q @ q)


def force(q, p):
    den = 1 + q @ q
    return q + q / den - (q @ p) * p / den + (q @ p)**2 * q / den**2


def reference(q, p, h, n):
    for _ in range(n):
        momentum = root(lambda mid: mid - p + h/2*force(q, mid), p, tol=1e-13)
        assert np.max(np.abs(momentum.fun)) < 1e-10
        mid = momentum.x
        position = root(lambda x: x - q - h/2*(velocity(q, mid) + velocity(x, mid)), q, tol=1e-13)
        assert np.max(np.abs(position.fun)) < 1e-10
        q = position.x
        p = mid - h/2*force(q, mid)
    return q,p


for dtype in (np.float32, np.float64):
    precision = "Float32" if dtype is np.float32 else "Float64"
    mod = importlib.import_module("rmhmc_" + precision)
    prior = importlib.import_module("separate_" + precision)
    assert prior.INPUTS == mod.INPUTS and prior.OUTPUTS == mod.OUTPUTS
    target_calls = []

    def counted_density(x, control):
        jax.debug.callback(lambda: target_calls.append(1), ordered=True)
        return density(x, control)

    kernels = dict(value_and_gradient=counted_density, metric_and_jacobian=metric_and_jacobian)
    separate = jax.jit(prior.bind(**kernels).transition)
    step = jax.jit(mod.bind(**kernels).transition)
    q = np.array([0.25, -0.5], dtype=dtype)
    noise = np.array([0.31,0.27],dtype=dtype)
    values = dict(position=q,noise=noise,control=(),step_size=dtype(.11),
                  uniform=dtype(0),n_steps=3,max_iterations=50,
                  tolerance=dtype(32*np.finfo(dtype).eps),reverse_tolerance=dtype(512*np.finfo(dtype).eps))
    def run(values):
        args = tuple(values[n] for n in mod.INPUTS)
        expected = jax.block_until_ready(separate(*args))
        jax.effects_barrier()
        target_calls.clear()
        out = step(*args)
        jax.block_until_ready(out)
        jax.effects_barrier()
        for name, old, new in zip(mod.OUTPUTS, expected, out, strict=True):
            a, b = np.asarray(old), np.asarray(new)
            assert a.shape == b.shape and a.dtype == b.dtype and a.tobytes() == b.tobytes(), name
        return dict(zip(mod.OUTPUTS, out))

    startp = np.linalg.cholesky(np.eye(2) + np.outer(q,q)) @ noise
    q1,p1 = reference(q.astype(float),startp,.11,3)
    result = run(values)
    atol = 1e-4 if dtype is np.float32 else 1e-11
    equal(result["accepted"], True)
    equal(result["reversible"], True)
    assert len(target_calls) == 7
    np.testing.assert_allclose(result["position"],q1,atol=atol,rtol=0)
    np.testing.assert_allclose(result["momentum"],p1,atol=atol,rtol=0)
    expected = min(hamiltonian(q,startp)-hamiltonian(q1,p1),0.)
    close(result["log_acceptance"],expected,atol=atol,rtol=0)
    failed = run(dict(values,max_iterations=1,tolerance=dtype(np.finfo(dtype).eps),step_size=dtype(.5)))
    equal(failed["accepted"], False)
    equal(failed["forward_converged"], False)
    assert len(target_calls) == 1
    np.testing.assert_array_equal(failed["position"],q)
    zero = run(dict(values,n_steps=0))
    equal(zero["accepted"], True)
    assert len(target_calls) == 1
    np.testing.assert_array_equal(zero["position"],q)

    if dtype is np.float64:
        def evolve(point):
            x, p = np.split(point, 2)
            normal = np.linalg.solve(np.linalg.cholesky(np.eye(2) + np.outer(x, x)), p)
            moved = run(dict(values, position=x, noise=normal))
            equal(moved["accepted"], True)
            return np.concatenate((moved["position"], moved["momentum"]))

        point = np.concatenate((q, startp))
        delta = 2e-5
        jac = np.column_stack([(evolve(point + delta*e) - evolve(point - delta*e)) / (2*delta)
                               for e in np.eye(point.size)])
        close(np.linalg.det(jac), 1., atol=3e-8, rtol=0)
        reverse = evolve(np.concatenate((q1, -p1)))
        np.testing.assert_allclose(reverse, np.concatenate((q, -startp)), atol=1e-11, rtol=0)
        split = importlib.import_module("rmhmc_metric_only")
        jacobian_calls, metric_calls = [], []

        def joint_geometry(x,c):
            jax.debug.callback(lambda: jacobian_calls.append(1), ordered=True)
            return metric_and_jacobian(x,c)

        def metric_only(x,c):
            jax.debug.callback(lambda: metric_calls.append(1), ordered=True)
            return jnp.eye(x.size, dtype=x.dtype) + jnp.outer(x,x)

        split_step = jax.jit(split.bind(value_and_gradient=density, metric_and_jacobian=joint_geometry,
                                        metric_only=metric_only).transition)
        split_out = dict(zip(split.OUTPUTS, split_step(*(values[n] for n in split.INPUTS))))
        jax.effects_barrier()
        np.testing.assert_allclose(split_out["position"], q1, atol=atol, rtol=0)
        np.testing.assert_allclose(split_out["momentum"], p1, atol=atol, rtol=0)
        assert len(jacobian_calls) == 7 and len(metric_calls) > 6

        def tiny_metric(x, control):
            return jnp.diag(jnp.array([1e-16, 1.], dtype=x.dtype)), jnp.zeros((2,2,2), dtype=x.dtype)

        tiny_step = jax.jit(mod.bind(value_and_gradient=density, metric_and_jacobian=tiny_metric).transition)
        tiny_inputs = dict(values, n_steps=0, noise=np.ones(2))
        tiny_out = dict(zip(mod.OUTPUTS, tiny_step(*(tiny_inputs[n] for n in mod.INPUTS))))
        np.testing.assert_allclose(tiny_out["momentum"], [1e-8, 1.], atol=1e-20, rtol=0)
        print(f"Float64 JAX determinant {np.linalg.det(jac):.12f}, "
              f"reverse error {float(result['reverse_error']):.3g}, "
              f"SciPy endpoint discrepancy {max(np.max(abs(result['position'] - q1)), np.max(abs(result['momentum'] - p1))):.3g}")

print("Float32 and Float64 JIT transitions matched SciPy roots, gradient call counts, rejection and zero-step expectations")
