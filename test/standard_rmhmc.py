"""Compare the generated JAX transition to independent analytic dynamics and SciPy roots."""
import importlib
import sys
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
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
    mod = importlib.import_module("rmhmc_" + ("Float32" if dtype is np.float32 else "Float64"))
    step = jax.jit(mod.bind(value_and_gradient=density,metric_and_jacobian=metric_and_jacobian).transition)
    q = np.array([0.25, -0.5], dtype=dtype)
    noise = np.array([0.31,0.27],dtype=dtype)
    values = dict(position=q,noise=noise,control=(),step_size=dtype(.11),
                  uniform=dtype(0),n_steps=3,max_iterations=50,
                  tolerance=dtype(32*np.finfo(dtype).eps),reverse_tolerance=dtype(512*np.finfo(dtype).eps))
    def run(values):
        return dict(zip(mod.OUTPUTS,step(*(values[n] for n in mod.INPUTS))))

    startp = np.linalg.cholesky(np.eye(2) + np.outer(q,q)) @ noise
    q1,p1 = reference(q.astype(float),startp,.11,3)
    result = run(values)
    atol = 1e-4 if dtype is np.float32 else 1e-11
    assert result["accepted"] and result["reversible"]
    np.testing.assert_allclose(result["position"],q1,atol=atol,rtol=0)
    np.testing.assert_allclose(result["momentum"],p1,atol=atol,rtol=0)
    expected = min(hamiltonian(q,startp)-hamiltonian(q1,p1),0.)
    np.testing.assert_allclose(result["log_acceptance"],expected,atol=atol,rtol=0)
    failed = run(dict(values,max_iterations=1,tolerance=dtype(np.finfo(dtype).eps),step_size=dtype(.5)))
    assert not failed["accepted"] and not failed["forward_converged"]
    np.testing.assert_array_equal(failed["position"],q)
    zero = run(dict(values,n_steps=0))
    assert zero["accepted"]
    np.testing.assert_array_equal(zero["position"],q)
print("Float32 and Float64 dense Riemannian HMC JIT matched SciPy roots, rejection and zero-step transitions")
