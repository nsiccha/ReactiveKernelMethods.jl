"""JIT the emitted one-chain samplers and compare physical transitions and target work."""
import sys

# Imports may read installed Julia package trees; never add bytecode there.
sys.dont_write_bytecode = True

import importlib

import jax
import jax.numpy as jnp
import numpy as np

jax.config.update("jax_enable_x64", True)
sys.path.insert(0, sys.argv[1])


def run(module, fn, inputs):
    result = fn(*(inputs[name] for name in module.INPUTS))
    jax.block_until_ready(result)
    jax.effects_barrier()
    return dict(zip(module.OUTPUTS, result, strict=True))


def check_mh(dtype, module):
    calls = []
    try:
        module.transition(*(dict(position=jnp.ones(1,dtype),noise=jnp.zeros(1,dtype),
            uniform=dtype(.5),scale=dtype(1),control=(),logdensity=dtype(-.5))[n] for n in module.INPUTS))
    except ValueError as error:
        assert "proposal" in str(error) and "module.bind" in str(error)
    else:
        raise AssertionError("unbound Julia callback executed")
    def density(q, control):
        jax.debug.callback(lambda x: calls.append(np.asarray(x).copy()), q)
        return -jnp.vdot(q, q) / 2
    def proposal(q, z, scale, control):
        y = 1 + z
        correction = (jnp.sum((y - 1)**2) - jnp.sum((q - 1)**2)) / 2
        return y, correction
    step = jax.jit(module.bind(logdensity=density, in_support=lambda y, c: y[0] >= 0,
                               proposal=proposal).transition)
    q = jnp.array([1], dtype)
    for z, u in ((-2,.5),(2,.99),(2,0),(-.5,.9)):
        inputs = dict(position=q, control=(), scale=dtype(1), noise=jnp.array([z],dtype),
                      uniform=dtype(u), logdensity=dtype(-.5))
        calls.clear()
        result = run(module, step, inputs)
        y = 1 + z
        loga = -np.inf if y < 0 else min(0.,1-y)
        keep = (-np.inf if u == 0 else np.log(u)) < loga
        np.testing.assert_array_equal(result["position"], [y if keep else 1])
        np.testing.assert_allclose(result["log_acceptance"], loga)
        assert bool(result["accepted"]) == keep
        assert len(calls) == int(y >= 0)
    calls.clear()
    def one(z):
        args = dict(position=q, control=(), scale=dtype(1), noise=z,
                    uniform=dtype(.5), logdensity=dtype(-.5))
        return step(*(args[name] for name in module.INPUTS))
    batch = jax.jit(lambda z: jax.lax.map(one,z))(jnp.array([[-2],[0],[1]],dtype))
    jax.block_until_ready(batch)
    jax.effects_barrier()
    assert len(calls) == 2 and all(row[0] >= 0 for row in calls)


def check_hmc(dtype, module):
    calls = []
    def target(q,c):
        jax.debug.callback(lambda x: calls.append(np.asarray(x).copy()), q)
        return -jnp.vdot(q,q)/2, -q
    step = jax.jit(module.bind(value_and_gradient=target).transition)
    q0, p0 = np.array([.3,-.75],dtype), np.array([.5,1.],dtype)
    A = np.array([[1.,.2],[.2,.75]],dtype)
    def energy(q,p):
        return (q@q + p@(A@p))/2
    for n, eps, u in ((0,.25,.9),(1,.25,0),(4,.25,.5),(4,2,.999)):
        q, p = q0.copy(), p0.copy()
        for _ in range(n):
            p -= (eps/2) * q
            q += eps * (A @ p)
            p -= (eps/2) * q
        error = energy(q,p)-energy(q0,p0)
        loga = min(0.,-error)
        accept = (-np.inf if u == 0 else np.log(u)) < loga
        calls.clear()
        inputs = dict(position=q0,momentum=p0,uniform=dtype(u),step_size=dtype(eps),
                      n_steps=n,inverse_mass=A,control=(),logdensity=dtype(-q0@q0/2),gradient=-q0)
        out = run(module, step, inputs)
        tol = 12*np.finfo(dtype).eps
        np.testing.assert_allclose(out["position"],q if accept else q0,rtol=tol,atol=tol)
        np.testing.assert_allclose(out["gradient"],-out["position"],rtol=tol,atol=tol)
        np.testing.assert_allclose(out["energy_error"],error,rtol=tol,atol=tol)
        assert bool(out["accepted"]) == accept and len(calls) == n


if __name__ == "__main__":
    for dt,name in ((np.float32,"Float32"),(np.float64,"Float64")):
        check_mh(dt,importlib.import_module(f"mh_{name}"))
        check_hmc(dt,importlib.import_module(f"hmc_{name}"))
    pure = importlib.import_module("pure_hmc")
    q, p = np.array([.2]), np.array([.4])
    entry = dict(position=q,momentum=p,uniform=.5,step_size=.2,n_steps=2,inverse_mass=np.ones(1),control=())
    out = run(pure,jax.jit(pure.transition),entry)
    np.testing.assert_allclose(out["logdensity"],-out["position"]@out["position"]/2)
    print("Metropolis–Hastings and Euclidean HMC: JIT transitions and target work match in both precisions.")
