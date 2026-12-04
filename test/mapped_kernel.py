"""Run the mapped-kernel module emitted by mapped_kernel.jl and compare with NumPy."""
import sys

# Imports may read installed Julia package trees; never add bytecode there.
sys.dont_write_bytecode = True

import importlib

import jax

jax.config.update("jax_enable_x64", True)
import numpy as np


def main(directory):
    sys.path.insert(0, directory)
    m = importlib.import_module("mapped")
    xs = np.array([[1.0, 2, 3], [4, 5, 6]])
    A = np.array([[1.0, 2], [3, 4], [5, 6]])
    b = np.array([0.5, -0.5, 1.0])
    Ms = np.stack([[[2.0, 1], [1, 3]], [[1.0, 0], [0, 1]], [[4.0, -1], [-1, 2]], [[1.0, 2], [2, 5]]], axis=-1)
    vs = np.array([[1.0, 0, 2, -1], [1, 1, -1, 3]])
    cs = np.array([0.0, 1.0, -2.0, 0.5])
    assert m.INPUTS == ("xs", "A", "b", "Ms", "vs", "cs"), m.INPUTS
    ys, ss, ws, qs = jax.jit(m.transition)(xs, A, b, Ms, vs, cs)
    np.testing.assert_allclose(ys, A @ xs + b[:, None])
    np.testing.assert_allclose(ss, (A @ xs + b[:, None]).sum(axis=0))
    np.testing.assert_allclose(ws, np.einsum("ijk,jk->ik", Ms, vs))
    np.testing.assert_allclose(qs, np.einsum("ik,ijk,jk->k", vs, Ms, vs) + cs)
    print("mapped kernels: JAX matches")


if __name__ == "__main__":
    main(*sys.argv[1:])
