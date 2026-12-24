# Log-exp adoption acceptance

This focused environment tests the library primitives used by centering and
NUTS. Resolve `test/logexp` with RKM from this worktree using the repository's
standard resolver. Its source pins match the package and the existing Enzyme
test pin; no BRM model or sampling chain is needed. When this project is still
untracked, use `RESOLVE_PROJECT_CONTRACT=1` to omit undeclared weak dependencies.

Run the Julia checks and generate Python modules into a scratch directory:

```sh
julia --startup-file=no --project=test/logexp test/logexp/runtests.jl /path/to/output
python3 test/logexp/jax_check.py /path/to/output
```

Use the host's normal compute admission for these commands. The Python check
requires JAX with x64 available and runs on CPU. The output directory contains
the actual emitted modules and native reference values, not committed fixtures.

Coverage includes Float32/Float64 scalar values, types, finite-tie and tail
gradients; synthetic unit, stick-breaking and CAR-complement scales (an HSGP
cell's scale and floor are BayesianRegressionModels' function and are not here);
centering map/inverse/Jacobian/geometry; and Gaussian, equal-weight and
zero-density injected NUTS transitions under both rules. Every reported NUTS
output is compared between the interpreter, native emitter and emitted JAX.
Infinity ties have no unique mathematical derivative: the tests record the
first-operand convention shared by these backends, separately from finite ties.
This is bounded numerical acceptance, not sampling or throughput evidence.

## The acceptance boundary as recorded

The record below is of the RK source `4ce512e3` (0.1.490), which this project
declared then. The project pins a later ReactiveKernels now.

At that source the native suite passed in both precisions. JAX scalar checks
passed in both precisions; Float64 centering and the six Float64 injected
transitions passed. Inverse round-trip checks use a per-coordinate bound for
the cancellation introduced by subtracting a location after a small forward
scale.

The full JAX command failed in Float32 centering: the emitted
`sqrt(convert(eltype(x), 2pi))` domain guard applied NumPy to a tracer.
Float32 NUTS independently failed on an emitted NumPy cast of `-Inf` in the
energy-error kernel. Both failures also reproduced with the unchanged canonical
RKM `9cc657d0` at the same RK pin. While either stands, Float32 JAX integration
is not accepted; the scalar passes do not establish that acceptance. The full
command does not hide a failure. The groups that passed run on their own with:

```sh
python3 test/logexp/jax_check.py /path/to/output --parts scalar
python3 test/logexp/jax_check.py /path/to/output --precision Float64
```

What is known of the two failures now:

- The expression of the first is not in the package any more. It stood in the
  package's own HSGP spectrum, which went when an HSGP cell's scale became
  BayesianRegressionModels' function, and this check's HSGP cell went with it.
  The failure cannot recur in that form. Whether the Float32 centering part
  passes is open until it has run on a source without that expression.
- The expression of the second is unchanged in the package:
  `oftype(delta, -Inf)` in `_nuts_error` (`src/nuts_kernels.jl`). Its record is
  of ReactiveKernels 0.1.490; a run at the version pinned now would say whether
  it still stands.
