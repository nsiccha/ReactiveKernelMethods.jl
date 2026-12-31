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

At the ReactiveKernels source `02510074` (0.2.267), which this environment
declared up to RKM 0.1.96, with Julia 1.10.12 and JAX 0.12.2 on CPU, the
native suite passed in both precisions: 2015 of 2015 tests in Float32 and
2015 of 2015 in Float64. The environment has moved to later sources since
(`Project.toml` names the current one). No run of the suite or of `jax_check.py`
at a later source is recorded here, and no GitHub workflow runs them.
Inverse round-trip checks use a per-coordinate bound for the cancellation
introduced by subtracting a location after a small forward scale.

`jax_check.py` passed at that source in three calls: `--precision Float32
--parts centering` (65 emitted comparisons), `--precision Float32 --parts nuts`
(149) and `--precision Float64 --parts centering nuts` (203). The scalar checks
run in every call. Together the three cover what the command above runs in one
call; the one call itself was not run.

The two Float32 failures that this section recorded at ReactiveKernels
0.1.490, one in centering and one in NUTS, did not occur at this source.

These numbers are of the suite as it was up to RKM 0.1.96, with an HSGP cell
among its synthetic cells. Since 0.1.97 the suite has no HSGP cell, so its
centering part has fewer rows and a run counts fewer tests and fewer emitted
centering comparisons than above. The NUTS part is as it was.
