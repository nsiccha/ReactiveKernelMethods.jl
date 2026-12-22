# Samplers against forms

Which forms each shipped sampler takes today, tried on one tiny problem.
`test/sampler_forms.jl` computes every cell and fails where one differs from
this file; its first lines say how to write the file again. A refusal is
recorded as it is.

The forms:

- **Julia, prepared**: `prepare_julia`, the compiled form that writes into the
  caller's buffers. One step is compared with the interpreter (`run!` or
  `run_resolved`).
- **JAX source**: `jax_source`, for NUTS also `jax_nuts_source`, and for a
  quorum method both `jax_source(method)` and the module with a resolved round.
- **JAX, run**: the emitted module run once on the CPU and compared with the
  interpreter.
- **C++ source**: `cpp_source`, for NUTS `nuts_cpp_source`. Nothing is compiled.
- **one kernel**: `resolved_kernel`, the whole method as one ReactiveKernels
  kernel.
- **many chains, Julia**: `quorum_state` and one round of `advance!` on two
  equal chains, compared with one chain.
- **many chains, JAX**: `jax.vmap` of the emitted transition over two equal
  chains, each compared with the interpreter.
- **one evaluation per call**: `nuts_advance_method`, prepared and compared
  with the interpreter, and `nuts_advance_kernel`. Each call advances a
  transition by one target evaluation.

The cells: `matches`, the form ran and agreed with the reference. `generated`
and `built`, the source or the kernel was made and nothing ran. `refused`,
making the form threw. `fails`, the form was made and running it threw.
`differs`, it ran and disagreed. `no entry`, the package offers no such form of
this sampler. `not tried`, a form exists and this file does not run it.
`no source`, there was nothing to run. `not run`, no session has computed the
cell yet: the row or the column needs a variable that was not set.

The targets: Metropolis, HMC, the replica exchange pair and NUTS take theirs
as ReactiveKernels kernels, so every form can contain it. NUTS takes its
variates as an input, so that Julia and JAX run the same transition. Julia,
C++ and the one kernel read them with graph kernels
(`nuts_randomness(:injected_graph)`). JAX reads them with the package's Python
functions (`:injected`) and takes the target kernel with its input types
declared: `jax_source` refuses a kernel input whose type is not declared, the
graph kernels' `key` included.
Riemannian HMC and the SVI iteration call Julia functions, bound again in JAX.
The warm-up's target is a Julia function, given as a ReactiveKernels kernel to
C++ and to the one kernel; its random draws stay Julia functions. Adaptive
centering and fixed shared call an opaque sampler. A quorum method (the
warm-up, adaptive centering, fixed shared) is resolved for what a chain
carries between rounds: its sources, and the computed values the package asks
to be carried. One round is one step.

| sampler | Julia, prepared | JAX source | JAX, run | C++ source | one kernel | many chains, Julia | many chains, JAX | one evaluation per call |
|---|---|---|---|---|---|---|---|---|
| Metropolis | matches | generated | matches | generated | built | no entry | matches | no entry |
| HMC | matches | generated | matches | generated | built | no entry | matches | no entry |
| Riemannian HMC | matches | generated | matches | refused [1] | refused [1] | no entry | matches | no entry |
| replica exchange pair | matches | generated | matches | generated | built | no entry | matches | no entry |
| NUTS | matches | generated | matches | generated | built | no entry | matches | matches |
| WarmupHMC warm-up | matches | generated | not tried [2] | refused [3] | refused [3] | matches | not tried [2] | no entry |
| adaptive centering | matches | generated | not tried [2] | refused [4] | refused [4] | matches | not tried [2] | no entry |
| fixed shared | matches | generated | not tried [2] | refused [4] | refused [4] | matches | not tried [2] | no entry |
| SVI iteration | matches | generated | matches | refused [5] | refused [5] | no entry | matches | no entry |

## Notes

[1] ArgumentError: resolved_kernel needs an RK graph binding for metric_and_jacobian; native/JAX callables cannot be emitted

[2] this file does not run a quorum module in JAX

[3] ArgumentError: resolved_kernel needs an RK graph binding for transition_key; native/JAX callables cannot be emitted

[4] ArgumentError: resolved_kernel needs an RK graph binding for sampler_init; native/JAX callables cannot be emitted

[5] ArgumentError: resolved_kernel needs an RK graph binding for global_term; native/JAX callables cannot be emitted
