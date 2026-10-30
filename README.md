# ReactiveKernelMethods.jl

The iterative-method compiler for
[ReactiveKernels](https://github.com/nsiccha/ReactiveKernels.jl), and the
sampler methods built with it.

ReactiveKernels compiles pure have→want graphs. This package compiles stateful
`@kernel` objects and free update methods into state machines on top of it.
Author them with this package's `@kernel`, which ReactiveKernels' own export
would otherwise shadow:

```julia
using ReactiveKernels
using ReactiveKernelMethods
using ReactiveKernelMethods: @kernel

@kernel leapfrog!(phasepoint; stepsize) = begin
    @. phasepoint.mom -= 0.5 * stepsize * phasepoint.dham_dpos
    @. phasepoint.pos += stepsize * phasepoint.dham_dmom
    @. phasepoint.mom -= 0.5 * stepsize * phasepoint.dham_dpos
end
```

Every other `@kernel` body expands exactly as with ReactiveKernels'. The
package provides:

- the stateful `@kernel` front end: method-bearing objects with the metadata
  the compiler reads, free update methods (a body that mutates its first
  argument, or a `!!` name), the `copy!!` intrinsic and the
  `KernelObject`/`KernelView` skeletons;
- `compile_stateful`, `stateful_compiler_bindings`, `functionalize_stateful`,
  `stateful_snapshot`, `compile_state_transition`, `initial_transition_state`,
  `validated_compiled_transition` and `stateful_control_bounds`;
- effect ports and host-drained observations: `pure_callable_port`,
  `effect_callable_port`, `effect_lowering_port`, `structured_state_port`,
  `total_functional_lowering`, `initial_transition_effects`,
  `transition_with_effects` and `drain_observations!`;
- functionalized randomness: `rng_provider` and `OrderedRNGReplay`;
- the experimental captured-program interface: `prepare_transpiled`,
  `initial_transpiled_state` and `transpiled_endpoint`;
- the token-preserving binder `partial` (`PartialFunction`).

The compiler and its front end were moved here from ReactiveKernels at
[`a7aacf3fb`](https://github.com/nsiccha/ReactiveKernels.jl/commit/a7aacf3fb89c61eb28de1b0746eb858cee64165f);
the git history of its files before the move is in that repository. It depends
on ReactiveKernels and uses its internals; ReactiveKernels does not depend on
it.

## Layout

```text
ReactiveKernelMethods          src/: the compiler
packages/
├── ReactiveKernelsNUTSExamples     NUTS/HMC compiler-acceptance runtime
├── ReactiveKernelsStreamingStats   mergeable and compiled online moments
├── ReactiveKernelsHMCDiagnostics   HMC summary diagnostics
│   ├── ReactiveKernelsNUTSExamples
│   └── ReactiveKernelsStreamingStats
└── ReactiveKernelsHMCExamples      ReactiveHMC.jl ports and the scalar HMC
                                    transition, on ReactiveKernels alone
test/          compiler, sampler and corpus tests
benchmark/     ReactiveHMC, NUTS, WALNUTS, Pathfinder and nutpie corpora,
               sampler benchmarks and their receipts
examples/      NUTS, online-statistics and nutpie launchers
```

## Tests

The repository is private, so its tests run on the fleet hosts, not on GitHub
Actions. ReactiveKernels is unregistered and Julia 1.10 ignores `[sources]`, so
build the environment first:

```sh
julia --startup-file=no deps/setup.jl <environment> [<ReactiveKernels checkout>]
julia --startup-file=no --project=<environment> test/runtests.jl [<group or file>...]
```

`test/runtests.jl` takes group names (`core`, `acceptance-compiler`,
`acceptance-runtime`, `acceptance-samplers`, or `acceptance` for all
acceptance groups) or single file names; no argument runs everything.

## Docs

The docs build on a fleet host too. `docs/setup.jl` develops the given
ReactiveKernels checkout and clones the unregistered renderers at the pins the
ReactiveKernels docs build uses:

```sh
julia --startup-file=no docs/setup.jl <ReactiveKernels checkout>
julia --startup-file=no --project=docs docs/test_benchmark_views.jl
julia --startup-file=no --project=docs docs/make.jl
```

`make.jl` checks the rendered pages against their contracts and writes the site
to `docs/build`; it does not deploy.
