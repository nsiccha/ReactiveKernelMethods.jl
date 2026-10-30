# Changelog

All notable changes to ReactiveKernelMethods.jl are documented here, newest
first. The nested packages under `packages/` keep their own versions.

Every landing that adds or changes public API (an export, a macro, a keyword,
a method, or documented behaviour a dependant can rely on) bumps the patch
digit in `Project.toml` and adds its entry under a new heading at the top of
this file. An entry that breaks something a dependant relies on says
**Breaking:** and what to change.

## 0.1.0

- The iterative-method compiler, moved out of ReactiveKernels at
  [`a7aacf3fb`](https://github.com/nsiccha/ReactiveKernels.jl/commit/a7aacf3fb89c61eb28de1b0746eb858cee64165f):
  `compile_stateful`, `stateful_compiler_bindings`, `functionalize_stateful`,
  `stateful_snapshot`, `compile_state_transition`, `initial_transition_state`,
  `validated_compiled_transition`, `stateful_control_bounds`, the effect and
  observation ports, `rng_provider`, `OrderedRNGReplay`, `prepare_transpiled`,
  `initial_transpiled_state`, `transpiled_endpoint`, `partial` and
  `PartialFunction`. Code that called them from `ReactiveKernels` loads
  `ReactiveKernelMethods` and calls them from there.
- The nested packages `ReactiveKernelsNUTSExamples`,
  `ReactiveKernelsStreamingStats` and `ReactiveKernelsHMCDiagnostics` (same
  names and UUIDs), with the ReactiveHMC, NUTS, WALNUTS, Pathfinder and nutpie
  corpora, benchmarks, receipts and documentation pages.
- The nested package `ReactiveKernelsHMCExamples`: `ReactiveHMCExamples` (the
  ReactiveHMC.jl phase-point and integrator ports, formerly in
  `ReactiveKernelsCompatibilityExamples`), `HMCExample` (the scalar HMC
  transition batched through `replica`, formerly in
  `ReactiveKernelsKernelExamples`) and `ReactiveHMCArtifacts`, the ReactiveHMC
  half of `CompatibilityArtifacts`.
- The motorcycle HSGP HMC driver (`benchmark/brm_hsgp/hmc.jl`), its report and
  receipts, and the historical matched-T HMC receipts, which leave
  ReactiveKernels with its sampler code.
