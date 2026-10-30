# Adaptive NUTS through Reactant: historical receipt

> **Historical receipt.** ReactiveKernels no longer has a Reactant path: its
> Reactant extension, tensorized lowering and Reactant tests were removed. This
> page keeps the measurements as recorded. Nothing on it runs Reactant, and the
> RK functions and test files it names no longer exist.

```@eval
Main.ReactiveKernelMethodsDocs.render_review_status(:frozen_sampling)
```

```@eval
Main.ReactiveKernelMethodsDocs.render_result_assets()
```

This page preserves the frozen adaptive-NUTS Reactant receipt without executing
NUTS compiler or runtime code during the docs build. It is historical
compiler-acceptance evidence, not a claim that the current moving NUTS or
generic structural-state frontier should gate documentation publication.

The source authority is
[`kernel_nuts_reactant.jl`](https://github.com/nsiccha/ReactiveKernels.jl/blob/452071f1b1d7a2f3ab23550419b2d41c533a7767/packages/ReactiveKernelsNUTSExamples/src/nuts_runtime/kernel_nuts_reactant.jl),
and the executable acceptance authority is
[`test_kernel_nuts_reactant.jl`](https://github.com/nsiccha/ReactiveKernels.jl/blob/452071f1b1d7a2f3ab23550419b2d41c533a7767/test/test_kernel_nuts_reactant.jl).
Neither is loaded or run by this page.

## Frozen matched-control result

```@eval
Main.ReactiveKernelMethodsDocs.render_nuts_reactant_benchmark()
```

The checked-in receipt compares one synchronous CPU call per full-depth
transition, with identical pre-generated momentum, direction, and exponential
bundles. Compilation, transfers, state setup, random generation, and result
readback are reported outside steady-state timing.
The focused plot and table show absolute transition latency, native-relative
latency, a plain faster/slower interpretation, and leapfrog throughput together;
compilation and first-call costs stay in their own compact table.

The immutable input is
[`nuts-reactant-v1.toml`](https://github.com/nsiccha/ReactiveKernelMethods.jl/blob/main/benchmark/receipts/nuts-reactant-v1.toml).
It is not adaptation, retained-draw, ESS, accelerator-transfer, or
time-to-effective-sample evidence. Sampling and WALNUTS compiler work remains
outside the docs execution gate.
