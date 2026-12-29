# The samplers on a device

`nuts_advance.jl` runs many chains of the one-step NUTS as one kernel of
ReactiveKernels' device form on KernelAbstractions' CPU backend, and holds them
to the same chains in compiled Julia. Its header says what it compares and
within which tolerance. It also checks a NUTS segment with gradients supplied
between launches against the interpreter and the direct ReactiveKernels calls.

`prepare_device.jl` tests the package's own entry to that form, `prepare_device`
with `transition!`, `keep!`, `kept` and `device_failure`: a small method against
the interpreter, also with a gradient that ReactiveKernels derives, what the
entry refuses, the one-step NUTS against both the route by hand of
`nuts_advance.jl` and compiled Julia, and the one-step NUTS from a stream with a
transition number below 1 or one that overflows at the end of a transition.
It checks gradient buffer reuse during preparation, which chains need a gradient
between launches, the host callback's failure and recovery, and a reset with `keep!`
after a slice write and `KeptChanged` on the plain loop.

`card.jl` runs on an NVIDIA card what `prepare_device.jl` runs on the CPU
backend: the small method, the derived gradient, draws from a stream, an error
that one chain throws, the one-step NUTS with its state kept on the card,
and two successive steps from a stream with a separate key per chain. It
checks that swapping keys swaps the results from identical starts and that
a bad transition number fails just its chain. It
also prints what a call costs for 4,096 chains, on the card and on a plain loop.

`chains.jl` holds what all three files share: the chains, their target and the
comparison. `launches.jl` holds the tests that `prepare_device.jl` and `card.jl`
share.

## What has run

The 0.1.99 tests ran on 29 December 2026 and passed, with ReactiveKernels 0.2.417,
KernelAbstractions 0.10.9 and Enzyme 0.13.222: `nuts_advance.jl` with 24 checks,
`prepare_device.jl` with 143, and `card.jl` with 43 on an NVIDIA RTX 5060 Ti with
CUDA 6.6.0.

`card.jl` printed these times for the one-step NUTS by DynamicHMC's rule, on a
Gaussian target of 3 dimensions in `Float64`. One call takes one step in every
chain:

| | 8 chains on the card | 4,096 chains on the card | 4,096 chains on a plain loop, one thread |
| :-- | --: | --: | --: |
| first call | 10 s | 1.1 s | 0.28 s |
| a later call | 0.21 ms | 0.57 ms | 57 ms |

A later call is the 40th for 8 chains, and the mean of calls 2 to 40 for 4,096.
Preparing the method for the card took 48 s before the first call of the 8
chains. The columns ran in this order in one process, so the first call of the
4,096 chains is not that of a fresh process. This is one run, on a host that was
busy with other work, which can slow the plain loop more than the card. It gives
the order of the cost and is no benchmark.

## Why a project of its own

From KernelAbstractions 0.10 on the CPU backend is PoCL: a kernel is compiled to
OpenCL, as for a graphics card, and runs on the host. That is what makes this
run worth having without a card, and it is why the project allows 0.10 only.

It is also what the package brings with it. Read on one host on 23 December
2026 for KernelAbstractions 0.10.10, not measured as a build:

- 16 packages that `test/Project.toml` does not resolve, KernelAbstractions
  among them. GPUCompiler and LLVM are there already, through Enzyme.
- 395 MB of installed artifacts, of which PoCL is 310 MB.
- A compiled image of 26 to 28 MB for KernelAbstractions, whose build launches
  a kernel. The image of version 0.9.48 is 1.7 MB.

In `test/Project.toml` every test process and every hosted job would build
this. Here one process does.

## Run

Resolve `test/device` with ReactiveKernelMethods from this checkout, using the
repository's standard resolver. The project's `[sources]` table pins Enzyme,
MutatingFunctions, ReactiveKernels with its two back ends, and Treebars at the
commits that `test/Project.toml` and the package name. Like the package, it
requires ReactiveKernels 0.2.454 or later in the 0.2 series. `launch!` takes a backend from 0.2.289 on. From 0.2.322 on, an error
that a chain throws on a backend ends that chain alone, and a function that is
only for a `Vector` runs on ordinary arrays. From 0.2.354 on, a gradient that
ReactiveKernels derives is taken inside the kernel. `prepare_device.jl` tests all three.

```sh
julia --startup-file=no --project=test/device test/device/nuts_advance.jl
julia --startup-file=no --project=test/device test/device/prepare_device.jl
julia --startup-file=no --project=test/device test/device/card.jl
```

One process on one thread is enough. Use the host's normal compute admission.

## Where it runs

On our hosts, by hand: the three files are under `[local]` in `test/groups.toml`. No
hosted job runs them. `test/environment.jl` builds one environment, from
`test/Project.toml`, and every job of `.github/workflows/test.yml` runs its
group in that one. A hosted job for these files would need that script to build
another project, and a job with a build and a cache key of its own.
