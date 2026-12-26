# The samplers on a device

`nuts_advance.jl` runs many chains of the one-step NUTS as one kernel of
ReactiveKernels' device form on KernelAbstractions' CPU backend, and holds them
to the same chains in compiled Julia. Its header says what it compares and
within which tolerance.

`prepare_device.jl` tests the package's own entry to that form, `prepare_device`
with `transition!`, `keep!`, `kept` and `device_failure`: a small method against
the interpreter, also with a gradient that ReactiveKernels derives, what the
entry refuses, the one-step NUTS against both the route by hand of
`nuts_advance.jl` and compiled Julia, and the one-step NUTS from a stream with a
transition number below 1.

`chains.jl` holds what the two files share: the chains, their target and the
comparison. Neither file has been run yet.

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
repository's standard resolver. The project's `[sources]` table names Enzyme
alone, at the commit of `test/Project.toml`: the resolver takes ReactiveKernels
and the package's other pinned dependencies from the package's own
`Project.toml`. The project asks for ReactiveKernels 0.2.354 in `[compat]`, so
the package has to pin that version or a later one. `launch!` takes a backend
from 0.2.289 on. From 0.2.322 on, an error that a chain throws on a backend ends
that chain alone, and a function that is only for a `Vector` runs on ordinary
arrays. From 0.2.354 on, a gradient that ReactiveKernels derives is taken inside
the kernel. `prepare_device.jl` tests all three.

```sh
julia --startup-file=no --project=test/device test/device/nuts_advance.jl
julia --startup-file=no --project=test/device test/device/prepare_device.jl
```

One process on one thread is enough. Use the host's normal compute admission.

## Where it runs

On our hosts, by hand: both files are under `[local]` in `test/groups.toml`. No
hosted job runs them. `test/environment.jl` builds one environment, from
`test/Project.toml`, and every job of `.github/workflows/test.yml` runs its
group in that one. A hosted job for these files would need that script to build
another project, and a job with a build and a cache key of its own.
