# Harmonic trajectory

```@setup kernels
using Main.KernelPages: comparison, excerpt, code, files, printed, provenance
```

A unit-mass particle in a standard normal potential has position `q`, momentum `p`, and Hamiltonian ``H=(q^\mathsf{T}q+p^\mathsf{T}p)/2``.

```@eval kernels
provenance()
```

To regenerate the JAX modules shown here, add `ReactiveKernelsJAX` to
your environment and run `using ReactiveKernelsJAX`. You can load it before
or after `ReactiveKernelMethods`. Native Julia transitions need neither the
printer nor Python.

## Leapfrog integration

Each iteration applies a half kick to momentum, moves the position, and applies the second half kick at that new position. Only the final position and momentum enter the returned energy.

```@eval kernels
comparison("Four steps of harmonic leapfrog";
    source = [
        excerpt("examples/authored_leapfrog.jl"; from=r"^@kernel leapfrog!", to=r"^end$"),
        excerpt("examples/authored_leapfrog.jl"; from=r"^@kernel integrate!", to=r"^end$"),
        "Complete authored trajectory and runnable example" => "examples/authored_leapfrog.jl",
    ],
    julia = [
        excerpt("generated/samplers/julia/harmonic_trajectory.jl";
            from=r"^\s*for \w+\s*(=|in)\s*1:.*steps", to=r"^\s*end\s*$"),
        "Complete generated Julia transition" => "generated/samplers/julia/harmonic_trajectory.jl",
    ],
    jax = [
        excerpt("generated/samplers/jax/harmonic_trajectory.py";
            from=r"^\s*def (?:repeat|step)\w*\(", to=r"jax\.lax\.fori_loop\(", limit=13),
        "Complete generated JAX module" => "generated/samplers/jax/harmonic_trajectory.py",
    ])
```

The Julia file contains the driver returned by `julia_expr`. Its workspace holds the prepared array buffers. The Python file exports `transition(q, p, dt, steps)` for use with `jax.jit`.

## Run the transition

Prepare the four-step trajectory and execute it with the native Julia workspace.

```@eval kernels
code("examples/authored_leapfrog.jl"; from=r"^function harmonic_trajectory", to=r"^end$")
```

```@eval kernels
code("examples/authored_leapfrog.jl"; from=r"^\s*sampler = harmonic_trajectory", to=r"@show transition!")
```

The script writes both compiler outputs to the directory you name. From a
checkout with the README's `.local-env` and ReactiveKernelsJAX installed, run

```sh
julia --project=.local-env examples/authored_leapfrog.jl /tmp/rkm-trajectory
```

The same inputs can be passed directly to the emitted JAX module.

```@eval kernels
code("examples/samplers/harmonic_trajectory.py"; from=r"^import jax$", to=r"^\)$")
```

```@eval kernels
files("Complete JAX example" => "examples/samplers/harmonic_trajectory.py")
```

Both runs produced the same final state.

```@eval kernels
printed("harmonic_trajectory")
```

## Inspect array sizes

Use `method_text(step; layouts=true)` or `program_text(step; layouts=true)`
to see which input sets each axis. A temporary with two axes such as
`[4, size(position, 1)]` has four rows at every call and one column per
coordinate. If an opaque function supplies only an example, an axis can
read `unresolved`. JAX export warns when a reserve must keep that example
size and identifies the affected field and axis.

Array shapes are available when JAX traces a call. A reserve that uses an
integer argument as a size lists its name in `STATIC_INPUTS`. An integer
inside a record appears in `STATIC_FIELDS` instead. For example, if
`info.count` gives the exponent in `2^info.count` and `info.x` is an
array, build the record inside the function that JAX traces.

```python
def call(count, x, *rest):
    return transition({"count": count, "x": x}, *rest)

step = jax.jit(call, static_argnums=(0,))
```

Here `transition` is the exported function, bound to any required callbacks.
The count is static. The array can change length independently.

The direct JAX printer uses the declared axes for nested records and
Cholesky factors. With `resolved_procedure`, the ReactiveKernels 0.2.538
interpreter accepts a record without sizes. To carry a record with array
fields through a loop, ReactiveKernelsJAX 0.1.73 needs a matching record
already available. ReactiveKernels accepts a Cholesky input and rejects a
Cholesky reserve.

## Samplers

| Method | What to look for |
| :-- | :-- |
| [Metropolis–Hastings](samplers/metropolis.md) | The proposal, support test and accept/reject update. |
| [Hamiltonian Monte Carlo](samplers/hmc.md) | Leapfrog integration and the energy test. |
| [Riemannian HMC](samplers/rmhmc.md) | The metric, implicit solves and reversal check. |
| [No-U-Turn sampler](samplers/nuts.md) | Two-sided trajectory expansion and its stopping rule. |
| [Warm-up schedules](samplers/warmup.md) | Window updates and tuning across chains. |
