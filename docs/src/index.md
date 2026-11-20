# Harmonic trajectory

```@setup kernels
using Main.KernelPages: comparison, excerpt, code, files, printed, provenance
```

A unit-mass particle in a standard normal potential has position `q`, momentum `p`, and Hamiltonian ``H=(q^\mathsf{T}q+p^\mathsf{T}p)/2``.

```@eval kernels
provenance()
```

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

The script also writes both compiler outputs to the directory you name. From the package checkout, run

```sh
julia --project=. examples/authored_leapfrog.jl /tmp/rkm-trajectory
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

## Samplers

| Method | What to look for |
| --- | --- |
| [Metropolis–Hastings](samplers/metropolis.md) | The proposal, support test and accept/reject update. |
| [Hamiltonian Monte Carlo](samplers/hmc.md) | Leapfrog integration and the energy test. |
| [Riemannian HMC](samplers/rmhmc.md) | The metric, implicit solves and reversal check. |
| [No-U-Turn sampler](samplers/nuts.md) | Two-sided trajectory expansion and its stopping rule. |
| [Warm-up schedules](samplers/warmup.md) | Window updates and tuning across chains. |
