# Warm-up schedules

```@setup kernels
using Main.KernelPages: comparison, excerpt, files, results
```

The fixed schedule fits each round into the remaining warm-up or sampling budget. The adaptive centering schedule chooses which controls enter the next window.

## Fixed segment length

After eight of ten warm-up steps, a five-step segment is shortened to the steps that remain.

```@eval kernels
results("fixed_length", ("Quantity", "Julia"), "Segment length" => :count)
```

```@eval kernels
comparison("Fixed segment length";
    source = [
        excerpt("src/fixed.jl"; from=r"^@kernel _fixed_length", to=r"^end$"),
        "Complete authored schedule" => "src/fixed.jl",
    ],
    julia = [
        "The prepared Julia transition computes the segment length directly.",
        excerpt("generated/samplers/julia/fixed_length.jl";
            from=r"^\s*count = min\(", to=r"^\s*end\)\)$"),
        "Complete prepared Julia decision" => "generated/samplers/julia/fixed_length.jl",
    ],
    jax = [
        excerpt("generated/samplers/jax/fixed_length.py";
            from=r"^\s*remaining = jax\.lax\.cond", to=r"^\s*return jnp\.asarray\(count"),
        "Complete JAX decision" => "generated/samplers/jax/fixed_length.py",
    ])
```

```@eval kernels
files("Complete emitted JAX schedule" => "test/generated/fixed_shared.py")
```

## Controls at a window boundary

With selected controls `[0.75, 0.25]` and current controls `[0.0, 1.0]`, an adaptive chain keeps its current controls in terminal adaptation (phase 2). During another warm-up window (phase 1), it uses the selected controls.

```@eval kernels
results("next_control", ("Quantity", "Julia"), "Controls kept in phase 2" => :next)
```

```@eval kernels
comparison("Controls at a window boundary";
    source = [
        excerpt("src/adaptive_centering.jl";
            from=r"^@traceable function _choose_control", to=r"^end$", until=1),
        "Complete authored schedule" => "src/adaptive_centering.jl",
    ],
    julia = [
        "Julia calls the authored helper and stores its result in the workspace buffer.",
        excerpt("generated/samplers/julia/next_control.jl"; from=r"^\s*next = _julia_store!"),
        "Complete prepared Julia decision" => "generated/samplers/julia/next_control.jl",
    ],
    jax = [
        excerpt("generated/samplers/jax/next_control.py";
            from=r"^\s*use_selected = ", to=r"^\s*return jax\.lax\.cond"),
        "Complete JAX decision" => "generated/samplers/jax/next_control.py",
    ])
```

```@eval kernels
files("Complete emitted JAX schedule" => "generated/adaptive_centering.py")
```

## Running a round

The comparisons execute the production decision kernels as individual transitions. For a complete schedule, Julia runs the method with `run!(states, method)`. The full JAX modules expose `run` for a single-chain round and `run_quorum` for a batch. The fixed round reads the remaining budget before it enters the counted loop.
