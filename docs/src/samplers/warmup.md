# Warm-up schedules

```@setup kernels
using Main.KernelPages: code, comparison, excerpt, files, results
```

The fixed schedule fits each round into the remaining warm-up or sampling budget. The adaptive centering schedule chooses which controls enter the next window. The rules that adapt a step size and a metric during warm-up are each written once, and a warm-up holds them by name.

## Adaptation rules

A rule is a state with its own updates. Dual averaging moves the logarithm of the step size towards a target acceptance rate:

```@eval kernels
code("src/adaptation.jl"; from=r"^@kernel dual_averaging", to=r"^end$", limit=40)
```

It has two updates because the shipped warm-ups differ in their arithmetic. `fit!` is Stan's update as DynamicHMC and WarmupHMC run it. `fit_used!` is BlackJAX's: its first update is iteration one, and its average takes the step the transition used.

Welford's running covariance and Stan's window schedule are written the same way:

```@eval kernels
code("src/adaptation.jl"; from=r"^@kernel welford", to=r"^end$", limit=20)
```

```@eval kernels
code("src/window_adaptation.jl"; from=r"^@kernel stan_windows", to=r"^end$", limit=20)
```

A warm-up holds a rule under a name in its own state. An input given there names a quantity of the warm-up. Every other input and field of the rule is the warm-up's `<name>_<field>`, such as `da_log_step`. The dense warm-up of `fixed_dense_method` holds all three:

```@eval kernels
code("src/fixed.jl"; from=r"^\s*da = dual_averaging", to=r"^\s*covariance = welford")
```

Its adaptation step calls their updates and reads their fields:

```@eval kernels
code("src/fixed.jl"; from=r"^\s*fit_used!\(da, acceptance_rate\)", to=r"^ {8}end$", limit=14)
```

`warmuphmc_method` holds the same dual averaging with `fit!`, and WarmupHMC's halo recorder, which keeps running sums of the recorded positions and gradients:

```@eval kernels
code("src/adaptation.jl"; from=r"^@kernel shifted_sums", to=r"^end$", limit=24)
```

```@eval kernels
code("src/warmuphmc.jl"; from=r"^\s*da = dual_averaging\(; target=target_acceptance\)", to=r"online=online_halo\)")
```

```@eval kernels
files("Complete adaptation rules" => "src/adaptation.jl", "Complete halo recorder and WarmupHMC chain" => "src/warmuphmc.jl")
```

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
