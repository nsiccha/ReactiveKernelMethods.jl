# No-U-Turn Sampler

```@setup kernels
using Main.KernelPages: comparison, excerpt, files, results
stop_reason(r) = r.turning ? "U-turn" : r.diverged ? "divergence" : "maximum depth"
```

NUTS grows a trajectory by doubling in a sampled direction and chooses a proposal by its trajectory weight.

## Test a join for a U-turn

The BlackJAX stopping rule subtracts half of each endpoint momentum from the summed momentum. It checks the resulting vector against each endpoint velocity. A nonpositive dot product at either end signals a U-turn.

```@eval kernels
comparison("Stop when an endpoint turns back";
    source = [
        excerpt("src/nuts.jl";
            from=r"^\s*v_a = kinetic_velocity", to=r"^\s*span_turn = uturn\(v_a, v_d, rho\)"),
        excerpt("src/nuts_kernels.jl"; from=r"^@kernel _nuts_blackjax_turn", to=r"^end$"),
        "Complete stopping and velocity equations" => "src/nuts_kernels.jl",
        "Complete trajectory and doubling method" => "src/nuts.jl",
    ],
    julia = [
        excerpt("generated/samplers/julia/nuts.jl";
            from=r"^\s*merged_sum = .*sub_sum", to=r"^\s*span_turn = .*dot\(v_a, rho\)"),
        "Complete generated Julia transition" => "generated/samplers/julia/nuts.jl",
    ],
    jax = [
        excerpt("generated/samplers/jax/nuts.py";
            from=r"^\s*merged_sum\w* = .*sub_sum", to=r"^\s*span_turn\w* = .*dot\(.*rho"),
        "Complete generated JAX module" => "generated/samplers/jax/nuts.py",
    ])
```

## How the tree is stored

The archived RK method recurses through child subtrees, while the current method grows the binary tree iteratively. Each set bit in the count of preceding leaves represents a completed sibling. `finish_leaf!` walks those bits, merges the pending spans, and saves a checkpoint at the first free level. One checkpoint row per level suffices. The method can also record one row per leaf when `record_leaves=true`.

```@eval kernels
files("Archived tree" => "backup/2026-11-15/benchmark/nuts_kernel_authoring_fixture.jl",
    "Current checkpoint and leaf layout" => "src/nuts_state.jl"; inline=true)
```

The shown summary specializes the stopping rule and omits the leaf tape. The transition doubles the trajectory, integrates its leaves, and joins completed checkpoints. The Julia driver stores checkpoint rows in its prepared workspace. Both evaluate the joint target once per visited leaf when the starting density and gradient are supplied.

## One stochastic transition

Start at the origin of an eight-dimensional standard Gaussian. Use an identity diagonal inverse mass, step size `0.25`, maximum depth `10`, cached log density `0`, and cached zero gradient. Both runs use BlackJAX stopping. The native Julia draw uses `UInt64(731)` and JAX uses `jax.random.key(731)`. The backend generators produce different momenta and tree choices.

```@eval kernels
results("nuts", ("Returned quantity", "Julia", "JAX"),
    "Visited leaves" => :n_states,
    "Attempted doublings" => :depth,
    "First two coordinates" => r -> r.position[1:2],
    "Selected log density" => :logdensity,
    "Mean acceptance statistic" => :acceptance_rate,
    "Stop reason" => stop_reason)
```

The Julia example counts its target calls.

```@eval kernels
results("nuts", ("Returned quantity", "Julia"),
    "Visited leaves" => :n_states,
    "Target calls" => :target_calls)
```

To replay identical random choices across backends, construct the method with `nuts_randomness(:injected)` and supply the same momentum, directions and choice uniforms to each.

From the package checkout, run the Julia script with `julia --project=. examples/samplers/nuts.jl`. The JAX script imports the tracked module from `generated/samplers/jax` and its support modules from `python`.

```@eval kernels
files("Julia example" => "examples/samplers/nuts.jl", "JAX example" => "examples/samplers/nuts.py")
```
