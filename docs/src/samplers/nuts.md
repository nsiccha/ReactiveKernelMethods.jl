# No-U-Turn Sampler

```@setup kernels
using Main.KernelPages: code, comparison, excerpt, files, results
stop_reason(r) = r.turning ? "U-turn" : r.diverged ? "divergence" : "maximum depth"
```

NUTS grows a trajectory by doubling in a sampled direction and chooses a proposal by its trajectory weight. The method is a loop over leapfrog steps without recursion, as NumPyro and BlackJAX run it.

## The loop over leaves

Doubling number `k` adds a new half of `2^k` states at one end of the trajectory. `extend!` takes one leapfrog step and joins the new state with the subtrees it completes. A half ends early when a state diverges or a joined run turns.

```@eval kernels
code("src/nuts.jl"; from=r"^\s*step!\(\) = begin", to=r"^    end$", limit=11)
```

`src/nuts.jl` writes this loop, the choice of the draw and the tape once, in `nuts_trajectory`. A stopping rule adds what it keeps of a trajectory and when that turns. The state `nuts` stops as DynamicHMC does. It reads of the phase point `z` only the position, momentum, velocity, gradient, energy, log density and metric. The metric is constant during a transition. The draw of a new momentum stands beside the phase point as `refresh!`. The state `blackjax_nuts` keeps the stopping rule and the arithmetic of BlackJAX and reads the Euclidean metric. None of these names is exported. `reactive_nuts_method` composes the transition from them, and `rule` selects the stopping rule.

## Join the subtrees a state completes

The new half is a binary tree over its states in the order of integration. A subtree of `2^j` states is two neighbouring subtrees of `2^(j-1)` states, joined. One subtree waits at each height: `pending[j + 1]` is the one of `2^j` states. State number `leaf` of the half completes one subtree for each trailing one bit of `leaf`. `join_pending!` makes those joins and leaves the result to wait at the next height.

```@eval kernels
code("src/nuts.jl"; from=r"^\s*join_pending!\(leaf\) = begin", to=r"^    end$")
```

A run of states is a record: the momenta at its two ends and the sum of all its momenta. A join also needs the velocities at the ends, and the run that grows carries them. A run that waits has one of two forms, and the metric decides which when the method is built. With a dense metric a velocity is a product with a full matrix: the waiting run keeps its velocities, and no join computes one. With a diagonal or a low-rank metric the waiting run keeps its momenta only, and a join computes the two velocities. A low-rank metric is on that side although its velocity is a product too: with kept velocities a transition in compiled Julia took 0.63 to 0.68 times as long, and a call for 512 chains on a GPU 1.4 to 1.7 times as long. The tree of the one-step form is a state its callers save, so its fields are the same on every target. The tree of a segment lives inside one call, so `nuts_segment_method(; metric=:lowrank, keep_velocities=true)` builds the segment that keeps them, for a caller that runs it as compiled Julia; what goes in and comes out is the same. The text has both forms in four small functions (`span`, `kept`, `moving`, `reversed`), and a built method holds one of them. `pending` holds one record per height. The compiler stores it as one array per field with one row per height. The method can also record one row per leaf when `record_leaves=true`.

The tests keep the doubling recursion as ordinary Julia, and the compiled loop must give its draws.

```@eval kernels
files("The recursion the loop must match" => "test/nuts_reference.jl",
    "Complete method" => "src/nuts.jl"; inline=true)
```

## Test a join for a U-turn

With `rule=:dynamichmc` a run turns when its summed momentum has a negative dot product with the velocity at either end. A dot product of exactly zero is not a turn, as in DynamicHMC. With `rule=:stan` it is one, as in Stan.

```@eval kernels
code("src/nuts.jl"; from=r"^\s*turns\(u, v, rho\) = begin", to=r"^    end$")
```

A join tests the run as a whole, and each of the two runs together with the nearest state of the other. Both rules make these three tests.

```@eval kernels
code("src/nuts.jl"; from=r"^\s*join\(a, b, height\) = begin", to=r"^    end$")
```

For two single states the three tests are one and the same, on the same numbers. So the two further ones stand under `only_saves_work(height > 0)`: the author's word that they change nothing where the height is zero. Compiled Julia skips them there, which is about half of all joins. Emitted JAX, C, C++ and WebAssembly make all three tests always: written as an ordinary branch on the height, a first call on a GPU took 7 s where it takes 3 s (512 chains, 20 dimensions). `test/claims_samplers.jl` runs every sampler built from this text both ways and holds the outputs to the same bits.

The BlackJAX rule, `rule=:blackjax`, subtracts half of each endpoint momentum from the summed momentum. It checks the resulting vector against each endpoint velocity, and only for the run as a whole. A dot product of zero or less at either end is a turn.

```@eval kernels
comparison("Stop when an endpoint turns back";
    source = [
        excerpt("src/nuts.jl"; from=r"^\s*turns\(p, rho\) = begin", to=r"^    end$"),
        "Velocity equations of the metrics" => "src/nuts_kernels.jl",
        "Complete trajectory and doubling method" => "src/nuts.jl",
    ],
    julia = [
        excerpt("generated/samplers/julia/nuts.jl";
            from=r"^\s*rho = .*half_sum", to=r"^\s*turns_\d+_result = "),
        "Complete generated Julia transition" => "generated/samplers/julia/nuts.jl",
    ],
    jax = [
        excerpt("generated/samplers/jax/nuts.py";
            from=r"^\s*rho\w* = half_sum", to=r"^\s*turns_\d+_result\w* = "),
        "Complete generated JAX module" => "generated/samplers/jax/nuts.py",
    ])
```

The generated programs are those of the example below, which uses the BlackJAX rule and omits the leaf tape. They join the waiting subtrees in the loop of `join_pending!`. The Julia driver keeps the rows of `pending` in its prepared workspace. Both evaluate the joint target once per visited leaf when the starting density and gradient are supplied.

A transition returns the mean acceptance probability of its states as `acceptance_rate`. With `rule=:dynamichmc` and `rule=:stan` it is at most 1, as in DynamicHMC. With `rule=:blackjax` it is BlackJAX's quotient, which can exceed 1 by a few units in the last place.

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
