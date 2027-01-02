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

A run records its two endpoint momenta and the sum of all its momenta. With a dense metric a run waiting for a join also keeps both endpoint velocities, saving a matrix product. A diagonal run computes them as needed. In low-rank NUTS the momentum itself gives the velocity for the turn. The optional `keep_velocities=true` on a segment under DynamicHMC or Stan keeps another copy of those vectors. A one-step tree omits them.

### Low-rank momentum

Give a segment, a step-size search or a single leaf a positive diagonal `D = inverse_mass`, orthonormal active columns `U = metric_directions` and positive variances `S = metric_variances`. The factor of the inverse mass and the momentum stored by the tree are

```math
C = D^{1/2} (I + U (S^{1/2} - I) U^T), \qquad M^{-1} = CC^T, \qquad w = C^T p.
```

The standard normal draw is already `w`. Its kinetic energy is `dot(w,w)/2`. A kick adds `ε/2 * C' * gradient` to `w` and a drift adds `ε * C * w` to the position. Each product costs O(dk). A turn uses the dot product of an endpoint `w` with the sum of the run's momenta in those coordinates, with the endpoint correction below for BlackJAX. At a leaf an observer reads `w` as `z.momentum`, the physical velocity `Cw` as `z.velocity` and the original gradient as `z.gradient`.

Check that each entry of the active columns' `U' * U` is within 0.01 of the identity. Apply QR to independent active columns only. Pad unused columns with zeros and variance 1. The Julia prototypes and the dedicated C++ segment and search check the columns in the chain's arithmetic. Check replacements yourself for native calls, bound kernels, JAX and generic C++. A singular factor prevents exploration even if every step is accepted. With `D = I`, one column `U = [1,1]` and `S = [1/4]`, every drift keeps `q₁ + q₂` fixed. Extreme scales can also lose a direction through rounding.

The 0.01 check catches some mistakes. A basis that passes can still give a singular factor even in exact arithmetic. For example, take `D = I`, one column `u = [1, 1/16]` and `S = [1/257²]`. The squared length `257/256` passes, yet `C = I − (256/257)uuᵀ` sends u to zero. Use orthonormal columns even when the check passes.

Start a low-rank tree with `nuts_advance_state(q, L; rule, metric=:lowrank)`. It carries `standard_momentum=true`. Finish a saved transition from an older version there, or start a fresh tree from the last completed draw. Keep the factor fixed during a transition. A split segment continues exactly on the same backend. With no active columns, comparison with a diagonal segment is to rounding because the scaling moved.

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

When joining two single states the three tests use the same numbers. The last two sit under `only_saves_work(height > 0)` because they cannot change the result at height zero. Compiled Julia and the C, C++ and WebAssembly exports from `resolved_kernel` skip those tests at about half of all joins. Emitted JAX runs all three tests. An ordinary branch on the height made the first GPU call slower at 20 dimensions, with no slowdown observed at 100. `test/claims_samplers.jl` runs every sampler built from this text both ways and holds the outputs to the same bits.

The BlackJAX rule, `rule=:blackjax`, subtracts half of each endpoint momentum from the summed momentum. It checks the resulting vector against each endpoint velocity, and only for the run as a whole. A dot product of zero or less at either end is a turn.

The rule departs from BlackJAX in one place, a log density of `+Inf`. BlackJAX gives such a state all the weight, and a chain that draws it never moves again. Here it has no weight under any rule, and the trajectory ends there as a divergence. This is how DynamicHMC reads every log density that is not finite. For a target that never returns `+Inf` the draws are BlackJAX's.

A chain can also stand at a state whose log density is `+Inf` or NaN, where its caller started it or moved it. That state counts as one at `-Inf` does: the first state with a finite log density takes the draw. If the gradient there is not finite either, no trajectory leads away. Each transition then returns the same state and reports a divergence.

A chain leaves such a start only if the first step of some transition ends at a finite log density. A warm-up gives it few tries. Each failed transition has the acceptance rate 0, and the step-size rule answers with a much shorter step: from a step of 0.4 the next ones are 0.93, 0.09 and 0.007. A chain that is still there after about three transitions then stays. So start every chain where the log density is finite.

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

## A model kernel and its data

For a linear regression with standard normal priors and unit observation variance, the log density is minus half the sum of the squared residuals and squared coefficients, up to a constant. The kernel returns this one number. The second input holds the design matrix and observations.

```julia
using ReactiveKernelMethods
using ReactiveKernels: @kernel
using DifferentiationInterface: AutoEnzyme
import Enzyme
```

```@eval kernels
code("test/density_targets.jl"; from=r"^const Observed =", to=r"^end$", limit=8)
```

Give the kernel to the method and the observations to the state. ReactiveKernels differentiates in the first input, holding the data fixed. The same method can start a second chain with another number of observations.

```julia
method = reactive_nuts_method(; logdensity=declared, ad_backend=AutoEnzyme())
data = (; x=[1.0 0.1; 1.0 0.3; 1.0 0.8], y=[0.1, 0.2, 0.6])
state = reactive_nuts_state(method; key=UInt64(11), position=zeros(2), control=data,
    step_size=0.25, inverse_mass=ones(2), max_depth=3)
run!(state, method)
read!(state, :position), read!(state, :gradient)
```

The method's `logdensity` is the kernel. A state's `logdensity` is the cached number at its position, supplied together with the gradient or evaluated by the method. For a kernel of the position alone, give the state `control=()`.

`nuts_segment_method`, `nuts_step_size_search_method` and `nuts_advance_method` take the same two target keywords. Pass `control=data` to their prototype builders. For a portable leaf, pass the built method to `nuts_advance_kernel(method; logdensity=value, gradient, ...)`. The keyword there is the cached number.

After `using ReactiveKernelsJAX`, `jax_nuts_source(method)` emits the model with the transition. It reads the declared type of the data because it has no example of them. In Python call `step = bind_nuts(module, max_depth=3)` and pass the observations as `control` to `step`. The module differentiates with `jax.value_and_grad`. With a black box, supply the function to `bind_nuts` as `logdensity` or `value_and_gradient`.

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

## Draws from a chain's stream

With `randomness=nuts_randomness(:stream)` the method draws its random numbers itself, with the draws of [Random draws](../draws.md). Its caller gives the key of the chain, which is one integer, and the number of the transition:

```julia
method = reactive_nuts_method(; value_and_gradient, randomness=nuts_randomness(:stream))
state = reactive_nuts_state(method; chain_key=17, position, control, step_size, inverse_mass)
run!(state, method)   # transition 1
run!(state, method)   # transition 2: the state counts
```

One integer belongs to one chain. The chain's transitions count from 1, and its step-size search has the number 0. A number below 1 is refused, by compiled code too: under 0 a transition would repeat the momentum of the search. Only a JAX module written with `runtime_checks = :debug_check` takes one, unless you collect its checks with `checkify`. A chain is therefore the same whether it is made transition by transition, in one segment or in several, or one leapfrog step at a time:

| Method | It takes, in place of supplied numbers | It returns, to continue from |
| :-- | :-- | :-- |
| one transition, `reactive_nuts_method` | `chain_key`, `transition` | `transition`, one higher |
| a segment, `nuts_segment_method` | `chain_key`, `first_transition` | `first_transition`, higher by `n_transitions` |
| one leapfrog step, `nuts_advance_kernel` | `chain_key`, `transition` | `transition`, one higher when the tree is done |
| the step-size search, `nuts_step_size_search_method` | `chain_key` | the step size; it draws the same momentum for the same key |

What else draws under the same integer repeats the chain's keys, and no check can see it:

- Give every chain of a batch its own integer. Neighbours such as 17 and 18 will do.
- A warm-up with `warmuphmc_randomness(:stream)` counts its transitions from 1 too. One whose step size nothing adapts, with a `stepsize_adaptation_limit` of 0 or 1, searches again after each restart, and each such search takes a number among those of the transitions. A segment that goes on from `warmuphmc_method` under the same integer starts behind them all, at `first_transition = read!(state, :transitions) + read!(state, :restarts) + 1`. At a limit of 2 or more this leaves one number unused for each restart, which costs nothing.
- `random_stream(17, t, 0)`, the stream of transition `t` of an HMC chain, has the key of transition `t` of the NUTS chain 17. Give the HMC chain another integer.

A draw is named by the transition, by its purpose and by its place, so a draw that is not needed moves no other:

| Purpose | Draw | Place, counted from 0 |
| :-- | :-- | :-- |
| 0 | the standard normal numbers of the momentum | the coordinate |
| 1 | the direction of a doubling | the doubling |
| 2 | whether a new state becomes the proposal of its half, a stream for each doubling | the state's number in the half |
| 3 | whether the proposal of the half becomes that of the trajectory, a stream for each doubling | always 0 |

The numbers are those of the same transition in a [warm-up](warmup.md) with `warmuphmc_randomness(:stream)`, where the kernels are printed. They differ from those of the default mode. Each draw has one definition for the interpreter, compiled Julia, JAX and C++, so one key gives the same chain on each, up to the rounding of each target's arithmetic.

In Python with JAX's 64-bit mode on, `bind_nuts` gives a step that takes the two integers. Giving the first transition number as an array avoids a second compilation when a Python integer becomes an array.

```python
step = jax.jit(bind_nuts(module, logdensity=logdensity, max_depth=10))
draw = step(17, jnp.asarray(1, dtype=jnp.int64), position, value, gradient, step_size, inverse_mass)
draw = step(17, draw["transition"], draw["position"], draw["logdensity"], draw["gradient"], step_size, inverse_mass)
```

On a graphics card, pass XLA's options for recorded loops to the `jax.jit` of a step for two chains or more. Without them the host tests each loop of the transition on every pass. On one card, with a cheap target, a transition took 0.5 to 0.7 of the time with them, and the results were the same bits. Compile a step for one chain without them: an old note says that they can corrupt a result there, which we have neither seen nor ruled out.

```python
recorded = {
    "xla_gpu_enable_command_buffer": "FUSION,CUBLAS,CUBLASLT,CUSTOM_CALL,CUDNN,WHILE,CONDITIONAL",
    "xla_gpu_graph_min_graph_size": 1,
}
step = bind_nuts(module, logdensity=logdensity, max_depth=10)
chains = jax.jit(jax.vmap(step, in_axes=(0, 0, 0, 0, 0, None, None)), compiler_options=recorded)
```

With 64-bit mode off, a `Float32` step takes one typed Threefry key. For a seed from 0 through `2**31 - 1`, `jax.random.key(seed, impl="threefry2x32")` starts the same chain as the integer in Julia. A key you have already split or folded starts its own chain.

```python
key = jax.random.key(17, impl="threefry2x32")
draw = step(key, jnp.int32(1), position, value, gradient, step_size, inverse_mass)
```

For any 64-bit seed, keep both words with `jax.random.wrap_key_data(jnp.array([high, low], dtype=jnp.uint32), impl="threefry2x32")`, high word first. The step refuses a raw pair of words, a batch of keys, a key from another generator and, in this mode, an integer key.

The last transition in 32 bits is 2,147,483,646. It returns 2,147,483,647, and another step would overflow, so the program refuses it. A segment must leave room for its next number too. Check a wider integer before giving it to `jax.jit`, which can discard high bits before the step sees it.

## The complete examples

From the package checkout, run the Julia script with `julia --project=. examples/samplers/nuts.jl`. The JAX script imports the tracked module from `generated/samplers/jax` and its support modules from `python`.

```@eval kernels
files("Julia example" => "examples/samplers/nuts.jl", "JAX example" => "examples/samplers/nuts.py")
```
