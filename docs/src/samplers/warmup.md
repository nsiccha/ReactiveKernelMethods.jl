# Warm-up schedules

```@setup kernels
using Main.KernelPages: code, comparison, excerpt, files, results
```

The rules that adapt a step size and a metric during warm-up are each written once, and a warm-up holds them by name.

## Adaptation rules

A rule is a state with its own updates. Dual averaging moves the logarithm of the step size towards a target acceptance rate:

```@eval kernels
code("src/adaptation.jl"; from=r"^@kernel dual_averaging", to=r"^end$", limit=40)
```

It has two updates because the shipped warm-ups differ in their arithmetic. `fit!` is the update as DynamicHMC and WarmupHMC run it: the restart is iteration one, so the first update is iteration two (in Stan it is iteration one), and the average takes the step the update proposes, as in Stan. `fit_used!` is BlackJAX's: its first update is iteration one, and its average takes the step the transition used.

Each update calls a function over the record of the state. The arithmetic stands once, in `src/dual_averaging.jl`: plain Julia without a macro of this package, which a package can take as it is. This is `fit!`'s:

```@eval kernels
code("src/dual_averaging.jl"; from=r"^function dual_averaging_update\(", to=r"^end$", limit=8)
```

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

## Running a round

Julia runs a complete warm-up with `run!(states, method)`: rounds of every chain until the quorum is met. The emitted JAX modules expose `run` for a single chain's round and `run_quorum` for a batch.

## A target that is a kernel

`value_and_gradient` of either warm-up is a function that each form calls from outside, as a `BlackBoxKernel`, or a kernel of the position and the centring controls, as the NUTS methods take one:

```julia
value_and_gradient = PureKernel(target; have=(:position, :control), want=(:logdensity, :gradient))
method = warmuphmc_method(; value_and_gradient, prototype)
```

Every form then has the target inside: `prepare_julia` takes no `gradient`, `resolved_kernel` no `bindings`, and an emitted JAX module says `TARGET_BINDING = None`, because it has no target to bind. The kernel's inputs are vectors of the prototype's element type. The builder declares that where the kernel does not, and refuses a kernel whose declared types do not hold them. A kernel that names its results, as `want=(; logdensity=:lp, gradient=:slope)`, gives them in the order it names them. What `@kernel` defines can be given without a `PureKernel`: it has the inputs of its text, and the results of its `return` by their place, names or expressions.

The second input holds the chain's centring controls, so a kernel has no input for a model's data. Data written into its text are compiled with it, and another dataset needs another method. A black box has no such limit: an exported bundle binds the model with the data of each fit. So `rkm_bundle` refuses a method whose target is a kernel, also one that an earlier version exported.

## The random draws

A round draws a key for each transition, the momentum, the direction of each doubling, the choices of the tree and, in `warmuphmc_method`, the leaves that the halo records. `warmuphmc_randomness` gives both warm-ups these draws.

With `warmuphmc_randomness(:stream)` each draw is an equation over ReactiveKernels' counter-based draws, named by its transition, its purpose and its position under the chain's key, as in [Random draws](../draws.md):

```@eval kernels
code("src/nuts_random.jl"; from=r"^@kernel _stream_momentum", to=r"^end$", until=3, limit=24)
```

The dense warm-up's factor of its metric is then an equation too, and the target is the only function of the host that a round calls. The chain's key is an `Int64` on every target: build the prototype with `key=0` and give each chain its own key.

```julia
prototype = warmuphmc_prototype(Float64, d; key=0)
method = warmuphmc_method(; value_and_gradient, prototype, randomness=warmuphmc_randomness(:stream))
state = warmuphmc_state(method, prototype; key=17, position, inverse_mass)
```

A draw has one definition for the interpreter, compiled Julia and an emitted JAX module, so one key gives the same chain on each, up to the rounding of each target's arithmetic. For `Float64` the directions and the uniform numbers have the same bits on every target, and the normal numbers agree to the last places. For `Float32` a chain in Julia takes the 64-bit normal numbers rounded. Its choices of a leaf and of a doubling compare the 64-bit uniform number. The halo's choice of a leaf compares that number rounded to the nearest `Float32`, so the halo also takes a leaf whose number lies up to half a `Float32` step above the threshold. A 32-bit JAX module draws the uniform numbers cut to `Float32`, which decides a leaf and a doubling as Julia does. Its halo also takes a leaf whose number lies up to a whole step above the threshold. So the two can record another leaf where the number lies in the upper half of that step, at most once in 2^25 leaves.

In Python, `rkm_warmuphmc.warmuphmc_state(module, spec, key=17, ...)` builds the chain's state from the integer. It needs JAX's 64-bit mode. It takes the integer by its low 64 bits, as `warmuphmc_state` does in Julia, and refuses a JAX key in words of its own, as it refuses an integer for a method of the default mode.

**In this version a `Float32` warm-up of this mode does not run as a JAX module from the state that the builder gives.** `test/warmup_draws.jl` tries it, and JAX refuses the module: "TypeError: cond branches must have equal output types but they differ". The builder gives the keys that a round computes as `int64`, and a round of a `Float32` module computes them as typed JAX keys. The test counts the form as broken. With those keys written into the state as typed JAX keys, the module agrees with the interpreter after 3 rounds. The builder does not make them.

`fixed_dense_method` takes two keys for a chain: `key` for its warm-up and `sampling_key` for its draws. Transition `t` of either part draws under `random_fold(root, t)` of its root, with `t` counted from 1. The same integer for both would give the draws the random numbers of the warm-up, and `key + 100` would give them the numbers of another chain's warm-up. Take the key with 0 folded in, under which no transition of the warm-up draws:

```julia
using ReactiveKernels: random_fold
prototype = fixed_dense_prototype(Float64, d; key=0)
method = fixed_dense_method(; value_and_gradient, prototype, randomness=warmuphmc_randomness(:stream))
state = fixed_dense_state(method, prototype; key=17, sampling_key=random_fold(17, 0), position, step_size, inverse_mass)
```

Python's builder takes the two keys as `fixed_dense_state` does and refuses a dense chain from one, in this mode and in the default mode. `rkm_warmuphmc.stream_fold(key, data)` is `random_fold` in Python. The builder also takes the target's value and gradient at the start, and refuses a dense chain without them:

```python
from rkm_warmuphmc import stream_fold, warmuphmc_state
logdensity, gradient = value_and_gradient(position, control)
state = warmuphmc_state(module, spec, key=17, sampling_key=stream_fold(17, 0), position=position, inverse_mass=inverse_mass,
    logdensity=logdensity, gradient=gradient, dtype=jnp.float64)
```

`value_and_gradient` is the function that the module was bound with. A dense chain's first transition takes the target's value and gradient at the start from the state, and the builder does not hold the target. A chain of `warmuphmc_method` evaluates the target before its first transition, so the builder takes neither for it.

In the default mode the keys are JAX keys, and transition `t` draws under `jax.random.fold_in(root, t)`. The second key is then `sampling_key=jax.random.fold_in(key, 0)`.

The builder leaves the step size at the prototype's. Write another one into the state with the module's writer of `step_size`.

The dense warm-up's factor costs more as an equation than as the default mode's function in a JAX batch. Under `jax.vmap` a batch computes both sides of a condition, so it factors every chain's metric at every evaluation. A chain needs a new factor seven times in a fit with 1,000 warm-up transitions: at its first evaluation, after each of its five slow windows and after the freeze. The default mode's Python function tests the batch once and factors only when a metric changed. With four chains on a CPU and a Gaussian target, an evaluation of the batch took 1.15 times the default mode's at dimension 20 and 3.9 times at dimension 100. One chain alone took about the default mode's time.

In compiled Julia a round of either warm-up takes the default mode's time: 0.87 to 1.06 times it at dimensions 3 and 100, measured on a busy machine.

Neither round has a C++ source in this mode with ReactiveKernels 0.2.267, and each stops at one call that has no C++ translation there. `warmuphmc_method` takes the lowest and the highest draw of each block of a chain with a minimum and a maximum over one dimension of a matrix. `fixed_dense_method` builds an identity matrix for its factor, which ReactiveKernels translates from 0.2.268. The round of `warmuphmc_method` builds as one kernel (`generated/sampler_forms.md`).

The default, `:native`, draws with Julia functions of the package and their Python counterparts, and `:replay` reads supplied variates. Their numbers are unchanged, and they are not the numbers of `:stream`.
