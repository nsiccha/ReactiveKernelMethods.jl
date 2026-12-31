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

Both updates start from zero completed updates (`m = 0`). The first fit sets `m = 1` and gives one log step the full weight. In `warmuphmc_method`, `fit!` averages the proposed step. In `fixed_dense_method`, `fit_used!` averages the step just used. For example, start at 0.001 and let the first acceptance equal the target. The proposal is 0.01. The two averages then give 0.01 and 0.001 respectively.

Before the first fit, keep the actual step. For a record `state`, call `dual_averaging_averaged_step_size(state, step_size)` with the current step, including any halving. The restart's `log_step_bar = 0` represents an empty history. A held rule's log fields alone cannot reproduce a change made by the caller.

This changes the meaning of `m` and `da_m` in saved RKM states. Start a fresh history when moving from the old convention. Changing just the count cannot recover a running average made with different weights. The new proposal can change the second transition and later seeded draws and restarts.

Each update calls a plain Julia function in `src/dual_averaging.jl`. The proposed-step update uses this function.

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

## A diagonal scale from a window

The sums give each coordinate's spread, `sd`, once their holder tells them how many values they hold. The scale rule of a diagonal metric is held on two spreads, those of the positions and of the gradients of a window: `sqrt(sd(position) / sd(gradient))`, coordinate by coordinate.

```@eval kernels
code("src/adaptation.jl"; from=r"^@kernel diagonal_scale", to=r"^end$", limit=8)
```

A window does not always determine a scale: it may hold fewer than two points, a coordinate may not have moved, or its gradients may all be equal. Such a coordinate is skipped. It keeps its previous scale, and `skipped` says so, so the rule gives no zero and no NaN and raises nothing. An author holds the rule like any other:

```julia
using ReactiveKernelMethods: @kernel, shifted_sums, diagonal_scale

@kernel scale_window(n, scales, position, gradient) = begin
    q = shifted_sums(; count=n)
    g = shifted_sums(; count=n)
    fit = diagonal_scale(q.sd, g.sd, scales)

    see!() = begin                       # one point of the window
        if n == 0
            start!(q, position)
            start!(g, gradient)
        end
        add!(q, position)
        add!(g, gradient)
        n += 1
    end
    refit!() = begin                     # the end of the window
        skipped = fit.skipped
        scales = fit.scale
        empty!(q)
        empty!(g)
        n = 0
        return skipped
    end
end
```

The spreads are in the frame in which the values were added, so a window of `L \ position` and `L' * gradient` gives the scales in that frame. `position_scale(q.sd, scales)` is the same rule from positions alone, with `sd(position)` as the scale. `warmuphmc_method` uses the rule in its restart test and in its refit, where WarmupHMC's own cases for a constant gradient, a one-sided window and positions at rest come on top of it.

```@eval kernels
files("Complete adaptation rules" => "src/adaptation.jl", "Complete halo recorder and WarmupHMC chain" => "src/warmuphmc.jl")
```

## A rule that calls its holder

A rule can leave one step to the state that holds it. An input whose name ends in `!` is an update, and the holder gives it where it holds the rule. A walk that offers every point it reaches to an observer:

```julia
@kernel walk(x, n; step, observe! = nothing) = begin
    point = (; position = x, index = n)
    advance!() = begin
        x += step
        n += 1
        observe!(point)
    end
end
```

The record `point` puts the walk's quantities under one name. Nothing is copied. A holder gives the walk one of its own updates, which reads the fields it needs and writes the holder's own fields:

```julia
@kernel watched(x, n, total; step, limit) = begin
    path = walk(x, n; step, observe! = see!)
    see!(point) = begin
        if point.position > limit
            total += point.position
        end
    end
    run!() = begin
        advance!(path)
    end
end
```

A walk that is given no observer calls nothing, because its input says `observe! = nothing`. Without that default the update is required. A holder gives none by leaving the input out: `observe! = nothing` belongs to the walk's own inputs, and where the walk is held it is refused with these words. Write `observe! = see!` with spaces: Julia reads `observe!=see!` as a comparison.

This is for a state that an author's own state holds. NUTS and the warm-ups of the package call an observer another way: a builder adds states to the method, and they listen at its points, `observe_initial!`, `observe_leaf!` and, on a chain, `observe_chain_start!` ([Adding code to a sampler](../extending.md)).

The holder also reads what the rule keeps. A field is `path.n`. A record that an update of the rule has made, as in `right = (; x, v)`, is `path.right.x` in the holder after that update, and a transition returns it as the named tuple `path_right`. A record of names such as `point` is only a way to read: a transition returns the quantities it names.

## Moving the halo to a new centring

When a chain of `warmuphmc_method` changes its centring controls, the halo rows it has kept go into the new frame. A row's position goes through the frame's two maps. Its gradient is the gradient of one number, formed from the stored gradient and the same two maps:

```@eval kernels
code("src/centering.jl"; from=r"^function _centering_transport", to=r"^end$", limit=20)
```

ReactiveKernels differentiates that number with the backend named as `ad_backend` in Julia, such as `AutoEnzyme()` after `using DifferentiationInterface, Enzyme`, and with `jax.value_and_grad` in the emitted JAX.

The step between rounds evaluates the target once, at the chain's current point in the proposed frame, to check that point. If the change is accepted, the chain carries this log density and gradient into the next round. If it is rejected, the chain keeps those it had. This holds for `advance!` and `advance_streaming!`, for a compiled Julia step and for `between` in an emitted JAX module.

A module emitted before 0.1.99 evaluates the target a second time when a change is accepted. Emit it again to save that call. Through 0.1.96 the warm-up also evaluated the target at every moved halo row.

In JAX the chains of a batch take this step together. `round_quorum` and `run_quorum` run it only after a round in which at least one chain asks for it. If one does, `jax.vmap` computes the step for every chain, and the chains that did not ask keep their values.

## Running a round

Julia runs a complete warm-up with `run!(states, method)`: rounds of every chain until the quorum is met. The emitted JAX modules expose `run` for a single chain's round and `run_quorum` for a batch.

## A target that is a kernel

`value_and_gradient` of either warm-up is a function that each form calls from outside, as a `BlackBoxKernel`, or a kernel of the position and the centring controls, as the NUTS methods take one:

```julia
value_and_gradient = PureKernel(target; have=(:position, :control), want=(:logdensity, :gradient))
method = warmuphmc_method(; value_and_gradient, prototype)
```

Every form then has the target inside: `prepare_julia` takes no `gradient`, `resolved_kernel` no `bindings`, and an emitted JAX module says `TARGET_BINDING = None`, because it has no target to bind. Its `bind` raises a `TypeError` for `value_and_gradient=`, as the `bind` of every module does for a name that the module does not take. A module says the names that its `bind` takes in `BINDINGS`, a sorted tuple of strings; here `"value_and_gradient"` is not among them. The kernel's inputs are vectors of the prototype's element type. The builder declares that where the kernel does not, and refuses a kernel whose declared types do not hold them. A kernel that names its results, as `want=(; logdensity=:lp, gradient=:slope)`, gives them in the order it names them. What `@kernel` defines can be given without a `PureKernel`: it has the inputs of its text, and the results of its `return` by their place: names, expressions, or one tuple of the two. A kernel that returns one number is refused where the build knows it, because its gradient is missing.

Data written into a kernel's text are compiled with it, and another dataset needs another method. The next section gives a target its data apart from the method.

`rkm_bundle` refuses a method whose target is a kernel, also one that an earlier version exported: a bundle binds its own model, with the data of each fit.

## A model's log density and its data

Either warm-up also takes the model as it is, a log density in the model's own coordinates, and nobody writes a gradient:

```julia
using ReactiveKernels: @kernel
using DifferentiationInterface: AutoEnzyme
import Enzyme

@kernel regression(parameters, observed) = begin
    centre = sum(observed.y) / length(observed.y)
    residual = observed.y .- centre .- observed.x * parameters
    log_posterior = -(sum(abs2, residual) + sum(abs2, parameters)) / 2
    return log_posterior
end

prototype = warmuphmc_prototype(Float64, 3; data=(; x, y))
method = warmuphmc_method(; logdensity=regression, ad_backend=AutoEnzyme(), prototype)
```

`logdensity` is a kernel of the position, or of the position and the data, with one result. Its names are its own. With centring cells the method adds the frame: the chain's density is the model's at the mapped position plus the log Jacobian of the map. ReactiveKernels differentiates the whole, with `ad_backend` in Julia and with `jax.value_and_grad` in emitted JAX, and every form of the method has the target inside.

The prototype's `data` are an example. They are an input of the method and no part of what a chain carries, so one method serves every dataset of the model, also of another length:

- A chain's state holds the data of the prototype that it is made from, as they are: `warmuphmc_state(method, merge(prototype, (; data)); key, position, inverse_mass)`. The chains of a quorum have one dataset.
- A compiled round takes them as declared data, behind what the chain carries. One preparation runs datasets of any length. `state` is a chain's state, whose values are the examples of what the round carries:

```julia
carried = warmuphmc_carried(method)
program = resolve_method(method.method; valid=(carried..., method.data...), outputs=carried)
examples = NamedTuple{carried}(map(name -> read!(state, name), carried))
workspace = prepare_julia(program, merge(method.prototypes, examples); data=method.data)
```

- Another dataset has the names, the types and the numbers of axes of the example. Data of another kind are refused by the name of their entry, as in "`data.counts` holds Float64 values, and Int64 values in the data that the method was built with": in Julia where a chain's state is made and where a compiled round is called, in Python by `prepare_data`. Integers where the example has floating-point numbers are data of another kind, too, and the refusal says what converts them. Python takes a dictionary in any order, and numbers of another width that the module holds: 32 bits for each number unless JAX's 64-bit mode is on, and for a floating-point number in a module of `float_type=Float32`.
- After `using ReactiveKernelsJAX`, the module of `jax_source(method, carried)` takes them once. `prepare_data` computes on the host what depends on the data alone, such as `centre` above, and `bind` returns the module for them:

```python
fit = module.bind(data=module.prepare_data({"x": x, "y": y}))
states = fit.run_quorum(states, min_completed, thresholds)
```

A function of a module that was not given its data raises. To have one compiled function for many datasets of a size, bind inside of it and pass the prepared data as its argument.

Where the prototype has `data`, a `value_and_gradient` is called with them too, as `value_and_gradient(position, control, data)`, whether it is a black box or a kernel.

`fixed_dense_method` takes `logdensity`, `ad_backend` and a prototype with `data` in the same way, and `fixed_dense_state` gives a chain the data of its prototype. It has no centring cells, so a chain moves in the model's own coordinates:

```julia
prototype = fixed_dense_prototype(Float64, 3; data=(; x, y))
method = fixed_dense_method(; logdensity=regression, ad_backend=AutoEnzyme(), prototype)
```

With `fixed_dense_method(; value_and_gradient, prototype)`, leave out `ad_backend`. Only `warmuphmc_method` can use it beside a supplied gradient to differentiate a centring frame.

The same model kernel works for [fixed-metric NUTS](nuts.md#A-model-kernel-and-its-data) and [fixed-length HMC](hmc.md#Letting-the-method-take-the-gradient). Those methods take the data through `control`. A warm-up reserves `control` for centring and takes the model's data through its prototype.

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

For a `Float32` warm-up of this mode the builder gives the keys that a round computes as typed JAX keys, of the same bits, and the chain's own key as the integer. A round of a `Float32` module computes its keys as typed JAX keys, and both branches of a round have to give the same type. `test/warmup_draws.jl` runs such a module from the builder's state for 3 rounds and holds it to the interpreter's state. In 0.1.96 the builder gave those keys as `int64`, and JAX refused the module.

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

From 0.1.101, a JAX batch of `fixed_dense_method` chains in `:stream` mode skips the factorization when every chain can reuse its factor. If any chain needs a new factor, the batch computes the factors together. Only chains whose metrics changed take a new factor. This is also how the default mode handles a batch. Regenerate modules exported with earlier versions to get this change.

Through 0.1.100, `jax.vmap` evaluated both branches of the stream mode's conditional, so the batch factored every metric at every evaluation. With the default schedule for 1,000 warm-up transitions, a chain needs a factor just seven times, at the first evaluation, after each of five slow windows and after the freeze. In the earlier four-chain CPU measurement, the extra work cost more at dimension 100 than at 20. A single chain took about the same time in both modes.

In compiled Julia a round of either warm-up takes about the default mode's time.

To generate C++ for a round in `:stream` mode, bind the target as a kernel. From 0.1.99, add ReactiveKernelsCpp to your project and run `using ReactiveKernelsCpp` before calling `cpp_source`. Choose an entry name such as `name=:warmup_round` because the C math library already declares `round`.

With ReactiveKernelMethods 0.1.98 and ReactiveKernels 0.2.417, we generated C++ for one round each of `warmuphmc_method` and `fixed_dense_method` for a three-dimensional chain. We renamed the entry to `warmup_round` and compiled both sources as C++17 with Clang 21 and Eigen's headers. We did not run the compiled rounds or compare their results with Julia's.

The sampler table (`generated/sampler_forms.md`) covers only `warmuphmc_method` of the two warm-ups. It records C++ source generation and construction of a single kernel.

The default, `:native`, draws with Julia functions of the package and their Python counterparts, and `:replay` reads supplied variates. Their numbers are unchanged, and they are not the numbers of `:stream`.
