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

A walk that is given no observer calls nothing, because its input says `observe! = nothing`. Without that default the update is required. Write `observe! = see!` with spaces: Julia reads `observe!=see!` as a comparison.

The holder also reads what the rule keeps. A field is `path.n`. A record that an update of the rule has made, as in `right = (; x, v)`, is `path.right.x` in the holder after that update, and a transition returns it as the named tuple `path_right`. A record of names such as `point` is only a way to read: a transition returns the quantities it names.

## Moving the halo to a new centring

When a chain of `warmuphmc_method` changes its centring controls, the halo rows it has kept go into the new frame. A row's position goes through the frame's two maps. Its gradient is the gradient of one number, formed from the stored gradient and the same two maps:

```@eval kernels
code("src/centering.jl"; from=r"^function _centering_transport", to=r"^end$", limit=20)
```

ReactiveKernels differentiates that number: natively with the backend named as `ad_backend`, such as `AutoEnzyme()` after `using Enzyme`, and with `jax.value_and_grad` in the emitted JAX. The target is evaluated once for a change, at the chain's current point.

## Running a round

Julia runs a complete warm-up with `run!(states, method)`: rounds of every chain until the quorum is met. The emitted JAX modules expose `run` for a single chain's round and `run_quorum` for a batch.
