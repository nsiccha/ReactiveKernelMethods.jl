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

```@eval kernels
files("Complete adaptation rules" => "src/adaptation.jl", "Complete halo recorder and WarmupHMC chain" => "src/warmuphmc.jl")
```

## Moving the halo to a new centring

When a chain of `warmuphmc_method` changes its centring controls, the halo rows it has kept go into the new frame. A row's position goes through the frame's two maps. Its gradient is the gradient of one number, formed from the stored gradient and the same two maps:

```@eval kernels
code("src/centering.jl"; from=r"^function _centering_transport", to=r"^end$", limit=20)
```

ReactiveKernels differentiates that number: natively with the backend named as `ad_backend`, such as `AutoEnzyme()` after `using Enzyme`, and with `jax.value_and_grad` in the emitted JAX. The target is evaluated once for a change, at the chain's current point.

## Running a round

Julia runs a complete warm-up with `run!(states, method)`: rounds of every chain until the quorum is met. The emitted JAX modules expose `run` for a single chain's round and `run_quorum` for a batch.
