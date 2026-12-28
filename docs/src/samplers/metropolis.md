# Metropolis–Hastings

```@setup kernels
using Main.KernelPages: code, comparison, excerpt, files, results
```

A symmetric random walk proposes ``q'=q+s\xi``. The change in log density gives ``\log\alpha=\min(0,\ell(q')-\ell(q))``.

## From proposal to acceptance

Add scaled noise to the current position and evaluate the log density at the proposal. The log Hastings correction is zero for this symmetric proposal. Clamp the log ratio at zero, then compare it with the log of the uniform draw. An accepted proposal `y` is copied to the chain's point `x`, with its log density.

```@eval kernels
comparison("Evaluate and accept a random-walk proposal";
    source = [
        excerpt("src/metropolis.jl"; from=r"^@kernel random_walk", to=r"^end$"),
        excerpt("src/metropolis.jl"; from=r"^@kernel metropolis!", to=r"^end$", limit=13),
        "Complete Metropolis–Hastings method and constructor" => "src/metropolis.jl",
    ],
    julia = [
        excerpt("generated/samplers/julia/metropolis.jl";
            from=r"^\s*y_position = ", to=r"^\s*accepted = log\(uniform\)"),
        "Complete generated Julia transition" => "generated/samplers/julia/metropolis.jl",
    ],
    jax = [
        excerpt("generated/samplers/jax/metropolis.py";
            from=r"^\s*position_array = jnp.asarray\(position\)",
            to=r"^\s*accepted = _kernel_accepted\(uniform"),
        "Complete generated JAX module" => "generated/samplers/jax/metropolis.py",
    ])
```

The rule is one function for every sampler with an acceptance test. A proposal whose log density is NaN or `Inf` is refused:

```@eval kernels
code("src/acceptance.jl"; from=r"^@traceable _proposal_log_acceptance", to=r"^\s*min\(zero")
```

A chain never leaves a start whose own log density is NaN or `Inf`, so `_from_usable_start` refuses such a start with an `ArgumentError`. A start at `-Inf` is left with the first proposal whose log density is finite.

The noise and the uniform number are arguments of the method with their draw as the default. Supply both to repeat a step, or pass a stream, `rng = random_stream(key)`, and the method draws them ([Random draws](../draws.md)).

The constructor selects the random-walk equations when you omit `proposal`. For an asymmetric proposal, supply a function returning both the candidate and the log Hastings correction. An optional `in_support` guards evaluation of the candidate density, so a model can reject an out-of-domain point before calling its target.

## A two-dimensional proposal

For ``\ell(q)=-q^\mathsf{T}q/2``, start at `[0.25, -0.5]` with cached log density `-0.15625`. Supply noise `[0.5, 0.375]`, scale `1`, and uniform `0.2`.

```@eval kernels
results("metropolis", ("Quantity", "Julia and JAX"),
    "Returned position" => :position,
    "Log density there" => :logdensity,
    "Log acceptance probability" => :log_acceptance,
    "Accepted" => :accepted)
```

Since ``\log(0.2)\approx-1.6094`` lies below the log acceptance probability, the proposal passes and the candidate becomes the returned position.

From the package checkout, run the Julia script with `julia --project=. examples/samplers/metropolis.jl`. The JAX script imports the tracked module from `generated/samplers/jax`.

```@eval kernels
files("Julia example" => "examples/samplers/metropolis.jl", "JAX example" => "examples/samplers/metropolis.py")
```
