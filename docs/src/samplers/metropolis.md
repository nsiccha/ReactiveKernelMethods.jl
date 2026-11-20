# Metropolis–Hastings

```@setup kernels
using Main.KernelPages: comparison, excerpt, files, results
```

A symmetric random walk proposes ``q'=q+s\xi``. The change in log density gives ``\log\alpha=\min(0,\ell(q')-\ell(q))``.

## From proposal to acceptance

Add scaled noise to the current position and evaluate the log density at the candidate. The log Hastings correction is zero for this symmetric proposal. Clamp the log ratio at zero, then compare it with the log of the uniform draw. A successful proposal publishes its position and cached log density together.

```@eval kernels
comparison("Evaluate and accept a random-walk proposal";
    source = [
        excerpt("src/metropolis.jl"; from=r"^\s*candidate = position", to=r"^\s*log_hastings = zero"),
        excerpt("src/metropolis.jl"; from=r"^\s*proposed_logdensity = density"),
        excerpt("src/metropolis.jl"; from=r"^\s*if supported$", to=r"^\s*accepted = log\(uniform\)"),
        "Complete Metropolis–Hastings method and constructor" => "src/metropolis.jl",
    ],
    julia = [
        excerpt("generated/samplers/julia/metropolis.jl";
            from=r"^\s*candidate = ", to=r"^\s*accepted = log\(uniform\)"),
        "Complete generated Julia transition" => "generated/samplers/julia/metropolis.jl",
    ],
    jax = [
        excerpt("generated/samplers/jax/metropolis.py";
            from=r"^\s*position_array = jnp.asarray\(position\)",
            to=r"^\s*accepted\w* = .*jnp.log\(uniform\)"),
        "Complete generated JAX module" => "generated/samplers/jax/metropolis.py",
    ])
```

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
