# Euclidean Hamiltonian Monte Carlo

```@setup kernels
using Main.KernelPages: comparison, excerpt, code, files, results
```

For mass ``M`` and log density ``\ell(q)``, the Hamiltonian is ``H(q,p)=-\ell(q)+p^\mathsf{T}M^{-1}p/2``.

## One leapfrog step

Use the gradient at the starting position for a half momentum kick. The updated momentum sets the velocity for the position drift. Evaluating the target at that new position provides the gradient for the final half kick.

```@eval kernels
comparison("A complete Euclidean leapfrog step";
    source = [
        excerpt("src/leapfrog.jl"; from=r"^@kernel _euclidean_phasepoint", to=r"^end$"),
        excerpt("src/leapfrog.jl"; from=r"^@kernel _leapfrog!", to=r"^end$"),
        "Complete shared phase point and leapfrog" => "src/leapfrog.jl",
    ],
    julia = [
        excerpt("generated/samplers/julia/hmc.jl";
            from=r"^\s*momentum = .*step_size.*gradient",
            to=r"^\s*momentum = .*step_size.*gradient", until=1),
        "Complete generated Julia transition" => "generated/samplers/julia/hmc.jl",
    ],
    jax = [
        excerpt("generated/samplers/jax/hmc.py";
            from=r"^\s*gradient_array = jnp.asarray\(gradient\)",
            to=r"^\s*momentum\w* = .*step_size.*gradient", until=1),
        "Complete generated JAX module" => "generated/samplers/jax/hmc.py",
    ])
```

## The Metropolis decision

The transition saves the initial phase point, applies the shared leapfrog method a fixed number of times, and compares the two energies. `copy!!` transfers the position, momentum, log density and gradient together when a proposal is rejected.

```@eval kernels
code("src/hamiltonian.jl"; from=r"^@kernel _hmc_state", to=r"^end$", limit=16)
```

```@eval kernels
files("Complete HMC transition and public constructor" => "src/hamiltonian.jl")
```

The current kicks add ``\nabla\ell=-\nabla U``, giving the same momentum update as subtracting the potential gradient in the archived RK integrator.

```@eval kernels
code("backup/2026-11-15/benchmark/nuts_kernel_authoring_fixture.jl";
    from=r"^@kernel leapfrog!\(phasepoint; stepsize\)", to=r"^end$")
```

```@eval kernels
files("Archived phase point and leapfrog" => "backup/2026-11-15/benchmark/nuts_kernel_authoring_fixture.jl")
```

## Three steps on a Gaussian

Use the target ``\ell(q)=-q^\mathsf{T}q/2``, initial position `[0.25, -0.5]`, supplied momentum `[0.5, 0.375]`, identity mass and cached density and gradient. Take three steps of size `0.125` and use an acceptance uniform of `0.2`.

```@eval kernels
results("hmc", ("Quantity", "Julia and JAX"),
    "Returned position" => :position,
    "Gradient there" => :gradient,
    raw"Energy change $H_\text{proposed}-H_\text{initial}$" => :energy_error,
    "Log acceptance probability" => :log_acceptance,
    "Accepted" => :accepted)
```

The energy fell slightly, so the log acceptance probability is zero and the trajectory is accepted.

From the package checkout, run the Julia script with `julia --project=. examples/samplers/hmc.jl`. The JAX script imports the tracked module from `generated/samplers/jax`.

```@eval kernels
files("Julia example" => "examples/samplers/hmc.jl", "JAX example" => "examples/samplers/hmc.py")
```
