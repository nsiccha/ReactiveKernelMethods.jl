# Euclidean Hamiltonian Monte Carlo

```@setup kernels
using Main.KernelPages: comparison, excerpt, code, files, results
```

For mass ``M`` and log density ``\ell(q)``, the Hamiltonian is ``H(q,p)=-\ell(q)+p^\mathsf{T}M^{-1}p/2``.

## One leapfrog step

Use the gradient at the starting position for a half momentum kick. The updated momentum sets the velocity for the position drift. Evaluating the target at that new position provides the gradient for the final half kick.

The loop below defines two routines when the package loads. Euclidean HMC uses the first, `leapfrog!`, which reads `gradient` and `velocity`. The second uses the same three updates for a sampler that holds momentum in a factor's coordinates.

```@eval kernels
comparison("A complete Euclidean leapfrog step";
    source = [
        excerpt("src/hamiltonian.jl"; from=r"^@kernel euclidean_phasepoint", to=r"^end$"),
        excerpt("src/leapfrog.jl"; from=r"^for \(step, force, drift\) in", to=r"^end$"),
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

## The draws and the Metropolis decision

A transition starts from a new momentum ``p\sim N(0,M)`` and ends with a uniform number for the acceptance test. Both are arguments of the method with their draw as the default. The momentum is ``M^{1/2}\xi`` for standard normal numbers ``\xi``, which `kinetic_momentum` computes for a diagonal or a dense inverse mass. A caller that supplies `momentum` and `uniform` repeats a step exactly. A caller that passes a stream, `rng = random_stream(key)`, lets the method draw, and compiled Julia and JAX then compute the draws from the same key by the same definition ([Random draws](../draws.md) says how far they agree).

The transition keeps a copy `z0` of the initial phase point, applies the leapfrog step a fixed number of times, and compares the two energies. A rejected proposal copies `z0` back. The copy holds the log density and gradient as well as the position and momentum, so a rejection evaluates nothing.

```@eval kernels
code("src/hamiltonian.jl"; from=r"^@kernel hmc!", to=r"^end$", limit=15)
```

The four samplers with an acceptance test share one rule. A proposal whose log density is NaN or `Inf` is refused, and every other one is taken with probability ``\min(1,e^{r})`` for the log ratio ``r``, here the energy change with the other sign.

```@eval kernels
code("src/acceptance.jl"; from=r"^@traceable _proposal_log_acceptance", to=r"^\s*min\(zero")
```

A chain never leaves a start whose own log density is NaN or `Inf`, nor one whose gradient is not finite, so `_from_usable_point` refuses such a start with an `ArgumentError`. A start at `-Inf` with a finite gradient is no fault: the first trajectory that ends at a finite log density is taken.

```@eval kernels
files("Complete HMC transition and public constructor" => "src/hamiltonian.jl")
```

The current kicks add ``\nabla\ell=-\nabla U``, giving the same momentum update as subtracting the potential gradient in the archived RK integrator.

```@eval kernels
code("docs/examples/archived_nuts_kernel.jl";
    from=r"^@kernel leapfrog!\(phasepoint; stepsize\)", to=r"^end$")
```

```@eval kernels
files("Archived phase point and leapfrog" => "docs/examples/archived_nuts_kernel.jl")
```

## Letting the method take the gradient

The following kernel returns the standard Gaussian log density up to a constant.

```julia
using ReactiveKernelMethods
using ReactiveKernels: @kernel
using DifferentiationInterface: AutoEnzyme
import Enzyme
```

```@eval kernels
code("test/density_targets.jl"; from=r"^@kernel unit_density", to=r"^end$", limit=5)
```

Pass it by keyword with the backend that differentiates it. The call computes the initial value and gradient and returns both at the retained position.

```julia
step = hamiltonian_monte_carlo(; logdensity=unit_density, ad_backend=AutoEnzyme(),
    position=[0.25, -0.5], step_size=0.125, n_steps=3, momentum=[0.5, 0.375], uniform=0.2)
draw = run!(step)
draw.position, draw.logdensity, draw.gradient
```

For a kernel with a second input, pass the data as `control`, as in [the NUTS regression](nuts.md#A-model-kernel-and-its-data). The L-BFGS, finite start, Pathfinder and MCLMC builders take these same keywords. A joint target with its own gradient still goes before the semicolon in `hamiltonian_monte_carlo`.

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
