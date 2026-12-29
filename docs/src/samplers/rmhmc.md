# Riemannian Hamiltonian Monte Carlo

```@setup kernels
using Main.KernelPages: comparison, excerpt, code, files, results, significant
```

A position-dependent metric couples the position and momentum updates. The generalized leapfrog step solves both updates to the supplied tolerance.

## The reversal check

Run the implicit integrator backward from the proposal with negated momentum. The maximum absolute error combines the return-position error and the return-momentum error relative to the negated initial momentum. When that error is at most the reverse tolerance, use the change in Hamiltonian to decide whether to accept, by the rule that [Hamiltonian Monte Carlo](hmc.md) has.

A trajectory stops at the first position whose log density is not finite, and its proposal is refused. A start at NaN or `Inf`, or with a gradient that is not finite, is refused with an `ArgumentError`. From a start at `-Inf` a trajectory goes on, and its proposal is taken without the reversal check: the way back stops at the start, and a place of probability 0 has no balance to keep.

```@eval kernels
comparison("Reverse the trajectory and test acceptance";
    source = [
        excerpt("src/riemannian.jl"; from=r"^@kernel riemannian_hmc!", to=r"^end$", limit=30),
        "Complete geometry, implicit integrator and transition" => "src/riemannian.jl",
    ],
    julia = [
        excerpt("generated/samplers/julia/riemannian.jl";
            from=r"^\s*reverse_error = .*compute_reverse_error\(", to=r"^\s*accepted = log\(uniform\)", limit=10),
        "Complete generated Julia transition" => "generated/samplers/julia/riemannian.jl",
    ],
    jax = [
        excerpt("generated/samplers/jax/riemannian.py";
            from=r"^\s*def when_comparable\(", to=r"^\s*accepted\w* = _kernel_accepted\(uniform"),
        "Complete generated JAX module" => "generated/samplers/jax/riemannian.py",
    ])
```

## The implicit leapfrog

The phase point states the Hamiltonian and its derivatives once.

```@eval kernels
code("src/riemannian.jl"; from=r"^@kernel riemannian_phasepoint", to=r"^end$", limit=12)
```

At fixed position, solve for the half-step momentum. Holding that momentum fixed, solve the trapezoidal position update. Finally evaluate the force at the new phase point to complete the second half-kick.

```math
\begin{aligned}
p_{1/2}&=p_0-\tfrac\epsilon2\,\partial_q H(q_0,p_{1/2}),\\
q_1&=q_0+\tfrac\epsilon2\bigl(\partial_p H(q_0,p_{1/2})+\partial_p H(q_1,p_{1/2})\bigr).
\end{aligned}
```

Each equation returns a trial value and the current iterate. Its companion update writes the trial to the phase point.

```@eval kernels
code("src/riemannian.jl"; from=r"^# p = p0 - ", to=r"^end$", until=3, limit=20)
```

Both equations use the same fixed-point solver. It keeps the current iterate when the largest absolute coordinate difference is within tolerance. A NaN residual stops the solve with a failure. Otherwise the solver writes the trial to the phase point in place.

```@eval kernels
code("src/riemannian.jl"; from=r"^@kernel _implicit_solve!", to=r"^end$", until=1, limit=24)
```

JAX lowers the fixed-point iterations to `lax.while_loop`. A failed solve rejects the proposal. After a successful forward trajectory, the method flips momentum, integrates back, and checks the reconstruction error before allowing Metropolis acceptance.

## A curved metric in two dimensions

Use ``G(q)=I+qq^\mathsf{T}`` and ``\ell(q)=-q^\mathsf{T}q/2``. Start at `[0.25, -0.5]`, supply normal noise `[0.5, 0.375]` and uniform `0.2`, and take three steps of size `0.125`. The initial momentum is ``L(q)\xi``. The two fixed-point solves allow up to 50 iterations each, with tolerance `32eps(Float64)`.

```@eval kernels
results("riemannian", ("Quantity", "Julia", "JAX"),
    "Returned position" => :position,
    "Returned momentum" => :momentum,
    "Reverse reconstruction error" => r -> significant(r.reverse_error, 3),
    "Forward / reverse convergence" => r -> "$(r.forward_converged) / $(r.reverse_converged)",
    "Accepted" => :accepted)
```

The two backends follow the same trajectory. Their reconstruction errors differ in the last bits of the arithmetic.

From the package checkout, run the Julia script with `julia --project=. examples/samplers/riemannian.jl`. The JAX script imports the tracked module from `generated/samplers/jax`.

```@eval kernels
files("Julia example" => "examples/samplers/riemannian.jl", "JAX example" => "examples/samplers/riemannian.py")
```
