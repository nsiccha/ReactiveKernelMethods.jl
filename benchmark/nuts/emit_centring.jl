# Emit a warm-up that adapts its centring, for `centring_round.py`:
#
#   julia --startup-file=no -t1 --project=<env> benchmark/nuts/emit_centring.jl <output directory> [cells=30]
#
# The environment decides which version of RKM writes the module, so the script can come from another one.
# The model has one effect per observation: `mu` and `log_tau` are standard normal, effect `i` is
# `mu + exp(log_tau) * z[i]`, and `y[i]` is observed with a small error, which asks for a centred frame. A chain
# starts non-centred and draws from a stream. Writes `method.py`, `spec.json` (the chain's state for
# `rkm_warmuphmc.warmuphmc_state`), `data.json` and `emit.json` with the version of RKM.
using ReactiveKernelMethods, Random
using ReactiveKernels: @kernel
import DifferentiationInterface, Enzyme, JSON
# Before 0.1.103 the package loads the JAX printer itself, and the environments of
# those checkouts do not name it.
if pkgversion(ReactiveKernelMethods) >= v"0.1.103"
    import ReactiveKernelsJAX
end

@kernel effects_density(x, observed) = begin
    fitted = x[1] .+ exp(x[2]) .* x[3:end]
    residual = (observed.y .- fitted) ./ observed.sigma
    log_posterior = -(sum(abs2, x) + sum(abs2, residual)) / 2
    return log_posterior
end

const OUT = mkpath(ARGS[1])
const CELLS = length(ARGS) > 1 ? parse(Int, ARGS[2]) : 30
rng = Xoshiro(20261229)
data = (; y=0.5 .+ 0.8 .* randn(rng, CELLS), sigma=fill(0.05, CELLS))

# Every effect is a block of one cell with the location `x[1]` and the log scale `x[2]`.
scale = (; constant=0.0, linear=[(; coordinate=2, weight=1.0)], unit=NamedTuple[], bounded=NamedTuple[],
    simplex=NamedTuple[])
location = (; coefficient=1, terms=NamedTuple[], containers=Int[], walks=NamedTuple[])
frame = centering_kernels((;
    blocks=[(; target=0.0, log_scales=[scale], correlation=(; free=Int[], cpc=Float64[]), mixing=Int[])
        for _ in 1:CELLS],
    cells=[(; cell=i, block=i, effect=i + 2, family=:ranef, term=1, level_index=i, conditioning=Int[], location)
        for i in 1:CELLS]))
prototype = warmuphmc_prototype(Float64, CELLS + 2; n_cells=CELLS, control=zeros(CELLS), centering=:adapt,
    indices=frame.indices, key=0, data)
method = warmuphmc_method(; logdensity=effects_density, prototype, centering=frame,
    randomness=warmuphmc_randomness(:stream), ad_backend=DifferentiationInterface.AutoEnzyme())
write(joinpath(OUT, "method.py"), jax_source(method, warmuphmc_carried(method)))
json(name, value) = open(io -> JSON.print(io, value), joinpath(OUT, name), "w")
json("spec.json", warmuphmc_state_spec(method, prototype))
json("data.json", data)
json("emit.json", (; version=string(pkgversion(ReactiveKernelMethods)), cells=CELLS, julia=string(VERSION)))
println("wrote ", OUT)
