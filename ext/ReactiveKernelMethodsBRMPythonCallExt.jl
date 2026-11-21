module ReactiveKernelMethodsBRMPythonCallExt

# BRM's GPU fits from the Julia process: RKM's emitted JAX programs run in the
# Python that PythonCall hosts (decision 011cv1y). BRM owns the model, its
# packed layout and the returned fit; this extension owns the device run.

using ReactiveKernelMethods, BayesianRegressionModels, PythonCall
import ReactiveKernels
const BRM = BayesianRegressionModels
const RKM = ReactiveKernelMethods

const _FIT_ID = "brm-fixed-hyper"

# JAX, NumPy and RKM's Python helpers, with float64 enabled before any export
# is loaded. RKM's `python` directory joins `sys.path` once.
function _python()
    sys = pyimport("sys")
    helpers = joinpath(pkgdir(RKM), "python")
    pyconvert(Bool, pycontains(sys.path, helpers)) || sys.path.insert(0, helpers)
    jax = pyimport("jax")
    jax.config.update("jax_enable_x64", true)
    (; jax, np=pyimport("numpy"), json=pyimport("json"), bundle=pyimport("rkm_bundle"),
       fits=pyimport("rkm_fits"))
end

# The accelerator JAX places work on by default; a GPU fit refuses anything else.
function _accelerator(py)
    device = first(py.jax.devices())
    platform = pyconvert(String, device.platform)
    platform == "gpu" || throw(ArgumentError(
        "device=:gpu: JAX's default device is $platform; start Julia with PythonCall's Python " *
        "on a GPU (JAX_PLATFORMS=cuda,cpu) and a GPU visible"))
    (; device=:gpu, backend=:jax, device_name=pyconvert(String, device.device_kind))
end

# Julia values as JSON-ready Python values, and arrays as NumPy copies with
# Julia's logical indices (RK's JAX modules keep Julia's axis order).
_py(x::NamedTuple) = pydict([String(k) => _py(v) for (k, v) in pairs(x)])
_py(x::AbstractDict) = pydict([string(k) => _py(v) for (k, v) in pairs(x)])
_py(x::Union{Tuple,AbstractVector{<:Union{NamedTuple,AbstractDict,AbstractString,Symbol,AbstractArray}}}) =
    pylist([_py(v) for v in x])
_py(x::Symbol) = String(x)
_py(x) = x
_array(np, x::AbstractArray) = np.array(collect(x))
_array(np, x) = x
_inputs(np, data::NamedTuple) = pydict([String(k) => _array(np, v) for (k, v) in pairs(data)])

_literal(x::AbstractFloat) = isfinite(x) ? repr(Float64(x)) : isnan(x) ? "float('nan')" : x > 0 ? "float('inf')" : "float('-inf')"

# The full-data density restricted to the free coordinates at the fixed packed
# point. The projection is appended to the emitted module as literals, so the
# bundle's source digest covers the point and the free indices.
function _projected_model(density, problem, ::Type{T}) where {T}
    free = join(string.(problem.free .- 1), ", ")
    point = join(_literal.(problem.point), ", ")
    dtype = T === Float32 ? "jnp.float32" : "jnp.float64"
    string(density, """

# Projection onto the free coordinates of BRM's fixed-hyperparameter problem,
# appended by ReactiveKernelMethods.
_full_log_density = log_density
_free = jnp.asarray([$free], dtype=jnp.int64)
_point = jnp.asarray([$point], dtype=$dtype)
def dimension(prepared):
    return $(length(problem.free))
def log_density(position, **prepared):
    return _full_log_density(_point.at[_free].set(position), **prepared)
""")
end

# The `WarmupHMCBundle` directory for `problem`: the projected model, the
# emitted warm-up over the free coordinates and `export.json`. Returns the
# emitted module's inputs.
function _write_bundle(dir, s::WarmupHMCGPU, problem, py)
    rk = problem.backend
    T = s.float_type
    prototype = warmuphmc_prototype(T, length(problem.free); s.settings...)
    target = BlackBoxKernel(:value_and_gradient; native=NativeBinding((q, c) -> throw(ArgumentError(
        "the GPU warm-up binds its target in JAX"))))
    method = warmuphmc_method(; value_and_gradient=target, prototype)
    density = ReactiveKernels.jax_source(rk.model, BRM.rk_bound_plan(rk); float_type=T)
    write(joinpath(dir, "model.py"), _projected_model(string(density), problem, T))
    write(joinpath(dir, "method.py"), jax_source(method, warmuphmc_carried(method)))
    names = (:n_draws, :segment_evaluations, :segment_length, :recording_target,
        :stepsize_adaptation_limit, :target_acceptance, :max_depth, :variance_cond_target,
        :max_divergent_fraction, :max_windows, :window_budget)
    settings = (; (n => getproperty(prototype, n) for n in names)...,
        halo=String(RKM.warmuphmc_halo(prototype)), centering="fixed")
    metadata = (; kind="warmuphmc", names=String.(problem.names), indices=Int[],
        dtype=T === Float32 ? "float32" : "float64", segment_length=prototype.segment_length,
        settings, start=collect(problem.position), state_spec=warmuphmc_state_spec(method, prototype))
    write(joinpath(dir, "export.json"), pyconvert(String, py.json.dumps(_py(metadata))))
    BRM.rk_bound_data(rk, density)
end

function _sample(s::WarmupHMCGPU, problem, rng, dir, output)
    py = _python()
    execution = _accelerator(py)
    data = _write_bundle(dir, s, problem, py)
    bundle = py.bundle.WarmupHMCBundle(dir; chains=s.chains, min_completed=s.min_completed, init="start")
    seed = s.seed === nothing ? rand(rng, UInt32) : s.seed
    job = py.bundle.FitJob(_FIT_ID; inputs=_inputs(py.np, data), seed=Int(seed))
    ledger = py.fits.run_fits(bundle, pylist([job]), output; batch_size=1,
        segment_draws=bundle.segment_length, lanes=something(s.lanes, s.chains))
    attempt = ledger["attempts"][_FIT_ID]
    status = pyconvert(String, attempt["status"])
    status == "complete" || error("the GPU warm-up did not complete: ", pyconvert(String, py.json.dumps(attempt)))
    result = py.fits.admitted_draws(output, _FIT_ID)
    draws = pyconvert(Matrix{Float64}, py.np.asarray(result["draws"], dtype=py.np.float64))
    log_density = pyconvert(Vector{Float64}, py.np.asarray(result["log_density"], dtype=py.np.float64))
    isempty(draws) && error("the GPU warm-up admitted no chain")
    (; draws=permutedims(draws), execution..., log_density,
       chains=pyconvert(Vector{Int}, result["chains"]) .+ 1,
       lengths=pyconvert(Vector{Int}, result["lengths"]),
       outcomes=pyconvert(String, py.json.dumps(result["outcomes"])), seed)
end

function BRM.brm_fixed_hyper_sample(::Val{:gpu}, s::WarmupHMCGPU, problem, rng)
    mktempdir() do dir
        s.output === nothing && return _sample(s, problem, rng, dir, joinpath(dir, "fit"))
        mkpath(s.output)
        _sample(s, problem, rng, dir, s.output)
    end
end

end
