module ReactiveKernelMethodsBRMPythonCallExt

# BRM's GPU fits from the Julia process: RKM's emitted JAX programs run in the
# Python that PythonCall hosts. BRM owns the model, its
# packed layout and the returned fit; this extension owns the device run.

using ReactiveKernelMethods, BayesianRegressionModels, PythonCall
using LinearAlgebra: Symmetric, cholesky
import ReactiveKernels
const BRM = BayesianRegressionModels
const RKM = ReactiveKernelMethods

const _FIT_ID = "brm-fixed-hyper"

# RKM's Python driver imports `treebars`, which ships in Treebars.jl's `python`
# directory. Treebars is a dependency of this package, so Julia's environment
# has it, and that directory joins `sys.path` where the installed Treebars has
# one; otherwise the Python must already import it.
const _TREEBARS = Base.PkgId(Base.UUID("e1e568c4-3a56-40a4-95fa-9b9c6c16fccb"), "Treebars")
function _treebars_python()
    path = Base.locate_package(_TREEBARS)
    path === nothing && return nothing
    dir = joinpath(dirname(dirname(path)), "python")
    isdir(dir) ? dir : nothing
end

function _python_path(dir)
    # Installed Julia sources are immutable. Set this before any bundled
    # import, and keep it for later/lazy imports in the shared interpreter.
    sys = pyimport("sys")
    sys.dont_write_bytecode = true
    isnothing(dir) && return
    path = sys.path
    pyconvert(Bool, pycontains(path, dir)) || path.insert(0, dir)
end

function _jax_runtime()
    _python_path(joinpath(pkgdir(RKM), "python"))
    jax = pyimport("jax")
    jax.config.update("jax_enable_x64", true)
    (; jax, np=pyimport("numpy"), modules=pyimport("rkm_jax"))
end

function _python()
    base = _jax_runtime()
    treebars = _treebars_python()
    _python_path(treebars)
    try
        pyimport("treebars")
    catch err
        err isa PyException || rethrow()
        # With the directory on the path the import failed for another reason,
        # which Python's words carry. PYTHONPATH helps only where Julia found
        # no directory.
        tried = isnothing(treebars) ?
            "Julia found no `python` directory of Treebars.jl to put on Python's path. Put that directory on PYTHONPATH" :
            "Python could not import it, though Treebars.jl's `python` directory, $treebars, is on Python's path"
        throw(ArgumentError("device=:gpu: RKM's Python driver needs the `treebars` module. " * tried *
            ". Python said: " * sprint(showerror, err)))
    end
    (; base..., json=pyimport("json"), bundle=pyimport("rkm_bundle"),
       fits=pyimport("rkm_fits"))
end

# `run_fits` records its packages' versions before it samples, but after the
# export was written. Asked here, a package that is missing shows at once. Two
# parts of the runner's environment are read from the bundle, which is not there
# yet: a model's own packages and its ODE solver. No other part can name a
# missing package.
function _check_packages(fits)
    try
        fits._runner_packages()
    catch err
        err isa PyException && pyisinstance(err.v, pyimport("importlib.metadata").PackageNotFoundError) || rethrow()
        # PythonCall's own Python. The one on the path is often another.
        python, requirements = pyimport("sys").executable, joinpath(pkgdir(RKM), "python", "requirements-fits.txt")
        throw(ArgumentError("device=:gpu: PythonCall's Python lacks a package that RKM's fit runner needs. " *
            "Install the packages of `python/requirements-fits.txt` there: " *
            "`$python -m pip install -r $requirements`. Python said: " * sprint(showerror, err)))
    end
    nothing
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
_py(x::Union{Tuple,AbstractVector}) = pylist([_py(v) for v in x])
_py(x::Symbol) = String(x)
_py(x) = x
# The model's data as `prepare_data` reads them and `rkm_fits.fingerprint`
# hashes them: a dense numeric array as a NumPy copy, and anything else array-
# or tuple-shaped (ragged rows, nested records) as a Python list of its
# elements, encoded the same way, as the JSON export spells them.
function _input(np, x)
    x isa BRM.CA.CategoricalValue && return _input(np, BRM.CA.unwrap(x))
    x isa AbstractArray{<:Number} && return np.array(collect(x))
    x isa AbstractArray{<:Union{AbstractString,Symbol}} && ndims(x) == 1 &&
        return pylist([String(v) for v in x])
    x isa Union{Tuple,AbstractVector} && return pylist([_input(np, v) for v in x])
    x isa NamedTuple && return pydict([String(k) => _input(np, v) for (k, v) in pairs(x)])
    x isa Symbol && return String(x)
    x isa AbstractArray && throw(ArgumentError("device=:gpu: no Python encoding for model data of type $(typeof(x))"))
    x
end
_inputs(np, data::NamedTuple) = pydict([String(k) => _input(np, v) for (k, v) in pairs(data)])

# The full-data density restricted to the free coordinates at the fixed packed
# point. The point and the free coordinates' indices are two more data inputs
# of the emitted module, so neither its source nor a program compiled from it
# holds their values, and a fit's identity covers them through its data.
const _PROJECTION_INPUTS = (:rkm_point, :rkm_free)
function _projected_model(density, ::Type{T}) where {T}
    dtype = T === Float32 ? "float32" : "float64"
    string(density, """

# Projection onto the free coordinates of BRM's fixed-hyperparameter problem,
# appended by ReactiveKernelMethods. `rkm_point` is the fixed packed point and
# `rkm_free` holds the positions of the sampled coordinates in it.
_full_prepare_data = prepare_data
_full_log_density = log_density
_projection = {"rkm_point": {"dtype": "$dtype", "ndim": 1, "ragged": False},
               "rkm_free": {"dtype": "int64", "ndim": 1, "ragged": False}}
DATA = dict(DATA, **_projection)
PREPARED = dict(PREPARED, **_projection)
def prepare_data(*, rkm_point, rkm_free, **inputs):
    prepared = _full_prepare_data(**inputs)
    if any(name in prepared for name in _projection):
        raise ValueError("the model's prepared data already use the projection's names")
    return dict(prepared, rkm_point=np.asarray(rkm_point, dtype=np.$dtype),
                rkm_free=np.asarray(rkm_free, dtype=np.int64))
def dimension(prepared):
    return int(np.shape(prepared["rkm_free"])[-1])
def log_density(position, *, rkm_point, rkm_free, **prepared):
    return _full_log_density(jnp.asarray(rkm_point).at[rkm_free].set(position), **prepared)
""")
end

# The `WarmupHMCBundle` directory for `problem`: the projected model, the
# emitted warm-up over the free coordinates and `export.json`. Returns the
# emitted module's inputs. The lane runner maps the bundle over chains, so
# its modules are written with `runtime_checks = :checkify`.
function _write_bundle(dir, s::WarmupHMCGPU, problem, py)
    rk = problem.backend
    T = s.float_type
    prototype = warmuphmc_prototype(T, length(problem.free); s.settings...)
    target = BlackBoxKernel(:value_and_gradient; native=NativeBinding((q, c) -> throw(ArgumentError(
        "the GPU warm-up binds its target in JAX"))))
    method = warmuphmc_method(; value_and_gradient=target, prototype)
    density = ReactiveKernels.jax_source(rk.model, BRM.rk_bound_plan(rk); float_type=T, runtime_checks=:checkify)
    write(joinpath(dir, "model.py"), _projected_model(string(density), T))
    write(joinpath(dir, "method.py"), jax_source(method, warmuphmc_carried(method); runtime_checks=:checkify))
    metadata = (; kind="warmuphmc", names=String.(problem.names), indices=Int[],
        dtype=T === Float32 ? "float32" : "float64", segment_length=prototype.segment_length,
        settings=RKM._warmuphmc_settings(prototype), start=collect(problem.position),
        state_spec=warmuphmc_state_spec(method, prototype))
    write(joinpath(dir, "export.json"), pyconvert(String, py.json.dumps(_py(metadata))))
    data = BRM.rk_bound_data(rk, density)
    any(in(keys(data)), _PROJECTION_INPUTS) && throw(ArgumentError(
        "device=:gpu: the model's data already use the names $(join(_PROJECTION_INPUTS, " and "))"))
    merge(data, (; rkm_point=collect(Float64, problem.point), rkm_free=collect(Int, problem.free .- 1)))
end

function _read_gpu_draws(py, output, fit_id, ledger)
    attempt = ledger["attempts"][fit_id]
    status = pyconvert(String, attempt["status"])
    if status == "quorum_failed"
        quorum = attempt["quorum"]
        error("the GPU warm-up missed its completion quorum: admitted ",
            pyconvert(Int, quorum["admitted"]), " of ", pyconvert(Int, quorum["required"]), " required")
    end
    status == "complete" || error("the GPU warm-up did not complete: ", pyconvert(String, py.json.dumps(attempt)))
    # `_diagnostics` warns, for every status but `ok` and with the chains counted from 1.
    py.fits.admitted_draws(output, fit_id; warn=false)
end

# A Python value read from JSON, as Julia's own.
_julia(x::Py) = pyisinstance(x, pybuiltins.dict) ?
        Dict{String,Any}(pyconvert(String, k) => _julia(x[k]) for k in x) :
    pyisinstance(x, pybuiltins.list) ? Any[_julia(v) for v in x] : pyconvert(Any, x)

# The attempt's diagnostics with chains counted from 1. Warns unless they read `ok`.
function _diagnostics(attempt)
    report = _julia(attempt["diagnostics"])
    haskey(report, "admitted_chains") && (report["admitted_chains"] = report["admitted_chains"] .+ 1)
    foreach(left -> left["chain"] += 1, get(report, "left_out", ()))
    # The one infinite value that the runner spells as a text.
    get(report, "max_rhat", nothing) == "Infinity" && (report["max_rhat"] = Inf)
    warning = RKM._diagnostics_warning(report)
    warning === nothing || @warn warning
    report
end

# The runner's bundle of the export in `dir`. A setting left at `nothing` keeps the runner's default.
_bundle(py, dir, s::WarmupHMCGPU) = py.bundle.WarmupHMCBundle(dir; chains=s.chains, min_completed=s.min_completed,
    init="start", (s.rhat_threshold === nothing ? (;) : (; s.rhat_threshold))...)

function _sample(s::WarmupHMCGPU, problem, rng, dir, output)
    py = _python()
    execution = _accelerator(py)
    _check_packages(py.fits)
    data = _write_bundle(dir, s, problem, py)
    bundle = _bundle(py, dir, s)
    seed = s.seed === nothing ? rand(rng, UInt32) : s.seed
    job = py.bundle.FitJob(_FIT_ID; inputs=_inputs(py.np, data), seed=Int(seed))
    ledger = py.fits.run_fits(bundle, pylist([job]), output; batch_size=1,
        segment_draws=bundle.segment_length, lanes=something(s.lanes, s.chains))
    result = _read_gpu_draws(py, output, _FIT_ID, ledger)
    draws = pyconvert(Matrix{Float64}, py.np.asarray(result["draws"], dtype=py.np.float64))
    log_density = pyconvert(Vector{Float64}, py.np.asarray(result["log_density"], dtype=py.np.float64))
    isempty(draws) && error("the GPU warm-up admitted no chain")
    diagnostics = _diagnostics(ledger["attempts"][_FIT_ID])
    timing = result["batch_timing"] # This run has one fit in the batch.
    (; draws=permutedims(draws), execution..., log_density,
       compile_seconds=pyconvert(Float64, timing["compile"]), compute_seconds=pyconvert(Float64, timing["device"]),
       transfer_seconds=pyconvert(Float64, timing["transfer"]),
       chains=pyconvert(Vector{Int}, result["chains"]) .+ 1,
       lengths=pyconvert(Vector{Int}, result["lengths"]),
       outcomes=pyconvert(String, py.json.dumps(result["outcomes"])), diagnostics, seed)
end

function BRM.brm_fixed_hyper_sample(::Val{:gpu}, s::WarmupHMCGPU, problem, rng)
    RKM._need_back_end(:jax, :WarmupHMCGPU)
    mktempdir() do dir
        s.output === nothing && return _sample(s, problem, rng, dir, joinpath(dir, "fit"))
        mkpath(s.output)
        _sample(s, problem, rng, dir, s.output)
    end
end

include("brm_gpu_svi.jl")

end
