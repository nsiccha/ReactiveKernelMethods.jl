# julia -t1 --startup-file=no --project=<consumer-env> measure.jl panel|gaussian|gaussian-panel-deps bound|direct result.json
const SCRIPT_START = time_ns()
using TOML, LinearAlgebra, SHA, JSON
import ReactiveKernelMethods as RKM
import RKMSamplerConsumer as C

length(ARGS) in (3, 4) || error("usage: measure.jl MODEL ARM result.json [panel-image]")
const MODEL, ARM, OUTPUT = ARGS[1:3]
const PANEL_IMAGE = length(ARGS) == 4
if PANEL_IMAGE
    ARGS[4] == "panel-image" || error("unknown workload: $(ARGS[4])")
    import PanelSamplerWorkload
end
MODEL in ("panel", "gaussian", "gaussian-panel-deps") && ARM in ("bound", "direct") || error("unknown model or arm")
BLAS.set_num_threads(1)
Threads.nthreads() == 1 || error("start Julia with -t1")
const WORKLOAD_LOADED = time_ns()
include("models.jl")
include("sampler.jl")
MODEL in ("panel", "gaussian-panel-deps") && include("panel.jl")
const MODEL_LOADED = time_ns()

# Dynamic dispatch keeps compilation of the held-out model in the phase that first uses it.
Base.@nospecializeinfer function measure(@nospecialize(f), @nospecialize(args::Tuple))
    compiler = first(Base.cumulative_compile_time_ns())
    t = @timed f(args...)
    (t.value, (; seconds=t.time, compile_seconds=(first(Base.cumulative_compile_time_ns())-compiler)/1e9,
        bytes=t.bytes, gc_seconds=t.gctime))
end

function initial_state(m)
    gradient = similar(m.q)
    value = m.target(gradient, m.q, m.control)
    (; gradient, value)
end

# Replay a series of keys from one cached point, so both arms perform identical work.
function batch(data, callback::F, n) where F
    leaves = 0
    for i in 1:n
        leaves += keyed_step(data, callback, UInt64(97+i)).n_states
    end
    leaves
end

function warm(data, target, first_arm, first_callback, n)
    bound = first_arm == "bound" ? first_callback : RKM.bind_julia_oracle(data.sampler.workspace, target)
    compiled_in = RKM.specialize_julia_oracle(target)      # the direct arm's form, as below
    reference_data = merge(data, (; sampler=separate_outputs(data.sampler)))
    for key in UInt64(97):UInt64(128)
        target.calls = 0
        direct = keyed_step(reference_data, compiled_in, key)
        @assert direct.n_states > 0 && target.calls == direct.n_states
        target.calls = 0
        wrapped = keyed_step(data, bound, key)
        @assert target.calls == wrapped.n_states && isequal(direct, wrapped)
    end
    batch(data, compiled_in, 1)
    batch(data, bound, 1)
    rows = NamedTuple[]
    for rep in 1:6
        order = isodd(rep + (first_arm == "bound")) ? ("direct", "bound") : ("bound", "direct")
        for arm in order
            cb = arm == "bound" ? bound : compiled_in
            GC.gc()
            target.calls = 0
            sample = @timed batch(data, cb, n)
            @assert target.calls == sample.value > 0
            push!(rows, (; rep, arm, transitions=n, leaves=sample.value, calls=target.calls,
                seconds=sample.time, gc_seconds=sample.gctime, bytes=sample.bytes))
        end
    end
    rows
end

@noinline function owned_binding(data, precision)
    target = PrecisionGaussian(precision, 0)
    RKM.bind_julia_oracle(data.sampler.workspace, target), WeakRef(target)
end

function check_ownership(data)
    a, ref_a = owned_binding(data, 2.0)
    b, ref_b = owned_binding(data, 3.0)
    GC.gc(true)
    q = copy(data.template.position)
    for (bound, precision, ref) in ((a, 2.0, ref_a), (b, 3.0, ref_b))
        gradient = -precision .* q
        logdensity = -precision * dot(q, q) / 2
        inputs = RKM.resolved_inputs(data.template, (; logdensity, gradient))
        result = named_result(data.names, C.step(merge(data.sampler, (; inputs)), bound))
        @assert ref.value.calls == result.n_states > 0
        @assert result.logdensity == -precision * dot(result.position, result.position) / 2
        @assert result.gradient == -precision .* result.position
    end
    true
end

# Kept at top level so specializing this harness cannot precompile the first transition
# or AD preparation before the clock starts.
Base.cumulative_compile_timing(true)
measure(identity, (1,))
settings = TOML.parsefile(joinpath(@__DIR__, "../../nuts/settings.toml"))
model, model_time = measure(MODEL == "panel" ? make_panel : make_gaussian, (settings,))
initial, gradient_time = measure(initial_state, (model,))
@assert model.target.calls == 1 && isfinite(initial.value) && all(isfinite, initial.gradient)
input_position, input_gradient = copy(model.q), copy(initial.gradient)
data, workspace_time = measure(prepare_heldout_sampler, (model.q, model.control, model.step_size,
    initial.value, initial.gradient))
PANEL_IMAGE && @assert typeof(data.sampler.workspace) === PanelSamplerWorkload.trained_workspace[]
model.target.calls = 0
# The direct arm is the target compiled into the transition, which `transition!` made of a
# target handed over as itself up to 0.1.95 and which takes `specialize_julia_oracle` after it.
callback, binding_time = ARM == "bound" ? measure(RKM.bind_julia_oracle, (data.sampler.workspace, model.target)) :
    (RKM.specialize_julia_oracle(model.target), (; seconds=0.0, compile_seconds=0.0, bytes=0, gc_seconds=0.0))
ARM == "bound" && @assert typeof(callback) === C.trained_oracle[]
println(stderr, "HELDOUT_FIRST_TRANSITION_BEGIN")
raw, transition_time = measure(C.step, (data.sampler, callback))
first_use_seconds = (time_ns() - SCRIPT_START)/1e9
println(stderr, "HELDOUT_FIRST_TRANSITION_END")
result = named_result(data.names, raw)
@assert result.n_states > 0 && model.target.calls == result.n_states && !result.diverged
first_leaves = result.n_states
reference = if MODEL == "panel"
    verify_panel(model, initial, settings)
else
    @assert initial.gradient == -1.25 .* model.q && initial.value == -1.25 * dot(model.q, model.q) / 2
    (; start_value=initial.value, value_error=0.0, gradient_error=0.0)
end
samples = warm(data, model.target, ARM, callback, MODEL == "panel" ? 128 : 4000)
@assert isequal(model.q, input_position) && isequal(initial.gradient, input_gradient)
ownership = check_ownership(data)

using Pkg
function package_sources()
    pins = Dict{String,Any}()
    for dep in values(Pkg.dependencies())
        dep.name in ("ReactiveKernelMethods", "ReactiveKernels", "RKMSamplerConsumer", "PanelSamplerWorkload",
            "BayesianRegressionModels", "ReactiveKernelsPPL", "Enzyme", "Enzyme_jll", "LogDensityProblems",
            "WarmupHMC", "PrecompileTools", "MutatingFunctions") || continue
        revision = dep.git_revision
        if dep.is_tracking_path && Sys.which("git") !== nothing
            sha = readchomp(pipeline(ignorestatus(`git -C $(dep.source) rev-parse HEAD`); stderr=devnull))
            changes = readchomp(pipeline(ignorestatus(`git -C $(dep.source) status --porcelain -- Project.toml src`); stderr=devnull))
            revision = isempty(sha) || !isempty(changes) ? nothing : sha
        end
        entrypoint = joinpath(dep.source, "src", dep.name * ".jl")
        source_sha256 = isfile(entrypoint) ? bytes2hex(open(sha256, entrypoint)) : nothing
        pins[dep.name] = (; version=string(dep.version), revision, tree=dep.tree_hash, source_sha256)
    end
    pins
end

report = (; model=MODEL, panel_image=PANEL_IMAGE, first_arm=ARM, julia=string(VERSION), julia_threads=Threads.nthreads(),
    blas_threads=BLAS.get_num_threads(), cpu=Sys.CPU_NAME, dimensions=length(model.q), pid=getpid(),
    max_depth=data.template.max_depth, step_size=model.step_size, control=model.control,
    workload_load_seconds=(WORKLOAD_LOADED-SCRIPT_START)/1e9,
    model_load_seconds=(MODEL_LOADED-WORKLOAD_LOADED)/1e9, first_use_seconds,
    model_construction=model_time, initial_value_gradient=gradient_time, workspace=workspace_time,
    bind=binding_time, first_transition=transition_time, first_leaves,
    reference, package_sources=package_sources(), outputs=String.(collect(keys(result))), comparison_keys=32, ownership, samples,
    callback_signature="(Vector{Float64}, Vector{Float64}, Float64) -> Float64",
    callback_type=string(nameof(typeof(callback))), manifest_sha256=bytes2hex(open(sha256,
        joinpath(dirname(Base.active_project()), "Manifest.toml"))))
open(OUTPUT, "w") do io
    JSON.print(io, report, 2)
    println(io)
end
println("Verified ", MODEL, " ", ARM, " in process ", getpid(), " → ", OUTPUT)
