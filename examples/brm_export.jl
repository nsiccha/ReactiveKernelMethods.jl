# Shared model export for synthetic examples and external consumer models.
# The model density and centering math are emitted by RK; only the black-box
# target binding and method driver are authored in Python.
using BayesianRegressionModels, ReactiveKernelsPPL, ReactiveKernels
using ReactiveKernelMethods, WarmupHMC, LogDensityProblems, Random, Enzyme
using DifferentiationInterface: AutoEnzyme
using JSON
using Treebars: with_progress, snapshot_progress

json_rows(x::AbstractMatrix) = [json_rows(collect(row)) for row in eachrow(x)]
json_rows(x::AbstractArray) = [json_rows(v) for v in x]
json_rows(x::Union{NamedTuple,AbstractDict}) = Dict(string(k) => json_rows(v) for (k, v) in pairs(x))
json_rows(x::Symbol) = String(x)
json_rows(x::AbstractFloat) = isfinite(x) ? x : isnan(x) ? "nan" : x > 0 ? "inf" : "-inf"
json_rows(x) = x

# Cell-only BRM versions expose at most the per-innovation frame. The
# two-argument method matters because the default-argument shim accepts
# every keyword. Use the same options for the metadata and the native map.
function brm_row_frame(cdar_coordinates=nothing)
    !isnothing(cdar_coordinates) && return (; cdar_coordinates)
    isdefined(BayesianRegressionModels, :adaptive_centering_frame) && return (;)
    hasmethod(adaptive_centering_cells, Tuple{RKBRMI,Any}, (:cdar_coordinates,)) ?
        (; cdar_coordinates=:innovations) : (;)
end

brm_states(rows) = get(rows, :chains, ())
brm_cells(rows) = isempty(brm_states(rows)) ? rows.cells : vcat(rows.cells, rows.chains)

function brm_method_kind(kind)
    kind in (:warmuphmc, :fixed_dense) && return kind
    kind === :centering && throw(ArgumentError(
        "fixed-window centering was retired. Use kind=:warmuphmc with warmuphmc=(; centering=:adapt)"))
    throw(ArgumentError(string(isnothing(kind) ? "choose" : "unknown method kind $(repr(kind)). Please choose",
        " kind = :warmuphmc (WarmupHMC's warm-up) or :fixed_dense (shared dense metric)")))
end

function prepare_brm_method(rk; streaming=false, kind=nothing,
        float_type::Type{T}=Float64, hsgp=true, hsgp_levels=false, fields=false, cdar_coordinates=nothing,
        warmuphmc=(;)) where {T<:AbstractFloat}
    brm_method_kind(kind)
    centering_options = (; hsgp, hsgp_levels, fields, brm_row_frame(cdar_coordinates)...)
    backend = AutoEnzyme(; mode=Enzyme.Reverse)
    problem = rk_logdensity_problem(rk; ad_backend=backend)
    rows = isdefined(BayesianRegressionModels, :adaptive_centering_frame) ?
        adaptive_centering_frame(rk; centering_options...) : adaptive_centering_cells(rk; centering_options...)
    kind === :warmuphmc && return prepare_brm_warmuphmc(rk, problem, backend, rows, centering_options, T; warmuphmc...)
    # The native reference checkpoint always runs in Float64. `kernels` and the
    # method carry the exported precision.
    native_kernels = centering_kernels(rows)
    kernels = T === Float64 ? native_kernels : centering_kernels(rows; float_type=T)
    value_and_gradient = BlackBoxKernel(:value_and_gradient;
        native=NativeBinding((q, control) -> LogDensityProblems.logdensity_and_gradient(problem, q)))
    prototype = fixed_dense_prototype(T, LogDensityProblems.dimension(problem))
    method = fixed_dense_method(; value_and_gradient, prototype)
    (; backend, problem, kernels, native_kernels, method, prototype, rows, centering_options)
end

# A public WarmupHMC control snapshot contains copies of the chain
# controls. Preserve the layout, pair settings and fixed-stage definition.
function brm_restore_phi!(snapshot, phi)
    if hasproperty(snapshot, :indexed)
        return brm_restore_phi!(snapshot.indexed, phi)
    elseif hasproperty(snapshot, :stages)
        return sum(brm_restore_phi!(stage, phi) for stage in snapshot.stages)
    elseif hasproperty(snapshot, :chains)
        offset = 0
        for chain in snapshot.chains
            copyto!(chain.phi, 1, phi, offset + 1, length(chain.phi))
            offset += length(chain.phi)
        end
        return offset
    end
    0
end

function brm_target(rk, problem, backend, control, n, options)
    adaptive = adaptive_centering_problem(rk, problem, backend;
        centeredness=control[1:n], options...)
    if length(control) > n
        map = WarmupHMC.reparametrizer(adaptive)
        snapshot = WarmupHMC.reparam_controls(map)
        phi = view(control, n+1:length(control))
        brm_restore_phi!(snapshot, phi) == length(phi) || error("wrong number of chain controls")
        WarmupHMC.restore_reparam_controls!(map, snapshot)
    end
    adaptive
end

function prepare_brm_warmuphmc(rk, problem, backend, rows, centering_options, ::Type{T};
        settings...) where {T}
    n_states = length(brm_states(rows))
    n_cells = length(rows.cells) + n_states
    kernels = n_cells == 0 ? nothing : centering_kernels(rows; float_type=T)
    native = n_cells == 0 ? nothing : (T === Float64 ? kernels : centering_kernels(rows))
    targets = Dict{Vector{Float64},Any}()
    target(control) = n_cells == 0 ? problem : get!(targets, Float64.(control)) do
        brm_target(rk, problem, backend, Float64.(control), n_cells, centering_options)
    end
    value_and_gradient = BlackBoxKernel(:value_and_gradient;
        native=NativeBinding((q, control) -> LogDensityProblems.logdensity_and_gradient(target(control), q)))
    d = LogDensityProblems.dimension(problem)
    # Adaptive pairs score incoming leaves. Walks need the full window
    # before the new mean shares are available and use its retained rows.
    adapt = get(settings, :centering, :fixed) === :adapt
    start = n_states == 0 ? zeros(T, n_cells) : kernels.initial_control
    control = collect(T, get(settings, :control, start))
    prototype = warmuphmc_prototype(T, d; n_cells, settings..., control,
        (adapt && n_cells > 0 ? (; indices=kernels.indices, n_states) : (;))...)
    method = warmuphmc_method(; value_and_gradient, prototype,
        to_model=n_cells == 0 ? nothing : kernels.map,
        from_model=adapt ? kernels.from_model : nothing, geometry=adapt ? kernels.geometry : nothing,
        level=adapt && n_states > 0 ? kernels.level : nothing)
    (; backend, problem, kernels=(; indices=n_cells == 0 ? Int[] : kernels.indices),
       map_kernels=kernels, native_kernels=native, method, prototype, rows, centering_options, target)
end

function brm_checkpoint_settings(; step::Real=1e-5, atol::Real=1e-4, rtol::Real=1e-4)
    step, atol, rtol = Float64.((step, atol, rtol))
    isfinite(step) && step > 0 || throw(ArgumentError("checkpoint step must be finite and positive"))
    isfinite(atol) && atol >= 0 || throw(ArgumentError("checkpoint atol must be finite and nonnegative"))
    isfinite(rtol) && rtol >= 0 || throw(ArgumentError("checkpoint rtol must be finite and nonnegative"))
    (; step, atol, rtol)
end

# The steps a failed check reports for every direction. One failed export then
# shows whether the disagreement is evaluation error of the density, which
# shrinks towards larger steps, or an error in the gradient, which does not.
const BRM_CHECKPOINT_REPORT_STEPS = (1e-2, 1e-3, 1e-4, 1e-5, 1e-6, 1e-7)

function brm_directional_checks(target, point, gradient, settings, direction_checks, progress)
    (; step, atol, rtol) = settings
    slope(direction, h) = (target(point .+ h .* direction) - target(point .- h .* direction)) / (2h)
    with_progress(progress; description="Independent directional gradients") do parent
        directions = map(1:direction_checks) do i
            direction = randn(Xoshiro(100 + i), length(point))
            direction ./ sqrt(sum(abs2, direction))
        end
        checks = map(enumerate(directions)) do (i, direction)
            with_progress(parent; description="Direction $i") do _
                (; numeric=slope(direction, step), analytic=sum(gradient .* direction))
            end
        end
        failed = findall(checks) do (; numeric, analytic)
            !(isfinite(numeric) && isfinite(analytic) && isapprox(numeric, analytic; rtol, atol))
        end
        isempty(failed) && return checks
        differences = with_progress(parent; description="Slopes by step for the failure report") do _
            map(directions, checks) do direction, check
                map(h -> slope(direction, h) - check.analytic, BRM_CHECKPOINT_REPORT_STEPS)
            end
        end
        error(brm_directional_failure(checks, differences, failed, settings))
    end
end

function brm_directional_failure(checks, differences, failed, settings)
    (; step, atol, rtol) = settings
    lines = ["native gradient differs from its finite difference along direction" *
             (length(failed) == 1 ? " " : "s ") * join(failed, ", ", " and ") *
             " (step=$step, atol=$atol, rtol=$rtol)"]
    for (i, check) in enumerate(checks)
        push!(lines, "direction $i: numeric=$(check.numeric), analytic=$(check.analytic)")
    end
    push!(lines, "numeric - analytic at steps " * join(BRM_CHECKPOINT_REPORT_STEPS, ", ") * ":")
    for (i, row) in enumerate(differences)
        push!(lines, "direction $i: " * join((round(d; sigdigits=3) for d in row), ", "))
    end
    push!(lines, "Differences that shrink towards larger steps are evaluation error of the density, " *
                 "as an adaptive ODE solve leaves: choose `checkpoint=(; step, atol, rtol)` from these rows. " *
                 "A difference that stays the same across steps is an error in the gradient.")
    join(lines, "\n")
end

# The native density and gradient at the start, checked against independent
# directional finite differences of the RK target in the sampler frame.
function brm_warmuphmc_checkpoint(prepared, start; settings=brm_checkpoint_settings(),
        direction_checks=4, progress=nothing)
    control = isempty(prepared.kernels.indices) ? Float64[] : Float64.(prepared.prototype.control)
    point = isempty(control) ? start : invoke_kernel(prepared.native_kernels.from_model, start, control)
    value, gradient = with_progress(progress; description="Native density and gradient") do _
        LogDensityProblems.logdensity_and_gradient(prepared.target(control), point)
    end
    all(isfinite, gradient) && isfinite(value) || error("nonfinite native density at the start")
    agreement = isempty(control) ? (;) : brm_map_check(prepared.native_kernels,
        prepared.target(control), prepared.problem, point, start, control, value, progress)
    target(v) = LogDensityProblems.logdensity(prepared.target(control), v)
    directions = brm_directional_checks(target, point, gradient, settings, direction_checks, progress)
    (; point, control, value, gradient, directions, settings, agreement...)
end

function brm_native_checkpoint(rk, prepared, start; settings=brm_checkpoint_settings(),
        direction_checks=4, progress=nothing)
    (; backend, problem, centering_options) = prepared
    kernels = prepared.native_kernels
    control = rand(Xoshiro(71), length(kernels.indices))
    model_point = start .+ 0.1randn(Xoshiro(72), length(start))
    point = invoke_kernel(kernels.from_model, model_point, control)
    adaptive = adaptive_centering_problem(rk, problem, backend;
        centeredness=control, centering_options...)
    value, gradient = with_progress(progress; description="Native density and gradient") do _
        LogDensityProblems.logdensity_and_gradient(adaptive, point)
    end
    all(isfinite, gradient) && isfinite(value) || error("nonfinite native reference checkpoint")
    agreement = brm_map_check(kernels, adaptive, problem, point, model_point, control, value, progress)
    # Differentiate the actual RK-composed density independently of the
    # native wrapper's AD, without one finite difference per model coordinate.
    target(v) = begin
        u, lj = invoke_kernel(kernels.map, v, control)
        LogDensityProblems.logdensity(problem, u) + lj
    end
    directions = brm_directional_checks(target, point, gradient, settings, direction_checks, progress)
    (; point, control, model_point, value, gradient, directions, settings, agreement...)
end

function brm_map_check(kernels, adaptive, problem, point, model_point, control, value, progress)
    mapped, jacobian, native_jacobian, native_mapped =
        with_progress(progress; description="Map and Jacobian agreement") do _
            mapped, jacobian = invoke_kernel(kernels.map, point, control)
            native_jacobian, native_mapped = WarmupHMC.reparametrizer(adaptive)(copy(point))
            (mapped, jacobian, native_jacobian, native_mapped)
        end
    isapprox(mapped, native_mapped; rtol=1e-11, atol=1e-11) || error("native wrapper map differs")
    isapprox(jacobian, native_jacobian; rtol=1e-11, atol=1e-11) || error("native wrapper Jacobian differs")
    isapprox(mapped, model_point; rtol=1e-11, atol=1e-11) || error("centering round trip failed")
    isapprox(value, LogDensityProblems.logdensity(problem, mapped) + jacobian;
             rtol=1e-10, atol=1e-10) || error("native wrapper density differs from the RK target")
    (; log_jacobian=native_jacobian,
       map_max_error=maximum(abs, mapped .- native_mapped),
       jacobian_error=abs(jacobian - native_jacobian))
end

function export_brm_method_body(dir, rk, start, emit, progress; streaming=false, kind=nothing,
        float_type::Type{T}=Float64, values=(), hsgp=true, hsgp_levels=false,
        fields=false, cdar_coordinates=nothing, warmuphmc=(;), checkpoint=(;)) where {T<:AbstractFloat}
    brm_method_kind(kind)
    T in (Float32, Float64) || throw(ArgumentError("float_type must be Float32 or Float64"))
    settings = brm_checkpoint_settings(; checkpoint...)
    prepared = with_progress(progress; description="Prepare native target and centering kernels") do _
        prepare_brm_method(rk; streaming, kind, float_type=T, hsgp, hsgp_levels, fields, cdar_coordinates, warmuphmc)
    end
    if kind === :warmuphmc
        return export_brm_warmuphmc(dir, rk, start, emit, progress, prepared, T, values; checkpoint=settings)
    end
    (; method, kernels, problem) = prepared
    check = brm_native_checkpoint(rk, prepared, start; settings, progress)
    payload = (; start, indices=kernels.indices, dtype=T === Float32 ? "float32" : "float64",
        kind=string(kind), values=String.(collect(values)),
        streaming=true, state_spec=warmuphmc_state_spec(method, prepared.prototype),
        names=String.(coordinate_names(rk.model.layout)),
        cells=brm_cells(prepared.rows), centering_options=prepared.centering_options, check)
    # Preserve the native checkpoint even if subsequent emission fails.
    open(joinpath(dir, "native-check.json"), "w") do io
        JSON.print(io, json_rows(payload))
    end
    if emit
        method_source = with_progress(progress; description="Emit method") do _
            jax_source(method, warmuphmc_carried(method))
        end
        density = with_progress(progress; description="Emit model density") do _
            jax_source(rk.model, rk_bound_plan(rk); values=Tuple(Symbol.(collect(values))), float_type=T)
        end
        write(joinpath(dir, "method.py"), method_source)
        write(joinpath(dir, "model.py"), string(density))
        payload = merge(payload, (; inputs=rk_bound_data(rk, density)))
        open(joinpath(dir, "export.json"), "w") do io
            JSON.print(io, json_rows(payload))
        end
    end
    (; prepared..., payload)
end

function export_brm_warmuphmc(dir, rk, start, emit, progress, prepared, ::Type{T}, values;
        checkpoint=brm_checkpoint_settings()) where {T}
    (; method, prototype, rows) = prepared
    check = brm_warmuphmc_checkpoint(prepared, start; settings=checkpoint, progress)
    settings = (; (n => getproperty(prototype, n) for n in (:n_draws, :segment_evaluations,
        :segment_length, :recording_target, :stepsize_adaptation_limit, :target_acceptance,
        :max_depth, :variance_cond_target, :max_divergent_fraction, :max_windows,
        :window_budget))..., halo=String(warmuphmc_halo(prototype)),
        centering=String(warmuphmc_centering(prototype)))
    payload = (; start, indices=prepared.kernels.indices, dtype=T === Float32 ? "float32" : "float64",
        kind="warmuphmc", values=String.(collect(values)), streaming=true,
        names=String.(coordinate_names(rk.model.layout)), cells=brm_cells(rows),
        (isempty(brm_states(rows)) ? (;) : (; initial_control=prototype.control, n_states=length(rows.chains)))...,
        centering_options=prepared.centering_options, segment_length=prototype.segment_length,
        settings, state_spec=warmuphmc_state_spec(method, prototype), check)
    open(joinpath(dir, "native-check.json"), "w") do io
        JSON.print(io, json_rows(payload))
    end
    if emit
        method_source = with_progress(progress; description="Emit method") do _
            jax_source(method, warmuphmc_carried(method))
        end
        density = with_progress(progress; description="Emit model density") do _
            jax_source(rk.model, rk_bound_plan(rk); values=Tuple(Symbol.(collect(values))), float_type=T)
        end
        write(joinpath(dir, "method.py"), method_source)
        isempty(prepared.kernels.indices) || write(joinpath(dir, "centering.py"), jax_kernels((; map=prepared.map_kernels.map, inverse=prepared.map_kernels.from_model)))
        write(joinpath(dir, "model.py"), string(density))
        payload = merge(payload, (; inputs=rk_bound_data(rk, density)))
        open(joinpath(dir, "export.json"), "w") do io
            JSON.print(io, json_rows(payload))
        end
    end
    (; prepared..., payload)
end

"""
    export_brm_method(dir, rk; kind, streaming=false, float_type=Float64, values=())

Write `model.py`, `method.py`, `export.json` and, for centring, `centering.py`
to `dir`. The caller chooses `kind`; there is no default. `kind = :warmuphmc`
exports WarmupHMC's warm-up (`warmuphmc_method`). Active `cdar` walks
(`fields=true`) use BRM 0.3.116's level frame and starting controls unless
`cdar_coordinates=:innovations` is requested. The method starts
at fixed centring controls, for a model with or without centring cells; its
`warmuphmc = (; n_draws, segment_length, ...)` settings go to
`warmuphmc_prototype`, whose halo is online (no halo rows) unless the settings
ask for `centering=:adapt` or `halo=:ring`. `kind = :fixed_dense` uses evaluation-stepped
NUTS with per-chain window adaptation and a shared dense sampling metric. `float_type` sets the precision of the emitted model, kernels and
method (`export.json["dtype"]`); the native reference checkpoint stays Float64.
`checkpoint=(; step=1e-5, atol=1e-4, rtol=1e-4)` sets the central-difference
step and slope tolerances for the four directional gradient checks. Supply
individual fields to override their defaults. The native and emitted JSON
record the effective settings and the measured slopes under `check`. A failed
check reports both slopes of every direction and, for each, the difference at
steps from 1e-2 to 1e-7, which is what a step and tolerances are chosen from.
`values` names model quantities the module's `constrain` also returns, for a
consumer's predictions; they are listed in `export.json["values"]`.
"""
function export_brm_method(dir, rk; start=brm_start(rk, (;); base=:prior_median),
        emit=true, progress=:state, streaming=false, kind=nothing,
        float_type=Float64, values=(), hsgp=true, hsgp_levels=false, fields=false, cdar_coordinates=nothing,
        warmuphmc=(;), checkpoint=(;))
    brm_method_kind(kind)
    mkpath(dir)
    snapshot = nothing
    try
        with_progress(progress; description="BRM centering export") do root
            snapshot = snapshot_progress(root, get(ENV, "KB_PROGRESS_FILE", joinpath(dir, "export.progress")))
            export_brm_method_body(dir, rk, start, emit, root; streaming, kind, float_type, values,
                hsgp, hsgp_levels, fields, cdar_coordinates, warmuphmc, checkpoint)
        end
    finally
        snapshot === nothing || close(snapshot)
    end
end
