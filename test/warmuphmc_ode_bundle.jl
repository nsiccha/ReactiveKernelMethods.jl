# Write warmuphmc exports of a model whose density solves an ODE, in Float32
# and Float64, for test/warmuphmc_ode_bundle.py.
# Usage: julia --project=test test/warmuphmc_ode_bundle.jl DIR
# The model module is ReactiveKernelsPPL's own emission, as `export_brm_method`
# writes it; nothing here solves the ODE natively, so no solver package loads.
using ReactiveKernels, ReactiveKernelsPPL, ReactiveKernelMethods, JSON

# First-order decay from y0, read at the last time of ts.
_ode_decay(t, y, k) = -k .* y
_ode_last(k, y0, ts) = rk_ode_rk45_tol(_ode_decay, [y0], 0.0, ts, 1e-6, 1e-6, 10^4, k)[end, 1]

const ODE_BUNDLE_MODEL = @rkppl begin
    logk ~ Normal(-1, 1)
    sigma ~ Exponential(1)
    @plate for i in eachindex(y)
        y[i] ~ Normal(_ode_last(exp(logk), y0[i], ts), sigma)
    end
end

function write_ode_bundle(directory; float_type::Type{T}=Float32, settings...) where {T}
    mkpath(directory)
    data = (; y0=[1.0, 2.0, 1.5], ts=[0.5, 1.0, 2.0], y=[0.4, 0.7, 0.6])
    plan = ODE_BUNDLE_MODEL(; y0=data.y0, ts=data.ts) | (; data.y)
    built = build_kernel(plan)
    dimension = built.layout.total
    target = BlackBoxKernel(:value_and_gradient;
        native=NativeBinding((q, control) -> throw(ArgumentError("this export runs in JAX only"))))
    prototype = warmuphmc_prototype(T, dimension; settings...)
    method = warmuphmc_method(; value_and_gradient=target, prototype)
    write(joinpath(directory, "method.py"), jax_source(method, warmuphmc_carried(method)))
    model = jax_source(built, plan; float_type=T)
    write(joinpath(directory, "model.py"), string(model))
    inputs = first.(only(f for f in model.functions if f.name == "prepare_data").inputs)
    payload = Dict("kind" => "warmuphmc", "names" => String.(coordinate_names(built.layout)),
        "start" => fill(0.1, dimension), "dtype" => T === Float32 ? "float32" : "float64", "indices" => Int[],
        "inputs" => Dict(String(name) => getproperty(data, Symbol(name)) for name in inputs),
        "segment_length" => prototype.segment_length,
        "settings" => merge(Dict{String,Any}(String(k) => getproperty(prototype, k) for k in (:n_draws,
            :segment_evaluations, :segment_length, :recording_target, :stepsize_adaptation_limit,
            :max_depth, :window_budget)), Dict("halo" => String(warmuphmc_halo(prototype)))),
        "state_spec" => warmuphmc_state_spec(method, prototype))
    open(io -> JSON.print(io, payload), joinpath(directory, "export.json"), "w")
    directory
end

if abspath(PROGRAM_FILE) == @__FILE__
    for T in (Float32, Float64)
        write_ode_bundle(joinpath(only(ARGS), string(T)); float_type=T, n_draws=200, segment_evaluations=128,
            segment_length=64, max_tree_depth=8)
    end
end
