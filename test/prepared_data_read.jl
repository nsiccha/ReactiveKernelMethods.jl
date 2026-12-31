# A model that ReactiveKernels generates keeps its data in a `PreparedData`.
# The fit runners build the target from it inside their compiled programs, so
# its first read (`**prepared` in `python/rkm_bundle.py` and
# `python/rkm_replica.py`) stands in a loop body. With the class of
# ReactiveKernels 0.2.265 and earlier that read kept its values, and the next
# read elsewhere in the program found the tracers of a scope that had ended.
#
# Every other bundle the tests write has a hand-written `model.py` that returns
# a plain dict, so none of them reads a `PreparedData` in a runner. This file
# writes a warm-up export with a generated model and the exchange modules, and
# `prepared_data_read.py` runs the lane runner's round and the replica runner's
# segment on them, each jitted and compiled ahead of time. Small counts, CPU.
#
# The control, tried by hand when this file was written: with the class of
# ReactiveKernels 0.2.265 put into the generated `model.py`, each of the four
# cases fails by itself. The jitted ones stop with JAX's `UnexpectedTracerError`.
# Those compiled ahead of time stop at the call, where the compiled program
# expects more inputs than the arguments it was compiled from.
using Test, JSON, ReactiveKernelMethods, ReactiveKernels
import ReactiveKernelsJAX

@kernel prepared_read_target(position, shift, scale) = begin
    logprior = -sum(position .^ 2) / 2
    loglikelihood = -sum((position .- shift) .^ 2 ./ scale) / 2
    logjacobian = 0 * sum(position)
    logdensity = logprior + loglikelihood
end

"""Write `warmup/` (a warmuphmc export with a generated model) and `exchange/` below `directory`."""
function write_prepared_read_bundles(directory, ::Type{T}=Float64) where {T<:Union{Float32,Float64}}
    model = jax_source(prepared_read_target; have=(:position, :shift, :scale),
        functions=(log_density=:logdensity, log_prior=:logprior, log_likelihood=:loglikelihood,
            log_jacobian=:logjacobian),
        data=(:shift, :scale), types=(position=Vector{T}, shift=Vector{T}, scale=Vector{T}))
    target = BlackBoxKernel(:value_and_gradient;
        native=NativeBinding((q, control) -> throw(ArgumentError("this export runs in JAX only"))))
    # One round of 32 gradient evaluations at depth 3 completes transitions in every chain.
    prototype = warmuphmc_prototype(T, 3; n_draws=16, n_evaluations=128, recording_target=64, max_tree_depth=3,
        segment_evaluations=32, segment_length=16)
    method = warmuphmc_method(; value_and_gradient=target, prototype)
    warmup = mkpath(joinpath(directory, "warmup"))
    write(joinpath(warmup, "method.py"), jax_source(method, warmuphmc_carried(method); runtime_checks=:checkify))
    write(joinpath(warmup, "model.py"), model)
    payload = Dict("kind" => "warmuphmc", "names" => ["x1", "x2", "x3"], "start" => zeros(3),
        "dtype" => T === Float32 ? "float32" : "float64", "indices" => Int[],
        "segment_length" => prototype.segment_length,
        "settings" => ReactiveKernelMethods._warmuphmc_settings(prototype),
        "state_spec" => warmuphmc_state_spec(method, prototype))
    open(io -> JSON.print(io, payload), joinpath(warmup, "export.json"), "w")
    write_replica_exchange(joinpath(directory, "exchange"), T)
    directory
end

@testset "prepared data of a generated model, first read inside the fit runners' loops" begin
    mktempdir() do directory
        write_prepared_read_bundles(directory)
        model = read(joinpath(directory, "warmup", "model.py"), String)
        @test occursin("class PreparedData", model)
        @test all(occursin("def $name(", model)
            for name in ("prepare_data", "log_density", "log_prior", "log_likelihood", "log_jacobian"))
        python = get(ENV, "RK_JAX_PYTHON", "")
        if isempty(python)
            @test_skip "set RK_JAX_PYTHON to run the fit runners on the generated model"
        else
            script = joinpath(@__DIR__, "prepared_data_read.py")
            # rkm_fits imports `treebars`, which ships in Treebars.jl's `python` directory.
            treebars = joinpath(pkgdir(ReactiveKernelMethods.Treebars), "python")
            path = join(filter(!isempty, [treebars, get(ENV, "PYTHONPATH", "")]), ':')
            command = addenv(`$python -B $script $directory`, "JAX_PLATFORMS" => "cpu", "PYTHONPATH" => path)
            @test success(pipeline(command; stdout, stderr))
        end
    end
end
