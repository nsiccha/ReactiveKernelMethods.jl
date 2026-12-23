# Generate the JAX text of the NUTS transition (both metrics) and of the WarmupHMC warm-up
# for a 100-dimensional Gaussian, and time each step. Run in a fresh process:
#
#   julia --startup-file=no -t1 --project=<env> benchmark/nuts/emit_jax.jl <output directory>
#
# Writes the modules `examples/emit_nuts.jl` names, `warmup.py`, `warmup_spec.json` (the
# chain state's description for `rkm_warmuphmc.warmuphmc_state`) and `emit.json` with the
# seconds of every stage, wall time since the previous one.
const CLOCK = Ref(time_ns())
const STAGES = Pair{String,Float64}[]
function stage(label)
    seconds = (time_ns() - CLOCK[]) / 1e9
    push!(STAGES, label => seconds)
    println("STAGE emit ", label, ' ', round(seconds; digits=4))
    flush(stdout)
    CLOCK[] = time_ns()
end

using ReactiveKernelMethods
import JSON
stage("load_package")
include(joinpath(@__DIR__, "..", "..", "examples", "emit_nuts.jl"))
const OUT = mkpath(ARGS[1])

sizes = Dict{String,Int}()
for metric in (:diagonal, :dense)
    path = emit_nuts(OUT; metric, float_type=Float64)
    sizes[basename(path)] = filesize(path)
    stage("nuts_$(metric)_text")
end
emit_nuts(mktempdir(); metric=:diagonal, float_type=Float64)
stage("nuts_diagonal_text_again")

d = 100
target = BlackBoxKernel(:value_and_gradient; native=NativeBinding((q, control) -> (-sum(abs2, q) / 2, -q)))
proto = warmuphmc_prototype(Float64, d; n_draws=1000, segment_evaluations=256, segment_length=64, max_tree_depth=8)
method = warmuphmc_method(; value_and_gradient=target, prototype=proto)
stage("warmup_method")
carried = warmuphmc_carried(method)
write(joinpath(OUT, "warmup.py"), jax_source(method, carried))
sizes["warmup.py"] = filesize(joinpath(OUT, "warmup.py"))
stage("warmup_text")
write(joinpath(OUT, "warmup.py.again"), jax_source(method, carried))
rm(joinpath(OUT, "warmup.py.again"))
stage("warmup_text_again")
open(joinpath(OUT, "warmup_spec.json"), "w") do io
    JSON.print(io, warmuphmc_state_spec(method, proto))
end
stage("warmup_state_spec")
open(joinpath(OUT, "emit.json"), "w") do io
    JSON.print(io, Dict("stages" => [Dict("label" => l, "seconds" => s) for (l, s) in STAGES],
        "bytes" => sizes, "lines" => Dict(f => countlines(joinpath(OUT, f)) for f in keys(sizes)),
        "load" => collect(Sys.loadavg())), 2)
end
