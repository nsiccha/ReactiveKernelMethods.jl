# Standalone joint check with the data-free JAX quorum repair. This uses
# jax_source(q), whose initializer needs *all* source quantities of q.
module WarmupHMCReflectionQuorum
using ReactiveKernelMethods, JSON, Test
import ReactiveKernelsJAX
import ReactiveKernelMethods as RKM
include("warmuphmc_targets.jl")

# The stateful emitter also holds intermediate records of the step-size
# rule, which the carried emitter leaves local to the round.
source(x) = RKM._whmc_spec_value(x)
source(x::NamedTuple) = (; kind="record", fields=map(source, x))
source(x::Tuple) = (; kind="tuple", fields=map(source, x))

mktempdir() do directory
    p = warmuphmc_prototype(Float64, 2; max_reflections=1, n_draws=8, n_evaluations=1,
        recording_target=4, segment_evaluations=1, segment_length=8, max_tree_depth=1)
    q = warmuphmc_method(; prototype=p, value_and_gradient=gaussian_target(ScaledGaussian(ones(2))))
    values = merge(RKM._whmc_workspace(q), p, (; position=[0.3, -0.4], inverse_mass=ones(2)))
    spec = [merge((; name=String(x.name)), source(values[x.name]))
        for x in q.method.graph.quantities if isnothing(x.kernel)]
    write(joinpath(directory, "method.py"), jax_source(q; runtime_checks=:checkify))
    write(joinpath(directory, "spec.json"), JSON.json(spec))
    script = joinpath(@__DIR__, "warmuphmc_reflections.py")
    python = ENV["RK_JAX_PYTHON"]
    @test success(pipeline(`$python -B $script $directory stateful`; stdout, stderr))
end
end
