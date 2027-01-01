module DirectJAX

using Test, Random, LinearAlgebra, ReactiveKernelMethods
import ReactiveKernelsJAX
using ReactiveKernels: @kernel

@kernel direct_target(position::Vector{Float64}, control::Vector{Float64}) = begin
    logdensity = -dot(position, control .* position) / 2
    gradient = -(control .* position)
end
const TARGET = PureKernel(direct_target; have=(:position, :control), want=(:logdensity, :gradient),
    types=(position=Vector{Float64}, control=Vector{Float64}))

literal(x::Union{Bool,Integer}) = x isa Bool ? (x ? "True" : "False") : string(x)
literal(x::AbstractFloat) = isfinite(x) ? repr(Float64(x)) : "float('$(isnan(x) ? "nan" : x > 0 ? "inf" : "-inf")')"
literal(x::Tuple) = "(" * join((literal(v) * "," for v in x), " ") * ")"
literal(x::AbstractArray{T}) where {T} = "np.array([" * join(literal.(vec(permutedims(x, ndims(x):-1:1))), ", ") *
    "], dtype=np.$(T === Bool ? "bool_" : T === Int ? "int64" : "float64")).reshape($(size(x)))"
dictionary(x::NamedTuple) = "{" * join(("$(repr(String(k))): $(literal(v))" for (k, v) in pairs(x)), ", ") * "}"

# `jax_source(method)` keeps a flag beside every value and runs the method as
# it is written. NUTS copies records, leaves a loop early and starts from a
# density that is cached or not, so it uses every instruction of that form.
@testset "the direct JAX module of NUTS equals the native transition" begin
    methods = [(rule, record) => reactive_nuts_method(; value_and_gradient=TARGET, rule,
        record_leaves=record, randomness=nuts_randomness(:injected))
        for (rule, record) in ((:dynamichmc, true), (:stan, false), (:blackjax, false))]
    @testset "$rule is emitted" for ((rule, record), method) in methods
        @test ReactiveKernelMethods._without_unread_values(method) === method.graph
        @test occursin("_copy_fields", jax_source(method))
    end
    python = get(ENV, "RK_JAX_PYTHON", "")
    if isempty(python)
        @test_skip "set RK_JAX_PYTHON to run the direct modules"
    else
        mktempdir() do dir
            for ((rule, record), method) in methods
                write(joinpath(dir, "direct_$rule.py"), jax_source(method))
                open(joinpath(dir, "cases_$rule.py"), "w") do io
                    println(io, "import numpy as np\nCASES = [")
                    # The step sizes give a full tree, trees that turn and a divergence.
                    for (seed, step_size) in ((1, 0.1), (2, 0.9), (3, 1.4), (4, 40.0))
                        rng, d, depth = Xoshiro(seed), 2, 3
                        key = (randn(rng, d), rand(rng, Bool, depth), rand(rng, 2^depth - 1), rand(rng, depth))
                        entry = (; key, position=[0.3, -0.4], control=[1.0, 2.0], step_size,
                            inverse_mass=[1.0, 0.5], max_depth=depth)
                        prototypes = reactive_nuts_prototypes(method; entry...)
                        values = NamedTuple(q.name => prototypes[q.name] for q in method.graph.quantities
                            if isnothing(q.kernel))
                        state = reactive_nuts_state(method; entry...)
                        run!(state, method)
                        expected = NamedTuple{nuts_outputs(method)}(map(n -> read!(state, n), nuts_outputs(method)))
                        println(io, "    (", dictionary(values), ", ", dictionary(expected), "),")
                    end
                    println(io, "]")
                end
            end
            @test success(pipeline(`$python $(joinpath(@__DIR__, "direct_jax.py")) $dir`; stdout, stderr))
        end
    end
end

end
