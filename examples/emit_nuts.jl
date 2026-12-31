using ReactiveKernelMethods
import ReactiveKernelsJAX

function emit_nuts(directory; rule=:blackjax, metric=:diagonal, float_type=Float64,
                   randomness=:native, record_leaves=false)
    target = BlackBoxKernel(:eval; native=NativeBinding((q, c) -> error("supply a model target")),
        jax=JAXBinding("rkm_nuts", "value_gradient"))
    method = reactive_nuts_method(; value_and_gradient=target, rule, metric, float_type,
        randomness=nuts_randomness(randomness), record_leaves)
    mkpath(directory)
    name = join(("nuts", rule, metric, lowercase(string(float_type)), randomness,
                 record_leaves ? "leaves" : "summary"), "_")
    path = joinpath(directory, name * ".py")
    write(path, jax_nuts_source(method))
    path
end

if abspath(PROGRAM_FILE) == @__FILE__
    length(ARGS) == 1 || error("usage: julia --project=.local-env examples/emit_nuts.jl OUTPUT_DIRECTORY")
    for T in (Float32, Float64), metric in (:diagonal, :dense)
        println(emit_nuts(only(ARGS); metric, float_type=T))
    end
end
