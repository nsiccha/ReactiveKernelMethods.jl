# Seconds to build a NUTS method with its program and JAX text, and a warm-up method with
# its JAX text, in a session that has built each once: the least of five. Prints the size
# and a hash of each text, so that two source states can be told to emit the same.
#
#   julia --startup-file=no -t1 --project=<env> benchmark/nuts/time_builders.jl
using ReactiveKernelMethods
# Before 0.1.103 the package loads the JAX printer itself, and an environment of
# such a version need not name it.
if pkgversion(ReactiveKernelMethods) >= v"0.1.103"
    import ReactiveKernelsJAX
end

gaussian(q, control) = (-sum(abs2, q) / 2, -q)
const TARGET = BlackBoxKernel(:eval; native=NativeBinding(gaussian), jax=JAXBinding("rkm_nuts", "value_gradient"))
const WARMUP_TARGET = BlackBoxKernel(:value_and_gradient; native=NativeBinding(gaussian))
const PROTOTYPE = warmuphmc_prototype(Float64, 100; n_draws=1000, segment_evaluations=256, segment_length=64,
    max_tree_depth=8)

nuts_method() = reactive_nuts_method(; value_and_gradient=TARGET, rule=:blackjax)
function nuts_program()
    method = nuts_method()
    resolve_method(method; valid=nuts_inputs(method), outputs=(:position, :logdensity, :gradient, :n_states, :diverged))
end
warmup_method() = warmuphmc_method(; value_and_gradient=WARMUP_TARGET, prototype=PROTOTYPE)

const NUTS = nuts_method()
const WARMUP = warmup_method()
const CARRIED = warmuphmc_carried(WARMUP)
builds = (
    "nuts_method" => nuts_method,
    "nuts_program" => nuts_program,
    "nuts_jax_text" => () -> jax_nuts_source(NUTS),
    "warmup_method" => warmup_method,
    "warmup_jax_text" => () -> jax_source(WARMUP, CARRIED),
)
for (name, build) in builds
    built = build()
    seconds = [@elapsed(build()) for _ in 1:5]
    text = built isa AbstractString ? string(" bytes=", sizeof(built), " hash=", string(hash(built); base=16)) :
        name == "nuts_program" ? (shown = sprint(show, MIME"text/plain"(), built);
            string(" bytes=", sizeof(shown), " hash=", string(hash(shown); base=16))) : ""
    println("BUILD ", name, " least=", round(minimum(seconds); digits=4), " all=", join(round.(seconds; digits=4), ' '), text)
end
println("LOAD ", join(Sys.loadavg(), ' '))
