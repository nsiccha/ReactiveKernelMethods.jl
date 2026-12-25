# Whole compiled transition with an independently allocation-free Gaussian oracle.
using ReactiveKernelMethods, LinearAlgebra, Printf

mutable struct GaussianOracle
    calls::Int
end
function (target::GaussianOracle)(g, q, control)
    target.calls += 1
    g .= .-q
    -dot(q, q) / 2
end

# The numbers of this file are of a transition with the target compiled into it, which
# `transition!` made of a target handed over as itself up to 0.1.95. After 0.1.95 it binds
# such a target, and this form takes `specialize_julia_oracle`.
function warm_transition(ws, destinations, target, args::T) where T
    plain = specialize_julia_oracle(target)
    result = transition!(ws, destinations, plain; inputs=args)
    target.calls = 0
    bytes = @allocated transition!(ws, destinations, plain; inputs=args)
    (; result, bytes, calls=target.calls)
end

function measure_workspace(rule, metric, record; d=8, max_depth=4, float_type::Type{T}=Float64) where T
    target = GaussianOracle(0)
    binding = BlackBoxKernel(:eval; native=NativeBinding((q,c) -> (-dot(q,q)/2, -q)),
        jax=JAXBinding("rkm_nuts", "value_gradient"))
    method = reactive_nuts_method(; rule, metric, float_type, value_and_gradient=binding, record_leaves=record)
    q = collect(range(T(-0.4), T(0.3); length=d))
    mass = metric === :diagonal ? ones(T, d) : Matrix(SymTridiagonal(ones(T, d), fill(T(0.08), d-1)))
    entry = (; position=q, key=UInt64(97), control=zero(T), max_depth, inverse_mass=mass,
        step_size=T(0.25), logdensity=-dot(q,q)/2, gradient=-q)
    state = reactive_nuts_state(method; entry...)
    outputs = nuts_outputs(method)
    program = resolve_method(method, state; outputs)
    prototypes = reactive_nuts_prototypes(method; entry...)
    prep = @timed prepare_julia(program, prototypes; gradient=:eval)
    args = resolved_inputs(program, state)
    dest = map(n -> prototypes[n] isa AbstractArray ? similar(prototypes[n]) : nothing, outputs)
    first_call = @timed transition!(prep.value, dest, specialize_julia_oracle(target); inputs=args)
    measured = warm_transition(prep.value, dest, target, args)
    run!(state, method)
    differences = [name for (name, got) in zip(outputs, measured.result) if !isequal(got, read!(state, name))]
    @assert measured.calls == read!(state, :n_states)
    @printf("%s %s %s record=%s leaves=%d prepare_bytes=%d first_bytes=%d warm_bytes=%d\n",
        T, rule, metric, record, measured.calls, prep.bytes, first_call.bytes, measured.bytes)
    isempty(differences) || println("  native and interpreted values differ for ", join(differences, ", "))
    (; bytes=measured.bytes, differences)
end

if abspath(PROGRAM_FILE) == @__FILE__
    BLAS.set_num_threads(1)
    rows = [measure_workspace(rule, metric, record; float_type=T)
            for T in (Float32, Float64), rule in (:dynamichmc, :blackjax),
                metric in (:diagonal, :dense), record in (false, true)]
    all(r -> isempty(r.differences), rows) || error("one or more native outputs differed from the interpreter")
    all(r -> iszero(r.bytes), rows) || error("one or more full NUTS transitions allocated after warming")
end
