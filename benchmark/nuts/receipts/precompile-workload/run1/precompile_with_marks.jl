# The builder has one compiled copy for every kernel (`_julia_names`), which a
# package image can hold: a fresh process then builds its first driver without
# compiling ReactiveKernelMethods or the ReactiveKernels code it calls. This
# workload builds one small driver with each kind of statement and result. It
# runs no driver, whose code belongs to its own method.
using PrecompileTools: @setup_workload, @compile_workload

# A first NUTS in a fresh process. The builders of the NUTS method, of its
# resolved program, of its compiled driver and of its JAX text are the same code
# for every target, so a package image can hold them compiled. This block goes
# through a first use on a small closed target with a fixed key: the method, its
# program, its driver and one transition under both stopping rules, the JAX text
# with a diagonal and a dense metric, an adapting segment as a prepared method
# and as a kernel, and the JAX text of the warm-up. It needs no Python and
# writes no file. It comes before the workload below, and it empties the two
# tables it fills.
@kernel _precompile_gaussian(position, control) = begin
    logdensity = -dot(position, control .* position) / 2
    gradient = -(control .* position)
end

function _precompile_filled!(gradient, position, control)
    gradient .= .-position
    -sum(abs2, position) / 2
end

_precompile_destination(x::AbstractArray) = similar(x)
_precompile_destination(x::Union{Tuple,NamedTuple}) = map(_precompile_destination, x)
_precompile_destination(x) = nothing

const _PC_CLOCK = Ref(time_ns())  # _pc_
function _pc_mark(label)  # _pc_
    seconds = (time_ns() - _PC_CLOCK[]) / 1e9  # _pc_
    path = get(ENV, "RKM_PRECOMPILE_TRACE", "")  # _pc_
    isempty(path) || open(io -> println(io, label, ' ', round(seconds; digits=3)), path, "a")  # _pc_
    _PC_CLOCK[] = time_ns()  # _pc_
end  # _pc_
_pc_fail(label, err) = _pc_mark("FAILED_" * label * " " * replace(first(sprint(showerror, err), 300), '\n' => ' '))  # _pc_
_pc_mark("definitions")  # _pc_

@setup_workload begin
    q = [-0.4, 0.1, 0.3]
    d = length(q)
    value = -sum(abs2, q) / 2
    black_box = BlackBoxKernel(:eval; native=NativeBinding((q, control) -> (-sum(abs2, q) / 2, -q)),
        jax=JAXBinding("rkm_nuts", "value_gradient"))
    outputs = (:position, :logdensity, :gradient, :n_states, :diverged)
    @compile_workload begin
        for rule in (:dynamichmc, :blackjax)
            try  # _pc_
            method = reactive_nuts_method(; value_and_gradient=black_box, rule)
            _pc_mark("nuts_$(rule)_method")  # _pc_
            prototypes = reactive_nuts_prototypes(method; key=UInt64(97), position=q, control=0.0,
                step_size=0.25, inverse_mass=ones(d), max_depth=3, logdensity=value, gradient=-q)
            inputs = nuts_inputs(method)
            program = resolve_method(method; valid=inputs, outputs)
            _pc_mark("nuts_$(rule)_resolve")  # _pc_
            workspace = prepare_julia(program, prototypes; gradient=:eval)
            _pc_mark("nuts_$(rule)_prepare")  # _pc_
            arguments = resolved_inputs(NamedTuple{inputs}(prototypes),
                (; key=UInt64(98), position=q, logdensity=value, gradient=-q))
            transition!(workspace, map(n -> _precompile_destination(prototypes[n]), outputs),
                _precompile_filled!; inputs=arguments)
            _pc_mark("nuts_$(rule)_transition")  # _pc_
            catch err; _pc_fail("nuts_$rule", err); end  # _pc_
        end
        for metric in (:diagonal, :dense)
            try  # _pc_
            jax_nuts_source(reactive_nuts_method(; value_and_gradient=black_box, rule=:blackjax, metric))
            _pc_mark("jax_nuts_$metric")  # _pc_
            catch err; _pc_fail("jax_nuts_$metric", err); end  # _pc_
        end
        try  # _pc_
        target = PureKernel(_precompile_gaussian; have=(:position, :control), want=(:logdensity, :gradient))
        method = nuts_segment_method(; value_and_gradient=target, rule=:dynamichmc)
        _pc_mark("segment_method")  # _pc_
        entry = (; variates=nuts_variates(20261223, 1, 2, d, 2), position=q, logdensity=value, gradient=-q,
            step_size=0.25, inverse_mass=ones(d), adaptation=dual_averaging_state(0.25), control=ones(d),
            n_transitions=2, max_depth=2, divergence_threshold=1000.0)
        inputs, results = nuts_segment_inputs(method), nuts_segment_outputs(method)
        program = resolve_method(method; valid=inputs, outputs=results)
        prototypes = nuts_segment_prototypes(method; entry...)
        _pc_mark("segment_resolve")  # _pc_
        workspace = prepare_julia(program, prototypes)
        _pc_mark("segment_prepare")  # _pc_
        transition!(workspace, map(n -> _precompile_destination(prototypes[n]), results), nothing;
            inputs=map(n -> prototypes[n], inputs))
        _pc_mark("segment_first")  # _pc_
        kernel = nuts_segment_kernel(method; entry...)
        _pc_mark("segment_kernel")  # _pc_
        invoke_kernel(kernel, map(n -> entry[n], kernel.have)...)
        _pc_mark("segment_kernel_first")  # _pc_
        catch err; _pc_fail("segment", err); end  # _pc_
        try  # _pc_
        warmup = warmuphmc_method(; value_and_gradient=BlackBoxKernel(:value_and_gradient;
                native=NativeBinding((q, control) -> (-sum(abs2, q) / 2, -q))),
            prototype=warmuphmc_prototype(Float64, d; n_draws=1000, segment_evaluations=256, segment_length=64,
                max_tree_depth=8))
        _pc_mark("warmup_method")  # _pc_
        jax_source(warmup, warmuphmc_carried(warmup))
        _pc_mark("warmup_text")  # _pc_
        catch err; _pc_fail("warmup", err); end  # _pc_
    end
    # `nuts_variates` keeps its prepared kernel and the one-leaf entry keeps its
    # layouts: a session makes both again where it needs them.
    _NUTS_VARIATES[] = nothing
    lock(() -> empty!(_ADVANCE_EXAMPLES), _ADVANCE_EXAMPLES_LOCK)
    _pc_mark("emptied")  # _pc_
end

@traceable _precompile_record(x, n) = (x .* 2.0, n + 1)

@kernel _precompile_state(x, M, bank, slot, n, flag, target) = begin
    scaled = 2 .* M
    energy = dot(x, x) / 2
    product = M * x
    evaluation = target(x)
    logdensity = evaluation[1]
    gradient = evaluation[2]
end

@kernel _precompile_step!(s, size; limit) = begin
    a = s.x .* 0.5 .+ size
    b = exp.(s.x) .- s.x
    c = sum(a) + s.energy
    d = _precompile_record(s.x, s.n)
    e = d[1] .+ d[2]
    if c > limit
        s.x = a .* c
        f = sqrt(abs(c)) + 1.0
        s.M = s.scaled .* f
    else
        s.x = b .- a
    end
    s.bank[:, s.slot] = s.x
    column = s.bank[:, s.slot]
    for i in 1:s.n
        g = s.x .* 0.9 .+ e ./ (1.0 + i)
        s.x = g .- 0.1 .* s.product
    end
    while s.n < 3 && c < limit
        s.n = s.n + 1
        c = c + s.logdensity
    end
    s.x = s.x .+ size .* s.gradient .+ column
    s.flag = s.energy < c && !s.flag
    return c
end

@setup_workload begin
    target = BlackBoxKernel(:target; native=NativeBinding(x -> (-sum(abs2, x) / 2, -x)))
    inputs = (; x=[1.0, 2.0], M=[1.0 0.5; 0.5 2.0], bank=zeros(2, 3), slot=1, n=2, flag=false,
        size=0.1, limit=10.0)
    hints = (; d=(zeros(2), 1), evaluation=(0.0, zeros(2)))
    @compile_workload begin
        transition = compile_state_transition(_precompile_state, _precompile_step!, inputs;
            outputs=(:x, :M, :bank, :n, :flag, :c), bindings=(; target), hints)
        prepare_julia(transition)
        prepare_julia(transition.program, transition.prototypes; gradient=:target, data=(:limit,))
    end
end
_pc_mark("existing_workload")  # _pc_
