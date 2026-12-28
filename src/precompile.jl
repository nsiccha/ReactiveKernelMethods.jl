# The builder has one compiled copy for every kernel (`_julia_names`), which a
# package image can hold: a fresh process then builds its first driver without
# compiling ReactiveKernelMethods or the ReactiveKernels code it calls. This
# workload builds one small driver with each kind of statement and result. It
# runs no driver, whose code belongs to its own method.
#
# The same holds for a method as one kernel (`resolved_kernel`): the converter
# and the code of ReactiveKernels' method form that it calls are compiled once
# for every method. The workload builds the kernel of one small closed method
# with each kind of step, and prepares no such kernel. The kernels it made
# callees of are not kept: the image holds no prepared kernel of the workload.
using PrecompileTools: @setup_workload, @compile_workload
using Preferences: @load_preference

# A first NUTS in a fresh process. The builders of the NUTS method, of its
# resolved program, of its compiled driver and of its JAX text are the same
# code for every target, so the package image can hold them compiled. This
# block goes through a first use on a small closed target with a fixed key:
# the method, its program, its driver and one transition under both stopping
# rules, the JAX text with a diagonal and a dense metric, an adapting segment
# as a prepared method and the warm-up method with its JAX text. It needs no
# Python and writes no file. It comes before the workload below, and it
# empties the two tables it fills: the prepared kernel of `nuts_variates`, and
# the lists of inputs that `nuts_inputs` and its like keep, each with a
# schedule (`_NUTS_ENTRIES`, nuts_state.jl). A list is found again by the
# vectors of its method, which are of the process that built the image, so in
# an image no method could ever take one of them.
#
# Installed copies precompile Julia sampling. Generating JAX text accounts
# for most of the build's memory and needs an explicit opt-in. A checkout
# or unpacked source tree may rebuild on every edit or job, so it defaults
# to the small driver below. PrecompileTools' `precompile_workload = false`
# skips both blocks, even with `nuts_workload = true`.

"""Whether this image ran the Julia sampler workload."""
const _NUTS_WORKLOAD = Ref(false)
"""Whether the sampler workload also generated JAX code."""
const _NUTS_JAX_WORKLOAD = Ref(false)

"""The package's preference `nuts_workload`, or `nothing` where no environment sets it."""
_nuts_preference() = @load_preference("nuts_workload", nothing)

function _precompile_nuts(setting, root, depots=DEPOT_PATH)
    setting === true && return :full
    setting === false && return :none
    setting === nothing || throw(ArgumentError(
        "the preference `nuts_workload` of ReactiveKernelMethods is `true` or `false`, not $(repr(setting))"))
    ispath(joinpath(root, ".git")) && return :none
    # Julia looks for a five-character version slug (four in older depots).
    # Compare directories by identity so relative and symlinked depots work.
    root = abspath(root)
    occursin(r"^[A-Za-z0-9]{4,5}\z", basename(root)) || return :none
    for depot in depots
        samefile(dirname(root), joinpath(depot, "packages", "ReactiveKernelMethods")) && return :julia
    end
    :none
end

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

@setup_workload let workload = _precompile_nuts(_nuts_preference(), dirname(@__DIR__))
    if workload !== :none
        let q = [-0.4, 0.1, 0.3], d = length(q), value = -sum(abs2, q) / 2,
                black_box = BlackBoxKernel(:eval; native=NativeBinding((q, control) -> (-sum(abs2, q) / 2, -q)),
                    jax=JAXBinding("rkm_nuts", "value_gradient"))
            @compile_workload begin
                # The call that `examples/samplers/nuts.jl` shows, statement for statement and
                # with its keywords in its order, under both stopping rules. An image holds
                # compiled code for the exact types of a call. Those of a transition are the
                # workspace's type and the tuples of its destinations and inputs, and the
                # workspace's type takes the stopping rule, the metric, the control's type and
                # the list of outputs. So this is the example's shape: no control (`()`), a
                # `UInt64` key, the diagonal metric and every output of `nuts_outputs`. A call
                # of another shape has its transition compiled in the session. The numbers of
                # coordinates and of doublings are values of a workspace and not in its type:
                # the 3 and 3 here stand for any.
                for rule in (:dynamichmc, :blackjax)
                    method = reactive_nuts_method(; value_and_gradient=black_box, rule)
                    prototypes = reactive_nuts_prototypes(method; position=q, logdensity=value,
                        gradient=-q, inverse_mass=ones(d), step_size=0.25, max_depth=3,
                        key=UInt64(97), control=())
                    inputs, outputs = nuts_inputs(method), nuts_outputs(method)
                    program = resolve_method(method; valid=inputs, outputs)
                    workspace = prepare_julia(program, prototypes; gradient=:eval)
                    destinations = map(outputs) do name
                        x = prototypes[name]
                        x isa AbstractArray ? similar(x) : nothing
                    end
                    # The call a user makes: the function handed over as itself. `transition!`
                    # binds it and runs the transition through a handle that is of one type for
                    # every target, so what is compiled here is what a user's function runs. The
                    # call is dispatched at run time here, as at the top level of a user's script,
                    # and the method it reaches is marked not to be compiled for the function's
                    # type: the entry is the one for any function, not one for `_precompile_filled!`.
                    template = NamedTuple{inputs}(prototypes)
                    NamedTuple{outputs}(transition!(workspace, destinations, _precompile_filled!;
                        inputs=Tuple(template)))
                    # A chain's further transitions, as the README writes them: the entry values
                    # with the moving state replaced. The tuple has the type of the one above.
                    # This one goes through a handle that the caller keeps, which is the call of
                    # every text written for 0.1.95 and of a caller who alternates between targets.
                    bound = bind_julia_oracle(workspace, _precompile_filled!)
                    transition!(workspace, destinations, bound; inputs=resolved_inputs(template,
                        (; key=UInt64(98), position=q, logdensity=value, gradient=-q)))
                end
                if workload === :full
                    for metric in (:diagonal, :dense)
                        jax_nuts_source(reactive_nuts_method(; value_and_gradient=black_box, rule=:blackjax, metric))
                    end
                end
                let target = PureKernel(_precompile_gaussian; have=(:position, :control),
                        want=(:logdensity, :gradient))
                    method = nuts_segment_method(; value_and_gradient=target, rule=:dynamichmc)
                    inputs, results = nuts_segment_inputs(method), nuts_segment_outputs(method)
                    program = resolve_method(method; valid=inputs, outputs=results)
                    prototypes = nuts_segment_prototypes(method; variates=nuts_variates(20261223, 1, 2, d, 2),
                        position=q, logdensity=value, gradient=-q, step_size=0.25, inverse_mass=ones(d),
                        adaptation=dual_averaging_state(0.25), control=ones(d), n_transitions=2, max_depth=2,
                        divergence_threshold=1000.0)
                    workspace = prepare_julia(program, prototypes)
                    transition!(workspace, map(n -> _precompile_destination(prototypes[n]), results), nothing;
                        inputs=map(n -> prototypes[n], inputs))
                end
                if workload === :full
                    prototype = warmuphmc_prototype(Float64, d; n_draws=1000, segment_evaluations=256,
                        segment_length=64, max_tree_depth=8)
                    warmup = warmuphmc_method(; prototype, value_and_gradient=BlackBoxKernel(:value_and_gradient;
                        native=NativeBinding((q, control) -> (-sum(abs2, q) / 2, -q))))
                    jax_source(warmup, warmuphmc_carried(warmup))
                    _NUTS_JAX_WORKLOAD[] = true
                end
            end
        end
        # `nuts_variates` keeps its prepared kernel: a session makes it again at
        # its first call.
        _NUTS_VARIATES[] = nothing
        # Drop the schedules of the two transitions, the segment and any JAX
        # texts. No method of a session is one of theirs.
        lock(() -> empty!(_NUTS_ENTRIES), _NUTS_ENTRIES_LOCK)
        _NUTS_WORKLOAD[] = true
    end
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

@kernel _precompile_spring(q, stiffness) = begin
    energy = stiffness * q * q / 2
    force = -stiffness * q
end
@kernel _precompile_add(x, delta) = begin
    result = x + delta
end
@kernel _precompile_scale(row, scale) = begin
    result = row .* scale
end
@kernel _precompile_under(x, limit) = begin
    result = x < limit
end

# A method with two results kept under one name and read through their fields,
# a counted loop that reads and replaces a row, a literal, a loop with a test,
# and a branch that swaps two values.
function _precompile_method()
    spring = PureKernel(_precompile_spring; have=(:q, :stiffness), want=(:energy, :force))
    add = PureKernel(_precompile_add; have=(:x, :delta), want=:result)
    scale = PureKernel(_precompile_scale; have=(:row, :scale), want=:result)
    under = PureKernel(_precompile_under; have=(:x, :limit), want=:result)
    graph = MethodGraph(Quantity[Quantity(n) for n in (:bank, :q, :stiffness, :count, :limit, :take, :joint,
        :force, :energy, :row, :i, :tries, :running)])
    pass = ResolvedSequence(
        ResolvedCall((:force,), _tuple_part(2), (:joint,)),
        ResolvedCall((:q,), add, (:q, :force)),
        ResolvedCall((:row,), _ReadSlice{1}(1), (:bank, :i)),
        ResolvedCall((:row,), scale, (:row, :q)),
        ResolvedCall((:bank,), _ReplaceSlice{1}(1), (:bank, :i, :row)),
        ResolvedCall((:joint,), spring, (:q, :stiffness)))
    again = ResolvedWhile(ResolvedSequence(ResolvedCall((:running,), under, (:energy, :limit))), :running,
        ResolvedSequence(ResolvedCall((:energy,), add, (:energy, :stiffness)),
            ResolvedCall((:tries,), add, (:tries, :count))),
        (:energy, :tries))
    swap = ResolvedIf(:take, ResolvedSequence(ResolvedPublish((:q, :energy), (:energy, :q))), ResolvedSequence(),
        (:q, :energy))
    ResolvedMethod(graph, (:bank, :q, :stiffness, :count, :limit, :take), (:bank, :energy, :q, :tries),
        ResolvedSequence(
            ResolvedCall((:joint,), spring, (:q, :stiffness)),
            ResolvedRepeat(:count, :i, pass, (:bank, :q, :joint)),
            ResolvedCall((:energy,), _tuple_part(1), (:joint,)),
            ResolvedConst(:tries, 0),
            again,
            swap))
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
        resolved_kernel(_precompile_method(),
            (; bank=zeros(2, 3), q=0.0, stiffness=1.0, count=2, limit=1.0, take=true))
    end
    # The callees of the package's own kernels are made again where a session
    # needs them.
    lock(() -> empty!(_OWN_CALLEES), _OWN_CALLEES_LOCK)
    lock(() -> empty!(_TUPLE_PARTS_PAST), _TUPLE_PARTS_LOCK)
end
