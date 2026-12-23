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
