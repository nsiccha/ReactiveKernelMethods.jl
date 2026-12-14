# The builder has one compiled copy for every kernel (`_julia_names`), which a
# package image can hold: a fresh process then builds its first driver without
# compiling ReactiveKernelMethods or the ReactiveKernels code it calls. This
# workload builds one small driver with each kind of statement and result. It
# runs no driver, whose code belongs to its own method.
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
