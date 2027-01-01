module NUTSAdvance
using Test, Random, LinearAlgebra
using ReactiveKernelMethods
import ReactiveKernelsJAX
using ReactiveKernelsCpp
using ReactiveKernels: @kernel
import JSON
const RKM = ReactiveKernelMethods
include("portable_c_host.jl")

include("portable_gaussian.jl")

function example(step_size; D=4, n=16, seed=3, metric=:lowrank, padded=false, threshold=1000.0)
    rng = Xoshiro(seed)
    position, control = [0.2, -0.5, 0.7], [0.5, 1.0, 1.5]
    logdensity, gradient = invoke_kernel(TARGET, position, control)
    variates = (randn(rng, 3, n), rand(rng, Bool, D, n), rand(rng, (1 << D) - 1, n), rand(rng, D, n))
    a = (; variates, position, logdensity, gradient, step_size, inverse_mass=[1.0, 0.8, 1.2], control,
        max_depth=D, divergence_threshold=threshold)
    metric === :diagonal && return a
    U = padded ? zeros(3, 2) : [0.6 0.0; 0.8 0.0; 0.0 0.0]
    (; a..., metric_directions=U, metric_variances=[padded ? 1.0 : 1.6, 1.0])
end

function whole(rule, metric, a, adaptation)
    m = nuts_segment_method(; value_and_gradient=TARGET, rule, metric)
    p = nuts_segment_prototypes(m; a..., adaptation, n_transitions=size(a.variates[1], 2))
    program = resolve_method(m; valid=nuts_segment_inputs(m), outputs=nuts_segment_outputs(m))
    NamedTuple{program.outputs}(run_resolved(program, map(n -> p[n], program.inputs)...))
end

# A fresh tree in the form of the example's metric: a low-rank example carries
# its directions.
metric_of(a) = haskey(a, :metric_directions) ? :lowrank : :diagonal
start(a, rule) = (; a..., tree=nuts_advance_state(a.position, a.max_depth; rule, metric=metric_of(a)), transition=1)
leaf(kernel, a) = invoke_kernel(kernel, map(n -> a[n], kernel.have)...)

# Replay exactly the number of leaves the existing segment visited. A split
# may fall inside a doubling. Only a completion can advance the column or tune.
function replay(kernel, rule, metric, a; adapting=false)
    adaptation = (; dual_averaging_state(a.step_size)..., adapting)
    tune = dual_averaging_rule()
    want = whole(rule, metric, a, adaptation)
    current = start(a, rule)
    original, borrowed = deepcopy(current), current
    for (j, count) in enumerate(want.gradient_counts)
        for i in 1:count
            out = leaf(kernel, current)
            @test out.n_states == i && out.done == (i == count)
            @test typeof(out.tree) === typeof(current.tree)
            current = merge(current, out)
            if out.done
                @test isequal(out.position, want.positions[:, j])
                @test isequal(out.gradient, want.gradients[:, j])
                @test isequal(out.logdensity, want.logdensities[j])
                @test out.diverged == want.divergences[j] && out.depth == want.depths[j]
                @test isequal(out.acceptance_rate, want.acceptance_rates[j])
                step_size, adaptation = invoke_kernel(tune, adaptation, current.step_size,
                    out.acceptance_rate, j, length(want.gradient_counts))
                current = merge(current, (; step_size, transition=j + 1))
            end
        end
    end
    @test isequal(adaptation, want.adaptation) && isequal(current.step_size, want.step_size)
    @test isequal(borrowed, original)
    want
end

# The fields a caller may read by name, under every rule. The other fields of
# the tree follow the sampler's text.
@testset "the tree's public fields, $rule" for rule in (:dynamichmc, :stan, :blackjax)
    d, max_depth = 3, 4
    tree = nuts_advance_state(zeros(d), max_depth; rule, metric=:diagonal)
    flags = (:in_transition,)
    counters = (:n_states, :num_doublings)
    numbers = (:energy0, :weight, :sum_log_accept, :left_logdensity, :right_logdensity,
        :proposal_logdensity, :proposal_energy)
    vectors = (:momentum, :left_position, :left_momentum, :left_gradient,
        :right_position, :right_momentum, :right_gradient,
        :proposal_position, :proposal_momentum, :proposal_gradient)
    @test length((flags..., counters..., numbers..., vectors...)) == 20
    # The numbers of fields that the changelog of 0.1.91 names, and the states
    # it says are not exported.
    @test isdisjoint(names(ReactiveKernelMethods), (:nuts_trajectory, :nuts, :blackjax_nuts, :euclidean_refresh))
    @test length(tree) == (rule === :blackjax ? 33 : 36)
    @test all(n -> getfield(tree, n) isa Bool, flags)
    @test all(n -> getfield(tree, n) isa Integer, counters)
    @test all(n -> getfield(tree, n) isa Float64, numbers)
    @test all(n -> getfield(tree, n) isa Vector{Float64} && length(getfield(tree, n)) == d, vectors)
end

# A low-rank tree carries standard normals. Its shape must distinguish it
# from an old low-rank tree, which had precisely the diagonal fields.
@testset "the tree identifies the coordinates of the momentum" begin
    d, max_depth = 3, 4
    for rule in (:dynamichmc, :stan, :blackjax)
        plain = nuts_advance_state(zeros(d), max_depth; rule, metric=:diagonal)
        lowrank = nuts_advance_state(zeros(d), max_depth; rule, metric=:lowrank)
        @test keys(lowrank) == (keys(plain)..., :standard_momentum)
        @test lowrank.standard_momentum === true
        @test !any(n -> occursin("_v_", String(n)), keys(lowrank))
    end
    # The call of 0.1.91, with no metric and with or without a rule, gives
    # the tree it gave: DynamicHMC's by default.
    @test isequal(nuts_advance_state(zeros(d), max_depth),
        nuts_advance_state(zeros(d), max_depth; rule=:dynamichmc, metric=:diagonal))
    @test isequal(nuts_advance_state(zeros(d), max_depth; rule=:blackjax),
        nuts_advance_state(zeros(d), max_depth; rule=:blackjax, metric=:diagonal))
    @test_throws ArgumentError nuts_advance_state(zeros(d), max_depth; rule=:unknown)
    @test_throws ArgumentError nuts_advance_state(zeros(d), max_depth; metric=:dense)
    # The tree read off a method is the tree of its rule and metric, and its
    # fields are the method's.
    for (rule, metric) in ((:dynamichmc, :lowrank), (:stan, :diagonal), (:blackjax, :lowrank))
        method = nuts_advance_method(; value_and_gradient=TARGET, rule, metric)
        tree = nuts_advance_state(method, zeros(d), max_depth)
        @test isequal(tree, nuts_advance_state(zeros(d), max_depth; rule, metric))
        @test issubset(keys(tree), nuts_advance_inputs(method))
    end
    @test_throws ArgumentError nuts_advance_state(nuts_advance_method(; value_and_gradient=TARGET),
        zeros(Float32, d), max_depth)
end

# The target call has to be outside all branches and loops. Under vmap,
# even a target in the other arm of a conditional could do real work.
@testset "one unconditional evaluation, $rule" for rule in (:dynamichmc, :blackjax)
    calls = Ref(0)
    target = BlackBoxKernel(:counted; native=NativeBinding((q, c) -> begin
        calls[] += 1
        invoke_kernel(TARGET, q, c)
    end))
    a = example(0.01)
    method = nuts_advance_method(; value_and_gradient=target, rule, metric=:lowrank)
    p = nuts_advance_prototypes(method; a...)
    program = resolve_method(method; valid=nuts_advance_inputs(method), outputs=nuts_advance_outputs(method))
    @test resolved_kernel_sites(program) == [(; kernel=:counted, regions=())]
    @test calls[] == 0
    values = p
    for i in 1:15
        result = NamedTuple{program.outputs}(run_resolved(program, map(n -> values[n], program.inputs)...))
        @test calls[] == i
        @test result.in_transition == (i < 15)
        values = merge(values, result)
    end
end

same_draws(a, b) = isequal(a, b)
same_draws(a::Union{AbstractFloat,AbstractArray{<:AbstractFloat}}, b) = isapprox(a, b; rtol=1e-9, atol=1e-12)
same_draws(a::NamedTuple, b::NamedTuple) = keys(a) == keys(b) && all(n -> same_draws(a[n], b[n]), keys(a))

ReactiveKernelMethods.@kernel factor_readout() = begin
    observe_initial!(; z) = begin
        start_w = z.momentum
        start_dq = z.velocity
        start_g = z.gradient
    end
end

@testset "a low-rank observer sees w, the physical velocity and the original gradient" begin
    a = example(0.125)
    m = nuts_advance_method(; value_and_gradient=TARGET, metric=:lowrank, observers=(factor_readout,))
    p = nuts_advance_prototypes(m; a...)
    outputs = (nuts_advance_outputs(m)..., :start_w, :start_dq, :start_g)
    valid = nuts_advance_inputs(m; outputs)
    program = resolve_method(m; valid, outputs)
    got = NamedTuple{outputs}(run_resolved(program, map(n -> p[n], valid)...))
    U, S = a.metric_directions, a.metric_variances
    C = Diagonal(sqrt.(a.inverse_mass)) * (I + U * Diagonal(sqrt.(S) .- 1) * U')
    @test got.start_w == a.variates[1][:, 1]
    @test got.start_dq ≈ C * got.start_w
    @test got.start_g == a.gradient
end

# The first forward leaf, before the next doubling. Check the candidate
# regardless of whether the sampler chose it as the proposal.
function forward_leaf(rule, q::Vector{T}, w, D, U, S, control, h) where T
    logdensity, gradient = gaussian(q, control)
    variates = (reshape(w, :, 1), fill(true, 2, 1), zeros(T, 3, 1), zeros(T, 2, 1))
    a = (; variates, position=q, logdensity, gradient, step_size=h, inverse_mass=D, control,
        max_depth=2, divergence_threshold=T(1000), metric_directions=U, metric_variances=S)
    k = nuts_advance_kernel(; value_and_gradient=TARGET, rule, metric=:lowrank, float_type=T, a...)
    leaf(k, start(a, rule)).tree
end

@testset "low-rank leapfrog in standard coordinates, $rule" for rule in (:dynamichmc, :blackjax)
    # In Float32, S - 1 rounds to -1 here. A direct inverse-mass product
    # would give zero velocity. The exact scaled oscillator takes q to 5e-5.
    tiny = forward_leaf(rule, Float32[0], Float32[1], Float32[1], ones(Float32, 1, 1),
        Float32[1e-8], Float32[1e8], 0.5f0)
    @test tiny.energy0 == 0.5f0
    @test only(tiny.candidate_position) ≈ 5e-5 rtol=0.001
    @test only(tiny.candidate_momentum) ≈ 0.875 rtol=0.001
    @test tiny.candidate_energy ≈ 0.5078125 atol=0.001

    # Inner product 0.005. Construct the actual factor densely, including the
    # order of the diagonal scaling, and compare the change in energy.
    D, U, S = [0.8, 1.3], [1.0 0.005; 0.0 1.0], [0.25, 4.0]
    q, w, control, h = [0.3, -0.5], [0.8, 0.2], [1.0, 1.5], 0.2
    C = Diagonal(sqrt.(D)) * (I + U * Diagonal(sqrt.(S) .- 1) * U')
    half = w .- (h / 2) .* (C' * (control .* q))
    next = q .+ h .* (C * half)
    last = half .- (h / 2) .* (C' * (control .* next))
    energy(x, y) = (dot(x, control .* x) + dot(y, y)) / 2
    tree = forward_leaf(rule, q, w, D, U, S, control, h)
    @test tree.candidate_position ≈ next
    @test tree.candidate_momentum ≈ last
    @test tree.candidate_energy - tree.energy0 ≈ energy(next, last) - energy(q, w) atol=1e-14
end

@testset "leaf replay, $rule" for rule in (:dynamichmc, :blackjax)
    a = example(0.01)
    k = nuts_advance_kernel(; value_and_gradient=TARGET, metric=:lowrank, rule, a...)
    b = example(0.01; metric=:diagonal)
    diag = nuts_advance_kernel(; value_and_gradient=TARGET, rule, b...)
    slow = replay(k, rule, :lowrank, a)
    @test all(==(15), slow.gradient_counts)
    fast = replay(k, rule, :lowrank, example(1.1))
    @test any(<(15), fast.gradient_counts) && !any(fast.divergences)
    bad = replay(k, rule, :lowrank, example(9.0; n=1, threshold=0.0))
    @test only(bad.divergences) && only(bad.gradient_counts) == 1
    @test only(replay(k, rule, :lowrank, example(0.2; D=1, n=1)).gradient_counts) == 1
    replay(k, rule, :lowrank, example(0.2; D=5, seed=5); adapting=true)
    padded = replay(k, rule, :lowrank, example(0.01; padded=true))
    diagonal = replay(diag, rule, :diagonal, b)
    @test same_draws(padded, diagonal)
    # This was the tree of a low-rank step before the change of coordinates.
    old = nuts_advance_state(a.position, a.max_depth; rule, metric=:diagonal)
    @test_throws MethodError leaf(k, (; start(a, rule)..., tree=old))
    args = start(a, rule)
    @test_throws ArgumentError leaf(k, (; args..., transition=0))
    @test_throws DimensionMismatch leaf(k, (; args..., transition=17))
    @test_throws DimensionMismatch leaf(k, (; args..., max_depth=3))
    @test_throws DimensionMismatch leaf(k, (; args..., metric_variances=ones(3)))
    @test_throws ArgumentError nuts_advance_state(a.position, 0; rule, metric=metric_of(a))
    # A tree of the other rule is refused by its type, before the kernel runs.
    other = nuts_advance_state(a.position, a.max_depth; rule=rule === :blackjax ? :dynamichmc : :blackjax)
    @test keys(other) != keys(args.tree)
    @test_throws MethodError leaf(k, (; args..., tree=other))
end

# The same leaf prepared natively, for a target given as a Julia function,
# which the kernel cannot emit. Every call passes the prototypes' workspace
# unchanged and alternates the output buffers.
struct Native{M,W,P,N,B}
    method::M
    ws::W
    prototypes::P
    names::N
    buffers::B
    turn::Base.RefValue{Int}
end
const NATIVE_CALLS = Ref(0)
native_oracle!(g, q, c) = (NATIVE_CALLS[] += 1; (value, gradient) = invoke_kernel(TARGET, q, c);
    g .= gradient; value)
function native(rule, metric, a)
    joint(q, c) = invoke_kernel(TARGET, q, c)
    method = nuts_advance_method(; value_and_gradient=BlackBoxKernel(:eval; native=NativeBinding(joint)),
        rule, metric)
    p = nuts_advance_prototypes(method; a...)
    outputs = nuts_advance_outputs(method)
    ws = prepare_julia(resolve_method(method; valid=nuts_advance_inputs(method), outputs), p; gradient=:eval)
    buffer() = map(n -> p[n] isa AbstractArray ? similar(p[n]) : nothing, outputs)
    names = filter(!=(:tree), keys(start(a, rule)))
    Native(method, ws, p, names, (buffer(), buffer()), Ref(1))
end
function leaf(n::Native, a)
    args = merge(n.prototypes, a.tree, NamedTuple{n.names}(a))
    n.turn[] = 3 - n.turn[]
    nuts_advance_result(n.method, transition!(n.ws, n.buffers[n.turn[]], native_oracle!;
        inputs=map(name -> args[name], nuts_advance_inputs(n.method))))
end

@testset "native leaf replay, $rule, $metric" for rule in (:dynamichmc, :blackjax), metric in (:lowrank, :diagonal)
    for a in (example(0.01; metric), example(1.1; metric), example(9.0; n=1, threshold=0.0, metric),
            example(0.2; D=1, n=1, metric))
        n = native(rule, metric, a)
        # The replay below starts from the tree that the method itself gives.
        @test isequal(nuts_advance_state(n.method, a.position, a.max_depth), start(a, rule).tree)
        k = nuts_advance_kernel(; value_and_gradient=TARGET, metric, rule, a...)
        @test isequal(leaf(n, start(a, rule)), leaf(k, start(a, rule)))
        NATIVE_CALLS[] = 0
        want = replay(n, rule, metric, a)
        @test NATIVE_CALLS[] == sum(want.gradient_counts)
    end
    a = example(0.2; D=5, seed=5, metric)
    replay(native(rule, metric, a), rule, metric, a; adapting=true)
    method = nuts_advance_method(; value_and_gradient=TARGET, rule, metric)
    @test nuts_advance_prototypes(method; a...).transition == 1
    @test isequal(NamedTuple{keys(start(a, rule).tree)}(nuts_advance_prototypes(method; a...)),
        start(a, rule).tree)
    @test_throws ArgumentError nuts_advance_prototypes(method; a..., max_depth=0)
    @test_throws ArgumentError nuts_advance_inputs(nuts_segment_method(; value_and_gradient=TARGET, rule, metric))
end

# The trees of DynamicHMC's rule under both metrics, and BlackJAX's.
@testset "the native result has the type its outputs imply, $rule, $metric" for (rule, metric) in
        ((:dynamichmc, :diagonal), (:dynamichmc, :lowrank), (:blackjax, :diagonal))
    a = example(0.01; metric)
    n, s = native(rule, metric, a), start(a, rule)
    args = merge(n.prototypes, s.tree, NamedTuple{n.names}(s))
    out = transition!(n.ws, n.buffers[1], native_oracle!; inputs=map(name -> args[name], nuts_advance_inputs(n.method)))
    @test @inferred(nuts_advance_result(n.method, out)).tree isa typeof(s.tree)
    @test_throws ArgumentError nuts_advance_result(n.method, Base.front(out))
    result(m, out) = (nuts_advance_result(m, out); nothing)
    bytes(m, out) = (result(m, out); @allocated result(m, out))
    @test bytes(n.method, out) == 0
end

# Exercise the binding in a caller with a dynamic transition column per lane.
module Caller
using ReactiveKernelMethods: @kernel
@kernel chain(tree0, position0, logdensity0, gradient0) = begin
    tree = tree0
    position = position0
    logdensity = logdensity0
    gradient = gradient0
end
@kernel step!(s; variates, column, step_size, inverse_mass, metric_directions, metric_variances,
        control, max_depth, divergence_threshold) = begin
    result = advance(s.tree, variates, column, s.position, s.logdensity, s.gradient, step_size,
        inverse_mass, metric_directions, metric_variances, control, max_depth, divergence_threshold)
    s.tree = result[1]
    s.position = result[2]
    s.logdensity = result[3]
    s.gradient = result[4]
    done = result[5]
    n_states = result[6]
    depth = result[7]
    diverged = result[8]
    acceptance_rate = result[9]
    return done, n_states, depth, diverged, acceptance_rate
end
end

inputs(a) = (; tree0=a.tree, position0=a.position, logdensity0=a.logdensity, gradient0=a.gradient,
    a.variates, column=a.transition, a.step_size, a.inverse_mass, a.metric_directions, a.metric_variances,
    a.control, a.max_depth, a.divergence_threshold)
function bound(k, a)
    result = leaf(k, a)
    compile_state_transition(Caller.chain, Caller.step!, inputs(a); bindings=(; advance=k),
        hints=(; result), outputs=keys(result))
end

# Each compiled call reads a snapshot taken before a native step. Check the
# entire continuation, including checkpoints, at both sides of a doubling.
function compiled(t, cases)
    decl, body = String[], IOBuffer()
    for (i, (args, out)) in enumerate(cases)
        println(body, "static void leaf_$i(void) {\n  advance_inputs in = {0};\n  advance_outputs out = {0};")
        assign!(body, decl, "in", args)
        buffers!(body, decl, "out.rk_result", out)
        println(body, "  int status = advance(&in, &out);\n  printf(\"leaf $i status %d\\n\", status);")
        emit_print(body, "$i out", "out.rk_result", out)
        println(body, "}")
    end
    host = host_program(decl, String(take!(body)), ["leaf_$i" for i in eachindex(cases)])
    lines = output_lines(compile_and_run(cpp_source(t; name=:advance), cpp_header(t; name=:advance), host))
    check(i, path, value) = @test parity(lines, i, path, value)
    check(i, path, value::NamedTuple) = foreach(n -> check(i, "$path.$n", value[n]), keys(value))
    for (i, (_, out)) in enumerate(cases)
        @test lines[("leaf", "$i")] == "status 0"
        check(i, "out", out)
    end
end

jsonable(x::AbstractMatrix) = [collect(row) for row in eachrow(x)]
jsonable(x::Union{Tuple,NamedTuple}) = map(jsonable, x)
jsonable(x) = x

function batched(t, lanes, rule)
    python = get(ENV, "RK_JAX_PYTHON", "")
    if isempty(python)
        @test_skip "set RK_JAX_PYTHON to run batched advances in JAX"
        return
    end
    function lane(a)
        adaptation = (; dual_averaging_state(a.step_size)..., adapting=false)
        expected = whole(rule, :lowrank, a, adaptation)
        (; inputs=jsonable(inputs(start(a, rule))), expected=jsonable(expected))
    end
    mktempdir() do dir
        write(joinpath(dir, "bound.py"), jax_source(t; data=(:max_depth,)))
        write(joinpath(dir, "values.json"), JSON.json(map(lane, lanes)))
        script = joinpath(@__DIR__, "nuts_advance.py")
        @test success(pipeline(`$python -B $script $dir`; stdout, stderr))
    end
end

@testset "a log-weight near zero agrees to the rounding of its energies, and no further" begin
    same(got, want, label) = agrees(split(string(got)), want, false, energy_atol(label))
    # What C and native Julia gave for leaves 8 and 16 of `bound leaf` on a Xeon 8573C, two steps of 2^-53 apart.
    for (c, native) in ((7.464958657887877e-7, 7.464958660108323e-7), (6.148414444240302e-9, 6.148414222195697e-9))
        @test same(c, native, "out.half_weight")
        @test !same(c, native, "out.half_position")
        @test !same(c * (1 + 1e-4), native, "out.half_weight")
        @test !same(-c, native, "out.half_weight") && !same(0.0, native, "out.half_weight")
    end
    # Away from zero the relative allowance is the larger one, as for every field.
    @test same(2.0 + 1e-12, 2.0, "out.weight") && !same(2.0 + 1e-11, 2.0, "out.weight")
    # An array of probabilities: one entry off by a step, and by more than rounding gives.
    probabilities = [0.0, 8.390250562773257e-5, 0.12]
    printed(change) = split(string("3 ", join(probabilities .+ [0.0, change, 0.0], ' ')))
    @test agrees(printed(2.0^-53), probabilities, false, energy_atol("leaf_weights"))
    @test !agrees(printed(1e-13), probabilities, false, energy_atol("leaf_weights"))
end

@testset "bound leaf, $rule" for rule in (:dynamichmc, :blackjax)
    slow, fast = example(0.01), example(1.1)
    k = nuts_advance_kernel(; value_and_gradient=TARGET, metric=:lowrank, rule, slow...)
    a = start(slow, rule)
    t = bound(k, a)
    @test isequal(transition!(prepare_julia(t)), leaf(k, a))
    cases = []
    for i in 1:16
        out = leaf(k, a)
        if i in (1, 5, 8, 15, 16)
            push!(cases, (inputs(a), out))
        end
        a = merge(a, out, (; transition=a.transition + out.done))
    end
    compiled(t, cases)
    batched(t, (slow, fast), rule)
end
end
