module TestPreparedStorage

# A prepared sampler keeps its entry examples for omitted inputs and writes
# its array results into two alternating buffers. A kernel can also keep
# working storage for the copies made in its own code.
using Test, ReactiveKernelMethods
import Random
using ReactiveKernelMethods: @kernel
using ReactiveKernels: @traceable
import ReactiveKernels
import ReactiveKernelMethods as R

sequence(xs...) = R.ResolvedSequence(xs...)
sources(names...) = MethodGraph(Quantity[Quantity(s) for s in names])
function warmbytes(ws, out, oracle::F, args::T) where {F,T}
    transition!(ws, out, oracle, args...)
    @allocated transition!(ws, out, oracle, args...)
end
# The prepared sampler's own call, which computes into its alternate buffer.
function prepared_bytes(p, args::T) where T
    transition!(p.workspace, p.current, nothing, args...)
    @allocated transition!(p.workspace, p.current, nothing, args...)
end

# PreWarmupHMC's step updates its store of kept draws this way
# (`stored_now = online_store_push(KS, …)`, then `KS = online_copy(stored_now[1])`).
@traceable function store_push(KS, x, slot)
    out = copy(KS)
    out[:, slot] .= x
    (out, slot % size(KS, 2) + 1)
end
@traceable keep(x) = copy(x)

@kernel store_state(q, KS, slot, W) = begin
    scaled = 2 .* W
    shifted = scaled .+ 1.0
end
@kernel store_step!(s) = begin
    s.q = s.q .* 0.5
    stored_now = store_push(s.KS, s.q, s.slot)
    s.KS = keep(stored_now[1])
    s.slot = stored_now[2] + 0
    s.W = s.shifted .* 0.5
end

function store_transition(d, S, N)
    q, KS, W = collect(1.0:d), zeros(d, S), zeros(d, N)
    s = compile_state_transition(store_state, store_step!, (; q, KS, slot=1, W);
        hints=(stored_now=(fill(7.0, d, S), 1),), outputs=(:q, :KS, :slot, :W))
    s, (; q, KS, W)
end

@testset "a transition keeps its entry examples and only the layouts of other arrays" begin
    d, S, N = 4, 2_000, 6
    s, entry = store_transition(d, S, N)
    exemplars = getfield(s, :exemplars)
    @test exemplars.KS === entry.KS === s.inputs.KS
    @test exemplars.q === entry.q && exemplars.W === entry.W
    # The hinted store and the computed arrays keep no dense copy.
    store = sizeof(entry.KS)
    @test Base.summarysize(exemplars) < 1.2store
    # Reading `prototypes` allocates exemplars of the recorded layouts.
    examples = s.prototypes
    @test keys(examples) == keys(exemplars)
    @test examples.KS === entry.KS
    @test examples.scaled isa Matrix{Float64} && size(examples.scaled) == (d, N)
    hinted = only(v for (k, v) in pairs(examples) if v isa Tuple)
    @test hinted[1] isa Matrix{Float64} && size(hinted[1]) == (d, S) && hinted[2] isa Int
    @test :prototypes in propertynames(s)
end

# The whole call, not only the generated step: the entry decides from types
# whether it draws, so receiving and checking the inputs allocates nothing.
steps(f::F, args::Vararg{Any,N}) where {F,N} = (n -> for _ in 1:n; f(args...); end)
function bytes_per_step(f::F) where F
    f(2)
    ((@allocated f(200)) - (@allocated f(100))) / 100
end
@testset "a warm call of a built-in sampler allocates only what it draws ($T)" for T in (Float64, Float32)
    target(q, control) = (-sum(abs2, q) / 2, -q)
    oracle!(g, q, control) = (g .= .-q; -sum(abs2, q) / 2)
    q, momentum, mass, rng = T[0.3, -0.2, 0.1], T[0.5, 0.1, -0.4], T[1, 2, 3], Random.Xoshiro(1)
    p = prepare_julia(hamiltonian_monte_carlo(target; position=q, step_size=T(0.1), n_steps=3,
        inverse_mass=mass); oracle!)
    replay(p, momentum, uniform) = transition!(p; momentum, uniform)
    # A drawn momentum is a vector of normals, and that vector scaled by the mass.
    draws(rng, mass) = randn(rng, eltype(mass), length(mass)) ./ sqrt.(mass)
    drawn = bytes_per_step(steps(draws, rng, mass))
    @test bytes_per_step(steps(replay, p, momentum, T(0.4))) == 0
    @test bytes_per_step(steps(transition!, p, rng)) <= drawn
    @test bytes_per_step(steps(transition!, p)) <= drawn
    # A stream draws inside the step, into the step's own storage: the normal
    # numbers, and for a matrix as inverse mass its factor and the solve with it.
    stepped(p, rng) = transition!(p; rng)
    for inverse_mass in (mass, T[2 0.5 0; 0.5 2 0.5; 0 0.5 2])
        p = prepare_julia(hamiltonian_monte_carlo(target; position=q, step_size=T(0.1), n_steps=3,
            inverse_mass, rng=random_stream(1)); oracle!)
        @test bytes_per_step(steps(stepped, p, random_stream(2))) == 0
    end
end

# Both store_push and store_fill start with copy(KS). ReactiveKernels can keep
# that matrix after the first call. Allow one store only to the extent that
# the kernels grew. A spare bank or a second copy still fails the size check.
function check_warm_store(p, args, store, kernels_before, limit)
    @test prepared_bytes(p, args) == 0
    growth = Base.summarysize(p.workspace.kernels) - kernels_before
    @test 0 <= growth < 1.1store
    @test Base.summarysize(p) < limit + min(growth, store)
end

@testset "a prepared sampler computes its results in the buffers it returns" begin
    d, S, N = 4, 20_000, 6
    s, entry = store_transition(d, S, N)
    p = prepare_julia(s)
    # Entry defaults once, two result buffers, `stored_now`: four stores.
    store = sizeof(entry.KS)
    kernels_before = Base.summarysize(p.workspace.kernels)
    @test Base.summarysize(p) < 4.5store
    r1 = transition!(p)
    @test r1 == run!(s)
    expected = run!(s; r1...)
    r2 = transition!(p; r1...)
    @test r2 == expected
    @test r2.KS === p.previous[2] && r2.W === p.previous[4] && r2.q === p.previous[1]
    @test r1.KS === p.current[2]
    @test entry.KS == zeros(d, S)
    # The workspace keeps the step's own result (`stored_now`) and two small
    # arrays, but no bank of its own for any output.
    @test Base.summarysize(p.workspace.banks) < 1.2store
    # A destination of another type than the prepared buffers is refused.
    out = (similar(entry.q), view(similar(entry.KS), :, :), nothing, similar(entry.W))
    @test_throws ArgumentError transition!(p.workspace, out, nothing, Tuple(r2)...)
    check_warm_store(p, Tuple(r2), store, kernels_before, 4.5store)
end

# PreWarmupHMC 0.1.35's step updates the store from itself
# (`KS = online_store_fill(KS, …)`).
@traceable function store_fill(KS, x, slot)
    out = copy(KS)
    out[:, slot] .= x
    out
end
@kernel fill_step!(s) = begin
    s.q = s.q .* 0.5
    s.KS = store_fill(s.KS, s.q, s.slot)
    s.slot = s.slot + 1
    s.W = s.shifted .* 0.5
end
@testset "a step that updates its store from the entry value writes it in its destination" begin
    d, S, N = 4, 20_000, 6
    q, KS, W = collect(1.0:d), zeros(d, S), zeros(d, N)
    s = compile_state_transition(store_state, fill_step!, (; q, KS, slot=1, W); outputs=(:q, :KS, :slot, :W))
    p = prepare_julia(s)
    # Entry default, two result buffers: three stores.
    store = sizeof(KS)
    kernels_before = Base.summarysize(p.workspace.kernels)
    @test Base.summarysize(p) < 3.5store
    @test !haskey(p.workspace.banks, :KS_spare)
    r1 = transition!(p)
    @test r1 == run!(s)
    @test r1.KS[:, 1] == q .* 0.5
    r2 = transition!(p; r1...)
    @test r2 == run!(s; r1...)
    @test r1.KS === p.current[2] && r2.KS === p.previous[2]
    @test KS == zeros(d, S)
    check_warm_store(p, Tuple(r2), store, kernels_before, 3.5store)
end

# ReactiveKernels copies an argument that the called function writes into. A
# prepared step makes that copy where there is such a write and nowhere else:
# `store_fill` writes into an array of its own.
@traceable bumped(x, a) = (x[1] += a; x)
@traceable summed(x, a) = (x .= x .+ a; sum(x))
@kernel write_state(q, KS, kept, total) = begin
    twice = 2 .* q
end
@kernel write_step!(s) = begin
    s.kept = bumped(s.q, 1.0)
    s.total = summed(s.twice, 0.5)
    s.KS = store_fill(s.KS, s.q, 2)
    s.q = s.q .+ s.twice
end

@testset "a function that writes into its argument leaves the entry arrays and the step's other values" begin
    entry() = (; q=[1.0, 2.0], KS=zeros(2, 3), kept=[0.0, 0.0], total=0.0)
    given = entry()
    s = compile_state_transition(write_state, write_step!, given; outputs=(:q, :KS, :kept, :total))
    p = prepare_julia(s)
    @test transition!(p) == run!(s) == (; q=[3.0, 6.0], KS=[0.0 1.0 0.0; 0.0 2.0 0.0], kept=[2.0, 2.0], total=7.0)
    again = entry()
    @test transition!(p; again...) == run!(s)
    @test given == again == entry()
    copied(k) = k isa ReactiveKernels.NonAllocatingKernel && any(==(ReactiveKernels._owned_copy), k.callables)
    @test Set(n for (n, k) in pairs(p.workspace.kernels) if copied(k)) == Set((:compute_kept, :compute_total))
end

@kernel guard_state(x, limit, check) = begin
    ok = check(x, limit)
end
@kernel guard_step!(s) = begin
    s.x = s.x .+ 1.0
    flag = s.ok
    return flag
end

@testset "a prepared step that throws leaves the previous result intact" begin
    check(x, limit) = all(<=(limit), x) ? true : throw(DomainError(x))
    s = compile_state_transition(guard_state, guard_step!, (; x=[0.0, 1.0], limit=2.5);
        bindings=(; check), hints=(ok=true,), outputs=(:x, :flag))
    p = prepare_julia(s)
    r1 = transition!(p)
    @test r1 == (; x=[1.0, 2.0], flag=true)
    @test prepared_bytes(p, (r1.x, 10.0)) == 0
    @test_throws DomainError transition!(p; x=r1.x)
    @test r1.x == [1.0, 2.0]
    @test transition!(p; x=r1.x, limit=5.0) == (; x=[2.0, 3.0], flag=true)
end

# RK's prepared kernel reads its entry argument in its bank's array type.
@kernel shifted(x::Vector{Float64}) = begin
    y::Vector{Float64} = x .+ 1
    return y
end
@testset "an entry bank that only converts arguments holds storage once one needs converting" begin
    step = PureKernel(shifted; have=(:x,), want=:y)
    method = R.ResolvedMethod(sources(:x, :y), (:x,), (:y,), sequence(R.ResolvedCall((:y,), step, (:x,))))
    x = [1.0, 2.0, 5.0]
    ws = prepare_julia(method, (; x, y=x))
    bank = only(b for b in ws.banks if b isa R._LazyBank)
    out = (similar(x),)
    @test transition!(ws, out, nothing, x) == (x .+ 1,)
    @test bank.value === nothing
    reversed = view(x, lastindex(x):-1:firstindex(x))
    @test transition!(ws, out, nothing, reversed) == (reversed .+ 1,)
    @test bank.value isa Vector{Float64}
    @test warmbytes(ws, out, nothing, (reversed,)) == 0
    @test warmbytes(ws, out, nothing, (x,)) == 0
    @test x == [1.0, 2.0, 5.0]
end

end
