module WarmupDraws

# The two warm-ups with their random draws as kernels of the package
# (`warmuphmc_randomness(:stream)`). A round then calls one function of the
# host, the target. Each draw is ReactiveKernels' draw at its named place,
# exactly. One key gives one chain in the interpreter, in compiled Julia and in
# the emitted JAX module: after whole rounds the keys, counts and flags are
# equal, and the floating-point values agree to a stated tolerance, because two
# compilers may round the arithmetic between the draws differently.
using Test, Random, LinearAlgebra, ReactiveKernelMethods
import ReactiveKernelsJAX
using ReactiveKernels: random_fold, random_uniform, random_bool, random_normals
import ReactiveKernelMethods as RKM
import JSON
# The backend that a warm-up which adapts its centring names (`ad_backend`).
import DifferentiationInterface as DI
import Enzyme

include("warmuphmc_targets.jl")

const SCALES = [0.5, 1.0, 2.0]
target() = gaussian_target(ScaledGaussian(SCALES))
# The same target for compiled Julia, which takes the gradient's buffer.
oracle!(gradient, position, control) =
    (s = eltype(position).(SCALES); gradient .= .-position ./ s .^ 2; -sum(abs2, position ./ s) / 2)

# The diagonal warm-up, small enough that three rounds hold the step-size
# search, several transitions and picks of the halo.
function diagonal(::Type{T}=Float64; mode=:stream, key=17) where {T}
    stream = mode === :stream
    prototype = warmuphmc_prototype(T, 3; n_draws=8, n_evaluations=48, recording_target=8, max_tree_depth=3,
        segment_evaluations=24, segment_length=8, (stream ? (; key=0) : (;))...)
    method = warmuphmc_method(; value_and_gradient=target(), prototype, randomness=warmuphmc_randomness(mode))
    # A chain's first state, under the case's key or under another one.
    fresh(; root=key) = warmuphmc_state(method, prototype; key=stream ? root : UInt64(root),
        position=T[0.3, -0.4, 0.2], inverse_mass=T[0.5, 1.0, 1.5])
    (; method, prototype, fresh)
end

# The dense warm-up from a metric that is not the identity, so that its first
# round already factors one. Its only slow window ends inside the third round.
const METRIC = [1.5 0.3 0.0; 0.3 1.0 -0.2; 0.0 -0.2 0.8]
function dense(::Type{T}=Float64; mode=:stream, key=17) where {T}
    stream = mode === :stream
    prototype = fixed_dense_prototype(T, 3; warmup=40, n_draws=8, segment_evaluations=40, max_tree_depth=3,
        (stream ? (; key=0) : (;))...)
    method = fixed_dense_method(; value_and_gradient=target(), prototype, randomness=warmuphmc_randomness(mode))
    fresh(; root=key) = fixed_dense_state(method, prototype; key=stream ? root : UInt64(root),
        sampling_key=stream ? random_fold(root, 0) : UInt64(root + 100), position=T[0.3, -0.4, 0.2], step_size=T(0.4),
        inverse_mass=T.(METRIC))
    (; method, prototype, fresh)
end

# The diagonal warm-up of a funnel with one cell whose centring it adapts, for the text of its driver.
function centring(::Type{T}=Float64; key=17) where {T}
    prototype = warmuphmc_prototype(T, 3; n_draws=8, n_evaluations=48, recording_target=8, max_tree_depth=3,
        segment_evaluations=24, segment_length=8, key=0, n_cells=1, control=T[0.0], centering=:adapt, indices=[1])
    method = warmuphmc_method(; value_and_gradient=one_cell_target(OneCellFunnel(1.5, 0.05)), prototype,
        centering=one_cell_kernels(T), ad_backend=DI.AutoEnzyme(), randomness=warmuphmc_randomness(:stream))
    fresh() = warmuphmc_state(method, prototype; key, position=T[0.3, -0.4, 0.2], inverse_mass=T[0.5, 1.0, 1.5])
    (; method, prototype, fresh)
end

# One round of a chain as a program: what the chain carries goes in and comes out.
const PROGRAMS = IdDict{Any,Any}()
function round_program(method)
    get!(PROGRAMS, method) do
        sources = Tuple(q.name for q in method.method.graph.quantities if q.kernel === nothing)
        carried = warmuphmc_carried(method)
        resolve_method(method.method; valid=carried, outputs=carried, locals=Tuple(n for n in sources if n ∉ carried))
    end
end
host_functions(method) = unique!([site.kernel for site in resolved_kernel_sites(round_program(method))])

carried_values(state, carried) = map(n -> deepcopy(read!(state, n)), carried)
destination(x::AbstractArray) = similar(x)
destination(x::Union{Tuple,NamedTuple}) = map(destination, x)
destination(_) = nothing

# How far apart two values of what a chain carries are. Keys, counts and flags
# must be equal. Two floating-point numbers are apart by their difference over
# the larger of the reference and 1. Anything else that differs is `Inf` apart.
deviation(a::T, b::T) where {T<:AbstractFloat} =
    isfinite(a) && isfinite(b) ? Float64(abs(a - b) / max(abs(a), one(T))) : isequal(a, b) ? 0.0 : Inf
deviation(a::AbstractArray{T}, b::AbstractArray{T}) where {T<:AbstractFloat} =
    size(a) == size(b) ? maximum(deviation.(a, b); init=0.0) : Inf
deviation(a::Tuple, b::Tuple) = length(a) == length(b) ? maximum(map(deviation, a, b); init=0.0) : Inf
deviation(a::NamedTuple{N}, b::NamedTuple{N}) where {N} = deviation(Tuple(a), Tuple(b))
deviation(a, b) = typeof(a) == typeof(b) && isequal(a, b) ? 0.0 : Inf
# Whole rounds of two compilers agree to the square root of the type's
# rounding: 1.5e-8 for `Float64` and 3.5e-4 for `Float32`.
tolerance(case) = sqrt(eps(eltype(case.prototype.position)))

# What a chain carries after each of `rounds` rounds, in the interpreter and in compiled Julia.
function interpreted(case, rounds; state=case.fresh())
    carried = warmuphmc_carried(case.method)
    map(1:rounds) do _
        run!(state, case.method.method)
        NamedTuple{carried}(carried_values(state, carried))
    end
end
# A round prepared as compiled Julia, and the first values of what the chain carries.
function prepared_round(case)
    carried = warmuphmc_carried(case.method)
    values = carried_values(case.fresh(), carried)
    prepare_julia(round_program(case.method), merge(case.method.prototypes, NamedTuple{carried}(values));
        gradient=:value_and_gradient), values
end
function compiled(case, rounds)
    carried = warmuphmc_carried(case.method)
    prepared, values = prepared_round(case)
    map(1:rounds) do _
        values = map(deepcopy, Tuple(transition!(prepared, map(destination, values), oracle!; inputs=values)))
        NamedTuple{carried}(values)
    end
end

const DIAGONAL, DENSE = diagonal(), dense()
const DIAGONAL32 = diagonal(Float32)
# Rounds enough for a new metric: the diagonal one from the halo, the dense one at the end of its slow window.
const ROUNDS = (; diagonal=3, dense=6)

@testset "each draw is ReactiveKernels' draw at its named place" begin
    for T in (Float32, Float64)
        draws = RKM._typed_randomness(warmuphmc_randomness(:stream), T)
        @test all(k -> k isa PureKernel, draws)
        key = invoke_kernel(draws.transition_key, 17, 3)
        @test key === random_fold(17, 3)
        mass = T[0.5, 1.0, 1.5]
        momentum, tree_key = invoke_kernel(draws.momentum_and_tree, key, zeros(T, 3), mass)
        @test momentum isa Vector{T}
        @test momentum == T.(random_normals(random_fold(key, 0), 0, 3)) ./ sqrt.(mass)
        @test tree_key === key
        # A doubling folds its purpose into the transition's key first and its
        # depth second. The depth asked is none of the purposes 0 to 4, so the
        # two places cannot be exchanged unseen: the other order is another key.
        depth = 5
        forward, subtree_key, choice_key = invoke_kernel(draws.doubling, tree_key, depth)
        @test forward === random_bool(random_fold(key, 1), depth)
        @test subtree_key === random_fold(random_fold(key, 2), depth)
        @test choice_key === random_fold(random_fold(key, 3), depth)
        @test subtree_key != random_fold(random_fold(key, depth), 2)
        @test choice_key != random_fold(random_fold(key, depth), 3)
        # A probability on either side of the draw's uniform.
        leaf, choice, halo = random_uniform(subtree_key, 5), random_uniform(choice_key, 0),
            random_uniform(random_fold(key, 4), 7)
        @test invoke_kernel(draws.choose_leaf, subtree_key, 5, T(leaf) + T(0.01))
        @test !invoke_kernel(draws.choose_leaf, subtree_key, 5, T(leaf) - T(0.01))
        @test invoke_kernel(draws.choose_doubling, choice_key, T(choice) + T(0.01))
        @test !invoke_kernel(draws.choose_doubling, choice_key, T(choice) - T(0.01))
        @test invoke_kernel(draws.halo_uniform, key, 7) === halo
    end
end

@testset "the target is the only function of the host in a round" begin
    draws = [:transition_key, :momentum_and_tree, :doubling, :choose_leaf, :choose_doubling]
    @test host_functions(DIAGONAL.method) == [:value_and_gradient]
    @test host_functions(DENSE.method) == [:value_and_gradient]
    # The same list finds the functions of the other modes.
    @test issetequal(host_functions(diagonal(; mode=:native).method), [:value_and_gradient, :halo_uniform, draws...])
    @test issetequal(host_functions(dense(; mode=:native).method), [:value_and_gradient, :refresh_factor, draws...])
end

@testset "the key of a stream and the other keys do not mix" begin
    value_and_gradient = target()
    stream, native = warmuphmc_prototype(Float64, 3; key=0), warmuphmc_prototype(Float64, 3)
    @test_throws "build the prototype with `key=0`" warmuphmc_method(; value_and_gradient, prototype=native,
        randomness=warmuphmc_randomness(:stream))
    @test_throws "randomness=warmuphmc_randomness(:stream)" warmuphmc_method(; value_and_gradient, prototype=stream)
    @test_throws "build the prototype with `key=0`" fixed_dense_method(; value_and_gradient,
        prototype=fixed_dense_prototype(Float64, 3), randomness=warmuphmc_randomness(:stream))
    @test_throws "unknown warm-up randomness mode" warmuphmc_randomness(:streams)
    # A chain's key is the `Int64` with the bits of the integer given.
    case = diagonal()
    state = warmuphmc_state(case.method, case.prototype; key=typemax(UInt64), position=zeros(3), inverse_mass=ones(3))
    @test read!(state, :chain_key) === Int64(-1)
    # Nothing but an integer is the key of a stream.
    @test_throws "takes an integer for a key" warmuphmc_state(case.method, case.prototype; key=1.5,
        position=zeros(3), inverse_mass=ones(3))
    @test_throws "takes an integer for a key" fixed_dense_state(DENSE.method, DENSE.prototype; key=17,
        sampling_key=(17, 0))
    # A key from 2^63 and the `Int64` with its bits are one key, and so are their folds.
    @test random_fold(typemax(UInt64), 0) === random_fold(-1, 0)
    @test random_fold(UInt64(2)^63, 7) === random_fold(typemin(Int64), 7)
    # The exported state names the keys, which are integers like the counts.
    spec = warmuphmc_state_spec(case.method, case.prototype)
    kinds = Dict(entry.name => entry.kind for entry in spec)
    @test all(name -> kinds[name] == "stream_key", ("key", "chain_key", "tree_key", "subtree_key", "choice_key"))
    @test kinds["transitions"] == "int"
    # The dense chain's second key is a key of the stream too.
    dense_kinds = Dict(entry.name => entry.kind for entry in warmuphmc_state_spec(DENSE.method, DENSE.prototype))
    @test dense_kinds["chain_key"] == "stream_key" && dense_kinds["sampling_key"] == "stream_key"
end

@testset "the momentum's factor as a kernel" begin
    for T in (Float32, Float64)
        M = Matrix{T}
        kernel = RKM._typed_kernel(RKM._refresh_factor_kernel, :refreshed; metric=M, factor=M, changed=Bool)
        metric, old = T.(METRIC), Matrix{T}(I, 3, 3)
        factor = invoke_kernel(kernel, metric, old, true)
        @test factor isa M
        @test factor ≈ RKM._refresh_factor(metric, old, true)
        @test factor * factor' * metric ≈ I
        # A metric that did not change keeps the factor it is given, which
        # here is not the metric's.
        @test old != factor
        @test invoke_kernel(kernel, metric, old, false) == old
    end
end

@testset "a round in the interpreter and in compiled Julia" begin
    references = Dict{String,Any}()
    for (label, case, rounds) in (("diagonal", DIAGONAL, ROUNDS.diagonal),
            ("diagonal, Float32", DIAGONAL32, ROUNDS.diagonal),
            ("dense", DENSE, ROUNDS.dense), ("dense, Float32", dense(Float32), ROUNDS.dense))
        @testset "$label" begin
            reference, result = interpreted(case, rounds), compiled(case, rounds)
            references[label] = reference
            worst = 0.0
            for round in 1:rounds, name in keys(reference[round])
                a, b = reference[round][name], result[round][name]
                apart = deviation(a, b)
                worst = max(worst, apart)
                # A value that is too far apart is shown with its round and its name.
                apart <= tolerance(case) || @test (round, name, a) == (round, name, b)
            end
            @test worst <= tolerance(case)
            println("$label: compiled Julia against the interpreter after $rounds rounds, largest scaled deviation ",
                worst)
            # The rounds did what they are here to cover: transitions with the old metric and with a new one.
            first_round, last_round = first(reference), last(reference)
            @test last_round.transitions > 10
            @test last_round.window_index == 1
            @test last_round.inverse_mass != first_round.inverse_mass
            if haskey(last_round, :momentum_factor)
                @test last_round.momentum_factor != first_round.momentum_factor
                @test last_round.momentum_factor * last_round.momentum_factor' * last_round.inverse_mass ≈ I
            end
        end
    end
    # The interpreter gives the same chain for the same key.
    @test isequal(interpreted(DIAGONAL, 1), references["diagonal"][1:1])
    # Another key gives another chain. A chain carries its key, so two states
    # differ before a number is drawn. What is compared is what the draws
    # decide, the place the chain has reached: a chain whose draws ignored its
    # key would reach one place under 17 and under 18.
    for (label, case, rounds) in (("diagonal", DIAGONAL, ROUNDS.diagonal), ("dense", DENSE, ROUNDS.dense))
        ours, other = last(references[label]), last(interpreted(case, rounds; state=case.fresh(; root=18)))
        @test (ours.chain_key, other.chain_key) == (17, 18)
        @test other.position != ours.position
        # The diagonal chain's running key is its own key with the count of its
        # transitions folded in, at the end of every round. The dense chain
        # counts the transitions of its two parts, which the next set holds.
        label == "diagonal" || continue
        @test all(round -> round.key === random_fold(17, round.transitions), references[label])
        @test other.key === random_fold(18, other.transitions) && other.transitions > 0
    end
end

# As in Python's loader, replace only the step, leaving a different average.
# One evaluation stops inside the first tree, before any fit can set the average.
const PARTIAL_STEP = 0.001 / 2
@testset "a partial first dense tree keeps the supplied step" begin
    function partial_start()
        state = DENSE.fresh()
        assign!(state, :segment_evaluations, 1)
        assign!(state, :step_size, PARTIAL_STEP)
        @test read!(state, :average_step) != PARTIAL_STEP
        state
    end
    case = merge(DENSE, (; fresh=partial_start))
    @testset "$label" for (label, run_round) in (("interpreter", interpreted), ("compiled Julia", compiled))
        after = only(run_round(case, 1))
        @test after.max_depth > 1
        @test after.evaluations == 1 && after.in_transition
        @test after.transitions == after.warmup_index == after.da_m == 0
        @test after.step_size === PARTIAL_STEP
        @test after.average_step === PARTIAL_STEP
    end
end

# Before a call for which the package does not answer, a driver asks of a name that may hold an array which
# the caller lent whether it does (`_julia_own!`, src/julia.jl). A pass over the finished driver leaves the
# question only where the name may hold one (src/julia_lent.jl). The momentum's draw of a stream is such a
# call, and is handed the position (the comment at the list in src/nuts_segment.jl). The run prints the names
# that each prepared round asks about. A warm-up that adapts centring keeps questions: the candidates of its
# centring are lent, and they reach the control it selects, the point it moves and the position by name.
@testset "the names a prepared round asks about before a call" begin
    # The text of a prepared round's driver, and the names of which it asks.
    function asked(case)
        text = RKM.RuntimeGeneratedFunctions.get_expression(first(prepared_round(case)).driver)
        names = String[]
        walk(x) = if x isa Expr
            x.head === :call && first(x.args) === :_julia_own! && push!(names, string(x.args[3]))
            foreach(walk, x.args)
        end
        walk(text)
        text, sort!(unique!(names))
    end
    # Each case is built and prepared inside a set of its own, and the new one comes last. No other test
    # builds a warm-up that adapts centring with a stream's draws, and none prepares the funnel's three
    # kernels as compiled Julia. If either fails, the two lines before it are printed, and the failure is
    # that set's alone and says nothing about the question.
    cases = ("diagonal" => () -> DIAGONAL, "dense" => () -> DENSE, "diagonal with centring adapted" => centring)
    @testset "$label" for (label, case) in cases
        text, names = asked(case())
        println("$label: the prepared round asks of ", length(names), " names whether they hold a lent array",
            isempty(names) ? "" : ": " * join(names, ", "))
        @test text isa Expr
        case === centring && @test !isempty(names)
    end
end

@testset "the dense warm-up's two keys" begin
    # Transition t of the warm-up draws under the first key with t folded in, counted from 1.
    after = last(interpreted(DENSE, ROUNDS.dense))
    @test after.phase == 1 && after.warmup_index > 0
    @test after.key === random_fold(17, after.warmup_index + after.in_transition)
    # The draws come from the second key, which is the first with 0 folded in:
    # the warm-up never draws under it.
    state = DENSE.fresh()
    @test read!(state, :sampling_key) === random_fold(17, 0)
    run!(state, DENSE.method)
    @test read!(state, :phase) == 4 && read!(state, :draw_index) == 8
    @test read!(state, :key) === random_fold(random_fold(17, 0), 8)
    # Every random number of a transition is a function of the transition's
    # key, so the two parts share no number while they share no such key. With
    # one integer for both keys, sampling transition t would draw the momentum
    # of warm-up transition t.
    draws = RKM._typed_randomness(warmuphmc_randomness(:stream), Float64)
    noise(root, t) = first(invoke_kernel(draws.momentum_and_tree, invoke_kernel(draws.transition_key, root, t),
        zeros(3), ones(3)))
    for t in 1:8
        @test random_fold(17, t) != random_fold(random_fold(17, 0), t)
        @test noise(17, t) != noise(random_fold(17, 0), t)
    end
    @test noise(17, 3) == noise(17, 3)
end

# --- JAX ------------------------------------------------------------------------------

state_json(x::Tuple) = Dict("tuple" => [state_json(v) for v in x])
state_json(x::AbstractArray) = Dict("dtype" => string(eltype(x)), "shape" => collect(size(x)),
    "values" => vec(permutedims(x, ndims(x):-1:1)) .|> json_value)
state_json(x::Number) = Dict("dtype" => string(typeof(x)), "value" => json_value(x))
json_value(x::AbstractFloat) = isfinite(x) ? x : isnan(x) ? "nan" : x > 0 ? "inf" : "-inf"
json_value(x) = x

# A chain's first state, and its state after `rounds` rounds of the interpreter.
function chain_states(case, rounds; state=case.fresh())
    written() = Dict(String(n) => state_json(read!(state, n)) for n in warmuphmc_carried(case.method))
    initial = written()
    for _ in 1:rounds
        run!(state, case.method.method)
    end
    Dict{String,Any}("initial" => initial, "final" => written())
end
# The emitted module of a warm-up and the states of a chain.
function write_case(directory, name, case, rounds)
    source = jax_source(case.method, warmuphmc_carried(case.method))
    # The module imports none of the package's Python functions for draws.
    @test !occursin("rkm_", source)
    write(joinpath(directory, "$name.py"), source)
    merge(chain_states(case, rounds), Dict{String,Any}("name" => name, "rounds" => rounds, "scales" => SCALES))
end
# The dense warm-up for a batch, in which Python counts the factorizations: the
# factor's kernel by itself in both modes of the runtime checks, with its result
# for a metric that changed, and the round in the mode that a batch is exported
# in, with the states of two chains.
function write_batch(directory)
    M = Matrix{Float64}
    refresh = RKM._typed_kernel(RKM._refresh_factor_kernel, :refreshed; metric=M, factor=M, changed=Bool)
    for mode in (:raise, :checkify)
        write(joinpath(directory, "factor_$mode.py"), jax_kernels((; refresh); runtime_checks=mode))
    end
    write(joinpath(directory, "dense_batch.py"),
        jax_source(DENSE.method, warmuphmc_carried(DENSE.method); runtime_checks=:checkify))
    old = M(I, 3, 3)
    Dict{String,Any}("metric" => state_json(METRIC), "old" => state_json(old),
        "new" => state_json(invoke_kernel(refresh, METRIC, old, true)),
        "chains" => [chain_states(DENSE, ROUNDS.dense; state=DENSE.fresh(; root)) for root in (17, 18)])
end
# What Python's `rkm_warmuphmc.warmuphmc_state` builds the same first state from.
loader(case) = Dict{String,Any}("spec" => warmuphmc_state_spec(case.method, case.prototype), "key" => 17,
    "position" => [0.3, -0.4, 0.2], "inverse_mass" => [0.5, 1.0, 1.5])
# The spec of the same warm-up, `diagonal` or `dense`, with the default draws, whose keys are JAX keys in Python.
native_spec(warmup) = (case = warmup(; mode=:native); warmuphmc_state_spec(case.method, case.prototype))
# The dense chain's first state has two keys, as `fixed_dense_state` takes
# them, a metric that is a matrix, and a step size, which the builder leaves
# at the prototype's. `folds` are keys that Python's `stream_fold` must give.
# A key from 2^63 is the key with its bits on both sides, so `bits` is what
# Python's `stream_key` must give for it. Such a key is written in decimal
# digits as a string, which every JSON reader takes as it stands. The later
# places have a key, a counter or both beyond 32 bits, so that each of the four
# words that the block takes has a value of its own.
const FOLDS = [(17, 0), (17, 1), (17, 40), (random_fold(17, 0), 1), (-5, 3), (17, -1),
    (typemax(UInt64), 0), (UInt64(2)^63, 7), (UInt64(2)^63 + 17, 1), (17, typemax(UInt64)),
    (0, 0), (17, 2^32 - 1), (17, 2^32), (2^32, 17), (3 * 2^32 + 5, 7 * 2^32 + 11), (typemin(Int64), typemax(Int64)),
    (random_fold(-5, 3), random_fold(17, 2)), (random_fold(17, 2), random_fold(-5, 3))]
dense_loader(case) = merge(loader(case), Dict{String,Any}("sampling_key" => random_fold(17, 0),
    "inverse_mass" => [METRIC[i, :] for i in axes(METRIC, 1)], "step_size" => 0.4,
    "partial_step" => PARTIAL_STEP,
    "folds" => [Dict{String,Any}("key" => string(key), "data" => string(data), "bits" => key % Int64,
                    "fold" => random_fold(key, data)) for (key, data) in FOLDS]))

# A `Float32` warm-up that draws from a stream, as a JAX module in JAX's 64-bit
# mode, from the state that Python's builder gives. A `Float32` module holds
# what `random_fold` gives as one of JAX's typed keys, so the builder gives
# the keys that a round computes in that form, and the chain's own key as the
# 64-bit integer. The case has a tolerance of its own and is not one of
# `cases`. Python runs it from the builder's state and writes what happened,
# with JAX's words where it refuses the state, and the test holds that the
# module agrees with the interpreter.
function write_float32_case(directory)
    case = merge(write_case(directory, "diagonal32", DIAGONAL32, ROUNDS.diagonal), loader(DIAGONAL32),
        Dict{String,Any}("float" => "Float32", "tolerance" => tolerance(DIAGONAL32)))
    write(joinpath(directory, "float32.json"), JSON.json(case))
    nothing
end
# What became of the case: `agrees`, `differs`, `refused` (by JAX, for the
# state's types), `fault` where Python's check of the state itself failed, or
# `not emitted` where Julia gave no module.
function float32_answer(directory, emission)
    emission === nothing || return Dict("outcome" => "not emitted", "words" => emission)
    file = joinpath(directory, "float32_answers.json")
    isfile(file) ? JSON.parsefile(file)["built"] : Dict("outcome" => "no answer", "words" => "")
end

@testset "a round in JAX" begin
    if haskey(ENV, "RK_JAX_PYTHON")
        mktempdir() do directory
            cases = [merge(write_case(directory, "diagonal", DIAGONAL, ROUNDS.diagonal), loader(DIAGONAL),
                    Dict{String,Any}("native_spec" => native_spec(diagonal))),
                merge(write_case(directory, "dense", DENSE, ROUNDS.dense), dense_loader(DENSE),
                    Dict{String,Any}("native_spec" => native_spec(dense), "batch" => write_batch(directory)))]
            write(joinpath(directory, "cases.json"), JSON.json(cases))
            emission = try
                write_float32_case(directory)
            catch error
                sprint(showerror, error)
            end
            python = ENV["RK_JAX_PYTHON"]
            script = joinpath(@__DIR__, "warmup_draws.py")
            environment = merge(ENV, Dict("JAX_PLATFORMS" => "cpu",
                "PYTHONPATH" => joinpath(pkgdir(ReactiveKernelMethods), "python")))
            @test success(pipeline(setenv(`$python $script $directory`, environment); stdout, stderr))
            answer = float32_answer(directory, emission)
            # The words are printed whatever the outcome, so that a refusal
            # is read in the log with what JAX said.
            println("diagonal, Float32, in JAX from the builder's state: ", answer["outcome"], ". ", answer["words"])
            @test answer["outcome"] == "agrees"
        end
    else
        @test_skip "set RK_JAX_PYTHON to run the warm-ups' draw kernels in JAX"
    end
end

end
