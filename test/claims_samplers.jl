module ClaimsSamplers

# Three claims about every shipped native sampler, checked on one preparation
# of each.
#
# 1. Warm allocations of the prepared, buffer-writing form: the method
#    `prepare_julia` compiles, called again on buffers it has already written.
#    That form is optional. `run!`, `run_resolved` and `advance!` interpret the
#    same methods and allocate; nothing here is about them. Each sampler is
#    measured at two dimensions. A case that allocates today is not weakened:
#    `KNOWN_ALLOCATIONS` records its bytes, its zero assertion is
#    `@test_broken`, and a second assertion keeps the bytes from growing.
#    Remove an entry when its case reaches zero.
#
# 2. Emitter fallbacks. The Julia driver calls ReactiveKernels' prepared
#    kernel where it does not write a pure kernel as arithmetic of its own
#    (`_julia_math` declines, or the call has several results), and the JAX
#    module calls ReactiveKernels' own `jax_source` function where
#    `_jax_inline` does not write the kernel into the method's body. Both pass
#    silently. `EMITTER_FALLBACKS` records the quantities each sampler computes
#    that way today, and the test fails when a sampler adds one. An entry that
#    no longer applies is printed, not failed.
#
# 3. `only_saves_work`. A text that states a guard claims that the guarded
#    statements change no result where its condition is false. Compiled Julia
#    tests the condition; emitted JAX and the kernel for C, C++ and
#    WebAssembly run the statements always. Every program here is run on its
#    entry values both ways (`check_only_saves_work`): the outputs must be the
#    same bits, and a guard must have been false at least once. `GUARDED`
#    holds the number of guards of each sampler that has any, so a sampler
#    that gains a guard fails until it is listed, and is checked from then on.
#
# The first run of a new case fails and prints what it measured; the tables
# below are filled from that print. The NUTS transition and its leaf advance
# have their allocation test in `julia.jl`; the segment here repeats that
# transition.
using Test
import ReactiveKernelMethods as RKM
include("claims_fixtures.jl")

const DIMENSIONS = (2, 5)

# Bytes one warm call allocates today, by case. Measured on Julia 1.10.12 with
# ReactiveKernels 0.2.267 (23 December 2026). The NUTS segment allocates
# nothing in all eight cases and has no entry, and neither has a Metropolis or
# HMC step whose draws are given. A step with fresh draws makes the arrays it
# draws. The rounds that adapt the centring allocate in the leaf score, some kB
# for every evaluation. A window's number is the sum over its rounds. A window
# with a fixed centring makes four arrays of the dimension's size where it
# ends: the sums of the recorded positions and gradients and of their squares
# are emptied with `zero(total)`, which is a new array each (`shifted_sums` in
# `src/adaptation.jl`). `zero.(total)` fills the held one.
const KNOWN_ALLOCATIONS = Dict{String,Int}(
    "metropolis, d=2, step with fresh draws" => 80,
    "metropolis, d=5, step with fresh draws" => 96,
    "hmc, diagonal metric, d=2, step with fresh draws" => 160,
    "hmc, diagonal metric, d=5, step with fresh draws" => 192,
    "hmc, dense metric, d=2, step with fresh draws" => 256,
    "hmc, dense metric, d=5, step with fresh draws" => 448,
    "riemannian hmc, d=2, accepting step" => 8256,
    "riemannian hmc, d=2, rejecting step" => 448,
    "riemannian hmc, d=2, step with fresh draws" => 12272,
    "riemannian hmc, d=5, accepting step" => 13376,
    "riemannian hmc, d=5, rejecting step" => 640,
    "riemannian hmc, d=5, step with fresh draws" => 17824,
    "warmuphmc window, d=2, 7 rounds" => 320,
    "warmuphmc window, d=5, 7 rounds" => 384,
    "warmuphmc window, adaptive centring, d=2, 7 rounds" => 296704,
    "warmuphmc window, adaptive centring, d=5, 7 rounds" => 332336,
)

# Cases `prepare_julia` cannot compile today, or whose prepared method throws.
# None: every case prepares and runs.
const KNOWN_UNPREPARED = Set{String}()

# Quantities each emitter passes on whole today, by sampler, at the first of
# `DIMENSIONS`: `julia` while preparing, `jax` while emitting the module.
# A name that starts with `#` is a local of an update method and carries the
# position of its instruction, so it changes when the method's text moves it.
# `jax_source` refuses the segment's program: it asks for the type of the
# input `variates`. The package's JAX form of a segment is one ReactiveKernels
# kernel, `nuts_segment_kernel`, which this emitter does not write.
# Why the warm-up's quantities that are new in 0.1.93 are passed on:
# - `block_means`: the kernel of a chain's blocks has six results, and the
#   Julia driver writes a kernel of one result (`_julia_call!`).
# - `stopped`: it reads one entry of an array, `verdict[1]`. The driver writes
#   an index into a tuple only.
# - `log_density_rise`: it calls `length(position)`. Of a whole array the
#   driver writes `+`, `-`, a product with a scalar and a quotient by one.
# - `centering_gap`: it loops over the candidates and makes arrays of its own.
# - In JAX the emitter writes a kernel into the method's body when RK's source
#   for it is one function. `row_returns`, `log_density_rise`, `block_means`
#   and `centering_gap` call a `@traceable` function, which RK writes as a
#   second one.
const EMITTER_FALLBACKS = Dict{String,Any}(
    "metropolis" => (;
        julia = Symbol[],
        jax = [Symbol("#metropolis!_7_accepted")]),
    "hmc, diagonal metric" => (;
        julia = Symbol[],
        jax = [Symbol("#hmc!_13_accepted"), :gradient, :logdensity]),
    "hmc, dense metric" => (;
        julia = Symbol[],
        jax = [Symbol("#hmc!_13_accepted"), :gradient, :logdensity]),
    "riemannian hmc" => (;
        julia = [Symbol("#generalized_leapfrog!_50_residual"), Symbol("#generalized_leapfrog!_50_result"),
            Symbol("#generalized_leapfrog!_92_residual"), Symbol("#generalized_leapfrog!_92_result"), Symbol("#joint16"),
            Symbol("#riemannian_hmc!_24_reverse_error"), :dH_dq],
        jax = [Symbol("#joint16"), Symbol("#riemannian_hmc!_24_accepted"), :dH_dq, :factor, :gradient, :log_volume,
            :logdensity, :metric, :metric_jacobian, :precision]),
    "nuts segment of 4, dynamichmc, diagonal" => (;
        julia = [:choice_key, :forward, :key, :momentum0, :step_size, :subtree_key, :take],
        jax = "refused: ArgumentError"),
    "nuts segment of 4, dynamichmc, lowrank" => (;
        julia = [Symbol("#velocity_of_134_result"), Symbol("#velocity_of_136_result"),
            Symbol("#velocity_of_148_result"), Symbol("#velocity_of_150_result"), Symbol("#velocity_of_179_result"),
            Symbol("#velocity_of_181_result"), Symbol("#velocity_of_193_result"), Symbol("#velocity_of_195_result"),
            Symbol("#velocity_of_93_result"), Symbol("#velocity_of_95_result"), :choice_key, :forward, :key,
            :lowrank_metric, :momentum0, :step_size, :subtree_key, :take, :velocity],
        jax = "refused: ArgumentError"),
    # No join computes a velocity, so none of the kernel calls above is among these.
    "nuts segment of 4, dynamichmc, lowrank, kept velocities" => (;
        julia = [:choice_key, :forward, :key, :lowrank_metric, :momentum0, :step_size, :subtree_key, :take, :velocity],
        jax = "refused: ArgumentError"),
    "nuts segment of 4, blackjax, diagonal" => (;
        julia = [:choice_key, :forward, :key, :momentum0, :step_size, :subtree_key, :take],
        jax = "refused: ArgumentError"),
    "nuts segment of 4, blackjax, lowrank" => (;
        julia = [:choice_key, :drift_velocity, :forward, :key, :lowrank_metric, :momentum0, :step_size, :subtree_key,
            :take, :v_a, :velocity],
        jax = "refused: ArgumentError"),
    "warmuphmc window" => (;
        julia = [:block_means, :halo_sum_g, :halo_sum_gg, :halo_sum_q, :halo_sum_qq, :inverse_mass, :log_densities,
            :log_density_rise, :sampling_depths, :stopped, :variance_cond, :warmup_depths],
        jax = [Symbol("#condition7"), :block_means, :da_log_step, :da_log_step_bar, :da_mu, :gradient, :half_size,
            :half_weight, :inverse_mass, :log_densities, :log_density_rise, :logdensity, :mass, :sampling_depths,
            :stopped, :summary, :thin, :variance_cond]),
    "warmuphmc window, adaptive centring" => (;
        julia = [:block_means, :centering_acc, :centering_gap, :halo_g_added, :halo_g_dropped, :halo_q_added,
            :halo_q_dropped, :halo_sum_g, :halo_sum_gg, :halo_sum_q, :halo_sum_qq, :inverse_mass, :leaf_location,
            :leaf_model, :log_densities, :log_density_rise, :model_position, :pending_control, :sampling_depths,
            :stopped, :transport_pending, :variance_cond, :warmup_depths],
        jax = [Symbol("#condition8"), :block_means, :centering_acc, :centering_gap, :da_log_step, :da_log_step_bar,
            :da_mu, :gradient, :half_size, :half_weight, :halo_slot, :inverse_mass, :leaf_location, :leaf_model,
            :log_densities, :log_density_rise, :logdensity, :mass, :moved_position, :pending_control, :row_model,
            :row_returns, :sampling_depths, :stopped, :summary, :thin, :variance_cond]),
)

# Guarded branches in each sampler's program; a sampler without an entry has none.
# All are the two further turn tests of a NUTS join, at its three calls.
const GUARDED = Dict{String,Int}(
    "nuts, dynamichmc" => 3,
    "nuts, stan" => 3,
    "nuts, dynamichmc, dense" => 3,
    "nuts advance, dynamichmc, lowrank" => 3,
    "nuts segment of 4, dynamichmc, diagonal" => 3,
    "nuts segment of 4, dynamichmc, lowrank" => 6,
    "nuts segment of 4, dynamichmc, lowrank, kept velocities" => 6,
    "warmuphmc window" => 3,
    "warmuphmc window, adaptive centring" => 3,
)

const MEASURED = Pair{String,Any}[]
const PASSED_ON = Pair{String,Any}[]

# The guards of one program on its entry values (claim 3).
function guard_claims(name, program, values)
    found = RKM.check_only_saves_work(program, values...)
    @test (name, found.guards) == (name, get(GUARDED, name, 0))
    iszero(found.guards) && return nothing
    @test (name, found.differ) == (name, Symbol[])
    @test (name, found.skipped > 0) == (name, true)
    # No shipped guard costs a call of the model, so a target that does not test guards runs each always.
    @test (name, RKM._count_guards(RKM._run_guarded(program))) == (name, 0)
    nothing
end

function claim(label, bytes)
    push!(MEASURED, label => bytes)
    known = get(KNOWN_ALLOCATIONS, label, 0)
    if known == 0
        @test (label, bytes) == (label, 0)
    else
        @test_broken (label, bytes) == (label, 0)
        # Byte counts differ between Julia versions.
        v"1.10" <= VERSION < v"1.11" && @test (label, bytes) <= (label, known)
    end
    nothing
end

# What `f` returns, or the exception it throws.
function attempt(f)
    try
        f()
    catch error
        error isa InterruptException && rethrow()
        error
    end
end

function unprepared(label, error)
    refusal = first(split(sprint(showerror, error), '\n'))
    push!(MEASURED, label => "not prepared: " * refusal)
    label in KNOWN_UNPREPARED ? (@test_broken false) : (@test (label, refusal) == (label, nothing))
    nothing
end
# A listed case that prepares and runs is an unexpected pass: remove its entry.
prepares(label) = (label in KNOWN_UNPREPARED && @test_broken true; nothing)

# --- Emitter fallbacks ----------------------------------------------------------

# A derived tuple's name carries a counter of the session; drop it.
stable(name::Symbol) = Symbol(replace(String(name), r"(##[^#]+)#\d+" => s"\1"))
passed_on(log, emitter) = sort!(unique!(Symbol[stable(output) for (e, output) in log if e === emitter]))

# What `prepare` returns, and the quantities the Julia driver passed on whole.
function recorded(prepare)
    prepared, log = RKM._recording_emitter_fallbacks(prepare)
    prepared, passed_on(log, :julia_math)
end

function fallback_claims(name, julia, emit_jax)
    emitted = attempt(() -> passed_on(last(RKM._recording_emitter_fallbacks(emit_jax)), :jax_inline))
    jax = emitted isa Exception ? "refused: $(nameof(typeof(emitted)))" : emitted
    push!(PASSED_ON, name => (; julia, jax))
    known = get(EMITTER_FALLBACKS, name, (julia=Symbol[], jax=Symbol[]))
    for (emitter, found) in pairs((; julia, jax))
        if found isa String || known[emitter] isa String
            @test (name, emitter, found) == (name, emitter, known[emitter])
        else
            @test (name, emitter, setdiff(found, known[emitter])) == (name, emitter, Symbol[])
            stale = setdiff(known[emitter], found)
            isempty(stale) || println("claims_samplers: EMITTER_FALLBACKS[\"$name\"].$emitter can shrink by ", stale)
        end
    end
end

emitted_text(x::AbstractString) = String(x)
emitted_text(x) = sprint(show, Base.remove_linenums!(deepcopy(x)))

@testset "the fallback recorder records only inside a recording, and changes no emitted text" begin
    RKM._emitter_fallback!(:julia_math, :unrecorded)
    @test RKM._recording_emitter_fallbacks(() -> RKM._emitter_fallback!(:jax_inline, :recorded)) ==
        (nothing, [(:jax_inline, :recorded)])
    @test isnothing(RKM._EMITTER_FALLBACKS[])
    @test_throws ErrorException RKM._recording_emitter_fallbacks(() -> error("stop"))
    @test isnothing(RKM._EMITTER_FALLBACKS[])
    @test stable(Symbol("##joint#225")) === Symbol("##joint") && stable(:logdensity) === :logdensity
    case = metropolis_case(2)
    for emit in (() -> julia_expr(prepared_sampler(case)), () -> jax_source(case.sampler))
        @test emitted_text(first(RKM._recording_emitter_fallbacks(emit))) == emitted_text(emit())
    end
end

# --- Standard transitions ---------------------------------------------------------

# One step of a prepared standard transition from the previous result `r`.
@inline replay(p, r, ::Val{C}, variates) where {C} = transition!(p; NamedTuple{C}(r)..., variates...)
@inline seeded(p, rng, r, ::Val{C}) where {C} = transition!(p, rng; NamedTuple{C}(r)...)
replay_bytes(p, r::R, carried::Val, variates::V) where {R,V} = @allocated replay(p, r, carried, variates)
seeded_bytes(p, rng, r::R, carried::Val) where {R} = @allocated seeded(p, rng, r, carried)

agree(a, b) = isapprox(a, b; rtol=1e-9, atol=1e-11, nans=true)

# A prepared step returns arrays of one of its two buffers and writes the
# other, so each measured step continues a chain: two steps of the same kind
# from the transition's own entry, then the measured third. The step with
# fresh draws includes the draw of its variates.
function standard_claims(name, case, d)
    label = "$name, d=$d"
    emit_jax() = jax_source(case.sampler)
    prepared = attempt() do
        p, julia = recorded(() -> prepared_sampler(case))
        (; p, julia, first_step=transition!(p))
    end
    if prepared isa Exception
        d == first(DIMENSIONS) && fallback_claims(name, "refused: $(nameof(typeof(prepared)))", emit_jax)
        return unprepared(label, prepared)
    end
    prepares(label)
    (; p, julia, first_step) = prepared
    d == first(DIMENSIONS) && fallback_claims(name, julia, emit_jax)
    d == first(DIMENSIONS) && guard_claims(name, case.sampler.program,
        Tuple(case.sampler.inputs[n] for n in case.sampler.program.inputs))
    carried = case.carried
    interpreted = run!(case.sampler)
    @test keys(first_step) == keys(interpreted)
    @test (label, [k for k in keys(first_step) if !agree(first_step[k], interpreted[k])]) == (label, Symbol[])
    paths = map((("accepting", case.accept), ("rejecting", case.reject))) do (path, variates)
        r = replay(p, replay(p, transition!(p), carried, variates), carried, variates)
        claim("$label, $path step", replay_bytes(p, r, carried, variates))
        r.accepted
    end
    @test (label, paths) == (label, (true, false))
    rng = Xoshiro(71)
    r = seeded(p, rng, seeded(p, rng, transition!(p), carried), carried)
    claim("$label, step with fresh draws", seeded_bytes(p, rng, r, carried))
end

# --- Resolved programs --------------------------------------------------------------

function program_bytes(workspace, destinations, oracle::F, arguments::A) where {F,A}
    transition!(workspace, destinations, oracle; inputs=arguments)
    @allocated transition!(workspace, destinations, oracle; inputs=arguments)
end
function program_claims(name, case, d)
    label = "$name, d=$d"
    emit_jax() = jax_source(case.program; prototypes=case.prototypes)
    prepared = attempt() do
        (workspace, destinations, arguments), julia = recorded(() -> prepared_program(case))
        transition!(workspace, destinations, case.oracle; inputs=arguments)
        (; workspace, destinations, arguments, julia)
    end
    if prepared isa Exception
        d == first(DIMENSIONS) && fallback_claims(name, "refused: $(nameof(typeof(prepared)))", emit_jax)
        return unprepared(label, prepared)
    end
    prepares(label)
    (; workspace, destinations, arguments, julia) = prepared
    d == first(DIMENSIONS) && fallback_claims(name, julia, emit_jax)
    d == first(DIMENSIONS) && guard_claims(name, case.program, arguments)
    claim(label, program_bytes(workspace, destinations, case.oracle, arguments))
end

# --- WarmupHMC's round ----------------------------------------------------------------

round_bytes(workspace, destinations, oracle::F, state::S) where {F,S} =
    @allocated transition!(workspace, destinations, oracle; inputs=state)

# Every round of a chain's first window, twice from the same start: once to
# warm every branch, once measured. A round reads one buffer set and writes
# the other. Each measured round runs again to return its values.
function warmup_window(workspace, first_round, case)
    buffers = (map(destination, first_round.values), map(destination, first_round.values))
    window = findfirst(==(:window_index), case.carried)
    passes = map((false, true)) do measure
        state, turn, bytes, rounds = first_round.values, 1, 0, 0
        while state[window] == first_round.values[window]
            turn = 3 - turn
            measure && (bytes += round_bytes(workspace, buffers[turn], case.oracle, state))
            state = transition!(workspace, buffers[turn], case.oracle; inputs=state)
            (rounds += 1) > 1000 && error("the warm-up window did not end in 1000 rounds")
        end
        (; bytes, rounds)
    end
    last(passes)
end
function warmup_claims(name, case, d)
    label = "$name, d=$d"
    first_round = warmup_round(case)
    emit_jax() = jax_source(case.method, case.carried)
    prepared = attempt() do
        workspace, julia = recorded(() ->
            prepare_julia(first_round.program, first_round.prototypes; gradient=case.gradient))
        transition!(workspace, map(destination, first_round.values), case.oracle; inputs=first_round.values)
        (; workspace, julia)
    end
    if prepared isa Exception
        d == first(DIMENSIONS) && fallback_claims(name, "refused: $(nameof(typeof(prepared)))", emit_jax)
        return unprepared(label, prepared)
    end
    prepares(label)
    d == first(DIMENSIONS) && fallback_claims(name, prepared.julia, emit_jax)
    d == first(DIMENSIONS) && guard_claims(name, first_round.program, first_round.values)
    measured = warmup_window(prepared.workspace, first_round, case)
    @test measured.rounds > 1
    claim("$label, $(measured.rounds) rounds", measured.bytes)
end

# --- Every shipped native sampler -------------------------------------------------------

function shipped()
    cases = Any[("metropolis", standard_claims, metropolis_case), ("hmc, diagonal metric", standard_claims, hmc_case),
        ("hmc, dense metric", standard_claims, d -> hmc_case(d; dense=true)),
        ("riemannian hmc", standard_claims, riemannian_case)]
    for rule in (:dynamichmc, :blackjax), metric in (:diagonal, :lowrank)
        push!(cases, ("nuts segment of 4, $rule, $metric", program_claims, d -> segment_case(d; rule, metric)))
    end
    # The form a caller of compiled Julia asks for (`keep_velocities`).
    push!(cases, ("nuts segment of 4, dynamichmc, lowrank, kept velocities", program_claims,
        d -> segment_case(d; rule=:dynamichmc, metric=:lowrank, keep_velocities=true)))
    push!(cases, ("warmuphmc window", warmup_claims, warmup_case))
    push!(cases, ("warmuphmc window, adaptive centring", warmup_claims, framed_warmup_case))
    cases
end

function report()
    println("claims_samplers: bytes per warm call of the prepared form")
    for (label, bytes) in MEASURED
        println("  ", rpad(label, 62), bytes)
    end
    println("claims_samplers: quantities each emitter passes on whole, at d=", first(DIMENSIONS))
    for (name, found) in PASSED_ON
        println("  ", repr(name), " => ", found, ",")
    end
    flush(stdout)
end

@testset "prepared samplers: a warm call allocates nothing, and emitters pass on only the recorded kernels" begin
    @testset "$name, d=$d" for (name, claims, build) in shipped(), d in DIMENSIONS
        seconds = @elapsed claims(name, build(d), d)
        println("claims_samplers: ", name, ", d=", d, ", ", round(seconds; digits=1), " s")
        flush(stdout)
    end
    # Printed also when a case above failed.
    report()
end

# The NUTS transition and its leaf advance are not among the cases above
# (`julia.jl` has their allocations). They are built from the same text, so
# their guards are checked here: with the velocities computed for a join, with
# Stan's rule, with the velocities kept (the dense metric), and in the leaf
# advance.
@testset "guards of the NUTS transition and of its leaf advance" begin
    d = first(DIMENSIONS)
    for (name, case) in ("nuts, dynamichmc" => nuts_case(d; rule=:dynamichmc), "nuts, stan" => nuts_case(d; rule=:stan),
            "nuts, dynamichmc, dense" => nuts_case(d; rule=:dynamichmc, dense=true),
            "nuts advance, dynamichmc, lowrank" => advance_case(d; rule=:dynamichmc, metric=:lowrank))
        guard_claims(name, case.program, map(n -> case.prototypes[n], case.inputs))
    end
end

end
