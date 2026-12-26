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
# 4. Stores that ask. A compiled driver lends the arrays of the inputs that
#    its method only reads. A store asks whether its value is one of them,
#    and keeps it where it would copy it; a call that the package does not
#    answer for is given a copy. The driver writes a question only where the
#    value may be one of those arrays (julia_lent.jl), and `ASKING` holds the
#    number of places of each driver that ask. So a change that makes stores
#    ask again fails here and not in a timing job. A driver without an entry
#    is printed with its numbers and marked broken until it has one.
#
# The first run of a new case fails and prints what it measured; the tables
# below are filled from that print. The NUTS transition and its leaf advance
# have their allocation test in `julia.jl`; the segment here repeats that
# transition.
using Test
import ReactiveKernelMethods as RKM
include("claims_fixtures.jl")

const DIMENSIONS = (2, 5)

# Bytes one warm call allocates, by case. The numbers are those of Julia
# 1.10.12 with ReactiveKernels 0.2.267 (23 December 2026). No case was
# measured with a later ReactiveKernels; the run that moves the floor measures
# them again. What that measurement found: the NUTS segment allocated nothing
# in any of its cases and has no entry, and neither has a Metropolis or HMC
# step whose draws are given. A step with fresh draws makes the arrays it
# draws. The rounds that adapt the centring allocated for every evaluation, in
# the leaf score and in the cells' own maps. A leaf score prepared alone made
# 336 bytes at 2 cells: the vector of unit weights and one `permutedims`. The
# case "warmuphmc leaf score alone" prepares it so and holds that number. A
# window's number is the sum over its rounds. A window with a fixed centring
# allocated nothing and has no entry. No round of that window holds a draw.
# The rounds that do are a case of their own, "rounds with draws", whose
# number is the sum over those rounds alone. The round of a restart counts
# too. With adaptive centring the leaf score added its bytes, and the rounds
# are those of the chain's first epoch alone: the measurement ends where a
# restart selects another control.
#
# The rounds with draws and a fixed centring have no entry. That is written
# for ReactiveKernels 0.2.328 or later, and it rests on no measurement of this
# package. With 0.2.267 such a round made 592 bytes, whatever it held (1184
# for 2 rounds at d=2, 2368 for 4 rounds at d=5), all of them in the kernel of
# the chain's blocks (`_stream_block_update`): 12 small objects, made by the
# six `permutedims` of a held vector in that text. That kernel, prepared alone
# with ReactiveKernels 0.2.328 on Julia 1.10, was measured at 0 bytes a call.
# So was the kernel of the candidates' frames (`_candidate_frames`), whose one
# `permutedims` made 96 bytes a call before. Neither measurement ran a round
# of this package. So the two cases are expected at zero and not known to be
# there: a case that still allocates fails its zero assertion, which prints
# the bytes, and gets its entry back with that number.
#
# The four entries with adaptive centring and the one of the leaf score alone
# are still the numbers of 0.2.267 and are expected to shrink. The leaf score
# alone is expected to lose the 96 bytes of its `permutedims` and to keep the
# vector of unit weights. The two of a window are expected not to reach zero:
# a window made 43872 and 50848 bytes in 56 evaluations at most, 783 and 908
# an evaluation or more, and a leaf score made at most 336 of them. For the
# two of rounds with draws no such count holds: with the 592 bytes a round
# taken off, 288 and 244 bytes an evaluation or more are left, and one leaf
# score made more than that. An entry whose case reaches zero fails the file
# as an unexpected pass and leaves the table. The second assertion holds for
# any number that is not above the entry.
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
    "warmuphmc window, adaptive centring, d=2, 7 rounds" => 43872,
    "warmuphmc window, adaptive centring, d=5, 7 rounds" => 50848,
    "warmuphmc rounds with draws, adaptive centring, d=2, 2 rounds" => 5792,
    "warmuphmc rounds with draws, adaptive centring, d=5, 3 rounds" => 7632,
    "warmuphmc leaf score alone, 2 cells, 11 candidates" => 336,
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
# - `centering_gap`: it loops over the candidates and makes arrays of its own.
# - `stopped` and `log_density_rise` are in the JAX lists alone. The Julia
#   driver writes `verdict[1]` and `length(position)` as they stand. That
#   rests on RK 0.2.267 writing each as a plain call, of `getindex` and of
#   `length`.
# - In JAX the emitter writes a kernel into the method's body when RK's source
#   for it is one function of plain assignments. `row_returns`,
#   `log_density_rise`, `block_means` and `centering_gap` call a `@traceable`
#   function, which RK writes as a second one. `stopped` reads `verdict[1]`,
#   and RK's source checks that index with a function of its own (`_rk_check`),
#   called on a line that is no assignment.
# - The sums a recorder empties or replaces (`halo_sum_*`, `moved_sum_*`,
#   `halo_*_added`, `halo_*_dropped`) are in neither list. For Julia that rests
#   on how `shifted_sums` writes its zeros. `empty!` has `zero(total)` as the
#   whole of a line, one broadcast in RK's text, which the driver writes.
#   `replace!` has `zero.(shift)` with the dot, a part of the broadcast of
#   `ifelse.`. Without the dot the zeros would be a step of their own (since RK
#   0.2.289), RK would join the two steps into one call that the driver does not
#   read (since RK 0.2.343), and `halo_*_added` and `halo_*_dropped` would be
#   passed on with adaptive centring. `test/julia.jl` has such kernels, under
#   `@test_broken`.
# Dual averaging since 0.1.96, where its arithmetic is functions over the record
# of its state (`src/dual_averaging.jl`) and the state gives a function the
# fields as a record written in the call: the calls in `restart!` and `fit!` are
# passed on. The Julia driver writes no kernel that makes a record, and in JAX
# the function called is `@traceable`. Each call is a local of its update, and so
# is each field read from its result: their names carry the number of quantities
# the method had when the update was written into it, one number for every place
# that calls the update. The warm-up calls `restart!` at two places and `fit!` at
# one. The JAX lists had `da_mu`, `da_log_step` and `da_log_step_bar` up to
# 0.1.95, where each was a kernel of its own; each is now a field read from the
# record.
const EMITTER_FALLBACKS = Dict{String,Any}(
    "metropolis" => (;
        julia = Symbol[],
        jax = [Symbol("#metropolis!_7_accepted"), Symbol("#metropolis!_7_log_acceptance"),
            Symbol("#metropolis!_7_start")]),
    "hmc, diagonal metric" => (;
        julia = [Symbol("#hmc!_13_finite_gradient")],
        jax = [Symbol("#hmc!_13_accepted"), Symbol("#hmc!_13_energy0"), Symbol("#hmc!_13_log_acceptance"),
            :gradient, :logdensity]),
    "hmc, dense metric" => (;
        julia = [Symbol("#hmc!_13_finite_gradient")],
        jax = [Symbol("#hmc!_13_accepted"), Symbol("#hmc!_13_energy0"), Symbol("#hmc!_13_log_acceptance"),
            :gradient, :logdensity]),
    "riemannian hmc" => (;
        julia = [Symbol("#generalized_leapfrog!_51_residual"), Symbol("#generalized_leapfrog!_51_result"),
            Symbol("#generalized_leapfrog!_93_residual"), Symbol("#generalized_leapfrog!_93_result"), Symbol("#joint16"),
            Symbol("#riemannian_hmc!_24_finite_gradient"), Symbol("#riemannian_hmc!_24_reverse_error"), :dH_dq],
        jax = [Symbol("#joint16"), Symbol("#riemannian_hmc!_24_accepted"), Symbol("#riemannian_hmc!_24_holds"),
            Symbol("#riemannian_hmc!_24_log_acceptance"), :dH_dq, :factor, :gradient, :log_volume,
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
        julia = [Symbol("#fit!_331_record"), Symbol("#restart!_136_record"), Symbol("#restart!_351_record"),
            :block_means, :inverse_mass, :log_densities, :sampling_depths, :variance_cond, :warmup_depths],
        jax = [Symbol("#condition8"), Symbol("#fit!_331_record"), Symbol("#restart!_136_record"),
            Symbol("#restart!_351_record"), :block_means, :gradient, :half_size, :half_weight, :inverse_mass,
            :log_densities, :log_density_rise, :logdensity, :mass, :sampling_depths, :stopped, :summary, :thin,
            :variance_cond]),
    "warmuphmc window, adaptive centring" => (;
        julia = [Symbol("#fit!_353_record"), Symbol("#restart!_147_record"), Symbol("#restart!_374_record"),
            :block_means, :centering_acc, :centering_gap, :inverse_mass, :leaf_location, :leaf_model, :log_densities,
            :model_position, :pending_control, :sampling_depths, :transport_pending, :variance_cond, :warmup_depths],
        jax = [Symbol("#condition9"), Symbol("#fit!_353_record"), Symbol("#restart!_147_record"),
            Symbol("#restart!_374_record"), :block_means, :centering_acc, :centering_gap, :gradient, :half_size,
            :half_weight, :halo_slot, :inverse_mass, :leaf_location, :leaf_model, :log_densities, :log_density_rise,
            :logdensity, :mass, :moved_position, :pending_control, :row_model, :row_returns, :sampling_depths,
            :stopped, :summary, :thin, :variance_cond]),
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

# Places of each driver that ask for a lent input: stores that keep one
# (`_julia_keep!`), stores of several results that do (`_julia_results!` with
# the lent arrays), and copies before a call that the package does not answer
# for (`_julia_own!`). The five drivers are those whose questions were counted
# on 24 December 2026, when every such store asked: they had 6+0+2, 56+2+1,
# 74+1+1, 88+1+27 and 145+4+54 places and asked 10, 122, 49, 87 and 5852 times
# in a warm call. The numbers below are those of the same five texts with a
# question only where a value may be a lent array; by the counts of that day
# they ask 0, 12, 21, 21 and 214 times. A store of a quantity that has no
# storage does not ask and is not among them: no array is in what such a
# quantity holds.
const ASKING = Dict{String,@NamedTuple{keep::Int,results::Int,own::Int}}(
    "hmc step, diagonal metric, d=20" => (keep=0, results=0, own=0),
    "nuts transition, dynamichmc, diagonal metric, d=20" => (keep=9, results=1, own=0),
    "nuts advance, dynamichmc, diagonal metric, d=20" => (keep=18, results=1, own=0),
    "nuts advance, dynamichmc, lowrank metric, d=20" => (keep=6, results=1, own=3),
    "nuts segment of 16, dynamichmc, lowrank metric, d=20" => (keep=5, results=2, own=3),
)

const MEASURED = Pair{String,Any}[]
const PASSED_ON = Pair{String,Any}[]
const REPEATED = Pair{String,Any}[]
const ASKED = Pair{String,Any}[]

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
    # The name of an equation that a method builds a second time, as that of two held states of one text.
    @test RKM._jax_stem(Symbol("##joint#225#2")) == RKM._jax_stem(Symbol("##joint#225")) == "joint"
    case = metropolis_case(2)
    for emit in (() -> julia_expr(prepared_sampler(case)), () -> jax_source(case.sampler))
        @test emitted_text(first(RKM._recording_emitter_fallbacks(emit))) == emitted_text(emit())
    end
end

# --- Stores that ask ------------------------------------------------------------------

# The places of a driver that ask for a lent input, and whether the driver
# makes the list of the lent arrays (`input_leaves`).
function asking(workspace)
    keep = results = own = 0
    lists = false
    walk(x) = if x isa Expr
        if x.head === :call
            f = first(x.args)
            keep += f === :_julia_keep!
            results += f === :_julia_results! && length(x.args) == 5
            own += f === :_julia_own!
        elseif x.head === :(=)
            name = first(x.args)
            lists |= name isa Symbol && startswith(String(name), "input_leaves")
        end
        foreach(walk, x.args)
    end
    walk(RKM.RuntimeGeneratedFunctions.get_expression(workspace.driver))
    (; keep, results, own), lists
end

function asking_claims(name, workspace)
    found, lists = asking(workspace)
    push!(ASKED, name => found)
    # A driver in which no place asks makes no list of the lent arrays.
    @test (name, lists) == (name, sum(found) > 0)
    known = get(ASKING, name, nothing)
    isnothing(known) ? (@test_broken (name, found) == (name, known)) : (@test (name, found) == (name, known))
    nothing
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
    d == first(DIMENSIONS) && asking_claims(name, p.workspace)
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
    d == first(DIMENSIONS) && asking_claims(name, workspace)
    d == first(DIMENSIONS) && guard_claims(name, case.program, arguments)
    claim(label, program_bytes(workspace, destinations, case.oracle, arguments))
end

# --- A chain's round through the checker ----------------------------------------------

# `check_program` follows a round of a chain to its end (0.1.94), so a round
# is held to it here: the plain check passes. The strict check reports each
# computation of a quantity that some path reaches with the quantity current,
# which is work the emitted round does twice on that path. `ROUND_REPEATS`
# holds, by round, the quantity of each instruction it reports today, in the
# order of the reports; all are pure, none is a call of the model. A round
# that gains one fails. An entry that no longer applies is printed, not
# failed. A quantity that the text does not name (its name starts with `#`
# and ends in a number that moves with the text) is held by what it computes.
#
# What this does not catch. The table holds quantities and how often each is
# reported, not places: a round that computes a quantity twice at a new place
# and no longer at an old one passes. And the strict check reports a
# `compute`, so a second call of the model is not in its reach; the counts of
# evaluations in the claims hold that.
#
# Two are needed, in both rounds of the warm-up: `logdensity` and `gradient`
# where the search for the first step size starts. A new chain's state holds
# a position and no evaluation of it: its `logdensity` and `gradient` are
# placeholders. `search_stepsize!` begins with `point.position =
# point.position`, which marks them stale, so the round evaluates the model
# at the start before the search reads them. That is the chain's first
# evaluation of the model. The search runs only while `phase == 2`: in a
# new chain's first round, and with a `stepsize_adaptation_limit` of 0 or 1
# in the round after each restart too, where it evaluates its point. The
# scheduled program has no instruction for that write and takes the round's
# inputs for current, so the check sees a current value computed again. The
# model is called once there, and the two instructions take its two results.
# Every other one is a number or a Boolean that is computed from numbers,
# inside the loop over the round's evaluations: `active` and the conditions
# of the round's branches, the averaged step size `da_average`, and in the
# dense chain the constants of the step-size rule and the stops of the
# window schedule.
const ROUND_REPEATS = Dict{String,Vector{String}}(
    "warmuphmc window" => ["logdensity", "gradient", "da_average", "active", "retains", "starting", "da_average",
        "draw_index >= n_draws"],
    "warmuphmc window, adaptive centring" => ["logdensity", "gradient", "da_average", "active",
        "active & !transport_pending", "retains", "starting", "da_average", "draw_index >= n_draws"],
    "fixed dense chain" => ["active", "phase == 1", "phase == 1", "da_t0", "da_kappa", "da_gamma",
        "schedule_initial", "schedule_terminal", "schedule_first_stop", "schedule_boundary"],
)

# What a report is held by: the name of its quantity, or what its instruction
# computes where the text does not name the quantity.
function held(note)
    name = String(stable(note.quantity))
    startswith(name, "#") ? String(last(split(note.instruction, " = "; limit=2))) : name
end

# The entries of `found` beyond those of `known`, each as often as it stands.
function beyond(found, known)
    left = copy(known)
    filter(found) do name
        i = findfirst(==(name), left)
        isnothing(i) || deleteat!(left, i)
        isnothing(i)
    end
end

function round_claims(name, program)
    @test check_program(program) === program
    notes = program_notes(program)
    @test (name, [note.rule for note in notes if note.rule !== :reported_by_strict]) == (name, Symbol[])
    found = String[held(note) for note in notes if note.rule === :reported_by_strict]
    known = get(ROUND_REPEATS, name, String[])
    @test (name, beyond(found, known)) == (name, String[])
    stale = beyond(known, found)
    isempty(stale) || println("claims_samplers: ROUND_REPEATS[\"$name\"] can shrink by ", stale)
    push!(REPEATED, name => found)
    nothing
end

# --- WarmupHMC's round ----------------------------------------------------------------

round_bytes(workspace, destinations, oracle::F, state::S) where {F,S} =
    @allocated transition!(workspace, destinations, oracle; inputs=state)

# Every round of a chain's first window, twice from the same start: once to
# warm every branch, once measured. A round reads one buffer set and writes
# the other. Each measured round runs again to return its values. The bytes are
# of warm calls only if the measured pass takes the path of the first, so the
# first pass's count of rounds is returned too, and the test compares the two.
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
    (; last(passes)..., warmed_rounds=first(passes).rounds)
end
# The rounds of a chain that hold draws. The window above ends before the step
# size is fitted (50 transitions by default), so none of its rounds holds a
# draw: `record_draw!` keeps nothing, and `join_blocks!` does
# not call the kernel of the chain's blocks. Here the same prepared round
# starts with a `stepsize_adaptation_limit` of 2. The third transition then
# keeps a draw, and the chain runs until it has its draws, any restart
# included. A round holds draws when its trace does (`trace_count`), and those
# are the rounds in which `join_blocks!` calls the kernel of the blocks: it
# joins the round's draws to them, or, in the round of a restart, empties them.
# The bytes of the other rounds are not counted. As above, one pass warms every
# branch and the second is measured; each pass returns the number of draws in
# every round's trace, and the test compares the two passes. A chain that
# adapts its centring also stops where a restart asks for the transport: that
# runs between rounds, and no round evaluates before it. Its rounds are then
# those of the first epoch, the restart's round included.
function warmup_draws(workspace, first_round, case)
    at(name) = something(findfirst(==(name), case.carried))
    phase, trace, limit = at(:phase), at(:trace_count), at(:stepsize_adaptation_limit)
    pending = findfirst(==(:transport_pending), case.carried)
    waits(state) = !isnothing(pending) && state[pending]
    start = Base.setindex(first_round.values, 2, limit)
    buffers = (map(destination, start), map(destination, start))
    passes = map((false, true)) do measure
        state, turn, bytes, traces = start, 1, 0, Int[]
        while state[phase] <= 3 && !waits(state)
            turn = 3 - turn
            spent = measure ? round_bytes(workspace, buffers[turn], case.oracle, state) : 0
            state = transition!(workspace, buffers[turn], case.oracle; inputs=state)
            state[trace] > 0 && (bytes += spent)
            push!(traces, state[trace])
            length(traces) > 1000 && error("the warm-up did not end in 1000 rounds")
        end
        (; bytes, rounds=count(>(0), traces), traces)
    end
    (; last(passes)..., warmed_traces=first(passes).traces)
end
function warmup_claims(name, case, d)
    label = "$name, d=$d"
    first_round = warmup_round(case)
    d == first(DIMENSIONS) && round_claims(name, first_round.program)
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
    @test (label, measured.warmed_rounds) == (label, measured.rounds)
    claim("$label, $(measured.rounds) rounds", measured.bytes)
    drawn_label = replace(label, "window" => "rounds with draws")
    drawn = warmup_draws(prepared.workspace, first_round, case)
    @test (drawn_label, drawn.rounds > 0) == (drawn_label, true)
    @test (drawn_label, drawn.warmed_traces) == (drawn_label, drawn.traces)
    claim("$drawn_label, $(drawn.rounds) rounds", drawn.bytes)
end

# --- The leaf score alone ---------------------------------------------------------------

# The leaf score of a warm-up that adapts its centring (`_score_leaf`), with
# the ports the warm-up binds it by, prepared alone as the driver prepares a
# kernel that it calls (`_julia_call!` in src/julia.jl): two cells and
# WarmupHMC's 11 candidates. The bytes are those of the third call.
function alone_bytes(prepared::K, arguments::Vararg{Any,N}) where {K,N}
    prepared(arguments...)
    prepared(arguments...)
    @allocated prepared(arguments...)
end
function leaf_score_bytes()
    kernel = RKM._leaf_score_kernel(Float64, RKM._score_leaf)
    candidates = collect(0.0:0.1:1.0)
    # acc, position, gradient, control, location, log_scale, indices, candidates, new_group
    arguments = (zeros(2 * length(candidates), 8), [0.3, -0.2], [0.1, 0.4], [0.3, 0.8], [0.0, 0.1], [0.2, -0.3],
        [1, 2], candidates, 1.0)
    prepared = RKM.ReactiveKernels.prepare_nonallocating(
        RKM._julia_source_plan(getfield(kernel, :prepared)), arguments...)
    # In the newest world: the preparation may have defined the code that it returns.
    Base.invokelatest(alone_bytes, prepared, arguments...)
end
function leaf_score_claims()
    label = "warmuphmc leaf score alone, 2 cells, 11 candidates"
    bytes = attempt(leaf_score_bytes)
    bytes isa Exception ? unprepared(label, bytes) : claim(label, bytes)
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
    println("claims_samplers: quantities the strict check reports in a round")
    for (name, found) in REPEATED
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
    @testset "fixed dense chain" begin
        seconds = @elapsed round_claims("fixed dense chain", dense_round(first(DIMENSIONS)))
        println("claims_samplers: fixed dense chain, the round through the checker, ", round(seconds; digits=1), " s")
    end
    @testset "leaf score alone" begin
        seconds = @elapsed leaf_score_claims()
        println("claims_samplers: leaf score alone, ", round(seconds; digits=1), " s")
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

# --- A driver asks for a lent input only where a value may be one ----------------------
#
# The five drivers of `ASKING`, built as the counting job built them: the HMC step, one NUTS
# transition, its first leaf with the diagonal and with the low-rank metric, and the segment
# of 16 transitions. Their texts are counted and no call is made. The standard transitions
# and the segments of 4 above were counted with their other claims; their numbers are
# printed here as well.
@testset "a driver asks for a lent input only where a value may be one" begin
    d, transitions = 20, 16
    program(case) = first(prepared_program(case))
    asking_claims("hmc step, diagonal metric, d=$d", prepared_sampler(hmc_case(d)).workspace)
    asking_claims("nuts transition, dynamichmc, diagonal metric, d=$d", program(nuts_case(d; rule=:dynamichmc)))
    for metric in (:diagonal, :lowrank)
        asking_claims("nuts advance, dynamichmc, $metric metric, d=$d",
            program(advance_case(d; rule=:dynamichmc, metric)))
    end
    asking_claims("nuts segment of $transitions, dynamichmc, lowrank metric, d=$d",
        program(segment_case(d; rule=:dynamichmc, metric=:lowrank, n=transitions, max_depth=10)))
    println("claims_samplers: places of each driver that ask for a lent input")
    for (name, found) in ASKED
        println("  ", repr(name), " => ", found, ",", haskey(ASKING, name) ? "" : "    # not in ASKING")
    end
    flush(stdout)
end

# --- A segment does not copy the variates it is given ---------------------------------
#
# A segment of n transitions is given n columns of variates, and its text holds them in
# three records that nothing writes (`key`, `tree_key`, `subtree_key`). The driver keeps
# the caller's arrays in them (`_julia_keep!`, julia.jl). Before that it copied them into
# storage of the records' own, once or more a transition: with 20 dimensions, a low-rank
# metric and depth 10 a transition took 13.6 µs with 16 columns and 1211 µs with 1024
# (23 December 2026), and 8.3 and 8.6 µs with the variates declared as `data`.
#
# The same 16 transitions run here on variates of 16 and of 1024 columns. Both cases draw
# 1024 columns and the narrow one is given the first 16, each with the examples of the
# three records made from its own variates. So the trees and the arithmetic are the same,
# and the two times differ by what depends on the number of columns alone. The two are
# timed in turn, so that a stall of the host does not fall on one of them alone. The bound
# is wide, for a loaded host: the copies were a factor of 89.
@testset "a segment's time does not grow with the columns of its variates" begin
    transitions, columns = 16, 1024
    case(given) = segment_case(20; rule=:dynamichmc, metric=:lowrank, n=transitions, max_depth=10, columns=given,
        drawn=columns)
    narrow, wide = case(transitions), case(columns)
    @test size(narrow.prototypes.variates[3]) == (1023, transitions)
    @test size(wide.prototypes.variates[3]) == (1023, columns)
    @test all(map((few, many) -> few == many[:, 1:transitions], narrow.prototypes.variates, wide.prototypes.variates))
    given = deepcopy(wide.prototypes)
    function prepared(case)
        workspace, destinations, arguments = prepared_program(case)
        () -> transition!(workspace, destinations, case.oracle; inputs=arguments)
    end
    run_few, run_many = prepared(narrow), prepared(wide)
    few, many = deepcopy(run_few()), deepcopy(run_many())
    seconds_few = seconds_many = Inf
    for _ in 1:40
        seconds_few = min(seconds_few, @elapsed run_few())
        seconds_many = min(seconds_many, @elapsed run_many())
    end
    println("claims_samplers: ", transitions, " transitions of a segment take ", round(1e6 * seconds_few; digits=1),
        " µs with ", transitions, " columns of variates and ", round(1e6 * seconds_many; digits=1), " µs with ", columns)
    @test isequal(few, many)
    # No input is changed by a call.
    @test isequal(wide.prototypes, given)
    @test seconds_many <= 3 * seconds_few
end

end
