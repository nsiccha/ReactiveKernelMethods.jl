# Inference on the BRM panel with the tuning its normal warm-up produces.
# Run in the scratch comparator environment. See README.md, "Inference with adapted tuning".
using LinearAlgebra, Random, Statistics, Profile
import Pkg
import AdvancedHMC as AH
import DynamicHMC as DH
import LogDensityProblems as LDP
import ReactiveKernelMethods as RKM
using MCMCDiagnosticTools: ess, ess_rhat
include(joinpath(@__DIR__, "..", "..", "examples", "panel_export.jl"))
# `reference` replays a DynamicHMC transition and `candidate_replay` the native driver.
include(joinpath(@__DIR__, "..", "..", "test", "dhmc_replay", "reference.jl"))
include(joinpath(@__DIR__, "..", "..", "test", "dhmc_replay", "candidate.jl"))

const INFERENCE_ARMS = (:RKM, :DynamicHMC, :AdvancedHMC)
const MAX_DEPTH = 10

"""CPU seconds this thread has run. Time spent descheduled on a shared host is excluded."""
function thread_seconds()
    spec = Ref{NTuple{2,Int}}((0, 0))
    # CLOCK_THREAD_CPUTIME_ID on Linux.
    ccall(:clock_gettime, Cint, (Cint, Ptr{NTuple{2,Int}}), 3, spec) == 0 || error("clock_gettime failed")
    spec[][1] + spec[][2] / 1e9
end

mutable struct CountedProblem{P}
    problem::P
    dimension::Int
    gradients::Int
end
CountedProblem(problem) = CountedProblem(problem, LDP.dimension(problem), 0)
LDP.dimension(t::CountedProblem) = t.dimension
LDP.capabilities(::Type{<:CountedProblem}) = LDP.LogDensityOrder{1}()
function LDP.logdensity_and_gradient(t::CountedProblem, q)
    t.gradients += 1
    LDP.logdensity_and_gradient(t.problem, q)
end
LDP.logdensity(t::CountedProblem, q) = first(LDP.logdensity_and_gradient(t, q))

# WarmupHMC returns the factor L of its metric, so the inverse mass matrix is L * L'. Its
# diagonal choice becomes a vector. Its low-rank and reflected choices become a dense matrix.
inverse_mass(scale::Diagonal) = abs2.(scale.diag)
function inverse_mass(scale)
    factor = scale * Matrix{Float64}(I, size(scale)...)
    Matrix(Symmetric(factor * factor'))
end

# Every arm takes that vector or matrix and returns the next state with its steps,
# divergence flag, acceptance statistic and depth.
function initialize(::Val{:DynamicHMC}, rng, target, q, step_size, inverse_mass)
    metric = inverse_mass isa AbstractVector ? Diagonal(inverse_mass) : Symmetric(inverse_mass)
    h = DH.Hamiltonian(DH.GaussianKineticEnergy(metric), target)
    kernel = DH.NUTS(max_depth=MAX_DEPTH)
    function transition(state)
        next, info = DH.sample_tree(rng, kernel, h, state, step_size)
        next, info.steps, DH.is_divergent(info.termination), info.acceptance_rate, info.depth
    end
    transition, DH.evaluate_ℓ(target, q)
end
chain_position(z::DH.EvaluatedLogDensity) = z.q
chain_logdensity(z::DH.EvaluatedLogDensity) = z.ℓq

function initialize(::Val{:AdvancedHMC}, rng, target, q, step_size, inverse_mass)
    metric = inverse_mass isa AbstractVector ? AH.DiagEuclideanMetric(copy(inverse_mass)) :
        AH.DenseEuclideanMetric(copy(inverse_mass))
    h = AH.Hamiltonian(metric, target)
    kernel = AH.HMCKernel(AH.Trajectory{AH.MultinomialTS}(AH.Leapfrog(step_size),
        AH.GeneralisedNoUTurn(max_depth=MAX_DEPTH)))
    function transition(state)
        result = AH.transition(rng, h, kernel, state)
        stat = result.stat
        result.z, stat.n_steps, stat.numerical_error, stat.acceptance_rate, stat.tree_depth
    end
    transition, AH.phasepoint(rng, q, h)
end
chain_position(z::AH.PhasePoint) = z.θ
chain_logdensity(z::AH.PhasePoint) = z.ℓπ.value

struct RKMState{V,T}
    position::V
    logdensity::T
    gradient::V
    bank::Bool
end
chain_position(state::RKMState) = state.position
chain_logdensity(state::RKMState) = state.logdensity

function initialize(::Val{:RKM}, rng, target, q, step_size, inverse_mass)
    joint(q, _) = LDP.logdensity_and_gradient(target, q)
    function oracle!(destination, q, control)
        value, gradient = joint(q, control)
        copyto!(destination, gradient)
        value
    end
    binding = RKM.BlackBoxKernel(:eval; native=RKM.NativeBinding(joint),
        jax=RKM.JAXBinding("rkm_nuts", "value_gradient"))
    method = RKM.reactive_nuts_method(; value_and_gradient=binding, rule=:dynamichmc,
        metric=inverse_mass isa AbstractVector ? :diagonal : :dense)
    value, gradient = joint(q, nothing)
    prototypes = RKM.reactive_nuts_prototypes(method; key=zero(UInt64), position=q,
        control=0.0, step_size, inverse_mass, max_depth=MAX_DEPTH, logdensity=value, gradient)
    inputs = RKM.nuts_inputs(method)
    program = RKM.resolve_method(method; valid=inputs,
        outputs=(:position, :logdensity, :gradient, :n_states, :diverged, :acceptance_rate, :depth))
    workspace = RKM.prepare_julia(program, prototypes; gradient=:eval)
    template = NamedTuple{inputs}(prototypes)
    banks = ntuple(_ -> (similar(q), nothing, similar(q), nothing, nothing, nothing, nothing), 2)
    function transition(state)
        arguments = RKM.resolved_inputs(template,
            (; key=rand(rng, UInt64), state.position, state.logdensity, state.gradient))
        # After 0.1.95 `transition!` binds a target handed over as itself: the seconds this file
        # reports are then of a transition that calls the target through one dispatched call, and
        # before of one with the target compiled into it. The draws are the same in both.
        pos, logp, grad, n, divergent, accept, depth =
            RKM.transition!(workspace, banks[1 + state.bank], oracle!; inputs=arguments)
        RKMState(pos, logp, grad, !state.bank), n, divergent, accept, depth
    end
    transition, RKMState(copy(q), value, gradient, false)
end

function advance(transition, state, n)
    for _ in 1:n
        state = first(transition(state))
    end
    state
end

"""Sample one chain with fixed tuning. The timer covers the retained transitions and their storage."""
function sample_chain(arm, problem, start, step_size, inverse_mass, seed; burn_in, draws)
    target = CountedProblem(problem)
    transition, state = initialize(Val(arm), Xoshiro(seed), target, start, step_size, inverse_mass)
    state = advance(transition, state, burn_in)
    d = length(start)
    positions = Matrix{Float64}(undef, d, draws)
    logdensities = Vector{Float64}(undef, draws)
    depths = zeros(Int, MAX_DEPTH + 1)
    steps = divergences = 0
    acceptance = 0.0
    GC.gc()
    target.gradients = 0
    cpu = thread_seconds()
    timed = @timed for i in 1:draws
        state, count, divergent, accept, depth = transition(state)
        copyto!(view(positions, :, i), chain_position(state))
        logdensities[i] = chain_logdensity(state)
        steps += count
        divergences += divergent
        acceptance += accept
        depths[depth + 1] += 1
    end
    cpu = thread_seconds() - cpu
    all(isfinite, positions) || error("nonfinite draw from $arm")
    (; positions, logdensities, seconds=timed.time, thread_seconds=cpu, gc_seconds=timed.gctime,
       bytes=timed.bytes, gradients=target.gradients, steps, divergences,
       acceptance=acceptance / draws, depths)
end

"""Mean seconds for one value-and-gradient call at retained draws, outside any sampler."""
function gradient_seconds(problem, positions; calls=1000)
    columns = round.(Int, range(1, size(positions, 2); length=calls))
    q = positions[:, first(columns)]
    GC.gc()
    cpu = thread_seconds()
    timed = @timed for j in columns
        copyto!(q, view(positions, :, j))
        LDP.logdensity_and_gradient(problem, q)
    end
    cpu = thread_seconds() - cpu
    (; calls, seconds=timed.time / calls, thread_seconds=cpu / calls,
       gc_seconds=timed.gctime / calls, bytes=timed.bytes / calls)
end

"""Share of profile samples taken inside the value-and-gradient call, garbage collection included."""
function gradient_share(arm, problem, start, step_size, inverse_mass, seed; transitions)
    transition, state = initialize(Val(arm), Xoshiro(seed), CountedProblem(problem), start, step_size, inverse_mass)
    state = advance(transition, state, 200)
    Profile.clear()
    Profile.init(; n=10^7, delay=2e-4)
    Profile.@profile advance(transition, state, transitions)
    data = Profile.fetch(; include_meta=false)
    frames = Profile.getdict(data)
    samples = inside = depth = 0
    in_gradient = false
    for ip in data
        if ip == 0
            samples += depth > 0
            inside += in_gradient
            in_gradient, depth = false, 0
        else
            depth += 1
            in_gradient |= any(frame -> frame.func === :logdensity_and_gradient, frames[ip])
        end
    end
    Profile.clear()
    (; samples, gradient_share=inside / samples)
end

"""Rank R-hat, bulk and tail effective sample sizes and pooled moments of model-frame chains."""
function diagnose(chains)
    # MCMCDiagnosticTools reads (draw, chain, quantity).
    samples = permutedims(cat(chains...; dims=3), (2, 3, 1))
    rank = ess_rhat(samples; kind=:rank)
    pooled = reduce(hcat, chains)
    (; rhat=rank.rhat, bulk=rank.ess, tail=ess(samples; kind=:tail),
       mean=vec(mean(pooled; dims=2)), std=vec(std(pooled; dims=2)))
end

diag_or_vector(inverse_mass) = inverse_mass isa AbstractVector ? inverse_mass : diag(inverse_mass)

# Centering controls of an adapted wrapper, in the order `centeredness=` takes.
centering_controls(wrapper) = Float64[last(pair).c for pair in WarmupHMC.reparam_sources(wrapper)]

"""The fixed sampling problem, start and tuning one warm-up chain ended with."""
function chain_tuning(rk, base, backend, result, wrapper)
    controls = centering_controls(wrapper)
    problem = adaptive_centering_problem(rk, base, backend; centeredness=controls, block_means=false)
    start = collect(Float64, result.position_and_gradient.q)
    # A fresh wrapper at the adapted controls is the density the chain ended on.
    adapted, fixed = LDP.logdensity(wrapper, start), LDP.logdensity(problem, start)
    isapprox(adapted, fixed; rtol=1e-10, atol=1e-8) || error("fixed-centering problem differs from the adapted wrapper")
    scale = result.scale_options[result.active_transformation]
    (; problem, start, controls, step_size=Float64(result.stepsize), inverse_mass=inverse_mass(scale),
       metric=result.active_transformation)
end

function traced_gradient(problem)
    positions = Vector{Float64}[]
    function value_gradient!(g, q)
        value, gradient = LDP.logdensity_and_gradient(problem, q)
        copyto!(g, gradient)
        push!(positions, copy(q))
        value
    end
    value_gradient!, positions
end

"""
Replay one transition from a chain's start through DynamicHMC and the native driver with
the same momentum, directions and uniforms, and take one AdvancedHMC leapfrog step from
the same phase point. A sampler that read the inverse mass or step size in another
convention would visit other positions.
"""
function check_convention(t, seed)
    rng = Xoshiro(seed)
    dense = t.inverse_mass isa AbstractMatrix
    z = randn(rng, length(t.start))
    # Momentum with covariance inv(inverse_mass).
    momentum = dense ? cholesky(Symmetric(t.inverse_mass)).U \ z : z ./ sqrt.(t.inverse_mass)
    input = (; position=copy(t.start), momentum,
        inverse_mass=dense ? Symmetric(t.inverse_mass) : Diagonal(t.inverse_mass),
        directions=rand(rng, UInt32) | 0x00000001, uniforms=rand(rng, 1 << (MAX_DEPTH + 1)),
        step_size=t.step_size, max_depth=MAX_DEPTH, min_delta=-1000.0)
    dynamichmc, reference_positions = traced_gradient(t.problem)
    expected = reference(input, dynamichmc)
    native, native_positions = traced_gradient(t.problem)
    actual = candidate_replay(:native, input, native)
    metric = dense ? AH.DenseEuclideanMetric(copy(t.inverse_mass)) : AH.DiagEuclideanMetric(copy(t.inverse_mass))
    h = AH.Hamiltonian(metric, CountedProblem(t.problem))
    leaf = AH.step(AH.Leapfrog(t.step_size), h, AH.phasepoint(h, copy(t.start), copy(momentum))).θ
    (expected.steps, expected.depth, expected.termination) == (actual.steps, actual.depth, actual.termination) ||
        error("the native driver and DynamicHMC built different trees from the same randomness")
    scale = maximum(abs, reference_positions[2] .- reference_positions[1])
    differences = (;
        native=maximum(maximum(abs, a .- b) for (a, b) in zip(reference_positions, native_positions)) / scale,
        advancedhmc=maximum(abs, leaf .- reference_positions[2]) / scale,
        energy=maximum(abs, expected.energy_errors .- actual.energy_errors))
    max(differences.native, differences.advancedhmc) <= 1e-9 && differences.energy <= 1e-8 ||
        error("the samplers disagree on a replayed transition: $differences")
    (; steps=expected.steps, differences...)
end

# Sampler-frame draws to the model frame every chain shares, with the model's log density last.
function model_frame(problem, sample)
    to_model = WarmupHMC.reparametrizer(problem)
    d, n = size(sample.positions)
    out = Matrix{Float64}(undef, d + 1, n)
    for j in 1:n
        log_jacobian, model = to_model(sample.positions[:, j])
        out[1:d, j] .= model
        out[d + 1, j] = sample.logdensities[j] - log_jacobian
    end
    out
end

"""
Run the panel's normal warm-up, WarmupHMC's completion sampler with a quorum, then sample
every arm from each admitted chain's last warm-up position with that chain's centering,
metric and step size. The completion sampler adapts copies of the density, so each
admitted chain is run once more alone to read its centering from its own wrapper. That
chain must reproduce the admitted draws. A lone gradient timing follows each arm.
"""
function measure_seed(rk, base, backend, seed; chains, min_completed, warmup_draws, draws, burn_in)
    cpu = thread_seconds()
    timed = @timed completion_warmup_mcmc([Xoshiro(1000seed + i) for i in 1:chains],
        adaptive_centering_problem(rk, base, backend; block_means=false); min_completed, n_draws=warmup_draws)
    cpu = thread_seconds() - cpu
    (; completion, results) = timed.value
    warmup = (; seconds=timed.time, thread_seconds=cpu, gc_seconds=timed.gctime,
        started=completion.started_chain_indices, admitted=completion.completed_chain_indices,
        stuck=completion.stuck_chain_indices,
        gradients=sum(r.total_evaluation_counter for r in results),
        sampling_gradients=sum(r.sampling_evaluation_counter for r in results),
        divergences=sum(r.n_divergent_samples for r in results))
    tunings = map(results) do admitted
        wrapper = adaptive_centering_problem(rk, base, backend; block_means=false)
        result = adaptive_warmup_mcmc(Xoshiro(1000seed + admitted.chain_index), wrapper; n_draws=warmup_draws)
        Matrix(result.posterior_position) == Matrix(admitted.posterior_position) ||
            error("chain $(admitted.chain_index) run alone differs from the completion sampler's chain")
        tuning = chain_tuning(rk, base, backend, result, wrapper)
        (; tuning..., chain=admitted.chain_index,
           convention=[check_convention(tuning, 1000seed + 10admitted.chain_index + k) for k in 1:2],
           reference=vcat(Matrix(result.posterior_position), permutedims(result.posterior_log_density)))
    end
    chains = length(tunings)
    samples = Dict(arm => Vector{Any}(undef, chains) for arm in INFERENCE_ARMS)
    alone = Dict(arm => Vector{Any}(undef, chains) for arm in INFERENCE_ARMS)
    for i in 1:chains, j in eachindex(INFERENCE_ARMS)
        # Rotate the order so no arm always follows the same predecessor.
        k = mod1(i + j + seed, length(INFERENCE_ARMS))
        arm, t = INFERENCE_ARMS[k], tunings[i]
        samples[arm][i] = sample_chain(arm, t.problem, t.start, t.step_size, t.inverse_mass,
            100_000seed + 100i + k; burn_in, draws)
        alone[arm][i] = gradient_seconds(t.problem, samples[arm][i].positions)
    end
    arms = Dict(string(arm) => begin
        frames = [model_frame(t.problem, samples[arm][i]) for (i, t) in enumerate(tunings)]
        (; diagnose(frames)..., chains=[(; r.seconds, r.thread_seconds, r.gc_seconds, r.bytes,
            r.gradients, r.steps, r.divergences, r.acceptance, r.depths, gradient_alone=alone[arm][i])
            for (i, r) in enumerate(samples[arm])])
    end for arm in INFERENCE_ARMS)
    (; seed, warmup, tuning=[(; t.chain, t.step_size, t.metric,
           inverse_mass_range=collect(extrema(diag_or_vector(t.inverse_mass))),
           controls_range=collect(extrema(t.controls)), controls_mean=mean(t.controls), t.convention)
           for t in tunings],
       # WarmupHMC's own retained draws: its sampling phase on the same chains.
       warmuphmc=diagnose([t.reference for t in tunings]), arms,
       last_tuning=last(tunings))
end

function package_sources()
    wanted = ("ReactiveKernelMethods", "ReactiveKernels", "BayesianRegressionModels", "WarmupHMC",
        "DynamicHMC", "AdvancedHMC", "Enzyme", "MCMCDiagnosticTools", "LogDensityProblems")
    sources = Dict{String,Any}()
    for pkg in values(Pkg.dependencies())
        pkg.name in wanted || continue
        revision = pkg.git_revision
        if pkg.is_tracking_path
            cmd = `git -C $(pkg.source) rev-parse --verify HEAD`
            revision = strip(read(pipeline(ignorestatus(cmd); stderr=devnull), String))
        end
        sources[pkg.name] = (; version=string(pkg.version), revision)
    end
    sources
end

# Nonfinite numbers become the strings `export_brm_method` writes: `json_rows` is its
# extension's own function. The text is complete before the previous file is replaced.
function write_receipt(path, receipt)
    json_rows = Base.get_extension(RKM, :ReactiveKernelMethodsBRMExportExt).json_rows
    text = sprint(io -> JSON.print(io, json_rows(receipt), 1))
    write(path * ".tmp", text)
    mv(path * ".tmp", path; force=true)
end

function run_inference(output; seeds=51:59, chains=4, min_completed=3, warmup_draws=400, draws=2000, burn_in=20,
        profile_transitions=20_000)
    BLAS.set_num_threads(1)
    # Warm-up reaches points whose adjoints are not finite. Without this repair one of them
    # leaves NaN in every later gradient of the shared density.
    isdefined(Enzyme, :require_dogfood_repairs) ||
        error("the panel warm-up needs Enzyme's dogfood line (repair blas_overwritten_output); see README.md")
    Enzyme.require_dogfood_repairs(:blas_overwritten_output; requester="the panel warm-up")
    startup = @elapsed begin
        rk = RKBRMI(panel_model(panel(; seed=1)))
        backend = AutoEnzyme(; mode=Enzyme.Reverse)
        base = rk_logdensity_problem(rk; ad_backend=backend)
        LDP.logdensity_and_gradient(adaptive_centering_problem(rk, base, backend; block_means=false), zeros(LDP.dimension(base)))
    end
    names = [String.(coordinate_names(rk.model.layout)); "log density"]
    # Compile the warm-up and every arm before the first recorded seed.
    compile = @elapsed measure_seed(rk, base, backend, first(seeds) - 1; chains=1, min_completed=1,
        warmup_draws, draws=50, burn_in)
    receipt = Dict{String,Any}(
        "environment" => (; julia=string(VERSION), cpu=Sys.cpu_info()[1].model,
            julia_threads=Threads.nthreads(), blas_threads=BLAS.get_num_threads(),
            load_average=Sys.loadavg(), sources=package_sources(),
            libenzyme=Enzyme.dogfood_libenzyme().declared,
            model_and_first_gradient_seconds=startup, sampler_compile_seconds=compile),
        "settings" => (; seeds=collect(seeds), chains, min_completed, warmup_draws, draws, burn_in, max_depth=MAX_DEPTH,
            profile_transitions, arms=String.(collect(INFERENCE_ARMS))),
        "names" => names, "seeds" => Any[])
    partial = output * ".partial"
    tuning = nothing
    for seed in seeds
        println("Measuring seed ", seed)
        row = measure_seed(rk, base, backend, seed; chains, min_completed, warmup_draws, draws, burn_in)
        tuning = row.last_tuning
        push!(receipt["seeds"], Base.structdiff(row, (; last_tuning=nothing)))
        write_receipt(partial, receipt)
    end
    println("Profiling")
    receipt["profile"] = Dict(string(arm) => gradient_share(arm, tuning.problem, tuning.start,
        tuning.step_size, tuning.inverse_mass, 7; transitions=profile_transitions) for arm in INFERENCE_ARMS)
    receipt["load_average_end"] = Sys.loadavg()
    write_receipt(partial, receipt)
    mv(partial, output; force=true)
    receipt
end

if abspath(PROGRAM_FILE) == @__FILE__
    length(ARGS) == 1 || error("usage: inference.jl <receipt.json>")
    run_inference(ARGS[1])
end
