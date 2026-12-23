# Run in the scratch comparator environment. See README.md for the setup and outputs.
using LinearAlgebra, Random, Statistics, TOML, SHA
import Pkg
import AdvancedHMC as AH
import DynamicHMC as DH
import LogDensityProblems as LDP
import JSON

const SETTINGS = TOML.parsefile(joinpath(@__DIR__, "settings.toml"))

struct StandardGaussian end
function value_gradient(::StandardGaussian, q)
    -dot(q, q) / 2, -q
end

struct AR1
    rho::Float64
end

# Stationary AR(1) with unit marginal variance. Each gradient is a fresh array:
# both samplers can keep the gradients of either end of the trajectory.
function value_gradient(target::AR1, q)
    rho = target.rho
    precision = inv(1 - rho^2)
    quadratic = q[1]^2
    gradient = similar(q)
    gradient[1] = -q[1]
    @inbounds for i in 2:length(q)
        residual = q[i] - rho * q[i-1]
        scaled = residual * precision
        quadratic += scaled * residual
        gradient[i-1] += rho * scaled
        gradient[i] = -scaled
    end
    -quadratic / 2, gradient
end

# The panel uses the same native value-and-gradient call as the BRM export.
value_gradient(problem, q) = LDP.logdensity_and_gradient(problem, q)

mutable struct CountedTarget{P}
    problem::P
    dimension::Int
    gradients::Int
end
LDP.dimension(t::CountedTarget) = t.dimension
LDP.capabilities(::Type{<:CountedTarget}) = LDP.LogDensityOrder{1}()
function LDP.logdensity_and_gradient(t::CountedTarget, q)
    t.gradients += 1
    value_gradient(t.problem, q)
end
LDP.logdensity(t::CountedTarget, q) = first(LDP.logdensity_and_gradient(t, q))

function initialize(::Val{:DynamicHMC}, rng, target, q, step_size)
    h = DH.Hamiltonian(DH.GaussianKineticEnergy(length(q)), target)
    kernel = DH.NUTS(max_depth=SETTINGS["max_depth"])
    function transition(state)
        next, info = DH.sample_tree(rng, kernel, h, state, step_size)
        next, info.steps, DH.is_divergent(info.termination)
    end
    transition, DH.evaluate_ℓ(target, q)
end

function initialize(::Val{:AdvancedHMC}, rng, target, q, step_size)
    h = AH.Hamiltonian(AH.DiagEuclideanMetric(length(q)), target)
    kernel = AH.HMCKernel(AH.Trajectory{AH.MultinomialTS}(AH.Leapfrog(step_size),
        AH.GeneralisedNoUTurn(max_depth=SETTINGS["max_depth"])))
    function transition(state)
        result = AH.transition(rng, h, kernel, state)
        result.z, result.stat.n_steps, result.stat.numerical_error
    end
    transition, AH.phasepoint(rng, q, h)
end

function batch(transition, state, n)
    steps = divergences = 0
    for _ in 1:n
        state, count, divergent = transition(state)
        steps += count
        divergences += divergent
    end
    (; state, steps, divergences)
end
chain_position(z::DH.EvaluatedLogDensity) = z.q
chain_position(z::AH.PhasePoint) = z.θ

# CPU time of the calling thread (CLOCK_THREAD_CPUTIME_ID on Linux). On a shared
# host it leaves out the time the thread was descheduled.
function thread_cpu_seconds()
    spec = Ref((0, 0))
    ccall(:clock_gettime, Cint, (Cint, Ptr{NTuple{2,Int}}), 3, spec) == 0 || error("clock_gettime failed")
    spec[][1] + spec[][2] / 1e9
end

function measure(sampler, problem, q, config, seed)
    target = CountedTarget(problem, length(q), 0)
    transition, state = initialize(sampler, Xoshiro(seed), target, q, config["step_size"])
    warm = batch(transition, state, SETTINGS["burn_in"])
    start_position = copy(chain_position(warm.state))
    n = config["transitions"]::Int
    # Discard garbage from setup and from the previous arm before sharing the heap.
    GC.gc()
    target.gradients = 0
    cpu = thread_cpu_seconds()
    timed = @timed batch(transition, warm.state, n)
    cpu = thread_cpu_seconds() - cpu
    (; steps, divergences, state) = timed.value
    all(isfinite, chain_position(state)) || error("nonfinite final position")
    chain_position(state) != start_position || error("no movement in timed batch")
    target.gradients >= steps > 0 || error("invalid gradient count")
    (; seed, seconds=timed.time, cpu_seconds=cpu, gc_seconds=timed.gctime, bytes=timed.bytes,
        allocations=Base.gc_alloc_count(timed.gcstats), gradients=target.gradients,
        steps, divergences, transitions=config["transitions"])
end

function compare(names, problem, point, config)
    rows = Dict(name => NamedTuple[] for name in names)
    # Compile both timed entry points, including their counters, before collecting repeats.
    for name in names
        measure(Val(name), problem, point, config, SETTINGS["first_seed"] - 1)
    end
    for i in 0:SETTINGS["repeats"]-1
        for j in eachindex(names)
            name = names[mod1(i + j, length(names))]
            push!(rows[name], measure(Val(name), problem, point, config, SETTINGS["first_seed"] + i))
        end
    end
    rows
end

function package_sources()
    sources = Dict{String,Any}()
    for pkg in values(Pkg.dependencies())
        pkg.name in ("ReactiveKernelMethods", "ReactiveKernels") || continue
        revision = pkg.git_revision
        if pkg.is_tracking_path
            cmd = `git -C $(pkg.source) rev-parse --verify HEAD`
            revision = strip(read(pipeline(ignorestatus(cmd); stderr=devnull), String))
            isempty(revision) && (revision = nothing)
        end
        sources[pkg.name] = (; version=string(pkg.version), revision, tree_hash=pkg.tree_hash)
    end
    sources
end

function measure_analytic_targets(output, names)
    BLAS.set_num_threads(1)
    targets = (gaussian=(StandardGaussian(), zeros(8)), ar1=(AR1(0.5), zeros(5)))
    # Compare the inexpensive gradients with an independent analytic precision matrix.
    for (name, (target, q)) in pairs(targets)
        x = collect(range(-0.7, 0.9; length=length(q)))
        precision = name === :gaussian ? I : inv([0.5^abs(i-j) for i in eachindex(q), j in eachindex(q)])
        value, gradient = value_gradient(target, x)
        @assert value ≈ -dot(x, precision * x) / 2 && gradient ≈ -precision * x
    end
    partial = output * ".partial"
    receipt = Dict{String,Any}(
        "environment" => (; julia=string(VERSION), cpu=Sys.cpu_info()[1].model, arch=Sys.ARCH,
            julia_threads=Threads.nthreads(), blas_threads=BLAS.get_num_threads(),
            pre_batch_gc=true,
            DynamicHMC=string(pkgversion(DH)), AdvancedHMC=string(pkgversion(AH)),
            LogDensityProblems=string(pkgversion(LDP)), precision="Float64"),
        "sources" => package_sources(), "settings" => SETTINGS, "samples" => Dict{String,Any}())
    for (name, (target, q)) in pairs(targets)
        println("Measuring ", name)
        receipt["samples"][string(name)] = compare(names, target, q, SETTINGS[string(name)])
        open(io -> JSON.print(io, receipt, 2), partial, "w")
    end
    receipt
end

function finish_panel(output, names, receipt)
    partial = output * ".partial"
    println("Verifying panel checkpoint")
    p = panel_target(SETTINGS["panel"])
    receipt["panel"] = (; dimension=length(p.point), p.value_error, p.gradient_error,
        export_sha256=bytes2hex(open(sha256, joinpath(@__DIR__, "..", "..", "generated", "panel", "export.json"))),
        brm=string(pkgversion(BayesianRegressionModels)), warmuphmc=string(pkgversion(WarmupHMC)),
        enzyme=string(pkgversion(Enzyme)), reactivekernels=string(pkgversion(ReactiveKernels)))
    println("Measuring panel")
    receipt["samples"]["panel"] = compare(names, p.problem, p.point, SETTINGS["panel"])
    open(io -> JSON.print(io, receipt, 2), partial, "w")
    mv(partial, output; force=true)
end

if abspath(PROGRAM_FILE) == @__FILE__
    1 <= length(ARGS) <= 2 || error("usage: references.jl <receipt.json> [candidate-adapter.jl]")
    benchmark_samplers = (:DynamicHMC, :AdvancedHMC)
    if length(ARGS) == 2
        include(abspath(ARGS[2]))
        benchmark_samplers = (benchmark_samplers..., :Candidate)
    end
    # Save the analytic batches before loading BRM and compiling the panel gradient.
    analytic_receipt = measure_analytic_targets(ARGS[1], benchmark_samplers)
    if length(ARGS) == 2
        analytic_receipt["candidate_adapter_sha256"] = bytes2hex(open(sha256, ARGS[2]))
    end
    include("panel.jl")
    finish_panel(ARGS[1], benchmark_samplers, analytic_receipt)
end
