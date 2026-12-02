# The inference benchmark loads this file together with candidate.jl.
isdefined(@__MODULE__, :DHMCReplay) || include("replay.jl")

using .DHMCReplay: FIXTURES, inputs, recording_target, check_result
using LinearAlgebra: dot
import Random
using Test
using TOML
import DynamicHMC as DH
import LogDensityProblems as LDP
import WarmupHMC as WH

struct GaussianTarget{F}
    dimension::Int
    value_gradient!::F
end
LDP.dimension(target::GaussianTarget) = target.dimension
LDP.capabilities(::Type{<:GaussianTarget}) = LDP.LogDensityOrder{1}()
function LDP.logdensity_and_gradient(target::GaussianTarget, q)
    g = similar(q)
    return target.value_gradient!(g, q), g
end

struct LeafRecorder{T} <: WH.LeafObservingPosterior{T}
    target::T
    momenta::Vector{Vector{Float64}}
    energy_errors::Vector{Float64}
end
Base.parent(rec::LeafRecorder) = rec.target
function WH.observe_leaf!(rec::LeafRecorder, z, delta, is_initial)
    push!(rec.momenta, copy(z.p))
    push!(rec.energy_errors, delta)
end

# DynamicHMC consumes an exponential variate only for a nontrivial merge.
mutable struct ChoiceTape <: Random.AbstractRNG
    uniforms::Vector{Float64}
    next::Int
end
function Random.randexp(rng::ChoiceTape, ::Type{Float64})
    u = rng.uniforms[rng.next]
    rng.next += 1
    return -log(u)
end

function reference(input, value_gradient!)
    target = GaussianTarget(length(input.position), value_gradient!)
    recorder = LeafRecorder(target, Vector{Float64}[], Float64[])
    hamiltonian = DH.Hamiltonian(DH.GaussianKineticEnergy(input.inverse_mass), recorder)
    initial = DH.evaluate_ℓ(recorder, input.position; strict=true)
    algorithm = DH.NUTS(; input.max_depth, min_Δ=input.min_delta)
    _, stats = DH.sample_tree(ChoiceTape(input.uniforms, 1), algorithm, hamiltonian, initial, input.step_size;
                              p=input.momentum, directions=DH.Directions(input.directions))
    term = stats.termination
    kind = term == DH.REACHED_MAX_DEPTH ? :max_depth : DH.is_divergent(term) ? :divergent : :turning
    weights = WH.leaf_weights!(Float64[], recorder.energy_errors, stats.depth)
    return (; stats.steps, stats.depth, termination=kind, stats.acceptance_rate,
            recorder.energy_errors, weights, span=[term.left, term.right], recorder.momenta)
end

# Number leaves along the trajectory from the initial state (0), keeping their
# original visitation order. A backward doubling visits decreasing indices.
function trajectory_indices(flags, steps)
    indices = [0]
    lo = hi = 0
    level = 0
    while length(indices) <= steps
        n = min(1 << level, steps + 1 - length(indices))
        if isodd(flags >> level)
            append!(indices, hi .+ (1:n))
            hi += n
        else
            append!(indices, lo .- (1:n))
            lo -= n
        end
        level += 1
    end
    return indices
end

# Independent witness for the *reason* a recorded span stopped. At a
# cross-span-only turn its full-span test still passes.
function span_turns(input, result)
    indices = trajectory_indices(input.directions, result.steps)
    left, right = extrema(result.span)
    # The split point can be negative in a backward subtree.
    mid = fld(left + right, 2)
    by_index = Dict(zip(indices, result.momenta))
    function turns(lo, hi)
        ps = [by_index[i] for i in lo:hi]
        rho = sum(ps)
        return min(dot(input.inverse_mass * first(ps), rho),
                   dot(input.inverse_mass * last(ps), rho)) < 0
    end
    return (; left=turns(left, mid + 1), right=turns(mid, right), whole=turns(left, right))
end

function main(args)
    args in (String[], ["--record"]) || error("usage: reference.jl [--record]")
    record = !isempty(args)
    fixtures = TOML.parsefile(FIXTURES)
    @testset "DynamicHMC / WarmupHMC reference" begin
        # Version fields describe the recorded oracle, not the environment
        # checking it. Current dependencies must reproduce the same results.
        for row in fixtures["case"]
            @testset "$(row["name"])" begin
                input = inputs(row, fixtures["uniforms"])
                trace = recording_target()
                result = reference(input, trace.value_gradient!)
                @test length(trace.positions) == length(result.weights) == result.steps + 1
                @test sum(result.weights) ≈ 1
                @test all(iszero, result.weights[(1 << result.depth) + 1:end])
                if haskey(row, "turn_tests")
                    @test result.termination == :turning
                    turns = span_turns(input, result)
                    @test [turns.left, turns.right, turns.whole] == row["turn_tests"]
                end
                if record
                    row["expected"] = Dict(
                        "positions" => trace.positions, "gradients" => trace.gradients,
                        "steps" => result.steps, "depth" => result.depth,
                        "termination" => String(result.termination), "span" => result.span,
                        "acceptance_rate" => result.acceptance_rate,
                        "energy_errors" => result.energy_errors, "weights" => result.weights)
                else
                    @test result.span == row["expected"]["span"]
                    check_result(result, trace, row["expected"])
                end
            end
        end
    end
    if record
        fixtures["dynamichmc"] = string(Base.pkgversion(DH))
        fixtures["warmuphmc"] = string(Base.pkgversion(WH))
        mktemp(dirname(FIXTURES)) do path, io
            TOML.print(io, fixtures; sorted=true)
            close(io)
            Base.Filesystem.rename(path, FIXTURES)
        end
    end
end

if abspath(PROGRAM_FILE) == @__FILE__
    main(ARGS)
end
