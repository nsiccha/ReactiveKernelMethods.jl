# Run both Julia implementations against one shared pair of external samplers.
# The baseline checkout must use the same dependencies as the candidate.
2 <= length(ARGS) <= 3 || error(
    "usage: compare_native.jl <baseline checkout> <receipt.json> [transitions per seed]")
include("references.jl")
include("candidate.jl")

module Baseline
import Main: SETTINGS, LDP
include(joinpath(abspath(ARGS[1]), "src", "ReactiveKernelMethods.jl"))
const RKM = ReactiveKernelMethods
# The adapter usually imports the installed package. Bind that one import to
# the baseline module and evaluate the same sampler body on both paths.
Base.include(ex -> ex == :(import ReactiveKernelMethods as RKM) ? nothing : ex,
    @__MODULE__, joinpath(@__DIR__, "candidate.jl"))
end

initialize(::Val{:Published}, args...) = Baseline.initialize(Val(:Candidate), args...)
chain_position(state::Baseline.CandidateState) = Baseline.chain_position(state)

if length(ARGS) == 3
    for target in ("gaussian", "ar1")
        SETTINGS[target]["transitions"] = parse(Int, ARGS[3])
    end
end

arms = (:DynamicHMC, :AdvancedHMC, :Published, :Candidate)
receipt = measure_analytic_targets(ARGS[2], arms)
receipt["first_seed_arm_order"] = arms
counts(row) = (row.seed, row.steps, row.gradients, row.divergences)
for rows in values(receipt["samples"])
    @assert counts.(rows[:Candidate]) == counts.(rows[:Published])
    @assert all(r -> r.steps == r.gradients && iszero(r.divergences), rows[:Candidate])
end
receipt["source_sha256"] = Dict(arm =>
    Dict(file => bytes2hex(open(sha256, joinpath(root, "src", file))) for file in ("julia.jl", "indexed.jl"))
    for (arm, root) in (("Published", ARGS[1]), ("Candidate", pkgdir(RKM))))
receipt["candidate_adapter_sha256"] = bytes2hex(open(sha256, joinpath(@__DIR__, "candidate.jl")))
open(io -> JSON.print(io, receipt, 2), ARGS[2], "w")
