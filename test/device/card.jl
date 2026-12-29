module PrepareDeviceOnCard

# `prepare_device` on an NVIDIA card: the tests of `launches.jl`, which
# `prepare_device.jl` runs on the CPU, with every array a `CuArray`. The
# references are the same: the interpreter for a small method, and compiled
# Julia for the one-step NUTS, within the tolerance of `chains.jl`.
#
# It ran once, on 29 December 2026, and passed (43 checks). README.md here has
# the times it printed. It runs in the project of this directory, on a host with
# a card:
#
#   julia --startup-file=no --project=test/device test/device/card.jl
#
# Without a card it fails and skips nothing. CUDA prints a line for the error
# that one test has a chain throw.

using Test, Random, LinearAlgebra
using ReactiveKernelMethods
using ReactiveKernels: ReactiveKernels, @kernel, ad_value_and_gradient_kernel
using ReactiveKernels.ProceduresDevice: storage_needed, keep!, kept
using DifferentiationInterface: AutoEnzyme
import Enzyme
using CUDA: CUDA, CuArray

include("chains.jl")
include("launches.jl")

CUDA.functional() || error("test/device/card.jl needs an NVIDIA card, and CUDA finds none that works")
# An array read entry by entry from the host would hide that a step left the card.
CUDA.allowscalar(false)

const ON_CARD = Launch("the card", (; to=CuArray), CuArray)

# Many copies of the chains of `setup`, to see what a call costs where a card is
# worth its launch. Each copy has to end where its chain of the reference ends.
# One number from one run, on a card and a host that others may use: it tells
# the order of the cost.
function test_many_chains(l::Launch, setup; copies=512)
    (; rule, steps, reference, outputs, program, prototypes, carried) = setup
    chains = copies * setup.chains
    many(x::AbstractArray) = repeat(x; outer=(ntuple(_ -> 1, ndims(x) - 1)..., copies))
    many(x::Union{Tuple,NamedTuple}) = map(many, x)
    @testset "$chains chains of the one-step NUTS on $(l.name), $rule" begin
        example, seconds = first(prototypes), Pair{String,Float64}[]
        passed = filter(n -> !(n in carried), program.inputs)
        device = prepare_device(program, example; chains, keep=carried, gradient=:eval => TARGET, shared=COMMON, l.options...)
        start = there(l, many(stacked([NamedTuple{carried}(p) for p in prototypes])))
        foreach(n -> keep!(device, n, start[n]), carried)
        inputs = there(l, merge(many(stacked([NamedTuple{passed}(p) for p in prototypes])), NamedTuple{COMMON}(example)))
        results = there(l, arrays(example, filter(n -> !(n in carried), outputs), chains))
        in_transition() = :in_transition in carried ? kept(device, :in_transition) : results.in_transition
        failed = 0
        advance!() = (failed += count(!iszero, transition!(device, results, inputs));
            inputs.transition .+= .!in_transition())
        timed(advance!, seconds, "call 1")
        timed(() -> foreach(_ -> advance!(), 2:steps), seconds, "calls 2 to $steps together")
        @test failed == 0
        ended = here(kept(device, :position))
        @test [s for s in 1:chains if !same(ended[:, s], reference[mod1(s, setup.chains)].gave[steps].position)] == []
        report("The one-step NUTS of $chains chains on $(l.name)", seconds)
    end
end

# Every test runs, also after one that failed: the card is taken once, and each
# set prints its verdict when it ends. The file fails at its end if any did.
const FAILED = String[]
function attempt(f, what)
    try
        f()
    catch e
        push!(FAILED, what)
        # A set that failed has printed its checks already.
        e isa Test.TestSetException || showerror(stderr, e, catch_backtrace())
        println(stderr)
    end
    flush(stdout)
    flush(stderr)
end

for test in (test_answers, test_derived_gradient, test_streams, test_thrown_error)
    attempt(() -> test(ON_CARD), string(test))
end
const SETUPS = map(one_step, RULES)
for setup in SETUPS
    attempt(() -> test_one_step(ON_CARD, setup), "test_one_step, $(setup.rule)")
    attempt(() -> test_many_chains(ON_CARD, setup), "test_many_chains, $(setup.rule)")
end
# The same chains without the card, last.
for setup in SETUPS
    attempt(() -> test_many_chains(Launch("a plain loop", (;), identity), setup), "test_many_chains on a plain loop, $(setup.rule)")
end
isempty(FAILED) || error("failed on the card: " * join(FAILED, "; "))

end
