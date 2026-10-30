using ReactiveKernels
using ReactiveKernelMethods
using LinearAlgebra
using Random
using Test

# Keeps the sampler benchmark scripts from rotting outside the (external-dep)
# benchmark runs: every script must PARSE and LOWER, the historical receipts
# must validate, and the in-repo microbenchmark's parity gates + 0-B receipts +
# typed/LLVM hard gate must still hold on a tiny build.

const _SAMPLER_BENCH_DIR = joinpath(@__DIR__, "..", "benchmark")

function _sampler_parses(path)
    ex = Meta.parseall(read(path, String); filename = path)
    !(ex isa Expr && ex.head === :error) &&
        !any(a -> a isa Expr && a.head === :error, ex.args)
end

# Parsing alone misses lowering-time syntax errors. Lower each top-level
# statement (and module body) without evaluating it.
function _sampler_lowering_errors(path)
    errors = String[]
    function check(statements)
        for stmt in statements
            stmt isa Expr || continue
            if stmt.head === :module
                check(stmt.args[3].args)
                continue
            end
            lowered = Meta.lower(Module(), stmt)
            lowered isa Expr && lowered.head === :error &&
                push!(errors, string(lowered.args[1]))
        end
    end
    check(Meta.parseall(read(path, String); filename = path).args)
    errors
end

function _load_benchmark_validator(path)
    validator = Module(gensym(:BenchmarkValidator), true, true)
    Core.eval(validator,
        :(include(path::AbstractString) = Base.include($validator, path)))
    Base.include(validator, path)
    validator
end

@testset "sampler benchmark scripts parse and lower (anti-rot)" begin
    for name in ("nuts_comparison.jl", "nuts_comparison_body.jl",
                 "nuts_microbench.jl", "nuts_microbench_ca9.jl",
                 "_ca9_microbench_body.jl", "gradient_probe.jl",
                 joinpath("receipts", "validate_probprog_mcmc.jl"),
                 joinpath("receipts", "validate_nuts_reactant.jl"))
        path = joinpath(_SAMPLER_BENCH_DIR, name)
        @test isfile(path)
        @test _sampler_parses(path)
    end
    for name in ("nuts_comparison.jl", "gradient_probe.jl")
        @test isempty(_sampler_lowering_errors(joinpath(_SAMPLER_BENCH_DIR, name)))
    end
end

@testset "ProbProg MCMC sampling receipt validates" begin
    validator = joinpath(_SAMPLER_BENCH_DIR, "receipts", "validate_probprog_mcmc.jl")
    receipt = joinpath(_SAMPLER_BENCH_DIR, "receipts", "probprog-mcmc-v1.toml")
    @test isfile(receipt)
    validation = _load_benchmark_validator(validator)
    @test isempty(Base.invokelatest(
        validation.validate_probprog_mcmc_receipt, receipt))
end

@testset "adaptive Reactant NUTS benchmark receipt validates" begin
    validator = joinpath(
        _SAMPLER_BENCH_DIR, "receipts", "validate_nuts_reactant.jl")
    receipt = joinpath(
        _SAMPLER_BENCH_DIR, "receipts", "nuts-reactant-v1.toml")
    @test isfile(receipt)
    include(validator)
    @test isempty(validate_nuts_reactant_receipt(receipt))
end

@testset "in-repo microbench smoke (parity + 0-B + typed/LLVM)" begin
    # Define the microbench functions without running the full (slow) benchmark.
    include(joinpath(_SAMPLER_BENCH_DIR, "nuts_microbench.jl"))
    evidence = microbench_smoke(3)          # runs the parity gates + hard gates
    @test evidence.return_concrete
    @test evidence.any_typed_slots == 0
    @test evidence.dynamic_calls == 0
    @test isempty(evidence.llvm_forbidden_symbols)
end
