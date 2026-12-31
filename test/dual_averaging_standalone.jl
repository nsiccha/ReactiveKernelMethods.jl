# This file runs with only the Julia standard library on LOAD_PATH.
module DualAveragingText
using SHA, Test

module Standalone
include("../src/dual_averaging.jl")
end

@testset "dual averaging source and body digest" begin
    path = joinpath(@__DIR__, "..", "src", "dual_averaging.jl")
    header, body = split(read(path, String), "\n\n"; limit=2)
    @test split(header, '\n') == [
        "# Dual averaging of log step size (Hoffman and Gelman, 2014, Algorithm 6).",
        "# Source: ReactiveKernelMethods.jl/src/dual_averaging.jl",
        "# Last body-change release: 0.1.103",
        "# Requires: Julia Base 1.10 or later",
        "# Body SHA-256: " * bytes2hex(sha256(codeunits(body)))]
end

# Compute each error from the entire prefix and each log step's final
# weight directly. No running average from the implementation enters here.
function reference(step, rates, target, gamma, t0, kappa, used)
    n = length(rates)
    mu = log(10 * BigFloat(step))
    initial = log(BigFloat(step))
    n == 0 && return (; mu, m=0, hbar=BigFloat(0), log_step=initial, log_step_bar=BigFloat(0))
    errors = cumsum(BigFloat(target) .- BigFloat.(rates)) ./ (t0 .+ (1:n))
    proposals = mu .- sqrt.(BigFloat.(1:n)) .* errors ./ BigFloat(gamma)
    steps = used ? [initial; proposals[1:end-1]] : proposals
    weights = BigFloat.(1:n) .^ (-BigFloat(kappa))
    retained(i) = weights[i] * prod(j -> 1 - weights[j], (i+1):n; init=BigFloat(1))
    average = sum(i -> retained(i) * steps[i], 1:n)
    (; mu, m=n, hbar=last(errors), log_step=last(proposals), log_step_bar=average)
end

function check(T, restart, proposed, used, settled)
    step = T(0.001)
    target = T(0.8)
    settings = (target, T(0.05), 10, T(0.75))
    initial = restart(step)
    @test initial.m === 0
    @test iszero(initial.log_step_bar)
    # The current step can differ from the one at the last restart.
    for actual in (step, step / 2, nextfloat(step))
        @test settled(initial, actual) === actual
    end
    tol = 100 * eps(T)
    streams = (fill(target, 49), repeat(T[0, 1, 1, 1, 1, target, target], 7))
    for (update, uses_previous) in ((proposed, false), (used, true)), rates in streams
        state = initial
        for n in 0:49
            n > 0 && (state = update(state, rates[n], settings...))
            n in (0, 1, 4, 49) || continue
            expected = reference(step, rates[1:n], settings..., uses_previous)
            @test keys(state) == keys(expected)
            @test state.m === expected.m
            for field in (:mu, :hbar, :log_step, :log_step_bar)
                @test state[field] isa T
                @test isapprox(state[field], T(expected[field]); rtol=tol, atol=tol)
            end
            n == 0 && continue
            kept = settled(state, step / 2)
            @test kept isa T
            @test kept ≈ T(exp(expected.log_step_bar)) rtol=tol
            if n == 1 && rates[1] == target
                @test kept ≈ (uses_previous ? step : 10 * step) rtol=tol
            end
        end
    end
end

@testset "Base dual averaging, $T" for T in (Float32, Float64)
    check(T, Standalone.dual_averaging_restart, Standalone.dual_averaging_update,
        Standalone.dual_averaging_update_used, Standalone.dual_averaging_averaged_step_size)
end
end
