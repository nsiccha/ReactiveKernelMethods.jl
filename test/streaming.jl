using Distributions: mean, std, var

# WarmupHMC's log-mass estimate in two passes over the retained draws: the mean
# log density plus half the log determinant of the diagonal sample covariance,
# and the standard error of the mean density from at most 20 batch means. A chain
# that has all its `limit` draws gets the correction for slow mixing: half the
# growth of each log variance from the halves of the draws to all of them, at
# most log 2. The stream's running estimate is compared with it.
function two_pass_log_mass(draws, densities, count, limit)
    T = eltype(draws)
    count > 10 || return T[NaN, NaN]
    variances(columns) = vec(var(draws[:, columns]; dims=2))
    log_variance = log.(variances(1:count))
    log_mass = mean(densities[1:count]) + sum(log_variance) / 2
    if count == limit
        half = count ÷ 2
        halves = (log.(variances(1:half)) .+ log.(variances(count - half + 1:count))) ./ 2
        log_mass += sum(min.(log_variance .- halves, log(T(2)))) / 2
    end
    size_of_batch = max(1, count ÷ 20)
    batch_means = [mean(densities[(b - 1) * size_of_batch + 1:b * size_of_batch])
                   for b in 1:min(20, count ÷ size_of_batch)]
    T[log_mass, std(batch_means) / sqrt(T(length(batch_means)))]
end

@testset "streaming mass preserves variable batch boundaries" begin
    for T in (Float32, Float64)
        draws = T[sin(i * 0.4 + j) + j for j in 1:3, i in 1:1001]
        density = T[cos(i * 0.17) - i / 10000 for i in 1:1001]
        for count in (0, 10, 11, 19, 20, 21, 39, 40, 41, 100, 101, 113, 1001)
            moments = zeros(T, 3, ReactiveKernelMethods._STREAM_MOMENTS)
            total = zero(T)
            prefix = T[0]
            # Exercise the authored update on a one-column output buffer.
            for i in 1:count
                result = ReactiveKernelMethods._stream_retained(zeros(T, 3, 1), zeros(T, 1),
                    zeros(T, 1), falses(1), 0, i - 1, count, 0, moments, total,
                    draws[:, i], density[i], false)
                moments, total = result[8:9]
                push!(prefix, total)
            end
            size_of_batch = max(1, count ÷ 20)
            endpoints = zeros(T, 21)
            for b in 0:min(20, count ÷ size_of_batch)
                endpoints[b + 1] = prefix[b * size_of_batch + 1]
            end
            actual = ReactiveKernelMethods._stream_log_mass(moments, total, count, count, endpoints, count)
            expected = two_pass_log_mass(draws, density, count, count)
            # A chain that still samples is not corrected: its last half is incomplete.
            partial = ReactiveKernelMethods._stream_log_mass(moments, total, count, count + 1, endpoints, count)
            uncorrected = two_pass_log_mass(draws, density, count, count + 1)
            @test all(isapprox.(partial, uncorrected; atol=T === Float32 ? 2e-5 : 1e-12, nans=true))
            @test count <= 10 || actual[1] != partial[1]
            @test all(isapprox.(actual, expected; atol=T === Float32 ? 2e-5 : 1e-12, nans=true))
            if count > 10
                @test_throws ArgumentError ReactiveKernelMethods._stream_log_mass(moments, total, count, count, endpoints, count - 1)
                # Check both sides of each admission boundary, outside the
                # rounding band of the online versus two-pass summaries.
                margin = T === Float32 ? T(2e-4) : T(1e-11)
                for boundary in (:gap, :uncertainty), sign in (-1, 1)
                    gap = (boundary === :gap ? T(25) : 4sqrt(T(2)) * expected[2]) + sign * margin
                    reference = expected[1] + gap
                    verdict = T[0 NaN NaN NaN; 0 NaN NaN NaN]
                    thresholds = T[Inf, 1, boundary === :gap ? 25 : 0]
                    judge(m) = ReactiveKernelMethods._admit(
                        T[4 1 0 m[1] m[2] 1; 4 1 0 reference expected[2] 1],
                        verdict, true, thresholds)[1][:, 1]
                    @test judge(actual) == judge(expected)
                    @test judge(actual)[1] == (sign < 0 ? 2 : 5)
                end
            end
        end
    end
end
