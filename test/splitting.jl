# The table of symmetric splittings: what every row has to hold, and the order
# each row claims, on one particle in plain Julia. No method is built here.
module TestSplitting

using Test, ReactiveKernelMethods
import ReactiveKernelMethods as RKM

# One step of a row on a particle of unit mass: the kicks and drifts as the
# table's docstring writes them.
function split_step(q, p, h, row, force)
    for stage in eachindex(row.drifts)
        p += row.kicks[stage] * h * force(q)
        q += row.drifts[stage] * h * p
    end
    p += row.kicks[end] * h * force(q)
    q, p
end

# The largest change of the energy over the time `span`, in steps of size `h`.
function energy_drift(row, h, span; q=1.0, p=0.3)
    energy(q, p) = p^2 / 2 + q^2 / 2 + q^4 / 4
    force(q) = -q - q^3
    start, worst = energy(q, p), 0.0
    for _ in 1:round(Int, span / h)
        q, p = split_step(q, p, h, row, force)
        worst = max(worst, abs(energy(q, p) - start))
    end
    worst
end

@testset "every row is a symmetric splitting" begin
    @test keys(SYMMETRIC_SPLITTINGS) == (:leapfrog, :minimal_norm, :yoshida, :omelyan, :extended_forest_ruth)
    for row in SYMMETRIC_SPLITTINGS
        @test length(row.kicks) == length(row.drifts) + 1
        @test sum(row.kicks) ≈ 1 atol = 4eps()
        @test sum(row.drifts) ≈ 1 atol = 4eps()
        @test row.kicks ≈ reverse(row.kicks) atol = 4eps()
        @test row.drifts ≈ reverse(row.drifts) atol = 4eps()
    end
    # A step costs one gradient for each drift.
    @test map(row -> length(row.drifts), values(SYMMETRIC_SPLITTINGS)) == (1, 2, 3, 4, 4)
end

# What a symmetric row has to hold to be of order four, less what it should
# be: with c the sum of the drifts before a kick and d the sum of the kicks
# before a drift, the kicks' weights times c^2 sum to 1/3, and so do the
# drifts' weights times d^2 (the two leading error terms, [drift, [drift, kick]]
# and [kick, [kick, drift]], then vanish).
function fourth_order_conditions(row)
    c, d, of_kicks, of_drifts = 0.0, 0.0, 0.0, 0.0
    for stage in eachindex(row.drifts)
        of_kicks += row.kicks[stage] * c^2
        d += row.kicks[stage]
        of_drifts += row.drifts[stage] * d^2
        c += row.drifts[stage]
    end
    of_kicks + row.kicks[end] * c^2 - 1 / 3, of_drifts - 1 / 3
end

@testset "a row of order four meets the two conditions of order four, to the last digits" begin
    # An order test sees some five digits of a weight. The paper's sixteen are held here: each of its
    # two sets meets both conditions to 2e-16 (by arithmetic), and the rows of order two miss by 0.01 and more.
    for (name, row) in pairs(SYMMETRIC_SPLITTINGS)
        misses = maximum(abs, fourth_order_conditions(row))
        if row.order == 4
            @test misses < 1e-13
        else
            @test misses > 1e-3
        end
    end
    # The two rows of the extended Forest–Ruth form differ in their numbers and in nothing else.
    @test SYMMETRIC_SPLITTINGS.omelyan.kicks[1] == 0.1644986515575760
    @test SYMMETRIC_SPLITTINGS.extended_forest_ruth.kicks[1] == 0.1720865590295143
    @test SYMMETRIC_SPLITTINGS.omelyan.drifts[2] == -0.02094333910398989
    @test SYMMETRIC_SPLITTINGS.extended_forest_ruth.drifts[2] == -0.09156203075515678
    @test SYMMETRIC_SPLITTINGS.omelyan.kicks[2] == 1.235692651138917
    @test SYMMETRIC_SPLITTINGS.extended_forest_ruth.kicks[2] == -0.1616217622107222
end

@testset "the closed forms give the papers' numbers" begin
    @test SYMMETRIC_SPLITTINGS.leapfrog == (; kicks=[0.5, 0.5], drifts=[1.0], order=2)
    # Omelyan, Mryglod and Folk print the minimal-norm weight to sixteen places (eq. 13).
    @test SYMMETRIC_SPLITTINGS.minimal_norm.kicks[1] ≈ 0.1931833275037836 atol = 1e-15
    # Yoshida's weights solve 2 w^3 + (1 - 2w)^3 = 0: the leapfrog's third-order errors cancel.
    w = SYMMETRIC_SPLITTINGS.yoshida.drifts[1]
    @test 2w^3 + (1 - 2w)^3 ≈ 0 atol = 1e-13
    # Between two leapfrog steps their half kicks join: (w + 1 - 2w) / 2.
    @test SYMMETRIC_SPLITTINGS.yoshida.kicks ≈ [w / 2, (1 - w) / 2, (1 - w) / 2, w / 2]
end

@testset "each row has the order it claims" begin
    # Halving the step divides the energy's drift by 2^order.
    for (name, row) in pairs(SYMMETRIC_SPLITTINGS)
        slope = log2(energy_drift(row, 0.02, 10.0) / energy_drift(row, 0.01, 10.0))
        @test row.order - 0.4 < slope < row.order + 0.4
    end
end

@testset "a method takes a row by name or as it is" begin
    row = RKM._splitting_row(Float64, :minimal_norm)
    @test row == SYMMETRIC_SPLITTINGS.minimal_norm
    # The method gets its own copy: the table is not written through it.
    @test row.kicks !== SYMMETRIC_SPLITTINGS.minimal_norm.kicks
    own = (; kicks=[0.25, 0.5, 0.25], drifts=[0.5, 0.5], order=2)
    @test RKM._splitting_row(Float64, own) == own
    @test_throws "unknown splitting verlet" RKM._splitting_row(Float64, :verlet)
    @test_throws "one kick more" RKM._splitting_row(Float64, (; kicks=[0.5, 0.5], drifts=[0.5, 0.5], order=2))
    @test_throws "sum to 1" RKM._splitting_row(Float64, (; kicks=[0.5, 0.6], drifts=[1.0], order=2))
    @test_throws "from both ends" RKM._splitting_row(Float64, (; kicks=[0.2, 0.5, 0.3], drifts=[0.5, 0.5], order=2))
    @test_throws "even number" RKM._splitting_row(Float64, (; kicks=[0.5, 0.5], drifts=[1.0], order=3))
    @test_throws ArgumentError RKM._splitting_row(Float64, [0.5, 1.0, 0.5])
end

end
