# The score of an HSGP cell on its scale floor.
#
# An HSGP cell reads its spectral log scale as it is above -110, and floored
# smoothly at -150 once it is at or below -110. The scale is
# BayesianRegressionModels' `adaptive_centering_log_scale`, which a frame calls.
# Near -150 the floored scale is practically the same number at every point, so
# the candidate frames `s^t * z` are fixed multiples of each other: their losses
# tie up to rounding, and rounding would pick the control. A control above 0
# picked that way is a funnel once the length scale shortens. So
# BayesianRegressionModels scores a cell at or below -110 with scale 1 and
# location 0 for every candidate (`_centering_frame` of its WarmupHMC extension,
# its snag adaptive-centeri-eca5a77c), and this package follows it: every
# candidate sees the innovation `z`, the gradient `h` with respect to it and no
# change in log-Jacobian. (Between -110 and about -145 the floored scale still
# follows the raw one. The rule starts at -110 all the same, in both packages.)
# The losses of a cell that stays on the floor are then equal bit for bit. Once
# more than two trajectories have scored the cell in the window, the selection
# keeps the first candidate, `c = 0`; before that every loss is NaN and the
# cell keeps its control, as any cell does. `z` and `h` keep the floored scale;
# a cell above -110 keeps every number it had.
#
# Single precision has a limit: `z = x / s^c` needs `c * |log scale|` below
# log(floatmax(Float32)) = 88.7. On the floor at -150 a control of 0.6 or more
# gives an infinite `z`, at -110 a control of 0.9 or more. No loss is finite
# then and the cell keeps its control. The sampler's coordinate `s^c * z` and
# its gradient leave the Float32 range at the same point, with any score.
#
# Run alone: julia --project=test test/centering_floor.jl, with RK_JAX_PYTHON
# set to a Python that has JAX for the emitted score.

using Test
using ReactiveKernelMethods
# The scale of an HSGP cell is BayesianRegressionModels' function. ReactiveKernels
# reads that function's source from the package's ReactiveKernels extension,
# which loads with ReactiveKernelsPPL, when it emits a frame's score.
using BayesianRegressionModels, ReactiveKernelsPPL
import DifferentiationInterface as DI
import Enzyme

const FLOOR_RKM = ReactiveKernelMethods

floor_known(v) = (; coordinate=0, lower=v, upper=v)

# An HSGP cell's scale as BayesianRegressionModels' rows give it: a
# squared-exponential spectrum on one axis with the known length scale `rho`,
# and the log of the marginal SD at coordinate `sd`. With `rho = 1` its spectral
# log scale is x[sd] + FLOOR_SHIFT - omega2 / 4 before the floor.
floor_scale(sd, omega2; rho=1.0) = (; spectrum=:exp_quad,
    sigma=(; kind=:log_predictor, intercept=sd, z=0, sd=floor_known(0.0)),
    length_scales=[floor_known(rho)], omega2=[omega2])
const FLOOR_SHIFT = log(sqrt(2pi)) / 2

# Four basis weights of one term, each a block of one cell, with the log SD at
# coordinate 5. At a log SD near 0 their spectral log scales are about -0.5,
# -19.5, -114.5 and -499.5: two above -110, one between -110 and the floor
# (softened), and one on the floor at -150.
const FLOOR_OMEGA2 = [4.0, 80.0, 460.0, 2000.0]
function floor_basis_frame(::Type{T}) where {T}
    plan = (; blocks=[(; target=0.0, kind=:basis)],
        cells=[(; cell=b, block=1, effect=b, family=:hsgp, scale=floor_scale(5, FLOOR_OMEGA2[b]))
               for b in 1:4])
    centering_kernels(plan; float_type=T)
end

# One leaf of the basis frame: innovations `z`, the gradient `h` with respect
# to them and the log SD `sd`, seen from the frame with controls `c`. These
# blocks have one cell each, so x = s^c * z and g = h / s^c.
function floor_basis_leaf(k, z, h, sd, c)
    T = eltype(c)
    model = T[z; sd]
    location, log_scale = invoke_kernel(k.geometry, model)
    x = invoke_kernel(k.from_model, model, c)
    g = T[T.(h) .* exp.(-c .* log_scale); 0]
    (; x, g, location, log_scale, z=T.(z), h=T.(h))
end

# The leaves of one window scored into an empty accumulator, each a trajectory
# of its own. Rows run through the cells for the first candidate, then for the
# second, and so on. `indices` are the coordinates of the cells that are
# scored: all of a plain frame's, and the pairs of a level frame, whose control
# and geometry go on with its chain states.
function floor_window(score, k, leaves, c, candidates; indices=k.indices)
    T = eltype(c)
    acc = zeros(T, length(indices) * length(candidates), 8)
    for leaf in leaves
        acc = invoke_kernel(score, acc, leaf.x, leaf.g, c, leaf.location, leaf.log_scale, indices,
            candidates, one(T))
    end
    acc
end

# The score every cell had before the rule in a frame of blocks of one cell.
floor_generic_score(::Type{T}) where {T} = FLOOR_RKM._leaf_score_kernel(T, FLOOR_RKM._score_leaf)

function floor_correlation(q, g)
    dq, dg = q .- sum(q) / length(q), g .- sum(g) / length(g)
    sum(dq .* dg) / sqrt(sum(abs2, dq) * sum(abs2, dg))
end

# Vectors as Python reads them. A single-precision number is written with its
# exact double-precision value.
floor_py(v::Integer) = string(v)
floor_py(v::AbstractFloat) = isnan(v) ? "float('nan')" : isinf(v) ? (v > 0 ? "float('inf')" : "-float('inf')") :
    repr(Float64(v))
floor_py(v::AbstractVector) = "[" * join(floor_py.(v), ", ") * "]"

# The emitted score in JAX, as an exported fit runs it. One leaf fills the
# accumulator as the native score does. Over the window, every candidate of a
# cell in `floored` has the same row and the same loss, bit for bit, and the
# selection gives it 0. With `generic` (the score the frame had before the
# rule) every cell in `above` has the rows that score gives. `generic` and the
# frame's score are two programs that XLA compiles separately, so that
# comparison alone can fail by a last bit without a fault of the rule: see the
# comment at its assertion.
#
# How closely the emitted rows meet the native ones. XLA can round the argument
# of an exponential once where native Julia rounds twice: on the CPU it fuses
# the product and the difference of `base - control * log_scale`. The argument
# then lies on the neighbouring number, and the exponential differs by one unit
# in the last place of its argument: 3.8e-6 for a single-precision argument
# between 32 and 64, 7.6e-6 up to the 88.7 that single precision can hold. The
# tolerance of 1e-5 is that; in double precision 1e-12 has room to spare. A
# value that is a sum whose terms cancel is only as close as its terms are:
# `cancellation` says how many times larger than the value they are together,
# and the tolerance is that many times wider.
function floor_jax_check(k, leaves, c, candidates; floored, above=Int[], generic=nothing, indices=k.indices,
        cancellation=1)
    python = get(ENV, "RK_JAX_PYTHON", "")
    if isempty(python)
        @test_skip "set RK_JAX_PYTHON to run the emitted floor score"
        return nothing
    end
    T = eltype(c)
    n, K = length(indices), length(candidates)
    primitives = centering_primitives(T)
    kernels = (; score=k.score, losses=primitives.losses, select=primitives.select)
    isnothing(generic) || (kernels = (; kernels..., generic))
    native = floor_window(k.score, k, leaves[1:1], c, candidates; indices)
    leaf_text(leaf) = "(" * join(floor_py.((leaf.x, leaf.g, leaf.location, leaf.log_scale)), ", ") * ")"
    mktempdir() do dir
        write(joinpath(dir, "floor_score.py"), jax_kernels(kernels))
        check = """
            import sys, importlib.util
            sys.dont_write_bytecode = True
            import jax
            jax.config.update("jax_enable_x64", $(T === Float64 ? "True" : "False"))
            import numpy as np
            spec = importlib.util.spec_from_file_location("floor_score", sys.argv[1])
            module = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(module)
            dtype = np.$(T === Float64 ? "float64" : "float32")
            n, K = $n, $K
            control = np.array($(floor_py(c)), dtype)
            candidates = np.array($(floor_py(candidates)), dtype)
            indices = np.array($(floor_py(indices)))
            leaves = [[np.array(v, dtype) for v in leaf] for leaf in [$(join(leaf_text.(leaves), ", "))]]
            def window(score, leaves):
                acc = np.zeros((n * K, 8), dtype)
                for x, g, location, log_scale in leaves:
                    acc = score(acc, x, g, control, location, log_scale, indices, candidates, dtype(1))
                acc = np.asarray(acc)
                assert acc.dtype == dtype, acc.dtype
                return acc
            score = jax.jit(module.score)
            native = np.array($(floor_py(vec(permutedims(native)))), dtype).reshape(n * K, 8)
            # A single-precision candidate of a cell near -110 can be below the smallest normal
            # number (1.2e-38), where XLA may flush to zero what native Julia keeps.
            np.testing.assert_allclose(window(score, leaves[:1]), native,
                rtol=$(floor_py(cancellation * (T === Float64 ? 1e-12 : 1e-5))), atol=$(T === Float64 ? "0" : "1e-37"))
            # The comparison is not of zeros alone. A candidate whose frame single precision cannot
            # hold has an infinite mean and NaN among its moments (a weight at -110 seen from a
            # candidate of 0.9 or 1), and a sum over those is NaN: only the finite numbers are summed.
            assert np.abs(native[np.isfinite(native)]).sum() > 0
            acc = window(score, leaves)
            losses = np.asarray(jax.jit(module.losses)(acc, dtype(0))).reshape(K, n)
            selected = np.asarray(jax.jit(module.select)(losses.T, candidates, control[:n]))
            rows = acc.reshape(K, n, 8)
            for b in $(floor_py(floored .- 1)):
                assert all(np.array_equal(rows[t, b], rows[0, b]) for t in range(K)), ("rows", b)
                assert np.isfinite(losses[0, b]), ("loss", b, losses[:, b])
                assert all(losses[t, b] == losses[0, b] for t in range(K)), ("losses", b, losses[:, b])
                assert selected[b] == 0, ("selected", b, selected)
            if hasattr(module, "generic"):
                # The claim: a cell above -110 has the bits the former score gave it. Natively that
                # is one compiled function. Here `score` and `generic` are two XLA programs. If this
                # assertion fails and the rows agree to rounding, XLA compiled the `exp` of the two
                # differently: the rule is not at fault, the claim for emitted code becomes "equal
                # to rounding", and this comparison takes a tolerance.
                before = window(jax.jit(module.generic), leaves).reshape(K, n, 8)
                for b in $(floor_py(above .- 1)):
                    assert np.array_equal(rows[:, b], before[:, b], equal_nan=True), (
                        "a cell above -110 differs from the former score", b,
                        float(np.nanmax(np.abs(rows[:, b] - before[:, b]))))
            """
        command = `$python -B -c $check $(joinpath(dir, "floor_score.py"))`
        @test success(pipeline(command; stdout, stderr))
    end
    nothing
end

# Rows written by hand: each cell's spectral log scale is `m.spectral[p]`.
floor_spectrum(value, x, m, p) = value + m.spectral[p]
function floor_leaf(m, x, g, c, location, log_scale; block=FLOOR_RKM._centering_cell_gradient)
    keep = FLOOR_RKM._centering_noop_scale
    FLOOR_RKM._centering_floor_leaf(x, x, g, c, location, log_scale, m, block,
        keep, keep, keep, keep, keep, floor_spectrum, keep)
end

@testset "the floor rule starts at a spectral log scale of -110 ($T)" for T in (Float64, Float32)
    x, g, c = T[0.5, -0.25], T[3, 4], T[0.5, 0.25]
    location, log_scale = T[0.75, -1], T[-110, -110]
    m = (; effect=[1, 2], spectral=T[-110, nextfloat(T(-110))])
    position, gradient, leaf_location, leaf_log_scale = floor_leaf(m, x, g, c, location, log_scale)
    @test eltype(position) === eltype(gradient) === eltype(leaf_location) === eltype(leaf_log_scale) === T
    # At -110 the cell is scored with scale 1 and location 0: its coordinate is
    # the innovation z = (x - c * m) / s^c and its gradient h = s^c * g.
    @test position[1] === (x[1] - c[1] * location[1]) * exp(-c[1] * log_scale[1])
    @test gradient[1] === g[1] * exp(c[1] * log_scale[1])
    @test leaf_location[1] === zero(T) && leaf_log_scale[1] === zero(T)
    # Just above -110 the cell keeps every number.
    @test position[2] === x[2] && gradient[2] === g[2]
    @test leaf_location[2] === location[2] && leaf_log_scale[2] === log_scale[2]
    # The leaf is not written to.
    @test x == T[0.5, -0.25] && g == T[3, 4] && location == T[0.75, -1] && log_scale == T[-110, -110]
    # A cell of another family has the spectral log scale 0 and is never on the floor.
    other = floor_leaf((; effect=[1, 2], spectral=T[0, 0]), x, g, c, location, T[-200, -200])
    @test other == (x, g, location, T[-200, -200])
end

@testset "single precision on the floor" begin
    T = Float32
    m = (; effect=[1, 2], spectral=T[-150, -150])
    # A non-centred cell is its own innovation: its coordinate and gradient are kept exactly.
    # With c = 0.5 on the floor at -150, s^c = e^-75 and its inverse are both Float32 numbers.
    @test exp(T(-75)) > 0 && isfinite(exp(T(75)))
    x, g = T[2, 3f-33], T[3, 5f32]
    position, gradient, location, log_scale = floor_leaf(m, x, g, T[0, 0.5], T[0, 0], T[-150, -150])
    @test position[1] === x[1] && gradient[1] === g[1]
    @test position[2] ≈ x[2] * exp(75.0) rtol=1f-5
    @test gradient[2] ≈ g[2] * exp(-75.0) rtol=1f-5
    @test location == zeros(T, 2) && log_scale == zeros(T, 2)
    # The limit: with c = 0.6 at -150, or c = 0.9 at -110, 1 / s^c is past the largest Float32
    # number. The innovation is infinite, so no candidate of that cell gets a finite loss.
    @test exp(T(0.5) * 150) < Inf32 && exp(T(0.6) * 150) == Inf32
    @test exp(T(0.8) * 110) < Inf32 && exp(T(0.9) * 110) == Inf32
    over = floor_leaf(m, T[1f-39, 1f-39], T[3, 5], T[0.6, 0.9], T[0, 0], T[-150, -110])
    @test over[1] == T[Inf, Inf]
end

# Two levels of a grouped term in one block, as `_centering_block_gradient`
# reads them: level 2 is centred on level 1 with correlation r, and
# `base` is level 2's spectral log scale.
@testset "a level is on the floor by its spectral scale ($T)" for T in (Float64, Float32)
    rows(spectral, r) = (; effect=[1, 2], constant=zeros(T, 2), conditioning=[0; 1;;], ci=[0; 0;;],
        cv=T[0; r;;], spectral=T.(spectral))
    block = FLOOR_RKM._centering_block_gradient
    # Level 1 on the floor, level 2 above it: s_1^c_1 = e^-45, C[2,1] = e^base * r = 1.
    r, base = T(0.5), log(T(2))
    c = T[0.3, 0.4]
    log_scale = T[-150, base + log1p(-r^2) / 2]
    x, g = T[1.5f-20, 0.7], T[3f19, 4]
    position, gradient, location, leaf_log_scale = floor_leaf(rows([-150, base], r), x, g, c,
        T[0, 0.25], log_scale; block)
    # h_1 = s_1^c_1 * g_1 + c_2 * C[2,1] * g_2: the later level centred on it is in it.
    # The exponents are near 45, so the two sides differ by some hundred units in the last place.
    @test gradient[1] ≈ exp(c[1] * log_scale[1]) * g[1] + c[2] * g[2] rtol=10_000eps(T)
    @test position[1] ≈ x[1] * exp(-c[1] * log_scale[1]) rtol=64eps(T)
    @test location[1] === zero(T) && leaf_log_scale[1] === zero(T)
    # Level 2 is above the floor: its coordinate, gradient, location and log scale are kept.
    @test position[2] === x[2] && gradient[2] === g[2]
    @test location[2] === T(0.25) && leaf_log_scale[2] === log_scale[2]
    # A level whose spectral log scale is above -110 is not on the floor, even
    # where its correlation with the earlier levels takes its own log scale below -110.
    r = T(0.95)
    log_scale = T[0, -109 + log1p(-r^2) / 2]
    @test log_scale[2] < -110
    kept = floor_leaf(rows([0, -109], r), x, g, c, T[0, 0.25], log_scale; block)
    @test kept[1] == x && kept[3] == T[0, 0.25] && kept[4] == log_scale
    @test kept[2] == block(x, g, c, log_scale, rows([0, -109], r), ntuple(_ -> FLOOR_RKM._centering_noop_scale, 5)...,
        floor_spectrum, FLOOR_RKM._centering_noop_scale)
end

@testset "an HSGP weight on its scale floor ties its candidates and keeps c = 0 ($T)" for T in (Float64, Float32)
    k = floor_basis_frame(T)
    # A frame with HSGP cells brings its own leaf score, also where every block has one cell.
    @test k.score isa PureKernel
    @test k.indices == 1:4
    candidates = T.(collect(0.0:0.1:1.0))
    c = T[0.3, 0.6, 0.5, 0.2]
    n, K = length(c), length(candidates)
    leaves = [floor_basis_leaf(k, [sin(0.7i + b) for b in 1:4],
        [cos(1.3i + 0.4b) - 0.5sin(0.7i + b) for b in 1:4], 0.1sin(i), c) for i in 1:6]
    for leaf in leaves
        @test all(>(-110), leaf.log_scale[1:2])
        @test -150 < leaf.log_scale[3] <= -110
        @test leaf.log_scale[4] == -150
        @test leaf.location == zeros(T, 4)
    end
    rows(b) = b:n:n*K
    floored, above = 3:4, 1:2

    # One leaf into an empty accumulator: a row's means are the leaf's candidate
    # coordinate, gradient and change in log-Jacobian.
    leaf = first(leaves)
    one_leaf = FLOOR_RKM._candidate_moments(floor_window(k.score, k, [leaf], c, candidates))
    for b in floored
        @test one_leaf.mean_q[rows(b)] ≈ fill(leaf.z[b], K) rtol=16eps(T)
        @test one_leaf.mean_g[rows(b)] ≈ fill(leaf.h[b], K) rtol=16eps(T)
        @test all(iszero, one_leaf.mean_log_jacobian[rows(b)])
    end
    for b in above
        s = exp.(candidates .* leaf.log_scale[b])
        @test one_leaf.mean_q[rows(b)] ≈ s .* leaf.z[b] rtol=10_000eps(T)
        @test one_leaf.mean_g[rows(b)] ≈ leaf.h[b] ./ s rtol=10_000eps(T)
        @test one_leaf.mean_log_jacobian[rows(b)] ≈ (candidates .- c[b]) .* leaf.log_scale[b] rtol=64eps(T)
    end

    # A window on the floor.
    acc = floor_window(k.score, k, leaves, c, candidates)
    losses = reshape(invoke_kernel(centering_primitives(T).losses, acc, zero(T)), n, K)
    selected = invoke_kernel(centering_primitives(T).select, losses, candidates, c)
    for b in floored
        @test all(t -> isequal(acc[rows(b)[t], :], acc[b, :]), 1:K)
        @test isfinite(losses[b, 1])
        @test all(loss -> loss === losses[b, 1], losses[b, :])
        @test losses[b, 1] ≈ floor_correlation([l.z[b] for l in leaves], [l.h[b] for l in leaves]) atol=1000eps(T)
        @test c[b] != 0 && selected[b] === zero(T)
    end

    # A cell above -110 gets the bits it got before the rule.
    generic = floor_generic_score(T)
    before = floor_window(generic, k, leaves, c, candidates)
    before_losses = reshape(invoke_kernel(centering_primitives(T).losses, before, zero(T)), n, K)
    for b in above
        @test isequal(acc[rows(b), :], before[rows(b), :])
        @test isequal(losses[b, :], before_losses[b, :])
    end
    for b in floored
        @test !isequal(acc[rows(b), :], before[rows(b), :])
    end

    # The rule is per leaf: with a log SD of 10 the third weight is at about
    # -104.5, above -110, and that leaf is scored as before the rule.
    up = floor_basis_leaf(k, leaf.z, leaf.h, 10, c)
    @test -110 < up.log_scale[3] < -100 && up.log_scale[4] == -150
    scored_up = floor_window(k.score, k, [up], c, candidates)
    before_up = floor_window(generic, k, [up], c, candidates)
    @test isequal(scored_up[rows(3), :], before_up[rows(3), :])
    @test !isequal(scored_up[rows(4), :], before_up[rows(4), :])

    floor_jax_check(k, leaves, c, candidates; floored, above, generic)
end

# Two levels of a grouped term with one basis function: one block of two
# cells, level 2 centred on level 1 with the known correlation r. Level 1's
# spectral scale is on the floor and level 2's is 2.
@testset "a grouped term's level on its scale floor ($T)" for T in (Float64, Float32)
    r = 0.5
    plan = (; blocks=[(; target=0.0, kind=:levels, correlation=(; free=Int[], cpc=[r]))],
        cells=[(; cell=1, block=1, effect=1, family=:hsgp, level_index=1, conditioning=Int[],
                  scale=floor_scale(3, 0.0)),
               (; cell=2, block=1, effect=2, family=:hsgp, level_index=2, conditioning=[1],
                  scale=floor_scale(4, 0.0))])
    k = centering_kernels(plan; float_type=T)
    @test k.score isa PureKernel
    candidates = T.(collect(0.0:0.1:1.0))
    c = T[0.3, 0.4]
    n, K = length(c), length(candidates)
    rows(b) = b:n:n*K
    arrays = FLOOR_RKM._centering_arrays(plan, T)
    generic = floor_generic_score(T)
    # A leaf from its innovations `z` and the gradient `h` with respect to them:
    #     x_1 = s_1^c_1 * z_1,    x_2 = c_2 * C * z_1 + s_2^c_2 * z_2,
    #     h_1 = s_1^c_1 * g_1 + c_2 * C * g_2,    h_2 = s_2^c_2 * g_2.
    function level_leaf(z, h)
        model = T[z; -200; log(2) - FLOOR_SHIFT]
        location, log_scale = invoke_kernel(k.geometry, model)
        x = invoke_kernel(k.from_model, model, c)
        C = exp(log_scale[2] - log1p(-T(r)^2) / 2) * T(r)
        g2 = T(h[2]) * exp(-c[2] * log_scale[2])
        g1 = (T(h[1]) - c[2] * C * g2) * exp(-c[1] * log_scale[1])
        (; x, g=T[g1, g2, 0, 0], location, log_scale, z=T.(z), h=T.(h), C)
    end
    leaves = [level_leaf([sin(0.7i), cos(0.4i)], [cos(1.3i) - 0.5sin(0.7i), sin(0.9i) + 0.2]) for i in 1:6]
    leaf = first(leaves)
    @test leaf.log_scale[1] == -150
    @test leaf.log_scale[2] ≈ log(2) + log1p(-r^2) / 2 rtol=16eps(T)
    @test leaf.C ≈ 1 rtol=16eps(T)
    @test leaf.location ≈ T[0, leaf.C * leaf.z[1]] rtol=16eps(T)

    scored = floor_window(k.score, k, [leaf], c, candidates)
    moments = FLOOR_RKM._candidate_moments(scored)
    # Level 1 is on the floor: every candidate sees z_1, h_1 and no change in log-Jacobian.
    @test all(t -> isequal(scored[rows(1)[t], :], scored[1, :]), 1:K)
    # The exponents are near 45, so these agree to some hundred units in the last place.
    @test moments.mean_q[1] ≈ leaf.z[1] rtol=64eps(T)
    @test moments.mean_g[1] ≈ leaf.h[1] rtol=10_000eps(T)
    @test all(iszero, moments.mean_log_jacobian[rows(1)])
    # Level 2 is above the floor and gets the bits the block's score gave it before the rule.
    block_gradient = FLOOR_RKM._centering_block_gradient(leaf.x, leaf.g, c, leaf.log_scale, arrays.data,
        arrays.f_lin, arrays.f_unit, arrays.f_bnd, arrays.f_smp, arrays.f_mix, arrays.f_spec, arrays.f_fld)
    before = invoke_kernel(generic, zeros(T, n * K, 8), leaf.x, block_gradient, c, leaf.location,
        leaf.log_scale, k.indices, candidates, one(T))
    @test isequal(scored[rows(2), :], before[rows(2), :])
    @test moments.mean_g[rows(2)] ≈ leaf.h[2] ./ exp.(candidates .* leaf.log_scale[2]) rtol=10_000eps(T)
    @test !isequal(scored[rows(1), :], before[rows(1), :])

    # A window on the floor keeps level 1 non-centred.
    acc = floor_window(k.score, k, leaves, c, candidates)
    losses = reshape(invoke_kernel(centering_primitives(T).losses, acc, zero(T)), n, K)
    @test isfinite(losses[1, 1]) && all(loss -> loss === losses[1, 1], losses[1, :])
    @test invoke_kernel(centering_primitives(T).select, losses, candidates, c)[1] === zero(T)

    # h_1 is the sum of s_1^c_1 * g_1 and c_2 * C * g_2, which cancel: in this
    # leaf they are together 12.6 times h_1. The second holds the exponential
    # whose argument, near 45.7, XLA rounds once.
    later = c[2] * leaf.C * leaf.g[2]
    cancellation = (abs(leaf.h[1] - later) + abs(later)) / abs(leaf.h[1])
    @test 12 < cancellation < 13
    floor_jax_check(k, leaves, c, candidates; floored=[1], cancellation)
end

# Four basis weights whose spectral log scale is their own log SD coordinate,
# to the bit: at the frequency 0 and the known length scale 1 / sqrt(2pi) the
# squared-exponential spectrum adds log(rho * sqrt(2pi)) / 2 - rho^2 * 0 / 4 = 0.
# The product rho * sqrt(2pi) is 1 in double and in single precision, and a
# single-precision length scale in double-precision arithmetic leaves 1.4e-8,
# below half a unit in the last place of every log SD used here. Weight b has
# effect b and its log SD at coordinate 4 + b, so a test gives each weight the
# raw spectral log scale it wants. A level frame reads each weight's `c` as its
# first control.
const FLOOR_EXACT_RHO = inv(sqrt(2pi))
floor_exact_cells(::Type{T}) where {T} = [(; cell=b, block=1, effect=b, family=:hsgp, c=0.0,
    scale=floor_scale(4 + b, 0.0; rho=FLOOR_EXACT_RHO)) for b in 1:4]
# The raw spectral log scales: far below the floor, above it, exactly -110, and
# the next number above -110. The first and the third are on the floor.
floor_exact_log_sd(::Type{T}) where {T} = T[-200, 0.5, -110, nextfloat(T(-110))]
const FLOOR_EXACT_FLOORED = [1, 3]
const FLOOR_EXACT_ABOVE = [2, 4]

# One leaf of a frame whose first four controls are those weights'. The model
# point holds the innovations `z`, the log SDs and `tail`, which is whatever
# else the frame reads. The gradient holds h / s^c at the weights.
function floor_exact_leaf(k, z, h, control, tail)
    T = eltype(control)
    model = T[z; floor_exact_log_sd(T); tail]
    location, log_scale = invoke_kernel(k.geometry, model)
    x = invoke_kernel(k.from_model, model, control)
    g = zeros(T, length(model))
    g[1:4] = T.(h) .* exp.(-control[1:4] .* log_scale[1:4])
    (; x, g, location, log_scale, z=T.(z), h=T.(h))
end

# What a frame with those weights must show, natively and emitted. `former` is
# the score the frame had before the rule. The score is called as a warm-up
# calls it: with the whole control, the frame's whole geometry and the weights'
# coordinates as `indices`. Returns the accumulator of a window of six leaves.
function floor_exact_check(k, former, control, tail)
    T = eltype(control)
    pairs = k.indices[1:4]
    candidates = T.(collect(0.0:0.1:1.0))
    K = length(candidates)
    rows(b) = b:4:4K
    leaves = [floor_exact_leaf(k, [sin(0.7i + b) for b in 1:4],
        [cos(1.3i + 0.4b) - 0.5sin(0.7i + b) for b in 1:4], control, tail) for i in 1:6]
    leaf = first(leaves)
    # The frame's own spectral scale: -200 is floored at -150, and -110 is the
    # number the smooth floor returns for -110 (-150 + log1pexp(40) = -110).
    @test leaf.log_scale[1:4] == T[-150, 0.5, -110, nextfloat(T(-110))]
    @test leaf.location[1:4] == zeros(T, 4)
    scored = floor_window(k.score, k, [leaf], control, candidates; indices=pairs)
    before = floor_window(former, k, [leaf], control, candidates; indices=pairs)
    @test size(scored) == (4K, 8)
    moments = FLOOR_RKM._candidate_moments(scored)
    for b in FLOOR_EXACT_FLOORED
        # At or below -110: every candidate sees z, h and no change in log-Jacobian.
        @test all(t -> isequal(scored[rows(b)[t], :], scored[b, :]), 1:K)
        @test moments.mean_q[b] ≈ leaf.z[b] rtol=64eps(T)
        @test moments.mean_g[b] ≈ leaf.h[b] rtol=64eps(T)
        @test all(iszero, moments.mean_log_jacobian[rows(b)])
        @test !isequal(scored[rows(b), :], before[rows(b), :])
    end
    for b in FLOOR_EXACT_ABOVE
        # Above -110, also by one float: the bits the former score gave.
        @test isequal(scored[rows(b), :], before[rows(b), :])
    end
    acc = floor_window(k.score, k, leaves, control, candidates; indices=pairs)
    losses = reshape(invoke_kernel(centering_primitives(T).losses, acc, zero(T)), 4, K)
    selected = invoke_kernel(centering_primitives(T).select, losses, candidates, control[1:4])
    for b in FLOOR_EXACT_FLOORED
        @test isfinite(losses[b, 1]) && all(loss -> loss === losses[b, 1], losses[b, :])
        @test control[b] != 0 && selected[b] === zero(T)
    end
    floor_jax_check(k, leaves, control, candidates; floored=FLOOR_EXACT_FLOORED, above=FLOOR_EXACT_ABOVE,
        generic=former, indices=pairs)
    acc
end

# The boundary through the scale `centering_kernels` builds, not a stand-in:
# a weight whose raw spectral log scale is exactly -110 is on the floor, and
# one whose raw value is the next number above -110 is scored as before.
@testset "the boundary at -110 through a frame's own spectral scale ($T)" for T in (Float64, Float32)
    k = centering_kernels((; blocks=[(; target=0.0, kind=:basis)], cells=floor_exact_cells(T)); float_type=T)
    @test k.score isa PureKernel
    @test k.indices == 1:4
    floor_exact_check(k, floor_generic_score(T), T[0.3, 0.6, 0.5, 0.3], T[])
end

# A level frame, as BayesianRegressionModels describes a model with chains of
# states: its controls are its pairs', then its states'. The pairs are the four
# weights above. One chain of two states sits at coordinates 9 and 10, with its
# marginal SD at 11 and its persistence at 12, and its baseline reads no pair.
function floor_level_frame(::Type{T}) where {T}
    chains = [(; path=1, group=1, step=t, effect=8 + t, c=0.5) for t in 1:2]
    paths = [(; groups=1, steps=2, effects=[9, 10], sigma=(; coordinate=11, lower=0.0, upper=Inf),
                rho=(; coordinate=12, lower=0.0, upper=1.0))]
    locations = [(; weights=zeros(1, 0), common_weights=zeros(1, 0), coordinates=Int[], scales=Int[],
                    common_blocks=Int[], common_terms=Int[])]
    plan = (; blocks=[(; target=0.0, kind=:basis)], cells=floor_exact_cells(T), chains,
        fixed=(; paths, locations, commons=NamedTuple[]))
    centering_kernels(plan; float_type=T)
end

# The level frame's score (`cdar_floor_score`) reads the point with its
# marginal SD coordinates decoded and scores the pairs. A warm-up hands it the
# controls of pairs and states with the states' shares behind them, the
# geometry of pairs and states, and the pairs' coordinates.
@testset "a level frame's HSGP weights follow the floor rule ($T)" for T in (Float64, Float32)
    k = floor_level_frame(T)
    @test k.score isa PureKernel
    @test k.indices == [1, 2, 3, 4, 9, 10]
    @test k.level.effect == [9, 10]
    # Four weights, two states, and the two states' shares.
    control = T[0.3, 0.6, 0.5, 0.3, 0.5, 0.25, 0.5, 0.75]
    # The states, the log of the chain's marginal SD and its unconstrained persistence.
    tail = T[0.3, -0.2, log(0.5), 0.4]
    # Before the rule a level frame whose pairs are blocks of one cell had the warm-up's score of its pairs.
    former = FLOOR_RKM._leaf_score_kernel(T, FLOOR_RKM._cdar_score_pairs)
    acc = floor_exact_check(k, former, control, tail)
    # The selection a warm-up binds for a level frame chooses the pairs' controls and keeps the states'.
    select = FLOOR_RKM._typed_kernel(FLOOR_RKM._cdar_select_pairs, :selected; acc=Matrix{T},
        control=Vector{T}, candidates=Vector{T})
    selected = invoke_kernel(select, acc, control, T.(collect(0.0:0.1:1.0)))
    @test length(selected) == 8
    @test selected[FLOOR_EXACT_FLOORED] == zeros(T, 2)
    @test selected[5:8] == control[5:8]
end

# A whole warm-up with an HSGP frame bound.
#
# The model has two basis weights with standard normal innovations z_1 and
# z_2, the log SD `sd` they share with a standard normal prior, and one
# observation y of s_1 z_1 + s_2 z_2 with noise sigma. Weight 1 has
# omega2 = 2000: its spectral log scale is sd - 499.5, on the floor at -150
# wherever a chain goes. Weight 2 has omega2 = 4: its spectral log scale is
# about sd - 0.54, above -110 wherever a chain goes. The sampler holds
# x_b = s_b^c_b * z_b at coordinates 1 and 2 and sd at coordinate 3.
const FLOOR_FIT = (; y=1.5, sigma=0.1, omega2=(2000.0, 4.0))

# A spectral log scale after the smooth floor, and its derivative.
function floor_fit_logscale(v)
    v > -110 && return v, one(v)
    -150 + log1p(exp(v + 150)), 1 / (1 + exp(-(v + 150)))
end

# The log density of the sampler's point `q` in the frame with controls c1 and
# c2, and its gradient. With r = (y - s_1 z_1 - s_2 z_2) / sigma^2 the model's
# gradient with respect to z_b is -z_b + r s_b, and sd moves each z_b by
# -c_b z_b and each log scale by its derivative d_b.
function floor_fit_density(q, c1, c2)
    sd = q[3]
    ls1, d1 = floor_fit_logscale(sd + (FLOOR_SHIFT - FLOOR_FIT.omega2[1] / 4))
    ls2, d2 = floor_fit_logscale(sd + (FLOOR_SHIFT - FLOOR_FIT.omega2[2] / 4))
    z1, z2 = q[1] * exp(-c1 * ls1), q[2] * exp(-c2 * ls2)
    s1, s2 = exp(ls1), exp(ls2)
    r = (FLOOR_FIT.y - s1 * z1 - s2 * z2) / FLOOR_FIT.sigma^2
    value = -(z1^2 + z2^2 + sd^2) / 2 - r^2 * FLOOR_FIT.sigma^2 / 2 - c1 * ls1 - c2 * ls2
    g1, g2 = -z1 + r * s1, -z2 + r * s2
    gsd = -sd + d1 * (r * s1 * z1 - c1 * z1 * g1 - c1) + d2 * (r * s2 * z2 - c2 * z2 * g2 - c2)
    value, [g1 * exp(-c1 * ls1), g2 * exp(-c2 * ls2), gsd]
end
# The frame of both weights, and the frame of weight 2 alone, where coordinate 1 is z_1 itself.
floor_fit_both(q, control) = floor_fit_density(q, control[1], control[2])
floor_fit_alone(q, control) = floor_fit_density(q, zero(eltype(q)), control[1])
floor_fit_cell(number, effect, omega2) = (; cell=number, block=1, effect, family=:hsgp, scale=floor_scale(3, omega2))

# One chain's warm-up to its end. Every window that ends by its budget restarts
# (`variance_cond_target=1`), so the centring selection runs at each such end.
function floor_fit_run(frame, target, indices, control, position, inverse_mass)
    proto = warmuphmc_prototype(Float64, 3; n_cells=length(indices), control, centering=:adapt, indices,
        n_draws=60, n_evaluations=200, recording_target=200, stepsize_adaptation_limit=20,
        variance_cond_target=1.0, segment_evaluations=64, segment_length=32)
    native = FLOOR_RKM.BlackBoxKernel(:value_and_gradient; native=FLOOR_RKM.NativeBinding(target))
    method = warmuphmc_method(; value_and_gradient=native, prototype=proto, centering=frame,
        ad_backend=DI.AutoEnzyme())
    state = warmuphmc_state(method, proto; key=UInt64(7), position, inverse_mass)
    carry = advance!(quorum_state([state], method), 20_000)
    (; carry, state, control=copy(read!(state, :control)), position=copy(read!(state, :position)),
       updates=read!(state, :centering_updates), evaluations=read!(state, :evaluations),
       windows=read!(state, :window_index), phase=read!(state, :phase))
end

@testset "a warm-up takes a floored HSGP weight to c = 0 and leaves the other weight alone" begin
    blocks = [(; target=0.0, kind=:basis)]
    both = centering_kernels((; blocks, cells=[floor_fit_cell(1, 1, FLOOR_FIT.omega2[1]),
        floor_fit_cell(2, 2, FLOOR_FIT.omega2[2])]))
    alone = centering_kernels((; blocks, cells=[floor_fit_cell(1, 2, FLOOR_FIT.omega2[2])]))
    @test both.score isa PureKernel
    @test both.indices == [1, 2] && alone.indices == [2]

    # The density written above is the model's density under the frame's map,
    # and its gradient is that density's, by central differences.
    function through_frame(q, c)
        model, log_jacobian = invoke_kernel(both.map, q, c)
        location, log_scale = invoke_kernel(both.geometry, model)
        r = FLOOR_FIT.y - exp(log_scale[1]) * model[1] - exp(log_scale[2]) * model[2]
        -(model[1]^2 + model[2]^2 + model[3]^2) / 2 - r^2 / (2 * FLOOR_FIT.sigma^2) + log_jacobian
    end
    c = [0.3, 0.6]
    q = [0.4 * exp(0.3 * -150), -0.7, 0.3]
    value, gradient = floor_fit_density(q, c[1], c[2])
    @test invoke_kernel(both.geometry, invoke_kernel(both.map, q, c)[1])[2][1] == -150
    @test value ≈ through_frame(q, c) rtol=1e-12
    steps = [1e-6 * exp(0.3 * -150), 1e-6, 1e-6]
    for i in 1:3
        up, down = copy(q), copy(q)
        up[i] += steps[i]
        down[i] -= steps[i]
        @test gradient[i] ≈ (through_frame(up, c) - through_frame(down, c)) / (2 * steps[i]) rtol=1e-5
    end

    # The floored weight starts at c = 0.3 and ends non-centred. Its initial
    # coordinate has scale s^c = e^-45, so its inverse mass is (s^c)^2 = e^-90.
    moved = floor_fit_run(both, floor_fit_both, [1, 2], [0.3, 0.0], [0.4 * exp(0.3 * -150), 0.6, 0.2],
        [exp(0.6 * -150), 1.0, 1.0])
    @test moved.carry.finished && moved.phase == 4
    @test moved.updates >= 1
    @test moved.control[1] === 0.0

    # The weight above the floor ends where it does without the rule. The run
    # without the rule has the frame of that weight alone, scored by the
    # warm-up's own score as before the rule, and z_1 as a plain coordinate.
    # With the rule the floored weight starts at c = 0 and stays there, so both
    # runs are the same chain: the same controls of weight 2 at every window,
    # the same number of evaluations and the same last point, bit for bit.
    kept = floor_fit_run(both, floor_fit_both, [1, 2], [0.0, 0.0], [0.4, 0.6, 0.2], ones(3))
    plain = floor_fit_run((; alone..., score=nothing), floor_fit_alone, [2], [0.0], [0.4, 0.6, 0.2], ones(3))
    @test kept.carry.finished && kept.phase == 4 && plain.phase == 4
    @test kept.control[1] === 0.0
    @test kept.control[2] === plain.control[1]
    @test kept.updates == plain.updates
    @test kept.windows == plain.windows && kept.evaluations == plain.evaluations
    @test kept.position == plain.position
    println("floor warm-up: from c = (0.3, 0) to ", moved.control, " in ", moved.windows, " windows and ",
        moved.updates, " centring updates; weight 2 alone to ", plain.control, " in ", plain.windows,
        " windows and ", plain.updates, " centring updates")
end

@testset "a frame without HSGP cells keeps its score" begin
    empty_loc = (; coefficient=0, terms=NamedTuple[], containers=Int[], walks=NamedTuple[])
    scale = (; constant=0.0, linear=[(; coordinate=2, weight=1.0)], unit=NamedTuple[], bounded=NamedTuple[],
               simplex=NamedTuple[])
    plan = (; blocks=[(; target=1.0, log_scales=[scale], correlation=(; free=Int[], cpc=Float64[]), mixing=Int[])],
        cells=[(; cell=1, block=1, effect=1, family=:ranef, term=1, level_index=1, conditioning=Int[],
                  location=empty_loc)])
    # Every block has one cell and none is an HSGP weight: the warm-up's own score is the right one.
    @test isnothing(centering_kernels(plan).score)
    @test !FLOOR_RKM._centering_arrays(plan, Float64).spectral
end
