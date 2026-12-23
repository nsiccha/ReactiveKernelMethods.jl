# The score of an HSGP cell on its scale floor.
#
# An HSGP cell reads its spectral log scale as it is above -110, and floored
# smoothly at -150 once it is at or below -110 (`_centering_spectral_logscale`).
# On the floor the scale is practically the same number at every point, so the
# candidate frames `s^t * z` are fixed multiples of each other: their losses
# tie up to rounding, and rounding would pick the control. A control above 0
# picked that way is a funnel once the length scale shortens. So
# BayesianRegressionModels scores such a cell with scale 1 and location 0 for
# every candidate (`_centering_frame` of its WarmupHMC extension, its snag
# adaptive-centeri-eca5a77c), and this package follows it: every candidate sees
# the innovation `z`, the gradient `h` with respect to it and no change in
# log-Jacobian. The losses of a cell that stays on the floor are then equal bit
# for bit, and the selection keeps the first candidate, `c = 0`. `z` and `h`
# keep the floored scale; a cell above -110 keeps every number it had.
#
# Run alone: julia --project=test test/centering_floor.jl, with RK_JAX_PYTHON
# set to a Python that has JAX for the emitted score.

using Test
using ReactiveKernelMethods

const FLOOR_RKM = ReactiveKernelMethods

floor_known(v) = (; coordinate=0, lower=v, upper=v)

# An HSGP cell's scale as BayesianRegressionModels' rows give it: a
# squared-exponential spectrum on one axis with the known length scale 1, and
# the log of the marginal SD at coordinate `sd`. Its spectral log scale is
# x[sd] + FLOOR_SHIFT - omega2 / 4 before the floor.
floor_scale(sd, omega2) = (; spectrum=:exp_quad,
    sigma=(; kind=:log_predictor, intercept=sd, z=0, sd=floor_known(0.0)),
    length_scales=[floor_known(1.0)], omega2=[omega2])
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
# second, and so on.
function floor_window(score, k, leaves, c, candidates)
    T = eltype(c)
    acc = zeros(T, length(c) * length(candidates), 8)
    for leaf in leaves
        acc = invoke_kernel(score, acc, leaf.x, leaf.g, c, leaf.location, leaf.log_scale, k.indices,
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
# selection gives it 0. With `generic` (the score of a frame of blocks of one
# cell before the rule) every cell in `above` has the rows that score gives.
function floor_jax_check(k, leaves, c, candidates; floored, above=Int[], generic=nothing)
    python = get(ENV, "RK_JAX_PYTHON", "")
    if isempty(python)
        @test_skip "set RK_JAX_PYTHON to run the emitted floor score"
        return nothing
    end
    T = eltype(c)
    n, K = length(c), length(candidates)
    primitives = centering_primitives(T)
    kernels = (; score=k.score, losses=primitives.losses, select=primitives.select)
    isnothing(generic) || (kernels = (; kernels..., generic))
    native = floor_window(k.score, k, leaves[1:1], c, candidates)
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
            indices = np.array($(floor_py(k.indices)))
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
            np.testing.assert_allclose(window(score, leaves[:1]), native, rtol=$(T === Float64 ? "1e-12" : "1e-5"), atol=0)
            assert np.abs(native).sum() > 0
            acc = window(score, leaves)
            losses = np.asarray(jax.jit(module.losses)(acc, dtype(0))).reshape(K, n)
            selected = np.asarray(jax.jit(module.select)(losses.T, candidates, control))
            rows = acc.reshape(K, n, 8)
            for b in $(floor_py(floored .- 1)):
                assert all(np.array_equal(rows[t, b], rows[0, b]) for t in range(K)), ("rows", b)
                assert np.isfinite(losses[0, b]), ("loss", b, losses[:, b])
                assert all(losses[t, b] == losses[0, b] for t in range(K)), ("losses", b, losses[:, b])
                assert selected[b] == 0, ("selected", b, selected)
            if hasattr(module, "generic"):
                before = window(jax.jit(module.generic), leaves).reshape(K, n, 8)
                for b in $(floor_py(above .- 1)):
                    assert np.array_equal(rows[:, b], before[:, b], equal_nan=True), ("above", b)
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

    floor_jax_check(k, leaves, c, candidates; floored=[1])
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
