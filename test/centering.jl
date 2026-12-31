import ReactiveKernelsJAX

@testset "centering primitives" begin
    p = centering_primitives()
    v = [2.0, -4.0, 1.2]
    c = [0.0, 0.4, 1.0]
    loc = [10.0, 3.0, -1.0]
    logscale = log.([0.3, 2.0, 5.0])
    u, lj = invoke_kernel(p.to_model, v, c, loc, logscale)
    @test invoke_kernel(p.from_model, u, c, loc, logscale) ≈ v
    @test lj ≈ -sum(c .* logscale)
    @test u[1] == v[1]
    g = [0.3, -0.7, 1.2]
    t = [0.9, 0.0, 0.3]
    qt, gt, dlj = invoke_kernel(p.candidates, v, g, c, t, loc, logscale)
    @test qt ≈ invoke_kernel(p.from_model, u, t, loc, logscale)
    @test gt ≈ g .* exp.((c .- t) .* logscale)
    @test dlj ≈ (t .- c) .* logscale

    acc = zeros(3, 8)
    left = copy(acc)
    right = copy(acc)
    qs = [1e8 .+ [1., 2., 3., 4., 5.], [-2., 0., 4., 3., 8.], [2., 2., 2., 2., 2.]]
    gs = [[4., 2., -1., 1., -3.], [1., 5., 2., 8., 4.], [2., 3., 1., 2., 4.]]
    weights = [1., 0.5, 2., 1.5, 3.]
    for i in 1:5
        q = [x[i] for x in qs]
        g = [x[i] for x in gs]
        w = fill(weights[i], 3)
        acc = invoke_kernel(p.observe, acc, q, g, zeros(3), w, 1.0)
        if i <= 2
            left = invoke_kernel(p.observe, left, q, g, zeros(3), w, 1.0)
        else
            right = invoke_kernel(p.observe, right, q, g, zeros(3), w, 1.0)
        end
    end
    @test invoke_kernel(p.merge, left, right) ≈ acc
    losses = invoke_kernel(p.losses, acc, 0.0)
    for i in 1:2
        q, g = qs[i], gs[i]
        mq = sum(weights .* q) / sum(weights)
        mg = sum(weights .* g) / sum(weights)
        expected = sum(weights .* (q .- mq) .* (g .- mg)) /
            sqrt(sum(weights .* (q .- mq).^2) * sum(weights .* (g .- mg).^2))
        @test losses[i] ≈ expected atol=1e-8
    end
    @test isnan(losses[3])
    @test all(isnan, invoke_kernel(p.losses, zeros(3, 8), 0.0))
    @test invoke_kernel(p.observe, acc, fill(NaN, 3), zeros(3), zeros(3), zeros(3), 1.0) == acc
    @test_throws ArgumentError invoke_kernel(p.observe, acc, zeros(3), zeros(3), zeros(3), -ones(3), 1.0)
    selected = invoke_kernel(p.select, [NaN Inf -Inf; 0.3 -0.2 -0.2; Inf 0.2 0.4], [0., 0.5, 1.], [0.7, 0.8, 0.9])
    @test selected == [0.7, 0.5, 0.5]
end

# Two cells of one block. With `z` the block's innovations, cell j's sampler
# coordinate is
#     x_j = c_j * m_j + s_j^c_j * z_j,    m_1 = 0,    m_2 = C * z_1,
# so the frame with controls `c` has the Jacobian `∂x/∂z`
#     A(c) = [s_1^c_1  0;  c_2 * C  s_2^c_2].
# A gradient `g` in that frame is `h = A(c)' * g` with respect to `z`, and
# `A(c')' \ h` in the frame with controls `c'`. `h` is the same in every frame
# of the block.
#
# A candidate t for cell k is scored with h_k / s_k^t: the gradient of cell k's
# coordinate at control t while the block's other cells are innovations. The
# reason is that the candidate for one control uses no other control. That is
# BayesianRegressionModels' rule for a block (`_centering_frame` and
# `_score_candidate` of its WarmupHMC extension), and this package follows it.
#
# The case: s = (2, 3), C = 0.5, c = (0, 1), g = (3, 4), and candidate t = 1
# for cell 1. Then h = (1 * 3 + 1 * 0.5 * 4, 3 * 4) = (5, 12), and the block
# scores h_1 / s_1^t = 5 / 2 = 2.5. `candidate_observations` alone, the rule
# for a block of one cell, returns g_1 * s_1^(c_1 - t) = 1.5: the gradient of
# the frame c' = (1, 1), which moves with cell 2's control (by
# s_1^-t * c_2 * C * g_2 = 1 here). A frame with such a block therefore
# brings its own leaf score, `centering_kernels(...).score`.
#
# `block_frame` describes the two cells as BayesianRegressionModels' rows do:
# cell 2's own log scale `log(hypot(C, s_2))` and a partial correlation r with
# C = hypot(C, s_2) * r, known or (`free = true`) the tanh of coordinate 3.
function block_frame(s, C; free=false)
    stick = hypot(C, s[2])
    r = C / stick
    scale(v) = (; constant=log(v), linear=NamedTuple[], unit=NamedTuple[], bounded=NamedTuple[],
                  simplex=NamedTuple[])
    empty_loc = (; coefficient=0, terms=NamedTuple[], containers=Int[], walks=NamedTuple[])
    plan = (;
        blocks=[(; target=1.0, log_scales=[scale(s[1]), scale(stick)],
                   correlation=free ? (; free=[3], cpc=Float64[]) : (; free=Int[], cpc=[r]), mixing=Int[])],
        cells=[(; cell=1, block=1, effect=1, family=:ranef, term=1, level_index=1, conditioning=Int[],
                  location=empty_loc),
               (; cell=2, block=1, effect=2, family=:ranef, term=2, level_index=1, conditioning=[1],
                  location=empty_loc)])
    (; kernels=centering_kernels(plan), raw=atanh(r))
end

# One leaf scored into an empty accumulator: every row's means are that leaf's
# candidate coordinate, gradient and change in log-Jacobian. Rows run through
# the cells for the first candidate, then for the second, and so on.
leaf_moments(k, x, g, c, location, log_scale, candidates) = ReactiveKernelMethods._candidate_moments(
    invoke_kernel(k.score, zeros(length(c) * length(candidates), 8), x, g, c, location, log_scale,
        k.indices, candidates, 1.0))

@testset "a block scores a cell's candidate without the other cells' controls" begin
    s, C, c, g, t = [2.0, 3.0], 0.5, [0.0, 1.0], [3.0, 4.0], 1.0
    k = block_frame(s, C).kernels
    @test k.indices == [1, 2]
    A(c) = [s[1]^c[1] 0.0; c[2]*C s[2]^c[2]]
    z = [0.5, -0.4]
    x = c .* [0.0, C * z[1]] .+ s .^ c .* z
    model, _ = invoke_kernel(k.map, x, c)
    location, log_scale = invoke_kernel(k.geometry, model)
    @test location ≈ [0.0, C * z[1]]
    @test log_scale ≈ log.(s)
    h = transpose(A(c)) * g
    @test h == [5.0, 12.0]
    scored = leaf_moments(k, x, g, c, location, log_scale, [t])
    @test scored.mean_g[1] ≈ 2.5
    @test scored.mean_g[1] ≈ h[1] / s[1]^t
    @test scored.mean_q[1] ≈ t * location[1] + s[1]^t * z[1]
    @test scored.mean_log_jacobian[1] ≈ (t - c[1]) * log_scale[1]
    # No later cell is centred on cell 2, so its gradient is scored as it is.
    @test scored.mean_g[2] ≈ g[2] * s[2]^(c[2] - t)
    @test scored.mean_g[2] ≈ h[2] / s[2]^t
    # The rule for a block of one cell would give cell 1 the frame c' = (1, 1).
    _, alone, _ = invoke_kernel(centering_primitives().candidates, x, g, c, [t, c[2]], location, log_scale)
    @test alone[1] ≈ 1.5
    @test alone[1] ≈ (transpose(A([t, c[2]])) \ h)[1]
end

# The same point and the same density seen from two frames that differ in cell
# 2's control only: `z` and `h` are fixed, and each frame's coordinates and
# gradient follow from them.
@testset "a later cell's control does not move an earlier cell's candidate scores" begin
    s, C = [2.0, 3.0], 0.5
    k, raw = block_frame(s, C; free=true)
    z, h = [0.5, -0.4], [5.0, 12.0]
    candidates = collect(0.0:0.1:1.0)
    n = length(candidates)
    A(c) = [s[1]^c[1] 0.0; c[2]*C s[2]^c[2]]
    function scores(c)
        x = [c .* [0.0, C * z[1]] .+ s .^ c .* z; raw]
        g = [transpose(A(c)) \ h; 0.7]
        model, _ = invoke_kernel(k.map, x, c)
        location, log_scale = invoke_kernel(k.geometry, model)
        block = leaf_moments(k, x, g, c, location, log_scale, candidates)
        _, alone, _ = invoke_kernel(centering_primitives().candidates, repeat(x[1:2]; outer=n),
            repeat(g[1:2]; outer=n), repeat(c; outer=n), repeat(candidates; inner=2),
            repeat(location; outer=n), repeat(log_scale; outer=n))
        (; block, alone, location, log_scale)
    end
    before, after = scores([0.4, 1.0]), scores([0.4, 0.3])
    @test before.location ≈ [0.0, C * z[1]]
    @test before.log_scale ≈ log.(s)
    cell1, cell2 = 1:2:2n, 2:2:2n
    @test before.block.mean_g[cell1] ≈ h[1] ./ s[1] .^ candidates
    @test after.block.mean_g[cell1] ≈ before.block.mean_g[cell1]
    @test after.block.mean_q[cell1] ≈ before.block.mean_q[cell1]
    @test after.block.mean_log_jacobian[cell1] ≈ before.block.mean_log_jacobian[cell1]
    # Cell 2's candidates see the same coordinates and gradients from both frames too.
    @test after.block.mean_g[cell2] ≈ h[2] ./ s[2] .^ candidates
    @test after.block.mean_q[cell2] ≈ before.block.mean_q[cell2]
    # The rule for a block of one cell does move with cell 2's control.
    @test !isapprox(after.alone[cell1], before.alone[cell1]; rtol=0.1)
    # An exported fit runs the block's score in JAX: the emitted score fills
    # the accumulator as the native one does.
    python = get(ENV, "RK_JAX_PYTHON", "")
    if isempty(python)
        @test_skip "set RK_JAX_PYTHON to run the emitted block score"
    else
        c = [0.4, 0.3]
        x = [c .* [0.0, C * z[1]] .+ s .^ c .* z; raw]
        g = [transpose(A(c)) \ h; 0.7]
        native = invoke_kernel(k.score, zeros(2n, 8), x, g, c, after.location, after.log_scale,
            k.indices, candidates, 1.0)
        mktempdir() do dir
            write(joinpath(dir, "block_score.py"), jax_kernels((; score=k.score)))
            check = """
                import sys, importlib.util
                sys.dont_write_bytecode = True
                import jax
                jax.config.update("jax_enable_x64", True)
                import numpy as np
                spec = importlib.util.spec_from_file_location("block_score", sys.argv[1])
                module = importlib.util.module_from_spec(spec)
                spec.loader.exec_module(module)
                emitted = jax.jit(module.score)(np.zeros(($(2n), 8)), np.array($x), np.array($g),
                    np.array($c), np.array($(after.location)), np.array($(after.log_scale)),
                    np.array($(k.indices)), np.array($candidates), 1.0)
                native = np.array($(vec(permutedims(native)))).reshape($(2n), 8)
                np.testing.assert_allclose(emitted, native, rtol=1e-12, atol=1e-12)
                assert np.abs(native).sum() > 0
                """
            command = `$python -B -c $check $(joinpath(dir, "block_score.py"))`
            @test success(pipeline(command; stdout, stderr))
        end
    end
end

# The block's gradient on rows written by hand: cell 2 is centred on cell 1,
# with log scale `base` before its correlation `r` with cell 1.
@testset "a block's gradient where a scale leaves the float range" begin
    keep = ReactiveKernelMethods._centering_noop_scale
    block(x, g, c, log_scale, m) = ReactiveKernelMethods._centering_block_gradient(x, g, c, log_scale, m,
        keep, keep, keep, keep, keep, keep, keep)
    rows(T, base, r) = (; effect=[1, 2], constant=T[0, base], conditioning=[0; 1;;], ci=[0; 0;;],
        cv=T[0; r;;])
    # Without a correlation the later cell adds exactly nothing, at any scale.
    g = [3.0, 4.0]
    @test block(zeros(2), g, [1.0, 1.0], [-800.0, 0.0], rows(Float64, 0.0, 0.0)) == g
    # A floored scale in single precision: s_1^c_1 = e^-90 and C = e^-150 / 2
    # are both below the smallest Float32, and C / s_1^c_1 = e^-60 / 2 is not.
    T = Float32
    @test exp(T(-150)) == 0 && isinf(exp(T(90)))
    scored = block(zeros(T, 2), T[3, 4], T[0.6, 1], T[-150, -150], rows(T, -150, 0.5))
    @test scored == T[3, 4]
    # At ordinary scales it is h_1 / s_1^c_1 = g_1 + c_2 * C * g_2 / s_1^c_1.
    @test block(zeros(2), g, [0.5, 1.0], log.([2.0, 3.0]), rows(Float64, log(hypot(0.5, 3.0)),
        0.5 / hypot(0.5, 3.0)))[1] ≈ 3 + 0.5 * 4 / sqrt(2)
end

# The score of a chain's states over the grid of scales (`cdar_score`) is built
# for a level of chain states. BayesianRegressionModels' frames have one and
# this file's do not, so a level of two chains with three and two states is
# written out here, with the fields the score reads. Coordinate 1 is the walk's
# raw correlation, 2 an ordinary cell, 3 to 7 the states.
@testset "the chain's score of scales fills its rows natively and in JAX alike" begin
    # These seven are fields of the level that `_cdar_arrays` (`src/cdar.jl`) builds from
    # BayesianRegressionModels' frame, under the names the score's text reads. This set fails when a
    # field is renamed there and in the score's text; a rename in `_cdar_arrays` alone leaves it passing.
    level = (; path=[1, 1, 1, 1, 1], group=[1, 1, 1, 2, 2], effect=[3, 4, 5, 6, 7], first_state=[1, 4],
        rho=[1], rlo=[-1.0], rhi=[1.0])
    n, p = 5, 1
    score = ReactiveKernelMethods._cdar_selection_kernels(level, Float64).score_chain
    candidates = [0.0, 0.5, 1.0]
    K = length(candidates)
    location = [0.2, 0.3, -0.1, 0.4, 0.0, 0.25]
    log_scale = [-0.5, 0.3, -0.2, 0.6, 0.1, -0.4]
    # The cell's control, then the states' scales, then their shares.
    control = [0.4, 0.3, 0.6, 0.2, 0.8, 0.5, 0.7, 0.1, 0.9, 0.4, 0.6]
    proposal = [0.4, 0.3, 0.6, 0.2, 0.8, 0.5, 0.5, 0.2, 0.8, 0.3, 0.7]
    points = [(model=[0.3, -0.2, 0.5, -0.4, 0.1, 0.7, -0.6], gradient=[0.2, 0.1, -0.3, 0.6, -0.5, 0.4, 0.8]),
              (model=[-0.1, 0.4, -0.7, 0.2, 0.9, -0.3, 0.5], gradient=[-0.4, 0.3, 0.7, -0.2, 0.1, -0.6, 0.5])]
    update(acc, q) = invoke_kernel(score, acc, q.model, q.gradient, location, log_scale, control, proposal,
        candidates)
    one_point = update(zeros(K * n, 8), points[1])
    # After one point a row's mean log Jacobian is its log step, and row
    # (c - 1) n + j is state j seen from candidate c.
    @test one_point[:, 7] ≈ vec([(1 - c) * log_scale[p+j] for j in 1:n, c in candidates])
    # And its mean position is the state's residual over that step.
    @test one_point[:, 2] ≈ vec([((1 - proposal[p+n+j]) * location[p+j] +
        exp(log_scale[p+j]) * points[1].model[level.effect[j]]) / exp((1 - c) * log_scale[p+j])
        for j in 1:n, c in candidates])
    native = update(one_point, points[2])
    @test all(isfinite, native)
    @test all(>(0), native[:, 4])
    python = get(ENV, "RK_JAX_PYTHON", "")
    if isempty(python)
        @test_skip "set RK_JAX_PYTHON to run the emitted chain score"
    else
        pairs = join(("(np.array($(q.model)), np.array($(q.gradient)))" for q in points), ", ")
        mktempdir() do dir
            write(joinpath(dir, "chain_score.py"), jax_kernels((; score)))
            check = """
                import sys, importlib.util
                sys.dont_write_bytecode = True
                import jax
                jax.config.update("jax_enable_x64", True)
                import numpy as np
                spec = importlib.util.spec_from_file_location("chain_score", sys.argv[1])
                module = importlib.util.module_from_spec(spec)
                spec.loader.exec_module(module)
                score = jax.jit(module.score)
                acc = np.zeros(($(K * n), 8))
                for model, gradient in [$pairs]:
                    acc = score(acc, model, gradient, np.array($location), np.array($log_scale),
                        np.array($control), np.array($proposal), np.array($candidates))
                native = np.array($(vec(permutedims(native)))).reshape($(K * n), 8)
                np.testing.assert_allclose(acc, native, rtol=1e-12, atol=1e-12)
                assert np.abs(native).sum() > 0
                """
            command = `$python -B -c $check $(joinpath(dir, "chain_score.py"))`
            @test success(pipeline(command; stdout, stderr))
        end
    end
end

@testset "centering_kernels O(K) ILR simplex and atom specialization" begin
    empty_loc = (; coefficient=0, terms=NamedTuple[], containers=Int[], walks=NamedTuple[])
    lin_scale = (; constant=0.0, linear=[(; coordinate=2, weight=1.0)],
                   unit=NamedTuple[], bounded=NamedTuple[], simplex=NamedTuple[])
    lin_plan = (;
        blocks=[(; target=1.0, log_scales=[lin_scale], correlation=(; free=Int[], cpc=Float64[]), mixing=Int[])],
        cells=[(; cell=1, block=1, effect=1, family=:ranef, term=1, level_index=1,
                  conditioning=Int[], location=empty_loc)])
    ck_lin = centering_kernels(lin_plan)
    src_lin = jax_kernels((; ck_lin.map))
    @test count("fori_loop", src_lin) == 2

    function bf_ilr_log_simplex(coords, entry)
        n = length(coords)
        x = BigFloat.(coords)
        z = zeros(BigFloat, n + 1)
        for j in 1:(n + 1)
            val = zero(BigFloat)
            for i in j:n
                val += x[i] / sqrt(BigFloat(i * (i + 1)))
            end
            if j > 1
                val -= (j - 1) * x[j - 1] / sqrt(BigFloat((j - 1) * j))
            end
            z[j] = val
        end
        mz = maximum(z)
        Float64(z[entry] - mz - log(sum(exp.(z .- mz))))
    end

    # Multi-cell plan exercising both padded (n = 2 < K = 8) and full (n = K = 8) ILR simplices.
    s_pad = (; constant=0.0, linear=NamedTuple[], unit=NamedTuple[], bounded=NamedTuple[],
               simplex=[(; coordinates=[3, 4], entry=2, weight=0.7, transform=:stan)])
    s_full = (; constant=0.1, linear=NamedTuple[], unit=NamedTuple[], bounded=NamedTuple[],
                simplex=[(; coordinates=collect(5:12), entry=5, weight=-0.4, transform=:stan)])
    ilr_plan = (;
        blocks=[(; target=1.0, log_scales=[s_pad], correlation=(; free=Int[], cpc=Float64[]), mixing=Int[]),
                (; target=0.5, log_scales=[s_full], correlation=(; free=Int[], cpc=Float64[]), mixing=Int[])],
        cells=[(; cell=1, block=1, effect=1, family=:ranef, term=1, level_index=1, conditioning=Int[], location=empty_loc),
               (; cell=2, block=2, effect=2, family=:ranef, term=1, level_index=1, conditioning=Int[], location=empty_loc)])
    ck_ilr = centering_kernels(ilr_plan)
    # Every block here has one cell: the warm-up's own score is the right one.
    @test isnothing(ck_ilr.score)
    q = [0.4, -0.3, 0.25, -0.6, 0.1, -0.2, 0.5, 0.3, -0.4, 0.15, -0.35, 0.2]
    ctrl = [0.2, 0.8]
    mp, lj = invoke_kernel(ck_ilr.map, q, ctrl)
    @test invoke_kernel(ck_ilr.from_model, mp, ctrl) ≈ q
    _, scales = invoke_kernel(ck_ilr.geometry, mp)
    @test isapprox(scales[1], 0.7 * bf_ilr_log_simplex(q[3:4], 2); rtol=1e-13, atol=1e-14)
    @test isapprox(scales[2], 0.1 - 0.4 * bf_ilr_log_simplex(q[5:12], 5); rtol=1e-13, atol=1e-14)
    @test isapprox(lj, (1.0 - ctrl[1]) * scales[1] + (0.5 - ctrl[2]) * scales[2]; rtol=1e-13, atol=1e-14)
end

@testset "minibatch_svi O(B) indexed gather and masked scatter" begin
    RKM = ReactiveKernelMethods
    g_col = PureKernel(RKM._svi_gather_columns; have=(:a, :index), want=:result,
        types=(; a=Matrix{Float64}, index=Vector{Int}))
    g_slc = PureKernel(RKM._svi_gather_slices; have=(:a, :index), want=:result,
        types=(; a=Array{Float64,3}, index=Vector{Int}))
    g_ent = PureKernel(RKM._svi_gather_entries; have=(:a, :index), want=:result,
        types=(; a=Vector{Float64}, index=Vector{Int}))
    s_col = PureKernel(RKM._svi_scatter_columns; have=(:a, :index, :mask, :values), want=:result,
        types=(; a=Matrix{Float64}, index=Vector{Int}, mask=Vector{Bool}, values=Matrix{Float64}))
    s_slc = PureKernel(RKM._svi_scatter_slices; have=(:a, :index, :mask, :values), want=:result,
        types=(; a=Array{Float64,3}, index=Vector{Int}, mask=Vector{Bool}, values=Array{Float64,3}))
    s_ent = PureKernel(RKM._svi_scatter_entries; have=(:a, :index, :mask, :values), want=:result,
        types=(; a=Vector{Float64}, index=Vector{Int}, mask=Vector{Bool}, values=Vector{Float64}))

    src = jax_kernels((; g_col, g_slc, g_ent, s_col, s_slc, s_ent))
    @test !occursin("_rk_empty_access", src)

    # Active slots + padded duplicate index (`mask[3] == false` repeats index 2) + NaN in untouched unit 1
    a2 = reshape(collect(1.0:15.0), 3, 5)
    a2[1, 1] = NaN
    v2 = reshape(collect(101.0:109.0), 3, 3)
    idx = [2, 4, 2]
    msk = Bool[true, true, false]
    @test invoke_kernel(g_col, a2, idx) == a2[:, idx]
    out2 = invoke_kernel(s_col, a2, idx, msk, v2)
    @test out2[:, 2] == v2[:, 1]
    @test out2[:, 4] == v2[:, 2]
    @test isequal(out2[:, [1, 3, 5]], a2[:, [1, 3, 5]])
    @test isequal(invoke_kernel(s_col, a2, [2, 2, 2], Bool[false, false, false], v2), a2)

    # Zero-dimension promoted unit columns (d = 0)
    @test size(invoke_kernel(g_col, zeros(0, 5), idx)) == (0, 3)
    @test size(invoke_kernel(s_col, zeros(0, 5), idx, msk, zeros(0, 3))) == (0, 5)

    # 3D slices and 1D entries
    a3 = reshape(collect(1.0:45.0), 3, 3, 5)
    v3 = reshape(collect(201.0:227.0), 3, 3, 3)
    @test invoke_kernel(g_slc, a3, idx) == a3[:, :, idx]
    out3 = invoke_kernel(s_slc, a3, idx, msk, v3)
    @test out3[:, :, 2] == v3[:, :, 1] && out3[:, :, 4] == v3[:, :, 2] && out3[:, :, [1, 3, 5]] == a3[:, :, [1, 3, 5]]

    a1 = [10.0, 20.0, 30.0, 40.0, 50.0]
    v1 = [-2.0, -4.0, -99.0]
    @test invoke_kernel(g_ent, a1, idx) == a1[idx]
    @test invoke_kernel(s_ent, a1, idx, msk, v1) == [10.0, -2.0, 30.0, -4.0, 50.0]

    # The gather reads the old array. The masked scatter then writes the
    # same name in its bank, leaving the caller's array untouched.
    g_m = MethodGraph([Quantity(:u), Quantity(:b), Quantity(:m), Quantity(:v), Quantity(:g)])
    for (gather, scatter, u, v) in ((g_ent, s_ent, a1, v1), (g_col, s_col, a2, v2), (g_slc, s_slc, a3, v3))
        prog = RKM.ResolvedMethod(g_m, (:u, :b, :m, :v), (:g, :u), RKM.ResolvedSequence(
            RKM.ResolvedCall((:g,), gather, (:u, :b)),
            RKM.ResolvedCall((:u,), scatter, (:u, :b, :m, :v))))
        ws = prepare_julia(prog, (; u, b=idx, m=msk, v, g=v))
        @test isempty(ws.kernels)
        before = copy(u)
        got_g, got_u = transition!(ws, (similar(v), similar(u)), nothing, u, idx, msk, v)
        @test isequal(got_g, invoke_kernel(gather, before, idx))
        @test isequal(got_u, invoke_kernel(scatter, before, idx, msk, v))
        @test isequal(u, before)
    end
    # The same specification may be prepared with a different input order.
    swapped = PureKernel(RKM._svi_scatter_columns; have=(:a, :index, :values, :mask), want=:result)
    prog = RKM.ResolvedMethod(g_m, (:u, :b, :m, :v), (:u,), RKM.ResolvedSequence(
        RKM.ResolvedCall((:u,), swapped, (:u, :b, :v, :m))))
    ws = prepare_julia(prog, (; u=a2, b=idx, m=msk, v=v2, g=v2))
    @test isequal(only(transition!(ws, (similar(a2),), nothing, a2, idx, msk, v2)), out2)
end

# The scale of an HSGP cell is BayesianRegressionModels' function of the cell's
# scale record. Without that package the frame is refused and the error names
# it. In a session that loaded it (a file of the BRM tests ran first) the same
# rows build a frame.
@testset "an HSGP cell takes its scale from BayesianRegressionModels" begin
    known(v) = (; coordinate=0, lower=v, upper=v)
    plan = (; blocks=[(; target=0.0, kind=:basis)],
        cells=[(; cell=1, block=1, effect=1, family=:hsgp,
            scale=(; spectrum=:exp_quad, sigma=(; coordinate=2, lower=0.0, upper=Inf),
                     length_scales=[known(1.0)], omega2=[1.0]))])
    if isnothing(Base.get_extension(ReactiveKernelMethods, :ReactiveKernelMethodsBRMExt))
        @test_throws "load that package (`using BayesianRegressionModels`)" centering_kernels(plan)
    else
        @test centering_kernels(plan).score isa PureKernel
    end
end
