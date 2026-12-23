# The tests of pieces 6, 7 and 8 of the SVI source port: the centering of a
# station, its carried prior, and the station and global terms with their
# slopes (src/svi_centering.jl, src/svi_station_terms.jl).
#
# THIS FILE HAS NOT RUN. It was written by reading, on 23 December 2026, before
# any environment could build the two source files. It is not in
# test/runtests.jl and goes there only after it has run. It needs
#
# - ReactiveKernels with the derivative kernels in several inputs and with
#   records in comprehensions (its branch kb-impl/ReactiveKernels-method-emission,
#   to land as 0.2.257 or later),
# - BayesianRegressionModels 0.3.146 or later, which has `carried_density` and
#   the slope of `centering_control`,
# - the two source files included by the module, which needs a kernel held by a
#   kernel and a loop over a list of parts in the front end.
#
# What is certain here and what is not. The fixtures, the references and the
# comparisons with their tolerances are the content of this file. The lines
# that build a piece and call it on a target are in the section "What is
# generated", and they follow documentation, not a run: expect to change them
# first. `filled` there is not written at all, because the text does not yet
# say how a kernel that calls a derivative by name gets it and the tables.
#
# For each piece: what is generated, what it is compared with, and on which
# fixture.
#
# | Piece | Generated | Compared with | Fixture |
# | --- | --- | --- | --- |
# | 6, centering | `station_density` of `_stations` with a model whose station density is linear in the packed point, so that its value and slopes are those of the move | BRM's native `_brm_svi_unit_centering!`, its backward pass and its adjoint terms, to 1e-12 | an authored vector with a mean per element and one shared scale, two stations |
# | 6, centering | `recentered` through a kernel of this file that holds the centering as `_stations` does; and `station_density` with a station density of 0, whose value is the log Jacobian | the move undone to 1e-12; the log Jacobian against log abs det by differences; a slope of exactly 0 in an infinite logit; the hand-written `_centering` bit for bit, inside the station term | the toy bucket: a correlated block, a block that chooses between two families, a law; logits of plus and minus infinity |
# | 7, carried prior | BRM's `carried_density` at `_carried_unit(prior, station)` with its slopes in the point and the coupled globals | BRM's native `_svi_carried_term`, equal natively; the hand-written `_carried_density` with its rule bit for bit, inside the station term | the toy bucket with a dense coupled prior and a structured uncoupled one |
# | 8, terms | `station_density` and its derivative in the point, the globals and the logits; `_station_terms`, `_station_baselines`, `_frozen_global_term` | the sum of the parts above; slopes against central differences to 1e-6 and exactly 0 in a logit that is infinite; `_station_terms` against one station at one point at a time, to rounding; the hand-written `unit_density`, `station_terms`, `baseline` and frozen `global_vg` bit for bit | the toy bucket |
#
# The comparison with the hand-written Python is against python/rkm_svi.py of
# the commit before the port deletes those lines. Export that directory
# (`git archive <commit> python | tar -x -C <dir>`) and name `<dir>/python` in
# `RKM_SVI_HAND_WRITTEN`. Without it that comparison is skipped and says so.
# test/svi_station_terms.py is its Python side.
#
# A known limit, recorded and not worked around: natively a derivative kernel
# that is called in a loop or a comprehension of a kernel allocates on every
# call, also with `prepare_nonallocating` (ReactiveKernels:method-emission,
# 23 December 01:35: 6,000 to 7,360 bytes a call on 2 by 3 by 4 points; its todo
# 2026-12-23T01-35-20-068-102l7hv). The last testset records the bytes.
module SVIStationTermsTests
using Test, Random, LinearAlgebra
using ReactiveKernelMethods, PythonCall
import ReactiveKernels
import ReactiveKernels: prepare, ad_value_and_gradient_kernel
import DifferentiationInterface: AutoEnzyme
import Enzyme
import BayesianRegressionModels as BRM
import ReactiveKernelMethods: _stations, _station_centering, _carried_unit, _frozen_global_term, _station_terms, _station_baselines,
    _station_density_slope, _global_density_slope
const RKM = ReactiveKernelMethods
const K = BRM._rk_svi_kernels()
const carried_density = K.carried_density

# ---- Fixtures ---------------------------------------------------------------

# The toy bucket: 3 globals and 2 stations with 6 coordinates and 5 cells each.
# Block 1 is correlated. Block 2 chooses, per station, between a spectral
# family with a stratum and known margins and a family with a scale per
# stratum. The law has a mean per element and one shared scale. Coordinate 6
# of a station is no cell.
const D, N, d, CELLS = 3, 2, 6, 5
const RNG = Xoshiro(7)
const MODEL = (; base=randn(RNG, 15), global_entries=[1, 8, 15], station_entries=[2:7 9:14], owners=[11, 12])
const MEMBER = Float64[e in MODEL.station_entries[:, i] for e in 1:15, i in 1:N]

ReactiveKernels.@kernel toy_values(joint) = begin
    rho = tanh(joint[15])
    sd1 = [exp(joint[1]), exp(joint[8]) + 0.5]
    L1 = [1.0 0.0; rho sqrt(1 - rho^2)]
    s2a = [0.7 + joint[1]^2, 1.3 + joint[8]^2]
    sd3 = [0.4 0.6; 1.1 1.2] .* exp(joint[15])
    mu = [joint[1], joint[8], joint[1] * joint[8]]
    sigma = 0.8 + joint[15]^2
    result = (sd1, L1, s2a, sd3, mu, sigma)     # for the Python side, which takes them in this order
end
ReactiveKernels.@kernel toy_station(joint, owner) = begin
    shared = joint[1] + joint[8] + joint[15]
    density = -sum(MEMBER[:, owner-10] .* abs2.(joint .- 0.3 .* shared)) / 2 -
        0.05 * (joint[1]^2 + joint[8]^2 + joint[15]^2)
end
ReactiveKernels.@kernel toy_global(joint) = begin
    density = -(joint[1]^2 + joint[8]^2 + joint[15]^2) / 2
end
# A station density that is 0: the term is then the log Jacobian of the move.
ReactiveKernels.@kernel no_station(joint, owner) = begin
    density = 0.0 * joint[1]
end
# `model_values` is read by name, so it is a kernel prepared with those names.
const TOY = (; model_values=prepare(toy_values; want=(; sd1=:sd1, L1=:L1, s2a=:s2a, sd3=:sd3, mu=:mu, sigma=:sigma)),
    station_logdensity=toy_station, global_logdensity=toy_global)

const FAMILIES = (
    (; spectral=false, stratum=nothing, scale=:sd1, margin_scales=nothing, known_scales=[1.0, 1.0],
       correlation=:L1, known_correlation=nothing),
    (; spectral=true, stratum=2, scale=nothing, margin_scales=(:s2a, nothing), known_scales=[1.0, 0.9],
       correlation=nothing, known_correlation=nothing),
    (; spectral=false, stratum=1, scale=:sd3, margin_scales=nothing, known_scales=[1.0, 1.0],
       correlation=nothing, known_correlation=nothing))
const BLOCKS = (
    (; positions=[1 2; 2 1], cells=[1 1; 2 2], families=(1,), choice=[1, 1], correlated=true,
       location=randn(RNG, 2, D, N), constant=randn(RNG, 2, N)),
    (; positions=[3 4; 4 5], cells=[3 3; 4 4], families=(2, 3), choice=[1, 2], correlated=false,
       location=randn(RNG, 2, D, N), constant=randn(RNG, 2, N)))
const LAWS = ((; positions=[5 3], cells=[5 5], mean=:mu, scale=:sigma, elements=[3 1]),)
const PLAN = (; families=FAMILIES, blocks=BLOCKS, laws=LAWS, scale_floor=0.01, exact_scale=1.5)

const GLOBALS = [0.3, -0.4, 0.2]
# By cell, one column per station. An infinite logit fixes a cell at a boundary.
const LOGITS = [0.4 -1.2; Inf 0.3; -0.7 2.0; 1.5 -Inf; 0.1 0.6]
const FINITE_LOGITS = [0.4 -1.2; 0.9 0.3; -0.7 2.0; 1.5 -0.2; 0.1 0.6]
const POINTS = randn(RNG, d, N)

# The logits of the previous window. The hand-written Python has them by
# position, with NaN for a coordinate that was packed then. The text has them
# by cell, with the logit of the packed centering: -Inf for 0 and +Inf for 1.
const SAVED_BY_POSITION = [0.2 NaN; -0.5 0.9; NaN 1.1; 0.8 -0.3; NaN 0.4; NaN NaN]
const SAVED_BY_CELL = let saved = fill(NaN, CELLS, N)
    for (packed, parts) in ((0, BLOCKS), (1, LAWS)), part in parts, station in 1:N, j in axes(part.positions, 1)
        logit = SAVED_BY_POSITION[part.positions[j, station], station]
        saved[part.cells[j, station], station] = isnan(logit) ? (packed == 0 ? -Inf : Inf) : logit
    end
    saved
end
spd(n) = (A = randn(RNG, n, n); A * A' + n * I)
const COUPLING = (; rows=[2 4; 5 6], columns=[1 3; 3 2], weights=randn(RNG, 2, 2, N), center=randn(RNG, 2, N))
const DENSE = (; mean=randn(RNG, d, N), precision=stack([spd(d) for _ in 1:N]),
    root=stack([Matrix(cholesky(spd(d)).L) for _ in 1:N]), log_scale=nothing, loading=nothing,
    coupling=COUPLING, logits=SAVED_BY_CELL)
const STRUCTURED = (; mean=randn(RNG, d, N), precision=nothing, root=nothing, log_scale=randn(RNG, d, N) ./ 3,
    loading=randn(RNG, d, 2, N), coupling=nothing, logits=nothing)
const FROZEN = (; mean=randn(RNG, D), scale=[1.0, 2.0, 0.5], V=randn(RNG, D, 1), lower=fill(1.3, 1, 1), logdet_cov=0.7)
const BATCH = [2, 1, 2]                       # the third slot is padding and repeats a station
const DESIGNS = randn(RNG, d, 3, length(BATCH))

# The law fixture of test/brm_svi_iteration.jl ("a law argument shared by the
# elements of a vector"): 2 globals, 2 stations with 3 coordinates. Station i
# owns the elements 3i-2:3i of the mean. Its model is linear in the packed
# point, so the term is `dot(weights, packed) + log Jacobian`.
const LAW_WEIGHTS = [1.0, -2.0, 0.5]
const LAW_MODEL = (; base=zeros(8), global_entries=[1, 2], station_entries=[3:5 6:8], owners=[1, 2])
const LAW_PLAN = (; families=(), blocks=(), scale_floor=0.0, exact_scale=0.0,
    laws=((; positions=[1 1; 2 2; 3 3], cells=[1 1; 2 2; 3 3], mean=:mu, scale=:sigma, elements=[1 4; 2 5; 3 6]),))
ReactiveKernels.@kernel law_values(joint) = begin
    mu = [joint[1], joint[2], joint[1] + joint[2], joint[1] - joint[2], 2 * joint[1], 3 * joint[2]]
    sigma = exp(joint[2])
end
ReactiveKernels.@kernel law_station(joint, owner) = begin
    density = dot(LAW_WEIGHTS, joint[3 * owner:3 * owner + 2])
end
const LAW = (; model_values=prepare(law_values; want=(; mu=:mu, sigma=:sigma)), station_logdensity=law_station,
    global_logdensity=toy_global)
const LAW_GLOBALS = [0.3, -0.4]
const LAW_POINTS = [0.2 -0.5; -0.7 0.4; 1.1 0.9]
const LAW_LOGITS = [0.4 -0.3; -1.2 0.8; 2.0 0.1]

# ---- What is generated -------------------------------------------------------
#
# The build follows the header of src/svi_station_terms.jl: a density is a
# method of `_stations` as one kernel with its calls filled in, and a derivative
# is built from that kernel. The tables are the first inputs of a density and of
# its derivatives, in the order `model`, `plan`, `prior`.

function densities(functions; model, plan, prior, globals, point, station, logits)
    bindings = (; functions..., centering_control=K.centering_control, carried_density)
    tables = (; model, plan, prior)
    station_density = compile_state_transition(_stations, :station_density,
        (; tables..., globals, point, station, logits); bindings, outputs=(:density,))
    global_density = compile_state_transition(_stations, :global_density, (; tables..., globals);
        bindings, outputs=(:density,))
    (; tables, station_density, global_density,
       station_density_slope=_station_density_slope(resolved_kernel(station_density)),
       station_point_slope=_station_density_slope(resolved_kernel(station_density); active=:point),
       global_density_slope=_global_density_slope(resolved_kernel(global_density)))
end

# A kernel of the text that calls a derivative or BRM's kernels by name
# (`_station_term`, `_station_terms`, `_station_baselines`,
# `_frozen_global_term`), with those calls filled in and, for a derivative, the
# tables given. It is returned as a compiled method, as `newton_copies` returns
# one, whose inputs are those of the kernel and whose outputs have its names.
#
# NOT WRITTEN. The text says that such a name is bound where the kernel is
# built. It does not say how: a kernel made by `@kernel` at load time has no
# place for a binding, and a derivative of a density takes the tables as
# inputs, which `station_density_slope(globals, point, station, logits)` does
# not pass. The port of piece 8 writes this, and this function then calls it.
filled(kernel; calls...) = error("the build of a kernel of the text that calls $(keys(calls)) by name is not written")

# One compiled method on the reference interpreter and in native Julia.
interpreted(s; inputs...) = run!(s; inputs...)
native(s; inputs...) = transition!(prepare_julia(s); inputs...)

# One compiled method as generated JAX. The module is kept in `dir` for the
# comparison with the hand-written Python.
python_value(x::AbstractArray) = pyimport("numpy").asarray(x)
python_value(x::NamedTuple) = pydict(Dict(String(k) => python_value(v) for (k, v) in pairs(x)))
python_value(x::Tuple) = pytuple(map(python_value, x))
python_value(x) = x
julia_value(x) = pyconvert(Any, pyimport("numpy").asarray(x))
function device(s, dir, name; inputs...)
    path = joinpath(dir, name * ".py")
    write(path, jax_source(s))
    py = Base.get_extension(RKM, :ReactiveKernelMethodsBRMPythonCallExt)._jax_runtime()
    generated = py.modules.load_module(path)
    values = map(python_value, NamedTuple(inputs))
    result = py.jax.jit(generated.transition)((values[Symbol(pyconvert(String, n))] for n in generated.INPUTS)...)
    NamedTuple{Tuple(Symbol(pyconvert(String, n)) for n in generated.OUTPUTS)}(Tuple(julia_value(r) for r in result))
end

# ---- References ---------------------------------------------------------------

central(f, x; h=1e-6) = [(f(setindex!(copy(x), x[i] + h, i)) - f(setindex!(copy(x), x[i] - h, i))) / 2h for i in eachindex(x)]

# BRM's native centering of the law fixture, as test/brm_svi_iteration.jl
# compares the hand-written `_centering` with it.
function native_law(station)
    instances = [BRM._BRMSVICenteringVector(1, 2, [1, 2, 3], collect(3station-2:3station), 1:3)]
    g, z, logit = LAW_GLOBALS, LAW_POINTS[:, station], LAW_LOGITS[:, station]
    mean = [g[1], g[2], g[1] + g[2], g[1] - g[2], 2g[1], 3g[2]]
    mean_jacobian = [1.0 0.0; 0.0 1.0; 1.0 1.0; 1.0 -1.0; 2.0 0.0; 0.0 3.0]
    frame = (; values=Any[mean, exp(g[2])], A=Matrix{Float64}[])
    c = BRM._brm_svi_control.(logit)
    y = similar(z)
    logjac, μ, ℓ = BRM._brm_svi_unit_centering!(y, z, instances, 3, c, frame, g, LAW_MODEL.base)
    gy, gc = copy(LAW_WEIGHTS), zeros(3)
    adjoint = BRM._BRMSVICenteringAdjoint(frame, instances, 3)
    BRM._brm_svi_unit_centering_backward!(gy, gc, adjoint, y, μ, ℓ, instances, c, frame)
    cot = Any[zeros(6), 0.0]
    BRM._brm_svi_adjoint_terms!(Matrix{Float64}[], cot, zeros(2), adjoint, 1.0)
    # BRM's cotangent of the scale is in the scale, and its slope in a control is in the control.
    (; value=dot(LAW_WEIGHTS, y) + logjac, point=gy, logits=gc .* c .* (1 .- c),
       globals=mean_jacobian' * cot[1] .+ [0.0, exp(g[2]) * cot[2]])
end

# ---- Piece 6: centering --------------------------------------------------------

@testset "centering against BRM's native centering" begin
    built = densities(LAW; model=LAW_MODEL, plan=LAW_PLAN, prior=nothing, globals=LAW_GLOBALS,
        point=LAW_POINTS[:, 1], station=1, logits=LAW_LOGITS[:, 1])
    mktempdir() do dir
        for station in 1:2
            expected = native_law(station)
            at = (; globals=LAW_GLOBALS, point=LAW_POINTS[:, station], station, logits=LAW_LOGITS[:, station])
            for value in (interpreted(built.station_density; at...).density, native(built.station_density; at...).density,
                          device(built.station_density, dir, "law_density"; built.tables..., at...).density)
                @test value ≈ expected.value rtol=1e-12
            end
            value, slope = built.station_density_slope(built.tables..., at...)
            @test value ≈ expected.value rtol=1e-12
            for name in (:point, :logits, :globals)
                @test slope[name] ≈ expected[name] rtol=1e-12
            end
        end
    end
end

# A kernel that holds the centering of a bucket, as `_stations` does, and gives
# the move of one station's point with its log Jacobian.
RKM.@kernel moved_station(plan) = begin
    centering = _station_centering(plan)
    move(joint, globals, point, logits, station; to_model) = begin
        frame = centering_frame(centering, globals, model_values(joint))
        controls = centering_control.(logits)
        moved, log_jacobian = recentered(centering, point, controls, frame; station, to_model)
        return moved, log_jacobian
    end
end

@testset "centering: the move, undone, and its log Jacobian" begin
    joint = copy(MODEL.base)
    joint[MODEL.global_entries] = GLOBALS
    move = compile_state_transition(moved_station, :move,
        (; plan=PLAN, joint, globals=GLOBALS, point=POINTS[:, 1], logits=LOGITS[:, 1], station=1, to_model=true);
        bindings=(; TOY.model_values, centering_control=K.centering_control), outputs=(:moved, :log_jacobian))
    # With a station density of 0 the term of a station is the log Jacobian of
    # its move to the model.
    jacobian_alone = densities((; TOY..., station_logdensity=no_station); model=MODEL, plan=PLAN, prior=nothing,
        globals=GLOBALS, point=POINTS[:, 1], station=1, logits=LOGITS[:, 1])
    mktempdir() do dir
        for station in 1:N
            at = (; point=POINTS[:, station], logits=LOGITS[:, station], station)
            there = interpreted(move; at..., to_model=true)
            back = interpreted(move; at..., point=there.moved, to_model=false)
            @test back.moved ≈ at.point atol=1e-12
            @test there.log_jacobian + back.log_jacobian ≈ 0 atol=1e-12
            @test there.moved[6] == at.point[6]                       # no cell
            J = reduce(hcat, [central(z -> interpreted(move; at..., point=z, to_model=true).moved[i], at.point) for i in 1:d])
            @test there.log_jacobian ≈ log(abs(det(J))) atol=1e-7
            for other in (native(move; at..., to_model=true), device(move, dir, "move"; plan=PLAN, joint,
                    globals=GLOBALS, at..., to_model=true))
                @test other.moved ≈ there.moved rtol=2e-11
                @test other.log_jacobian ≈ there.log_jacobian rtol=2e-11
            end
            term = (; globals=GLOBALS, at.point, station, at.logits)
            log_jacobian, slope = jacobian_alone.station_density_slope(jacobian_alone.tables..., term...)
            @test log_jacobian ≈ there.log_jacobian rtol=1e-14
            # The slope in a logit that is infinite is exactly 0: BRM writes the
            # slope of the control by its value, c (1 - c).
            @test all(iszero, slope.logits[isinf.(at.logits)])
        end
        # A cell whose logit is that of its packed centering stays where it is:
        # cell 4 of station 2, a margin of block 2, has the logit -Inf.
        @test interpreted(move; point=POINTS[:, 2], logits=LOGITS[:, 2], station=2, to_model=true).moved[5] == POINTS[5, 2]
    end
end

# ---- Piece 7: the carried prior -----------------------------------------------

ReactiveKernels.@kernel carried_at(point, coupled, prior, station) = begin
    density = carried_density(point, coupled, _carried_unit(prior, station))
end
const carried_slope = ad_value_and_gradient_kernel(carried_at, AutoEnzyme(); active=(:point, :coupled), want=:density)
const carried_point_slope = ad_value_and_gradient_kernel(carried_at, AutoEnzyme(); active=:point, want=:density)

@testset "the carried prior against BRM's native term: $name" for (name, prior) in
        (("dense, coupled", DENSE), ("structured, uncoupled", STRUCTURED))
    for station in 1:N
        point = POINTS[:, station]
        coupled = isnothing(prior.coupling) ? nothing : GLOBALS[prior.coupling.columns[:, station]]
        unit = prepare(_carried_unit; want=:unit)(prior, station)
        density, point_slope, coupled_slope = BRM._svi_carried_term(point, coupled, unit)
        @test prepare(carried_at; want=:density)(point, coupled, prior, station) == density
        # BRM supplies the slopes, so the derivative returns its numbers, not
        # those of a derivative of the quadratic form.
        if isnothing(coupled)
            value, slope = carried_point_slope(point, coupled, prior, station)
            @test value == density
            @test slope == point_slope
        else
            value, slope = carried_slope(point, coupled, prior, station)
            @test value == density
            @test slope.point == point_slope
            @test slope.coupled == coupled_slope
            @test slope.coupled ≈ central(c -> BRM._svi_carried_term(point, c, unit)[1], coupled) atol=1e-6
        end
        @test point_slope ≈ central(p -> BRM._svi_carried_term(p, coupled, unit)[1], point) atol=1e-6
    end
end

# ---- Piece 8: the station and global terms -------------------------------------

@testset "the station term: $name" for (name, plan, prior) in (("centering and a carried prior", PLAN, DENSE),
        ("centering alone", PLAN, nothing), ("a carried prior alone", nothing, DENSE),
        ("a structured carried prior alone", nothing, STRUCTURED))
    logits = isnothing(plan) ? zeros(0, N) : LOGITS
    built = densities(TOY; model=MODEL, plan, prior, globals=GLOBALS, point=POINTS[:, 1], station=1, logits=logits[:, 1])
    f(g, z, station, l) = first(built.station_density_slope(built.tables..., g, z, station, l))
    mktempdir() do dir
        for station in 1:N
            at = (; globals=GLOBALS, point=POINTS[:, station], station, logits=logits[:, station])
            value, slope = built.station_density_slope(built.tables..., at...)
            # Across targets the comparison is to rounding (design/svi-source.md, section 6).
            @test interpreted(built.station_density; at...).density ≈ value rtol=2e-11
            @test native(built.station_density; at...).density ≈ value rtol=2e-11
            @test device(built.station_density, dir, "density"; built.tables..., at...).density ≈ value rtol=2e-11
            @test slope.point ≈ central(z -> f(GLOBALS, z, station, at.logits), at.point) atol=1e-6
            @test slope.globals ≈ central(g -> f(g, at.point, station, at.logits), GLOBALS) atol=1e-6
            finite = isfinite.(at.logits)
            @test all(iszero, slope.logits[.!finite])
            @test slope.logits[finite] ≈ central(l -> f(GLOBALS, at.point, station, setindex!(copy(at.logits), l, finite)),
                at.logits[finite]) atol=1e-6
            # The slope in the point alone is the same sweep with one active input.
            point_value, point_slope = built.station_point_slope(built.tables..., at...)
            @test point_value == value
            @test point_slope ≈ slope.point rtol=1e-12
        end
    end
end

@testset "the terms of a batch" begin
    built = densities(TOY; model=MODEL, plan=PLAN, prior=DENSE, globals=GLOBALS, point=POINTS[:, 1], station=1,
        logits=FINITE_LOGITS[:, 1])
    logits = FINITE_LOGITS[:, BATCH]
    terms = filled(_station_terms; built.tables, built.station_density_slope)
    baselines = filled(_station_baselines; built.tables, built.station_point_slope, K.coupling_baseline)
    means = DENSE.mean[:, BATCH]
    for run in (interpreted, native)
        all_terms = run(terms; globals=GLOBALS, points=DESIGNS, batch=BATCH, logits)
        @test size(all_terms.values) == (3, 3)
        @test size(all_terms.point_slopes) == (d, 3, 3)
        @test size(all_terms.global_slopes) == (D, 3, 3)
        @test size(all_terms.logit_slopes) == (CELLS, 3, 3)
        # A slot holds the terms of its station at its own design points. The
        # padding slot repeats station 2 and gets its terms like any other.
        for k in eachindex(BATCH), j in axes(DESIGNS, 2)
            value, slope = built.station_density_slope(built.tables..., GLOBALS, DESIGNS[:, j, k], BATCH[k], logits[:, k])
            @test all_terms.values[j, k] ≈ value rtol=2e-11
            @test all_terms.point_slopes[:, j, k] ≈ slope.point rtol=2e-11
            @test all_terms.global_slopes[:, j, k] ≈ slope.globals rtol=2e-11
            @test all_terms.logit_slopes[:, j, k] ≈ slope.logits rtol=2e-11
        end
        at_means = run(baselines; globals=GLOBALS, means, batch=BATCH, logits).baselines
        for k in eachindex(BATCH)
            slope = last(built.station_point_slope(built.tables..., GLOBALS, means[:, k], BATCH[k], logits[:, k]))
            @test at_means[:, k] ≈ slope rtol=2e-11
        end
        # A term that is not finite counts as zero.
        @test all(iszero, run(baselines; globals=GLOBALS, means=fill(Inf, d, 3), batch=BATCH, logits).baselines)
    end
end

@testset "the global term" begin
    built = densities(TOY; model=MODEL, plan=PLAN, prior=nothing, globals=GLOBALS, point=POINTS[:, 1], station=1,
        logits=LOGITS[:, 1])
    value, slope = built.global_density_slope(built.tables..., GLOBALS)
    @test value ≈ -sum(abs2, GLOBALS) / 2 rtol=1e-14
    @test slope ≈ -GLOBALS rtol=1e-14
    frozen = filled(_frozen_global_term; K.factor_precision, K.streaming_global)
    deviation = GLOBALS .- FROZEN.mean
    pull = BRM._svi_factor_precision(FROZEN.scale, FROZEN.V, FROZEN.lower, deviation)
    expected_value, expected_slope = BRM._svi_streaming_global(deviation, pull, FROZEN.logdet_cov)
    for run in (interpreted, native)
        term = run(frozen; globals=GLOBALS, frozen=FROZEN)
        @test term.value ≈ expected_value rtol=2e-11
        @test term.slope ≈ expected_slope rtol=2e-11
    end
    @test expected_slope ≈ central(g -> interpreted(frozen; globals=g, frozen=FROZEN).value, GLOBALS) atol=1e-6
end

# ---- Against the hand-written Python --------------------------------------------
#
# The generated JAX of each piece against the lines of python/rkm_svi.py that
# the piece replaces, on the toy bucket, bit for bit. A comparison that is not
# equal to the last bit is explained on the port's todo before its tolerance
# here is raised. The Python reads the station first, indices from 0, one list
# of instances and the saved logits by position.

to_python(::Nothing) = "None"
to_python(x::Bool) = x ? "True" : "False"
to_python(x::Integer) = string(x)
to_python(x::AbstractFloat) = isnan(x) ? "float('nan')" : isinf(x) ? (x > 0 ? "float('inf')" : "float('-inf')") : repr(Float64(x))
to_python(x::Union{Symbol,AbstractString}) = repr(String(x))
to_python(x::Union{Tuple,AbstractVector}) = "[" * join(map(to_python, x), ", ") * "]"
to_python(x::AbstractArray) = "[" * join((to_python(collect(s)) for s in eachslice(x; dims=1)), ", ") * "]"
to_python(x::NamedTuple) = "{" * join(("$(repr(String(k))): $(to_python(v))" for (k, v) in pairs(x)), ", ") * "}"
first_station(x::AbstractMatrix) = permutedims(x)
first_station(x::AbstractArray{<:Any,3}) = permutedims(x, (3, 1, 2))
from_zero(x) = first_station(x) .- 1

function python_layout()
    names = [:sd1, :L1, :s2a, :sd3, :mu, :sigma]
    port(name) = isnothing(name) ? nothing : findfirst(==(name), names) - 1
    spec = (; paths=[[n] for n in names],
        families=[(; stratum=isnothing(f.stratum) ? nothing : f.stratum - 1, scale=port(f.scale),
                     scales=isnothing(f.margin_scales) ? nothing : [port(k) for k in f.margin_scales],
                     spectral=f.spectral, L=port(f.correlation),
                     known=isnothing(f.margin_scales) ? nothing : f.known_scales, cor=f.known_correlation)
                  for f in FAMILIES],
        instances=[
            [(; families=collect(b.families .- 1), positions=from_zero(b.positions), cells=from_zero(b.cells),
                constant=first_station(b.constant), location=first_station(b.location), family_index=b.choice .- 1)
             for b in BLOCKS]...,
            [(; mean=port(l.mean), scale=port(l.scale), positions=from_zero(l.positions), cells=from_zero(l.cells),
                elements=from_zero(l.elements)) for l in LAWS]...],
        scale_floor=PLAN.scale_floor, exact_scale=PLAN.exact_scale)
    prior(p, controls) = (; mean=first_station(p.mean),
        (isnothing(p.precision) ? (; log_scale=first_station(p.log_scale), loading=first_station(p.loading)) :
         (; precision=first_station(p.precision), root=first_station(p.root)))...,
        coupling=isnothing(p.coupling) ? nothing : (; rows=from_zero(p.coupling.rows), columns=from_zero(p.coupling.columns),
            weights=first_station(p.coupling.weights), center=first_station(p.coupling.center)),
        controls=isnothing(controls) ? nothing : first_station(controls))
    (; base=MODEL.base, gx=MODEL.global_entries .- 1, ux=from_zero(MODEL.station_entries), owners=MODEL.owners,
       g=GLOBALS, spec, dense=prior(DENSE, SAVED_BY_POSITION), structured=prior(STRUCTURED, nothing),
       frozen=(; mean=FROZEN.mean, s=FROZEN.scale, V=FROZEN.V, lower=FROZEN.lower, logdet_cov=FROZEN.logdet_cov),
       # The hand-written terms of a batch take the slot last, as the text does.
       batch=BATCH, designs=DESIGNS, means=DENSE.mean[:, BATCH], batch_logits=FINITE_LOGITS[:, BATCH])
end

@testset "generated JAX against the hand-written Python" begin
    hand_written = get(ENV, "RKM_SVI_HAND_WRITTEN", "")
    if isempty(hand_written)
        @info "RKM_SVI_HAND_WRITTEN is not set: the comparison with the hand-written Python is skipped"
        @test_skip false
    else
        mktempdir() do dir
            term_cases(plan, prior, name) = map(1:N) do station
                logits = isnothing(plan) ? zeros(0, N) : LOGITS
                built = densities(TOY; model=MODEL, plan, prior, globals=GLOBALS, point=POINTS[:, station], station,
                    logits=logits[:, station])
                at = (; globals=GLOBALS, point=POINTS[:, station], station, logits=logits[:, station])
                term = device(filled(RKM._station_term; built.tables, built.station_density_slope), dir, name; at...)
                (; unit=station - 1, z=at.point, logits=at.logits, term.value, point_slope=term.slope.point,
                   global_slope=term.slope.globals, logit_slope=term.slope.logits)
            end
            built = densities(TOY; model=MODEL, plan=PLAN, prior=DENSE, globals=GLOBALS, point=POINTS[:, 1], station=1,
                logits=FINITE_LOGITS[:, 1])
            logits = FINITE_LOGITS[:, BATCH]
            batch_terms = device(filled(_station_terms; built.tables, built.station_density_slope), dir, "station_terms";
                globals=GLOBALS, points=DESIGNS, batch=BATCH, logits)
            baselines = device(filled(_station_baselines; built.tables, built.station_point_slope, K.coupling_baseline), dir,
                "baselines"; globals=GLOBALS, means=DENSE.mean[:, BATCH], batch=BATCH, logits).baselines
            frozen = device(filled(_frozen_global_term; K.factor_precision, K.streaming_global), dir, "frozen";
                globals=GLOBALS, frozen=FROZEN)
            toy = (; python_layout()...,
                terms_centered_carried=term_cases(PLAN, DENSE, "term_centered_carried"),
                terms_centered=term_cases(PLAN, nothing, "term_centered"),
                terms_carried=term_cases(nothing, DENSE, "term_carried"),
                batch_values=batch_terms.values, batch_point_slopes=batch_terms.point_slopes,
                batch_global_slopes=batch_terms.global_slopes, batch_logit_slopes=batch_terms.logit_slopes,
                baselines, frozen_value=frozen.value, frozen_slope=frozen.slope)
            open(joinpath(dir, "toy.py"), "w") do io
                foreach(((name, value),) -> println(io, name, " = ", to_python(value)), pairs(toy))
            end
            # The toy model and BRM's kernels as the generated terms call them, so
            # that both sides run the same code for what neither of them is.
            write(joinpath(dir, "toy_model.py"), RKM.jax_kernels((;
                constrain=RKM.PureKernel(toy_values; have=(:joint,), want=:result, types=(; joint=Vector{Float64})),
                unit_log_density=RKM.PureKernel(toy_station; have=(:joint, :owner), want=:density,
                    types=(; joint=Vector{Float64}, owner=Int)))))
            write(joinpath(dir, "helpers.py"), RKM._svi_auxiliary_source(K; streaming=true))
            python = get(ENV, "RK_JAX_PYTHON", "python3")
            @test success(run(ignorestatus(`$python -I $(joinpath(@__DIR__, "svi_station_terms.py")) $hand_written $dir`)))
        end
    end
end

# ---- A known limit: native allocations ------------------------------------------

@testset "native allocations of the terms of a batch (a known limit)" begin
    built = densities(TOY; model=MODEL, plan=PLAN, prior=DENSE, globals=GLOBALS, point=POINTS[:, 1], station=1,
        logits=FINITE_LOGITS[:, 1])
    terms = filled(_station_terms; built.tables, built.station_density_slope)
    inputs = (; globals=GLOBALS, points=DESIGNS, batch=BATCH, logits=FINITE_LOGITS[:, BATCH])
    want = (:values, :point_slopes, :global_slopes, :logit_slopes)
    prepared = prepare_julia(terms)
    kept = ReactiveKernels.prepare_nonallocating(resolved_kernel(terms); want)
    for (name, call) in (("prepare_julia", () -> transition!(prepared; inputs...)),
                         ("prepare_nonallocating of the method as one kernel", () -> kept(values(inputs)...)))
        call()
        bytes = @allocated call()
        @info "station terms of 3 slots at 3 design points, warm" preparation=name bytes
        # Nine derivative calls. ReactiveKernels has no derivative call in a
        # loop of a kernel that allocates nothing yet.
        @test_broken bytes == 0
    end
end
end
