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
# that build a piece and call it on a target are in the sections "The model"
# and "What is generated". They follow documentation and the existing tests,
# not a run: expect to change them first.
#
# The model supplies value and gradient, and the text writes the chain rule
# around it (design/svi-source.md, point 3). So every test of a term also
# tests that chain rule: the slope in the globals that goes through the
# model's values is the whole slope in the globals of the first test.
#
# For each piece: what is generated, what it is compared with, and on which
# fixture.
#
# | Piece | Generated | Compared with | Fixture |
# | --- | --- | --- | --- |
# | 6, centering | the term of a station (`station_point_terms` of `_stations` at one point) with a model whose station density is linear in the packed point, so that its value and slopes are those of the move | BRM's native `_brm_svi_unit_centering!`, its backward pass and its adjoint terms, to 1e-12 | an authored vector with a mean per element and one shared scale, two stations |
# | 6, centering | `recentered` through a kernel of this file that holds the centering as `_stations` does; and the term with a station density of 0, whose value is the log Jacobian | the move undone to 1e-12; the log Jacobian against log abs det by differences; a slope of exactly 0 in an infinite logit | the toy bucket: a correlated block, a block that chooses between two families, a law; logits of plus and minus infinity |
# | 7, carried prior | the term of a station without centering and with a station density of 0, which is its carried prior at `carried_unit` of `_stations`, with its slopes in the point and the globals | BRM's native `_svi_carried_term`, to 1e-14 | the toy bucket with a dense coupled prior and a structured uncoupled one |
# | 8, terms | `station_point_terms`, `station_baseline`, `global_term` and `frozen_global_term` of `_stations` | slopes against central differences to 1e-6 and exactly 0 in a logit that is infinite; the terms at the design points against one point at a time; the baseline against the slope in the point; BRM's native frozen term; the three targets against each other to 2e-11 | the toy bucket |
# | 6, 7, 8 | the same methods as generated JAX, with the host's part bound | the hand-written `unit_density` with its three slopes, alone and mapped over the design points of a station, `baseline` and the frozen `global_vg` of python/rkm_svi.py | the toy bucket in the layout the Python reads |
#
# The comparison with the hand-written Python is against python/rkm_svi.py of
# the commit before the port deletes those lines. Export that directory
# (`git archive <commit> python | tar -x -C <dir>`) and name `<dir>/python` in
# `RKM_SVI_HAND_WRITTEN`. Without it that comparison is skipped and says so.
# test/svi_station_terms.py is its Python side, and it holds the host's part
# of every run on JAX.
#
# That comparison is bit for bit for the frozen global term, and to rounding
# (1e-12) for the terms of a station. The reason: the hand-written Python
# differentiates through the model, and the text asks the model for its slope
# and adds the same contributions in another order (the log Jacobians and the
# carried prior before the model's density, and the slope through the model's
# values last).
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
import ReactiveKernels: prepare, ad_value_and_gradient_kernel, ad_value_and_pullback_kernel
import DifferentiationInterface: AutoEnzyme
import Enzyme
import BayesianRegressionModels as BRM
import ReactiveKernelMethods: BlackBoxKernel, NativeBinding, _stations, _station_centering, _station_pull_slope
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
    result = (sd1, L1, s2a, sd3, mu, sigma)     # the values in the order of their names, for a generated module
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
const DESIGNS = randn(RNG, d, 3, N)           # three design points of each station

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
    result = (mu, sigma)
end
ReactiveKernels.@kernel law_station(joint, owner) = begin
    density = dot(LAW_WEIGHTS, joint[3 * owner:3 * owner + 2])
end
ReactiveKernels.@kernel law_global(joint) = begin
    density = -(joint[1]^2 + joint[2]^2) / 2
end
const LAW_GLOBALS = [0.3, -0.4]
const LAW_POINTS = [0.2 -0.5; -0.7 0.4; 1.1 0.9]
const LAW_LOGITS = [0.4 -0.3; -1.2 0.8; 2.0 0.1]

# ---- The model ------------------------------------------------------------------
#
# The model supplies value and gradient under four names (design/svi-source.md,
# point 3). Here they are open calls with one implementation per target, as the
# target of HMC is one (test/warmuphmc_targets.jl).
#
# - Natively they are derivative kernels of the model's kernels, which is what
#   they become when a model is kernels.
# - In JAX the consumer binds them, `module.bind(name=...)`. They are `host`
#   of test/svi_station_terms.py: `jax.value_and_grad` of the model's densities
#   and `jax.vjp` of its values. `source` is the model as the module that
#   `host` reads.
#
# `model_values` gives a record and `model_values_slope` takes one: a named
# tuple natively and, in a generated module, a tuple in the order of `names`.
function hosted(label, values, station, global_density; names)
    value_and_slope(kernel) = ad_value_and_gradient_kernel(kernel, AutoEnzyme(); active=:joint, want=:density)
    read_values = prepare(values; want=NamedTuple{names}(names))
    pull_values = ad_value_and_pullback_kernel(values, AutoEnzyme(); active=:joint, want=names)
    open_call(name, f) = BlackBoxKernel(name; native=NativeBinding(f))
    V = Vector{Float64}
    (; label, names, values=read_values,
       bindings=(;
           station_logdensity_slope=open_call(:station_logdensity_slope, value_and_slope(station)),
           global_logdensity_slope=open_call(:global_logdensity_slope, value_and_slope(global_density)),
           model_values=open_call(:model_values, read_values),
           model_values_slope=open_call(:model_values_slope,
               (joint, weights) -> last(pull_values(joint, Tuple(weights[name] for name in names))))),
       source=RKM.jax_kernels((;
           constrain=RKM.PureKernel(values; have=(:joint,), want=:result, types=(; joint=V)),
           unit_log_density=RKM.PureKernel(station; have=(:joint, :owner), want=:density, types=(; joint=V, owner=Int)),
           global_log_density=RKM.PureKernel(global_density; have=(:joint,), want=:density, types=(; joint=V)))))
end
const VALUE_NAMES = (:sd1, :L1, :s2a, :sd3, :mu, :sigma)
const TOY = hosted("toy", toy_values, toy_station, toy_global; names=VALUE_NAMES)
const FLAT = hosted("flat", toy_values, no_station, toy_global; names=VALUE_NAMES)
const LAW = hosted("law", law_values, law_station, law_global; names=(:mu, :sigma))
const STATION_CALLS = (:station_logdensity_slope, :model_values, :model_values_slope)

# ---- What is generated -------------------------------------------------------
#
# What these lines assume, beyond the calls that the existing tests make:
#
# - a method of `_stations` that changes nothing builds with
#   `compile_state_transition`, with the tables `model`, `plan` and `prior`
#   as its first inputs and its named results as outputs;
# - `station_pull` as one kernel is `resolved_kernel` of its build, and its
#   derivative is bound under the name `station_pull_slope`;
# - the tables are data of a generated module (`jax_source(s; data)`).

const BRM_KERNELS = (; centering_control=K.centering_control, carried_density,
    coupling_baseline=K.coupling_baseline, factor_precision=K.factor_precision, streaming_global=K.streaming_global)
const TABLES = (:model, :plan, :prior)

joint_at(model, globals) = setindex!(copy(model.base), globals, model.global_entries)

# The methods of `_stations` for one bucket: the terms of one station at its
# design points, its baseline, and the two global terms. `points` holds design
# points by column, and a build is for that number of them. A bucket without
# centering has no values, so its derivative leaves `:values` out.
function terms(host; model, plan, prior, globals, points, station, logits)
    tables = (; model, plan, prior)
    point = points[:, 1]
    values = isnothing(plan) ? nothing : host.values(joint_at(model, globals))
    pull = compile_state_transition(_stations, :station_pull,
        (; tables..., globals, point, station, logits, values, direction=zero(model.base));
        bindings=(; BRM_KERNELS.centering_control, carried_density), outputs=(:pulled,))
    active = isnothing(plan) ? (:point, :globals, :logits) : (:point, :globals, :logits, :values)
    bindings = (; host.bindings..., BRM_KERNELS...,
        station_pull_slope=_station_pull_slope(resolved_kernel(pull); active))
    build(method, inputs, outputs) =
        compile_state_transition(_stations, method, (; tables..., inputs...); bindings, outputs)
    (; host, tables,
       station_point_terms=build(:station_point_terms, (; globals, points, station, logits),
           (:values, :point_slopes, :global_slopes, :logit_slopes)),
       station_baseline=build(:station_baseline, (; globals, point, station, logits), (:baseline,)),
       global_term=build(:global_term, (; globals), (:value, :slope)),
       frozen_global_term=build(:frozen_global_term, (; globals, frozen=FROZEN), (:value, :slope)))
end

# One compiled method on the reference interpreter and in native Julia. An
# input that is not given keeps the value the method was built with.
interpreted(s; inputs...) = run!(s; inputs...)
const PREPARED = IdDict{Any,Any}()      # one native preparation per compiled method
native(s; inputs...) = transition!(get!(() -> prepare_julia(s), PREPARED, s); inputs...)

# One compiled method as generated JAX. `data` are its tables. `calls` names
# what it calls of the model of `host`: the host's part, bound as a consumer
# binds a target.
python_value(x::AbstractArray) = pyimport("numpy").asarray(x)
python_value(x::NamedTuple) = pydict(Dict(String(k) => python_value(v) for (k, v) in pairs(x)))
python_value(x::Tuple) = pytuple(map(python_value, x))
python_value(x::Symbol) = String(x)
python_value(x) = x
julia_value(x) = pyconvert(Any, pyimport("numpy").asarray(x))
const RUNNERS = IdDict{Any,Any}()       # one loaded and compiled module per compiled method
function device(s, dir, name; data, host=nothing, calls=(), inputs...)
    runner = get!(RUNNERS, s) do
        py = Base.get_extension(RKM, :ReactiveKernelMethodsBRMPythonCallExt)._jax_runtime()
        side = py.modules.load_module(joinpath(@__DIR__, "svi_station_terms.py"))
        path = joinpath(dir, string(name, "_", length(RUNNERS), ".py"))
        write(path, jax_source(s; data=keys(data)))
        generated = py.modules.load_module(path)
        if !isempty(calls)
            model_path = joinpath(dir, host.label * "_model.py")
            write(model_path, host.source)
            supplied = side.host(py.modules.load_module(model_path))
            generated = generated.bind(; (call => supplied[String(call)] for call in calls)...)
        end
        (; outputs=Tuple(Symbol(pyconvert(String, n)) for n in generated.OUTPUTS),
           call=side.runner(generated, python_value(data)))
    end
    result = runner.call(python_value(NamedTuple(inputs)))
    NamedTuple{runner.outputs}(Tuple(julia_value(r) for r in result))
end
# The methods of one bucket on JAX, as a function with the shape of `interpreted`.
on_device(built, dir, name; calls=STATION_CALLS) =
    (s; inputs...) -> device(s, dir, name; data=built.tables, built.host, calls, inputs...)

# The term of one station at one point on a target, read from the terms at
# its design points. `built` is a build for one design point.
function term_at(run, built; globals, point, station, logits)
    at = run(built.station_point_terms; globals, points=reshape(point, :, 1), station, logits)
    (; value=only(at.values), point=at.point_slopes[:, 1], globals=at.global_slopes[:, 1],
       logits=at.logit_slopes[:, 1])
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
    # The model's density is linear in the packed point, so the model's slope
    # is the weights, and the slope of the term in the globals comes through
    # the model's values alone.
    built = terms(LAW; model=LAW_MODEL, plan=LAW_PLAN, prior=nothing, globals=LAW_GLOBALS,
        points=LAW_POINTS[:, 1:1], station=1, logits=LAW_LOGITS[:, 1])
    mktempdir() do dir
        for station in 1:2, run in (interpreted, native, on_device(built, dir, "law_term"))
            expected = native_law(station)
            term = term_at(run, built; globals=LAW_GLOBALS, point=LAW_POINTS[:, station], station,
                logits=LAW_LOGITS[:, station])
            for name in (:value, :point, :logits, :globals)
                @test term[name] ≈ expected[name] rtol=1e-12
            end
        end
    end
end

# A kernel that holds the centering of a bucket, as `_stations` does, and gives
# the move of one station's point with its log Jacobian.
RKM.@kernel moved_station(plan) = begin
    centering = _station_centering(plan)
    move(globals, values, point, logits, station; to_model) = begin
        frame = centering_frame(centering, globals, values)
        controls = centering_control.(logits)
        moved, log_jacobian = recentered(centering, point, controls, frame; station, to_model)
        return (; moved, log_jacobian)
    end
end

@testset "centering: the move, undone, and its log Jacobian" begin
    values = TOY.values(joint_at(MODEL, GLOBALS))
    move = compile_state_transition(moved_station, :move,
        (; plan=PLAN, globals=GLOBALS, values, point=POINTS[:, 1], logits=LOGITS[:, 1], station=1, to_model=true);
        bindings=(; centering_control=K.centering_control), outputs=(:moved, :log_jacobian))
    # With a station density of 0 the term of a station is the log Jacobian of
    # its move to the model.
    jacobian_alone = terms(FLAT; model=MODEL, plan=PLAN, prior=nothing, globals=GLOBALS, points=POINTS[:, 1:1],
        station=1, logits=LOGITS[:, 1])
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
            for other in (native(move; at..., to_model=true),
                          device(move, dir, "move"; data=(; plan=PLAN), globals=GLOBALS, values, at..., to_model=true))
                @test other.moved ≈ there.moved rtol=2e-11
                @test other.log_jacobian ≈ there.log_jacobian rtol=2e-11
            end
            term = term_at(interpreted, jacobian_alone; globals=GLOBALS, at...)
            @test term.value ≈ there.log_jacobian rtol=1e-14
            # The slope in a logit that is infinite is exactly 0: BRM writes the
            # slope of the control by its value, c (1 - c).
            @test all(iszero, term.logits[isinf.(at.logits)])
        end
        # A cell whose logit is that of its packed centering stays where it is:
        # cell 4 of station 2, a margin of block 2, has the logit -Inf.
        @test interpreted(move; point=POINTS[:, 2], logits=LOGITS[:, 2], station=2, to_model=true).moved[5] == POINTS[5, 2]
    end
end

# ---- Piece 7: the carried prior -----------------------------------------------

# The arrays of one station's carried prior, as BRM's native term takes them.
function carried_unit(prior, station)
    dense = isnothing(prior.log_scale)
    c = prior.coupling
    (; mean=prior.mean[:, station],
       coupling=isnothing(c) ? nothing : (; rows=c.rows[:, station], weights=c.weights[:, :, station], center=c.center[:, station]),
       precision=dense ? prior.precision[:, :, station] : nothing, root=dense ? prior.root[:, :, station] : nothing,
       log_scale=dense ? nothing : prior.log_scale[:, station], loading=dense ? nothing : prior.loading[:, :, station])
end

@testset "the carried prior against BRM's native term: $name" for (name, prior) in
        (("dense, coupled", (; DENSE..., logits=nothing)), ("structured, uncoupled", STRUCTURED))
    # Without centering and with a station density of 0 the term of a station
    # is its carried prior at its point, and the model's slope is 0. BRM
    # supplies the slopes of the carried prior, so the term has BRM's numbers.
    built = terms(FLAT; model=MODEL, plan=nothing, prior, globals=GLOBALS, points=POINTS[:, 1:1], station=1,
        logits=zeros(0))
    for station in 1:N, run in (interpreted, native)
        point = POINTS[:, station]
        coupled = isnothing(prior.coupling) ? nothing : GLOBALS[prior.coupling.columns[:, station]]
        unit = carried_unit(prior, station)
        density, point_slope, coupled_slope = BRM._svi_carried_term(point, coupled, unit)
        term = term_at(run, built; globals=GLOBALS, point, station, logits=zeros(0))
        @test term.value ≈ density rtol=1e-14
        @test term.point ≈ point_slope rtol=1e-14
        expected = zeros(D)
        isnothing(coupled) || (expected[prior.coupling.columns[:, station]] .+= coupled_slope)
        @test term.globals ≈ expected rtol=1e-14
        @test point_slope ≈ central(p -> BRM._svi_carried_term(p, coupled, unit)[1], point) atol=1e-6
        isnothing(coupled) ||
            @test coupled_slope ≈ central(c -> BRM._svi_carried_term(point, c, unit)[1], coupled) atol=1e-6
    end
end

# ---- Piece 8: the station and global terms -------------------------------------

@testset "the station term: $name" for (name, plan, prior) in (("centering and a carried prior", PLAN, DENSE),
        ("centering alone", PLAN, nothing), ("a carried prior alone", nothing, DENSE),
        ("a structured carried prior alone", nothing, STRUCTURED))
    logits = isnothing(plan) ? zeros(0, N) : LOGITS
    built = terms(TOY; model=MODEL, plan, prior, globals=GLOBALS, points=POINTS[:, 1:1], station=1, logits=logits[:, 1])
    value(g, z, station, l) = term_at(interpreted, built; globals=g, point=z, station, logits=l).value
    mktempdir() do dir
        for station in 1:N
            at = (; globals=GLOBALS, point=POINTS[:, station], station, logits=logits[:, station])
            term = term_at(interpreted, built; at...)
            # Across targets the comparison is to rounding (design/svi-source.md, section 6).
            for other in (term_at(native, built; at...), term_at(on_device(built, dir, "term"), built; at...))
                for part in (:value, :point, :globals, :logits)
                    @test other[part] ≈ term[part] rtol=2e-11
                end
            end
            @test term.point ≈ central(z -> value(GLOBALS, z, station, at.logits), at.point) atol=1e-6
            # The slope in the globals has three parts: the globals in the joint
            # point, the globals that centering and the carried prior read, and
            # the model's values, which the model pulls back.
            @test term.globals ≈ central(g -> value(g, at.point, station, at.logits), GLOBALS) atol=1e-6
            finite = isfinite.(at.logits)
            @test all(iszero, term.logits[.!finite])
            @test term.logits[finite] ≈ central(l -> value(GLOBALS, at.point, station, setindex!(copy(at.logits), l, finite)),
                at.logits[finite]) atol=1e-6
        end
    end
end

@testset "one station at its design points, and its baseline" begin
    exemplar = (; model=MODEL, plan=PLAN, prior=DENSE, globals=GLOBALS, station=1, logits=FINITE_LOGITS[:, 1])
    built = terms(TOY; exemplar..., points=DESIGNS[:, :, 1])
    single = terms(TOY; exemplar..., points=DESIGNS[:, 1:1, 1])
    for run in (interpreted, native), station in 1:N
        logits = FINITE_LOGITS[:, station]
        all_terms = run(built.station_point_terms; globals=GLOBALS, points=DESIGNS[:, :, station], station, logits)
        @test size(all_terms.values) == (3,)
        @test size(all_terms.point_slopes) == (d, 3)
        @test size(all_terms.global_slopes) == (D, 3)
        @test size(all_terms.logit_slopes) == (CELLS, 3)
        # The map over the design points changes no number of one point.
        for j in axes(DESIGNS, 2)
            term = term_at(run, single; globals=GLOBALS, point=DESIGNS[:, j, station], station, logits)
            @test all_terms.values[j] ≈ term.value rtol=2e-11
            @test all_terms.point_slopes[:, j] ≈ term.point rtol=2e-11
            @test all_terms.global_slopes[:, j] ≈ term.globals rtol=2e-11
            @test all_terms.logit_slopes[:, j] ≈ term.logits rtol=2e-11
        end
        # The baseline is the slope of the term in the point, at the station's mean.
        mean = DENSE.mean[:, station]
        baseline = run(built.station_baseline; globals=GLOBALS, point=mean, station, logits).baseline
        @test baseline ≈ term_at(run, single; globals=GLOBALS, point=mean, station, logits).point rtol=2e-11
        # A term that is not finite counts as zero.
        @test all(iszero, run(built.station_baseline; globals=GLOBALS, point=fill(Inf, d), station, logits).baseline)
    end
end

@testset "the global terms" begin
    built = terms(TOY; model=MODEL, plan=PLAN, prior=nothing, globals=GLOBALS, points=POINTS[:, 1:1], station=1,
        logits=LOGITS[:, 1])
    deviation = GLOBALS .- FROZEN.mean
    pull = BRM._svi_factor_precision(FROZEN.scale, FROZEN.V, FROZEN.lower, deviation)
    frozen_value, frozen_slope = BRM._svi_streaming_global(deviation, pull, FROZEN.logdet_cov)
    mktempdir() do dir
        for run in (interpreted, native, on_device(built, dir, "global"; calls=(:global_logdensity_slope,)))
            # The toy model's density of the globals is -|g|^2 / 2.
            term = run(built.global_term; globals=GLOBALS)
            @test term.value ≈ -sum(abs2, GLOBALS) / 2 rtol=1e-14
            @test term.slope ≈ -GLOBALS rtol=1e-14
        end
        for run in (interpreted, native, on_device(built, dir, "frozen"; calls=()))
            term = run(built.frozen_global_term; globals=GLOBALS, frozen=FROZEN)
            @test term.value ≈ frozen_value rtol=2e-11
            @test term.slope ≈ frozen_slope rtol=2e-11
        end
    end
    @test frozen_slope ≈ central(g -> interpreted(built.frozen_global_term; globals=g, frozen=FROZEN).value, GLOBALS) atol=1e-6
end

# ---- Against the hand-written Python --------------------------------------------
#
# The generated JAX of each piece, with the host's part bound, against the
# lines of python/rkm_svi.py that the piece replaces, on the toy bucket. The
# top of this file says which comparison is bit for bit and which is to
# rounding, and why. The Python reads the station first, indices from 0, one
# list of instances and the saved logits by position.

to_python(::Nothing) = "None"
to_python(x::Bool) = x ? "True" : "False"
to_python(x::Integer) = string(x)
to_python(x::AbstractFloat) = isnan(x) ? "float('nan')" : isinf(x) ? (x > 0 ? "float('inf')" : "float('-inf')") : repr(Float64(x))
to_python(x::Union{Symbol,AbstractString}) = repr(String(x))
to_python(x::Tuple) = "[" * join(map(to_python, x), ", ") * "]"
to_python(x::AbstractVector) = "[" * join(map(to_python, x), ", ") * "]"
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
       designs=first_station(DESIGNS),
       # The hand-written baseline takes the slot last, as the text does.
       means=DENSE.mean, finite_logits=FINITE_LOGITS)
end

@testset "generated JAX against the hand-written Python" begin
    hand_written = get(ENV, "RKM_SVI_HAND_WRITTEN", "")
    if isempty(hand_written)
        @info "RKM_SVI_HAND_WRITTEN is not set: the comparison with the hand-written Python is skipped"
        @test_skip false
    else
        mktempdir() do dir
            # The term of each station at its point, on JAX.
            term_cases(plan, prior, name) = map(1:N) do station
                logits = isnothing(plan) ? zeros(0, N) : LOGITS
                built = terms(TOY; model=MODEL, plan, prior, globals=GLOBALS, points=POINTS[:, 1:1], station,
                    logits=logits[:, station])
                term = term_at(on_device(built, dir, name), built; globals=GLOBALS, point=POINTS[:, station], station,
                    logits=logits[:, station])
                (; unit=station - 1, z=POINTS[:, station], logits=logits[:, station], term.value, point_slope=term.point,
                   global_slope=term.globals, logit_slope=term.logits)
            end
            # Each station at its design points, its baseline at its mean, and the frozen global term.
            built = terms(TOY; model=MODEL, plan=PLAN, prior=DENSE, globals=GLOBALS, points=DESIGNS[:, :, 1], station=1,
                logits=FINITE_LOGITS[:, 1])
            on_jax = on_device(built, dir, "station_point_terms")
            at_designs = map(1:N) do station
                on_jax(built.station_point_terms; globals=GLOBALS, points=DESIGNS[:, :, station], station,
                    logits=FINITE_LOGITS[:, station])
            end
            baselines = stack(on_jax(built.station_baseline; globals=GLOBALS, point=DENSE.mean[:, station], station,
                logits=FINITE_LOGITS[:, station]).baseline for station in 1:N)
            frozen = on_device(built, dir, "frozen"; calls=())(built.frozen_global_term; globals=GLOBALS, frozen=FROZEN)
            toy = (; python_layout()...,
                terms_centered_carried=term_cases(PLAN, DENSE, "term_centered_carried"),
                terms_centered=term_cases(PLAN, nothing, "term_centered"),
                terms_carried=term_cases(nothing, DENSE, "term_carried"),
                design_values=[t.values for t in at_designs], design_point_slopes=[t.point_slopes for t in at_designs],
                design_global_slopes=[t.global_slopes for t in at_designs],
                design_logit_slopes=[t.logit_slopes for t in at_designs],
                baselines, frozen_value=frozen.value, frozen_slope=frozen.slope)
            open(joinpath(dir, "toy.py"), "w") do io
                foreach(((name, value),) -> println(io, name, " = ", to_python(value)), pairs(toy))
            end
            # The toy model and BRM's kernels as modules, so that the hand-written
            # Python runs the same code as the generated terms for what neither is.
            write(joinpath(dir, "toy_model.py"), TOY.source)
            write(joinpath(dir, "helpers.py"), RKM._svi_auxiliary_source(K; streaming=true))
            python = get(ENV, "RK_JAX_PYTHON", "python3")
            @test success(run(ignorestatus(`$python -I $(joinpath(@__DIR__, "svi_station_terms.py")) $hand_written $dir`)))
        end
    end
end

# ---- A known limit: native allocations ------------------------------------------

@testset "native allocations of the terms of a station (a known limit)" begin
    built = terms(TOY; model=MODEL, plan=PLAN, prior=DENSE, globals=GLOBALS, points=DESIGNS[:, :, 1], station=1,
        logits=FINITE_LOGITS[:, 1])
    prepared = prepare_julia(built.station_point_terms)
    inputs = (; globals=GLOBALS, points=DESIGNS[:, :, 2], station=2, logits=FINITE_LOGITS[:, 2])
    transition!(prepared; inputs...)
    bytes = @allocated transition!(prepared; inputs...)
    # Three calls of the derivative of `station_pull` in a comprehension. The
    # bytes also hold what the model's own slopes allocate, which here are
    # derivative kernels of the toy model.
    @info "the terms of one station at 3 design points, warm" bytes
    @test_broken bytes == 0
end
end
