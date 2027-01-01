# The tables that the generated station terms read (ext/brm_svi_station_tables.jl),
# made from BRM models. With them the source text must give what BRM gives for
# every station: the point that the model is asked at, and what centering and a
# carried prior add to the model's density there. The centering plans are the
# models' own. The carried priors are random, in the form BRM gives them.
# Python only loads the extension here: no check calls it.
module BRMSVIStationTableTests
using Test, LinearAlgebra, Random, Distributions
using DifferentiationInterface: AutoEnzyme
import Enzyme
using BayesianRegressionModels, ReactiveKernelMethods, ReactiveKernelsPPL, ReactiveKernelsDistributionKernels, PythonCall
import ReactiveKernels
import ReactiveKernelMethods: _stations      # `placed_station` holds one, so it is here before it
const BRM = BayesianRegressionModels
const RKM = ReactiveKernelMethods
const ROUNDING = 1e-9

# ---- Models, each with another kind of cell ---------------------------------

rows(rng, units, each) = (; subject=repeat(["s$i" for i in 1:units], inner=each), x=randn(rng, units * each),
    y=randn(rng, units * each), sd_known=0.6)
correlated(data) = @brm data begin
    sigma ~ Exponential(1)
    mu ~ 1 + x + (1 + x | p | subject)
    y .~ Normal.(mu, sigma)
end
known_margin(data) = @brm data begin
    sigma ~ Exponential(1)
    mu ~ 1 + x + (1 + x | p | subject)
    sd(mu, p, Intercept) = sd_known
    sd(mu, p, x) ~ Exponential(2)
    cor(:, p) ~ LKJCholesky(2, 2)
    y .~ Normal.(mu, sigma)
end
# BRM centers no block whose correlation is known, so no model gives a plan with
# one. Its records have a field for it, which the tables and BRM's own move read.
function known_correlation!(plan)
    f = only(plan.families)
    plan.families[1] = merge(f, (; record=merge(f.record, (; L=nothing, known_cor=[1.0 0.3; 0.3 1.0]))))
end

# Two strata, so the stations of one bucket belong to two families.
strata(rng) = (; subject=["s$i" for i in 1:5], stratum=["a", "b", "a", "a", "b"], y=[randn(rng, 3) for _ in 1:5])
stratified(data) = @brm data begin
    sigma ~ Exponential(1)
    a ~ 1 + (1 | gr(subject, by=stratum))
    @plate for i in eachindex(a)
        y[i] .~ Normal.(a[i], sigma)
    end
end

# Spectral scales: one row for all levels, and a row of each level.
curves(rng) = (; subject=["a", "b", "c", "d"], ecg_subject=repeat(["a", "b", "c", "d"], 3),
    ecg_time=collect(range(0.0, 3.3; length=12)), qt=randn(rng, 12))
spectral(data) = @brm data begin
    sigma ~ Exponential(1)
    base ~ 1 + (1 | subject)
    qt_time ~ 0 + hsgp(ecg_time; by=ecg_subject, k=3)
    ecg_rows = groups(ecg_subject => subject)
    @plate for i in eachindex(base)
        qt[ecg_rows[i]] .~ Normal.(base[i] .+ qt_time[ecg_rows[i]], sigma)
    end
end
spectral_by_level(data) = @brm data begin
    sigma ~ Exponential(1)
    base ~ 1 + (1 | subject)
    qt_time ~ 0 + hsgp(ecg_time; by=ecg_subject, k=3)
    log(sd(hsgp(ecg_time))) ~ 1 + (1 | ecg_subject)
    ecg_rows = groups(ecg_subject => subject)
    @plate for i in eachindex(base)
        qt[ecg_rows[i]] .~ Normal.(base[i] .+ qt_time[ecg_rows[i]], sigma)
    end
end

# A station owns two elements of an authored vector, whose law has one mean and one scale.
owned(rng) = (; subject=["s$i" for i in 1:4], x=[randn(rng, 3) for _ in 1:4], y=[randn(rng, 3) for _ in 1:4],
    c1=[1, 3, 5, 7], c2=[2, 4, 6, 8], ncoeff=8)
authored(data) = @brm data begin
    sigma ~ Exponential(1)
    tau ~ Exponential(1)
    z[1:ncoeff] .~ Normal(0.4, tau)
    mu ~ 1 + (1 | unit | subject)
    @plate for i in eachindex(mu)
        y[i] .~ Normal.(mu[i] .+ z[c1[i]] .+ z[c2[i]] .* x[i], sigma)
    end
end

# ---- The same station by the tables and by BRM ------------------------------

# Step 1 of the term of a station, as the fit's `_stations` holds it: the joint
# point that the model is asked at, and what is added to its density there.
RKM.@kernel placed_station(model, plan, prior, names) = begin
    target = _stations(model, plan, prior, names)
    placed(globals, values, point, logits, station) = begin
        unit = isnothing(prior) ? nothing : carried_unit(target, station)
        (; joint, added) = station_point(target, globals, point, station, logits, values, unit)
        return joint, added
    end
end
const KERNELS = BRM._rk_svi_kernels()
const BOUND = (; KERNELS.centering_control, KERNELS.carried_density)

# The prior that the units `ids` of a fit would carry from a previous window, as
# `_brm_svi_device_problem` gives it. A dense factor has a coupled mean and the
# controls of that window, with NaN for a coordinate that was packed in it. A
# structured one has neither.
function carried_prior(rng, t; structured)
    spd(n) = (A = randn(rng, n, n); A * A' + n * I)
    sizes = length.(t.units)
    N, D = length(sizes), length(t.globals)
    factors = [structured ? BRM._BRMSVILowRankUnit(randn(rng, n) ./ 3, randn(rng, n, 1)) : spd(n) for n in sizes]
    units = (; M=[randn(rng, n) for n in sizes],
        Λ=Any[structured ? BRM._BRMSVIUnitPrecision(f) : f for f in factors],
        U=Any[structured ? BRM._BRMSVIUnitRoot(f) : Matrix(cholesky(Symmetric(f)).L) for f in factors])
    saved(n) = [isodd(k) ? randn(rng) : NaN for k in 1:n]
    coupled() = (; rows=[1], columns=[1, D], W=randn(rng, 1, 2), center=randn(rng, 2))
    (; units, carried=trues(N), controls=Any[structured ? nothing : saved(n) for n in sizes],
        coupling=Any[structured ? nothing : coupled() for _ in sizes])
end

# What BRM gives for unit `i` at the learned point `z`.
function native_station(t, plan, prior, frame, g, i, z, logits)
    y, n, instances = similar(z), plan.ncells[i], plan.instances[i]
    added, _ = BRM._brm_svi_unit_centering!(y, z, instances, n, BRM._brm_svi_control.(logits), frame, g, plan.base)
    if !isnothing(prior)
        slope, carried = zeros(length(g)), prior.coupling[i]
        added += isnothing(prior.controls[i]) ? first(BRM._brm_svi_carried_term!(slope, prior.units, i, g, y, carried)) :
            BRM._brm_svi_transported_prior!(zero(y), BRM._BRMSVICenteringAdjoint(frame, instances, n), plan, frame,
                prior.units, i, g, y, prior.controls[i]; gg=slope, carried)
    end
    joint = copy(plan.base)
    joint[t.globals], joint[t.units[i]] = g, y
    (; joint, added)
end

# The units whose blocks have one layout, as `_svi_buckets` joins them.
function layouts(centering, units)
    kind(b) = hasproperty(b, :family) ? (length(b.positions), !isnothing(centering.families[b.family].record.L)) :
        (length(b.positions), b.mean, b.scale)
    key(i) = (length(units[i]), Tuple(map(kind, centering.instances[i])))
    [findall(i -> key(i) == k, eachindex(units)) for k in unique(key(i) for i in eachindex(units))]
end

function check_tables(build, data; kinds, change! = identity, rng=Xoshiro(3))
    ext = Base.get_extension(RKM, :ReactiveKernelMethodsBRMPythonCallExt)
    m = brm_nlme_model(RKBRMI(build(data)); ad_backend=AutoEnzyme(; mode=Enzyme.Reverse))
    t = BRM._brm_svi_target(m)
    plan = BRM._brm_svi_centering_plan(t, BRM.LearnedCentering())
    # The cells are of the kind the model is here for.
    @test Set(cell.kind for cells in plan.cells for cell in cells) == Set(kinds)
    change!(plan)
    centering = BRM._brm_svi_device_centering(plan)
    g = m.unit[t.globals] .+ 0.3 .* randn(rng, length(t.globals))
    frame = BRM._brm_svi_centering_frame(plan, t, g)
    values = NamedTuple{plan.ports}(frame.values)
    for prior in (nothing, carried_prior(rng, t; structured=false), carried_prior(rng, t; structured=true)),
            ids in layouts(centering, t.units)
        problem = (; t.globals, t.units, point=m.unit, centering, prior)
        tables = (; model=ext._svi_station_model(problem, ids), plan=ext._svi_centering_plan(problem, ids),
            prior=ext._svi_station_prior(problem, ids))
        at(station) = (; point=randn(rng, length(t.units[ids[station]])), logits=randn(rng, plan.ncells[ids[station]]), station)
        s = compile_state_transition(placed_station, :placed, (; tables..., globals=g, values, at(1)...); bindings=BOUND,
            constants=(; names=ext._svi_centering_names(problem, ids)), outputs=(:joint, :added),
            hints=isnothing(prior) ? (;) : (; carried_density=0.0))
        native = prepare_julia(s)
        for station in eachindex(ids)
            inputs = at(station)
            expected = native_station(t, plan, prior, frame, g, ids[station], inputs.point, inputs.logits)
            @test expected.joint[t.units[ids[station]]] != inputs.point     # some cell moved
            for placed in (run!(s; inputs...), transition!(native; inputs...))
                @test placed.joint ≈ expected.joint rtol=ROUNDING atol=ROUNDING
                @test placed.added ≈ expected.added rtol=ROUNDING atol=ROUNDING
            end
        end
    end
    plan
end

@testset "the station tables of a BRM model: $name" for (name, build, data, kinds, change!) in (
        ("a correlated block", correlated, rows(Xoshiro(1), 4, 3), (:ranef,), identity),
        ("a known margin", known_margin, rows(Xoshiro(1), 4, 3), (:ranef,), identity),
        ("a known correlation", correlated, rows(Xoshiro(1), 4, 3), (:ranef,), known_correlation!),
        ("two strata", stratified, strata(Xoshiro(2)), (:ranef,), identity),
        ("spectral scales", spectral, curves(Xoshiro(4)), (:ranef, :hsgp), identity),
        ("spectral scales by level", spectral_by_level, curves(Xoshiro(4)), (:ranef, :hsgp), identity),
        ("an authored vector", authored, owned(Xoshiro(5)), (:ranef, :vector), identity))
    check_tables(build, data; kinds, change!)
end
end
