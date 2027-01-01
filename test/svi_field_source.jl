# The tests of pieces 9 and 10 of the SVI source port: the conditionals of a
# Gaussian field whose states are packed into the global and the station
# coordinates, and the learned centering of a field (src/svi_fields.jl,
# src/svi_sweep.jl).
#
# THIS FILE HAS NOT RUN AS A WHOLE, so it is not in test/runtests.jl. On
# 1 January 2027 its comparisons with BRM ran one by one in a warm session, and
# all of them held. What has not run:
#
# - the JAX of the shared coordinates' term and of `prepare_field_sweeps!`. Both
#   wait for repairs in the front end,
# - the comparison with the hand-written Python and the record of allocations.
#
# For each piece: what is generated, what it is compared with, and on which
# fixture. "Three targets" are the reference interpreter, native Julia and
# generated JAX on the CPU, which also have to agree with each other to 2e-11.
#
# | Piece | Generated | Compared with | Fixture |
# | --- | --- | --- | --- |
# | 9, parts | `length_scale`, a kernel that is given BRM's as its last argument, called natively, and `correlation` of `_field_patterns`, on three targets | BRM's native `_svi_field_length` and `_svi_sweep_correlation`, to 1e-12 | the five points, two channels |
# | 9, a conditional | `pattern_conditional` of `_packed_field`, on three targets | BRM's native `_svi_field_pattern_solve` and the slopes of `_svi_sweep_correlation`, to 1e-12 | every pattern of the five points |
# | 9, readers | `draw_readers!`, on three targets | the mean plus BRM's native `_svi_unit_offset`, at the offset of what the model calls the station; a padding slot writes nothing; a structured station that is too narrow to step is reported | a dense bucket and a structured one |
# | 9, the term of an owner | `prepare_packed_fields!` and then `add_packed_fields!`, as one method of a state that declares the readers and the fields as the fit does, on three targets | BRM's native `_brm_vecchia_local!`: the value and the gradients in the owner's states, the shared states and both length scales to 2e-10, in the factor's coordinate against a difference to 2e-9 | the five points with owners 1, 0, 2, 1, 2, each owner and an owner without states, one channel with a known factor and two with a sampled one |
# | 10, a row | `conditional_row`, the kernel that is given BRM's `field_system` and `sweep_row`, and its derivative `conditional_row_tangent`, called natively | BRM's native row to 2e-10; the slope along a direction against a central difference of the kernel to 2e-8 | the pattern with the most parents, two channels |
# | 10, rows | `solved_rows` of `_field_sweep`, on three targets | BRM's native row to 2e-10 and its central differences in the hyperparameters to 2e-8; a row that shares another's is equal to it; a row that pads is 0 | the same pattern as a plan of three rows; a full row, a scale-only row and a row without slopes |
# | 10, a section | `prepare!`, read back | the rows above, BRM's `_svi_centering_control`, `_svi_sweep_map` and `_svi_carried_shift` | the same field with a controlled and a retained coordinate |
# | 10, the map | `field_values`, `prior`, `log_jacobian` and `pull_back!` in the order a term calls them, and `shared_sweep_term!`, on three targets | BRM's native `_brm_svi_sweep_value`, `_brm_svi_sweep_prior!` and `_brm_svi_sweep_reverse!`, to 1e-12 | a hand-set section: two stations, a shared and a retained coordinate, a padding row |
# | 10, the joint point | `value_slope`, on three targets | the slope read at the entries of the coordinates that stations own, and 0 at every other coordinate. The values are put there by `with_field_values` of the terms lane's `_stations`, which has its test with that text | the hand-set section |
# | 10, before the terms | `prepare_field_sweeps!`, in the interpreter and native Julia | the joint point written out, and the section as in the row of `prepare!` | the field of the section test and one station, drawn without noise |
# | 10, the terms of a station | `station_sweep_term!` with `_stations` of the terms' text, on three targets | the model's density and its own slope at the mapped values, BRM's native prior, map and pullback, and each visit's part, to 1e-12 | the hand-set section and a quadratic model that supplies its slope |
# | 9 and 10 | the generated JAX of the rows above | python/rkm_svi_fields.py (`_readers`, `_law`, `contribution`) and python/rkm_svi_sweep.py (`_rows`, `_map`, `_prior`, `_reverse`), to 2e-11; flags and offsets exactly | the same fixtures in the Python's layout |
#
# The comparison with the hand-written Python reads the two files in the
# repository's `python` directory. After the port deletes them, export the
# commit before (`git archive <commit> python | tar -x -C <dir>`) and name
# `<dir>/python` in `RKM_SVI_HAND_WRITTEN`. Without the files the comparison is
# skipped and says so. Equal digits are no condition (design/svi-source.md,
# point 21). The numbers are compared to 2e-11, the tolerance between the
# targets of one text, because the generated program and the hand-written one
# do the same arithmetic in another order: the text adds at an index in loops
# in order and the Python in one operation; the sums over patterns and over
# parents and rows are reductions whose order a target chooses; and the text
# skips a padding entry where the Python multiplies it by zero. The numbers
# compared are of size 10 at most and sums of a few dozen terms, so another
# order moves a sum by about 1e-14, and the solve of a pattern by that times
# the condition of its small system. By reading both stay below the
# tolerance; the first run shows by how much. What is not rounded is compared
# exactly: `valid`, `narrow` and the offsets of the readers.
#
# A known limit, recorded and not worked around: natively a derivative kernel
# that is called in a loop or a comprehension of a kernel allocates on every
# call, also with `prepare_nonallocating` (measured for ReactiveKernels on
# 23 December: 6,000 to 7,360 bytes a call on its example). The last testset
# records the bytes.
module SVIFieldSourceTests
using Test, Random, LinearAlgebra
using ReactiveKernelMethods, ReactiveKernelsPPL, ReactiveKernelsDistributionKernels, PythonCall
import ReactiveKernelsJAX
import ReactiveKernels
import Enzyme
import BayesianRegressionModels as BRM
import ReactiveKernelMethods: @kernel, PureKernel, _SVI_FIELD_RESULTS, _svi_field_kernels, _named_field_kernels,
    length_scale, _field_patterns, conditional_row, _field_factor_jacobian, _field_factor_tangent,
    _conditional_row_tangent, _packed_field, draw_readers!, prepare_packed_fields!, add_packed_fields!,
    _field_sweep, prepare_field_sweeps!, shared_sweep_term!, station_sweep_term!, _stations, _station_pull_slope,
    _derivative_call
const RKM = ReactiveKernelMethods

# ---- Fixtures ------------------------------------------------------------------

# The five points of test/brm_svi_iteration.jl ("packed field scores"). Three
# hyperparameters: the log of the spatial length above its floor, the log of
# the temporal length, and the one coordinate of the factor of two channels.
const EAST, NORTH, TIME = [0.0, 1.0, 0.0, 1.0, 2.0], [1.0, 2.0, 1.0, 2.0, 1.0], [0.0, 0.0, 2.0, 2.0, 2.0]
const OWNERS = [1, 0, 2, 1, 2]                 # of each state; 0 is the global part
const HYPER = [log(2.6), log(1.4), 0.3]
const SPATIAL, TEMPORAL = (; known=NaN, floor=0.1, place=1), (; known=NaN, floor=0.0, place=2)
lkj(v) = BRM._svi_lkj_constrain([v], 2)
lkj_slope(v; h=1e-5) = (lkj(v + h) - lkj(v - h)) / 2h

# BRM builds its tables with bit arrays. The texts read arrays of Bool.
plain(x::AbstractArray{Bool}) = Array{Bool}(x)
plain(x) = x
# One record of arrays from a list of records, with the list as the last axis.
last_axis(rows) = NamedTuple{keys(first(rows))}(map(k -> plain(stack(getproperty.(rows, k))), keys(first(rows))))

# A field of `channels` channels on the five points. A shared state's slot is
# its place in the global draw, after the hyperparameters, and a station's
# state has its place in the station's point. `patterns` lists every pattern
# and one number past the last, which pads the list.
function packed_fixture(channels)
    f = BRM._brm_vecchia_footprint(EAST, NORTH, TIME, channels; neighbors=3)
    plans = BRM._brm_vecchia_local_plans(f, OWNERS, 3)
    owner = repeat(OWNERS; inner=channels)
    slot = [(o == 0 ? length(HYPER) : 0) + count(==(o), owner[1:j]) for (j, o) in enumerate(owner)]
    x = sin.(1.0:f.ncoordinates)
    factor = channels == 1 ? ones(1, 1) : lkj(HYPER[3])
    count_patterns = length(f.pattern_ptr) - 1
    geometry = last_axis([BRM._brm_svi_field_pattern(f, p; parents=f.max_items + 1) for p in 1:count_patterns])
    field = (; geometry, known=channels == 1 ? factor : nothing, channels=collect(1:channels), places=[3],
        spatial=SPATIAL, temporal=TEMPORAL)
    (; f, plans, owner, slot, x, factor, field, patterns=[1:count_patterns; count_patterns + 1],
       globals=[HYPER; x[owner .== 0]], points=[x[owner .== i] for i in 1:2])
end

# The plan of owner i as the text reads it: BRM's bucket with lists of fixed
# lengths, and the patterns of its conditionals as places in its own sorted
# list, which is padded by repeating its last entry. An owner without
# conditionals has no plan.
function packed_plan(fx, i; states=6, terms=6)
    used = Int.(fx.plans[i+1].patterns)
    isempty(used) && return nothing
    a = BRM._brm_svi_field_bucket((; fx.f, fx.plans, fx.owner, fx.slot), i; states, terms, parents=fx.f.max_items + 1)
    map(plain, (; a.owner, a.slot, a.state_mask, a.state, a.parent, a.parent_mask, a.active, a.owned,
        pattern=[a.active[r] ? searchsortedfirst(used, a.pattern[r]) : 1 for r in eachindex(a.active)],
        patterns=used[min.(1:nextpow(2, length(used)), length(used))]))
end
point_of(fx, i) = i in 1:2 ? fx.points[i] : zeros(0)
# The points of pattern p, and BRM's native correlation of each pair of them
# with its slopes in the two length scales.
pattern_points(fx, p) = map(a -> a[:, p], fx.field.geometry)
function native_pairs(fx, p, spatial, temporal)
    geo = pattern_points(fx, p)
    [BRM._svi_sweep_correlation(geo.east, geo.north, geo.lag, geo.active, i, j, spatial, temporal)
     for i in eachindex(geo.active), j in eachindex(geo.active)]
end

# A bucket without couplings: no station has coupled rows or global columns.
# Whether its stations are structured is a constant of the build.
uncoupled(stations) = (; rows=zeros(Int, 0, stations), columns=zeros(Int, 0, stations))
# One dense bucket of the two stations, drawn without noise at their means,
# which are their states: station 2 in the first slot, a padding slot, station
# 1. The model calls the stations 1 and 2.
function packed_readers(fx)
    d = length(fx.points[1])
    (; buckets=(uncoupled(2),), models=((; owners=[1, 2]),), couplings=(nothing,),
       draws=((; index=[2, 0, 1], noise=zeros(d, 3)),),
       stations=((; mean=stack(fx.points), root=stack([Matrix(1.0I, d, d) for _ in 1:2])),),
       drawn=(; offset=zeros(Int, 2), values=zeros(3d)), constants=(; buckets=((; structured=false),)))
end

# The pattern with the most parents, with one parent slot more than it needs,
# and the row of its second channel (test/brm_svi_iteration.jl, "check_sweep_rows").
# The plan has three rows: coordinate 1, coordinate 2, which has the same
# pattern and channel and shares row 1, and a padding row.
function row_fixture()
    f = BRM._brm_vecchia_footprint(EAST, NORTH, TIME, 2; neighbors=3)
    counts = diff(f.item_ptr)
    p = argmax(counts)
    m = f.max_items + 1
    geo = BRM._brm_svi_field_pattern(f, p; parents=m)
    function native(g)
        correlation = [first(BRM._svi_sweep_correlation(geo.east, geo.north, geo.lag, geo.active, i, j, 0.1 + exp(g[1]),
            exp(g[2]))) for i in 1:m+1, j in 1:m+1]
        b, v, _, _ = BRM._svi_field_pattern_solve(correlation[2:end, 2:end], correlation[2:end, 1])
        values = BRM._svi_sweep_row(b, v, counts[p], lkj(g[3]), 2)
        values[end] = log(values[end])
        values
    end
    slopes = stack([(native(HYPER + d) - native(HYPER - d)) / 2e-5 for d in eachcol(1e-5 .* Matrix(I, 3, 3))])
    field = (; pattern=[1, 1], hyper=[1, 2, 3], values=nothing, geometry=last_axis([geo]), known=nothing, channels=[1, 2],
        places=[3], spatial=SPATIAL, temporal=TEMPORAL, count=[counts[p]], c=[2])
    plan = (; ids=[1, 2, 1], parent=ones(Int, 2m + 1, 3), parent_mask=zeros(Bool, 2m + 1, 3), row=[1, 1, 3],
        active=[true, true, false])
    (; geo, m, count=counts[p], field, plan, values=native(HYPER), slopes)
end
const ROW_CASES = (("full", true, false), ("scale", false, true), ("none", false, false))
row_plan(fx, full, scale_only) = (; fx.plan..., full=[a && full for a in fx.plan.active],
    scale_only=[a && scale_only for a in fx.plan.active])

# The same field with what a section reads of it. Coordinate 1 belongs to
# station 1 and has the first of all control logits. Coordinate 2 is retained
# from an earlier window: it has no slot, a fixed control and a saved raw
# value, which shifts with the two globals it was fitted with.
function section_fixture()
    fx = row_fixture()
    field = (; fx.field..., authored=true, control=[1, 0], fixed=[1.0, 0.4], position=[4, 5], owner=[1, 0], slot=[1, 0],
        cell=[1, 0], retained=(; index=[0, 1], columns=reshape([1, 2], 2, 1), weights=reshape([0.3, -0.2], 2, 1),
            center=reshape([0.05, -0.1], 2, 1)))
    (; fx..., field, plan=(; row_plan(fx, true, false)..., raw=[0.0, 0.8, 0.0]), joint=[HYPER; 0.9; -0.7], logits=[0.4])
end

# What a field holds as its section before its first batch: the fields that
# `prepare!` assigns, with the shapes they have for `plan`, and zeros. The
# section is replaced as a whole, so its example has to have its shape.
function blank_section(field, plan)
    rows, parents, hyper = length(plan.ids), size(plan.parent, 1), length(field.hyper)
    (; plan, owner=zeros(Int, rows), slot=zeros(Int, rows), position=zeros(Int, rows), cell=zeros(Int, rows),
       kept=zeros(Int, rows), raw=zeros(rows), c=zeros(rows), D=zeros(rows), H=zeros(rows), logD=zeros(rows),
       w=zeros(parents, rows), logsd=zeros(rows), J=zeros(parents + 1, hyper, rows))
end

# A section set by hand, so that the map is tested without a solve. Five
# coordinates and a padding row, two parent slots. Coordinates 1 and 2 belong
# to station 1 and coordinate 3 to station 2. Coordinate 4 is shared and is
# place 4 of the global draw: it has no map. Coordinate 5 is retained and was
# fitted with globals 5 and 6. The field's hyperparameters are globals 2 and 3.
const MAP_GLOBALS = [0.3, -0.4, 0.2, 0.7, 0.1, -0.6]
const MAP_FIELD = (; authored=true, hyper=[2, 3],
    retained=(; index=[0, 0, 0, 0, 1], columns=reshape([5, 6], 2, 1), weights=reshape([0.3, -0.2], 2, 1),
        center=reshape([0.05, -0.1], 2, 1)))
const SECTION = let rng = Xoshiro(11)
    parent = [1 1 1 2 3 1; 1 1 2 3 4 1]
    used = Bool[0 1 1 1 1 0; 0 0 1 1 1 0]
    weights = used .* randn(rng, 2, 6) ./ 2
    logsd = randn(rng, 6) ./ 3
    slopes = randn(rng, 3, 2, 6) ./ 2
    slopes[1:2, :, :] .*= reshape(used, 2, 1, 6)
    control = [0.3, 0.8, 0.5, 1.0, 0.6, 0.3]
    maps = BRM._svi_sweep_map.(control, logsd)
    (; plan=(; parent, parent_mask=used, active=[true, true, true, true, true, false]),
       owner=[1, 1, 2, 0, 0, 1], slot=[1, 2, 1, 4, 0, 1], position=[7, 8, 9, 4, 11, 7], cell=[1, 2, 1, 0, 0, 1],
       kept=[0, 0, 0, 0, 1, 0], raw=[0.9, -0.3, 0.4, MAP_GLOBALS[4], -0.9, 0.9], c=control, D=getindex.(maps, 1),
       H=getindex.(maps, 2), logD=getindex.(maps, 3), w=weights, logsd, J=slopes)
end
const ROWS = 1:5                                # the rows of the section that do not pad it
# What the model's density sends to the field values: to those of stations only.
const MODEL_SLOPE = [0.4, -0.2, 0.7, 0.0, 0.0, 0.0]
# focus, the focus's point, the owner whose conditionals are evaluated, and
# whether the term is the focal one: the terms of both stations, two visits of
# station 1 to other owners, and the term of the shared coordinates.
const PASSES = ((; focus=1, point=[0.25, -0.6], owner=1, share=true), (; focus=2, point=[1.1], owner=2, share=true),
    (; focus=1, point=[0.25, -0.6], owner=2, share=false), (; focus=1, point=[0.25, -0.6], owner=0, share=false),
    (; focus=0, point=zeros(0), owner=0, share=true))

# ---- What is generated ---------------------------------------------------------
#
# A method of a state is built with `compile_state_transition`, as the pieces
# before this one are (src/svi_coupling.jl), with everything the texts call by
# name bound. The two kernels of the texts that are given kernels of BRM
# (`length_scale`, `conditional_row`) are in the module and need no binding.
# They are also called on their own, natively.
#
# Three things below are written without a tested example. A state that
# declares another text's state as a part, or a list of them, by an equation
# and calls its methods (`_packed_step`, `_section_pass`, `_shared_terms`):
# this is how the fit holds the readers and the fields (`_svi_fit` in
# src/svi_iteration.jl), because a record that arrives as an input has fields
# and no methods. The outputs of a build are the plain names that the built
# method returns, so each state below names the fields of the records it reads.

const BRM_KERNELS = BRM._rk_svi_kernels()
# BRM's kernels as the texts bind them, with the names of their results.
const NAMED = _named_field_kernels(_svi_field_kernels(BRM_KERNELS; sweep=true))
# With them the derivatives, of which one is built from a kernel of the texts.
const BOUND = (; NAMED...,
    conditional_row_tangent=_conditional_row_tangent(),
    field_lkj_jacobian=_field_factor_jacobian(BRM_KERNELS.field_lkj),
    field_lkj_tangent=_field_factor_tangent(BRM_KERNELS.field_lkj))
# `constants` holds what the build fixes of a table, such as whether the
# stations of a bucket are structured.
compiled(state, method, inputs, outputs; constants=(;), hints=(;)) =
    compile_state_transition(state, method, inputs; bindings=BOUND, outputs, constants, hints)
# The build cannot know the shape of what a derivative kernel returns, nor that of BRM's kernels that run loops of their
# own. So `hints` has an example of their results: the solve of a pattern of `field`, the factor of two channels and a
# row of `plan`, and the last two with their slope in one coordinate.
function system_examples(field)
    n = size(field.geometry.active, 1) - 1
    (; field_system=(; weights=zeros(n), variance=0.0, factor=zeros(n, n), pivot=0.0))
end
# Those of a step: also the solve for a cotangent, and the factor of the channels with its Jacobian in `field.places`.
function step_examples(field)
    n, channels = size(field.geometry.active, 1) - 1, length(field.channels)
    (; system_examples(field)..., field_solve=zeros(n),
        field_lkj_jacobian=(zeros(channels, channels), zeros(channels^2, length(field.places))))
end
function row_examples(field, plan)
    row, factor = zeros(size(plan.parent, 1) + 1), zeros(2, 2)
    (; system_examples(field)..., field_lkj=factor, field_lkj_tangent=(factor, factor), sweep_row=row,
        conditional_row_tangent=(row, row))
end

# The draws of the readers, as the fit has them: a record of two arrays that is an input of the state.
@kernel _drawn_readers(readers) = begin
    draw!(; buckets, models, stations, couplings, draws, epsilon, eta) = begin
        narrow = draw_readers!(readers; buckets, models, stations, couplings, draws, epsilon, eta)
        offset, values = readers.offset, readers.values
        return offset, values, narrow
    end
end

# What a step computes of the packed fields for one owner, in the order the
# iteration calls the texts: the draws of the readers, the laws at the global
# draw, and the owner's term with its gradients. `readers` holds the arrays of
# the readers' draws and `tables` the table of each field.
@kernel _packed_step(readers, tables) = begin
    fields = map(_packed_field, tables)
    term!(; buckets, models, stations, couplings, draws, patterns, plans, owner, globals, point, epsilon, eta) = begin
        prepared = prepare_packed_fields!(readers, fields; buckets, models, stations, couplings, draws, patterns,
            globals, epsilon, eta)
        gradient = (; globals=zero(globals), point=zero(point))
        value = add_packed_fields!(gradient, fields; laws=prepared.laws, plans, owner, globals, point, readers)
        globals_slope, point_slope = gradient.globals, gradient.point
        valid, narrow = prepared.valid, prepared.narrow
        offset, drawn = readers.offset, readers.values
        return value, globals_slope, point_slope, valid, narrow, offset, drawn
    end
end
const PACKED_OUTPUTS = (:value, :globals_slope, :point_slope, :valid, :narrow, :offset, :drawn)
function packed_step(fx, i)
    r = packed_readers(fx)
    compiled(_packed_step, :term!, (; readers=r.drawn, tables=(fx.field,), r.buckets, r.models, r.stations, r.couplings,
        r.draws, patterns=(fx.patterns,), plans=(packed_plan(fx, i),), owner=i, fx.globals, point=point_of(fx, i),
        epsilon=zeros(0), eta=zeros(0)), PACKED_OUTPUTS; r.constants, hints=step_examples(fx.field))
end

# The correlation of one pattern of a field, and the conditional that follows from it.
@kernel _pattern_pass(table) = begin
    packed = _packed_field(table)
    patterns = _field_patterns(table)
    correlated(; p, spatial, temporal) = begin
        K = correlation(patterns; p, spatial, temporal)
        value, spatial_slope, temporal_slope = K.value, K.spatial_slope, K.temporal_slope
        return value, spatial_slope, temporal_slope
    end
    conditional(; p, spatial, temporal) = begin
        at = pattern_conditional(packed; p, spatial, temporal)
        weights, variance, system, solved = at.weights, at.variance, at.system, at.solved
        spatial_slope, temporal_slope = at.spatial_slope, at.temporal_slope
        return weights, variance, system, solved, spatial_slope, temporal_slope
    end
end

# The rows of a plan. They read no section: `prepare!` is what sets it.
@kernel _row_pass(table, start) = begin
    sweep = _field_sweep(table, start)
    rows(; plan, globals) = begin
        solved = solved_rows(sweep; plan, globals)
        values, slopes, valid = solved.values, solved.slopes, solved.valid
        return values, slopes, valid
    end
end
solved_rows_of(fx, plan) = compiled(_row_pass, :rows, (; table=fx.field, start=blank_section(fx.field, plan), plan,
    globals=HYPER), (:values, :slopes, :valid); hints=row_examples(fx.field, plan))

# The methods of one section in the order a term calls them, with their
# results under names. `model_slope` stands for the model's slope in the field
# values. `section!` reads back the section that `prepare!` sets. `table` is
# the table of the field and `start` the section it starts from.
@kernel _section_pass(table, start) = begin
    sweep = _field_sweep(table, start)
    pass!(; focus, point, logits, owner, share, globals, model_slope) = begin
        at = field_values(sweep; focus, point)
        own = prior(sweep; y=at.y, owner, share)
        moved = log_jacobian(sweep; owner)
        gradient = (; globals=zero(globals), point=zero(point), logits=zero(logits))
        pull_back!(sweep, gradient; y_gradient=own.y_gradient .+ model_slope, raw=at.raw, location=at.location, focus,
            share)
        y, density, y_gradient, hyper_gradient = at.y, own.density, own.y_gradient, own.hyper_gradient
        globals_slope, point_slope, logits_slope = gradient.globals, gradient.point, gradient.logits
        return y, density, y_gradient, hyper_gradient, moved, globals_slope, point_slope, logits_slope
    end
    slope_of(; direction) = begin
        slope = value_slope(sweep; direction)
        return slope
    end
    section!(; plan, globals, joint, logits) = begin
        valid = prepare!(sweep; plan, globals, joint, logits)
        made = sweep.section
        raw, kept, c, w, logsd, J = made.raw, made.kept, made.c, made.w, made.logsd, made.J
        D, H, logD = made.D, made.H, made.logD
        return valid, raw, kept, c, D, H, logD, w, logsd, J
    end
end
const PASS_OUTPUTS = (:y, :density, :y_gradient, :hyper_gradient, :moved, :globals_slope, :point_slope, :logits_slope)
cells_of(focus) = count(==(focus), SECTION.owner[ROWS])
section_pass(at) = compiled(_section_pass, :pass!, (; table=MAP_FIELD, start=SECTION, at.focus, at.point,
    logits=zeros(focus_cells(at)), at.owner, at.share, globals=MAP_GLOBALS, model_slope=MODEL_SLOPE), PASS_OUTPUTS)
focus_cells(at) = at.focus > 0 ? cells_of(at.focus) : 0

# The term of the shared coordinates of every field, with the record of slopes
# that the fit gives it: there is no station, so its point and its control
# logits are empty.
@kernel _shared_terms(tables, sections) = begin
    sweeps = map(_field_sweep, tables, sections)
    shared!(; globals) = begin
        gradient = (; globals=zero(globals), point=zeros(0), logits=zeros(0))
        value = shared_sweep_term!(gradient, sweeps)
        globals_slope = gradient.globals
        return value, globals_slope
    end
end

# The reference interpreter, native Julia, and generated JAX under `jit` on
# the CPU. A generated module takes its inputs by position, a record as a
# tuple of its fields, and returns its outputs as a tuple
# (test/update_syntax.py). The modules stay in `GENERATED`, and their results
# in `ON_DEVICE` for the comparison with the hand-written Python.
const EXT = Base.get_extension(RKM, :ReactiveKernelMethodsBRMPythonCallExt)
const PY = EXT._jax_runtime()
const GENERATED = mktempdir()
const ON_DEVICE = Dict{String,NamedTuple}()
generated_input(x::NamedTuple) = pytuple(map(generated_input, values(x)))
generated_input(x::Tuple) = pytuple(map(generated_input, x))
generated_input(x::AbstractArray{<:Number}) = PY.np.array(collect(x))
generated_input(x) = x
function julia_value(x)
    a = PY.np.asarray(x)
    pyconvert(Int, a.ndim) == 0 ? pyconvert(Any, a.item()) : pyconvert(Array, a)
end
function device(s, name, outputs)
    path = joinpath(GENERATED, name * ".py")
    write(path, jax_source(s))
    generated = PY.modules.load_module(path)
    transition = pyhasattr(generated, "bind") ? generated.bind().transition : generated.transition
    result = PY.jax.jit(transition)(map(generated_input, values(s.inputs))...)
    ON_DEVICE[name] = NamedTuple{outputs}(Tuple(julia_value(r) for r in result))
end
# `check` compares the results of one target with the reference.
function on_targets(check, s, name)
    interpreted = run!(s)
    check(interpreted)
    for result in (transition!(prepare_julia(s)), device(s, name, keys(interpreted)))
        check(result)
        @test all(map((a, b) -> isapprox(a, b; atol=2e-11, nans=true), values(result), values(interpreted)))
    end
end

# ---- References ----------------------------------------------------------------

# BRM's native term of owner i, with its gradients where the text adds them:
# of the owner's own conditionals in the shared states and the
# hyperparameters, and of the whole density in the owner's own states.
function native_term(fx, i)
    work = BRM._BRMVecchiaLocalWork(fx.f)
    term = BRM._brm_vecchia_local!(work, fx.plans[i+1], fx.f, fx.x, 0.1 + exp(HYPER[1]), exp(HYPER[2]), fx.factor)
    globals, point = zeros(length(fx.globals)), zeros(length(point_of(fx, i)))
    for (j, o) in enumerate(fx.owner)
        o == 0 && (globals[fx.slot[j]] = work.gown[j])
        o == i && o > 0 && (point[fx.slot[j]] = work.gall[j])
    end
    # BRM's slopes are in the lengths. The text's are in their coordinates.
    globals[1] = exp(HYPER[1]) * term.spatial_length
    globals[2] = exp(HYPER[2]) * term.temporal_length
    isnothing(fx.field.known) && (globals[3] = dot(term.L, lkj_slope(HYPER[3])))
    (; term.value, globals, point)
end

# BRM's native view of the hand-set section: a field with a list of parents
# per coordinate, and a row per coordinate with its values and their slopes
# side by side.
parents_of(k) = findall(SECTION.plan.parent_mask[:, k])
const NATIVE_FIELD = (; parents=[SECTION.plan.parent[parents_of(k), k] for k in ROWS], owner=SECTION.owner[ROWS],
    slot=SECTION.slot[ROWS], cell=SECTION.cell[ROWS], places=MAP_FIELD.hyper,
    retained=Dict(5 => (; slope=(; columns=MAP_FIELD.retained.columns[:, 1], weights=MAP_FIELD.retained.weights[:, 1]))))
const NATIVE_ROWS = [BRM._BRMSVIFieldRow([[SECTION.w[parents_of(k), k]; SECTION.logsd[k]] SECTION.J[[parents_of(k); 3], :, k]],
    SECTION.c[k], SECTION.D[k], SECTION.H[k]) for k in ROWS]
raw_at(focus, point) = [focus > 0 && NATIVE_FIELD.owner[k] == focus ? point[NATIVE_FIELD.slot[k]] : SECTION.raw[k] for k in ROWS]
native_values(raw) = [BRM._brm_svi_sweep_value(NATIVE_FIELD, NATIVE_ROWS, k, j -> raw[j]) for k in ROWS]
# BRM's slope in a control is in the control. The text's is in its logit.
function logit_slopes(control_slope, focus)
    slopes = zero(control_slope)
    for k in ROWS
        NATIVE_FIELD.owner[k] == focus && focus > 0 || continue
        slopes[NATIVE_FIELD.cell[k]] = control_slope[NATIVE_FIELD.cell[k]] * SECTION.c[k] * (1 - SECTION.c[k])
    end
    slopes
end

# What `_section_pass` computes, by BRM's native functions.
function native_pass(at)
    f, rows, (; focus, point, owner, share) = NATIVE_FIELD, NATIVE_ROWS, at
    raw = raw_at(focus, point)
    y = native_values(raw)
    y_gradient, globals = zeros(length(ROWS)), zeros(length(MAP_GLOBALS))
    density = BRM._brm_svi_sweep_prior!(y_gradient, globals, f, rows, findall(==(owner), f.owner), y, share)
    hyper_gradient = globals[f.places]
    globals .= 0
    point_slope, control_slope = zeros(length(point)), zeros(focus_cells(at))
    for k in ROWS
        counted = Float64(share && focus > 0 && f.owner[k] == focus)       # the Jacobian of an authored map
        BRM._brm_svi_sweep_reverse!(globals, point_slope, control_slope, f, rows, k, j -> raw[j], focus, share,
            y_gradient[k] + MODEL_SLOPE[k], counted)
    end
    (; y, density, y_gradient, hyper_gradient, log_jacobian=sum(SECTION.logD[k] for k in ROWS if f.owner[k] == owner; init=0.0),
       globals_slope=globals, point_slope, logits_slope=logit_slopes(control_slope, focus))
end

function check_row(values, slopes, fx, full, scale_only)
    @test values ≈ fx.values atol=2e-10
    @test slopes[end, :] ≈ (full || scale_only ? fx.slopes[end, :] : zeros(3)) atol=2e-8
    @test slopes[1:end-1, :] ≈ (full ? fx.slopes[1:end-1, :] : zero(fx.slopes[1:end-1, :])) atol=2e-8
end

# ---- Piece 9: packed fields ------------------------------------------------------

# The two kernels of the texts that are given kernels of BRM, prepared so
# that their results are read by name. Natively the kernel they are given is
# BRM's as the texts bind it, prepared with the names of its results.
const LENGTH_SCALE = ReactiveKernels.prepare(length_scale; want=(; value=:value, slope=:slope))
const CONDITIONAL_ROW = ReactiveKernels.prepare(conditional_row; want=(; values=:values, valid=:valid))
correlation_of(table, p, spatial, temporal) = compiled(_pattern_pass, :correlated, (; table, p, spatial, temporal),
    (:value, :spatial_slope, :temporal_slope))

@testset "piece 9: a length scale and the correlation of a pattern" begin
    fx = packed_fixture(2)
    for (scale, native) in ((SPATIAL, BRM._svi_field_length(NaN, 0.1, HYPER[1], true)),
                            (TEMPORAL, BRM._svi_field_length(NaN, 0.0, HYPER[2], true)),
                            ((; known=1.7, floor=0.0, place=0), BRM._svi_field_length(1.7, 0.0, 0.0, false)))
        at = LENGTH_SCALE(scale.known, scale.floor, scale.place, fx.globals, NAMED.field_length.prepared)
        @test at.value ≈ native[1] atol=1e-14
        @test at.slope ≈ native[2] atol=1e-14
    end
    spatial, temporal = 0.1 + exp(HYPER[1]), exp(HYPER[2])
    for p in fx.patterns[1:end-1]
        pairs = native_pairs(fx, p, spatial, temporal)
        on_targets(correlation_of(fx.field, p, spatial, temporal), "correlation_$p") do at
            @test at.value ≈ getindex.(pairs, 1) atol=1e-12
            @test at.spatial_slope ≈ getindex.(pairs, 2) atol=1e-12
            @test at.temporal_slope ≈ getindex.(pairs, 3) atol=1e-12
        end
    end
end

@testset "piece 9: the conditional of pattern $p" for p in packed_fixture(2).patterns[1:end-1]
    fx = packed_fixture(2)
    spatial, temporal = 0.1 + exp(HYPER[1]), exp(HYPER[2])
    pairs = native_pairs(fx, p, spatial, temporal)
    correlation = getindex.(pairs, 1)
    b, variance, factor, pivot = BRM._svi_field_pattern_solve(correlation[2:end, 2:end], correlation[2:end, 1])
    @test pivot == 1 && variance > 0
    s = compiled(_pattern_pass, :conditional, (; table=fx.field, p, spatial, temporal),
        (:weights, :variance, :system, :solved, :spatial_slope, :temporal_slope); hints=system_examples(fx.field))
    on_targets(s, "conditional_$p") do at
        @test at.solved
        @test at.weights ≈ b atol=1e-12
        @test at.variance ≈ variance atol=1e-12
        @test at.system ≈ factor atol=1e-12
        @test at.spatial_slope ≈ getindex.(pairs, 2) atol=1e-12
        @test at.temporal_slope ≈ getindex.(pairs, 3) atol=1e-12
    end
end

@testset "piece 9: the draws of the readers" begin
    rng = Xoshiro(3)
    mean, noise = randn(rng, 2, 2), randn(rng, 2, 3)
    root = stack([[1.0 0.0; 0.3 0.8], [0.7 0.0; -0.2 1.1]])
    # The model calls the stations of the dense bucket 3 and 1. Its second
    # slot pads. In the structured bucket the first station, which the model
    # calls 2, has a factor that is too narrow to step, and the second is not
    # drawn (test/brm_svi_iteration.jl, "narrow").
    s = compile_state_transition(_drawn_readers, :draw!, (; readers=(; offset=zeros(Int, 4), values=zeros(8)),
        buckets=(uncoupled(2), uncoupled(2)), models=((; owners=[3, 1]), (; owners=[2, 4])),
        couplings=(nothing, nothing),
        stations=((; mean, root), (; mean=zeros(1, 2), log_scale=[-20.0 0.0], loading=ones(1, 1, 2))),
        draws=((; index=[2, 0, 1], noise), (; index=[1, 0], noise=zeros(2, 2))), epsilon=zeros(0), eta=zeros(0));
        bindings=BOUND, outputs=(:offset, :values, :narrow),
        constants=(; buckets=((; structured=false), (; structured=true))))
    on_targets(s, "readers") do at
        @test at.offset == [0, 6, 4, 0]
        @test at.values[1:2] ≈ mean[:, 2] + BRM._svi_unit_offset(root[:, :, 2], noise[:, 1]) atol=1e-14
        @test at.values[5:6] ≈ mean[:, 1] + BRM._svi_unit_offset(root[:, :, 1], noise[:, 3]) atol=1e-14
        @test iszero(at.values[[3, 4, 7, 8]])
        @test at.narrow == 2
    end
end

@testset "piece 9: the term of owner $i, $channels channel(s)" for channels in 1:2, i in 0:3
    fx = packed_fixture(channels)
    reference = native_term(fx, i)
    d = length(fx.points[1])
    on_targets(packed_step(fx, i), "packed_$(channels)_$i") do at
        @test at.valid
        @test at.narrow == 0
        @test at.value ≈ reference.value atol=2e-10
        @test at.point_slope ≈ reference.point atol=2e-10
        @test at.globals_slope[[1, 2]] ≈ reference.globals[[1, 2]] atol=2e-10
        @test at.globals_slope[4:end] ≈ reference.globals[4:end] atol=2e-10
        @test at.globals_slope[3] ≈ reference.globals[3] atol=2e-9
        @test at.offset == [2d, 0]
        @test at.drawn == [fx.points[2]; zeros(d); fx.points[1]]
    end
end

# ---- Piece 10: the rows, a section and the map -----------------------------------

# One update that calls the derivative of `conditional_row` as `row_slope` of
# the texts does: a function of `bindings` that is given two functions of
# `bindings`, and then the direction as one record. The build fills the two
# kernels in. `values` and `slope` are inputs, so their shapes are known.
@kernel _row_tangent(correlation, factor, points, c, dK, dL, values, slope) = begin
    along!() = begin
        values, slope = conditional_row_tangent(correlation, factor, points, c, field_system, sweep_row,
            (; correlation=dK, factor=dL))
    end
end

@testset "piece 10: the conditional row and its slope, as a kernel that is given BRM's and its derivative" begin
    fx = row_fixture()
    # The kernel and its derivative take BRM's two kernels after their numbers.
    given = (NAMED.field_system.prepared, NAMED.sweep_row.prepared)
    row(correlation, factor) = CONDITIONAL_ROW(correlation, factor, fx.count, 2, given...)
    tangent = BOUND.conditional_row_tangent
    K = run!(correlation_of(fx.field, 1, 0.1 + exp(HYPER[1]), exp(HYPER[2])))
    L = lkj(HYPER[3])
    at = row(K.value, L)
    @test at.valid
    # The kernel gives the scale last, and the row of a section its log.
    @test [at.values[1:end-1]; log(at.values[end])] ≈ fx.values atol=2e-10
    # Along a direction that moves the correlation through both length scales
    # and the factor through its coordinate.
    dK, dL = 0.7 .* K.spatial_slope .- 0.4 .* K.temporal_slope, lkj_slope(HYPER[3]; h=1e-6)
    values, slope = tangent(K.value, L, fx.count, 2, given..., (; correlation=dK, factor=dL))
    moved(h) = row(K.value .+ h .* dK, L .+ h .* dL).values
    @test values ≈ at.values atol=1e-14
    @test slope ≈ (moved(1e-6) - moved(-1e-6)) / 2e-6 atol=2e-8
    # The same call as a statement of an update, on the three targets.
    s = compiled(_row_tangent, :along!, (; correlation=K.value, factor=L, points=fx.count, c=2, dK, dL,
        values=zero(values), slope=zero(slope)), (:values, :slope))
    @test check_program(s) === s
    on_targets(s, "row_tangent") do given_in_update
        @test given_in_update.values ≈ values atol=2e-11
        @test given_in_update.slope ≈ slope atol=2e-11
    end
end

@testset "piece 10: the rows of a plan, $name" for (name, full, scale_only) in ROW_CASES
    fx = row_fixture()
    on_targets(solved_rows_of(fx, row_plan(fx, full, scale_only)), "rows_$name") do at
        @test at.valid
        check_row(at.values[:, 1], at.slopes[:, :, 1], fx, full, scale_only)
        @test at.values[:, 2] == at.values[:, 1] && at.slopes[:, :, 2] == at.slopes[:, :, 1]
        @test iszero(at.values[:, 3]) && iszero(at.slopes[:, :, 3])
    end
end

@testset "piece 10: the section of a plan" begin
    fx = section_fixture()
    control = [BRM._svi_centering_control(0.4), 0.4, BRM._svi_centering_control(0.4)]
    logsd = [fx.values[end], fx.values[end], 0.0]
    maps = BRM._svi_sweep_map.(control, logsd)
    saved = 0.8 + only(BRM._svi_carried_shift([0.3 -0.2], HYPER[1:2], [0.05, -0.1]))
    s = compiled(_section_pass, :section!, (; table=fx.field, start=blank_section(fx.field, fx.plan), fx.plan,
        globals=HYPER, fx.joint, fx.logits), (:valid, :raw, :kept, :c, :D, :H, :logD, :w, :logsd, :J);
        hints=row_examples(fx.field, fx.plan))
    on_targets(s, "section") do at
        @test at.valid
        @test at.kept == [0, 1, 0]
        @test at.raw ≈ [0.9, saved, 0.9] atol=1e-14
        @test at.c ≈ control atol=1e-14
        @test at.logsd ≈ logsd atol=2e-10
        @test at.w ≈ [fx.values[1:end-1] fx.values[1:end-1] zero(fx.values[1:end-1])] atol=2e-10
        @test at.D ≈ getindex.(maps, 1) atol=2e-10
        @test at.H ≈ getindex.(maps, 2) atol=2e-10
        @test at.logD ≈ getindex.(maps, 3) atol=2e-10
        @test at.J[:, :, 1] ≈ fx.slopes atol=2e-8
        @test at.J[:, :, 2] == at.J[:, :, 1] && iszero(at.J[:, :, 3])
    end
end

@testset "piece 10: the map of a section, pass $n" for (n, pass) in enumerate(PASSES)
    reference = native_pass(pass)
    on_targets(section_pass(pass), "pass_$n") do at
        @test at.y[ROWS] ≈ reference.y atol=1e-12
        @test at.density ≈ reference.density atol=1e-12
        @test at.y_gradient[ROWS] ≈ reference.y_gradient atol=1e-12
        @test iszero(at.y_gradient[end])
        @test at.hyper_gradient ≈ reference.hyper_gradient atol=1e-12
        @test at.moved ≈ reference.log_jacobian atol=1e-12
        @test at.globals_slope ≈ reference.globals_slope atol=1e-12
        @test at.point_slope ≈ reference.point_slope atol=1e-12
        @test at.logits_slope ≈ reference.logits_slope atol=1e-12
    end
end

@testset "piece 10: the slope in a field's values of a slope in the joint point" begin
    direction = randn(Xoshiro(5), 11)
    # Stations own coordinates 1 to 3, at the entries 7 to 9. Coordinate 4 is
    # shared, coordinate 5 is retained and the last row pads the section. The
    # slope is read and not computed, so it is equal on every target.
    slope = zeros(6)
    slope[1:3] = direction[7:9]
    s = compiled(_section_pass, :slope_of, (; table=MAP_FIELD, start=SECTION, direction), (:slope,))
    on_targets(s, "slope") do at
        @test at.slope == slope
    end
end

@testset "piece 10: the term of the shared coordinates" begin
    # The pass of the shared coordinates, with the conditionals' slope in the
    # hyperparameters added to the globals and no slope of a model.
    f, rows = NATIVE_FIELD, NATIVE_ROWS
    raw = raw_at(0, zeros(0))
    y = native_values(raw)
    y_gradient, globals = zeros(length(ROWS)), zeros(length(MAP_GLOBALS))
    value = BRM._brm_svi_sweep_prior!(y_gradient, globals, f, rows, findall(==(0), f.owner), y, true)
    for k in ROWS
        BRM._brm_svi_sweep_reverse!(globals, zeros(0), zeros(0), f, rows, k, j -> raw[j], 0, true, y_gradient[k], 0.0)
    end
    s = compiled(_shared_terms, :shared!, (; tables=(MAP_FIELD,), sections=(SECTION,), globals=MAP_GLOBALS),
        (:value, :globals_slope))
    on_targets(s, "shared") do at
        @test at.value ≈ value atol=1e-12
        @test at.globals_slope ≈ globals atol=1e-12
    end
    # A field whose conditionals the model does not author has no such term.
    s = compiled(_shared_terms, :shared!, (; tables=((; MAP_FIELD..., authored=false),), sections=(SECTION,),
        globals=MAP_GLOBALS), (:value, :globals_slope))
    @test run!(s).value == 0 && iszero(run!(s).globals_slope)
end

# ---- Piece 10: the terms of a station ----------------------------------------------
#
# A quadratic model on a joint
# point of 11 entries: the globals at 1:6, station 1 at 7:8, which are its two
# field coordinates, station 2 at 9:10, of which 9 is its field coordinate,
# and the retained coordinate at 11. A station's density reads the globals,
# its own entries and the field coordinates of both stations.
const TERM_MODEL = (; base=[zeros(10); -0.9], global_entries=collect(1:6), station_entries=[7 9; 8 10], owners=[1, 2])
const TERM_WEIGHT = [e in (10, 11) && o == 1 || e == 11 ? 0.0 : abs(sin(e + 2o)) + 0.5 for e in 1:11, o in 1:2]
const TERM_CENTER = [cos(e * o) / 2 for e in 1:11, o in 1:2]
toy(joint, owner) = -sum(TERM_WEIGHT[:, owner] .* abs2.(joint .- TERM_CENTER[:, owner])) / 2
toy_slope(joint, owner) = -TERM_WEIGHT[:, owner] .* (joint .- TERM_CENTER[:, owner])
# The model supplies a station's density with its slope in the joint point
# (design/svi-source.md, design point 3). Bound as `station_logdensity_slope`.
ReactiveKernels.@kernel toy_station_slope(joint, owner) = begin
    density = -sum(TERM_WEIGHT[:, owner] .* abs2.(joint .- TERM_CENTER[:, owner])) / 2
    slope = -TERM_WEIGHT[:, owner] .* (joint .- TERM_CENTER[:, owner])
end
# The joint point of the step: the global draw, and the draws of both stations.
const TERM_JOINT = [MAP_GLOBALS; SECTION.raw[1:2]; SECTION.raw[3]; 0.15; -0.9]
# A visit to station 2, a visit to the shared prior of an authored window, a
# visit to the station itself, which is skipped, and a padding slot.
const VISITS = (; owner=[2, 0, 1, 2], weight=[0.5, 1.0, 2.0, 0.7], active=[true, true, true, false])

# What `station_sweep_term!` returns for station 1 of the bucket at `point`.
function native_station_term(point; focus=1)
    f, rows = NATIVE_FIELD, NATIVE_ROWS
    raw = raw_at(focus, point)
    y = native_values(raw)
    function placed(joint)
        at = copy(joint)
        for k in ROWS
            f.owner[k] > 0 && (at[SECTION.position[k]] = y[k])
        end
        at
    end
    to_values(slope) = [f.owner[k] > 0 ? slope[SECTION.position[k]] : 0.0 for k in ROWS]
    # The focal part: the model at the station's point, the station's own
    # conditionals and the log Jacobian of its map.
    at = copy(TERM_JOINT)
    at[TERM_MODEL.station_entries[:, focus]] = point
    slope = toy_slope(placed(at), focus)
    globals, point_slope, control_slope = slope[TERM_MODEL.global_entries], zeros(length(point)), zeros(cells_of(focus))
    y_gradient = to_values(slope)
    value = toy(placed(at), focus) + BRM._brm_svi_sweep_prior!(y_gradient, globals, f, rows, findall(==(focus), f.owner), y, true)
    value += sum(SECTION.logD[k] for k in ROWS if f.owner[k] == focus)
    for k in ROWS
        BRM._brm_svi_sweep_reverse!(globals, point_slope, control_slope, f, rows, k, j -> raw[j], focus, true,
            y_gradient[k], Float64(f.owner[k] == focus))
    end
    # Each visit adds to `neighbour` and to the slopes in the point and the
    # controls, and nothing to the globals.
    neighbour, unused = 0.0, zeros(length(MAP_GLOBALS))
    for (owner, weight, active) in zip(VISITS.owner, VISITS.weight, VISITS.active)
        active && owner != focus || continue
        density, y_gradient = 0.0, zeros(length(ROWS))
        if owner > 0
            density, y_gradient = toy(placed(TERM_JOINT), owner), to_values(toy_slope(placed(TERM_JOINT), owner))
        end
        density += BRM._brm_svi_sweep_prior!(y_gradient, unused, f, rows, findall(==(owner), f.owner), y, false)
        for k in ROWS
            BRM._brm_svi_sweep_reverse!(unused, point_slope, control_slope, f, rows, k, j -> raw[j], focus, false,
                weight * y_gradient[k], 0.0)
        end
        neighbour += BRM._svi_sweep_objective(density, weight, false, true)[2]
    end
    (; value, globals_slope=globals, point_slope, logits_slope=logit_slopes(control_slope, focus), neighbour)
end

# The term as the fit reads it, with the fields and the bucket's stations held in one state. The stations have no centering
# of their own and no carried prior, so what moves here is the sweep of the fields.
@kernel _swept_stations(tables, sections, model, plan, prior) = begin
    sweeps = map(_field_sweep, tables, sections)
    target = _stations(model, plan, prior)
    term!(; joint, visits, globals, point, station, logits) = begin
        (; value, gradient, neighbour) = station_sweep_term!(sweeps; model, target, joint, visits, globals, point, station,
            logits)
        globals_slope, point_slope, logits_slope = gradient.globals, gradient.point, gradient.logits
        return value, globals_slope, point_slope, logits_slope, neighbour
    end
end
const TERM_TABLES = (; model=TERM_MODEL, plan=nothing, prior=nothing)
# The derivative of the term with the mapped values of fields: a kernel of `station_pull`, as `station_term` calls it.
function swept_pull_slope(; globals, point, station, logits)
    pull = compile_state_transition(_stations, :station_pull, (; TERM_TABLES..., globals, point, station, logits,
        values=nothing, direction=zero(TERM_MODEL.base), sections=(SECTION,), mapped=(zero(SECTION.raw),));
        bindings=(; BOUND.centering_control), outputs=(:pulled,))
    slope = _station_pull_slope(RKM.resolved_kernel(pull); active=(:point, :globals, :logits, :mapped))
    _derivative_call(slope, (:model, :plan, :prior, :globals, :point, :station, :logits, :values, :direction, :sections,
        :mapped), (:value, :slope))
end
function swept_station(point; station=1)
    inputs = (; globals=MAP_GLOBALS, point, station, logits=zeros(cells_of(station)))
    compile_state_transition(_swept_stations, :term!, (; tables=(MAP_FIELD,), sections=(SECTION,), TERM_TABLES...,
        joint=TERM_JOINT, visits=VISITS, inputs...); outputs=(:value, :globals_slope, :point_slope, :logits_slope, :neighbour),
        bindings=(; BOUND..., station_logdensity_slope=toy_station_slope, swept_pull_slope=swept_pull_slope(; inputs...)),
        hints=(; station_logdensity_slope=(0.0, TERM_JOINT),
            swept_pull_slope=(0.0, (; point, inputs.globals, inputs.logits, mapped=(SECTION.raw,)))))
end

# What a step computes before any term, with the section of each field read back. One station, which draws without noise
# at its mean, and the field of `section_fixture`: coordinate 4 of the joint point is the station's, and 5 is retained.
@kernel _prepared_sweeps(readers, tables, sections, models, plans, priors) = begin
    sweeps = map(_field_sweep, tables, sections)
    targets = map(_stations, models, plans, priors)
    step!(; buckets, stations, couplings, draws, section_plans, globals, epsilon, eta) = begin
        (; joint, valid, narrow) = prepare_field_sweeps!(sweeps, readers; buckets, models, stations, couplings, draws, targets,
            plans=section_plans, globals, epsilon, eta)
        return joint, valid, narrow
    end
end
# The values that a centering of the stations reads. No station of this fixture has one.
ReactiveKernels.@kernel no_values(joint) = begin
    total = sum(joint)
end
function prepared_sweeps(fx)
    model = (; base=[zeros(4); -0.7], global_entries=[1, 2, 3], station_entries=fill(4, 1, 1), owners=[1])
    compile_state_transition(_prepared_sweeps, :step!, (; readers=(; offset=zeros(Int, 1), values=zeros(1)),
        tables=(fx.field,), sections=(blank_section(fx.field, fx.plan),), models=(model,), plans=(nothing,), priors=(nothing,),
        buckets=(uncoupled(1),), stations=((; mean=fill(0.9, 1, 1), root=ones(1, 1, 1), logits=fill(0.4, 1, 1)),),
        couplings=(nothing,), draws=((; index=[1], noise=zeros(1, 1)),), section_plans=(fx.plan,), globals=HYPER,
        epsilon=zeros(0), eta=zeros(0)); outputs=(:joint, :valid, :narrow, :sections), bindings=(; BOUND..., model_values=no_values),
        constants=(; buckets=((; structured=false),)), hints=(; row_examples(fx.field, fx.plan)..., all_logits=fx.logits))
end

@testset "piece 10: what a step computes before its terms" begin
    # The joint point holds the global draw, the station's draw and the base value. The section is that of `prepare!`.
    fx = section_fixture()
    control = BRM._svi_centering_control(0.4)
    saved = 0.8 + only(BRM._svi_carried_shift([0.3 -0.2], HYPER[1:2], [0.05, -0.1]))
    s = prepared_sweeps(fx)
    for at in (run!(s), transition!(prepare_julia(s)))
        @test at.valid && at.narrow == 0
        @test at.joint == [HYPER; 0.9; -0.7]
        section = only(at.sections)
        @test section.c ≈ [control, 0.4, control] atol=1e-14
        @test section.raw ≈ [0.9, saved, 0.9] atol=1e-14
        @test section.w ≈ [fx.values[1:end-1] fx.values[1:end-1] zero(fx.values[1:end-1])] atol=2e-10
    end
    # JAX has no translation yet for a `map` over a tuple of tables, which puts the logits of all buckets together.
    @test_skip "the generated JAX of `prepare_field_sweeps!`"
end

@testset "piece 10: the terms of a station" begin
    for (n, point) in enumerate(([0.25, -0.6], [-1.3, 0.8]))
        reference = native_station_term(point)
        on_targets(swept_station(point), "station_$n") do at
            @test at.value ≈ reference.value atol=1e-12
            @test at.globals_slope ≈ reference.globals_slope atol=1e-12
            @test at.point_slope ≈ reference.point_slope atol=1e-12
            @test at.logits_slope ≈ reference.logits_slope atol=1e-12
            @test at.neighbour ≈ reference.neighbour atol=1e-12
        end
    end
end

# ---- Against the hand-written Python --------------------------------------------
#
# Both sides run under `jit` in this process, with BRM's kernels from the same
# generated module. The Python counts from 0, has the pattern of a geometry
# and the row of a section first, and names some tables differently.

const HAND_WRITTEN = let dir = get(ENV, "RKM_SVI_HAND_WRITTEN", joinpath(pkgdir(RKM), "python"))
    all(file -> isfile(joinpath(dir, file)), ("rkm_svi_fields.py", "rkm_svi_sweep.py")) ? dir : nothing
end
hand_written_input(x) = EXT._input(PY.np, x)
python_place(scale) = (; scale.known, scale.floor, place=scale.place - 1)
python_geometry(geometry) = map(permutedims, geometry)

# The packed field with the plan of the global part and, as one group per
# station, the plans of the stations.
function python_packed(fx)
    from_zero(plan) = isnothing(plan) ? nothing : (; plan..., slot=plan.slot .- 1, state=plan.state .- 1,
        parent=plan.parent .- 1, pattern=plan.pattern .- 1, patterns=plan.patterns .- 1)
    group(plan) = isnothing(plan) ? nothing : map(a -> reshape(a, 1, size(a)...), from_zero(plan))
    (; geometry=python_geometry(fx.field.geometry), fx.field.known, fx.field.channels, places=fx.field.places .- 1,
       spatial=python_place(SPATIAL), temporal=python_place(TEMPORAL), shared=from_zero(packed_plan(fx, 0)),
       owners=[group(packed_plan(fx, i)) for i in 1:3])
end
python_rows(fx) = (; pattern=fx.field.pattern .- 1, hyper=fx.field.hyper .- 1, values=nothing,
    geometry=python_geometry(fx.field.geometry), known=nothing, fx.field.channels, places=fx.field.places .- 1,
    spatial=python_place(SPATIAL), temporal=python_place(TEMPORAL), fx.field.count, fx.field.c)
python_row_plan(plan) = (; ids=plan.ids .- 1, parent=permutedims(plan.parent) .- 1, row=plan.row .- 1, plan.active, plan.full,
    plan.scale_only)
function python_section()
    s, retained = SECTION, MAP_FIELD.retained
    # A coordinate that is not retained reads the last retained entry, masked.
    entry = [k > 0 ? k : size(retained.columns, 2) for k in s.kept]
    (; plan=(; parent=permutedims(s.plan.parent) .- 1, mask=permutedims(s.plan.parent_mask), s.plan.active), s.owner,
       slot=s.slot .- 1, pos=s.position .- 1, cell=s.cell .- 1, s.raw, s.c, s.D, s.H, s.logD,
       slopes=(permutedims(retained.columns[:, entry]) .- 1, permutedims(retained.weights[:, entry]), s.kept .> 0),
       w=permutedims(s.w), ell=s.logsd, J=permutedims(s.J, (3, 1, 2)), hyper=MAP_FIELD.hyper .- 1)
end
# The tolerance between the targets of one text (`on_targets`). The head of
# this file says why it is the one for the hand-written Python too.
close_to(generated, hand_written) = isapprox(generated, julia_value(hand_written); atol=2e-11, nans=true)

@testset "generated JAX against the hand-written Python" begin
    if isnothing(HAND_WRITTEN)
        @info "the hand-written rkm_svi_fields.py and rkm_svi_sweep.py are not found: the comparison is skipped"
        @test_skip false
    else
        path = joinpath(GENERATED, "hand_written.py")
        write(path, RKM.jax_kernels(_svi_field_kernels(BRM_KERNELS; sweep=true)), """
import sys
sys.path.insert(0, $(repr(HAND_WRITTEN)))
import jax
import jax.numpy as jnp
from rkm_svi_fields import _law, _readers, contribution
from rkm_svi_sweep import _rows, _map, _prior, _reverse

def packed_term(k, group):
    def evaluate(field, labels, mean, root, draw, patterns, owner, g, z):
        state = (None,) * 7 + (mean, root, None)
        readers, narrow = _readers(k, [{"labels": labels}], [(state, (), ())], [draw], None, None)
        law, valid = _law(k, field, g, patterns)
        value, gg, gz = contribution(k, ([field], [law], readers), group, 0, owner, g, z)
        return value, gg, gz, valid, narrow, readers[0], readers[1]
    return jax.jit(evaluate)

def rows(k):
    return jax.jit(lambda f, plan, g: _rows(k, f, plan, g))

def section_pass(k, share):
    def evaluate(a, focus, z, owner, g, model_slope, logits):
        y, aux = _map(k, a, focus, z)
        density, gy, dh = _prior(k, a, y, owner, share)
        moved = jnp.sum(jnp.where(a["plan"]["active"] & (a["owner"] == owner), a["logD"], 0.))
        gg, gu, gc = _reverse(k, a, aux, gy + model_slope, focus, share, True, jnp.zeros_like(g),
                              jnp.zeros_like(z), jnp.zeros_like(logits))
        return y, density, gy, dh, moved, gg, gu, gc
    return jax.jit(evaluate)
""")
        hand = PY.modules.load_module(path)
        @testset "the term of owner $i, $channels channel(s)" for channels in 1:2, i in 0:3
            fx, generated = packed_fixture(channels), ON_DEVICE["packed_$(channels)_$i"]
            d = length(fx.points[1])
            # The global part has no group. Owner 3 has a group without a plan.
            value, globals_slope, point_slope, valid, narrow, offsets, drawn = hand.packed_term(hand, i == 0 ?
                nothing : i - 1)(hand_written_input(python_packed(fx)), PY.np.array([1, 2]),
                hand_written_input(stack(fx.points)), hand_written_input(stack([Matrix(1.0I, d, d) for _ in 1:2])),
                hand_written_input((; index=[1, -1, 0], noise=zeros(3, d))), hand_written_input(fx.patterns .- 1), i,
                hand_written_input(fx.globals), hand_written_input(point_of(fx, i)))
            @test close_to(generated.value, value)
            @test close_to(generated.globals_slope, globals_slope)
            @test close_to(generated.point_slope, point_slope)
            @test generated.valid == julia_value(valid) && generated.narrow == pyconvert(Int, narrow.item())
            # The Python has one more offset, for what pads, and counts the owners from its second entry.
            @test generated.offset == julia_value(offsets)[2:end]
            @test close_to(generated.drawn, drawn)
        end
        @testset "the rows of a plan, $name" for (name, full, scale_only) in ROW_CASES
            fx, generated = row_fixture(), ON_DEVICE["rows_$name"]
            values, slopes, valid = hand.rows(hand)(hand_written_input(python_rows(fx)),
                hand_written_input(python_row_plan(row_plan(fx, full, scale_only))), hand_written_input(HYPER))
            @test isapprox(generated.values, permutedims(julia_value(values)); atol=2e-11)
            @test isapprox(generated.slopes, permutedims(julia_value(slopes), (2, 3, 1)); atol=2e-11)
            @test generated.valid == julia_value(valid)
        end
        @testset "the map of a section, pass $n" for (n, pass) in enumerate(PASSES)
            generated = ON_DEVICE["pass_$n"]
            results = hand.section_pass(hand, pass.share)(hand_written_input(python_section()), pass.focus,
                hand_written_input(pass.point), pass.owner, hand_written_input(MAP_GLOBALS),
                hand_written_input(MODEL_SLOPE), hand_written_input(zeros(focus_cells(pass))))
            @testset "$name" for (name, result) in zip(PASS_OUTPUTS, results)
                @test close_to(generated[name], result)
            end
        end
    end
end

# ---- A known limit: native allocations ---------------------------------------------

@testset "native allocations of the rows of a plan (a known limit)" begin
    fx = row_fixture()
    prepared = prepare_julia(solved_rows_of(fx, row_plan(fx, true, false)))
    transition!(prepared)
    bytes = @allocated transition!(prepared)
    @info "the rows of three coordinates with their slopes in three hyperparameters, warm" bytes
    # Six derivative calls in comprehensions: three slopes of the factor and
    # three of the one row that is solved. ReactiveKernels has no derivative
    # call in a loop or comprehension of a kernel that allocates nothing yet.
    @test_broken bytes == 0
end
end
