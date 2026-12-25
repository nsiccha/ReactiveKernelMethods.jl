module WarmupLogDensity

# A warm-up given a model's log density, alone or with the model's data. Nobody writes a gradient: the chain is
# that of a black box whose gradient is written here. The interpreter, compiled Julia and an emitted JAX module have the
# density inside, and the data are given to each of them apart from the method, so that one method, one compiled round
# and one module serve every dataset of the model.
using Test, Random, ReactiveKernelMethods
using ReactiveKernels: @kernel, KernelSpec, random_fold
import ReactiveKernelMethods as RKM
import DifferentiationInterface as DI
import Enzyme
import JSON

include(joinpath(@__DIR__, "warmuphmc_targets.jl"))
include(joinpath(@__DIR__, "warmuphmc_rounds.jl"))

const AD = DI.AutoEnzyme()

# A linear regression with standard normal priors. The count and the mean of `y` depend on the data alone.
@kernel regression(parameters, observed) = begin
    n_observed = length(observed.y)
    centre = sum(observed.y) / n_observed
    residual = observed.y .- centre .- observed.x * parameters
    log_posterior = -(sum(abs2, residual) + sum(abs2, parameters)) / 2
    return log_posterior
end
# The same function under names that the chain, the target and a centring frame have for other values.
@kernel misnamed(control, position) = begin
    data = position.y
    gradient = length(data)
    model_position = sum(data) / gradient
    logdensity = data .- model_position .- position.x * control
    log_jacobian = -(sum(abs2, logdensity) + sum(abs2, control)) / 2
    return log_jacobian
end
observations(n) = (; x=[sin(i * j) for i in 1:n, j in 1:3], y=[cos(i) / 2 for i in 1:n])
function posterior(q, observed)
    residual = observed.y .- sum(observed.y) / length(observed.y) .- observed.x * q
    oftype(q[1], -(sum(abs2, residual) + sum(abs2, q)) / 2), oftype.(q, observed.x' * residual .- q)
end
black_box(name=:value_and_gradient) =
    BlackBoxKernel(name; native=NativeBinding((position, control, observed) -> posterior(position, observed)))

# A model without data, as a density and as a black box.
@kernel unit_density(position) = begin
    log_posterior = -sum(abs2, position) / 2
    return log_posterior
end
unit_box() = BlackBoxKernel(:value_and_gradient;
    native=NativeBinding((position, control) -> (-sum(abs2, position) / 2, -position)))

function diagonal(::Type{T}=Float64; data=nothing, target...) where {T}
    settings = (; n_draws=8, n_evaluations=48, recording_target=8, max_tree_depth=3, segment_evaluations=24,
        segment_length=8, key=0)
    prototype = isnothing(data) ? warmuphmc_prototype(T, 3; settings...) : warmuphmc_prototype(T, 3; settings..., data)
    method = warmuphmc_method(; prototype, randomness=warmuphmc_randomness(:stream), target...)
    fresh(; key=17, given...) = warmuphmc_state(method, merge(prototype, NamedTuple(given)); key,
        position=T[0.3, -0.4, 0.2], inverse_mass=T[0.5, 1.0, 1.5])
    (; method, prototype, fresh)
end
# The dense warm-up, whose chains take a second key.
function dense(::Type{T}=Float64; data=nothing, target...) where {T}
    prototype = fixed_dense_prototype(T, 3; warmup=40, n_draws=8, segment_evaluations=40, max_tree_depth=3, key=0, data)
    method = fixed_dense_method(; prototype, randomness=warmuphmc_randomness(:stream), target...)
    fresh(; key=17, given...) = fixed_dense_state(method, merge(prototype, NamedTuple(given)); key,
        sampling_key=random_fold(key, 0), position=T[0.3, -0.4, 0.2], step_size=T(0.4),
        inverse_mass=T[1.5 0.3 0.0; 0.3 1.0 -0.2; 0.0 -0.2 0.8])
    (; method, prototype, fresh)
end
const WARMUPS = (("diagonal", diagonal), ("dense", dense))
function after(state, method, rounds)
    foreach(_ -> run!(state, method.method), 1:rounds)
    values_of(state, method)
end
# One round of compiled Julia from what `state` carries. The target is inside, so the round calls no function.
function compiled_round(method, state)
    start = values_of(state, method)
    prototypes = merge(method.prototypes, NamedTuple{warmuphmc_carried(method)}(start))
    workspace = prepare_julia(round_program(method, method.data), prototypes; method.data)
    Tuple(transition!(workspace, map(destination, start), nothing; inputs=(start..., read!(state, :data))))
end

@testset "a log density gives the chain of a black box of its function: $label" for (label, density, box, data) in (
        ("without data", unit_density, unit_box(), nothing),
        ("with data", regression, black_box(), observations(6)),
        ("under the chain's own names", misnamed, black_box(), observations(6)),
        ("as a pure kernel", PureKernel(regression; have=(:parameters, :observed), want=:log_posterior), black_box(),
            observations(6)),
        ("with a named result", PureKernel(regression; have=(:parameters, :observed), want=(; lp=:log_posterior)),
            black_box(), observations(6)))
    own, called = diagonal(; data, logdensity=density, ad_backend=AD), diagonal(; data, value_and_gradient=box)
    names = warmuphmc_carried(own.method)
    @test names == warmuphmc_carried(called.method)
    a = own.fresh()
    @test isempty(disagreeing(names, after(a, own.method, 3), after(called.fresh(), called.method, 3)))
    # The rounds held whole transitions.
    @test read!(a, :transitions) > 5
    # The host is asked for no function in a round.
    @test isempty(resolved_kernel_sites(round_program(own.method, own.method.data)))
end

@testset "a fit of the dense warm-up is that of a black box: $label" for (label, density, box, data) in (
        ("without data", unit_density, unit_box(), nothing),
        ("with data", regression, black_box(), observations(6)))
    own, called = dense(; data, logdensity=density, ad_backend=AD), dense(; data, value_and_gradient=box)
    names = warmuphmc_carried(own.method)
    @test names == warmuphmc_carried(called.method)
    @test isempty(resolved_kernel_sites(round_program(own.method, own.method.data)))
    # Both chains run to their last draw, through the round that gives them one metric and one step size.
    fits = map((own, called)) do one
        states = [one.fresh(), one.fresh(; key=18)]
        run!(states, one.method)
        map(state -> values_of(state, one.method), states)
    end
    @test all(chain -> chain[findfirst(==(:draw_index), names)] == 8, first(fits))
    @test all(isempty, map((a, b) -> disagreeing(names, a, b), fits...))
end

@testset "a chain in single precision with data in double precision: $label" for (label, build) in WARMUPS
    data = observations(6)
    own, called = build(Float32; data, logdensity=regression, ad_backend=AD),
        build(Float32; data, value_and_gradient=black_box())
    a = own.fresh()
    @test isempty(disagreeing(warmuphmc_carried(own.method), after(a, own.method, 1),
        after(called.fresh(), called.method, 1)))
    @test read!(a, :logdensity) isa Float32 && read!(a, :gradient) isa Vector{Float32}
end

@testset "the data are no part of what a chain carries: $label" for (label, build) in WARMUPS
    data = observations(6)
    (; method, prototype, fresh) = build(; data, logdensity=regression, ad_backend=AD)
    @test method.data == [:data]
    @test last(keys(prototype)) === :data
    @test :data ∉ warmuphmc_carried(method)
    @test all(entry -> entry.name != "data", warmuphmc_state_spec(method, prototype))
    # A chain's state holds the caller's arrays, and a copy of every other input.
    state = fresh()
    @test read!(state, :data) === data
    @test read!(state, :draws) == prototype.draws && read!(state, :draws) !== prototype.draws
    # A method without data has none, and its prototype no field for them.
    plain = build(; logdensity=unit_density, ad_backend=AD)
    @test isempty(plain.method.data) && !haskey(plain.prototype, :data)
    # Data of another kind are no start of a chain.
    @test occursin("`data.y` holds Int64 values, which `Float64.(values)` converts, and Float64 values in the data " *
        "that the method was built with", refusal(() -> fresh(; data=(; data.x, y=ones(Int, 6)))))
end

@testset "one method and one compiled round for every dataset: $label" for (label, build) in WARMUPS
    first_data, second_data = observations(6), observations(9)
    (; method, fresh) = build(; data=first_data, logdensity=regression, ad_backend=AD)
    names = warmuphmc_carried(method)
    program = round_program(method, method.data)
    @test program.inputs == (names..., :data)
    start = values_of(fresh(), method)
    prototypes = merge(method.prototypes, NamedTuple{names}(start))
    workspace = prepare_julia(program, prototypes; method.data)
    results = map((first_data, second_data)) do data
        compiled = transition!(workspace, map(destination, start), nothing; inputs=(start..., data))
        interpreted = after(fresh(; data), method, 1)
        @test isempty(disagreeing(names, Tuple(compiled), interpreted))
        # The interpreter's chain is that of the model with this dataset.
        called = build(; data, value_and_gradient=black_box())
        @test isempty(disagreeing(names, interpreted, after(called.fresh(), called.method, 1)))
        interpreted
    end
    @test !isempty(disagreeing(names, results...))
    # So is that of a black box, which is given the data as its third argument.
    called = build(; data=first_data, value_and_gradient=black_box())
    @test isempty(disagreeing(names, after(called.fresh(; data=second_data), called.method, 1), results[2]))
end

# Counts with a log-linear rate: the data hold integers beside floating-point numbers.
@kernel count_density(parameters, observed) = begin
    log_rate = observed.x * parameters
    log_posterior = sum(observed.counts .* log_rate .- exp.(log_rate)) - sum(abs2, parameters) / 2
    return log_posterior
end
counts(n) = (; observations(n).x, counts=[mod(i, 3) for i in 1:n])
# Its running sum depends on the data alone, so a module computes it once, on the host.
@kernel running_density(parameters, observed) = begin
    passed = cumsum(observed.counts)
    log_posterior = -sum(abs2, observed.x * parameters .- passed) / 2
    return log_posterior
end

# A fraction where the model counts would be an integer after a cast, 1.5 the count 1. No form of the method casts it.
@testset "data of another kind are refused by the name of their entry" begin
    data = counts(6)
    (; method, prototype, fresh) = diagonal(; data, logdensity=count_density, ad_backend=AD)
    start = values_of(fresh(), method)
    workspace = prepare_julia(round_program(method, method.data),
        merge(method.prototypes, NamedTuple{warmuphmc_carried(method)}(start)); method.data)
    compiled(other) = transition!(workspace, map(destination, start), nothing; inputs=(start..., other))
    for (other, words) in (
            ((; data.x, counts=[1.5; data.counts[2:end]]), "`data.counts` holds Float64 values, and Int64 values"),
            ((; x=round.(Int, data.x), data.counts),
                "`data.x` holds Int64 values, which `Float64.(values)` converts, and Float64 values"),
            ((; x=Float32.(data.x), data.counts),
                "`data.x` holds Float32 values, which `Float64.(values)` converts, and Float64 values"),
            ((; x=data.x[:, 1], data.counts), "`data.x` has 1 axis, and 2 axes"),
            ((; data.x, counts=1), "`data.counts` is of type Int64, and of type Vector{Int64}"),
            ((; data.x, y=data.counts), "`data` has the fields (x, y), and (x, counts)"),
            ((; data.x), "`data` has the fields (x), and (x, counts)"),
            ((; data..., weights=ones(6)), "`data` has the fields (x, counts, weights), and (x, counts)"),
            ((; data.counts, data.x), "`data` has the fields (counts, x), and (x, counts)"),
            ((data.x, data.counts), "`data` is of type Tuple{Matrix{Float64}, Vector{Int64}}, and of type"))
        text = refusal(() -> fresh(; data=other))
        @test occursin(words, text) && occursin("in the data that the method was built with", text)
        # A compiled round refuses them in the same words.
        @test refusal(() -> compiled(other)) == text
    end
    # Another length is another dataset of the same model.
    longer = counts(9)
    @test isempty(disagreeing(warmuphmc_carried(method), Tuple(compiled(longer)),
        after(fresh(; data=longer), method, 1)))
    # A batch asks every chain: data that are equal as numbers may be of another kind.
    floating = fresh(; key=18)
    assign!(floating, :data, (; data.x, counts=Float64.(data.counts)))
    @test isequal(read!(floating, :data), data)
    @test occursin("`data.counts` holds Float64 values", refusal(() -> quorum_state([fresh(), floating], method)))
end

# What the interpreter and an emitted module ask of the data, for examples of every form that a record of data has.
struct Span
    start::Float64
    count::Int
end
struct Recorded
    values::AbstractArray{Int}
end
struct Tree
    value::Int
    children::Vector{Tree}
end
@testset "what sets data apart from an example" begin
    fault(example, value) = RKM._data_fault("d", example, value)
    @test isnothing(fault(1.5, 2.5)) && isnothing(fault([1.5], Float64[])) && isnothing(fault("a", "b"))
    @test isnothing(fault([1.5], view([1.5, 2.5], 1:1)))
    # An integer becomes a floating-point number, and not the other way round.
    @test fault(1.5, 2) == "`d` is of type Int64, which `Float64(value)` converts, and of type Float64"
    @test fault(2, 1.5) == "`d` is of type Float64, and of type Int64"
    @test isnothing(fault((1, [2.0]), (3, [4.0, 5.0])))
    @test fault((1, [2.0]), (3,)) == "`d` has 1 entry, and 2 entries"
    @test fault((1, [2.0]), (3, [4])) ==
        "`d[2]` holds Int64 values, which `Float64.(values)` converts, and Float64 values"
    @test fault((; a=(; b=[true])), (; a=(; b=[1]))) == "`d.a.b` holds Int64 values, and Bool values"
    # Rows of different lengths.
    @test isnothing(fault([[1.0], [2.0, 3.0]], [[4.0]]))
    @test fault([[1.0]], [[1]]) == "`d` holds Vector{Int64} values, and Vector{Float64} values"
    # The same examples as an emitted module knows them.
    kind(example) = RKM._data_kind(typeof(example))
    @test kind(1.5) == "(\"numbers\", \"float64\", 0)"
    @test kind(UInt8[1;;]) == "(\"numbers\", \"uint8\", 2)"
    @test kind([true]) == "(\"numbers\", \"bool\", 1)"
    @test kind([1.0im]) == "(\"numbers\", \"complex128\", 1)"
    @test kind([[1.0]]) == "(\"rows\", (\"numbers\", \"float64\", 1))"
    @test kind((; a=1)) == "(\"record\", ((\"a\", (\"numbers\", \"int64\", 0)),))"
    @test kind(("c", 2.0f0)) == "(\"tuple\", ((\"any\",), (\"numbers\", \"float32\", 0),))"
    @test kind((;)) == "(\"record\", ())"
    # ReactiveKernels casts the fields of a struct as it does those of a named tuple.
    @test kind(Span(0.5, 2)) ==
        "(\"struct\", ((\"start\", (\"numbers\", \"float64\", 0)), (\"count\", (\"numbers\", \"int64\", 0)),))"
    @test kind([Span(0.5, 2)]) == "(\"rows\", $(kind(Span(0.5, 2))))"
    # A field declared without its number of axes has numbers of a known type.
    @test kind(Recorded([1])) == "(\"struct\", ((\"values\", (\"numbers\", \"int64\", None)),))"
    # A struct among its own fields has no last entry: a plain method asks it once, and a warm-up's module refuses it.
    @test kind(Tree(1, [])) ==
        "(\"struct\", ((\"value\", (\"numbers\", \"int64\", 0)), (\"children\", (\"rows\", (\"any\",))),))"
    inside(example) = RKM._data_in_itself("d", typeof(example))
    @test inside((; a=1, b=(2, Tree(1, [])))) == "d.b[2].children"
    @test isnothing(inside((; a=Span(0.5, 2), b=[Span(0.5, 2)], c=[[1.0]], label="a")))
    (; method) = diagonal(; data=(; observations(6)..., tree=Tree(1, [])), value_and_gradient=black_box())
    @test occursin("`data.tree.children` in the data holds a struct that is among its own fields", refusal(() ->
        jax_source(method, warmuphmc_carried(method))))
    # A module in single precision holds every other floating-point number as `Float32`, whatever JAX's mode is.
    single(example) = RKM._data_kind(typeof(example), Float32)
    @test single([1.5]) == "(\"numbers\", \"float64\", 1, \"float32\")"
    @test single((; a=1.0im, b=[1])) == "(\"record\", ((\"a\", (\"numbers\", \"complex128\", 0, \"complex64\")), " *
        "(\"b\", (\"numbers\", \"int64\", 1)),))"
    @test single([1.5f0]) == kind([1.5f0]) == "(\"numbers\", \"float32\", 1)"
    @test kind(Real[1]) == kind(["a"]) == kind('a') == kind(big"1.0") == "(\"any\",)"
    # ReactiveKernels casts every other integer to 64 bits.
    @test kind(Int128[1]) == kind(Integer[1]) == "(\"numbers\", \"int64\", 1)"
    @test RKM._data_kind(Integer) == "(\"numbers\", \"int64\", 0)" && kind(Union{}[]) == "(\"any\",)"
end

@testset "the chains of a quorum have one dataset" begin
    data = observations(6)
    (; method, fresh) = diagonal(; data, logdensity=regression, ad_backend=AD)
    @test quorum_state([fresh(), fresh(; key=18)], method) isa QuorumState
    # Equal data in other arrays are the same dataset.
    @test quorum_state([fresh(), fresh(; key=18, data=deepcopy(data))], method) isa QuorumState
    @test occursin("the chains of a batch have the same data", refusal(() ->
        quorum_state([fresh(), fresh(; key=18, data=observations(9))], method)))
end

# What a chain carries, in the form of `warmuphmc_state_spec`: a module in JAX starts from one of these and ends at
# another.
snapshot(state, method) = (; position=copy(read!(state, :position)), inverse_mass=copy(read!(state, :inverse_mass)),
    spec=[(; name=String(name), RKM._whmc_spec_value(value)...)
        for (name, value) in zip(warmuphmc_carried(method), values_of(state, method))])
function in_jax(write_files)
    haskey(ENV, "RK_JAX_PYTHON") ||
        return @test_skip "set RK_JAX_PYTHON to run rounds of a JAX module that is given its data"
    mktempdir() do directory
        write_files(directory)
        script = joinpath(@__DIR__, "warmuphmc_log_density.py")
        environment = merge(ENV, Dict("JAX_PLATFORMS" => "cpu",
            "PYTHONPATH" => joinpath(pkgdir(ReactiveKernelMethods), "python")))
        @test success(pipeline(setenv(`$(ENV["RK_JAX_PYTHON"]) $script $directory`, environment); stdout, stderr))
    end
end
# One emitted module goes, with the data of each case, from the interpreter's values `start` to its values `stop`: by a
# move into a new frame where `move` says so, and by `rounds` rounds. A case with `thresholds` is a fit, with a value of
# each for every chain, and goes to the end of its quorum.
rounds_in_jax(method, cases...) = in_jax() do directory
    write(joinpath(directory, "interpreted.py"), emitted(method))
    write(joinpath(directory, "interpreted.json"), JSON.json(collect(cases)))
end
emitted(method) = jax_source(method, warmuphmc_carried(method))
# A matrix as Python reads it, by its rows.
in_rows(data) = (; x=[collect(row) for row in eachrow(data.x)], data.y)

# A fit in JAX runs the step that gives its chains one metric and one step size, which a chain's own rounds do not.
@testset "the dense warm-up in JAX: rounds with the data of two fits, and a whole fit" begin
    (; method, fresh) = dense(; data=observations(6), logdensity=regression, ad_backend=AD)
    cases = map((observations(6), observations(9))) do data
        state = fresh(; data)
        start = snapshot(state, method)
        foreach(_ -> run!(state, method.method), 1:3)
        @test read!(state, :transitions) > 5
        (; data=in_rows(data), start, stop=snapshot(state, method), rounds=3, move=false)
    end
    @test first(cases).stop.position != last(cases).stop.position
    data = observations(9)
    states = [fresh(; data), fresh(; data, key=18)]
    starts = map(state -> snapshot(state, method), states)
    # With a limit, here and in JAX: without the shared step no chain would ever sample, and the fit would have no end.
    quorum = advance!(quorum_state(states, method), 100)
    @test quorum.finished
    stops = map(state -> snapshot(state, method), states)
    @test all(state -> read!(state, :draw_index) == 8, states)
    @test first(starts).inverse_mass != first(stops).inverse_mass == last(stops).inverse_mass
    rounds_in_jax(method, cases...,
        (; data=in_rows(data), start=starts, stop=stops, quorum.rounds, quorum.min_completed, quorum.thresholds))
end

# The one-cell funnel in the model's coordinates, with its observation as the data. `_one_cell_sampler` is the same
# density and its gradient in the sampler's frame.
@kernel one_cell_density(x, observed) = begin
    residual = observed.y - x[2] - exp(x[3]) * x[1]
    log_posterior = -sum(abs2, x) / 2 - residual^2 / (2 * observed.sigma^2)
    return log_posterior
end
one_cell_data(m) = (; m.y, m.sigma)
one_cell_box() = BlackBoxKernel(:value_and_gradient;
    native=NativeBinding((q, control, observed) -> _one_cell_sampler(observed, q, control[1])))

@testset "a density in the model's coordinates under a fixed centring frame" begin
    m = OneCellFunnel(1.5, 0.5)
    settings = (; n_cells=1, control=[0.4], n_draws=8, n_evaluations=48, recording_target=8, max_tree_depth=3,
        segment_evaluations=24, segment_length=8, key=0)
    to_model, randomness = one_cell_kernels().map, warmuphmc_randomness(:stream)
    chain(prototype; target...) = (method = warmuphmc_method(; prototype, to_model, randomness, target...);
        (method, warmuphmc_state(method, prototype; key=17, position=[0.3, -0.4, 0.2], inverse_mass=[0.5, 1.0, 1.5])))
    plain, state = chain(warmuphmc_prototype(Float64, 3; settings...); value_and_gradient=one_cell_target(m))
    names, reference = warmuphmc_carried(plain), after(state, plain, 3)
    data = warmuphmc_prototype(Float64, 3; settings..., data=one_cell_data(m))
    for target in ((; logdensity=one_cell_density, ad_backend=AD), (; value_and_gradient=one_cell_box()))
        method, state = chain(data; target...)
        @test warmuphmc_carried(method) == names
        @test isempty(disagreeing(names, after(state, method, 3), reference))
    end
    # Compiled Julia maps the position, adds the log Jacobian and differentiates the whole as the interpreter does.
    method, state = chain(data; logdensity=one_cell_density, ad_backend=AD)
    compiled, first_state = compiled_round(method, state), snapshot(state, method)
    @test isempty(disagreeing(names, compiled, after(state, method, 1)))
    @test read!(state, :transitions) > 0 && read!(state, :control) == [0.4]
    foreach(_ -> run!(state, method.method), 1:2)
    rounds_in_jax(method,
        (; data=one_cell_data(m), start=first_state, stop=snapshot(state, method), rounds=3, move=false))
end

# The chain evaluates its target at its current point when it moves into a new frame. Every chain here makes the same
# move: from what one chain carried when it had chosen new controls.
@testset "a density in the model's coordinates when a chain changes its centring" begin
    m = OneCellFunnel(1.5, 0.05)
    settings = (; n_cells=1, control=[0.0], centering=:adapt, indices=[1], n_draws=300, segment_evaluations=1, key=0)
    centering, randomness = one_cell_kernels(), warmuphmc_randomness(:stream)
    chain(prototype; target...) = (method = warmuphmc_method(; prototype, centering, randomness, ad_backend=AD,
            target...);
        (method, warmuphmc_state(method, prototype; key=1, position=0.5 .* randn(Xoshiro(1), 3),
            inverse_mass=ones(3))))
    plain, state = chain(warmuphmc_prototype(Float64, 3; settings...); value_and_gradient=one_cell_target(m))
    names = warmuphmc_carried(plain)
    for _ in 1:400_000
        run!(state, plain.method)
        (read!(state, :transport_pending) || read!(state, :phase) > 3) && break
    end
    @test read!(state, :transport_pending)
    chosen = values_of(state, plain)
    RKM._between!(state, plain)
    @test read!(state, :centering_updates) == 1
    data = warmuphmc_prototype(Float64, 3; settings..., data=one_cell_data(m))
    for target in ((; logdensity=one_cell_density), (; value_and_gradient=one_cell_box()))
        method, moved = chain(data; target...)
        @test warmuphmc_carried(method) == names
        foreach((name, value) -> assign!(moved, name, deepcopy(value)), names, chosen)
        RKM._between!(moved, method)
        @test isempty(disagreeing(names, values_of(moved, method), values_of(state, plain)))
        # The move and the round that follows it read the data in the emitted module too.
        source = jax_source(method, names)
        @test occursin("_between.prepare_data(data)", source)
    end
    # The round after the move, in the new frame: as compiled Julia, and with the move in JAX.
    method, moved = chain(data; logdensity=one_cell_density)
    foreach((name, value) -> assign!(moved, name, deepcopy(value)), names, chosen)
    assign!(moved, :segment_evaluations, 64)
    before = snapshot(moved, method)
    RKM._between!(moved, method)
    @test !iszero(read!(moved, :control))
    compiled, evaluations = compiled_round(method, moved), read!(moved, :evaluations)
    @test isempty(disagreeing(names, compiled, after(moved, method, 1)))
    @test read!(moved, :evaluations) > evaluations
    rounds_in_jax(method,
        (; data=one_cell_data(m), start=before, stop=snapshot(moved, method), rounds=1, move=true))
end

@testset "what a log density is refused for" begin
    data = observations(6)
    density = (; logdensity=regression, ad_backend=AD)
    for (builder, build) in (("warmuphmc_method", diagonal), ("fixed_dense_method", dense))
        either = "give `$builder` its target as `value_and_gradient` or as `logdensity`"
        @test occursin(either, refusal(() -> build()))
        @test occursin(either, refusal(() -> build(; data, density..., value_and_gradient=black_box())))
        @test occursin("name the backend that differentiates `logdensity`", refusal(() ->
            build(; data, logdensity=regression)))
        # What is no backend, as a name or the module of the package that differentiates, is refused where the keyword
        # is taken, by what was given. It came back as a method error of the package that builds the derivative.
        for (wrong, shown) in ((:enzyme, "`:enzyme`, a `Symbol`"), (Enzyme, "`Enzyme`, a `Module`"))
            @test occursin("`ad_backend` is a DifferentiationInterface backend, as in `ad_backend=AutoEnzyme()` " *
                "after `using DifferentiationInterface, Enzyme`; this call gives $shown", refusal(() ->
                build(; data, logdensity=regression, ad_backend=wrong)))
        end
        # The model and the prototype agree about the data.
        @test occursin("takes the position alone, because the prototype has no `data`",
            refusal(() -> build(; density...)))
        @test occursin("takes the position and the prototype's `data`, in this order", refusal(() ->
            build(; data, logdensity=unit_density, ad_backend=AD)))
    end
    @kernel two_results(position) = begin
        first_part = sum(position)
        second_part = sum(abs2, position)
        return first_part, second_part
    end
    @test occursin("returns the log density alone", refusal(() -> diagonal(; logdensity=two_results, ad_backend=AD)))
    @kernel typed_density(position::Vector{Float64}) = begin
        log_posterior = -sum(abs2, position) / 2
        return log_posterior
    end
    @test diagonal(; logdensity=typed_density, ad_backend=AD).method isa QuorumMethod
    @test occursin("declares its input `position` as Vector{Float64}, and a chain of this prototype gives it a " *
        "Vector{Float32}", refusal(() -> diagonal(Float32; logdensity=typed_density, ad_backend=AD)))
    # A kernel that brings its own gradient takes the data as its third input.
    @kernel own_gradient(position, control, observed) = begin
        residual = observed.y .- observed.x * position
        logdensity = -sum(abs2, residual) / 2
        gradient = transpose(observed.x) * residual
    end
    kernel(have) = PureKernel(own_gradient; have, want=(:logdensity, :gradient))
    @test diagonal(; data, value_and_gradient=kernel((:position, :control, :observed))).method isa QuorumMethod
    # One that forgot its gradient is told so, by what the build knows of the data.
    @kernel no_gradient(position, control, observed) = begin
        return -sum(abs2, observed.y .- observed.x * position) / 2
    end
    text = refusal(() -> diagonal(; data, value_and_gradient=no_gradient))
    @test occursin("takes the position, the centring controls and the prototype's `data`", text)
    @test occursin("returns one number: the gradient is missing", text)
    # Its names are its own, as those of a log density are.
    @kernel own_names(data, q, observed) = begin
        residual = observed.y .- observed.x * data
        logdensity = -sum(abs2, residual) / 2
        gradient = transpose(observed.x) * residual
        return logdensity, gradient
    end
    @test diagonal(; data, value_and_gradient=own_names).method isa QuorumMethod
    @kernel unit_gradient(position, control) = begin
        logdensity = -sum(abs2, position) / 2
        gradient = -position
    end
    @test occursin("takes the position, the centring controls and the prototype's `data` and returns the log density " *
        "and its gradient, each in this order", refusal(() -> diagonal(; data,
            value_and_gradient=PureKernel(unit_gradient; have=(:position, :control), want=(:logdensity, :gradient)))))
    @test occursin("each in this order", refusal(() ->
        diagonal(; data, value_and_gradient=kernel((:position, :observed, :control)))))
    @test occursin("takes the position and the centring controls and returns the log density and its gradient, each " *
        "in this order", refusal(() -> diagonal(; value_and_gradient=kernel((:position, :control, :observed)))))
    # A prototype without the data of its method gives no chain.
    (; method, prototype) = diagonal(; data, density...)
    @test occursin("the prototype has no `data`", refusal(() -> warmuphmc_state(method,
        Base.structdiff(prototype, (; data)); key=17, position=zeros(3), inverse_mass=ones(3))))
end

# The centring frame is checked before the target, and its answers show a call. A caller who gave a log density is
# shown `logdensity` there with its backend, and not `value_and_gradient`, which they do not have. A call with
# neither keyword, or with both, is told what the refusal that it would meet next says. The sentence names the call
# that was refused, because the answer may have just shown another call, which has a target. Every answer comes
# before a target is read.
@testset "the answers of the centring frame show the target that the caller gave" begin
    m, k = OneCellFunnel(1.5, 0.5), one_cell_kernels()
    data = one_cell_data(m)
    fixed = warmuphmc_prototype(Float64, 3; n_cells=1, control=[0.4], data)
    adapt = warmuphmc_prototype(Float64, 3; n_cells=1, control=[0.4], centering=:adapt, indices=[1], data)
    plain = warmuphmc_prototype(Float64, 3; data)
    answer(prototype; given...) = refusal(() -> warmuphmc_method(; prototype, given...))
    density, box = (; logdensity=one_cell_density), (; value_and_gradient=one_cell_box())
    loaded = "as in `ad_backend=AutoEnzyme()` after `using DifferentiationInterface, Enzyme`"
    backend = "`ad_backend` the backend that differentiates the log density, $loaded"
    either = ". Give `warmuphmc_method` its target as `value_and_gradient` or as `logdensity`, "
    neither, both = either * "and the call that was refused has neither", either * "and not as both"
    one_target(text) = !occursin("its target as", text)

    # A keyword that the frame replaced: each kind of prototype, with each target.
    old = (; score=nothing)
    text = answer(adapt; density..., old...)
    @test occursin("`warmuphmc_method(; logdensity, prototype, centering=k, ad_backend)`", text)
    @test endswith(text, "the backend that differentiates the log density and the frame's maps, $loaded")
    @test !occursin("value_and_gradient", text)
    text = answer(adapt; box..., old...)
    @test occursin("`warmuphmc_method(; value_and_gradient, prototype, centering=k, ad_backend)`", text)
    @test endswith(text, "the backend that differentiates the frame's maps, $loaded")
    @test !occursin("logdensity", text)
    text = answer(fixed; density..., to_model=k.map, old...)
    @test occursin("`warmuphmc_method(; logdensity, ad_backend, prototype, to_model=k.map)`", text)
    @test endswith(text, "returns, and $backend")
    @test !occursin("value_and_gradient", text)
    text = answer(fixed; box..., to_model=k.map, old...)
    @test occursin("`warmuphmc_method(; value_and_gradient, prototype, to_model=k.map)`", text)
    @test endswith(text, "returns") && !occursin("logdensity", text) && !occursin("ad_backend", text)
    text = answer(plain; density..., old...)
    @test endswith(text, "takes no frame: `warmuphmc_method(; logdensity, ad_backend, prototype)`, with $backend")
    @test !occursin("value_and_gradient", text)
    text = answer(plain; box..., old...)
    @test endswith(text, "takes no frame: `warmuphmc_method(; value_and_gradient, prototype)`")
    @test !occursin("logdensity", text)
    # A call without a target is shown the first keyword and told of both. One with both is shown the log density.
    for prototype in (adapt, fixed, plain)
        text = answer(prototype; old...)
        @test occursin("`warmuphmc_method(; value_and_gradient, prototype", text) && endswith(text, neither)
        text = answer(prototype; density..., box..., old...)
        @test occursin("`warmuphmc_method(; logdensity, ", text) && endswith(text, both)
    end

    # A missing frame, for a prototype that adapts: the backend differentiates the log density too.
    text = answer(adapt; density...)
    @test endswith(text,
        "the backend that differentiates the log density and the frame's maps as `ad_backend`, $loaded")
    @test one_target(text) && !occursin("value_and_gradient", text)
    text = answer(adapt; box...)
    @test endswith(text, "returns, and the backend that differentiates the frame's maps as `ad_backend`, $loaded")
    @test one_target(text) && !occursin("logdensity", text)
    @test endswith(answer(adapt), neither)
    @test endswith(answer(adapt; density..., box...), both)

    # A frame given to a prototype without centring cells.
    text = answer(plain; density..., centering=k)
    @test endswith(text, "takes neither `centering` nor `to_model`: " *
        "`warmuphmc_method(; logdensity, ad_backend, prototype)`, with $backend")
    @test !occursin("value_and_gradient", text)
    text = answer(plain; box..., centering=k)
    @test endswith(text,
        "takes neither `centering` nor `to_model`: `warmuphmc_method(; value_and_gradient, prototype)`")
    @test !occursin("logdensity", text)
    @test endswith(answer(plain; centering=k), "`warmuphmc_method(; value_and_gradient, prototype)`" * neither)
    @test endswith(answer(plain; density..., box..., centering=k), both)
end

@kernel weighted_tick(clock, weights) = begin
    next_clock = clock + length(weights)
end
@kernel weighted_summary(clock) = begin
    summary = [ifelse(clock >= 2, 4.0, 1.0), 0.5, 0.0, 0.0, 0.1, 1.0, 1.0, NaN, NaN]
end
# Rows that two programs of the module read, the round and the summary.
@traceable row_count(rows) = length(rows)
@kernel grouped_tick(clock, rows) = begin
    next_clock = clock + row_count(rows)
end
@kernel grouped_summary(clock, rows) = begin
    summary = [ifelse(clock >= row_count(rows), 4.0, 1.0), 0.5, 0.0, 0.0, 0.1, 1.0, 1.0, NaN, NaN]
end
function grouped_method()
    types = (; clock=Int, rows=Vector{Vector{Int}})
    summary = PureKernel(grouped_summary; have=(:clock, :rows), want=:summary, types)
    tick = PureKernel(grouped_tick; have=(:clock, :rows), want=:next_clock, types)
    graph = MethodGraph([Quantity(:clock), Quantity(:rows), Quantity(:summary, (:clock, :rows), summary),
        Quantity(:verdict)])
    QuorumMethod(MethodSpec(graph, Transition(:clock, tick, (:clock, :rows))), RKM._centering_admission(Float64);
        summary=:summary, verdict=:verdict, phases=CENTERING_PHASES, statuses=CENTERING_STATUSES, data=(:rows,))
end
@testset "what a quorum method takes as data" begin
    summary = PureKernel(weighted_summary; have=(:clock,), want=:summary, types=(; clock=Int))
    tick = PureKernel(weighted_tick; have=(:clock, :weights), want=:next_clock,
        types=(; clock=Int, weights=Vector{Float64}))
    graph = MethodGraph([Quantity(:clock), Quantity(:weights), Quantity(:summary, (:clock,), summary),
        Quantity(:verdict)])
    build(; options...) = QuorumMethod(MethodSpec(graph, Transition(:clock, tick, (:clock, :weights))),
        RKM._centering_admission(Float64); summary=:summary, verdict=:verdict, phases=CENTERING_PHASES,
        statuses=CENTERING_STATUSES, options...)
    @test isempty(build().data)
    @test build(; data=(:weights,)).data == [:weights]
    @test build(; data=:weights).data == [:weights]
    @test occursin("must be a source quantity", refusal(() -> build(; data=(:summary,))))
    @test occursin("each chain's own", refusal(() -> build(; data=(:verdict,))))
    @test occursin("the round writes clock, and data stays the same for a whole run",
        refusal(() -> build(; data=(:clock,))))
    @test occursin("named once", refusal(() -> build(; data=(:weights, :weights))))
    @test occursin("is not `common` too", refusal(() -> build(; data=(:weights,), common=(:weights,))))
    # A module that reads the data says so, and one of a method without data has nothing new.
    source = jax_source(build(; data=(:weights,)), (:clock, :verdict))
    @test occursin("DATA = (\"weights\",)", source) && occursin("def prepare_data(weights):", source)
    @test !occursin("prepare_data", jax_source(build(), (:clock, :weights, :verdict)))
    # Without an example of the data the module asks for what its programs cast, once for all of them.
    asked = "_check_data(\"rows\", rows, (\"rows\", (\"numbers\", \"int64\", 1)), strict=False)"
    grouped = jax_source(grouped_method(), (:clock, :verdict))
    @test count("def _check_data(", grouped) == 1 && count(asked, grouped) == 1
    @test count("def prepare_data(rows):", grouped) == 3
    @test occursin("is given to the module once", refusal(() ->
        jax_source(build(; data=(:weights,)), (:clock, :weights, :verdict))))
    # The module that keeps a flag beside every value has no place for them.
    @test occursin("jax_source(method, carried)", refusal(() -> jax_source(build(; data=(:weights,)))))
end

@testset "a module with a log density inside takes the data" begin
    data = observations(6)
    own, called = diagonal(; data, logdensity=regression, ad_backend=AD), diagonal(; data, value_and_gradient=black_box())
    inside, bound = emitted(own.method), emitted(called.method)
    @test endswith(inside, "\nTARGET_BINDING = None\n") && !occursin("TARGET_BINDING", bound)
    @test occursin("jax.value_and_grad", inside)
    @test all(source -> occursin("DATA = (\"data\",)", source) && occursin("def prepare_data(data):", source),
        (inside, bound))
    # The module knows the kind of its data: the entries, their types and their numbers of axes.
    @test all(source -> occursin("_check_data(\"data\", data, (\"record\", ((\"x\", (\"numbers\", \"float64\", 2)), " *
        "(\"y\", (\"numbers\", \"float64\", 1)),)))", source), (inside, bound))
    # It asks what it was given, and hands on what each of its programs computed of that when it is asked, too.
    # Each program has a `prepare_data(data)`, and the module one over them. ReactiveKernels writes a type at the name.
    @test all(source -> count("return _check_handed({", source) == count("def prepare_data(data):", source) - 1 > 0,
        (inside, bound))
    @test occursin("(\"x\", (\"numbers\", \"float64\", 2, \"float32\"))",
        emitted(diagonal(Float32; data, logdensity=regression, ad_backend=AD).method))
    # `bind(data=…)` gives the module its data, so a black box has another name.
    @test occursin("`bind` takes the data as `data`", refusal(() ->
        emitted(diagonal(; data, value_and_gradient=black_box(:data)).method)))
    # Without data a module has no word of them.
    @test !occursin("prepare_data", emitted(diagonal(; logdensity=unit_density, ad_backend=AD).method))
end

@testset "rounds in JAX with the data of two fits" begin
    in_jax() do directory
        data = observations(6)
        (; method, prototype) = diagonal(; data, logdensity=regression, ad_backend=AD)
        write(joinpath(directory, "density.py"), emitted(method))
        write(joinpath(directory, "black_box.py"), emitted(diagonal(; data, value_and_gradient=black_box()).method))
        write(joinpath(directory, "spec.json"), JSON.json(warmuphmc_state_spec(method, prototype)))
        write(joinpath(directory, "data.json"), JSON.json([in_rows(data), in_rows(observations(9))]))
    end
end

@testset "a JAX module refuses data of another kind" begin
    in_jax() do directory
        data = counts(6)
        write(joinpath(directory, "counts.py"), emitted(diagonal(; data, logdensity=count_density, ad_backend=AD).method))
        write(joinpath(directory, "counts.json"), JSON.json((; x=[collect(row) for row in eachrow(data.x)], data.counts)))
        write(joinpath(directory, "running.py"),
            emitted(diagonal(; data, logdensity=running_density, ad_backend=AD).method))
        write(joinpath(directory, "grouped.py"), jax_source(grouped_method(), (:clock, :verdict)))
        # The check alone, for the forms of data that no module here reads.
        example = (; rows=[[1.0], [2.0, 3.0]], pair=(1, [true]), records=[(; a=1.0, b=2)], label="a",
            span=Span(0.5, 2), spans=[Span(0.5, 2)], recorded=Recorded([1]), groups=[[[1, 2], [3]], [[4]]],
            words=[["a", "b"], ["c"]])
        write(joinpath(directory, "check.py"), RKM._JAX_DATA_CHECK * "\nKIND = " * RKM._data_kind(typeof(example)) *
            "\nSINGLE = " * RKM._data_kind(typeof(data), Float32) * "\n")
    end
end

end
