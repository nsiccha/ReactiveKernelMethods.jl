module WarmupLogDensity

# `warmuphmc_method` given a model's log density, alone or with the model's data. Nobody writes a gradient: the chain is
# that of a black box whose gradient is written here. The interpreter, compiled Julia and an emitted JAX module have the
# density inside, and the data are given to each of them apart from the method, so that one method, one compiled round
# and one module serve every dataset of the model.
using Test, Random, ReactiveKernelMethods
using ReactiveKernels: @kernel, KernelSpec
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
function after(state, method, rounds)
    foreach(_ -> run!(state, method.method), 1:rounds)
    values_of(state, method)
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

@testset "a chain in single precision with data in double precision" begin
    data = observations(6)
    own, called = diagonal(Float32; data, logdensity=regression, ad_backend=AD),
        diagonal(Float32; data, value_and_gradient=black_box())
    a = own.fresh()
    @test isempty(disagreeing(warmuphmc_carried(own.method), after(a, own.method, 1),
        after(called.fresh(), called.method, 1)))
    @test read!(a, :logdensity) isa Float32 && read!(a, :gradient) isa Vector{Float32}
end

@testset "the data are no part of what a chain carries" begin
    data = observations(6)
    (; method, prototype, fresh) = diagonal(; data, logdensity=regression, ad_backend=AD)
    @test method.data == [:data]
    @test last(keys(prototype)) === :data
    @test :data ∉ warmuphmc_carried(method)
    @test all(entry -> entry.name != "data", warmuphmc_state_spec(method, prototype))
    # A chain's state holds the caller's arrays, and a copy of every other input.
    state = fresh()
    @test read!(state, :data) === data
    @test read!(state, :position) !== prototype.position
    # A method without data has none, and its prototype no field for them.
    plain = diagonal(; logdensity=unit_density, ad_backend=AD)
    @test isempty(plain.method.data) && !haskey(plain.prototype, :data)
end

@testset "one method and one compiled round for every dataset" begin
    first_data, second_data = observations(6), observations(9)
    (; method, fresh) = diagonal(; data=first_data, logdensity=regression, ad_backend=AD)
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
        called = diagonal(; data, value_and_gradient=black_box())
        @test isempty(disagreeing(names, interpreted, after(called.fresh(), called.method, 1)))
        interpreted
    end
    @test !isempty(disagreeing(names, results...))
    # So is that of a black box, which is given the data as its third argument.
    called = diagonal(; data=first_data, value_and_gradient=black_box())
    @test isempty(disagreeing(names, after(called.fresh(; data=second_data), called.method, 1), results[2]))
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
        (method, after(warmuphmc_state(method, prototype; key=17, position=[0.3, -0.4, 0.2],
            inverse_mass=[0.5, 1.0, 1.5]), method, 3)))
    plain, reference = chain(warmuphmc_prototype(Float64, 3; settings...); value_and_gradient=one_cell_target(m))
    data = warmuphmc_prototype(Float64, 3; settings..., data=one_cell_data(m))
    for target in ((; logdensity=one_cell_density, ad_backend=AD), (; value_and_gradient=one_cell_box()))
        method, values = chain(data; target...)
        @test warmuphmc_carried(method) == warmuphmc_carried(plain)
        @test isempty(disagreeing(warmuphmc_carried(plain), values, reference))
    end
end

# The chain evaluates its target at its current point when it moves into a new frame. Every chain here makes the same
# move: from what one chain carried when it had chosen new controls.
@testset "a density in the model's coordinates when a chain changes its centring" begin
    m = OneCellFunnel(1.5, 0.05)
    settings = (; n_cells=1, control=[0.0], centering=:adapt, indices=[1], n_draws=300, segment_evaluations=1)
    centering = one_cell_kernels()
    chain(prototype; target...) = (method = warmuphmc_method(; prototype, centering, ad_backend=AD, target...);
        (method, warmuphmc_state(method, prototype; key=UInt64(1), position=0.5 .* randn(Xoshiro(1), 3),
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
end

@testset "what a log density is refused for" begin
    data = observations(6)
    density = (; logdensity=regression, ad_backend=AD)
    either = "give `warmuphmc_method` its target as `value_and_gradient` or as `logdensity`"
    @test occursin(either, refusal(() -> diagonal()))
    @test occursin(either, refusal(() -> diagonal(; data, density..., value_and_gradient=black_box())))
    @test occursin("name the backend that differentiates `logdensity`", refusal(() ->
        diagonal(; data, logdensity=regression)))
    # The model and the prototype agree about the data.
    @test occursin("takes the position alone, because the prototype has no `data`", refusal(() -> diagonal(; density...)))
    @test occursin("takes the position and the prototype's `data`, in this order", refusal(() ->
        diagonal(; data, logdensity=unit_density, ad_backend=AD)))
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

@kernel weighted_tick(clock, weights) = begin
    next_clock = clock + length(weights)
end
@kernel weighted_summary(clock) = begin
    summary = [ifelse(clock >= 2, 4.0, 1.0), 0.5, 0.0, 0.0, 0.1, 1.0, 1.0, NaN, NaN]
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
    @test occursin("must be a source quantity", refusal(() -> build(; data=(:summary,))))
    @test occursin("each chain's own", refusal(() -> build(; data=(:verdict,))))
    @test occursin("the method writes", refusal(() -> build(; data=(:clock,))))
    @test occursin("named once", refusal(() -> build(; data=(:weights, :weights))))
    @test occursin("is not `common` too", refusal(() -> build(; data=(:weights,), common=(:weights,))))
    # A module that reads the data says so, and one of a method without data has nothing new.
    source = jax_source(build(; data=(:weights,)), (:clock, :verdict))
    @test occursin("DATA = (\"weights\",)", source) && occursin("def prepare_data(weights):", source)
    @test !occursin("prepare_data", jax_source(build(), (:clock, :weights, :verdict)))
    @test occursin("is given to the module once", refusal(() ->
        jax_source(build(; data=(:weights,)), (:clock, :weights, :verdict))))
    # The module that keeps a flag beside every value has no place for them.
    @test occursin("jax_source(method, carried)", refusal(() -> jax_source(build(; data=(:weights,)))))
end

emitted(method) = jax_source(method, warmuphmc_carried(method))

@testset "a module with a log density inside takes the data" begin
    data = observations(6)
    own, called = diagonal(; data, logdensity=regression, ad_backend=AD), diagonal(; data, value_and_gradient=black_box())
    inside, bound = emitted(own.method), emitted(called.method)
    @test endswith(inside, "\nTARGET_BINDING = None\n") && !occursin("TARGET_BINDING", bound)
    @test occursin("jax.value_and_grad", inside)
    @test all(source -> occursin("DATA = (\"data\",)", source) && occursin("def prepare_data(data):", source),
        (inside, bound))
    # `bind(data=…)` gives the module its data, so a black box has another name.
    @test occursin("`bind` takes the data as `data`", refusal(() ->
        emitted(diagonal(; data, value_and_gradient=black_box(:data)).method)))
    # Without data a module has no word of them.
    @test !occursin("prepare_data", emitted(diagonal(; logdensity=unit_density, ad_backend=AD).method))
end

@testset "rounds in JAX with the data of two fits" begin
    if haskey(ENV, "RK_JAX_PYTHON")
        mktempdir() do directory
            data = observations(6)
            (; method, prototype) = diagonal(; data, logdensity=regression, ad_backend=AD)
            write(joinpath(directory, "density.py"), emitted(method))
            write(joinpath(directory, "black_box.py"), emitted(diagonal(; data, value_and_gradient=black_box()).method))
            write(joinpath(directory, "spec.json"), JSON.json(warmuphmc_state_spec(method, prototype)))
            rows(d) = (; x=[collect(row) for row in eachrow(d.x)], d.y)
            write(joinpath(directory, "data.json"), JSON.json([rows(data), rows(observations(9))]))
            script = joinpath(@__DIR__, "warmuphmc_log_density.py")
            environment = merge(ENV, Dict("JAX_PLATFORMS" => "cpu",
                "PYTHONPATH" => joinpath(pkgdir(ReactiveKernelMethods), "python")))
            @test success(pipeline(setenv(`$(ENV["RK_JAX_PYTHON"]) $script $directory`, environment); stdout, stderr))
        end
    else
        @test_skip "set RK_JAX_PYTHON to run rounds of a JAX module that is given its data"
    end
end

end
