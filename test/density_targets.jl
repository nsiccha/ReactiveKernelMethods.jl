module DensityTargets

# A model's log density for the NUTS methods, the step of fixed length, the optimizer and the start that is drawn
# for it, Pathfinder, and MCLMC with its tuning. Riemannian HMC also needs a derivative of its metric and has its
# own interface. Each method here is compared with a black box whose gradient is written out. The model's data are its
# `control`, which a method without a frame has no other use for, so one method and one preparation serve every dataset
# of the model.
using Test, Random, LinearAlgebra, ReactiveKernelMethods
import ReactiveKernelsJAX
using ReactiveKernels: @kernel
import JSON

include(joinpath(@__DIR__, "warmuphmc_rounds.jl"))
# A log density with its types declared, and the target that a caller writes by hand around it (`AD_TARGET`).
include(joinpath(@__DIR__, "ad_target.jl"))
# A Gaussian with its gradient written out (`TARGET`), for the kernel of one leaf.
include(joinpath(@__DIR__, "portable_gaussian.jl"))

const AD = AutoEnzyme()

# A linear regression with standard normal priors. Its second input is what the method has as `control`.
@kernel regression(parameters, observed) = begin
    residual = observed.y .- observed.x * parameters
    log_posterior = -(sum(abs2, residual) + sum(abs2, parameters)) / 2
    return log_posterior
end
# The same function under names that a method has for other values.
@kernel misnamed(control, position) = begin
    gradient = position.y .- position.x * control
    logdensity = -(sum(abs2, gradient) + sum(abs2, control)) / 2
    return logdensity
end
# The same with its types declared. A module that is emitted without an example of the data reads them there.
const Observed = NamedTuple{(:x, :y),Tuple{Matrix{Float64},Vector{Float64}}}
@kernel declared(parameters::Vector{Float64}, observed::Observed) = begin
    residual = observed.y .- observed.x * parameters
    log_posterior = -(sum(abs2, residual) + sum(abs2, parameters)) / 2
    return log_posterior
end
observations(n) = (; x=[sin(i * j) for i in 1:n, j in 1:3], y=[cos(i) / 2 for i in 1:n])
function posterior(q, observed)
    residual = observed.y .- observed.x * q
    oftype(q[1], -(sum(abs2, residual) + sum(abs2, q)) / 2), oftype.(q, observed.x' * residual .- q)
end
black_box() = BlackBoxKernel(:value_and_gradient; native=NativeBinding(posterior))

# A model without data, as a density and as a black box.
@kernel unit_density(position) = begin
    log_posterior = -sum(abs2, position) / 2
    return log_posterior
end
unit_joint(position, control) = (oftype(position[1], -sum(abs2, position) / 2), -position)
unit_box() = BlackBoxKernel(:value_and_gradient; native=NativeBinding(unit_joint))

# The Gaussian of `TARGET` as a density. Its `control` is the diagonal of the precision.
@kernel gaussian_density(position::Vector{Float64}, control::Vector{Float64}) = begin
    log_density = -dot(position, control .* position) / 2
    return log_density
end

const POSITION = [0.3, -0.4, 0.2]
const INVERSE_MASS = [0.5, 1.0, 1.5]
const DENSE_INVERSE_MASS = [0.5 0.1 0.0; 0.1 1.0 -0.2; 0.0 -0.2 1.5]
const DIRECTION = normalize([1.0, -2.0, 0.5])
const KEYS = (11, 12, 13)

# A result whose arrays stay when the method runs again.
kept(result) = map(x -> x isa AbstractArray ? copy(x) : x, result)
same(names, a, b) = isempty(disagreeing(names, a, b))
same(a::NamedTuple, b::NamedTuple) = keys(a) == keys(b) && same(keys(a), values(a), values(b))

# The transitions of a chain of `method` that `KEYS` give, each from the end of the one before it: the values of
# `nuts_outputs(method)` after each.
function transitions(method, control; T=Float64, inverse_mass=T.(INVERSE_MASS))
    state = reactive_nuts_state(method; key=UInt64(first(KEYS)), position=T.(POSITION), control, step_size=T(0.25),
        inverse_mass, max_depth=3)
    map(KEYS) do key
        assign!(state, :key, UInt64(key))
        run!(state, method)
        map(name -> deepcopy(read!(state, name)), nuts_outputs(method))
    end
end
same_transitions(names, a, b) = all(map((x, y) -> same(names, x, y), a, b))
# The entry of a NUTS method as a program.
entry(method) = resolve_method(method; valid=nuts_inputs(method), outputs=nuts_outputs(method))
# Native randomness has host calls of its own. Only the black box asks the host for the target.
calls_target(method) = any(site -> site.kernel === :value_and_gradient, resolved_kernel_sites(entry(method)))
# The tapes of `n` transitions of at most `depth` doublings in three coordinates.
tapes(depth, n; rng=Xoshiro(3)) =
    (randn(rng, 3, n), rand(rng, Bool, depth, n), rand(rng, (1 << depth) - 1, n), rand(rng, depth, n))

@testset "a log density gives the transitions of a black box of its function: $label" for (label, density, box,
        control) in (
        ("without data", unit_density, unit_box(), ()),
        ("with data", regression, black_box(), observations(6)),
        ("under the method's own names", misnamed, black_box(), observations(6)),
        ("with declared types", declared, black_box(), observations(6)),
        ("as a pure kernel", PureKernel(regression; have=(:parameters, :observed), want=:log_posterior), black_box(),
            observations(6)),
        ("with a named result", PureKernel(regression; have=(:parameters, :observed), want=(; lp=:log_posterior)),
            black_box(), observations(6)))
    own = reactive_nuts_method(; logdensity=density, ad_backend=AD)
    called = reactive_nuts_method(; value_and_gradient=box)
    names = nuts_outputs(own)
    # The method has the entry of a method with any other target: the data are its `control`.
    @test names == nuts_outputs(called) && nuts_inputs(own) == nuts_inputs(called)
    a = transitions(own, control)
    @test same_transitions(names, a, transitions(called, control))
    # The chain moved.
    @test first(a)[findfirst(==(:position), names)] != POSITION
    @test !calls_target(own)
    @test calls_target(called)
end

@testset "a log density under every rule and metric: $rule, $metric" for (rule, metric, inverse_mass) in (
        (:blackjax, :dense, DENSE_INVERSE_MASS), (:blackjax, :diagonal, INVERSE_MASS),
        (:dynamichmc, :dense, DENSE_INVERSE_MASS))
    control = observations(6)
    own = reactive_nuts_method(; logdensity=regression, ad_backend=AD, rule, metric)
    called = reactive_nuts_method(; value_and_gradient=black_box(), rule, metric)
    @test same_transitions(nuts_outputs(own), transitions(own, control; inverse_mass),
        transitions(called, control; inverse_mass))
end

# The target that `test/ad_target.jl` writes around a log density, which is how a caller had a NUTS method
# differentiate a model before the builder took one.
@testset "the method is the one that a caller writes by hand" begin
    control = student_control(Xoshiro(1), 3)
    own = reactive_nuts_method(; logdensity=student_lp, ad_backend=AutoEnzyme())
    written = reactive_nuts_method(; value_and_gradient=AD_TARGET)
    names = nuts_outputs(own)
    @test names == nuts_outputs(written) && nuts_inputs(own) == nuts_inputs(written)
    a = transitions(own, control)
    @test same_transitions(names, a, transitions(written, control))
    # Both are the closed form's chain.
    closed = BlackBoxKernel(:value_and_gradient; native=NativeBinding(student))
    @test same_transitions(names, a, transitions(reactive_nuts_method(; value_and_gradient=closed), control))
    @test !calls_target(own)
end

# ---- Every builder without a frame ---------------------------------------------------------------------------------
#
# `build(control; T, target...)` gives a builder's method for a target that is given by its keywords, and
# `run(method, control)` what the method returns from one start, by name. A NUTS method takes its `control` where it is
# started, and each other builder in its call. `box` is the black box as the builder's own tests give it one: a kernel
# to a NUTS method, and a function to the others.

function segment(method, control)
    logdensity, gradient = posterior(POSITION, control)
    values = nuts_segment_prototypes(method; variates=tapes(3, 4), position=copy(POSITION), logdensity, gradient,
        step_size=0.25, inverse_mass=copy(INVERSE_MASS), adaptation=dual_averaging_state(0.25), control,
        n_transitions=4, max_depth=3, divergence_threshold=1000.0)
    inputs, outputs = nuts_segment_inputs(method), nuts_segment_outputs(method)
    program = resolve_method(method; valid=inputs, outputs)
    NamedTuple{outputs}(run_resolved(program, map(name -> values[name], inputs)...))
end
# Five leaves of one tree. At this step size the tree does not turn before its seventh.
function advance(method, control)
    logdensity, gradient = posterior(POSITION, control)
    values = nuts_advance_prototypes(method; variates=tapes(3, 2), position=copy(POSITION), logdensity, gradient,
        step_size=0.01, inverse_mass=copy(INVERSE_MASS), control, max_depth=3, divergence_threshold=1000.0)
    program = resolve_method(method; valid=nuts_advance_inputs(method), outputs=nuts_advance_outputs(method))
    local result
    for _ in 1:5
        result = NamedTuple{program.outputs}(run_resolved(program, map(name -> values[name], program.inputs)...))
        values = merge(values, result)
    end
    result
end
function search(method, control)
    logdensity, gradient = posterior(POSITION, control)
    values = nuts_step_size_search_prototypes(method; normals=randn(Xoshiro(3), 3), position=copy(POSITION),
        logdensity, gradient, inverse_mass=copy(INVERSE_MASS), control,
        settings=dual_averaging_settings(; target_acceptance=0.8), initial_step_size=0.1, log_threshold=log(0.8),
        max_iterations=400)
    inputs, outputs = nuts_step_size_search_inputs(method), nuts_step_size_search_outputs(method)
    program = resolve_method(method; valid=inputs, outputs, locals=nuts_step_size_search_locals(method))
    NamedTuple{outputs}(run_resolved(program, map(name -> values[name], inputs)...))
end
# The step of fixed length has its target before the `;`, and a model's log density behind it.
function fixed_length(control; T=Float64, value_and_gradient=nothing, target...)
    settings = (; position=T.(POSITION), step_size=T(0.125), n_steps=3, inverse_mass=T.(INVERSE_MASS), control,
        rng=random_stream(0), target...)
    isnothing(value_and_gradient) ? hamiltonian_monte_carlo(; settings...) :
        hamiltonian_monte_carlo(value_and_gradient; settings...)
end
drawn(method, control) = kept(run!(method; rng=random_stream(7)))
undrawn(method, control) = kept(run!(method))

const BUILDERS = (
    (; name="reactive_nuts_method", box=black_box, in_call=false,
        build=(control; T=Float64, target...) -> reactive_nuts_method(; float_type=T, target...),
        run=(method, control) -> NamedTuple{nuts_outputs(method)}(last(transitions(method, control)))),
    (; name="nuts_segment_method", box=black_box, in_call=false,
        build=(control; T=Float64, target...) -> nuts_segment_method(; float_type=T, target...), run=segment),
    (; name="nuts_advance_method", box=black_box, in_call=false,
        build=(control; T=Float64, target...) -> nuts_advance_method(; float_type=T, target...), run=advance),
    (; name="nuts_step_size_search_method", box=black_box, in_call=false,
        build=(control; T=Float64, target...) -> nuts_step_size_search_method(; float_type=T, target...), run=search),
    (; name="hamiltonian_monte_carlo", box=() -> posterior, in_call=true, build=fixed_length, run=drawn),
    # Two iterations: the path ends by their number, and not where a last digit of the gradient decides.
    (; name="lbfgs_method", box=() -> posterior, in_call=true,
        build=(control; T=Float64, target...) -> lbfgs_method(; position=T.(POSITION), control, max_iterations=2,
            target...), run=undrawn),
    (; name="finite_start_method", box=() -> posterior, in_call=true,
        build=(control; T=Float64, target...) -> finite_start_method(; position=T.(POSITION), control,
            rng=random_stream(0), target...), run=drawn),
    (; name="pathfinder_method", box=() -> posterior, in_call=true,
        build=(control; T=Float64, target...) -> pathfinder_method(; position=T.(POSITION), control,
            rng=random_stream(0), n_draws=16, n_draws_elbo=3, max_iterations=2, target...), run=drawn),
    (; name="pathfinder_start_method", box=() -> posterior, in_call=true,
        build=(control; T=Float64, target...) -> pathfinder_start_method(; position=T.(POSITION), control,
            rng=random_stream(0), init_radius=nothing, max_iterations=2, target...), run=drawn),
    (; name="mclmc_method", box=() -> posterior, in_call=true,
        build=(control; T=Float64, target...) -> mclmc_method(; position=T.(POSITION), direction=copy(DIRECTION),
            control, rng=random_stream(0), step_size=0.4, decoherence_length=sqrt(3), target...), run=drawn),
    (; name="mclmc_tuning_method", box=() -> posterior, in_call=true,
        build=(control; T=Float64, target...) -> mclmc_tuning_method(; position=T.(POSITION), control,
            rng=random_stream(0), n_step_size=10, n_scale=30, n_length=60, step_size=1.0, target...), run=drawn),
)
builder(name) = only(b for b in BUILDERS if b.name == name)
result(b, control; target...) = b.run(b.build(control; target...), control)

@testset "both forms of the regression supply the winning Pathfinder factor" begin
    b = builder("pathfinder_start_method")
    control = observations(6)
    hand = result(b, control; metric=:pathfinder, value_and_gradient=posterior)
    model = result(b, control; metric=:pathfinder, logdensity=regression, ad_backend=AD)
    @testset "$name" for (name, start) in (("value_and_gradient", hand), ("logdensity and data", model))
        @test start.usable && start.pf_active
        @test !iszero(start.pf_along)
        C = Matrix(Diagonal(start.pf_scale))
        for (s, v) in zip(eachcol(start.pf_along), eachcol(start.pf_across))
            C = (I + s * v') * C
        end
        C = Diagonal(start.pf_unit) * C
        @test diag(C * C') ≈ start.inverse_mass
    end
    @test same(hand, model)
end

@testset "the result of a log density is that of a black box of its function: $(b.name)" for b in BUILDERS
    control = observations(6)
    own = result(b, control; logdensity=regression, ad_backend=AD)
    @test same(own, result(b, control; value_and_gradient=b.box()))
    # With its types declared the model is the same target.
    @test same(own, result(b, control; logdensity=declared, ad_backend=AD))
end

@testset "a model of the position alone, where the call gives no `control`: $name" for name in (
        "hamiltonian_monte_carlo", "lbfgs_method", "pathfinder_method", "mclmc_method")
    b = builder(name)
    own = b.run(b.build((); logdensity=unit_density, ad_backend=AD), ())
    @test same(own, b.run(b.build((); value_and_gradient=unit_joint), ()))
end

@testset "a chain in single precision with data in double precision" begin
    control = observations(6)
    own = reactive_nuts_method(; logdensity=regression, ad_backend=AD, float_type=Float32)
    called = reactive_nuts_method(; value_and_gradient=black_box(), float_type=Float32)
    names = nuts_outputs(own)
    a = transitions(own, control; T=Float32)
    @test same_transitions(names, a, transitions(called, control; T=Float32))
    ended = NamedTuple{names}(last(a))
    @test ended.logdensity isa Float32 && ended.gradient isa Vector{Float32} && ended.position isa Vector{Float32}
    # A builder that has the position in its call has the chain's type from there.
    for name in ("hamiltonian_monte_carlo", "lbfgs_method")
        b = builder(name)
        got = b.run(b.build(control; T=Float32, logdensity=regression, ad_backend=AD), control)
        @test same(got, b.run(b.build(control; T=Float32, value_and_gradient=posterior), control))
        @test got.logdensity isa Float32 && got.gradient isa Vector{Float32} && got.position isa Vector{Float32}
    end
end

@testset "one method and one preparation for datasets of two lengths" begin
    datasets = (observations(6), observations(9))
    method = reactive_nuts_method(; logdensity=regression, ad_backend=AD)
    called = reactive_nuts_method(; value_and_gradient=black_box())
    names, inputs = nuts_outputs(method), nuts_inputs(method)
    # The interpreter: a chain of the one method is that of the model with the dataset that it is started with.
    references = map(datasets) do control
        own = transitions(method, control)
        reference = transitions(called, control)
        @test same_transitions(names, own, reference)
        first(reference)
    end
    @test !same(names, references...)
    # Compiled Julia. `control` is named as data, so the one preparation takes a dataset of another length.
    program = entry(method)
    start(control) = ((logdensity, gradient) = posterior(POSITION, control); (; logdensity, gradient))
    prototypes = reactive_nuts_prototypes(method; key=UInt64(11), position=copy(POSITION), control=first(datasets),
        step_size=0.25, inverse_mass=copy(INVERSE_MASS), max_depth=3, start(first(datasets))...)
    prepared = prepare_julia(program, prototypes; data=(:control,))
    compiled = map(datasets, references) do control, reference
        given = Tuple(NamedTuple{inputs}(merge(prototypes, (; control), start(control))))
        destinations = map(name -> prototypes[name] isa AbstractArray ? similar(prototypes[name]) : nothing, names)
        got = map(deepcopy, Tuple(transition!(prepared, destinations, nothing; inputs=given)))
        @test same(names, got, run_resolved(program, given...))
        @test same(names, got, reference)
        got
    end
    @test !same(names, compiled...)
    # A builder that has `control` in its call: the caller names it as data where the method is prepared.
    ascent = builder("lbfgs_method").build(first(datasets); logdensity=regression, ad_backend=AD)
    prepared = prepare_julia(ascent; data=(:control,))
    paths = map(datasets) do control
        got = kept(transition!(prepared; control))
        @test same(got, kept(run!(ascent; control)))
        got
    end
    @test !same(paths...)
end

# A module in JAX is emitted without an example of the data, so the model declares their type. `rkm_nuts.bind_nuts`
# binds no target to it: the model is inside.
# JSON.jl puts the last dimension on the outside. JAX needs the rows of both the design and the L-BFGS histories.
in_rows(matrix::AbstractMatrix) = [collect(row) for row in eachrow(matrix)]
in_rows(data::NamedTuple) = map(in_rows, data)
in_rows(value) = value
host_calls(text) = count(r"pure_callback|io_callback|host_callback|debug\.callback|debug\.print", text)
@testset "a module in JAX with the model inside steps as the black box's, for datasets of two lengths" begin
    method = reactive_nuts_method(; logdensity=declared, ad_backend=AD)
    density = jax_nuts_source(method)
    unit = jax_nuts_source(reactive_nuts_method(; logdensity=unit_density, ad_backend=AD))
    called = jax_nuts_source(reactive_nuts_method(; value_and_gradient=black_box()))
    @test occursin("TARGET_BINDING = None", density) && occursin("TARGET_BINDING = \"value_and_gradient\"", called)
    @test occursin("jax.value_and_grad", density)
    # The default raises failed runtime checks through a host callback. With checkify even those stay in JAX.
    @test host_calls(jax_nuts_source(method; runtime_checks=:checkify)) == 0
    if haskey(ENV, "RK_JAX_PYTHON")
        mktempdir() do directory
            write(joinpath(directory, "density.py"), density)
            write(joinpath(directory, "unit.py"), unit)
            write(joinpath(directory, "black_box.py"), called)
            write(joinpath(directory, "data.json"), JSON.json(map(in_rows, (observations(6), observations(9)))))
            # The optimizer has the model's data at the build. Its inputs include two history matrices
            # with six rows of three coordinates each. Its outputs here are scalars and vectors.
            ascent = lbfgs_method(; position=copy(POSITION), control=copy(INVERSE_MASS), max_iterations=2,
                logdensity=gaussian_density, ad_backend=AD)
            write(joinpath(directory, "ascent.py"), jax_source(ascent))
            write(joinpath(directory, "ascent.json"), JSON.json((; inputs=in_rows(ascent.inputs), expected=run!(ascent))))
            script = joinpath(@__DIR__, "density_targets.py")
            environment = merge(ENV, Dict("JAX_PLATFORMS" => "cpu",
                "PYTHONPATH" => joinpath(pkgdir(ReactiveKernelMethods), "python")))
            @test success(pipeline(setenv(`$(ENV["RK_JAX_PYTHON"]) $script $directory`, environment); stdout, stderr))
        end
    else
        @test_skip "set RK_JAX_PYTHON to step a JAX module that has its model inside"
    end
end

ReactiveKernelMethods.@kernel error_count(limit) = begin
    observe_initial!() = begin
        exceeded = 0
    end
    observe_leaf!(; energy_error) = begin
        if abs(energy_error) > limit
            exceeded += 1
        end
    end
end
ReactiveKernelMethods.@kernel named_updated(updated) = begin
    observe_initial!() = begin
        threshold = updated[1]
    end
end
ReactiveKernelMethods.@kernel named_tree(tree) = begin
    observe_initial!() = begin
        threshold = tree
    end
end

# The kernel of one leaf had its target by a keyword alone, and its keyword `logdensity` is the value at the first
# position. It takes a built method before the `;`, as the kernels of the transition, the segment and the search do,
# and a model's log density goes in so.
@testset "the kernel of one leaf takes a built method" begin
    position, control = [0.2, -0.5, 0.7], [0.5, 1.0, 1.5]
    logdensity, gradient = gaussian(position, control)
    example = (; variates=tapes(3, 2), position, logdensity, gradient, step_size=0.01, inverse_mass=[1.0, 0.8, 1.2],
        control, max_depth=3, divergence_threshold=1000.0)
    start = (; example..., tree=nuts_advance_state(position, 3; rule=:dynamichmc, metric=:diagonal), transition=1)
    leaf(kernel) = invoke_kernel(kernel, map(name -> start[name], kernel.have)...)
    by_keyword = leaf(nuts_advance_kernel(; value_and_gradient=TARGET, example...))
    @test isequal(leaf(nuts_advance_kernel(nuts_advance_method(; value_and_gradient=TARGET); example...)), by_keyword)
    @test same(leaf(nuts_advance_kernel(nuts_advance_method(; logdensity=gaussian_density, ad_backend=AD);
        example...)), by_keyword)
    counted = nuts_advance_method(; logdensity=gaussian_density, ad_backend=AD, observers=(error_count,),
        inputs=(; limit=0.5))
    with_limit = nuts_advance_kernel(counted; example..., inputs=(; limit=0.25))
    @test last(with_limit.have) === :limit
    given = (; start..., limit=1e-3)
    got = invoke_kernel(with_limit, map(name -> given[name], with_limit.have)...)
    @test !haskey(got, :exceeded) && same(got, by_keyword)
    # A name local to the kernel can move aside. Its argument `tree` already has a meaning for callers.
    added = (; updated=[0.1, 0.3])
    watched = nuts_advance_method(; value_and_gradient=TARGET, observers=(named_updated,), inputs=added)
    kernel = nuts_advance_kernel(watched; example..., inputs=added)
    @test last(kernel.have) === :updated
    @test same(invoke_kernel(kernel, map(name -> merge(start, added)[name], kernel.have)...), by_keyword)
    # The builder of the method refuses a name of the method before any kernel is asked for.
    @test_throws "`inputs` gives an example of `tree`, which belongs to `nuts` of this method" nuts_advance_method(;
        value_and_gradient=TARGET, observers=(named_tree,), inputs=(; tree=0.1))
    # A stream has no variates, and the number of the transition is also an output.
    randomness = nuts_randomness(:stream)
    stream = (; position, logdensity, gradient, step_size=0.01, example.inverse_mass, control, max_depth=3,
        chain_key=Int64(17))
    streamed = nuts_advance_method(; logdensity=gaussian_density, ad_backend=AD, randomness)
    entered = (; stream..., start.tree, transition=1, divergence_threshold=1000.0)
    first_leaf(k) = invoke_kernel(k, map(name -> entered[name], k.have)...)
    got = first_leaf(nuts_advance_kernel(streamed; stream...))
    @test haskey(got, :transition) && same(got,
        first_leaf(nuts_advance_kernel(; value_and_gradient=TARGET, randomness, stream...)))
    text = refusal(() -> nuts_advance_kernel(; example...))
    @test occursin("`nuts_advance_kernel` without a method needs `value_and_gradient`", text)
    @test occursin("`nuts_advance_kernel(nuts_advance_method(; logdensity, ad_backend); ", text)
    # A model given to the keyword of the value is shown the call that takes one.
    for more in ((;), (; ad_backend=AD), (; value_and_gradient=TARGET))
        text = refusal(() -> nuts_advance_kernel(; example..., logdensity=gaussian_density, more...))
        @test occursin("`logdensity` of `nuts_advance_kernel` is the log density at `position`, a number", text)
        @test occursin("`nuts_advance_kernel(nuts_advance_method(; logdensity, ad_backend); ", text)
    end
    method = nuts_advance_method(; value_and_gradient=TARGET)
    @test occursin("the log density at `position`, a number",
        refusal(() -> nuts_advance_kernel(method; example..., logdensity=gaussian_density)))
end

# Kernels that are no log density of a method, and one that declares the type of its position.
@kernel three_inputs(position, control, more) = begin
    log_posterior = -sum(abs2, position) / 2
    return log_posterior
end
@kernel two_results(position) = begin
    first_part = sum(position)
    second_part = sum(abs2, position)
    return first_part, second_part
end
@kernel typed_density(position::Vector{Float64}) = begin
    log_posterior = -sum(abs2, position) / 2
    return log_posterior
end

@testset "what a log density is refused for: $(b.name)" for b in BUILDERS
    data = observations(6)
    density = (; logdensity=regression, ad_backend=AD)
    # One target, by one of two keywords. The step of fixed length has the first of them before its `;`.
    either = "give `$(b.name)` its target as "
    text = refusal(() -> b.build(data))
    @test occursin(either, text) && occursin(" or as `logdensity`, and this call has neither", text)
    text = refusal(() -> b.build(data; density..., value_and_gradient=b.box()))
    @test occursin(either, text) && occursin(" or as `logdensity`, and not as both", text)
    @test occursin("name the backend that differentiates `logdensity`, as in `ad_backend=AutoEnzyme()` after " *
        "`using DifferentiationInterface, Enzyme`", refusal(() -> b.build(data; logdensity=regression)))
    # A backend differentiates a log density, and a target that brings its gradient has no use for one.
    @test occursin("`ad_backend` differentiates a `logdensity`, and this call gives `value_and_gradient`, which " *
        "brings its own gradient", refusal(() -> b.build(data; value_and_gradient=b.box(), ad_backend=AD)))
    # A log density is a kernel. A function is told so in words, and not by the types of a method error.
    text = refusal(() -> b.build(data; logdensity=(position, observed) -> first(posterior(position, observed)),
        ad_backend=AD))
    @test occursin("a model given as `logdensity` is a kernel, as `@kernel` defines one, and this call gives a " *
        "function", text)
    @test occursin("is given as `value_and_gradient`", text)
    # The position, or the position and the `control`, and one result.
    for model in (three_inputs, two_results)
        text = refusal(() -> b.build(data; logdensity=model, ad_backend=AD))
        @test occursin("a kernel given as `logdensity` takes the position, or the position and the method's " *
            "`control`, in this order, and returns the log density alone; this one takes ", text)
    end
    if b.in_call
        # The call has the `control`, and the model takes it or the call gives none.
        @test occursin("a kernel given as `logdensity` that takes the position alone reads no `control`, and this " *
            "call gives one", refusal(() -> b.build(data; logdensity=unit_density, ad_backend=AD)))
        text = refusal(() -> b.build([1.0, 2.0, 3.0]; logdensity=student_lp, ad_backend=AD))
        @test occursin("a kernel given as `logdensity` declares its input `control` as ", text)
        @test occursin(", and the `control` of this call is a Vector{Float64}", text)
    end
end

@testset "a declared type of the position that the chain does not have" begin
    density = (; logdensity=typed_density, ad_backend=AD)
    declares = "a kernel given as `logdensity` declares its input `position` as Vector{Float64}, and "
    # A NUTS method has the type of its positions from `float_type`.
    for b in BUILDERS
        b.in_call && continue
        @test b.build((); density...) isa MethodSpec
        @test occursin(declares * "`float_type=Float32` gives it a Vector{Float32}",
            refusal(() -> b.build((); T=Float32, density...)))
    end
    # A builder that has the position in its call has it from there.
    for name in ("hamiltonian_monte_carlo", "lbfgs_method")
        b = builder(name)
        @test b.build((); density...) isa SamplerTransition
        @test occursin(declares * "the `position` of this call is a Vector{Float32}",
            refusal(() -> b.build((); T=Float32, density...)))
    end
end

# The warm-ups have the keyword already. They refused a function by the type on the keyword, which prints types, and a
# backend beside a black box, which nothing reads in the dense warm-up, was taken without a word.
@testset "the warm-ups say the same of a function and of a backend that nothing reads" begin
    settings = (; n_draws=8, n_evaluations=48, recording_target=8, max_tree_depth=3, segment_evaluations=24,
        segment_length=8)
    diagonal(; target...) = warmuphmc_method(; prototype=warmuphmc_prototype(Float64, 3; settings...), target...)
    dense(; target...) = fixed_dense_method(; target..., prototype=fixed_dense_prototype(Float64, 3; warmup=40,
        n_draws=8, segment_evaluations=40, max_tree_depth=3))
    for build in (diagonal, dense)
        text = refusal(() -> build(; logdensity=position -> -sum(abs2, position) / 2, ad_backend=AD))
        @test occursin("a model given as `logdensity` is a kernel, as `@kernel` defines one, and this call gives a " *
            "function", text)
    end
    @test occursin("`ad_backend` differentiates a `logdensity`, and this call gives `value_and_gradient`, which " *
        "brings its own gradient", refusal(() -> dense(; value_and_gradient=unit_box(), ad_backend=AD)))
end

end
