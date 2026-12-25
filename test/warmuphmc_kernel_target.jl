module WarmupKernelTarget

# The two warm-ups with a target that is a kernel. Every form of the method then has the target inside: the
# interpreter, compiled Julia, one kernel for a whole round, and an emitted JAX module, which says that it has
# nothing to bind. The chain is that of a black box of the same function.
using Test, LinearAlgebra, ReactiveKernelMethods
using ReactiveKernels: @kernel, KernelSpec, random_fold
import JSON

# The gradient is written here because this target is a fixture with a closed form. A model's kernel has its
# gradient from `ReactiveKernels.ad_value_and_gradient_kernel`, as in test/ad_target.jl.
@kernel unit_target(position, control) = begin
    logdensity = -dot(position, position) / 2
    gradient = -position
end
const HAVE, WANT = (:position, :control), (:logdensity, :gradient)
kernel_target(; types=nothing) = PureKernel(unit_target; have=HAVE, want=WANT, types)
# The same kernel with the types of its inputs in its text, and one of the position alone.
@kernel typed_unit_target(position::Vector{Float64}, control::Vector{Float64}) = begin
    logdensity = -dot(position, position) / 2
    gradient = -position
end
@kernel position_target(position) = begin
    logdensity = -dot(position, position) / 2
    gradient = -position
end
black_box(name=:value_and_gradient; options...) = BlackBoxKernel(name;
    native=NativeBinding((position, control) -> (-dot(position, position) / 2, -position)), options...)

function diagonal(value_and_gradient, ::Type{T}=Float64) where {T}
    prototype = warmuphmc_prototype(T, 3; n_draws=8, n_evaluations=48, recording_target=8, max_tree_depth=3,
        segment_evaluations=24, segment_length=8, key=0)
    method = warmuphmc_method(; value_and_gradient, prototype, randomness=warmuphmc_randomness(:stream))
    fresh() = warmuphmc_state(method, prototype; key=17, position=T[0.3, -0.4, 0.2], inverse_mass=T[0.5, 1.0, 1.5])
    (; method, prototype, fresh)
end
function dense(value_and_gradient, ::Type{T}=Float64) where {T}
    prototype = fixed_dense_prototype(T, 3; warmup=40, n_draws=8, segment_evaluations=40, max_tree_depth=3, key=0)
    method = fixed_dense_method(; value_and_gradient, prototype, randomness=warmuphmc_randomness(:stream))
    fresh() = fixed_dense_state(method, prototype; key=17, sampling_key=random_fold(17, 0),
        position=T[0.3, -0.4, 0.2], step_size=T(0.4), inverse_mass=T[1.5 0.3 0.0; 0.3 1.0 -0.2; 0.0 -0.2 0.8])
    (; method, prototype, fresh)
end

# One round as a program: what the chain carries goes in and comes out.
function round_program(method)
    sources = Tuple(q.name for q in method.method.graph.quantities if q.kernel === nothing)
    carried = warmuphmc_carried(method)
    resolve_method(method.method; valid=carried, outputs=carried, locals=Tuple(n for n in sources if n ∉ carried))
end
values_of(state, method) = map(n -> deepcopy(read!(state, n)), warmuphmc_carried(method))
destination(x::AbstractArray) = similar(x)
destination(x::Union{Tuple,NamedTuple}) = map(destination, x)
destination(_) = nothing

# Counts, keys and flags are equal. Two compilers may round the arithmetic between them differently.
agree(a::T, b::T) where {T<:AbstractFloat} = isequal(a, b) || isapprox(a, b; atol=sqrt(eps(T)), rtol=sqrt(eps(T)))
agree(a::AbstractArray{T}, b::AbstractArray{T}) where {T<:AbstractFloat} = size(a) == size(b) && all(agree.(a, b))
agree(a::Tuple, b::Tuple) = length(a) == length(b) && all(map(agree, a, b))
agree(a::NamedTuple{N}, b::NamedTuple{N}) where {N} = agree(Tuple(a), Tuple(b))
agree(a, b) = typeof(a) == typeof(b) && isequal(a, b)
disagreeing(names, a, b) = [n for (n, x, y) in zip(names, a, b) if !agree(x, y)]

function refusal(f)
    try
        f()
    catch error
        error isa ArgumentError || rethrow()
        return error.msg
    end
    "no refusal"
end

@testset "a kernel gives the chain of a black box of its function: $label" for (label, build) in
        (("diagonal", diagonal), ("dense", dense))
    own, called = build(kernel_target()), build(black_box())
    names = warmuphmc_carried(own.method)
    @test names == warmuphmc_carried(called.method)
    a, b = own.fresh(), called.fresh()
    for _ in 1:3
        run!(a, own.method.method)
        run!(b, called.method.method)
    end
    @test isempty(disagreeing(names, values_of(a, own.method), values_of(b, called.method)))
    # The rounds held whole transitions.
    @test read!(a, :transitions) > 5

    # The target was the only function of the host that a round called, and now a round calls none. Compiled
    # Julia needs no gradient from its caller.
    program = round_program(own.method)
    @test isempty(resolved_kernel_sites(program))
    @test unique(site.kernel for site in resolved_kernel_sites(round_program(called.method))) == [:value_and_gradient]
    first_values = values_of(own.fresh(), own.method)
    prototypes = merge(own.method.prototypes, NamedTuple{names}(first_values))
    result = transition!(prepare_julia(program, prototypes), map(destination, first_values), nothing;
        inputs=first_values)
    after = own.fresh()
    run!(after, own.method.method)
    @test isempty(disagreeing(names, Tuple(result), values_of(after, own.method)))
    # Whoever binds a gradient to such a round is told that nothing calls it. The refusal comes where the round is
    # prepared with the gradient's name, before anything is bound.
    @test occursin("`gradient = :value_and_gradient` names no call of this method", refusal(() -> bind_julia_oracle(
        prepare_julia(program, prototypes; gradient=:value_and_gradient), (gradient, position, control) -> 0.0)))
    # The diagonal round is one kernel without `bindings`. That of the dense one is not known to be, with either target.
    build === diagonal && @test resolved_kernel(program, prototypes) isa KernelSpec
end

@testset "the kernel has the boundary and the types of a chain" begin
    V = Vector{Float64}
    for build in (diagonal, dense)
        # Types that hold the chain's own are taken, whether the kernel or its text declares them.
        @test build(kernel_target(; types=(; position=V, control=V))).method isa QuorumMethod
        wide = (; position=AbstractVector{Float64}, control=AbstractVector)
        @test build(kernel_target(; types=wide)).method isa QuorumMethod
        text = refusal(() -> build(kernel_target(; types=(; position=V, control=V)), Float32))
        @test occursin("declares its input `position` as Vector{Float64}, and a chain of this prototype gives it a " *
            "Vector{Float32}", text)
        @test occursin("declares its input `position` as Vector{Float64}", refusal(() ->
            build(PureKernel(typed_unit_target; have=HAVE, want=WANT), Float32)))
        for wrong in (PureKernel(position_target; have=(:position,), want=WANT),
                PureKernel(unit_target; have=HAVE, want=:logdensity),
                PureKernel(unit_target; have=reverse(HAVE), want=WANT),
                PureKernel(unit_target; have=HAVE, want=reverse(WANT)),
                PureKernel(unit_target; have=HAVE, want=(; gradient=:gradient, logdensity=:logdensity)),
                PureKernel(unit_target; have=HAVE, want=(; value=:gradient, slope=:logdensity)))
            @test occursin("takes the position and the centring controls and returns the log density and its gradient, " *
                "each in this order", refusal(() -> build(wrong)))
        end
    end
end

@kernel returning_target(position, control) = begin
    logdensity = -dot(position, position) / 2
    gradient = -position
    return logdensity, gradient
end
@kernel returning_position_target(position) = begin
    logdensity = -dot(position, position) / 2
    gradient = -position
    return logdensity, gradient
end
# Its two results are expressions, and ReactiveKernels has them as one, the tuple.
@kernel returning_expressions(position, control) = begin
    return -dot(position, position) / 2, -position
end
@testset "a warm-up takes the kernel itself, with the boundary of its text: $label" for (label, build) in
        (("diagonal", diagonal), ("dense", dense))
    plain = build(kernel_target())
    names, a = warmuphmc_carried(plain.method), plain.fresh()
    run!(a, plain.method.method)
    for target in (returning_target, returning_expressions,
            PureKernel(returning_expressions; have=HAVE, want=:__return__))
        bare = build(target)
        b = bare.fresh()
        run!(b, bare.method.method)
        @test isempty(disagreeing(names, values_of(a, plain.method), values_of(b, bare.method)))
        # The module has it inside.
        @test endswith(jax_source(bare.method, names), "\nTARGET_BINDING = None\n")
    end
    # A kernel without a `PureKernel` is checked as one with it.
    @test occursin("takes the position and the centring controls", refusal(() -> build(returning_position_target)))
end

@testset "a kernel that names its results gives them in the order it names them: $label" for (label, build) in
        (("diagonal", diagonal), ("dense", dense))
    plain = build(kernel_target())
    names, a = warmuphmc_carried(plain.method), plain.fresh()
    run!(a, plain.method.method)
    for want in ((; logdensity=:logdensity, gradient=:gradient), (; value=:logdensity, slope=:gradient))
        named = build(PureKernel(unit_target; have=HAVE, want))
        b = named.fresh()
        run!(b, named.method.method)
        @test isempty(disagreeing(names, values_of(a, plain.method), values_of(b, named.method)))
    end
end

# The product of two vectors written with `transpose`. Julia gives a number for it, and the build takes it as one,
# beside the number that a chain has for its log density: under a name, and as the first of two expressions.
@kernel transposed_target(position, control) = begin
    logdensity = -transpose(position) * position / 2
    gradient = -position
end
@kernel returning_transposed(position, control) = begin
    return -transpose(position) * position / 2, -position
end
@testset "a target with `transpose(q) * q` gives the chain of the one with `dot(q, q)`: $label" for (label, build) in
        (("diagonal", diagonal), ("dense", dense))
    plain = build(kernel_target())
    names, a = warmuphmc_carried(plain.method), plain.fresh()
    run!(a, plain.method.method)
    for target in (PureKernel(transposed_target; have=HAVE, want=WANT), returning_transposed)
        turned = build(target)
        b = turned.fresh()
        run!(b, turned.method.method)
        @test isempty(disagreeing(names, values_of(a, plain.method), values_of(b, turned.method)))
        # The other two forms of the method have the product too: a compiled round gives the interpreter's, and the
        # emitted JAX module has the target inside.
        first_values = values_of(turned.fresh(), turned.method)
        prototypes = merge(turned.method.prototypes, NamedTuple{names}(first_values))
        result = transition!(prepare_julia(round_program(turned.method), prototypes), map(destination, first_values),
            nothing; inputs=first_values)
        @test isempty(disagreeing(names, Tuple(result), values_of(b, turned.method)))
        @test endswith(jax_source(turned.method, names), "\nTARGET_BINDING = None\n")
    end
end

# The module of a method whose target is a kernel, and that of its twin with a black box.
function modules(build)
    text(method) = jax_source(method, warmuphmc_carried(method))
    text(build(kernel_target()).method), text(build(black_box()).method)
end

@testset "a module says that its target is inside: $label" for (label, build) in
        (("diagonal", diagonal), ("dense", dense))
    inside, bound = modules(build)
    @test endswith(inside, "\nTARGET_BINDING = None\n")
    @test !occursin("supply the JAX callback", inside)
    # A module that its consumer completes says nothing new: its text is the one it always had.
    @test !occursin("TARGET_BINDING", bound)
    @test occursin("supply the JAX callback", bound)
    # The module that keeps a flag beside every value says the same.
    @test endswith(jax_source(build(kernel_target()).method), "\nTARGET_BINDING = None\n")
    @test !occursin("TARGET_BINDING", jax_source(build(black_box()).method))

    # A black box may bring a JAX function of its own, which `bind` replaces. What the module says goes by the
    # name under which it takes a target, and not by whether it would run without one.
    jax = JAXBinding("fixture", "value_and_gradient")
    forms(target) = (method = build(target).method; (jax_source(method, warmuphmc_carried(method)), jax_source(method)))
    for text in forms(black_box(; jax))
        @test occursin("bindings.get(\"value_and_gradient\", ", text)
        @test !occursin("TARGET_BINDING", text)
    end
    for text in (forms(black_box(:posterior; jax))..., forms(black_box(:posterior))...)
        @test occursin("bindings.get(\"posterior\", ", text)
        @test endswith(text, "\nTARGET_BINDING = \"posterior\"\n")
    end
end

@kernel counting_tick(clock) = begin
    next_clock = clock + 1
end
@kernel counting_summary(clock) = begin
    summary = [ifelse(clock >= 2, 4.0, 1.0), 0.5, 0.0, 0.0, 0.1, 1.0, 1.0, NaN, NaN]
end
@testset "a quorum without a target says nothing about one" begin
    kernel(spec, want) = PureKernel(spec; have=(:clock,), want, types=(; clock=Int))
    graph = MethodGraph([Quantity(:clock), Quantity(:summary, (:clock,), kernel(counting_summary, :summary)),
        Quantity(:verdict)])
    method = QuorumMethod(MethodSpec(graph, Transition(:clock, kernel(counting_tick, :next_clock), (:clock,))),
        ReactiveKernelMethods._centering_admission(Float64);
        summary=:summary, verdict=:verdict, phases=CENTERING_PHASES, statuses=CENTERING_STATUSES)
    for text in (jax_source(method), jax_source(method, (:clock, :verdict)))
        @test !occursin("TARGET_BINDING", text)
    end
end

@testset "a round in JAX with the target inside" begin
    if haskey(ENV, "RK_JAX_PYTHON")
        mktempdir() do directory
            inside, bound = modules(diagonal)
            write(joinpath(directory, "kernel.py"), inside)
            write(joinpath(directory, "black_box.py"), bound)
            (; method, prototype) = diagonal(kernel_target())
            write(joinpath(directory, "spec.json"), JSON.json(warmuphmc_state_spec(method, prototype)))
            script = joinpath(@__DIR__, "warmuphmc_kernel_target.py")
            environment = merge(ENV, Dict("JAX_PLATFORMS" => "cpu",
                "PYTHONPATH" => joinpath(pkgdir(ReactiveKernelMethods), "python")))
            @test success(pipeline(setenv(`$(ENV["RK_JAX_PYTHON"]) $script $directory`, environment); stdout, stderr))
        end
    else
        @test_skip "set RK_JAX_PYTHON to run a round whose target is inside the JAX module"
    end
end

end
