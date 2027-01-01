# The tests of `prepare_device` that launch a method on a device, as functions of
# where they launch. `prepare_device.jl` runs them on a plain loop and on
# KernelAbstractions' CPU backend, and `card.jl` on an NVIDIA card. A file
# includes this inside its own module, behind `chains.jl` and what that needs,
# after loading `prepare_device`, `keep!` and `kept`, `ad_value_and_gradient_kernel`,
# `AutoEnzyme` and Enzyme.

# Where a test launches: what `prepare_device` is told of it, and how an array gets there.
struct Launch{O<:NamedTuple,F}
    name::String
    options::O
    move::F
end
# Arrays, and tuples of them, at the launch's place, and back on the host. A number is the same at both.
there(l::Launch, x::AbstractArray) = l.move(x)
there(l::Launch, x::Union{Tuple,NamedTuple}) = map(y -> there(l, y), x)
there(::Launch, x) = x
here(x::AbstractArray) = Array(x)
here(x::Union{Tuple,NamedTuple}) = map(here, x)
here(x) = x

# ---- A small method ----------------------------------------------------------

# Steps along the target's gradient. Every chain makes as many passes as its
# own `steps` says, none among them.
@kernel climbed(position, gradient, step_size) = begin
    moved = position .+ step_size .* gradient
end
const CLIMB = PureKernel(climbed; have=(:position, :gradient, :step_size), want=:moved)
const POINT = (:position, :logdensity, :gradient)

function climb(value_and_gradient; outputs=POINT)
    names = (POINT..., :control, :step_size, :steps)
    graph = MethodGraph(Quantity[Quantity(n) for n in names])
    pass = Sequence(Transition(:position, CLIMB, (:position, :gradient, :step_size)),
        Transition((:logdensity, :gradient), value_and_gradient, (:position, :control)))
    resolve_method(MethodSpec(graph, Repeat(:steps, pass)); valid=names, outputs)
end

function climber(s)
    position, control = [0.2, -0.5, 0.7] .+ 0.1 * s, [0.5, 1.0, 1.5]
    logdensity, gradient = gaussian(position, control)
    (; position, logdensity, gradient, control, step_size=0.05 * s, steps=s - 1)
end

const CHAINS = 4
const CLIMBERS = [climber(s) for s in 1:CHAINS]
const CONTROL = first(CLIMBERS).control

# One chain by the interpreter, from the values `c`.
interpreted(program, c) = NamedTuple{program.outputs}(run_resolved(program, map(n -> c[n], program.inputs)...))
# One array over the chains for each of `names`, like the example's value.
arrays(example, names, chains) = NamedTuple{names}(map(n -> destination(example[n], chains), names))
# The chains' values as `transition!` takes them, the target's data once for all.
climbing() = merge(stacked(CLIMBERS), (; control=CONTROL))

# The target answered inside the kernel, by a kernel that is inlined and by a
# function of the chain's own arrays.
const ANSWERS = (("a kernel", (; gradient=:eval => TARGET)), ("a function", (; bindings=(; eval=inside))))

# The target with a gradient that nobody writes: ReactiveKernels derives it from
# the log density. The kernel around it takes the pair apart as the one does that
# a warm-up makes of a model's `logdensity` (`_density_target`). The density has
# products of entries alone, because `CPU()` of KernelAbstractions 0.10 cannot
# compile the derivative of `exp`, of a matrix product, or of a branch over data
# that is bound to the kernel.
@kernel gaussian_density(position::Vector{Float64}, control::Vector{Float64}) = begin
    logdensity = -sum(control .* position .* position) / 2
end
const SLOPE = ad_value_and_gradient_kernel(gaussian_density, AutoEnzyme(); active=:position, want=:logdensity)
@kernel derived_gaussian(position, control) = begin
    pair = SLOPE(position, control)
    logdensity = pair[1]
    gradient = pair[2]
end
const DERIVED = PureKernel(derived_gaussian; have=(:position, :control), want=(:logdensity, :gradient))

# The three places where a method can have it, each with the target that the
# method is built on and what `prepare_device` is given. In the last one no black
# box is left, so nothing that the caller gives tells of a derivative.
const DERIVED_AT = (("in the kernel that answers the target", target(), (; gradient=:eval => DERIVED)),
    ("as the target's answer itself", target(), (; bindings=(; eval=SLOPE))),
    ("in a kernel of the method", DERIVED, (;)))

# A method draws inside the kernel where its draws are kernels: a number is a
# function of the stream's key and counter, and a chain has a stream of its own.
@kernel jittered(position, rng) = begin
    moved = position .+ ReactiveKernels.random_normals(rng.key, rng.counter, length(position))
end
@kernel scaled(position, settings) = begin
    moved = position .+ settings.scale .* ReactiveKernels.random_normals(settings.rng.key, settings.rng.counter, length(position))
end

# Two targets without a value where the first coordinate is above 1. One throws
# there, as `log(-1.0)` does, and the other returns `NaN`.
strict(q, c) = q[1] > 1 ? throw(DomainError(q[1])) : inside(q, c)
careful(q, c) = ((value, gradient) = inside(q, c); (q[1] > 1 ? oftype(value, NaN) : value, gradient))
# The third chain starts there.
far() = (inputs = climbing(); position = copy(inputs.position); position[1, 3] = 50.0; merge(inputs, (; position)))

# ---- The tests ---------------------------------------------------------------

function test_answers(l::Launch)
    @testset "$(l.name) gives what the interpreter gives, the target $answer" for (answer, answered) in ANSWERS
        program = climb(target())
        expected = [interpreted(program, c) for c in CLIMBERS]
        inputs = there(l, climbing())

        device = prepare_device(program, first(CLIMBERS); chains=CHAINS, shared=:control, l.options..., answered...)
        results = there(l, arrays(first(CLIMBERS), POINT, CHAINS))
        @test here(transition!(device, results, inputs)) == zeros(Int, CHAINS)
        got = here(results)
        @test [(s, n) for s in 1:CHAINS for n in differing(part(got, s), expected[s])] == []

        # The point stays on the device: three calls continue each other, and the
        # host passes and receives nothing of it.
        staying = prepare_device(program, first(CLIMBERS); chains=CHAINS, shared=:control, keep=POINT, l.options..., answered...)
        foreach(n -> keep!(staying, n, inputs[n]), POINT)
        moving_only = NamedTuple{(:control, :step_size, :steps)}(inputs)
        for _ in 1:3
            @test all(iszero, here(transition!(staying, (;), moving_only)))
        end
        expected = map(c -> foldl((c, _) -> merge(c, interpreted(program, c)), 1:3; init=c), CLIMBERS)
        got = NamedTuple{POINT}(map(n -> here(kept(staying, n)), POINT))
        @test [(s, n) for s in 1:CHAINS for n in POINT if !same(part(got[n], s), expected[s][n])] == []
    end
end

# Without storage for its derivative every chain would end with the number -1.
function test_derived_gradient(l::Launch)
    @testset "$(l.name) gives a derived gradient what the written one gives, $place" for
            (place, value_and_gradient, answered) in DERIVED_AT
        written = climb(TARGET)
        expected = [interpreted(written, c) for c in CLIMBERS]
        inputs = there(l, climbing())
        device = prepare_device(climb(value_and_gradient), first(CLIMBERS);
            chains=CHAINS, shared=:control, l.options..., answered...)
        results = there(l, arrays(first(CLIMBERS), POINT, CHAINS))
        # The second call finds the storage as the first one left it.
        for _ in 1:2
            foreach(x -> fill!(x, NaN), results)
            @test here(transition!(device, results, inputs)) == zeros(Int, CHAINS)
            got = here(results)
            @test [(s, n) for s in 1:CHAINS for n in differing(part(got, s), expected[s])] == []
        end
    end
end

function test_streams(l::Launch)
    @testset "a chain draws from its stream what the interpreter draws, on $(l.name)" begin
        names = (:position, :rng)
        move = PureKernel(jittered; have=names, want=:moved)
        drawn = MethodSpec(MethodGraph(Quantity[Quantity(n) for n in names]), Transition(:position, move, names))
        program = resolve_method(drawn; valid=names, outputs=(:position,))
        drawing = [(; position=[0.2, -0.5, 0.7], rng=random_stream(key, 4)) for key in (7, -8, 2^40 + 9)]
        expected = [interpreted(program, c) for c in drawing]
        @test !same(expected[1].position, expected[2].position)
        inputs = there(l, stacked(drawing))

        device = prepare_device(program, first(drawing); chains=3, l.options...)
        results = there(l, arrays(first(drawing), (:position,), 3))
        @test all(iszero, here(transition!(device, results, inputs)))
        @test [s for s in 1:3 if !isempty(differing(part(here(results), s), expected[s]))] == []

        # With one stream for all, every chain would draw the same numbers: by itself, in a record, and kept.
        @test_throws "the stream `rng`" prepare_device(program, first(drawing); chains=3, shared=:rng, l.options...)
        names = (:position, :settings)
        move = PureKernel(scaled; have=names, want=:moved)
        method = MethodSpec(MethodGraph(Quantity[Quantity(n) for n in names]), Transition(:position, move, names))
        example = (; position=[0.2, -0.5, 0.7], settings=(; scale=0.5, rng=random_stream(7, 4)))
        @test_throws "the stream `settings.rng`" prepare_device(
            resolve_method(method; valid=names, outputs=(:position,)), example; chains=3, shared=:settings, l.options...)
        keeping = prepare_device(resolve_method(drawn; valid=keys(first(drawing)), outputs=(:position, :rng)),
            first(drawing); chains=3, keep=:rng, l.options...)
        @test_throws "the stream `rng`" keep!(keeping, :rng, random_stream(7, 4))
        # One counter for all is no such stream: the keys differ.
        keep!(keeping, :rng, there(l, (; key=[c.rng.key for c in drawing], counter=4)))
        # New arrays: `results` holds the right numbers already.
        fresh = there(l, arrays(first(drawing), (:position,), 3))
        @test all(iszero, here(transition!(keeping, fresh, (; position=inputs.position))))
        @test [s for s in 1:3 if !isempty(differing(part(here(fresh), s), expected[s]))] == []
    end
end

# A function, which could keep state, in front of a kernel that collects parts of
# two vectors in a list. ReactiveKernels gives such a kernel Julia's own arrays
# on a processor, and runs it in the chain's storage on a card. There the copy of
# a part is in the storage too.
passed(index) = index
ReactiveKernels.@traceable function sum_of_parts(a, b, same, index)
    parts = [x[1:end] for x in (a, same ? a : b)]
    own = copy(parts[1])
    sum(own) + length(parts[2]) + index
end
@kernel gathered(a::Vector{Float64}, b::Vector{Float64}, same::Bool, index::Int) = begin
    total = sum_of_parts(a, b, same, index)
end

const GATHERERS = [(; a=fill(float(s), 200), b=fill(-1.0, 200), same=isodd(s), index=s, total=0.0) for s in 1:CHAINS]

function gathering()
    names = (:a, :b, :same, :index)
    gather = PureKernel(gathered; have=names, want=:total)
    graph = MethodGraph(Quantity[Quantity(n) for n in (names..., :total)])
    pass = BlackBoxKernel(:pass; native=NativeBinding(passed))
    resolve_method(MethodSpec(graph, Sequence(Transition(:index, pass, (:index,)), Transition(:total, gather, names)));
        valid=names, outputs=(:total,))
end
gatherer(l::Launch; options...) = prepare_device(gathering(), first(GATHERERS);
    chains=CHAINS, bindings=(; pass=passed), l.options..., options...)

# With the storage of a processor every chain on a card would end with the number -1.
function test_parts_in_a_list(l::Launch)
    @testset "parts of two vectors in a list find storage on $(l.name)" begin
        inputs = there(l, stacked([Base.structdiff(c, (; total=0)) for c in GATHERERS]))
        results = there(l, (; total=fill(NaN, CHAINS)))
        @test here(transition!(gatherer(l), results, inputs)) == zeros(Int, CHAINS)
        @test here(results.total) == [200.0 * s + 200 + s for s in 1:CHAINS]
    end
end

# For a launch that compiles the kernel as for a graphics card. There the chain
# that throws has the number -9, and the others have their results.
function test_thrown_error(l::Launch)
    @testset "an error thrown in the target ends one chain on $(l.name)" begin
        program = climb(target())
        expected = [interpreted(program, c) for c in CLIMBERS]
        # The storage is worked out for the target that does not throw.
        prepare(f; options...) = prepare_device(program, first(CLIMBERS); chains=CHAINS, shared=:control,
            bindings=(; eval=f), l.options..., options...)
        device = prepare(strict; storage=prepare(inside).storage)
        results = there(l, arrays(first(CLIMBERS), POINT, CHAINS))
        failures = here(transition!(device, results, there(l, far())))
        @test failures == [0, 0, -9, 0]
        @test occursin("threw an error", device_failure(device, failures[3]))
        got = here(results)
        @test all(s -> isempty(differing(part(got, s), expected[s])), (1, 2, 4))
        # Nothing of it is left in the next call.
        @test all(iszero, here(transition!(device, results, there(l, climbing()))))
        got = here(results)
        @test all(s -> isempty(differing(part(got, s), expected[s])), 1:CHAINS)
    end
end

# ---- The one-step NUTS -------------------------------------------------------

# The values every chain of `chains.jl` has in common.
const COMMON = (:inverse_mass, :control, :max_depth)

# The chains, what compiled Julia makes of them, and the resolved method.
function one_step(rule; chains=8, steps=40)
    # A diverging chain ends a transition at every call, so `steps` calls can use
    # `steps` columns, and the last call may move on to one more.
    examples = [chain(s, steps + 1) for s in 1:chains]
    reference = compiled_julia(rule, examples, steps)
    method = nuts_advance_method(; value_and_gradient=target(), rule)
    outputs = nuts_advance_outputs(method)
    program = resolve_method(method; valid=nuts_advance_inputs(method), outputs)
    prototypes = [nuts_advance_prototypes(method; a...) for a in examples]
    carried = moving(method, first(examples))
    (; rule, chains, steps, reference, outputs, program, prototypes, carried)
end

function timed(f, seconds, what)
    local value
    push!(seconds, what => @elapsed(value = f()))
    value
end
report(what, seconds) = @info "$what, seconds: " *
    join((string(name, " ", round(spent; sigdigits=3)) for (name, spent) in seconds), ", ")

# The point and the tree stay on the device for all calls. The host moves a
# chain to the next column of its tapes when a call has ended a transition.
function test_one_step(l::Launch, setup)
    (; rule, chains, steps, reference, outputs, program, prototypes, carried) = setup
    @testset "the one-step NUTS with its state kept on $(l.name), $rule" begin
        example, seconds = first(prototypes), Pair{String,Float64}[]
        returned = filter(n -> !(n in carried), outputs)
        passed = filter(n -> !(n in carried), program.inputs)
        device = timed(seconds, "to prepare") do
            prepare_device(program, example; chains, keep=carried, gradient=:eval => TARGET, shared=COMMON, l.options...)
        end
        start = there(l, stacked([NamedTuple{carried}(p) for p in prototypes]))
        foreach(n -> keep!(device, n, start[n]), carried)
        inputs = there(l, merge(stacked([NamedTuple{passed}(p) for p in prototypes]), NamedTuple{COMMON}(example)))
        results = there(l, arrays(example, returned, chains))
        failed, differences = Tuple{Int,Int,String}[], Tuple{Int,Int,Symbol}[]
        for step in 1:steps
            launched = () -> here(transition!(device, results, inputs))
            failures = step in (1, steps) ? timed(launched, seconds, "call $step") : launched()
            gave = merge(results, NamedTuple{carried}(map(n -> kept(device, n), carried)))
            inputs.transition .+= .!gave.in_transition
            got = here(gave)
            for s in 1:chains
                failures[s] == 0 || push!(failed, (step, s, device_failure(device, failures[s])))
                append!(differences, [(step, s, n) for n in differing(part(got, s), reference[s].gave[step])])
            end
            # A chain that left the reference's path would only add noise from here on.
            isempty(failed) && isempty(differences) || break
        end
        # (call, chain, message)
        @test failed == []
        # (call, chain, result) of every result outside the tolerance of `chains.jl`.
        @test differences == []
        report("The one-step NUTS of $chains chains on $(l.name)", seconds)
    end
end

# Draw from the chain's key and transition number instead of replaying tapes.
# Feed back the returned count along with the tree. At the second call some
# chains are still growing a tree while others have started the next one.
function test_stream_step(l::Launch)
    @testset "one-step NUTS from a stream on $(l.name)" begin
        method = nuts_advance_method(; value_and_gradient=target(), randomness=nuts_randomness(:stream))
        outputs = nuts_advance_outputs(method)
        program = resolve_method(method; valid=nuts_advance_inputs(method), outputs)
        chains = 4
        prototypes = map(1:chains) do s
            given = chain(s, 1)
            keyed = Base.structdiff(given, (; variates=nothing))
            nuts_advance_prototypes(method; keyed..., chain_key=40 + s)
        end
        example = first(prototypes)
        device = prepare_device(program, example; chains, gradient=:eval => TARGET, shared=COMMON, l.options...)
        inputs_for(ps) = there(l, merge(stacked([NamedTuple{program.inputs}(p) for p in ps]), NamedTuple{COMMON}(example)))
        results = there(l, arrays(example, outputs, chains))
        inputs = inputs_for(prototypes)
        expected = [interpreted(program, p) for p in prototypes]
        @test here(inputs.transition) == fill(1, chains)
        @test all(iszero, here(transition!(device, results, inputs)))
        got = here(results)
        @test [(s, n) for s in 1:chains for n in differing(part(got, s), expected[s])] == []
        @test got.transition == 1 .+ .!got.in_transition
        @test any(got.in_transition) && !all(got.in_transition)

        carried = (moving(method, example)..., :transition)
        next = [replaced(prototypes[s], part(got, s), carried) for s in 1:chains]
        @test all(iszero, here(transition!(device, results, inputs_for(next))))
        advanced = here(results)
        @test [(s, n) for s in 1:chains for n in differing(part(advanced, s), interpreted(program, next[s]))] == []

        # With one starting state, swapping keys must swap the results.
        keyed = [merge(example, (; chain_key=p.chain_key)) for p in prototypes]
        @test all(iszero, here(transition!(device, results, inputs_for(keyed))))
        by_key = here(results)
        @test !same(part(by_key, 1), part(by_key, 2))
        @test all(iszero, here(transition!(device, results, inputs_for(reverse(keyed)))))
        swapped = here(results)
        @test all(s -> same(part(swapped, chains + 1 - s), part(by_key, s)), 1:chains)
        @test [(s, n) for s in 1:chains for n in differing(part(by_key, s), interpreted(program, keyed[s]))] == []

        # Check both ends of a step. Chain four finishes on its first leaf,
        # so its next transition number overflows at typemax(Int).
        for (bad, number) in ((2, 0), (2, -3), (4, typemax(Int)))
            numbers = fill(1, chains)
            numbers[bad] = number
            numbered = merge(inputs, (; transition=there(l, numbers)))
            fresh = there(l, arrays(example, outputs, chains))
            if isempty(l.options)
                @test_throws "counts a chain's transitions from 1" transition!(device, fresh, numbered)
            else
                @test here(transition!(device, fresh, numbered)) == [s == bad ? -9 : 0 for s in 1:chains]
                valid = here(fresh)
                @test [(s, n) for s in setdiff(1:chains, bad) for n in differing(part(valid, s), expected[s])] == []
            end
        end
        @test all(iszero, here(transition!(device, results, inputs)))
        @test isequal(here(results), got)
    end
end
