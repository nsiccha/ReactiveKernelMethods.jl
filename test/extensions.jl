# Extending a method that is built from states: a prototype
# (src/kernel_extensions.jl). One file for one process. It is not in the
# suite's list (runtests.jl), and nothing it uses is exported.
#
#     julia --project test/extensions.jl
#
# With RK_JAX_PYTHON set to a Python that has JAX, the emitted module with an
# observer is also run there.
using LinearAlgebra: dot
using Test
using ReactiveKernelMethods
using ReactiveKernelMethods: @kernel
const R = ReactiveKernelMethods

# `sampler_example`, `printed_forms`, `julia_program` and where the tracked
# programs of the documented samplers are.
include(joinpath(@__DIR__, "..", "examples", "emit_samplers.jl"))

ext_gaussian(q, control) = (-dot(q, q) / 2, -q)
# The JAX default names the support module of the documented example; the run
# below binds its own target.
ext_target() = BlackBoxKernel(:eval; native=NativeBinding(ext_gaussian),
    jax=JAXBinding("rkm_nuts", "value_gradient"))
const EXT_ARGS = (; key=UInt64(731), position=[0.3, -0.2], control=(), step_size=0.25,
    inverse_mass=ones(2), max_depth=6)

# ---- Case 1: a value at every leaf, and one per transition -----------------

# The energy of every state of the trajectory, by the number of the state, and
# the largest energy error of the transition.
@kernel energy_watch(max_depth) = begin
    observe_initial!(; z) = begin
        worst = zero(z.energy)
        energies = Vector{typeof(worst)}(undef, 2^max_depth)
        energies[1] = z.energy
    end
    observe_leaf!(; z, energy_error, index) = begin
        worst = max(worst, abs(energy_error))
        energies[index + 1] = z.energy
    end
end

# A second observer, which takes none of the values the points pass.
@kernel leaf_count() = begin
    observe_initial!() = begin
        visited = 0
    end
    observe_leaf!() = begin
        visited += 1
    end
end

# An observer with an input of its own.
@kernel error_count(limit) = begin
    observe_initial!() = begin
        exceeded = 0
    end
    observe_leaf!(; energy_error) = begin
        if abs(energy_error) > limit
            exceeded += 1
        end
    end
end

const WATCHED = (:worst, :visited, :energies)

@testset "the standard programs are the tracked ones, byte for byte" begin
    tracked(kind, name) = read(joinpath(SAMPLER_PROGRAMS, kind, name), String)
    # The documented NUTS example: BlackJAX's rule, through `reactive_nuts_method`.
    nuts = sampler_example(joinpath(SAMPLER_EXAMPLES, "nuts.jl"))
    forms = printed_forms(nuts.method, nuts.program)
    @test forms.program == tracked("programs", "nuts.txt")
    @test forms.method == tracked("methods", "nuts.txt")
    @test julia_program(nuts.native) == tracked("julia", "nuts.jl")
    @test jax_nuts_source(nuts.method) == tracked("jax", "nuts.py")
    # DynamicHMC's rule: the leaf step, which is built from the same texts.
    leaf = nuts_advance_method(; value_and_gradient=nuts.target)
    forms = printed_forms(leaf, resolve_method(leaf; valid=nuts_advance_inputs(leaf), outputs=nuts_advance_outputs(leaf)))
    @test forms.program == tracked("programs", "nuts_advance.txt")
    @test forms.method == tracked("methods", "nuts_advance.txt")
    # Every rule, with and without the tape: the pieces without an observer
    # give the program of the states alone.
    for rule in (:dynamichmc, :stan, :blackjax), record in (false, true)
        method = reactive_nuts_method(; value_and_gradient=nuts.target, rule, record_leaves=record)
        states = R.kernel_method(R._nuts_source(Float64, :diagonal, record), R._nuts_states(rule), :step!;
            bindings=R._nuts_bindings(Float64, rule, :diagonal, nuts.target, nuts_randomness()),
            constants=R._nuts_constants(rule; record, observe=false), phases=(; z=R.euclidean_phasepoint))
        text(m) = program_text(resolve_method(m; valid=nuts_inputs(m), outputs=nuts_outputs(m)))
        @test method_text(method) == method_text(states)
        @test text(method) == text(states)
    end
end

@testset "observers listen at every leaf and leave the draws as they are" begin
    target = ext_target()
    plain = reactive_nuts_method(; value_and_gradient=target)
    # The cost of building: the states alone (what the method was built from
    # before there were points), the pieces without an observer, and with one.
    seconds_states = @elapsed R.kernel_method(R._nuts_source(Float64, :diagonal, false), R._nuts_states(:dynamichmc), :step!;
        bindings=R._nuts_bindings(Float64, :dynamichmc, :diagonal, target, nuts_randomness()),
        constants=R._nuts_constants(:dynamichmc; record=false, observe=false), phases=(; z=R.euclidean_phasepoint))
    seconds_plain = @elapsed reactive_nuts_method(; value_and_gradient=target)
    seconds_watched = @elapsed reactive_nuts_method(; value_and_gradient=target, observers=(energy_watch,))
    # The first build with an observer also compiles the observer's own text.
    seconds_watched_again = @elapsed reactive_nuts_method(; value_and_gradient=target, observers=(energy_watch,))
    @info "building the method, in this process" seconds_states seconds_plain seconds_watched seconds_watched_again
    watched = reactive_nuts_method(; value_and_gradient=target, record_leaves=true,
        observers=(energy_watch, leaf_count))

    a = reactive_nuts_state(plain; EXT_ARGS...)
    b = reactive_nuts_state(watched; EXT_ARGS...)
    run!(a, plain)
    run!(b, watched)
    n = read!(b, :n_states)
    @test n > 1
    # An observer writes nothing the method reads, so this is exact.
    @test all(name -> isequal(read!(a, name), read!(b, name)), nuts_outputs(plain))
    errors = read!(b, :energy_errors)
    @test read!(b, :worst) == maximum(abs, errors[2:n + 1])
    @test read!(b, :visited) == n
    energies = read!(b, :energies)
    @test length(energies) == 1 << EXT_ARGS.max_depth
    @test energies[1] == read!(b, :energy0)
    @test energies[1:n + 1] ≈ read!(b, :energy0) .- errors[1:n + 1]

    # An observer's own input is an input of the method.
    counted = reactive_nuts_method(; value_and_gradient=target, record_leaves=true,
        observers=(error_count,), inputs=(; limit=0.5))
    limit = 1e-3
    c = reactive_nuts_state(counted; EXT_ARGS..., inputs=(; limit))
    run!(c, counted)
    @test read!(c, :position) == read!(a, :position)
    @test 0 < read!(c, :exceeded) == count(>(limit), abs.(errors[2:n + 1])) < n

    # Listeners run in the order given.
    first_site(text, name) = first(findfirst(name, text))
    forward = method_text(reactive_nuts_method(; value_and_gradient=target, observers=(energy_watch, leaf_count)))
    backward = method_text(reactive_nuts_method(; value_and_gradient=target, observers=(leaf_count, energy_watch)))
    @test first_site(forward, "worst") < first_site(forward, "visited")
    @test first_site(backward, "visited") < first_site(backward, "worst")
end

@testset "the emitted Julia and JAX carry the observers" begin
    target = ext_target()
    watched = reactive_nuts_method(; value_and_gradient=target, record_leaves=true,
        observers=(energy_watch, leaf_count))
    inputs, outputs = nuts_inputs(watched), (nuts_outputs(watched)..., WATCHED...)
    q = EXT_ARGS.position
    prototypes = reactive_nuts_prototypes(watched; EXT_ARGS..., logdensity=first(ext_gaussian(q, ())), gradient=-q)
    program = check_program(resolve_method(watched; valid=inputs, outputs))
    native = prepare_julia(program, prototypes; gradient=:eval)
    destinations = map(name -> prototypes[name] isa AbstractArray ? similar(prototypes[name]) : nothing, outputs)
    oracle!(gradient, q, control) = (gradient .= .-q; -dot(q, q) / 2)
    result = NamedTuple{outputs}(transition!(native, destinations, oracle!; inputs=Tuple(NamedTuple{inputs}(prototypes))))
    n = result.n_states
    @test n > 1
    @test result.visited == n
    @test result.worst == maximum(abs, result.energy_errors[2:n + 1])
    @test result.energies[1:n + 1] ≈ result.energies[1] .- result.energy_errors[1:n + 1]
    # The interpreter runs the same method from the same key.
    b = reactive_nuts_state(watched; EXT_ARGS..., logdensity=first(ext_gaussian(q, ())), gradient=-q)
    run!(b, watched)
    @test result.position ≈ read!(b, :position)
    @test result.worst ≈ read!(b, :worst)

    text = sprint(show, MIME"text/plain"(), julia_expr(native))
    @test occursin("worst", text)

    # JAX: the observers' fields are values of the traced transition like any
    # other. The standard module calls the host only to raise a failed runtime
    # check; the observers add no call.
    jax = jax_nuts_source(watched; outputs)
    for name in WATCHED
        @test occursin("\"$name\"", jax)
    end
    host_calls(text) = count(r"pure_callback|io_callback|host_callback|debug\.callback|debug\.print", text)
    standard = jax_nuts_source(reactive_nuts_method(; value_and_gradient=target, record_leaves=true))
    @test host_calls(jax) == host_calls(standard)
    python = get(ENV, "RK_JAX_PYTHON", "")
    if isempty(python)
        @test_skip "set RK_JAX_PYTHON to run the emitted module with observers"
    else
        mktempdir() do directory
            write(joinpath(directory, "watched.py"), jax)
            write(joinpath(directory, "run.py"), """
                import sys
                sys.dont_write_bytecode = True
                sys.path.insert(0, $(repr(directory)))
                sys.path.insert(0, $(repr(joinpath(dirname(@__DIR__), "python"))))
                import jax
                jax.config.update("jax_enable_x64", True)
                import jax.numpy as jnp
                import watched

                def joint(q, control):
                    return -jnp.dot(q, q) / 2, -q

                compiled = watched.bind(eval=joint)
                q = jnp.asarray([0.3, -0.2], dtype=jnp.float64)
                args = watched.pack_inputs(jax.random.key(731), q, joint(q, ())[0], -q, 0.25, jnp.ones_like(q), (), 6, 1000.0)
                out = dict(zip(compiled.OUTPUTS, jax.jit(compiled.transition)(*args)))
                n = int(out["n_states"])
                errors = out["energy_errors"][1:n + 1]
                print("n_states", n)
                print("visited", int(out["visited"]))
                print("worst", float(out["worst"]))
                print("tape_worst", float(jnp.max(jnp.abs(errors))))
                print("rows", int(out["energies"].shape[0]))
                """)
            printed = read(setenv(`$python $(joinpath(directory, "run.py"))`, merge(ENV, Dict("JAX_PLATFORMS" => "cpu"))), String)
            values = Dict(first(split(line)) => parse(Float64, last(split(line))) for line in split(printed, '\n'; keepempty=false))
            @info "the emitted JAX module with observers ran" python values
            @test values["n_states"] > 1
            @test values["visited"] == values["n_states"]
            @test values["worst"] == values["tape_worst"]
            @test values["rows"] == 1 << 6
        end
    end
end

# ---- The checks: an observer cannot change what the method computes --------

@kernel off_point() = begin
    observe_leaf!() = begin
        seen = true
    end
    observe_branch!() = begin
        seen = false
    end
end

# Assigns a field of the method by its name.
@kernel overwrites_field() = begin
    observe_leaf!(; energy_error) = begin
        log_accept = energy_error
    end
end

# Assigns a field that another observer holds.
@kernel second_count() = begin
    observe_leaf!() = begin
        visited = 0
    end
end

# Assigns a quantity that the method computes: the energy of its phase point.
@kernel renames_energy() = begin
    observe_leaf!(; z) = begin
        energy = 2 * z.energy
    end
end

# Writes through the phase point that the point passes.
@kernel moves_point() = begin
    observe_leaf!(; z) = begin
        z.momentum = z.momentum .* 2
    end
end

# Writes an input of the method that it declares as its own input.
@kernel shrinks_step(step_size) = begin
    observe_leaf!() = begin
        step_size = step_size / 2
    end
end

# Asks for a value the point does not pass.
@kernel asks_too_much() = begin
    observe_leaf!(; z, gradient_norm) = begin
        largest = gradient_norm
    end
end

@testset "what an observer may not do, each with its message" begin
    build(observers...) = reactive_nuts_method(; value_and_gradient=ext_target(), observers)
    message(f) = try
        f()
        ""
    catch err
        sprint(showerror, err)
    end
    text = message(() -> build(off_point))
    @test occursin("`off_point` defines `observe_branch!`, which is no point of this method", text)
    @test occursin("(:observe_initial!, :observe_leaf!)", text)

    text = message(() -> build(overwrites_field))
    @test occursin("`overwrites_field` assigns `log_accept`, which belongs to `nuts_trajectory`", text)

    text = message(() -> build(leaf_count, second_count))
    @test occursin("`second_count` assigns `visited`, which belongs to `leaf_count`", text)

    text = message(() -> build(renames_energy))
    @test occursin("`renames_energy` assigns `energy`, which is a quantity of the method", text)

    text = message(() -> build(moves_point))
    @test occursin("at the point `observe_leaf!` the observer `moves_point` writes `momentum`, which is not its own", text)

    text = message(() -> build(shrinks_step))
    @test occursin("the observer `shrinks_step` writes `step_size`, which is not its own", text)

    text = message(() -> build(asks_too_much))
    @test occursin("the point `observe_leaf!` passes 0 positional values and the keywords (:z, :energy_error, :index)", text)
    @test occursin("the observer `asks_too_much`", text)
end
