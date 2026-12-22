# Emit the Julia driver and the JAX module of every documented sampler example,
# and print its method and its scheduled program as text.
#
#     julia --project examples/emit_samplers.jl [OUTPUT_DIRECTORY]
#
# The default output directory is `generated/samplers`, whose tracked files the
# documentation displays. With `RK_JAX_PYTHON` set to a Python that has JAX, the
# script also runs each `examples/samplers/*.py` against the emitted modules and
# records what it prints under `jax_output/`.
#
# `test/sampler_programs.jl` fails when a tracked program differs from what the
# compiler emits now, and the documentation build performs the same comparison.
using ReactiveKernelMethods
import ReactiveKernelMethods as RKM

const SAMPLER_EXAMPLES = joinpath(@__DIR__, "samplers")
const SAMPLER_PROGRAMS = normpath(joinpath(@__DIR__, "..", "generated", "samplers"))
const JAX_EXAMPLES = ("harmonic_trajectory", "metropolis", "hmc", "riemannian", "nuts")

"""Run one example script in its own module and return that module."""
function sampler_example(file)
    scope = Module(Symbol("Example_", first(splitext(basename(file)))))
    Core.eval(scope, :(include(path) = Base.include($scope, path)))
    Base.include(scope, file)
    scope
end

julia_program(workspace) = sprint() do io
    Base.show_unquoted(io, Base.remove_linenums!(deepcopy(julia_expr(workspace))))
    println(io)
end

# The method and the scheduled program as a person reads them (`method_text`,
# `program_text`), from a sampler transition or from a method and its program.
# A program that `check_program` refuses is not printed. `repeats` counts the
# instructions that compute a quantity which is already current on a path to
# them: `check_program(program; strict=true)` refuses each. The documentation
# build includes this file beside its own `printed`, hence the longer name.
printed_forms(transition) = printed_forms(transition.method, transition.program)
printed_forms(method, program) = (; method=method_text(method) * "\n",
    program=program_text(check_program(program)) * "\n", repeats=repeated_computations(program))

function repeated_computations(program)
    try
        check_program(program; strict=true)
        0
    catch err
        err isa ProgramCheckError || rethrow()
        length(err.problems)
    end
end

# A warm-up schedule decision is one pure kernel. Compile it as the smallest
# program that materializes its output.
function decision_program(name, kernel, inputs, output, expected)
    names = keys(inputs)
    pure = PureKernel(kernel; have=names, want=output, types=map(typeof, inputs))
    graph = MethodGraph([Quantity.(names)..., Quantity(output, names, pure)])
    method = MethodSpec(graph, Materialize(output))
    program = resolve_method(method; valid=names, outputs=(output,))
    workspace = prepare_julia(program, merge(inputs, NamedTuple{(output,)}((expected,))))
    destination = expected isa AbstractArray ? similar(expected) : nothing
    result = only(transition!(workspace, (destination,), nothing; inputs=Tuple(inputs)))
    result == expected || error("$name returned $result, expected $expected")
    (; name, julia=julia_program(workspace), jax=jax_source(program),
        result=NamedTuple{(output,)}((result,)), printed_forms(method, program)...)
end

"""
    sampler_programs()

Compile every documented example and return, for each, its `name`, the emitted
`julia` driver and `jax` module as text, the `result` of one native
transition, and its `method` and scheduled `program` as printed text. The last
entry is the NUTS leaf step, which is printed only: its `julia`, `jax` and
`result` are `nothing`.
"""
function sampler_programs()
    trajectory = sampler_example(joinpath(@__DIR__, "authored_leapfrog.jl"))
    harmonic = Base.invokelatest(trajectory.harmonic_trajectory, [0.25, -0.5], [1.0, 0.0], 0.1, 4)
    native = prepare_julia(harmonic)
    programs = Any[(name="harmonic_trajectory", julia=julia_program(native),
        jax=jax_source(harmonic), result=transition!(native), printed_forms(harmonic)...)]

    for name in ("metropolis", "hmc", "riemannian")
        example = sampler_example(joinpath(SAMPLER_EXAMPLES, name * ".jl"))
        push!(programs, (; name, julia=julia_program(example.native),
            jax=jax_source(example.sampler), result=example.result, printed_forms(example.sampler)...))
    end

    nuts = sampler_example(joinpath(SAMPLER_EXAMPLES, "nuts.jl"))
    push!(programs, (name="nuts", julia=julia_program(nuts.native),
        jax=jax_nuts_source(nuts.method),
        result=merge(nuts.result, (; target_calls=nuts.calls[])), printed_forms(nuts.method, nuts.program)...))

    push!(programs, decision_program("fixed_length", RKM._fixed_length,
        (phase=1, warmup_index=8, window_length=10, draw_index=0, n_draws=24, segment_length=5),
        :count, 2))
    push!(programs, decision_program("next_control", RKM._next_control,
        (selected=[0.75, 0.25], control=[0.0, 1.0], phase=2, adaptive=true),
        :next, [0.0, 1.0]))

    # One leapfrog step of NUTS per call, for the same target.
    leaf = nuts_advance_method(; value_and_gradient=nuts.target)
    push!(programs, (name="nuts_advance", julia=nothing, jax=nothing, result=nothing,
        printed_forms(leaf, resolve_method(leaf; valid=nuts_advance_inputs(leaf), outputs=nuts_advance_outputs(leaf)))...))
    programs
end

# The text of each kind of file a program has, by its path below the output directory.
function program_files(program)
    files = Pair{String,String}[]
    isnothing(program.julia) || push!(files, joinpath("julia", program.name * ".jl") => program.julia)
    isnothing(program.jax) || push!(files, joinpath("jax", program.name * ".py") => program.jax)
    push!(files, joinpath("methods", program.name * ".txt") => program.method)
    push!(files, joinpath("programs", program.name * ".txt") => program.program)
    files
end
const PROGRAM_KINDS = ("julia", "jax", "methods", "programs")

"""
Write the programs as `julia/<name>.jl` and `jax/<name>.py` below `directory`,
and their printed forms as `methods/<name>.txt` and `programs/<name>.txt`.
"""
function emit_samplers(directory=SAMPLER_PROGRAMS; programs=sampler_programs())
    foreach(kind -> mkpath(joinpath(directory, kind)), PROGRAM_KINDS)
    for program in programs, (file, text) in program_files(program)
        write(joinpath(directory, file), text)
    end
    directory
end

"""
    stale_sampler_programs(programs; directory=SAMPLER_PROGRAMS)

Return the tracked files that are missing, unexpected, or differ from `programs`.
"""
function stale_sampler_programs(programs; directory=SAMPLER_PROGRAMS)
    expected = Dict{String,String}()
    for program in programs
        merge!(expected, Dict(program_files(program)))
    end
    tracked = [joinpath(kind, file) for kind in PROGRAM_KINDS if isdir(joinpath(directory, kind))
        for file in readdir(joinpath(directory, kind)) if isfile(joinpath(directory, kind, file))]
    stale = [file for file in union(keys(expected), tracked)
        if !haskey(expected, file) || !isfile(joinpath(directory, file)) ||
           read(joinpath(directory, file), String) != expected[file]]
    sort!(stale)
end

"""Run `examples/samplers/<name>.py` with `python` and return what it prints."""
jax_example_output(python, name) =
    read(setenv(`$python $(joinpath(SAMPLER_EXAMPLES, name * ".py"))`,
        merge(ENV, Dict("JAX_PLATFORMS" => "cpu"))), String)

"""Record the printed output of every JAX example under `jax_output/`."""
function emit_jax_outputs(python, directory=SAMPLER_PROGRAMS)
    mkpath(joinpath(directory, "jax_output"))
    for name in JAX_EXAMPLES
        write(joinpath(directory, "jax_output", name * ".txt"), jax_example_output(python, name))
    end
    directory
end

# The examples print one `name value` line per output, with the value as a
# Python literal: a number, `True`, `False`, `inf`, `nan`, or nested lists.
function python_literal(node)
    node isa Number && return node
    node === :True && return true
    node === :False && return false
    node === :inf && return Inf
    node === :nan && return NaN
    node isa Expr && node.head === :vect && return map(python_literal, node.args)
    node isa Expr && node.head === :call && node.args[1] === :- && length(node.args) == 2 &&
        return -python_literal(node.args[2])
    error("unsupported Python literal: $node")
end

"""Parse the output of a sampler example into `name => value` pairs."""
function example_output(text)
    map(filter(!isempty, split(text, '\n'))) do line
        name, value = split(line, ' '; limit=2)
        Symbol(name) => python_literal(Meta.parse(value))
    end
end

tracked_jax_output(name; directory=SAMPLER_PROGRAMS) =
    example_output(read(joinpath(directory, "jax_output", name * ".txt"), String))

if abspath(PROGRAM_FILE) == @__FILE__
    directory = emit_samplers(isempty(ARGS) ? SAMPLER_PROGRAMS : only(ARGS))
    println("Emitted sampler programs to ", directory)
    python = get(ENV, "RK_JAX_PYTHON", "")
    if isempty(python)
        println("RK_JAX_PYTHON is not set: the recorded JAX outputs were not refreshed.")
    elseif directory != SAMPLER_PROGRAMS
        println("The JAX examples import the tracked modules: their outputs are recorded only for ", SAMPLER_PROGRAMS)
    else
        emit_jax_outputs(python, directory)
        println("Recorded JAX example outputs in ", joinpath(directory, "jax_output"))
    end
end
