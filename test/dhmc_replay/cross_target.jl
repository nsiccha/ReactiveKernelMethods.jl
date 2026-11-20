# Generate the JAX modules and reference values in a caller-owned directory.
using TOML, Test
include("candidate.jl")
include("../../examples/emit_nuts.jl")

toml_value(x::AbstractMatrix) = collect.(eachrow(x))
toml_value(x) = x

function cross_target_cases(directory)
    fixture = TOML.parsefile(DHMCReplay.FIXTURES)
    rows = Any[]
    for rule in (:blackjax, :dynamichmc), metric in (:diagonal, :dense)
        emit_nuts(directory; rule, metric, randomness=:injected, record_leaves=true)
    end
    for (i, row) in enumerate(fixture["case"]), rule in (:blackjax, :dynamichmc)
        input = DHMCReplay.inputs(row, fixture["uniforms"])
        for depth in (i == 1 ? (input.max_depth, 0) : (input.max_depth,))
            trace = DHMCReplay.recording_target()
            method, entry = replay_arguments(merge(input, (; max_depth=depth)), trace.value_gradient!; rule)
            state = reactive_nuts_state(method; entry...)
            names = nuts_outputs(method)
            program = resolve_method(method, state; outputs=names)
            args = resolved_inputs(program, state)
            prototypes = reactive_nuts_prototypes(method; entry...)
            workspace = prepare_julia(program, prototypes; gradient=:eval)
            destinations = map(name -> replay_destination(prototypes[name]), names)
            oracle!(g, q, _) = trace.value_gradient!(g, q)
            native = transition!(workspace, destinations, oracle!; inputs=args)
            run!(state, method)
            expected = map(name -> read!(state, name), names)
            @test isequal(native, expected)
            push!(rows, Dict("case" => row["name"], "rule" => String(rule), "depth" => depth,
                "outputs" => Dict(String(k) => toml_value(v) for (k,v) in zip(names,expected))))
        end
    end
    open(io -> TOML.print(io, Dict("runs" => rows)), joinpath(directory, "cross_target.toml"), "w")
    println(length(rows), " injected native transitions matched every interpreter output")
end

if abspath(PROGRAM_FILE) == @__FILE__
    cross_target_cases(only(ARGS))
end
