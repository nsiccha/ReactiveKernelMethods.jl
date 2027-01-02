# Small texts of updates beside the same texts in plain Julia, on the interpreter, in compiled Julia and as a JAX module.
# The texts come from tables (against_julia/forms.toml): one or more for each form, that is for a place in an update and
# the kind of what stands in it. Two parts run here, in one process of their own without optimization:
#
# - A few texts that are right on every route, with every place and every kind of such a text at least once.
# - Those that are known to give another value than plain Julia without a word (against_julia/known_wrong.toml), as
#   broken tests. One that becomes right or is refused fails here, and is then taken out of that list. Those that were
#   wrong once stand in the same file, and have to be right.
#
# All texts run by hand (against_julia/run.jl), and against_julia/outcomes.toml has what became of each.
using Test, TOML

@testset "texts of updates beside plain Julia" begin
    routes = haskey(ENV, "RK_JAX_PYTHON") ? ("interpreter", "julia", "jax") : ("interpreter", "julia")
    table = tempname()
    script = joinpath(@__DIR__, "against_julia", "run.jl")
    run(`$(Base.julia_cmd()) -O0 --startup-file=no --project=$(Base.active_project()) $script $table fixed routes=$(join(routes, ','))`)
    names, rows... = split.(readlines(table), '\t')
    cases = [Dict(zip(names, row)) for row in rows]
    known(case) = case["place"] == "known wrong"
    listed = TOML.parsefile(joinpath(@__DIR__, "against_julia", "known_wrong.toml"))
    once, listed = listed["once"], get(listed, "text", [])
    wrong_in = Dict(x["form"] => get(x, "wrong_in", "interpreter") for x in listed)
    @test count(known, cases) == length(listed) && count(case -> case["place"] == "once wrong", cases) == length(once) > 0
    @test any(case -> case["place"] ∉ ("known wrong", "once wrong"), cases)
    @testset "$(case["place"]) <- $(case["kind"]): $(case["text"])" for case in cases
        if known(case)
            route = wrong_in[case["kind"]]
            route in routes && @test case[route] == "wrong"
            @test_broken all(route -> case[route] == "right", routes)
        else
            right = all(route -> case[route] == "right", routes)
            right || @error "not the value of plain Julia" text = case["text"] julia = case["plain Julia"] said = case["said"]
            @test right
        end
    end
    "jax" in routes || @test_skip "the JAX modules: RK_JAX_PYTHON names no Python"
end
