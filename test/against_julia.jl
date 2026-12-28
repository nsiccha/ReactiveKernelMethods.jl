# Small texts of updates beside the same texts in plain Julia, on the interpreter, in compiled Julia and as a JAX module.
# The texts come from tables (against_julia/forms.toml): one or more for each form, that is for a place in an update and
# the kind of what stands in it. Two parts run here:
#
# - A few texts that are right on every route, with every place and every kind of such a text at least once.
# - Those that are known to give another value than plain Julia without a word (against_julia/known_wrong.toml), as
#   broken tests. One that becomes right fails here, and is then taken out of that list.
#
# All texts run by hand (against_julia/run.jl), and against_julia/outcomes.toml has what became of each.
using Test

module AgainstJulia
include("against_julia/texts.jl")
include("against_julia/functions.jl")
include("against_julia/compare.jl")
end

@testset "texts of updates beside plain Julia" begin
    AJ = AgainstJulia
    jax = haskey(ENV, "RK_JAX_PYTHON")
    routes = jax ? AJ.Compare.ROUTES : (:interpreter, :julia)
    chosen = AJ.Texts.fixed()
    known = AJ.Texts.known_wrong()
    dir = mktempdir()
    name = i -> "text_$(lpad(i, 3, '0'))"
    right = [AJ.Compare.compare(text; routes, dir, name=name(i)) for (i, text) in enumerate(chosen)]
    wrong = [AJ.Compare.compare(text; routes, dir, name=name(length(chosen) + i), julia) for (i, (; text, julia)) in enumerate(known)]
    jax && AJ.Compare.run_jax!([right; wrong], dir)
    told(case, route) = haskey(case.routes, :build) ? case.routes[:build] : case.routes[route]
    @testset "$(AJ.Texts.title(case.text))" for case in right
        for route in routes
            outcome = told(case, route)
            outcome.verdict === :right ||
                @error "another value than plain Julia, or none" route text = AJ.Texts.line(case.text) julia = case.expected outcome
            @test outcome.verdict === :right
        end
    end
    @testset "known: $(case.text.kind)" for case in wrong
        # A text that is refused is no fault any more, but it is not right either: take it out of the list then.
        @test told(case, :interpreter).verdict === :wrong
        @test_broken all(route -> told(case, route).verdict === :right, routes)
    end
    jax || @test_skip "the JAX modules: RK_JAX_PYTHON names no Python"
end
