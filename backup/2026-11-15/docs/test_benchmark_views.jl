using Test

include(joinpath(@__DIR__, "kernel_examples.jl"))
Base.include(ReactiveKernelMethodsDocs, joinpath(@__DIR__, "result_views.jl"))

function artifact_contract(result)
    blocks = result.content
    raw = [block.content for block in blocks
           if block isa ReactiveKernelMethodsDocs.RawHTML]
    plots = filter(html -> occursin("artifact-kind=\"aov-panel\"", html), raw)
    tables = filter(html -> occursin("artifact-kind=\"sortable-table\"", html), raw)
    ids = String[]
    for html in raw
        match_result = match(r"data-rk-artifact-id=\"([^\"]+)\"", html)
        isnothing(match_result) || push!(ids, only(match_result.captures))
    end
    (; plots, tables, ids)
end

# The sampler benchmark renderers moved here from the ReactiveKernels docs.
const FOCUSED_BENCHMARK_VIEWS = (
    :render_nuts_g7_benchmark => (1, 1),
    :render_nuts_reactant_benchmark => (1, 2),
    :render_probprog_mcmc_benchmark => (1, 3),
)

@testset "focused sampler benchmark renderer inventory" begin
    all_ids = String[]
    for (name, (expected_plots, expected_tables)) in FOCUSED_BENCHMARK_VIEWS
        contract = artifact_contract(getfield(ReactiveKernelMethodsDocs, name)())
        @test length(contract.plots) == expected_plots
        @test length(contract.tables) == expected_tables
        @test length(contract.ids) == expected_plots + expected_tables
        @test length(unique(contract.ids)) == length(contract.ids)
        append!(all_ids, contract.ids)
    end
    @test length(unique(all_ids)) == length(all_ids)
end
