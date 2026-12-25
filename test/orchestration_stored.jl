# The bundles under test/generated/orchestration are what
# test/orchestration_export.jl writes. test/fit_acceptance.py, test/fit_edges.py
# and test/check_fixed_baseline.py fit them. A stored file that is out of date
# puts those checks on a method as an earlier version wrote it, and they pass:
# this is the check that the stored files are what the package writes now.
using Test

include(joinpath(@__DIR__, "orchestration_export.jl"))

# The bytes of every file below `directory`, by the file's path from there.
orchestration_files(directory) = Dict(relpath(joinpath(root, name), directory) => read(joinpath(root, name))
    for (root, _, names) in walkdir(directory) for name in names)

@testset "the stored bundles of the fit runner's checks match the compiler" begin
    stored = orchestration_files(joinpath(@__DIR__, "generated", "orchestration"))
    written = mktempdir() do directory
        export_orchestration_fixtures(directory)
        orchestration_files(directory)
    end
    # A file that only one of the two sides has is stale too.
    names = sort!(collect(union(keys(stored), keys(written))))
    stale = [name for name in names if get(stored, name, nothing) != get(written, name, nothing)]
    isempty(stale) || @info "Refresh with `julia --project=test test/orchestration_export.jl`" stale
    @test isempty(stale)
end
