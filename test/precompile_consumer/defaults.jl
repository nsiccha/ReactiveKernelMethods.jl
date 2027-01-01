# Run in a fresh process in the consumer's original environment. The rule
# tests use real directories without changing DEPOT_PATH or building an image
# for each case.
using Test
import ReactiveKernelMethods as RKM

@testset "NUTS precompile defaults" begin
    mktempdir() do dir
        depot = mkpath(joinpath(dir, "depot"))
        store = joinpath(depot, "packages", "ReactiveKernelMethods")
        installed = mkpath(joinpath(store, "Ab2cD"))
        unpacked = mkpath(joinpath(dir, "unpacked"))
        depots = [joinpath(dir, "missing"), depot]
        choose(setting, path) = RKM._precompile_nuts(setting, path, depots)

        @test choose(nothing, installed) === :julia
        @test choose(nothing, mkpath(joinpath(store, "aB12"))) === :julia
        @test choose(nothing, mkpath(joinpath(store, "unpacked"))) === :none
        @test choose(nothing, unpacked) === :none
        @test RKM._precompile_nuts(nothing, installed, [dir]) === :none
        @test RKM._precompile_nuts(nothing, relpath(installed), [relpath(depot)]) === :julia
        if !Sys.iswindows() # Making a symlink can require extra privileges on Windows.
            alias = joinpath(dir, "alias")
            symlink(depot, alias)
            @test RKM._precompile_nuts(nothing, installed, [alias]) === :julia
        end

        # A checkout even inside the store takes the small build. Test both a
        # worktree's file and a clone's directory, where the path alone would
        # otherwise select Julia sampling.
        worktree = mkpath(joinpath(store, "Ab2cE"))
        touch(joinpath(worktree, ".git"))
        clone = mkpath(joinpath(store, "Ab2cF"))
        mkdir(joinpath(clone, ".git"))
        @test choose(nothing, worktree) === :none
        @test choose(nothing, clone) === :none
        for root in (installed, unpacked, worktree, clone)
            @test choose(true, root) === :full
            @test choose(false, root) === :none
            @test_throws ArgumentError choose("true", root)
            @test_throws ArgumentError choose(1, root)
        end
    end

    prefs = Base.get_preferences(Base.PkgId(RKM).uuid)
    expected = get(prefs, "precompile_workload", true) ?
        RKM._precompile_nuts(RKM._nuts_preference(), pkgdir(RKM)) : :none
    @test RKM._NUTS_WORKLOAD[] == (expected !== :none)
    @test Base.get_extension(RKM, :ReactiveKernelMethodsJAXExt) === nothing
    @test !RKM.ReactiveKernels.Emission.has_target(:jax)
    @test isempty(RKM._NUTS_ENTRIES)
    @test RKM._NUTS_VARIATES[] === nothing
end
