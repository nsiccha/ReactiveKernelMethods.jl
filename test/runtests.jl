using Pkg

const _REPOSITORY_ROOT = normpath(joinpath(@__DIR__, ".."))
const _ROOT_PROJECT = joinpath(_REPOSITORY_ROOT, "Project.toml")
const _LOCAL_PACKAGE_PATHS = (
    joinpath(_REPOSITORY_ROOT, "packages", "ReactiveKernelsNUTSExamples"),
    joinpath(_REPOSITORY_ROOT, "packages", "ReactiveKernelsStreamingStats"),
    joinpath(_REPOSITORY_ROOT, "packages", "ReactiveKernelsHMCDiagnostics"),
    joinpath(_REPOSITORY_ROOT, "packages", "ReactiveKernelsHMCExamples"),
)

# `Pkg.test` evaluates this file in a temporary test environment. Julia 1.10
# ignores the nested projects' `[sources]` entries, so materialize the local
# packages before loading the suite. A direct `julia --project=<env>
# test/runtests.jl` uses that prepared environment unchanged.
if !samefile(Base.active_project(), _ROOT_PROJECT) &&
   !haskey(Pkg.project().dependencies, "ReactiveKernelsNUTSExamples")
    Pkg.develop([PackageSpec(path = path) for path in _LOCAL_PACKAGE_PATHS])
end

using ReactiveKernels
using ReactiveKernelMethods
using ReactiveKernelMethods: @kernel
import ReactiveKernelsNUTSExamples
using Test

const _GROUPS = (
    "core" => (
        "test_changelog.jl",
        "test_runtests_selector.jl",
        "test_markers.jl",
        "test_kernel_stateful.jl",
        "test_kernel_methodir.jl",
        "test_kernel_factory.jl",
        "test_kernel_lowering.jl",
        "test_kernel_codegen.jl",
        "test_kernel_control.jl",
        "test_kernel_control_regressions.jl",
        "test_kernel_nuts.jl",
        "test_nuts_docs_fixture.jl",
        "test_reactivehmc_algorithm_corpus.jl",
        "test_reactivehmc_corpus_docs.jl",
        "test_walnuts_external_corpus.jl",
        "test_walnuts_docs_fixture.jl",
        "test_reactivehmc_rke_fixture.jl",
        "test_reactivehmc_rke_compiler.jl",
        "test_reactivehmc_hmc_fixture.jl",
        "test_compiler_docs.jl",
    ),
    "acceptance-compiler" => (
        "test_effect_boundary.jl",
        "test_transpiled_program.jl",
        "test_reactivehmc_hmc_compiler.jl",
        "test_finite_structural_container.jl",
    ),
    "acceptance-runtime" => (
        "test_kernel_adaptation.jl",
        "test_deterministic_ast_samplers.jl",
        "test_hmc.jl",
        "test_pathfinder.jl",
        "test_pathfinder_docs.jl",
        "test_reactive_sampler_baseline.jl",
        "test_sampler_benchmark_smoke.jl",
    ),
    # Long: on Julia 1.12+ the native-NUTS file takes 7-29 minutes and the
    # mutation-profile file 25 to over 40 (Julia 1.10: 3-4 and 8-10).
    "acceptance-samplers" => (
        "test_kernel_nuts_native.jl",
        "test_mutation_profile_b.jl",
        "test_reactive_nuts.jl",
        "test_reactive_adaptation.jl",
        "test_online_stats_example.jl",
        "test_nutpie_diagonal_adaptation.jl",
        "test_reactivehmc_phasepoint_receipt.jl",
        "test_reactivehmc_integrator_fixture.jl",
        "test_reactivehmc_endpoint_specs.jl",
        "test_reactivehmc_statistics_receipt.jl",
        "test_reactivehmc_statistics_fixture.jl",
        "test_reactivehmc_statistics_compiler.jl",
    ),
)

const _ALL_FILES = Tuple(Iterators.flatten(last.(_GROUPS)))
@assert allunique(_ALL_FILES)
@assert all(isfile(joinpath(@__DIR__, file)) for file in _ALL_FILES)

# Each argument names a group, "acceptance" (every acceptance group), or one
# file (with or without `.jl`). No argument runs everything.
function _select_test_files(selectors)
    isempty(selectors) && return _ALL_FILES
    requested = Set{String}()
    for selector in selectors
        group = filter(g -> first(g) == selector ||
                            (selector == "acceptance" && startswith(first(g), "acceptance")),
                       _GROUPS)
        if !isempty(group)
            foreach(g -> union!(requested, last(g)), group)
            continue
        end
        file = endswith(selector, ".jl") ? selector : selector * ".jl"
        file in _ALL_FILES || throw(ArgumentError(
            "unknown test selector $(repr(selector)). Groups: " *
            join(first.(_GROUPS), ", ") * ", acceptance. Files: " * join(_ALL_FILES, ", ")))
        push!(requested, file)
    end
    Tuple(file for file in _ALL_FILES if file in requested)
end

const _SELECTED_TEST_FILES = _select_test_files(ARGS)

include(joinpath(@__DIR__, "..", "examples", "nuts_runtime.jl"))
using .ReactiveKernelsNUTSExample
include(joinpath(@__DIR__, "fixtures", "reactivehmc_algorithm_corpus_setup.jl"))

@testset "ReactiveKernelMethods" begin
    for file in _SELECTED_TEST_FILES
        started = time_ns()
        println(stderr, "[ReactiveKernelMethods tests] begin ", file)
        flush(stderr)
        try
            include(file)
        finally
            elapsed = round((time_ns() - started) / 1.0e9; digits=1)
            println(stderr, "[ReactiveKernelMethods tests] finish ", file,
                    " (", elapsed, " s)")
            flush(stderr)
        end
    end
end
