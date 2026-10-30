using Test

_methods_docs_lf(text) = replace(text, "\r\n" => "\n", "\r" => "\n")

@testset "iterative-method compiler and sampler pages keep their contracts" begin
    root = joinpath(@__DIR__, "..")
    page = _methods_docs_lf(read(joinpath(root, "docs", "src", "compiler.md"), String))
    make = _methods_docs_lf(read(joinpath(root, "docs", "make.jl"), String))
    readme = _methods_docs_lf(read(joinpath(root, "README.md"), String))
    nuts_reactant = _methods_docs_lf(read(joinpath(root, "docs", "src", "nuts-reactant.md"), String))

    @test occursin("\"Iterative-method compiler\" => \"compiler.md\"", make)
    @test occursin("warnonly = false", make)

    nuts = _methods_docs_lf(read(joinpath(root, "docs", "src", "nuts.md"), String))
    @test occursin("not an RK package API", nuts)
    @test occursin("external NUTS compiler-acceptance exemplar", nuts)
    @test occursin("The former `@rk_pure`,", nuts)
    @test occursin("declarations have been removed", nuts)
    @test occursin("The source below is the macro-free executable fixture", nuts)

    # RK's Reactant path is removed; its NUTS result stays on a static,
    # historical receipt page rather than on README, index, or the
    # source-oriented NUTS page.
    for marker in (
            "**Historical receipt.**",
            "packages/ReactiveKernelsNUTSExamples/src/nuts_runtime/kernel_nuts_reactant.jl",
            "test/test_kernel_nuts_reactant.jl",
            "render_nuts_reactant_benchmark()",
            "benchmark/receipts/nuts-reactant-v1.toml",
            "one synchronous CPU call per full-depth\ntransition",
            "pre-generated momentum, direction, and exponential\nbundles",
            "It is not adaptation",
            "Neither is loaded or run by this page",
        )
        @test occursin(marker, nuts_reactant)
    end
    @test !occursin("adaptive NUTS remains CPU-only", readme)
    # Stateful kernels are authored with this package's `@kernel`, imported
    # explicitly because ReactiveKernels exports its own.
    @test occursin("using ReactiveKernelMethods: @kernel", page)
    @test occursin("using ReactiveKernelMethods: @kernel", readme)
    @test !occursin("Adaptive NUTS is currently a CPU sampler", nuts)

    for heading in (
        "## API map",
        "## Source-captured method compiler",
        "### Functional stateful methods and nested state contracts",
        "### Prototype-derived finite structural containers",
        "## What the NUTS proof does and does not establish",
        "## Definitive support matrix",
        "## How to read a rejection",
    )
        @test occursin(heading, page)
    end

    for contract in (
        "does not call\n`code_lowered`",
        "Validity changes are exception-safe but values are not transactionally rolled\nback",
        "`structured_state_port(compiled_transition)`",
        "`StatefulStateValue`",
        "`rng_provider(State; normal_fill, bool_draw, exp_draw)`",
        "`OrderedRNGReplay`",
        "`effect_lowering_port`",
        "`total_functional_lowering`",
        "`initial_transition_effects(transition)`",
        "`transition_with_effects(transition)`",
        "`drain_observations!(transition, result)`",
        "internal conservative compiler rule",
        "a fill count, and\na sticky overflow flag",
        "explicitly recompile",
        "one global\nordered event tape/cursor",
        "Native execution\ntherefore uses a standard Julia `AbstractRNG` directly",
        "exact recursive state layout, owned-array axes,\ncanonical aliases",
        "It does\nnot mislabel that token as an ordinary source callback",
        "authored Float64 `randexp`\nresult",
        "Sampler acceptance does not require bit matching or a fixed numerical distance",
        "does not restrict compiler optimization to reproduce a\nreference rounding pattern",
        "valid trajectories, termination, divergence handling, RNG consumption",
        "widened Float64 normal tape is rejected",
        "None of this lowering dispatches on sampler, geometry,\nmethod, or field names",
        "former `@rk_pure`, `@rk_borrows`, and `@rk_rng` declarations have\nbeen removed",
        "`@node` is unrelated to this removal boundary",
        "not** a general Julia-recursion compiler proof",
        "`compile_state_transition(spec, transition, endpoint_args;",
        "Such a loop is retained: its body is\ncompiled once",
        "do not add geometry or integrator cases to compiler code",
        "fixed-capacity\nstructural vectors",
        "`Diagonal` and `Cholesky` wrappers",
        "one typed numeric\ncolumn per logical owned leaf group",
        "topology-aware read, write, copy, swap, and whole-container\nselect",
        "Output validation\nhappens before reconstruction",
        "`Base.abs` is admitted here only for one builtin\n`AbstractFloat` scalar",
        "`Base.div` requires two operands of the identical\nbuiltin non-`Bool` integer type",
        "not a general exported container API",
    )
        @test occursin(contract, page)
    end
    # The page is static: no build-executed panels, and every fence closes.
    @test !occursin("```@eval", page)
    @test count(==("```"), split(page, '\n')) ==
          count(line -> startswith(line, "```") && line != "```", split(page, '\n'))
end

@testset "moved sampler pages are navigated and carry their review banner" begin
    root = joinpath(@__DIR__, "..")
    make = read(joinpath(root, "docs", "make.jl"), String)
    nuts = read(joinpath(root, "docs", "src", "nuts.md"), String)
    walnuts = read(joinpath(root, "docs", "src", "walnuts.md"), String)
    @test occursin("Compiler/runtime execution is disabled in docs", nuts)
    @test occursin("Compiler status: not executed during the docs build", walnuts)
    @test occursin("NUTS source and receipts (not executed)", make)
    @test occursin("WALNUTS-D source (not executed)", make)
    for page in ("pathfinder.md", "reactivehmc-corpus.md", "nuts.md",
                 "nutpie-diagonal.md", "walnuts.md", "online-stats.md",
                 "nuts-reactant.md")
        @test occursin("\"$page\"", make)
        body = read(joinpath(root, "docs", "src", page), String)
        @test length(split(body, "render_review_status(:frozen_sampling)")) - 1 == 1
    end
end
