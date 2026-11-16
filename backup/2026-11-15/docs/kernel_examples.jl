module ReactiveKernelMethodsDocs

using Base64
using Documenter
using LinearAlgebra
using Markdown
using ReactiveKernels
using ReactiveKernelMethods: @kernel
using ReactiveKernelMethods
using ReactiveKernelsStreamingStats
using TOML

struct RawHTML
    content::String
end

# DocumenterVitepress prefers image/svg+xml over text/html when both are
# showable. Wrap a rich result when the docs specifically require its
# interactive HTML surface rather than the static SVG fallback.
struct HTMLResult{T}
    content::T
end

function Base.show(io::IO, mime::MIME"text/html", result::HTMLResult)
    html = sprint(show, mime, result.content; context = io)
    # DocumenterVitepress places HTML results inside a JavaScript template
    # literal. Preserve backslashes across that boundary so embedded scripts,
    # JSON escapes, and regular expressions reach the browser intact.
    print(io, replace(html, "\\" => "\\\\"))
end

function html_result(content)
    showable(MIME"text/html"(), content) || error(
        "docs HTML result must provide a text/html display",
    )
    HTMLResult(content)
end

# Julia 1.10's stdlib Markdown predates Markdown.HTMLBlock. Teach the
# Documenter-owned MarkdownAST conversion about this docs-only block so @eval
# results can contain real HTML instead of a printed Julia value.
Documenter.MarkdownAST._convert_block(
    nodefn::Documenter.MarkdownAST.NodeFn,
    block::RawHTML,
) = nodefn(Documenter.RawNode(:html, block.content))

function _example_title(name::Symbol)
    join(uppercasefirst.(split(string(name), '_')), " ")
end

function _plain_repr(value)
    sprint(show, MIME"text/plain"(), value; context = :limit => false)
end

function _generated_source(expr::Expr)
    sprint(Base.show_unquoted, expr; context = :limit => false)
end

# Vitepress/Shiki amplifies a single long generated-code line into several MiB
# of highlighted HTML/JS. Preserve the executed artifact and its exact output in
# the build gate, but give readers a bounded generated preview rather than
# highlighting megabytes of inlined constants.
function _display_code(label::AbstractString, code::AbstractString;
                       max_bytes::Int = 64 * 1024)
    sizeof(code) <= max_bytes && return code
    lines = split(code, '\n'; keepempty = true)
    head_lines = first(lines, 24)
    tail_lines = last(lines, 12)
    while sizeof(join(vcat(head_lines, ["…"], tail_lines), '\n')) > max_bytes &&
          length(head_lines) > 4 && length(tail_lines) > 2
        if length(head_lines) > length(tail_lines)
            head_lines = head_lines[1:(end - 1)]
        else
            tail_lines = tail_lines[2:end]
        end
    end
    omitted_bytes = sizeof(code) -
        sizeof(join(vcat(head_lines, tail_lines), '\n'))
    return join(vcat(
        head_lines,
        [
            "# … display bounded for docs build memory …",
            "# $(length(lines)) lines total; about $(Base.format_bytes(sizeof(code))) total,",
            "# about $(Base.format_bytes(max(omitted_bytes, 0))) omitted here.",
        ],
        tail_lines,
    ), '\n')
end

function _generated_source(expr::Expr, context, label)
    expr == code_expr(context) || error("$label generated expression changed")
    sprint(print, Base.remove_linenums!(deepcopy(expr)))
end

function _dag_html(plan::Plan)
    # The docs content column is deliberately narrow. A top-to-bottom layout
    # keeps labels readable there without changing the public API's horizontal
    # default for wider notebook and standalone surfaces.
    view = visualize(plan; orientation = :vertical)
    mime = MIME"text/html"()
    showable(mime, view) || error(
        "visualize(plan) must provide the interactive text/html docs surface",
    )
    html = sprint(show, mime, view; context = :limit => false)
    payload = base64encode(html)
    """
<ClientOnly>
  <div v-exec-scripts="'$payload'"></div>
</ClientOnly>
"""
end

function _evaluate_source(mod::Module, displayed::AbstractString)
    parsed = Meta.parseall(displayed; filename = "reactive-kernels-doc-example.jl")
    expressions = parsed.head === :toplevel ? parsed.args : Any[parsed]
    for expression in expressions
        expression isa LineNumberNode && continue
        Core.eval(mod, expression)
    end
    nothing
end

function setup_online_stats!(mod::Module)
    if !isdefined(mod, :OnlineStatsExample)
        Base.include(mod, joinpath(@__DIR__, "..", "examples", "online_stats.jl"))
    end
    Core.eval(mod, :(using Statistics))
    Core.eval(mod, :(using ReactiveKernelsNUTSExamples: NUTSDiagnostics))
    Core.eval(mod, :(using .OnlineStatsExample:
        MomentsAccumulator, HMCDiagnosticsAccumulator,
        OnlineMoments, OnlineDiagnostics, online_moments, online_diagnostics))
    nothing
end

function _source_between(source::AbstractString, start_marker::AbstractString,
                         stop_marker::AbstractString)
    start = findfirst(start_marker, source)
    start === nothing && error("docs source marker is missing: $start_marker")
    search_from = nextind(source, last(start))
    stop = findnext(stop_marker, source, search_from)
    stop === nothing && error("docs source stop marker is missing: $stop_marker")
    duplicate = findnext(start_marker, source, search_from)
    duplicate === nothing || error("docs source marker is ambiguous: $start_marker")
    strip(source[first(start):prevind(source, first(stop))], '\n')
end

"""
    render_online_stats_welford_source() -> Markdown.MD

Render the exact build-loaded, method-bearing `@kernel welford_var` definition
from `ReactiveKernelsStreamingStats`. The page therefore cannot drift from the
executable ReactiveHMC-shaped source it describes.
"""
function render_online_stats_welford_source()
    path = joinpath(pkgdir(ReactiveKernelsStreamingStats), "src",
                    "ReactiveKernelsStreamingStats.jl")
    source = read(path, String)
    Markdown.MD(Any[Markdown.Code(
        "julia", _source_between(
            source,
            "@kernel welford_var(template::AbstractVector)",
            "# -- END DOCS: ReactiveHMC Welford @kernel --",
        ))])
end

function _nutpie_kernel_sources()
    path = joinpath(pkgdir(ReactiveKernelMethods), "examples",
                    "nutpie_diagonal_adaptation.jl")
    source = read(path, String)
    initialize = _source_between(
        source,
        "@kernel nutpie_diagonal_initialize(",
        "# One functional adaptation step.",
    )
    adaptation = _source_between(
        source,
        "@kernel nutpie_diagonal_adaptation(",
        "const INITIALIZE_INPUTS",
    )
    (; path, initialize, adaptation)
end

function _port_call_source(kernel_name::AbstractString, spec_name::AbstractString,
                           inputs, outputs)
    input_lines = join(("        " * string(name) for name in inputs), ",\n")
    string(
        kernel_name, " = prepare(", spec_name, ";\n",
        "    have = ", repr(inputs), ",\n",
        "    want = ", repr(outputs), ",\n",
        ")\n",
        "result = ", kernel_name, "(\n", input_lines, ",\n)",
    )
end

"""
    render_nutpie_diagonal_adaptation() -> Markdown.MD

Read the two real nutpie diagonal-adaptation `@kernel` definitions from their
example-owned source, execute their native prepared forms, and render the live
generated kernels and exact plans through the shared three-pane docs UI.
"""
function render_nutpie_diagonal_adaptation()
    example = Main.NutpieDiagonalAdaptationExample
    sources = _nutpie_kernel_sources()

    initialize_inputs = (;
        position = copy(example.ORACLE_INPUTS.init_position),
        gradient = copy(example.ORACLE_INPUTS.init_gradient),
    )
    initialize_output = Base.invokelatest(
        example.initialize_kernel, Tuple(initialize_inputs)...)
    initialize_source = string(
        sources.initialize, "\n\n",
        _port_call_source(
            "initialize_kernel", "nutpie_diagonal_initialize",
            example.INITIALIZE_INPUTS, example.INITIALIZE_OUTPUTS,
        ),
    )

    initial = example.initial_state(
        example.ORACLE_INPUTS.init_position,
        example.ORACLE_INPUTS.init_gradient,
    )
    first_step = example.ORACLE_INPUTS.steps[1]
    state = example.advance(
        initial, first_step.position, first_step.gradient;
        is_good = first_step.is_good,
        switch_now = first_step.switch_now,
        adapt_now = first_step.adapt_now,
    )
    step = example.ORACLE_INPUTS.steps[2]
    adaptation_values = (
        state.draw_mean, state.draw_variance,
        state.grad_mean, state.grad_variance, state.count,
        state.background_draw_mean, state.background_draw_variance,
        state.background_grad_mean, state.background_grad_variance,
        state.background_count, state.stds, state.inv_stds,
        state.transformation_mean, state.logdet, state.transformation_id,
        step.position, step.gradient,
        step.is_good, step.switch_now, step.adapt_now,
    )
    adaptation_inputs = NamedTuple{example.ADAPTATION_INPUTS}(adaptation_values)
    adaptation_output = Base.invokelatest(
        example.adaptation_kernel, Tuple(adaptation_inputs)...)
    adaptation_source = string(
        sources.adaptation, "\n\n",
        _port_call_source(
            "adaptation_kernel", "nutpie_diagonal_adaptation",
            example.ADAPTATION_INPUTS, example.ADAPTATION_OUTPUTS,
        ),
    )

    artifacts = (
        (;
            name = :nutpie_diagonal_initialize,
            origin = relpath(sources.path, pkgdir(ReactiveKernelMethods)),
            source = initialize_source,
            inputs = initialize_inputs,
            kernel = example.initialize_kernel,
            output = initialize_output,
            generated = code_expr(example.initialize_kernel),
            dag = example.initialize_kernel.plan,
        ),
        (;
            name = :nutpie_diagonal_adaptation,
            origin = relpath(sources.path, pkgdir(ReactiveKernelMethods)),
            source = adaptation_source,
            inputs = adaptation_inputs,
            kernel = example.adaptation_kernel,
            output = adaptation_output,
            generated = code_expr(example.adaptation_kernel),
            dag = example.adaptation_kernel.plan,
        ),
    )
    rendered = render_examples(artifacts)
    foreach(artifact -> _record_reactivehmc_docs_interaction!(artifact.name), artifacts)
    rendered
end

# The ONE shared three-view UI (Raw input / Generated kernel / Compute DAG). Both
# the stateless PreparedKernel path and the ReactiveProgram path emit through this;
# there is no second renderer. `generated` is a display-only readable copy of the
# compiled AST; `dag` is the exact `Plan` consumed by `visualize`.
function _three_pane_blocks!(blocks, artifact_id, title, source, generated, dag::Plan)
    stable_id = _html_escape("example:" * string(artifact_id))
    push!(blocks, RawHTML("""
<h2>$(title)</h2>
<div class="rk-example" data-rk-example data-rk-artifact-id="$stable_id"
     data-rk-artifact-kind="example-panel">
<div data-rk-pane="source">
"""))
    push!(blocks, Markdown.Code("julia", _display_code("source", source)))
    push!(blocks, RawHTML("""
</div>
<div data-rk-pane="kernel">
"""))
    push!(blocks, Markdown.Code("julia", _display_code("generated", generated)))
    push!(blocks, RawHTML("""
</div>
<div data-rk-pane="dag">
$(_dag_html(dag))
</div>
</div>
"""))
    blocks
end

"""
    render_examples(artifacts) -> Markdown.MD

Render executable documentation artifacts in the standard three-view UI. Each
artifact supplies its exact raw source/call, the raw `code_expr` captured from
the executed `PreparedKernel`, and the selected `Plan` consumed by `visualize`.
The Generated kernel pane derives a readable, display-only expression from the
raw AST and that plan without changing either artifact.
"""
function render_examples(artifacts)
    blocks = Any[]
    for artifact in artifacts
        artifact.kernel isa PreparedKernel || error(
            "$(artifact.name) did not provide a PreparedKernel",
        )
        artifact.dag === artifact.kernel.plan || error(
            "$(artifact.name) DAG is not its PreparedKernel plan",
        )
        artifact.generated == code_expr(artifact.kernel) || error(
            "$(artifact.name) generated view is not its PreparedKernel code_expr",
        )

        source = string(
            "# Origin: ", artifact.origin, "\n",
            artifact.source, "\n\n",
            "# Executed input\n", _plain_repr(artifact.inputs), "\n\n",
            "# Actual output\n", _plain_repr(artifact.output),
        )
        generated = _generated_source(
            artifact.generated, artifact.kernel, artifact.name,
        )
        _three_pane_blocks!(
            blocks, artifact.name, _example_title(artifact.name),
            source, generated, artifact.dag,
        )
    end
    Markdown.MD(blocks)
end

"""
    execute_example(mod, code; result=:docs_example) -> Markdown.MD

Evaluate the exact displayed Julia source and render the resulting prepared
kernel through the standard three-view UI. The source must bind `result` to a
named tuple with `name`, `origin`, `inputs`, `kernel`, and `output` fields.
"""
function execute_example(mod::Module, code::AbstractString;
                         result::Symbol = :docs_example, setup = nothing,
                         gate::Bool = false)
    displayed = strip(code, '\n')
    Core.eval(mod, :(using ReactiveKernels))
    Core.eval(mod, :(using ReactiveKernelMethods: @kernel))
    setup === nothing || setup(mod)
    _evaluate_source(mod, displayed)
    executed = Core.eval(mod, result)
    executed.kernel isa PreparedKernel || error(
        "$(executed.name) did not produce a PreparedKernel",
    )
    # The displayed source may have included fresh recipe methods into the page
    # sandbox. Re-run through the latest world so this validation exercises the
    # actual kernel without tripping Julia's world-age boundary.
    observed = Base.invokelatest(executed.kernel, Tuple(executed.inputs)...)
    isequal(observed, executed.output) || error(
        "$(executed.name) displayed output does not match a fresh kernel execution",
    )
    artifact = merge(
        executed,
        (;
            source = displayed,
            generated = code_expr(executed.kernel),
            dag = executed.kernel.plan,
        ),
    )
    rendered = render_examples((artifact,))
    gate && _record_ppl_execution!(executed.name)
    rendered
end

"""
    render_inert_source(source) -> Markdown.MD

Render `source` as a static, non-executed Julia code block. Used for a
reverse-mode AD example whose executable authority is the package test suite, so
the docs build displays it as source and carries no Enzyme/LLVM autodiff
toolchain (user decision `00jueci`).
"""
render_inert_source(source::AbstractString) =
    Markdown.MD(Markdown.Code("julia", strip(source, '\n')))

# Pathfinder is an external compiler-acceptance artifact, so the documentation
# loads its reviewed benchmark fixture instead of maintaining a second copy of
# the mathematics.  The raw pane is extracted from that same file through the
# full prepare boundary; the generated panes and DAGs come from the actual
# PreparedKernels constructed during the docs build.
const _PATHFINDER_FIXTURE_PATH = normpath(joinpath(
    @__DIR__, "..", "benchmark", "pathfinder_kernel_authoring_fixture.jl",
))
const _PATHFINDER_JL_FIXTURE_PATH = normpath(joinpath(
    @__DIR__, "..", "benchmark", "pathfinder_jl_kernel_authoring_fixture.jl",
))

function _pathfinder_authored_source()
    source = replace(
        read(_PATHFINDER_FIXTURE_PATH, String),
        "\r\n" => "\n",
        "\r" => "\n",
    )
    start_marker = "@kernel pathfinder_candidate("
    stop_marker = "\n\"\"\"Run the same prepared candidate kernel"
    start = findfirst(start_marker, source)
    stop = findfirst(stop_marker, source)
    start === nothing && error("Pathfinder fixture lost its authored @kernel")
    stop === nothing && error("Pathfinder fixture lost its prepare boundary")
    first(start) < first(stop) || error("Pathfinder fixture source markers are reversed")
    strip(source[first(start):(first(stop) - 1)], '\n')
end

function _pathfinder_jl_authored_source()
    source = replace(
        read(_PATHFINDER_JL_FIXTURE_PATH, String),
        "\r\n" => "\n",
        "\r" => "\n",
    )
    start_marker = "@kernel pathfinder_jl_compact_candidate("
    stop_marker = "\nconst PATHFINDER_JL_OUTPUTS"
    start = findfirst(start_marker, source)
    stop = findfirst(stop_marker, source)
    start === nothing && error("Pathfinder.jl fixture lost its authored @kernel")
    stop === nothing && error("Pathfinder.jl fixture lost its prepare boundary")
    first(start) < first(stop) || error("Pathfinder.jl fixture source markers are reversed")
    strip(source[first(start):(first(stop) - 1)], '\n')
end

function _source_locked_prepared_artifact(
        interaction::AbstractString,
        authored_source::AbstractString;
        setup = nothing,
        label::AbstractString = "docs interaction")
    displayed_interaction = strip(interaction, '\n')
    sandbox = Module(gensym(:SourceLockedDocsInteraction), true, true)
    Core.eval(sandbox, :(using ReactiveKernels, ReactiveKernelMethods))
    Core.eval(sandbox, :(using ReactiveKernelMethods: @kernel))
    setup === nothing || setup(sandbox)
    _evaluate_source(sandbox, displayed_interaction)
    executed = Core.eval(sandbox, :docs_example)
    executed.kernel isa PreparedKernel || error(
        "$label did not produce a PreparedKernel",
    )
    observed = Base.invokelatest(executed.kernel, Tuple(executed.inputs)...)
    isequal(observed, executed.output) || error(
        "$label displayed call does not reproduce its displayed output",
    )
    merge(
        executed,
        (;
            source = string(
                strip(authored_source, '\n'),
                "\n\n# Exact build-executed constructor / prepare / call\n",
                displayed_interaction,
            ),
            generated = code_expr(executed.kernel),
            dag = executed.kernel.plan,
        ),
    )
end

"""
    render_pathfinder_kernels(mod) -> Markdown.MD

Load the exact external Pathfinder fixtures and render two compiled cuts of the
paper-oriented graph plus the multi-history compact L-BFGS kernel transcribed
from Pathfinder.jl. Every panel executes its displayed constructor, `prepare`,
and call during the docs build and shares the standard Raw input / Generated
kernel / Compute DAG UI.
"""
function render_pathfinder_kernels(::Module)
    interactions = Main.ReactiveHMCDocsInteractions
    fixtures = (
        (;
            name = :pathfinder_inverse_bfgs_geometry,
            authored_source = _pathfinder_authored_source(),
            path = _PATHFINDER_FIXTURE_PATH,
        ),
        (;
            name = :pathfinder_local_gaussian_and_elbo,
            authored_source = _pathfinder_authored_source(),
            path = _PATHFINDER_FIXTURE_PATH,
        ),
        (;
            name = :pathfinder_jl_compact_history,
            authored_source = _pathfinder_jl_authored_source(),
            path = _PATHFINDER_JL_FIXTURE_PATH,
        ),
    )
    artifacts = map(fixtures) do fixture
        interaction = interactions.pathfinder_interaction(fixture.name)
        _source_locked_prepared_artifact(
            interaction, fixture.authored_source;
            setup = sandbox -> Base.include(sandbox, fixture.path),
            label = "Pathfinder $(fixture.name)",
        )
    end
    rendered = render_examples(artifacts)
    foreach(artifact -> _record_reactivehmc_docs_interaction!(artifact.name), artifacts)
    rendered
end

# The complete NUTS authoring surface is read as inert text at docs build time.
# The docs build deliberately does not include, parse, lower, compile, or execute
# this moving compiler/runtime fixture.
function _nuts_fixture_source()
    path = joinpath(pkgdir(ReactiveKernelMethods), "benchmark",
                    "nuts_kernel_authoring_fixture.jl")
    isfile(path) || error("NUTS authoring fixture is missing: $path")
    source = replace(read(path, String), "\r\n" => "\n", "\r" => "\n")
    expected = (
        :euclidean_phasepoint, :leapfrog!, :refresh_momentum!!, :nuts_stats!,
        :nuts_state, :nuts!!, :dual_averaging_state, :welford_var,
    )
    for name in expected
        marker = "@kernel $(name)("
        pattern = Regex("(?m)^@kernel " * string(name) * raw"\(")
        count = length(collect(eachmatch(pattern, source)))
        count == 1 || error(
            "NUTS fixture must contain $marker exactly once; found $count",
        )
    end
    rstrip(source)
end

render_nuts_complete_source() =
    Markdown.MD(Any[Markdown.Code("julia", _nuts_fixture_source())])

function _run_source_locked_interaction(source::AbstractString, expected::Symbol)
    displayed = strip(source, '\n')
    sandbox = Module(gensym(:SourceLockedKernelInteraction), true, true)
    Core.eval(sandbox, :(using ReactiveKernels, ReactiveKernelMethods))
    Core.eval(sandbox, :(using ReactiveKernelMethods: @kernel))
    _evaluate_source(sandbox, displayed)
    interaction = Core.eval(sandbox, :docs_interaction)
    interaction.name === expected || error(
        "source-locked docs interaction returned $(interaction.name), expected $expected",
    )
    interaction.kind in (
        :native_execution, :fixture_receipt_inspection,
        :compiler_frontier_execution,
    ) ||
        error("unexpected docs interaction kind: $(interaction.kind)")
    displayed, interaction
end

# --- ReactiveHMC compiler-corpus transparency ------------------------------

const EXPECTED_REACTIVEHMC_DOC_INTERACTIONS = (
    :pathfinder_inverse_bfgs_geometry,
    :pathfinder_local_gaussian_and_elbo,
    :pathfinder_jl_compact_history,
    :nutpie_diagonal_initialize,
    :nutpie_diagonal_adaptation,
    :euclidean_phasepoint,
    :relativistic_euclidean_phasepoint,
    :riemannian_phasepoint,
    :relativistic_riemannian_phasepoint,
    :riemannian_softabs_phasepoint,
    :relativistic_riemannian_softabs_phasepoint,
    :relativistic_kinetic_energy,
    :generalized_leapfrog,
    :implicit_midpoint,
    :statistics_state,
    :fixed_step_hmc,
)
const _REACTIVEHMC_DOC_INTERACTION_COUNTS =
    Dict(name => 0 for name in EXPECTED_REACTIVEHMC_DOC_INTERACTIONS)

function _record_reactivehmc_docs_interaction!(name::Symbol)
    haskey(_REACTIVEHMC_DOC_INTERACTION_COUNTS, name) ||
        error("unexpected ReactiveHMC docs example: $name")
    _REACTIVEHMC_DOC_INTERACTION_COUNTS[name] += 1
    nothing
end

function assert_reactivehmc_docs_interacted!()
    failures = String[]
    for name in EXPECTED_REACTIVEHMC_DOC_INTERACTIONS
        count = _REACTIVEHMC_DOC_INTERACTION_COUNTS[name]
        count == 1 ||
            push!(failures, "$name interacted $count times (expected exactly once)")
    end
    isempty(failures) || error(
        "ReactiveHMC documentation interaction gate failed:\n" *
        join(failures, "\n"),
    )
    nothing
end

function _normalized_source(path::AbstractString)
    isfile(path) || error("docs source authority is missing: $path")
    replace(read(path, String), "\r\n" => "\n", "\r" => "\n")
end

function _phasepoint_authored_sources()
    path = joinpath(
        pkgdir(Main.ReactiveKernelsHMCExamples), "src",
        "preexisting_reactivehmc.jl",
    )
    source = _normalized_source(path)
    euclidean_owner = _source_between(
        source,
        "function euclidean_phasepoint_kernels(",
        "function riemannian_phasepoint_kernels(",
    )
    riemannian_owner = _source_between(
        source,
        "function riemannian_phasepoint_kernels(",
        "function _softabs_jacobian(",
    )
    softabs_owner = _source_between(
        source,
        "function softabs_phasepoint_kernels(",
        "function leapfrog!(",
    )
    (;
        path,
        euclidean = _source_between(
            euclidean_owner, "    @kernel spec(", "\n    dpos_kernel =",
        ),
        riemannian = _source_between(
            riemannian_owner, "    @kernel spec(", "\n    geometry_kernel =",
        ),
        softabs = _source_between(
            softabs_owner, "    @kernel spec(", "\n    geometry_kernel =",
        ),
    )
end

function render_reactivehmc_phasepoints()
    expected = (
        :euclidean_phasepoint,
        :relativistic_euclidean_phasepoint,
        :riemannian_phasepoint,
        :relativistic_riemannian_phasepoint,
        :riemannian_softabs_phasepoint,
        :relativistic_riemannian_softabs_phasepoint,
    )
    authority = _phasepoint_authored_sources()
    authored = (
        authority.euclidean,
        authority.euclidean,
        authority.riemannian,
        authority.riemannian,
        authority.softabs,
        authority.softabs,
    )
    interactions = Main.ReactiveHMCDocsInteractions
    artifacts = map(expected, authored) do name, source
        _source_locked_prepared_artifact(
            interactions.phasepoint_interaction(name), source;
            label = "ReactiveHMC phase-point $name",
        )
    end
    rendered = render_examples(artifacts)
    foreach(artifact -> _record_reactivehmc_docs_interaction!(artifact.name), artifacts)
    rendered
end

function _methodir_capture(skeleton)
    registration = ReactiveKernelMethods.kernel_registration(skeleton)
    irs = ReactiveKernelMethods.method_irs(skeleton)
    !isempty(irs) || error("captured docs kernel has no MethodIR")
    all(ir -> ir.ok, irs) || error(
        "captured docs kernel contains rejected MethodIR: " *
        join((string(ir.id.name, ": ", ir.reason) for ir in irs if !ir.ok), "; "),
    )
    registration_view = (;
        kind = registration.kind,
        subject = hasproperty(registration, :subject) ? registration.subject : nothing,
        write_roots = hasproperty(registration, :write_roots) ?
            registration.write_roots : (),
        read_roots = hasproperty(registration, :read_roots) ?
            registration.read_roots : (),
    )
    methods = Tuple((;
        name = ir.id.name,
        control = ir.control,
        kind = ir.kind,
        formals = Tuple((;
            name = formal.name,
            kind = formal.kind,
            required = formal.required,
        ) for formal in ir.formals),
        effects = ir.effects,
    ) for ir in irs)
    _plain_repr((;
        registration = registration_view,
        ports = ReactiveKernels.kernel_port_names(skeleton),
        methods,
    ))
end

function _captured_source_block!(blocks, name::Symbol, title::AbstractString,
                                 origin::AbstractString, source::AbstractString,
                                 skeleton, interaction_source::AbstractString)
    capture = _methodir_capture(skeleton)
    displayed_interaction, interaction =
        _run_source_locked_interaction(interaction_source, name)
    boundary = interaction.kind === :native_execution ?
        "Native compiler execution" :
        "Fixture construction / MethodIR / independent-receipt inspection only"
    push!(blocks, RawHTML("""
<article class="rk-source-example" data-rk-source-authority="$(name)"
         data-rk-artifact-id="$(_html_escape("source-example:" * string(name)))"
         data-rk-artifact-kind="source-example"
         data-rk-interaction="$(name)"
         data-rk-interaction-kind="$(interaction.kind)">
<h3>$(title)</h3>
<p><strong>Source authority:</strong> <code>$(origin)</code></p>
<p><strong>Accepted boundary:</strong> $(boundary)</p>
<h4>Authored source</h4>
"""))
    push!(blocks, Markdown.Code("julia", source))
    push!(blocks, RawHTML("<h4>Compiler-captured MethodIR contract</h4>"))
    push!(blocks, Markdown.Code("julia", capture))
    push!(blocks, RawHTML("<h4>Exact build-executed interaction</h4>"))
    push!(blocks, Markdown.Code("julia", displayed_interaction))
    push!(blocks, RawHTML("<h4>Observed output</h4>"))
    push!(blocks, Markdown.Code("julia", _plain_repr(interaction.output)))
    push!(blocks, RawHTML("</article>"))
    _record_reactivehmc_docs_interaction!(name)
    blocks
end

function _reactivehmc_fixture_path(file::AbstractString)
    joinpath(pkgdir(ReactiveKernelMethods), "benchmark", file)
end

function render_reactivehmc_captured_sources(section::Symbol)
    blocks = Any[]
    if section === :rke
        path = _reactivehmc_fixture_path("reactivehmc_rke_kernel_fixture.jl")
        source = _normalized_source(path)
        snippet = _source_between(
            source, "@kernel rke(", "\n\nend # module ReactiveHMCRKEFixture",
        )
        _captured_source_block!(
            blocks, :relativistic_kinetic_energy,
            "Relativistic kinetic energy", relpath(path, pkgdir(ReactiveKernelMethods)),
            snippet, Main.ReactiveHMCRKEFixture.rke,
            Main.ReactiveHMCDocsInteractions.RKE_INTERACTION,
        )
    elseif section === :integrators
        path = _reactivehmc_fixture_path(
            "reactivehmc_integrator_kernel_fixture.jl",
        )
        source = _normalized_source(path)
        generalized = _source_between(
            source, "@kernel generalized_leapfrog!(", "@kernel implicit_midpoint!(",
        )
        midpoint = _source_between(
            source, "@kernel implicit_midpoint!(", "\n\nmultistep(",
        )
        origin = relpath(path, pkgdir(ReactiveKernelMethods))
        _captured_source_block!(
            blocks, :generalized_leapfrog, "Generalized leapfrog",
            origin, generalized,
            Main.ReactiveHMCIntegratorFixture.generalized_leapfrog!,
            Main.ReactiveHMCDocsInteractions.integrator_interaction(
                :generalized_leapfrog,
            ),
        )
        _captured_source_block!(
            blocks, :implicit_midpoint, "Implicit midpoint",
            origin, midpoint,
            Main.ReactiveHMCIntegratorFixture.implicit_midpoint!,
            Main.ReactiveHMCDocsInteractions.integrator_interaction(
                :implicit_midpoint,
            ),
        )
    elseif section === :statistics
        path = _reactivehmc_fixture_path(
            "reactivehmc_statistics_kernel_fixture.jl",
        )
        source = _normalized_source(path)
        snippet = _source_between(
            source, "@kernel statistics_state(",
            "\n\nfunction initial_statistics_sources(",
        )
        _captured_source_block!(
            blocks, :statistics_state,
            "Trajectory and sampling statistics",
            relpath(path, pkgdir(ReactiveKernelMethods)), snippet,
            Main.ReactiveHMCStatisticsFixture.statistics_state,
            Main.ReactiveHMCDocsInteractions.STATISTICS_INTERACTION,
        )
    elseif section === :hmc
        path = _reactivehmc_fixture_path("reactivehmc_hmc_kernel_fixture.jl")
        source = _normalized_source(path)
        snippet = _source_between(
            source, "@kernel hmc_state(",
            "\n\nend # module ReactiveHMCHMCFixture",
        )
        _captured_source_block!(
            blocks, :fixed_step_hmc, "Fixed-step HMC",
            relpath(path, pkgdir(ReactiveKernelMethods)), snippet,
            Main.ReactiveHMCHMCFixture.hmc_state,
            Main.ReactiveHMCDocsInteractions.FIXED_HMC_INSPECTION,
        )
    else
        error("unknown ReactiveHMC docs section: $section")
    end
    Markdown.MD(blocks)
end

_html_escape(value) = replace(
    string(value), '&' => "&amp;", '<' => "&lt;", '>' => "&gt;",
    '"' => "&quot;",
)

function render_reactivehmc_inventory()
    isdefined(Main, :ReactiveHMCAlgorithmCorpus) ||
        error("ReactiveHMC algorithm corpus was not loaded by docs/make.jl")
    corpus = Main.ReactiveHMCAlgorithmCorpus
    entries = corpus.CORPUS
    length(entries) == 17 ||
        error("ReactiveHMC docs inventory expected 17 entries; found $(length(entries))")
    io = IOBuffer()
    print(io, """<div class="rk-corpus-inventory">""")
    for entry in entries
        sources = join(entry.current_reactive_sources, ", ")
        capabilities = join(string.(entry.capabilities), ", ")
        print(io, """
<article data-rk-corpus-id="$(_html_escape(entry.id))">
<h3><code>$(_html_escape(entry.id))</code></h3>
<p><strong>Family:</strong> $(_html_escape(entry.family))</p>
<p><strong>Pinned upstream:</strong> <code>$(_html_escape(entry.upstream.file)):$(_html_escape(entry.upstream.lines))</code></p>
<p><strong>RK source authority:</strong> <code>$(_html_escape(sources))</code></p>
<p><strong>Acceptance boundary:</strong> $(_html_escape(entry.minimum_acceptance)); $(_html_escape(capabilities))</p>
</article>
""")
    end
    print(io, "</div>")
    Markdown.MD(Any[RawHTML(String(take!(io)))])
end

# WALNUTS-D is a smaller external compiler fixture whose page emphasizes a few
# mathematical/control slices and still offers its complete source. Read those
# bytes directly from the authoritative fixture as inert text: the page must
# never drift into hand-transcribed pseudocode, and the docs build must not load
# or compile the real @kernel definitions.
function _walnuts_fixture_source()
    path = joinpath(pkgdir(ReactiveKernelMethods), "benchmark",
                    "walnuts_kernel_authoring_fixture.jl")
    isfile(path) || error("WALNUTS-D authoring fixture is missing: $path")
    replace(read(path, String), "\r\n" => "\n", "\r" => "\n")
end

function _walnuts_source_between(source, first_line, next_line; drop_last = false)
    lines = split(source, '\n'; keepempty = true)
    first_index = findfirst(line -> startswith(line, first_line), lines)
    first_index === nothing && error(
        "WALNUTS-D docs source start anchor vanished: $first_line",
    )
    next_index = findnext(line -> startswith(line, next_line), lines,
                          first_index + 1)
    next_index === nothing && error(
        "WALNUTS-D docs source end anchor vanished: $next_line",
    )
    selected = collect(lines[first_index:(next_index - 1)])
    while !isempty(selected) && isempty(last(selected))
        pop!(selected)
    end
    drop_last && !isempty(selected) && pop!(selected)
    rstrip(join(selected, "\n"))
end

function render_walnuts_source(section::Symbol)
    source = _walnuts_fixture_source()
    snippet = if section === :state
        _walnuts_source_between(
            source,
            "@kernel walnuts_state(init; step_f, macro_time,",
            "    finiteorneginf(x) = begin",
        )
    elseif section === :macro_step
        _walnuts_source_between(
            source,
            "    macro_step!(ep) = begin",
            "    next_direction!(stream) = begin",
        )
    elseif section === :nuts_step
        _walnuts_source_between(
            source,
            "    step!(directions, exponentials) = begin",
            "    flip!(depth) = if depth > 1",
        )
    elseif section === :nuts_leaf
        _walnuts_source_between(
            source,
            "    start!(ep, depth, exponentials) = if depth == 1",
            "# All stochastic inputs are explicit values.",
            drop_last = true,
        )
    elseif section === :entry
        _walnuts_source_between(
            source,
            "@kernel walnuts!!(state; momentum, directions, exponentials)",
            "end # module WalnutsKernelAuthoringFixture",
        )
    else
        error("unknown WALNUTS-D docs source section: $section")
    end
    Markdown.MD(Any[Markdown.Code("julia", snippet)])
end

render_walnuts_complete_source() =
    Markdown.MD(Any[Markdown.Code("julia", rstrip(_walnuts_fixture_source()))])

end # module ReactiveKernelMethodsDocs
