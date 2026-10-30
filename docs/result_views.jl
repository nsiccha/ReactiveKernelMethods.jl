using AlgebraOfVega: BarPlot, Scatter, ScatterLines, config, data, mapping, scales,
    sorter, symlog, vdraw, visual
using Base64
using HTMX: h
using HTMXObjects: sortable_table, sortable_table_js
using Markdown
using ReactiveKernels
using ReactiveKernelMethods: @kernel
using TOML

# Result renderers for the moved sampler pages, with the shared docs display
# helpers they use, copied from the ReactiveKernels docs (result_views.jl,
# all_benchmark_views.jl, mnist_result_views.jl) at a7aacf3fb.

const _NUTS_G7_RECEIPT_PATH = joinpath(
    dirname(@__DIR__), "benchmark", "receipts", "nuts-g7-v1.toml",
)

const _NUTS_REACTANT_RECEIPT_PATH = joinpath(
    dirname(@__DIR__), "benchmark", "receipts", "nuts-reactant-v1.toml",
)

_node_html(node) = sprint(show, MIME"text/html"(), node; context = :limit => false)

_html_attribute(value) = replace(
    string(value), '&' => "&amp;", '"' => "&quot;", '<' => "&lt;", '>' => "&gt;",
)

function _interactive_block(node; class = "rk-aov-panel",
                            artifact_id::AbstractString,
                            artifact_kind::AbstractString = "aov-panel")
    payload = base64encode(_node_html(node))
    stable_id = _html_attribute(artifact_id)
    stable_kind = _html_attribute(artifact_kind)
    stable_payload = _html_attribute(payload)
    RawHTML("""
<div class="$class" data-rk-artifact-id="$stable_id"
     data-rk-artifact-kind="$stable_kind" data-rk-exec-payload="$stable_payload">
  <ClientOnly>
    <div v-exec-scripts="'$payload'"></div>
  </ClientOnly>
</div>
""")
end

_static_block(node) = RawHTML(_node_html(node))

"""Install HTMXObjects' sorting runtime once on a page that renders result tables."""
function render_result_assets()
    Markdown.MD(Any[_interactive_block(
        sortable_table_js(); class = "rk-result-assets",
        artifact_id = "assets:result-assets", artifact_kind = "result-assets",
    )])
end

const _REVIEW_STATUS_CONTENT = Dict(
    :frozen_ppl => (
        state = "frozen",
        icon = "❄",
        label = "Frozen model guide",
        title = "Outside the current PPL review set",
        body = "This walkthrough is preserved as executable example material, but it has not received the current migration and review pass. Eight Schools and MNIST are the reviewed PPL paths; treat claims on this page as provisional until it is revisited.",
    ),
    :frozen_sampling => (
        state = "frozen",
        icon = "❄",
        label = "Frozen sampling guide",
        title = "Experimental and awaiting re-review",
        body = "This sampling material is retained as historical or experimental evidence outside the current reviewed set. NUTS and WALNUTS remain source-only in the docs build; do not infer a current supported sampler or compiler capability from this page.",
    ),
    :frozen_bijectors => (
        state = "frozen",
        icon = "❄",
        label = "Frozen guide",
        title = "Preserved, but not recently reviewed",
        body = "This bijector guide remains available as implementation documentation, but it has not received the current focused review. Treat it as provisional rather than as the front-line supported contract.",
    ),
    :review_pending_nonallocating => (
        state = "review-pending",
        icon = "◌",
        label = "Review pending",
        title = "Implementation retained; guide awaiting review",
        body = "The non-allocating implementation and its tests remain in place, but this guide has not yet received the current focused review. This label records documentation review status, not a known runtime failure.",
    ),
    :review_pending_ppl => (
        state = "review-pending",
        icon = "◌",
        label = "Experimental — not reviewed",
        title = "Experimental PPL front-end; not approved or reviewed",
        body = "The `@ppl` declarative front-end and the `PPLGibbs` sampling layer are an in-progress experiment in the PPL examples satellite. They are deliberately unexported and are NOT part of the supported ReactiveKernels API — do not build on them. This page documents the current shape for review; treat everything on it as provisional.",
    ),
)

"""Render a visible, source-controlled review-state banner for a docs page."""
function render_review_status(kind::Symbol)
    haskey(_REVIEW_STATUS_CONTENT, kind) ||
        error("unknown documentation review status: $(repr(kind))")
    status = _REVIEW_STATUS_CONTENT[kind]
    node = h.aside(;
        class = "rk-review-state rk-review-state--$(status.state)",
        data_rk_review_state = status.state,
        aria_label = "Documentation review status",
    )(
        h.div(status.icon; class = "rk-review-state__icon", aria_hidden = "true"),
        h.div(
            h.div(
                h.span(status.label; class = "rk-review-state__badge"),
                h.span("Documentation status"; class = "rk-review-state__eyebrow"),
                class = "rk-review-state__heading",
            ),
            h.strong(status.title; class = "rk-review-state__title"),
            h.p(status.body),
            class = "rk-review-state__content",
        ),
    )
    Markdown.MD(Any[_static_block(node)])
end

_default_cell(value, _) = string(value)

_default_sort(value, _) = value === missing ? nothing : value

function _column(key::Symbol, label::AbstractString;
                 format = _default_cell, sort = _default_sort)
    (; key, label = String(label), format, sort)
end

function _result_cell(row, column)
    value = getproperty(row, column.key)
    content = column.format(value, row)
    sort_value = column.sort(value, row)
    isnothing(sort_value) ? h.td(content) :
        h.td(content; data_sort_value = string(sort_value))
end

function _result_table(rows, columns; id::AbstractString, title = "Exact values",
                       note = "Select a column heading to sort.")
    body = [h.tr((_result_cell(row, column) for column in columns)...) for row in rows]
    table = sortable_table(
        [column.label for column in columns], body;
        id = String(id), download = false, class = "rk-result-table",
    )
    _static_block(h.section(;
        class = "rk-result-table-section",
        data_rk_artifact_id = "table:" * String(id),
        data_rk_artifact_kind = "sortable-table",
    )(
        h.h3(title),
        h.p(note; class = "rk-result-table-note"),
        h.div(table; class = "rk-sortable-table-wrap"),
    ))
end

function _plot_block(spec; id::AbstractString, title::AbstractString,
                     description::AbstractString = "")
    caption = isempty(description) ? h.strong(title) :
        h.div(h.strong(title), h.span(description; class = "rk-result-caption-detail"))
    node = h.figure(; class = "rk-result-figure")(
        h.figcaption(caption),
        vdraw(spec; id = String(id)),
    )
    _interactive_block(node; artifact_id = "plot:" * String(id))
end

_unsupported(value, formatter) = value === missing ?
    h.span("unsupported"; class = "rk-result-unsupported") : formatter(value)

function _status_cards(rows; class = "rk-status-grid")
    cards = [h.article(; class = "rk-status-card")(
        h.h3(row.title), row.body,
    ) for row in rows]
    h.div(cards...; class)
end

"""Render the NUTS evidence state as readable status cards."""
function render_nuts_status()
    rows = [
        (title = "Source contract",
         body = h.p(
             h.strong("Landed as external compiler evidence. "),
             h.code("pot_f"), " and ", h.code("grad_f"),
             " are alternative producers of ", h.code("pot"),
             "; the planner selects the needed recipe while retaining both read-only callable authorities by identity.",
         )),
        (title = "Helper effect authority",
         body = h.p(
             h.strong("Macro-free. "),
             "Hot helpers are visible arithmetic/control or captured sibling ", h.code("@kernel"),
             " methods; ordinary unregistered helpers reject. The former ", h.code("@rk_pure"),
             " / ", h.code("@rk_borrows"), " / ", h.code("@rk_rng"),
             " declarations no longer exist. ", h.code("@node"),
             " is unrelated and remains supported.",
         )),
        (title = "All eight source specifications",
         body = h.p(
             h.strong("Verified on main. "),
             "The compiler constructs and runs the complete external fixture; its sealed certificate records ",
             h.code("mode = production"),
             ", which describes compiler evidence rather than package API status.",
         )),
        (title = "Executable leapfrog (leaf scope)",
         body = h.p(
             h.strong("Verified. "),
             "Analytic F32/F64; normal gradient Δ1, ", h.code("@inferred"),
             ", exact 0 B; dirty-produced recovery analytic; dirty-source reject.",
         )),
        (title = "Sealed fixture nuts!!",
         body = h.p(
             h.strong("Verified external exemplar. "),
             "Sealed registry-free native recursion; ", h.code("nuts!!(state; rng) === state"),
             " (same object, fixed type), exact 0 B on the compiler acceptance path.",
         )),
        (title = "Compiled-reactive nuts_state / CompiledNUTSState",
         body = h.p(
             h.strong("External example only. "),
             "It uses compiled-reactive Hamiltonian dependencies with ordinary inferred Julia recursion and proposal scratch; it is neither loaded nor exported by ReactiveKernels and is not the sealed fixture artifact.",
         )),
        (title = "Adaptive transition through Reactant",
         body = h.p(
             h.strong("Removed; historical receipt only. "),
             "ReactiveKernels no longer has a Reactant path. While it did, the full-depth transition lowered to one data-dependent ",
             h.code("stablehlo.while"),
             "; that matched native/Reactant receipt of synchronous CPU wall time, work-normalized leapfrog throughput, and compile latency is kept as recorded and claims no speedup.",
         )),
        (title = "End-to-end sampling time and ESS",
         body = h.p(
             h.strong("Not measured. "),
             "The native G7 receipt is work-normalized inner-loop throughput. The historical Reactant receipt measured matched full-transition execution but excluded adaptation, retained draws, transfers, and ESS; neither supports a time-to-effective-sample claim.",
         )),
    ]
    Markdown.MD(Any[_static_block(_status_cards(rows))])
end

"""Render the frozen G7 work-normalized NUTS receipt as one plot/table source."""
function render_nuts_g7_benchmark()
    return _render_nuts_g7_benchmark_focused()
    receipt = TOML.parsefile(_NUTS_G7_RECEIPT_PATH)
    get(receipt, "schema", "") == "nuts-g7-v1" ||
        error("unexpected NUTS G7 benchmark receipt schema")
    verdict = receipt["verdict"]
    get(verdict, "gate_clears", false) || error("NUTS G7 receipt does not clear its gate")
    get(verdict, "rk_work_exact", false) || error("NUTS G7 RK work is not exact")
    get(verdict, "nuts_work_exact", false) ||
        error("NUTS G7 NUTS.jl work is not exact")

    sampler_order = ("RK", "NUTS.jl", "DHMC", "AHMC")
    medians = receipt["medians"]
    work = receipt["work"]
    rk_median = Float64(medians["RK"])
    rows = [(;
        sampler,
        median_steps_per_s = Float64(medians[sampler]),
        grads = Int(work[sampler]["grads"]),
        steps = Int(work[sampler]["steps"]),
        rk_ratio = round(rk_median / Float64(medians[sampler]); digits = 2),
    ) for sampler in sampler_order]

    spec = data(rows) *
        mapping(
            :sampler => sorter(collect(sampler_order)) => "Sampler",
            :median_steps_per_s => "Median leapfrog steps/s",
        ) *
        visual(BarPlot) *
        config(height = 280, scales = scales(Y = (; zero = true)))
    columns = (
        _column(:sampler, "Sampler"),
        _column(:median_steps_per_s, "Median leapfrog steps/s"),
        _column(:grads, "Gradients"),
        _column(:steps, "Leapfrog steps"),
        _column(:rk_ratio, "RK ÷ sampler";
            format = (value, _) -> string(value, "×")),
    )

    env = receipt["env"]
    pins = receipt["pins"]
    summary = "RK is $(rows[4].rk_ratio)× AdvancedHMC and " *
        "$(rows[3].rk_ratio)× DynamicHMC throughput; it is " *
        "$(rows[2].rk_ratio)× the reported nsiccha/NUTS.jl reference."
    caption = "Frozen $(env["target"]), dimension $(env["dimension"]), " *
        "unit diagonal mass, step size $(env["stepsize"]), one shared " *
        "DifferentiationInterface + Enzyme gradient, and matched RNG. " *
        "This isolates framework overhead from the model gradient; no ESS or wall-time claim."
    provenance = h.p(; class = "rk-result-provenance")(
        "Source: ",
        h.a(h.code("benchmark/receipts/nuts-g7-v1.toml");
            href = "https://github.com/nsiccha/ReactiveKernelMethods.jl/blob/main/benchmark/receipts/nuts-g7-v1.toml"),
        ". Pins: AdvancedHMC $(pins["advancedhmc"]), DynamicHMC $(pins["dynamichmc"]), " *
        "NUTS.jl $(first(String(pins["nuts_jl_sha"]), 7)), Julia $(pins["julia_version"]).",
    )

    Markdown.MD(Any[
        Markdown.Paragraph(Any[summary]),
        _plot_block(spec; id = "nuts-g7-throughput",
            title = "Work-normalized leapfrog throughput", description = caption),
        _result_table(rows, columns; id = "nuts-g7-table",
            title = "Exact G7 receipt values",
            note = "Select a column heading to sort. RK ÷ sampler is RK's median divided by that sampler's median."),
        _static_block(provenance),
    ])
end

"""Render the frozen matched native/Reactant adaptive-NUTS receipt."""
function render_nuts_reactant_benchmark()
    return _render_nuts_reactant_benchmark_focused()
    receipt = TOML.parsefile(_NUTS_REACTANT_RECEIPT_PATH)
    get(receipt, "schema", "") == "nuts-reactant-v1" ||
        error("unexpected Reactant NUTS benchmark receipt schema")
    pins = receipt["pins"]
    get(pins, "reactivekernels_dirty", true) == false ||
        error("Reactant NUTS receipt was produced from a dirty checkout")
    protocol = receipt["protocol"]
    get(protocol, "reactant_sync", false) ||
        error("Reactant NUTS receipt is not synchronous")
    get(protocol, "max_depth", 0) == 10 ||
        error("Reactant NUTS receipt does not exercise max_depth=10")
    acceptance = receipt["acceptance"]
    get(acceptance,
        "per_transition_tolerance_bounded_phase_diagnostic_parity", false) ||
        error("Reactant NUTS receipt lacks tolerance-bounded floating parity")
    get(acceptance, "exact_control_and_random_consumption_parity", false) ||
        error("Reactant NUTS receipt lacks exact control/random-consumption parity")
    get(acceptance, "matched_control_flow_corpus", false) ||
        error("Reactant NUTS receipt is not a matched-control corpus")
    get(acceptance, "parity_screening_reported", false) ||
        error("Reactant NUTS receipt does not report parity screening")
    get(acceptance, "all_overflow_flags_zero", false) ||
        error("Reactant NUTS receipt has a capacity overflow")
    get(acceptance, "stablehlo_while_count", 0) == 1 ||
        error("Reactant NUTS receipt does not contain exactly one stablehlo.while")

    medians = receipt["medians"]
    native_ms = Float64(medians["native_transition_ms"])
    reactant_ms = Float64(medians["reactant_transition_ms"])
    native_steps = Float64(medians["native_steps_per_second"])
    reactant_steps = Float64(medians["reactant_steps_per_second"])
    time_ratio = Float64(medians["reactant_over_native_transition_time"])
    throughput_ratio = Float64(medians["reactant_over_native_steps_per_second"])
    rows = [
        (backend = "Native source compiler", transition_ms = native_ms,
         steps_per_second = native_steps, relative_time = 1.0),
        (backend = "Reactant (CPU)", transition_ms = reactant_ms,
         steps_per_second = reactant_steps, relative_time = time_ratio),
    ]
    spec = data(rows) *
        mapping(:backend => "Backend", :transition_ms => "Median transition time (ms)") *
        visual(Scatter, markersize = 120) *
        config(height = 280, scales = scales(Y = (; scale = log10, zero = false)))
    columns = (
        _column(:backend, "Backend"),
        _column(:transition_ms, "Median transition";
            format = (value, _) -> string(round(value; sigdigits=4), " ms")),
        _column(:steps_per_second, "Leapfrog steps/s";
            format = (value, _) -> string(round(Int, value))),
        _column(:relative_time, "Time ÷ native";
            format = (value, _) -> string(round(value; digits=1), "×")),
    )

    compilation = receipt["compilation"]
    compile_rows = [
        (stage = "Native source compile + first Julia JIT",
         seconds = Float64(compilation["native_seconds"])),
        (stage = "Native first execution",
         seconds = Float64(compilation["native_first_execution_seconds"])),
        (stage = "Reactant host lowering",
         seconds = Float64(compilation["reactant_lower_seconds"])),
        (stage = "Reactant XLA compile",
         seconds = Float64(compilation["reactant_xla_seconds"])),
        (stage = "Reactant first synchronous execution",
         seconds = Float64(compilation["reactant_first_execution_seconds"])),
    ]
    compile_columns = (
        _column(:stage, "Stage"),
        _column(:seconds, "Elapsed";
            format = (value, _) -> string(round(value; sigdigits=4), " s")),
    )
    summary = "On this frozen CPU receipt, Reactant took " *
        "$(round(time_ratio; digits=1))× the native per-transition time " *
        "($(round(reactant_ms; sigdigits=4)) ms vs $(round(native_ms; sigdigits=4)) ms) " *
        "and delivered $(round(reactant_steps; sigdigits=4)) vs " *
        "$(round(native_steps; sigdigits=4)) leapfrog steps/s " *
        "($(round(throughput_ratio; sigdigits=4))× native). This is a measured slowdown, not a speedup claim or an inherent limit on batched/loop-amortized execution."
    caption = "Frozen $(protocol["target"]), $(protocol["metric"]), step size " *
        "$(protocol["stepsize"]), max depth $(protocol["max_depth"]), " *
        "$(protocol["rounds"]) rounds × $(protocol["transitions_per_round"]) independent full transitions from matched starting states. " *
        "Both arms consume identical pre-generated random bundles; $(protocol["candidate_bundles_rejected"]) of $(protocol["candidate_bundles_examined"]) deterministic candidates were excluded outside timing after backend-sensitive transition parity mismatches. Floating phase/diagnostic values use atol=$(protocol["floating_parity_absolute_tolerance"]) and rtol=$(protocol["floating_parity_relative_tolerance"]); controls and random consumption match exactly. Timings exclude compilation, corpus screening, state setup, transfers, RNG generation, rebundling, and readback."
    provenance = h.p(; class = "rk-result-provenance")(
        "Sources: ",
        h.a(h.code("benchmark/receipts/nuts-reactant-v1.toml");
            href = "https://github.com/nsiccha/ReactiveKernelMethods.jl/blob/main/benchmark/receipts/nuts-reactant-v1.toml"),
        " generated by ",
        h.a(h.code("benchmark/nuts_reactant_comparison.jl");
            href = "https://github.com/nsiccha/ReactiveKernels.jl/blob/$(pins["reactivekernels_sha"])/benchmark/nuts_reactant_comparison.jl"),
        ". Pins: Reactant $(pins["reactant_version"]), Reactant_jll $(pins["reactant_jll_version"]), Julia $(pins["julia_version"]), RK $(first(String(pins["reactivekernels_sha"]), 7)).",
    )

    Markdown.MD(Any[
        Markdown.Paragraph(Any[summary]),
        _plot_block(spec; id = "nuts-reactant-transition-time",
            title = "Matched adaptive-NUTS transition time", description = caption),
        _result_table(rows, columns; id = "nuts-reactant-table",
            title = "Receipt medians for the matched-control corpus",
            note = "This is a matched-control microbenchmark, not sampler throughput. The logarithmic plot keeps both measured arms visible. Lower transition time and higher leapfrog steps/s are better."),
        _result_table(compile_rows, compile_columns; id = "nuts-reactant-compile-table",
            title = "Compilation and first-call costs",
            note = "Compile order is native source compiler, Reactant lowering, then Reactant XLA. These values are reported separately and are not in steady-state timing."),
        _static_block(provenance),
    ])
end

const _PROBPROG_MCMC_RECEIPT_PATH = joinpath(
    @__DIR__, "..", "benchmark", "receipts", "probprog-mcmc-v1.toml")

const _PROBPROG_MCMC_HARNESS_LABELS = (
    ("probprog_nuts", "ProbProg compiled NUTS (Reactant)"),
    ("advancedhmc_nuts", "AdvancedHMC NUTS over the RK density"),
    ("turing_nuts", "Turing NUTS (attested twin model)"),
)

const _PROBPROG_MCMC_MODEL_LABELS = Dict(
    "eight_schools" => "Eight Schools (10-dim packed posterior)",
    "mnist_logistic_wren_pca40" =>
        "MNIST logistic, Wren PCA-40 (369-dim packed joint)",
)

function _probprog_mcmc_receipt()
    receipt = TOML.parsefile(_PROBPROG_MCMC_RECEIPT_PATH)
    get(receipt, "schema", "") == "probprog-mcmc-v1" ||
        error("unexpected ProbProg MCMC receipt schema")
    pins = receipt["pins"]
    get(pins, "reactivekernels_dirty", true) == false ||
        error("ProbProg MCMC receipt was produced from a dirty checkout")
    receipt
end

_probprog_mcmc_row(receipt, model, harness) = only(filter(
    row -> row["model"] == model && row["harness"] == harness,
    receipt["measurements"]))

"""Render the checked-in ProbProg/AdvancedHMC/Turing NUTS sampling receipt."""
function render_probprog_mcmc_benchmark()
    receipt = _probprog_mcmc_receipt()
    pins = receipt["pins"]
    protocol = receipt["protocol"]
    num_warmup = Int(protocol["num_warmup"])
    num_samples = Int(protocol["num_samples"])
    transitions = num_warmup + num_samples

    seconds(value) = string(round(Float64(value); sigdigits = 4), " s")
    per_second(value) = string(round(Float64(value); sigdigits = 4), " /s")
    ess(value) = string(round(Float64(value); digits = 1))

    rows = NamedTuple[]
    for (model, model_label) in sort!(collect(_PROBPROG_MCMC_MODEL_LABELS))
        for (harness, harness_label) in _PROBPROG_MCMC_HARNESS_LABELS
            row = _probprog_mcmc_row(receipt, model, harness)
            measured = get(row, "state", "") == "measured"
            sampling_seconds = measured ?
                Float64(row["sampling_seconds"]) : missing
            push!(rows, (;
                model = model_label,
                harness = harness_label,
                warm = measured ?
                    Float64(row["compile_or_warm_start_seconds"]) : missing,
                sampling = sampling_seconds,
                rate = measured ? transitions / sampling_seconds : missing,
                divergences = measured ? Int(row["divergences"]) : missing,
                min_ess = measured ? Float64(row["min_ess"]) : missing,
                median_ess = measured ? Float64(row["median_ess"]) : missing,
                min_ess_rate = measured ?
                    Float64(row["min_ess"]) / sampling_seconds : missing,
                status = measured ? "measured" :
                    get(row, "reason", "unsupported"),
            ))
        end
    end

    columns = (
        _column(:model, "Model"),
        _column(:harness, "Sampler harness"),
        _column(:warm, "Compile / JIT warm start";
            format = (value, _) -> _unsupported(value, seconds)),
        _column(:sampling, "Warmup + sampling";
            format = (value, _) -> _unsupported(value, seconds)),
        _column(:rate, "Transitions / s";
            format = (value, _) -> _unsupported(value, per_second)),
        _column(:divergences, "Divergences";
            format = (value, _) -> _unsupported(value, string)),
        _column(:min_ess, "Min ESS";
            format = (value, _) -> _unsupported(value, ess)),
        _column(:median_ess, "Median ESS";
            format = (value, _) -> _unsupported(value, ess)),
        _column(:min_ess_rate, "Min ESS / s";
            format = (value, _) -> _unsupported(value, per_second)),
        _column(:status, "Compiler result";
            format = (value, _) -> value == "measured" ? value :
                h.span(value; class = "rk-result-unsupported")),
    )

    moment(value) = string(round(Float64(value); sigdigits = 4))
    measured_row(model, harness) = begin
        row = _probprog_mcmc_row(receipt, model, harness)
        get(row, "state", "") == "measured" ? row : nothing
    end
    eight_schools_rows = [(;
        harness = harness_label,
        mean_mu = Float64(row["posterior_mean_mu"]),
        sd_mu = Float64(row["posterior_sd_mu"]),
        mean_tau = Float64(row["posterior_mean_tau"]),
    ) for (harness, harness_label) in _PROBPROG_MCMC_HARNESS_LABELS
      for row in (measured_row("eight_schools", harness),) if row !== nothing]
    eight_schools_columns = (
        _column(:harness, "Sampler harness"),
        _column(:mean_mu, "E[μ]"; format = (value, _) -> moment(value)),
        _column(:sd_mu, "sd[μ]"; format = (value, _) -> moment(value)),
        _column(:mean_tau, "E[τ]"; format = (value, _) -> moment(value)),
    )
    mnist_rows = [(;
        harness = harness_label,
        mean_w = Float64(row["posterior_mean_first_coefficient"]),
        sd_w = Float64(row["posterior_sd_first_coefficient"]),
    ) for (harness, harness_label) in _PROBPROG_MCMC_HARNESS_LABELS
      for row in (measured_row("mnist_logistic_wren_pca40", harness),)
      if row !== nothing]
    mnist_columns = (
        _column(:harness, "Sampler harness"),
        _column(:mean_w, "E[W[1,1]]"; format = (value, _) -> moment(value)),
        _column(:sd_w, "sd[W[1,1]]"; format = (value, _) -> moment(value)),
    )

    parity_gaps = Float64[]
    rejected_probprog = String[]
    for (model, model_label) in sort!(collect(_PROBPROG_MCMC_MODEL_LABELS))
        row = _probprog_mcmc_row(receipt, model, "probprog_nuts")
        if get(row, "state", "") == "measured"
            push!(parity_gaps, Float64(row["density_parity_max_abs"]))
        else
            push!(rejected_probprog, model_label)
        end
    end
    isempty(parity_gaps) &&
        error("no measured ProbProg cell in the receipt; the page premise is gone")
    summary = "Every measured harness ran $num_warmup warmup plus " *
        "$num_samples retained adaptive NUTS transitions from one matched " *
        "initial position per model (seed $(protocol["seed"])). ProbProg's " *
        "per-draw log densities matched the native RK kernel to at most " *
        "$(round(maximum(parity_gaps); sigdigits = 3)) across every retained " *
        "draw of every measured cell; sampler trajectories are compared " *
        "statistically, never exactly." *
        (isempty(rejected_probprog) ? "" :
         " The ProbProg compile is a recorded rejection for: " *
         join(rejected_probprog, "; ") *
         " — its diagnostic stays visible in the table.")

    provenance = h.p(; class = "rk-result-provenance")(
        "Sources: ",
        h.a(h.code("benchmark/receipts/probprog-mcmc-v1.toml");
            href = "https://github.com/nsiccha/ReactiveKernelMethods.jl/blob/main/benchmark/receipts/probprog-mcmc-v1.toml"),
        " generated by ",
        h.a(h.code("benchmark/probprog_mcmc_comparison.jl");
            href = "https://github.com/nsiccha/ReactiveKernels.jl/blob/$(pins["reactivekernels_sha"])/benchmark/probprog_mcmc_comparison.jl"),
        " at the pinned commit (since removed). Pins: Reactant $(pins["reactant_version"]), " *
        "AdvancedHMC $(pins["advancedhmc_version"]), " *
        "Turing $(pins["turing_version"]), Enzyme $(pins["enzyme_version"]), " *
        "Julia $(pins["julia_version"]), " *
        "RK $(first(String(pins["reactivekernels_sha"]), 10)).",
    )

    plot_rows = [(;
        harness = row.harness,
        model = row.model,
        min_ess_rate = row.min_ess_rate,
    ) for row in rows if row.min_ess_rate !== missing]
    harness_order = unique(getproperty.(plot_rows, :harness))
    ess_rate_plot = _plot_block(
        data(plot_rows) *
        mapping(
            :harness => sorter(harness_order) => "Sampler harness",
            :min_ess_rate => "Min ESS / s";
            color = :model => "Model",
        ) *
        visual(Scatter, markersize = 120) *
        config(height = 280, scales = scales(Y = (; scale = log10)));
        id = "probprog-mcmc-ess-rate",
        title = "Minimum effective samples per second",
        description = "Per measured harness and model; the rate axis is " *
            "logarithmic. The rejected ProbProg MNIST cell has no rate and " *
            "appears only in the table.")

    Markdown.MD(Any[
        Markdown.Paragraph(Any[summary]),
        ess_rate_plot,
        _result_table(rows, columns; id = "probprog-mcmc-performance",
            title = "NUTS sampling performance and diagnostics",
            note = "One wall-clock run per harness covering warmup plus " *
                "retained draws. Compilation (ProbProg: XLA; native harnesses: " *
                "Julia JIT warm start) is the separate first column and is " *
                "outside the sampling time."),
        _result_table(eight_schools_rows, eight_schools_columns;
            id = "probprog-mcmc-eight-schools-moments",
            title = "Eight Schools posterior agreement",
            note = "Constrained-scale posterior summaries computed from each " *
                "harness's packed draws."),
        _result_table(mnist_rows, mnist_columns;
            id = "probprog-mcmc-mnist-moments",
            title = "MNIST posterior agreement",
            note = "The first coefficient of the packed coefficient vector, " *
                "per harness."),
        _static_block(provenance),
    ])
end

function _mnist_compact_number(value)
    rounded = round(Float64(value); sigdigits = 3)
    isinteger(rounded) ? string(Int(rounded)) : string(rounded)
end

function _mnist_focused_duration(value)
    ns = Float64(value)
    amount, unit = ns >= 1e9 ? (ns / 1e9, "s") :
        ns >= 1e6 ? (ns / 1e6, "ms") :
        ns >= 1e3 ? (ns / 1e3, "µs") : (ns, "ns")
    string(_mnist_compact_number(amount), " ", unit)
end

function _mnist_focused_bytes(value)
    bytes = Int(value)
    bytes == 0 && return "0 B"
    amount, unit = bytes >= 1024^2 ? (bytes / 1024^2, "MiB") :
        bytes >= 1024 ? (bytes / 1024, "KiB") : (bytes, "B")
    string(_mnist_compact_number(amount), " ", unit)
end

function _mnist_relative_interpretation(relative_time)
    isapprox(relative_time, 1.0; atol = 1e-12) && return "baseline"
    isapprox(relative_time, 1.0; atol = 0.005) && return "≈ parity"
    relative_time < 1 && return string(
        round(inv(relative_time); digits = 2), "× faster")
    string(round(relative_time; digits = 2), "× slower")
end

_allbench_compact_number(value) = _mnist_compact_number(value)

_allbench_duration(value) = _mnist_focused_duration(value)

_allbench_bytes(value) = _mnist_focused_bytes(value)

_allbench_interpretation(value) = _mnist_relative_interpretation(value)

_allbench_optional(value, formatter) =
    value === missing ? h.span("—"; class = "rk-result-unsupported") : formatter(value)

function _allbench_checked_receipt(path, schema; synchronous = false)
    receipt = TOML.parsefile(path)
    get(receipt, "schema", "") == schema ||
        error("unexpected benchmark receipt schema at $path")
    pins = get(receipt, "pins", Dict{String,Any}())
    haskey(pins, "reactivekernels_dirty") &&
        get(pins, "reactivekernels_dirty", true) != false &&
        error("benchmark receipt was produced from a dirty checkout")
    if synchronous
        protocol = receipt["protocol"]
        get(protocol, "reactant_sync", false) ||
            error("Reactant benchmark receipt is not synchronous")
        get(protocol, "reactant_transfers_included", false) &&
            error("Reactant benchmark receipt includes transfers in timing")
    end
    receipt
end

function _allbench_comparison_table(rows; id, title, baseline_note,
                                    leading_columns = (), extra_columns = (),
                                    runtime_label = "Runtime",
                                    baseline_runtime_label = "Baseline runtime")
    columns = Any[leading_columns...]
    push!(columns,
        _column(:series, "Implementation / configuration"),
        _column(:runtime_ns, runtime_label;
            format = (value, _) -> _allbench_duration(value)),
        _column(:baseline_label, "Baseline"),
        _column(:baseline_ns, baseline_runtime_label;
            format = (value, _) -> _allbench_duration(value)),
        _column(:relative_time, "Runtime ÷ baseline";
            format = (value, _) -> string(round(value; digits = 2), "×")),
        _column(:relative_time, "Interpretation";
            format = (value, _) -> _allbench_interpretation(value)),
    )
    append!(columns, extra_columns)
    if any(row -> row.median_bytes !== missing, rows)
        push!(columns, _column(:median_bytes, "Allocated";
            format = (value, _) -> _allbench_optional(value, _allbench_bytes)))
    end
    if any(row -> row.median_allocs !== missing, rows)
        push!(columns, _column(:median_allocs, "Allocations";
            format = (value, _) -> _allbench_optional(value, string)))
    end
    _result_table(rows, Tuple(columns); id, title,
        note = "$baseline_note. Display values use three significant digits; " *
               "the checked-in receipt retains exact values and raw rounds.")
end

function _allbench_snapshot_plot(rows; id, title, baseline_note)
    series_order = unique(getproperty.(rows, :series))
    spec = data(rows) *
        mapping(
            :series => sorter(series_order) => "Implementation / configuration",
            :relative_time => "Runtime ÷ baseline";
            color = :implementation => "Implementation",
        ) *
        visual(Scatter, markersize = 120) *
        config(height = 280, scales = scales(Y = (; scale = log10)))
    _plot_block(spec; id, title,
        description = "$baseline_note; 1.00× is parity and lower is faster. " *
                      "The ratio axis is logarithmic.")
end

function _render_nuts_g7_benchmark_focused()
    receipt = TOML.parsefile(_NUTS_G7_RECEIPT_PATH)
    get(receipt, "schema", "") == "nuts-g7-v1" ||
        error("unexpected NUTS G7 benchmark receipt schema")
    verdict = receipt["verdict"]
    get(verdict, "gate_clears", false) || error("NUTS G7 receipt does not clear its gate")
    get(verdict, "rk_work_exact", false) || error("NUTS G7 RK work is not exact")
    get(verdict, "nuts_work_exact", false) ||
        error("NUTS G7 NUTS.jl work is not exact")

    sampler_order = ("RK", "NUTS.jl", "DHMC", "AHMC")
    medians = receipt["medians"]
    work = receipt["work"]
    rk_steps = Float64(medians["RK"])
    rows = [(;
        panel = "G7 work-normalized throughput",
        series = sampler,
        sampler,
        implementation = sampler,
        steps_per_second = Float64(medians[sampler]),
        baseline_steps_per_second = rk_steps,
        baseline_label = "RK",
        relative_time = rk_steps / Float64(medians[sampler]),
        grads = Int(work[sampler]["grads"]),
        steps = Int(work[sampler]["steps"]),
        median_bytes = missing,
        median_allocs = missing,
    ) for sampler in sampler_order]

    baseline_note = "Baseline: RK work-normalized time per leapfrog step"
    plot_rows = [(; row..., runtime_ns = row.relative_time,
        baseline_ns = 1.0) for row in rows]
    columns = (
        _column(:sampler, "Sampler"),
        _column(:steps_per_second, "Median leapfrog steps/s";
            format = (value, _) -> _allbench_compact_number(value)),
        _column(:baseline_steps_per_second, "RK baseline steps/s";
            format = (value, _) -> _allbench_compact_number(value)),
        _column(:relative_time, "Time / leapfrog step ÷ RK";
            format = (value, _) -> string(round(value; digits = 2), "×")),
        _column(:relative_time, "Interpretation";
            format = (value, _) -> _allbench_interpretation(value)),
        _column(:grads, "Gradients"),
        _column(:steps, "Leapfrog steps"),
    )
    env = receipt["env"]
    pins = receipt["pins"]
    summary = "The comparison is normalized by completed leapfrog work rather " *
        "than raw transition time. A ratio below 1× means the implementation " *
        "executes each leapfrog step faster than RK; exact work counts remain " *
        "beside the compact three-significant-digit throughput."
    caption = "Frozen $(env["target"]), dimension $(env["dimension"]), " *
        "unit diagonal mass, step size $(env["stepsize"]), and one shared " *
        "DifferentiationInterface + Enzyme gradient. No ESS claim is made."
    provenance = "Receipt `$(basename(_NUTS_G7_RECEIPT_PATH))`; RK " *
        "`$(pins["reactivekernels_sha"])`; NUTS.jl " *
        "`$(pins["nuts_jl_sha"])`; Julia $(pins["julia_version"])."
    Markdown.MD(Any[
        Markdown.Paragraph(Any[summary]),
        _allbench_snapshot_plot(plot_rows;
            id = "nuts-g7-relative", title = "G7 work-normalized relative cost",
            baseline_note = "$baseline_note. $caption"),
        _result_table(rows, columns; id = "nuts-g7-table",
            title = "G7 work-normalized comparison",
            note = "$baseline_note. Display values use three significant digits; " *
                   "the receipt retains exact medians and raw rounds."),
        Markdown.Paragraph(Any[Markdown.Italic(Any[provenance])]),
    ])
end

function _render_nuts_reactant_benchmark_focused()
    receipt = _allbench_checked_receipt(
        _NUTS_REACTANT_RECEIPT_PATH, "nuts-reactant-v1")
    protocol = receipt["protocol"]
    get(protocol, "reactant_sync", false) ||
        error("Reactant NUTS receipt is not synchronous")
    get(protocol, "host_device_transfers_in_steady_state", true) == false ||
        error("Reactant NUTS receipt includes transfers")
    acceptance = receipt["acceptance"]
    for key in ("per_transition_tolerance_bounded_phase_diagnostic_parity",
                "exact_control_and_random_consumption_parity",
                "matched_control_flow_corpus", "parity_screening_reported",
                "all_overflow_flags_zero")
        get(acceptance, key, false) ||
            error("Reactant NUTS receipt failed acceptance: $key")
    end
    get(acceptance, "stablehlo_while_count", 0) == 1 ||
        error("Reactant NUTS receipt does not contain one stablehlo.while")

    medians = receipt["medians"]
    native_ns = Float64(medians["native_transition_ms"]) * 1e6
    reactant_ns = Float64(medians["reactant_transition_ms"]) * 1e6
    native_steps = Float64(medians["native_steps_per_second"])
    reactant_steps = Float64(medians["reactant_steps_per_second"])
    rows = [
        (panel = "Matched transition", series = "Native source compiler",
         implementation = "ReactiveKernels", runtime_ns = native_ns,
         baseline_ns = native_ns, baseline_label = "native source compiler",
         relative_time = 1.0, steps_per_second = native_steps,
         median_bytes = missing, median_allocs = missing),
        (panel = "Matched transition", series = "Reactant (CPU)",
         implementation = "ReactiveKernels + Reactant", runtime_ns = reactant_ns,
         baseline_ns = native_ns, baseline_label = "native source compiler",
         relative_time = reactant_ns / native_ns,
         steps_per_second = reactant_steps,
         median_bytes = missing, median_allocs = missing),
    ]
    compilation = receipt["compilation"]
    compile_rows = [
        (stage = "Native source compile + first Julia JIT",
         runtime_ns = Float64(compilation["native_seconds"]) * 1e9),
        (stage = "Native first execution",
         runtime_ns = Float64(compilation["native_first_execution_seconds"]) * 1e9),
        (stage = "Reactant host lowering",
         runtime_ns = Float64(compilation["reactant_lower_seconds"]) * 1e9),
        (stage = "Reactant XLA compile",
         runtime_ns = Float64(compilation["reactant_xla_seconds"]) * 1e9),
        (stage = "Reactant first synchronous execution",
         runtime_ns = Float64(compilation["reactant_first_execution_seconds"]) * 1e9),
    ]
    compile_columns = (
        _column(:stage, "Stage"),
        _column(:runtime_ns, "Elapsed";
            format = (value, _) -> _allbench_duration(value)),
    )
    pins = receipt["pins"]
    summary = "The matched-control transition comparison reports absolute " *
        "latency, native-relative latency, and leapfrog throughput together. " *
        "Both paths use the same authored transition and deterministic accepted " *
        "corpus; this is not an end-to-end ESS benchmark."
    provenance = "Receipt `$(basename(_NUTS_REACTANT_RECEIPT_PATH))`; RK " *
        "`$(pins["reactivekernels_sha"])`; Reactant " *
        "$(pins["reactant_version"]); Julia $(pins["julia_version"])."
    Markdown.MD(Any[
        Markdown.Paragraph(Any[summary]),
        _allbench_snapshot_plot(rows;
            id = "nuts-reactant-transition-relative",
            title = "Matched adaptive-NUTS transition relative cost",
            baseline_note = "Baseline: native source compiler"),
        _allbench_comparison_table(rows;
            id = "nuts-reactant-table",
            title = "Matched-control transition comparison",
            baseline_note = "Baseline: native source compiler",
            extra_columns = (_column(:steps_per_second, "Leapfrog steps/s";
                format = (value, _) -> _allbench_compact_number(value)),)),
        _result_table(compile_rows, compile_columns;
            id = "nuts-reactant-compile-table",
            title = "Compilation and first-call costs",
            note = "Reported separately from steady-state timing; display values " *
                   "use three significant digits."),
        Markdown.Paragraph(Any[Markdown.Italic(Any[provenance])]),
    ])
end
