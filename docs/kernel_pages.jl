# Content that the pages take from the repository when the site is built.
#
# A page shows three kinds of text it does not own: authored source below
# `src/` and `examples/`, the programs the compiler emits for the examples, and
# the numbers the examples return. `prepare!` compiles every example once and
# refuses to build when a tracked program under `generated/samplers` is stale.
# The functions below then cut excerpts by pattern, stage complete files for
# the readers, and print results from that compilation.
#
# Each function returns one `generated-markdown` code block. The VitePress
# configuration replaces such a block with the Markdown it contains, so the
# output takes the same route as hand-written Markdown.
module KernelPages

using Markdown
using ReactiveKernelMethods

const ROOT = normpath(joinpath(@__DIR__, ".."))
const STAGED = joinpath(@__DIR__, "build", "public", "files")

include(joinpath(ROOT, "examples", "emit_samplers.jl"))

const RESULTS = Dict{String,NamedTuple}()
const JAX_RESULTS = Dict{String,NamedTuple}()

"""
    prepare!()

Compile the documented examples, require the tracked programs to equal what the
compiler emits, and keep each example's native result and recorded JAX output.
A program that is only printed has no result.
"""
function prepare!()
    programs = sampler_programs()
    stale = stale_sampler_programs(programs)
    isempty(stale) || error("""
        generated/samplers differs from what the compiler emits: $(join(stale, ", ")).
        Refresh it with `julia --project=.local-env examples/emit_samplers.jl`.""")
    empty!(RESULTS)
    empty!(JAX_RESULTS)
    for program in programs
        isnothing(program.result) || (RESULTS[program.name] = program.result)
    end
    for name in JAX_EXAMPLES
        JAX_RESULTS[name] = (; tracked_jax_output(name)...)
    end
    # Backends that receive the same randomness must return the same state.
    for name in JAX_EXAMPLES
        name == "nuts" && continue
        for (quantity, value) in pairs(JAX_RESULTS[name])
            agree(getproperty(RESULTS[name], quantity), value) || error(
                "$name: the recorded JAX `$quantity` differs from the native transition")
        end
    end
    nothing
end

agree(a, b) = isapprox(a, b; rtol=1e-9, atol=1e-12)

generated(text) = Markdown.MD([Markdown.Code("generated-markdown", String(strip(text, '\n')))])

function repository_file(path)
    file = normpath(joinpath(ROOT, path))
    startswith(file, ROOT) && isfile(file) || error("no repository file $path")
    file
end

"""Copy a repository file below the site's `files/` and return its site path."""
function stage(path)
    target = joinpath(STAGED, path)
    mkpath(dirname(target))
    cp(repository_file(path), target; force=true)
    "/files/" * path
end

language(path) = endswith(path, ".py") ? "python" : endswith(path, ".jl") ? "julia" : "text"

"""
    excerpt(path; from, to=nothing, skip=0, until=0, limit=9)

The lines of a repository file from the match of `from` through the match of
`to`, without their common indentation. `skip` selects a later match of `from`.
`until` selects a later match of `to`, counted from the first line. Without
`to`, the excerpt is the single matching line. An excerpt that would exceed
`limit` further lines is an error: the pattern no longer selects what the page
describes.
"""
function excerpt(path; from::Regex, to::Union{Regex,Nothing}=nothing, skip::Int=0,
                 until::Int=0, limit::Int=9)
    lines = readlines(repository_file(path))
    matches(pattern, start) = [i for i in start:length(lines) if occursin(pattern, lines[i])]
    starts = matches(from, 1)
    length(starts) > skip || error("$path: no match $(skip + 1) of $(from)")
    first_line = starts[skip + 1]
    last_line = first_line
    if to !== nothing
        stops = matches(to, first_line)
        length(stops) > until || error("$path: no match $(until + 1) of $(to) from line $first_line")
        last_line = stops[until + 1]
    end
    last_line - first_line <= limit || error(
        "$path: lines $first_line to $last_line exceed the limit of $limit further lines")
    selected = lines[first_line:last_line]
    indentation = minimum(length(line) - length(lstrip(line)) for line in selected if !isempty(strip(line)))
    (; path, text=join((isempty(strip(line)) ? "" : chop(line; head=indentation, tail=0)
        for line in selected), "\n"))
end

fenced(language, text) = string("```", language, "\n", text, "\n```")
fenced(item::NamedTuple) = fenced(language(item.path), item.text)

link(item::Pair) = string("[", first(item), "](", stage(last(item)), ")")

# A pane holds excerpts, sentences, and links to complete files. A link alone
# in its paragraph becomes an expandable reader of that file.
pane_item(item::NamedTuple) = fenced(item)
pane_item(item::Pair) = link(item)
pane_item(item::AbstractString) = String(item)

const PANES = (source="Authored method", julia="Generated Julia", jax="Generated JAX")

"""
    comparison(title; source, julia, jax)

The authored method beside the Julia and JAX programs generated from it. Each
pane is a vector of `excerpt(...)` values, sentences, and `"label" => "path"`
links to complete repository files.
"""
function comparison(title; panes...)
    keys(panes) ⊆ keys(PANES) || error("panes are $(keys(PANES))")
    parts = [string("<div class=\"backend-comparison\" data-backend-comparison data-comparison-title=\"",
        replace(title, '"' => "&quot;"), "\">")]
    for (name, items) in pairs(panes)
        push!(parts, string("<div data-backend-pane=\"", name, "\" data-label=\"", PANES[name], "\">"))
        append!(parts, pane_item.(items))
        push!(parts, "</div>")
    end
    push!(parts, "</div>")
    generated(join(parts, "\n\n"))
end

"""One excerpt of a repository file as a code block."""
code(path; kwargs...) = generated(fenced(excerpt(path; kwargs...)))

"""
    files(links...; inline=false)

Links to complete repository files. Each link is an expandable reader in its
own paragraph, or with `inline=true` one line of download links.
"""
files(links::Pair...; inline=false) =
    generated(join(link.(links), inline ? " · " : "\n\n"))

significant(x::AbstractFloat, digits) = repr(round(x; sigdigits=digits))
significant(x, digits) = string(x)

display_value(x::AbstractString) = String(x)
display_value(x::AbstractArray) = string("[", join(display_value.(x), ", "), "]")
display_value(x) = significant(x, 10)

row_value(result, quantity::Symbol) = getproperty(result, quantity)
row_value(result, f) = f(result)

"""
    results(example, columns, rows...)

A table of quantities returned by one example. `columns` names the quantity
column and then `"Julia"`, `"JAX"` or both, or the single column
`"Julia and JAX"`, which requires the two backends to agree on every row. A row
is `label => quantity`, where `quantity` is an output name or a function of the
result.
"""
function results(example, columns, rows::Pair...)
    backends = columns[2:end]
    sources = map(backends) do backend
        backend == "Julia" ? (RESULTS[example],) :
        backend == "JAX" ? (JAX_RESULTS[example],) :
        backend == "Julia and JAX" ? (RESULTS[example], JAX_RESULTS[example]) :
        error("unknown backend column $backend")
    end
    lines = [string("| ", join(columns, " | "), " |"), string("|", " --- |"^length(columns))]
    for (label, quantity) in rows
        cells = map(sources) do source
            values = [row_value(result, quantity) for result in source]
            all(value -> value isa AbstractString ? value == first(values) : agree(value, first(values)), values) ||
                error("$example: the backends disagree on `$label`")
            string("`", display_value(first(values)), "`")
        end
        push!(lines, string("| ", label, " | ", join(cells, " | "), " |"))
    end
    generated(join(lines, "\n"))
end

"""The result of an example's native transition, printed as Julia prints it."""
printed(example) = generated(fenced("text", string(RESULTS[example])))

"""The package version and commit whose compiler emitted the programs shown."""
function provenance()
    version = pkgversion(ReactiveKernelMethods)
    commit = try
        readchomp(pipeline(`git -C $ROOT rev-parse --short=7 HEAD`; stderr=devnull))
    catch
        ""
    end
    generated(string("The programs on these pages were emitted by ReactiveKernelMethods ", version,
        isempty(commit) ? "" : " (`$commit`)", " when this site was built."))
end

end
