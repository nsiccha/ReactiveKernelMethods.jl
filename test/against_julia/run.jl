# Compares many texts with plain Julia and writes what became of each to a table. By hand, on a host of ours:
#
#   julia --project=<environment> test/against_julia/run.jl <table.tsv> [sample=50] [part=1/4] [known] [used] [first] [beside] [routes=interpreter,julia,jax]
#
#   sample=n    n texts, evenly spaced over all
#   part=i/n    the i-th of n parts of the texts, for n processes beside each other
#   used        the forms of used.toml alone
#   known       the texts of known_wrong.toml, and no others
#   only=words  the texts whose place, kind and number contain the words
#   first       the first text of each form alone
#   beside      each text also with each line of [beside] in forms.toml
#
# Without an option it runs every text alone on every route. JAX needs RK_JAX_PYTHON. The table has a line for each
# text, written as soon as it is known: the form, the verdicts, the seconds of the CPU, the text and what was said.
include("texts.jl")
include("functions.jl")
include("compare.jl")
using .Texts, .Compare

const TABLE = ARGS[1]
option(name, default) = (i = findfirst(startswith(name * "="), ARGS); isnothing(i) ? default : split(ARGS[i], '='; limit=2)[2])
const ONLY_USED, ONE_EACH, WITH_LINES = "used" in ARGS, "first" in ARGS, "beside" in ARGS
const CHOSEN = Tuple(Symbol.(split(option("routes", "interpreter,julia,jax"), ',')))

function chosen()
    forms = filter(form -> !ONLY_USED || form in Texts.USED, Texts.forms())
    alone = [t for (place, kind) in forms for t in Iterators.take(Texts.texts(place, kind), ONE_EACH ? 1 : typemax(Int))]
    all = WITH_LINES ? [t for a in alone for t in (a, (Texts.beside(a, n) for n in sort!(collect(keys(Texts.TABLES["beside"]))))...)] : alone
    n = parse(Int, option("sample", string(length(all))))
    n < length(all) && (all = all[round.(Int, range(1, length(all), n))])
    i, parts = parse.(Int, split(option("part", "1/1"), '/'))
    all[i:parts:end]
end

verdict(case, route) = case.expected isa String ? "no Julia" : haskey(case.routes, :build) ? "stops" :
    haskey(case.routes, route) ? string(case.routes[route].verdict) : ""
function row(case)
    t = case.text
    routes = get(case.routes, :build, nothing) === nothing ? case.routes : Dict(:build => case.routes[:build])
    said = case.expected isa String ? case.expected :
        join((string(r, ": ", routes[r].words) for r in (:build, Compare.ROUTES...) if haskey(routes, r) && routes[r].verdict !== :right), " || ")
    seconds = [get(case.seconds, :plain, 0.0), get(case.seconds, :define, 0.0), get(case.seconds, :build, 0.0),
        (haskey(case.routes, r) ? case.routes[r].seconds : 0.0 for r in Compare.ROUTES)...]
    join([t.place, t.kind, t.number, t.beside, (verdict(case, r) for r in Compare.ROUTES)..., (string(round(s; digits=3)) for s in seconds)...,
        Texts.line(t), case.expected isa String ? "" : Compare.shown(case.expected), said], '\t')
end

const HEAD = join(["place", "kind", "number", "beside", "interpreter", "julia", "jax", "s plain", "s define", "s build",
    "s interpreter", "s julia", "s jax", "text", "plain Julia", "said"], '\t')
function main()
    texts = "known" in ARGS ? Texts.known_wrong() : [(; text, julia=nothing) for text in chosen()]
    filter!(t -> occursin(option("only", ""), Texts.title(t.text)), texts)
    println(length(texts), " texts")
    dir = mktempdir()
    cases = Compare.Case[]
    open(TABLE, "w") do io
        println(io, HEAD)
        for (i, (; text, julia)) in enumerate(texts)
            push!(cases, Compare.compare(text; julia, routes=CHOSEN, dir, name="text_$(lpad(i, 5, '0'))"))
            println(io, row(last(cases)))
            flush(io)
        end
    end
    if :jax in CHOSEN
        startup = Compare.run_jax!(cases, dir)
        println("Python was ready after ", startup, " s of the CPU")
        # The table again, now with what became of the modules.
        open(io -> (println(io, HEAD); foreach(c -> println(io, row(c)), cases)), TABLE, "w")
    end
    count_of = Dict{Any,Int}()
    for c in cases
        key = Tuple(verdict(c, r) for r in Compare.ROUTES)
        count_of[key] = get(count_of, key, 0) + 1
    end
    foreach(println, sort!(collect(count_of); by=last, rev=true))
    println("CPU of this process: ", round(Compare.cpu(); digits=1), " s")
end
main()
