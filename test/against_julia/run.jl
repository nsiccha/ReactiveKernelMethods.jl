# Compares many texts with plain Julia and writes what became of each to a table. test/against_julia.jl runs a few with
# it. All of them are a run by hand, on a host of ours:
#
#   julia -O0 --project=<environment> test/against_julia/run.jl <table.tsv> [sample=50] [part=1/4] [fixed] [known] [used] [first] [beside=3] [routes=interpreter,julia,jax]
#
#   sample=n    n texts, evenly spaced over all
#   part=i/n    the i-th of n parts of the texts. The forms in use are in the first parts
#   used        the forms of used.toml alone
#   fixed       the few texts of test/against_julia.jl: those of `Texts.fixed()` and of known_wrong.toml
#   known       the texts of known_wrong.toml, and no others
#   only=words  the texts whose place, kind and number contain the words
#   texts=file  the texts whose titles stand in the file, one on each line
#   first       the first text of each form alone
#   names       the texts of names.toml, and no others
#   beside=n    each text with n of the lines of [beside] in forms.toml, in turn, and not alone
#
# `-O0` halves the time and changed no verdict in a sample of 50 texts.
#
# Without an option it runs every text alone on every route. JAX needs RK_JAX_PYTHON. The table has a line for each
# text, written as soon as it is known: the form, the verdicts, the seconds of the CPU, the text and what was said.
include("texts.jl")
include("functions.jl")
include("compare.jl")
using .Texts, .Compare

const TABLE = ARGS[1]
option(name, default) = (i = findfirst(startswith(name * "="), ARGS); isnothing(i) ? default : split(ARGS[i], '='; limit=2)[2])
const ONLY_USED, ONE_EACH, BESIDE = "used" in ARGS, "first" in ARGS, parse(Int, option("beside", "0"))
const CHOSEN = Tuple(Symbol.(split(option("routes", "interpreter,julia,jax"), ',')))
if :jax in CHOSEN
    import ReactiveKernelsJAX
end

function chosen()
    forms = sort!(filter(form -> !ONLY_USED || form in Texts.USED, Texts.forms()); by=!in(Texts.USED))
    alone = "names" in ARGS ? Texts.cells() : [t for (place, kind) in forms for t in Iterators.take(Texts.texts(place, kind), ONE_EACH ? 1 : typemax(Int))]
    lines = sort!(collect(keys(Texts.TABLES["beside"])))
    all = BESIDE == 0 ? alone : [Texts.beside(t, lines[mod1(BESIDE * (i - 1) + j, length(lines))]) for (i, t) in enumerate(alone) for j in 1:BESIDE]
    n = parse(Int, option("sample", string(length(all))))
    n < length(all) && (all = all[round.(Int, range(1, length(all), n))])
    i, parts = parse.(Int, split(option("part", "1/1"), '/'))
    all[div((i - 1) * length(all), parts)+1:div(i * length(all), parts)]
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
    alone(texts) = [(; text, julia=nothing) for text in texts]
    texts = "fixed" in ARGS ? [alone(Texts.fixed()); Texts.once_wrong(); Texts.known_wrong()] :
        "known" in ARGS ? Texts.known_wrong() : alone(chosen())
    filter!(t -> occursin(option("only", ""), Texts.title(t.text)), texts)
    named = option("texts", "")
    isempty(named) || (titles = Set(readlines(named)); filter!(t -> Texts.title(t.text) in titles, texts))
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
