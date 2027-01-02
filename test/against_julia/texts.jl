# The small texts of updates that compare.jl runs beside plain Julia, put together from forms.toml.
module Texts

using TOML

const TABLES = TOML.parsefile(joinpath(@__DIR__, "forms.toml"))
# The forms that the package and its consumers use.
const USED = Set((place, kind) for (place, kinds) in TOML.parsefile(joinpath(@__DIR__, "used.toml")) for kind in kinds)
# What became of the texts of each form at the last run of them, a letter for each (outcomes.jl).
const OUTCOMES = let file = joinpath(@__DIR__, "outcomes.toml")
    Dict((place, kind) => letters for (place, kinds) in (isfile(file) ? TOML.parsefile(file) : Dict()) for (kind, letters) in kinds)
end
# The letters of the types in the order in which the texts of a form are counted.
const TYPES = "NVBRIXJSFTGQOYMUZELPA"

# The inputs that a text can name. Each text gets those that it names, and `x` and `y`.
const INPUTS = (; x=1.5, y=0.5, z=0.25, n=2, k=3, b=true, c=false, w=[3.0, 1.0, 2.0], v=[0.5, 0.25, 0.75],
    M=[1.0 2.0; 0.5 0.25; 4.0 0.125], ix=[3, 1, 2], bs=[true, false, true], g0=2.5, seen=0.0,
    siz=(; n=2, m=3, at=[3, 1], in=(; at=[2, 1], n=1)), d=(; low=4.5, high=5.5),
    on=(; b=true, bs=[true, false], in=(; b=true)), r=(; low=1.0, high=2.0, part=(; mu=0.5, n=2.0, low=0.25, high=0.75)),
    o=(; low=4.0, high=5.0, part=(; mu=0.75, n=3.0)), q=(; a=[1.0, 2.0, 3.0], s=4.0, u=(; v=[5.0, 6.0, 7.0], mu=1.0)),
    rows=[(; mu=5.0, n=6.0), (; mu=7.0, n=8.0)], arr=(; mu=[5.0, 7.0], at=[1.0 2.0 3.0; 4.0 5.0 6.0]),
    rng=(; key=9, counter=3), nest=(; in=(; rng=(; key=5, counter=1))), lists=[(; at=[1.0, 2.0]), (; at=[3.0, 4.0])],
    picks=(abs, exp))
# Those that are compared after the update, where the text names them.
const OUTPUTS = (:x, :y, :z, :n, :k, :b, :c, :w, :v, :M, :r, :o, :q, :rows, :rng, :seen)

# One text of a form: number `number` of the texts for `kind` in `place`, with the lines `beside` it ("" for none).
struct Text
    place::String
    kind::String
    number::Int
    beside::String
    head::String
    state::String
    update::String
end
title(t::Text) = string(t.place, " <- ", t.kind, " ", t.number, isempty(t.beside) ? "" : " | " * t.beside)
# The text in one line, as it goes into a list.
line(t::Text) = join(filter(!isempty, [isempty(t.head) ? "" : "state(" * strip(t.head, [';', ' ']) * ")", t.state, t.update]), " ;; ")

listed(x::AbstractVector) = x
listed(x) = [x]
parts(x::AbstractString) = (; head="", state="", update=x)
parts(x::AbstractDict) = (; head=get(x, "head", ""), state=get(x, "state", ""), update=x["update"])

# Whether Julia reads the lines at all: `w[: - 1]` and `Float64[begin; x; end, y]` are no texts.
reads(x) = (e = Meta.parse("begin\n$(x.state)\n$(x.update)\nend"; raise=false); !Meta.isexpr(e, (:incomplete, :error)))

# Every text of the form: first those that forms.toml has for it alone, then each text of the kind in each hole of its type.
function texts(place, kind)
    found = Any[parts(x) for x in listed(get(get(TABLES["pairs"], place, Dict()), kind, []))]
    place == "line" && append!(found, map(parts, listed(get(TABLES["lines"], kind, []))))
    for type in string.(collect(TYPES)), hole in listed(get(get(TABLES["places"], place, Dict()), type, [])),
            put in listed(get(get(TABLES["kinds"], kind, Dict()), type, []))
        push!(found, map(x -> replace(x, "□" => put), parts(hole)))
    end
    [Text(place, kind, i, "", x...) for (i, x) in enumerate(filter!(reads, unique(found)))]
end

# The same text with other lines beside it. A text that returns early leaves out the lines after it, as in Julia.
function beside(t::Text, name)
    around = TABLES["beside"][name]
    lines = join(filter(!isempty, [get(around, "before", ""), t.update, get(around, "after", "")]), "; ")
    Text(t.place, t.kind, t.number, name, t.head, t.state, lines)
end

# The forms, by place and kind, in the order of forms.toml's names.
function forms()
    places = sort!(collect(union(keys(TABLES["places"]), keys(TABLES["pairs"]), ("line",))))
    kinds = sort!(collect(union(keys(TABLES["kinds"]), keys(TABLES["lines"]), (keys(p) for p in values(TABLES["pairs"]))...)))
    [(place, kind) for place in places for kind in kinds if !isempty(texts(place, kind))]
end

# The texts of names.toml: what a name holds, its role and what happens to it, a text for each. The place of such a text is
# the first two, and its kind the third.
function cells()
    table = TOML.parsefile(joinpath(@__DIR__, "names.toml"))
    held = Dict("N" => "a number", "V" => "an array", "R" => "a named tuple", "S" => "a stream")
    out = Text[]
    for letter in ("N", "V", "R", "S"), (role, how) in sort!(collect(table["roles"][letter]); by=first),
            (event, lines) in sort!(collect(table["events"][letter]); by=first)
        source = get(how, "of", nothing)
        writes = get(how, "writes", isnothing(source) ? nothing : table["writes"][letter])
        x = parts(lines)
        both = x.state * x.update
        occursin('◆', both) && isnothing(writes) && continue
        # Plain Julia has nothing for a write to the name of an equation, which the next write to its inputs undoes.
        haskey(how, "state") &&
            occursin(r"□(\[[^\]]*\]|\.\w+)?\s*(\.?\+?=)(?!=)|□, \w+ =|copy!\(□", both) && continue
        occursin('◇', both) && isnothing(source) && continue
        fill(s) = replace(replace(s, "◆" => something(writes, "")), "□" => how["name"], "◇" => something(source, ""))
        state, update = fill(x.state), join(filter(!isempty, [get(how, "before", ""), fill(x.update)]), "; ")
        haskey(how, "around") && (update = replace(how["around"], "□" => update))
        haskey(how, "head") && ((state, update) = (join(filter(!isempty, [state, "$(how["head"]) = begin; $update; end"]), "; "), how["call"]))
        push!(out, Text("$(held[letter]), $role", event, 1, "", "", join(filter(!isempty, [get(how, "state", ""), state]), "; "), update))
    end
    filter(reads, out)
end

# A few texts that are right on every route and have, together, every place and every kind that such a text has.
function fixed()
    right = [form for form in forms() if occursin('R', get(OUTCOMES, form, ""))]
    left = Set{Any}(x for (place, kind) in right for x in (:place => place, :kind => kind))
    chosen = Text[]
    # First the forms that bring both a new place and a new kind.
    for least in (2, 1), (place, kind) in right
        both = (:place => place, :kind => kind)
        count(in(left), both) >= least || continue
        foreach(x -> delete!(left, x), both)
        push!(chosen, texts(place, kind)[findfirst('R', OUTCOMES[(place, kind)])])
    end
    chosen
end

# The texts that are known to give another value than plain Julia, each with the outputs that known_wrong.toml says by hand.
known_wrong() = listed_texts("text", "known wrong")
# The texts that were, and have to be right now.
once_wrong() = listed_texts("once", "once wrong")
listed_texts(list, place) = [(; text=Text(place, x["form"], 1, "", parts(x)...), julia=get(x, "julia", nothing))
    for x in get(TOML.parsefile(joinpath(@__DIR__, "known_wrong.toml")), list, [])]

# Whether the text names `name`: as a word of its own that is no field and no part of a longer name, but `2w` names `w`.
# With `calls` the word may be a call too.
calls(text, name) = occursin(Regex("(?<![A-Za-z_.])\\Q" * name * "\\E(?![\\w!])"), text)
names(text, name) = occursin(Regex("(?<![A-Za-z_.])\\Q" * name * "\\E(?![\\w!(])"), text)

# The whole text: the lines of the state with the update `go!`, the inputs and the names of the outputs. `plain` gives the
# lines in plain Julia, where they stand in a function of the inputs.
function whole(t::Text; plain=false)
    own = t.state * "; " * t.update
    methods = [d for (n, d) in sort!(collect(TABLES["methods"])) if calls(own, n)]
    held = [d for (n, d) in sort!(collect(TABLES["held"])) if names(own, n)]
    before = [d for (n, d) in TABLES["before"] if names(own, n)]
    all = join([t.head; own; methods; held; before], "; ")
    inputs = NamedTuple{Tuple(n for n in keys(INPUTS) if n in (:x, :y) || names(all, string(n)))}(INPUTS)
    outputs = Tuple(n for n in OUTPUTS if haskey(inputs, n))
    # A `return` of the text itself ends the update, and the lines after it are not run.
    ends = occursin(r"\breturn\b", t.update) ? [] : ["return nothing"]
    text = join([held; filter(!isempty, [t.state]); methods; "go!() = begin"; before; t.update; ends; "end"], "\n")
    if plain
        # The longest part first: `touch!(__self__)` before `(__self__)`.
        for part in sort!(collect(keys(TABLES["plain"])); by=length, rev=true)
            text = replace(text, part => TABLES["plain"][part])
        end
        first = [d for (n, d) in TABLES["plain_before"] if occursin(n * "[", text)]
        text = join([first; text; "go!()"; "($(join(outputs, ", ")),)"], "\n")
    end
    (; text="begin\n$text\nend", inputs, outputs, t.head)
end

end
