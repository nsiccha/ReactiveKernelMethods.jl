# Writes outcomes.toml from the tables of run.jl, in plain Julia without the package:
#
#   julia test/against_julia/outcomes.jl <table.tsv>...
#
# The file has a letter for each text of a form, in the order in which texts.jl counts them:
#
#   R   the value of plain Julia on every route
#   r   the same, but a route stops with an error
#   j   the same on the interpreter and in compiled Julia, and nothing is known of JAX
#   s   refused, or no route takes it
#   w   another value than plain Julia on some route, and nothing said so
#   -   plain Julia itself gives no value
#   .   not run
#
# A text that the tables lack keeps the letter that it had. So `git diff` shows what a change of the package did. A line of
# a table counts for the text that it ran, and not for another one that has the same number now. The titles of the texts
# without a letter are printed, for `run.jl <table> texts=<file>`.
using TOML
include("texts.jl")

const FILE = joinpath(@__DIR__, "outcomes.toml")

function letter(verdicts)
    "no Julia" in verdicts && return '-'
    "wrong" in verdicts && return 'w'
    "right" in verdicts || return 's'
    "stops" in verdicts && return 'r'
    all(==("right"), verdicts) ? 'R' : 'j'
end

function main(tables)
    found = Dict{Tuple{String,String,String},Char}()
    for table in tables
        lines = eachline(table)
        startswith(first(lines), "place\tkind\tnumber\tbeside\tinterpreter\tjulia\tjax\t") || error("$table is no table of run.jl")
        for row in Iterators.drop(eachline(table), 1)
            cells = split(row, '\t')
            isempty(cells[4]) && (found[(cells[1], cells[2], cells[14])] = letter(cells[5:7]))
        end
    end
    quoted(x) = occursin('\'', x) ? "\"" * escape_string(x, ('$',)) * "\"" : "'$x'"
    counts = Dict{Char,Int}()
    open_texts = String[]
    open(FILE, "w") do io
        println(io, "# What becomes of each text of forms.toml, a letter for each. outcomes.jl writes this file and explains the letters.")
        place = nothing
        for form in Texts.forms()
            before = get(Texts.OUTCOMES, form, "")
            letters = map(t -> get(found, (form..., Texts.line(t)), get(before, t.number, '.')), Texts.texts(form...))
            append!(open_texts, (Texts.title(t) for (t, l) in zip(Texts.texts(form...), letters) if l == '.'))
            all(==('.'), letters) && continue
            foreach(l -> counts[l] = get(counts, l, 0) + 1, letters)
            form[1] == place || println(io, "\n[", quoted(form[1]), "]")
            place = form[1]
            println(io, quoted(form[2]), " = '", join(letters), "'")
        end
    end
    Dict((p, k) => l for (p, kinds) in TOML.parsefile(FILE) for (k, l) in kinds)
    println(stderr, join(("$l $n" for (l, n) in sort!(collect(counts))), "  "))
    foreach(println, open_texts)
end
main(ARGS)
