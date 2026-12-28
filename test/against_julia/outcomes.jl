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
# A text that the tables lack keeps the letter that it had. So `git diff` shows what a change of the package did.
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
    found = Dict{Tuple{String,String,Int},Char}()
    for table in tables
        lines = eachline(table)
        startswith(first(lines), "place\tkind\tnumber\tbeside\tinterpreter\tjulia\tjax\t") || error("$table is no table of run.jl")
        for row in Iterators.drop(eachline(table), 1)
            place, kind, number, beside, verdicts... = split(row, '\t')[1:7]
            isempty(beside) && (found[(place, kind, parse(Int, number))] = letter(verdicts))
        end
    end
    quoted(x) = occursin('\'', x) ? "\"" * escape_string(x, ('$',)) * "\"" : "'$x'"
    counts = Dict{Char,Int}()
    open(FILE, "w") do io
        println(io, "# What becomes of each text of forms.toml, a letter for each. outcomes.jl writes this file and explains the letters.")
        place = nothing
        for form in Texts.forms()
            before = get(Texts.OUTCOMES, form, "")
            letters = map(t -> get(found, (form..., t.number), get(before, t.number, '.')), Texts.texts(form...))
            all(==('.'), letters) && continue
            foreach(l -> counts[l] = get(counts, l, 0) + 1, letters)
            form[1] == place || println(io, "\n[", quoted(form[1]), "]")
            place = form[1]
            println(io, quoted(form[2]), " = '", join(letters), "'")
        end
    end
    Dict((p, k) => l for (p, kinds) in TOML.parsefile(FILE) for (k, l) in kinds)
    println(join(("$l $n" for (l, n) in sort!(collect(counts))), "  "))
end
main(ARGS)
