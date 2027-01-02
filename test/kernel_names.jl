# What a second name for a value does in an update (src/kernel_names.jl). Each text is run as an update and, line by line,
# in plain Julia, where a second name is the same value. The build gives Julia's numbers or refuses the text, but where a
# comment beside a test says otherwise.
module TestKernelNames

using Test, ReactiveKernelMethods
using ReactiveKernelMethods: @kernel
using ReactiveKernels: @traceable, random_normal
using LinearAlgebra: cholesky, Symmetric

# The lines in plain Julia. A named tuple of a state is a value whose fields can be written, and so is a stream.
module PlainJulia
using LinearAlgebra
using ReactiveKernels: random_normal
struct Fields
    values::Dict{Symbol,Any}
end
fields(x) = x
fields(x::NamedTuple) = Fields(Dict{Symbol,Any}(k => fields(v) for (k, v) in pairs(x)))
of(x::Fields) = getfield(x, :values)
Base.getproperty(x::Fields, n::Symbol) = of(x)[n]
Base.setproperty!(x::Fields, n::Symbol, v) = (of(x)[n] = v)
Base.keys(x::Fields) = keys(of(x))
Base.merge(a::NamedTuple, x::Fields) = merge(a, NamedTuple(of(x)))
Base.merge(x::Fields, y::Fields) = Fields(merge(of(x), of(y)))
apart(x) = x isa Union{Fields,AbstractArray} ? copy(x) : x
Base.copy(x::Fields) = Fields(Dict{Symbol,Any}(k => apart(v) for (k, v) in of(x)))
# `copy!` gives each field a value of its own, and the array that the field had stays as it was.
Base.copy!(x::Fields, y::Fields) = (foreach(((k, v),) -> v isa Fields ? copy!(of(x)[k], v) : (of(x)[k] = apart(v)), of(y)); x)
Base.copy!(x::Fields, y::NamedTuple) = copy!(x, fields(y))
randn(rng::Fields) = (at = rng.counter; rng.counter = at + 1; random_normal(rng.key, at))
stream_at(n) = fields((; key=n + 4, counter=n))
random_stream(n) = fields((; key=n, counter=0))
list_of(u) = [u, 2 * u]
pair_of(u) = fields((; mu=2 * u, n=u))
number_of(u) = 3 * u
like_z(u) = fields((; p=[u, u], b=u))
# A named tuple back, with its fields by name.
back(x) = x
back(x::Fields) = NamedTuple(n => back(of(x)[n]) for n in sort!(collect(keys(x))))
end
in_julia(x) = Meta.isexpr(x, :tuple) && Meta.isexpr(first(x.args), :parameters) ?
    Expr(:call, :fields, Expr(:tuple, in_julia.(x.args)...)) : x isa Expr ? Expr(x.head, in_julia.(x.args)...) : x
sorted(x) = x isa NamedTuple ? NamedTuple(n => sorted(x[n]) for n in sort!(collect(keys(x)))) : x
alike(a, b) = a isa NamedTuple ? keys(a) == keys(b) && all(alike.(values(a), values(b))) : a ≈ b

@traceable stream_at(n) = (; key=n + 4, counter=n)

const INPUTS = (; rng=random_stream(7), z=(; p=[1.0, 4.0], b=2.0), y=[1.0, 2.0], w=[3.0, 5.0], c=true, n=3, out=0.0, x=0.0)
const STATES = Ref(0)
# The state with the inputs above, the lines `updates` and `go!`, whose lines are `body`.
function state_of(updates, body, inputs)
    name = "names_$(STATES[] += 1)"
    Core.eval(@__MODULE__, Meta.parse("@kernel $name($(join(keys(inputs), ", "))) = begin\n$updates\ngo!() = begin\n$body\nend\nend"))
end
build(updates, body, outputs; inputs=INPUTS, kw...) =
    Base.invokelatest(compile_state_transition, Base.invokelatest(state_of, updates, body, inputs), :go!, inputs; outputs, kw...)
function plain(updates, body, outputs; inputs=INPUTS)
    lines = Meta.parse("begin\n$updates\ngo!() = begin\n$body\nend\nend")
    given = (:($n = fields($(QuoteNode(deepcopy(v))))) for (n, v) in pairs(inputs))
    Core.eval(PlainJulia, Expr(:let, Expr(:block, given...), Expr(:block, in_julia(lines).args..., :(go!()),
        Expr(:tuple, (:(back($n)) for n in outputs)...))))
end
# What the update gives, by `run!` and by the prepared method.
function results(updates, body, outputs; kw...)
    s = build(updates, body, outputs; kw...)
    Tuple(values(run!(s))), Tuple(values(transition!(prepare_julia(s))))
end
gives(expected, updates, body, outputs; kw...) =
    all(got -> all(alike.(map(sorted, got), expected)), results(updates, body, outputs; kw...))
# Whether that is what the lines give in Julia.
gives_julias_values(body, outputs=(:x, :out, :rng); updates="", inputs=INPUTS, kw...) =
    gives(plain(updates, body, outputs; inputs), updates, body, outputs; inputs, kw...)

@testset "a stream with two names from which the method draws is refused" begin
    refused(old, new, body, outputs=(:x, :out, :rng); updates="", by="go!") =
        @test_throws "`$by` gives the stream `$old` a second name, `$new`, and the method draws from " build(updates, body, outputs)
    # The two draws gave one number.
    refused("made", "other", "made = stream_at(n)\nother = made\nx = randn(other)\nout = randn(made)")
    # The order of the lines is not asked.
    refused("made", "other", "made = stream_at(n)\nx = randn(made)\nother = made\nout = randn(other)")
    refused("made", "other", "made = stream_at(n)\nother = made\nx = randn(made)\nout = 1.0 * other.counter")
    # The caller got back a stream that had not moved.
    refused("rng", "other", "other = rng\nx = randn(other)")
    refused("rng", "other", "other = rng\nx = randn(rng)\nout = randn(other)", (:x, :out))
    refused("other", "third", "other = rng\nthird = other\nx = randn(third)")
    refused("rng", "other", "other = rng\nx = randn(other)\nrng = other")
    @testset "as a field" begin
        refused("rng", "t.inner", "t = (; inner=rng)\nx = randn(t.inner)")
        refused("rng", "t.inner", "t = (; inner=rng, n)\nx = randn(t.inner)\nout = randn(rng)", (:x, :out))
        refused("rng", "t.one", "t = (; one=rng, two=rng)\nx = randn(t.one)\nout = randn(t.two)")
        refused("t.a.b", "s.a.b", "t = (; a=(; b=rng), n)\ns = t\nx = randn(s.a.b)")
        # Nothing but the draw says here that `made` is a stream.
        refused("made", "t.inner", "made = stream_at(n)\nt = (; inner=made, n)\nx = randn(t.inner)\nout = 1.0 * made.counter")
    end
    @testset "through an update" begin
        refused("r", "other", "draw!(rng)\nout = randn(rng)"; by="draw!",
            updates="draw!(r) = begin\nother = r\nx = randn(other)\nend")
        refused("rng", "t.inner", "t = (; inner=rng)\ndraw!(t.inner)"; updates="draw!(r) = begin\nx = randn(r)\nend")
        refused("rng", "other", "other = same(rng)\nx = randn(other)"; updates="same(r) = begin\nreturn r\nend")
        refused("rng", "t.a", "t = both(rng)\nx = randn(t.a)\nout = randn(rng)";
            updates="both(r) = begin\nreturn (; a=r, b=1.0)\nend")
        refused("r", "mine", "x += drawn(rng)\nx += drawn(rng)", (:x,); by="drawn",
            updates="drawn(r) = begin\nmine = r\nreturn randn(mine)\nend")
    end
    # Each round of the loop drew the same number: `rng` has not moved.
    refused("rng", "other", "for i in 1:n\nother = rng\nx += randn(other)\nend", (:x,))
    # In one arm of a branch.
    refused("made", "other", "made = stream_at(n)\nif c\nother = rng\nelse\nother = made\nend\nx = randn(other)\nout = randn(made)")
    # Each call has a name of its own for the caller's stream.
    @test_throws "`drawn` gives the stream `r` a second name, `mine`, and the method draws from `mine` and uses another name " *
        "of that stream as well" build("drawn(r) = begin\nmine = r\nreturn randn(mine)\nend",
        "x += drawn(rng)\nx += drawn(rng)", (:x,))
end

@testset "a stream with one name, or with a second one that nobody uses" begin
    right(body, outputs=(:x, :out, :rng); updates="") = @test gives_julias_values(body, outputs; updates)
    right("x = randn(rng)\nout = randn(rng)")
    right("made = stream_at(n)\nother = made\nx = randn(other)\nout = randn(other)")
    right("made = stream_at(n)\nother = made\nx = randn(other)\nout = 1.0 * made.key")
    # The caller does not ask for the stream, and no line reads it.
    right("other = rng\nx = randn(other)\nout = randn(other)", (:x, :out))
    # The two ways out that the words name: the first name throughout, and a copy.
    right("made = stream_at(n)\nx = randn(made)\nout = randn(made)")
    right("other = copy(rng)\nx = randn(other)\nout = randn(rng)")
    right("other = copy(rng)\nx = randn(other)")
    # A copy as a field, also before a line that moves the stream on.
    right("t = (; inner=copy(rng), n)\nx = randn(t.inner)\nout = randn(rng)")
    right("t = (; inner=copy(rng), drawn=randn(rng))\nx = randn(t.inner)\nout = t.drawn")
    right("t = (; a=(; b=copy(rng)), n)\nx = randn(t.a.b)\nout = randn(rng)")
    # A stream of its own, made of the fields of another.
    right("mine = (; key=rng.key, counter=rng.counter)\nx = randn(mine)\nout = randn(rng)")
    right("mine = (; rng..., counter=0)\nx = randn(mine)\nout = randn(rng)")
    # `copy!` writes the values and gives no name.
    right("other = random_stream(3)\ncopy!(other, rng)\nx = randn(other)\nout = randn(rng)")
    @testset "told to an update" begin
        draw = "draw!(r) = begin\nx = randn(r)\nend"
        right("draw!(rng)\nout = randn(rng)"; updates=draw)
        right("draw!(; r=rng)\nout = randn(rng)"; updates="draw!(; r) = begin\nx = randn(r)\nend")
        right("draw!(2.0)\nout = randn(rng)"; updates="draw!(a; r=rng) = begin\nx = a * randn(r)\nend")
        right("twice!(rng)\nout = randn(rng)"; updates="$draw\ntwice!(r) = begin\ndraw!(r)\ndraw!(r)\nend")
        right("for i in 1:n\ndraw!(rng)\nout += x\nend"; updates=draw)
        right("if c\ndraw!(rng)\nend\nout = randn(rng)"; updates=draw)
        # One stream told to two arguments is one stream there.
        right("both!(rng, rng)"; updates="both!(r, s) = begin\nx = randn(r)\nout = randn(s)\nend")
        right("x = drawn(rng)\nout = drawn(rng)"; updates="drawn(r) = begin\nreturn randn(r)\nend")
        right("other = apart(rng)\nx = randn(other)\nout = randn(rng)"; updates="apart(r) = begin\nreturn copy(r)\nend")
    end
end

# The words for `what`, "an array" or "a named tuple", that `old` and `new` are, up to the write and the read. `wrote` and
# `read` are the names that they take.
second(what, old, new, wrote, read; by="go!", back=false) = "`$by` gives the $what `$old` a second name, `$new`, writes " *
    wrote * (back ? ", and the caller gets `$read` back" : " and reads `$read` after that")

@testset "a write into an array under one of two names, and a read under the other, is refused" begin
    refused(old, new, wrote, read, body, outputs=(:out,); updates="", by="go!", back=false) =
        @test_throws second("array", old, new, "into `$wrote`", read; by, back) build(updates, body, outputs)
    @testset "$write" for write in ("z2[1] = 9.0", "z2 .= 2 .* z2", "z2 .+= 1.0", "copy!(z2, w)", "copyto!(z2, w)")
        refused("y", "z2", "z2", "y", "z2 = y\n$write\nout = sum(y)")
    end
    refused("y", "z2", "y", "z2", "z2 = y\ny[1] = 9.0\nout = sum(z2)")
    # The caller selected `y`.
    refused("y", "z2", "z2", "y", "z2 = y\nz2[1] = 9.0", (:y,); back=true)
    # A line with two names, and one after the other.
    refused("w", "y", "y", "w", "y, z2 = w, y\ny[1] = 9.0\nout = sum(w)")
    @test_throws "gives the array `y` a second name, `b1`, writes into `a1`, which is that array too, and reads `b1`" build("",
        "a1, b1 = y, y\na1[1] = 9.0\nout = sum(b1)", (:out,))
    @test_throws "writes into `s` and reads `y`, which is that array too, after that" build("",
        "z2 = y\ns = z2\ns[1] = 9.0\nout = sum(y)", (:out,))
    @testset "in a branch and a loop" begin
        refused("y", "z2", "y", "z2", "if c\nz2 = y\nelse\nz2 = w\nend\ny[1] = 9.0\nout = sum(z2)")
        refused("y", "z2", "y", "z2", "z2 = y\nif c\ny[1] = 9.0\nend\nout = sum(z2)")
        # The read of the second round.
        refused("y", "z2", "y", "z2", "z2 = y\nfor i in 1:n\nout += sum(z2)\ny .= 2 .* y\nend")
    end
    @testset "as a field" begin
        refused("y", "r.a", "r.a", "y", "r = (; a=y, b=1.0)\nr.a[1] = 9.0\nout = sum(y)")
        refused("z.p", "keep", "z.p", "keep", "keep = z.p\nz.p[1] = 3.0\nout = sum(keep)")
        refused("w", "z.p", "z.p", "w", "z.p = w\nz.p[1] = 3.0\nout = sum(w)")
        refused("z.p", "t.p", "t.p", "z.p", "t = (; z..., b=8.0)\nt.p[1] = 7.0\nout = sum(z.p)")
        # `r` is another named tuple from the second line on, with the same array.
        refused("y", "r.a", "y", "r.a", "r = (; a=y, b=1.0)\nr = (; r..., b=2.0)\ny[1] = 9.0\nout = sum(r.a)")
        refused("y", "r.a", "r.a", "y", "r = (; b=copy(y), a=y)\nr.a[1] = 9.0\nout = sum(y)")
    end
    @testset "through an update" begin
        refused("y", "z2", "y", "z2", "z2 = same(y)\ny[1] = 5.0\nout = sum(z2)"; updates="same(r) = begin\nreturn r\nend")
        # An argument that the call leaves out is the array that its default names.
        for lines in ("y[1] = 7.0\nout = a * sum(r)\nend", "step!()\nout = a * sum(r)\nend\nstep!() = begin\ny .= 2 .* y\nend")
            @test gives_julias_values("act!(1.0)", (:out, :y); updates="act!(a; r=y) = begin\n$lines")
        end
    end
    # Reading an entry under the name that missed a write still needs its old value.
    for write in ("y .= y .+ 1.0", "y .+= 1.0", "y .= w .+ y[1]", "y .= sum(y)", "y .= y", "y[2] = 0.0", "if c\ny .= w\nend")
        refused("y", "z2", "z2", "y", "z2 = y\nz2[1] = 9.0\n$write\nout = sum(y)")
    end
    # A write into a range is refused by itself, before the build looks at the two names.
    @test_throws "`y[1:1] = ...` writes a range of entries at once" build("", "z2 = y\nz2[1] = 9.0\ny[1:1] .= 0.0\nout = sum(y)", (:out,))
    refused("y", "z2", "y", "z2", "z2 = y\nz2[1] = 9.0\ny .= w\nout = sum(z2)")
    # What the update returns has no name in the text, and goes by the one that it had.
    refused("y", "t.a", "y", "t.a", "t = both(y)\ny[1] = 5.0\nout = sum(t.a)";
        updates="both(r) = begin\nreturn (; a=r, b=1.0)\nend")
    @testset "$view shows the array" for view in ("w'", "transpose(w)", "vec(w)")
        @test_throws "gives `t` the value `$view`, which in Julia shows an array and is no copy of it. The method writes " *
            "into `w` and reads `t` after that" build("", "t = $view\nw[1] = 9.0\nout = sum(t)", (:out,))
    end
end

@testset "an array with one name, or with a second one that misses no write" begin
    right(body, outputs=(:out, :y, :w); updates="") = @test gives_julias_values(body, outputs; updates)
    right("z2 = y\nout = sum(z2)")
    right("z2 = y\nout = sum(z2)\ny[1] = 9.0")
    # Both ways out that the words name.
    right("y[1] = 9.0\nout = sum(y)")
    right("z2 = copy(y)\nz2[1] = 9.0\nout = sum(y)")
    right("z2 = copy(y)\ny[1] = 9.0\nout = sum(z2)")
    right("r = (; a=copy(y), b=1.0)\nr.a[1] = 9.0\nout = sum(y)")
    right("r = (; b=copy(y), a=y)\nr.b[1] = 9.0\nout = sum(r.a)")
    right("a1, b1 = y, copy(y)\nb1[1] = 9.0\nout = sum(a1)")
    right("t = copy(w')\nw[1] = 9.0\nout = sum(t)")
    right("w[1] = 9.0\nt = w'\nout = sum(t)")
    # A line that writes every entry needs none of the old ones, and one that reads them does.
    @testset "$write after a write that the name has missed" for write in ("y .= w", "y .= 2.0", "y .= 2 .* w", "y .= z2", "copy!(y, w)")
        right("z2 = y\nz2[1] = 9.0\n$write\nout = sum(y)")
        right("z2 = hands_on!(y)\n$write\nout = sum(y)"; updates="hands_on!(a) = begin\na[1] = 9.0\nreturn a\nend")
        right("z2 = y\nz2[1] = 9.0\n$write\ny[1] += 1.0\nout = sum(y)")
    end
    # What the second name holds is computed anew, or the name gets another value.
    right("z2 = y\nz2 = 2 .* z2\nout = sum(y)")
    right("z2 = y\nz2 = w\ny[1] = 9.0\nout = sum(z2)")
    right("z2 = y\ny = 2 .* y\nout = sum(z2)")
    right("y, w = w, y\ny[1] = 9.0\nout = sum(w)")
    right("t = 2 .* w'\nw[1] = 9.0\nout = sum(t)")
    right("for i in 1:n\nz2 = y\nout += sum(z2)\ny .= 2 .* y\nend")
    # The caller does not ask for `y`, and no line reads it after the write.
    right("z2 = y\nz2[1] = 9.0\nout = sum(z2)", (:out,))
    right("z2 = apart(y)\ny[1] = 5.0\nout = sum(z2)"; updates="apart(r) = begin\nreturn copy(r)\nend")
    right("act!(1.0)"; updates="act!(a; r=copy(y)) = begin\ny[1] = 7.0\nout = a * sum(r)\nend")
    right("act!(1.0, y)"; updates="act!(a, r) = begin\nout = a * sum(r)\ny[1] = 7.0\nend")
end

const WITH_MATRIX = (; INPUTS..., M=[1.0 2.0; 0.5 0.25; 4.0 0.125], v=[0.5, 0.25, 0.75], arr=(; at=[1.0 2.0 3.0; 4.0 5.0 6.0]))
# In Julia the variable of `for el in eachcol(M)` shows a column of `M`. Here it has a copy, which goes back into `M` after each
# line that writes into it.
@testset "the variable of a loop over columns or rows is written" begin
    right(body, outputs=(:out, :M); updates="") = @test gives_julias_values(body, outputs; updates, inputs=WITH_MATRIX)
    @testset "$write" for write in ("el[1] = 9.0", "el .= 7.0", "el .+= 1.0", "el[1] += 1.0", "copy!(el, 2 .* el)", "copyto!(el, 2 .* el)",
            "el[1] = two!()", "if el[1] > 1.5\nel[1] = 9.0\nelse\nel[2] = 8.0\nend", "el[1] > 1.5 && (el[1] = 9.0)",
            "for i in 1:2\nel[i] += el[i + 0]\nend", "el[1] = 9.0\nout += sum(el) + sum(M)\nel[2] = el[1] + 1",
            "el[1] = 9.0\nel[2] > 0.3 && continue\nel[2] = 7.0", "el[1] = 9.0\nbreak", "el[2] < 0.3 && break\nel[1] = 9.0",
            # From its new value on the name is no column any more.
            "el[1] = 9.0\nel = 2 .* el\nel[1] = 7.0\nout += sum(el)")
        for over in ("eachcol(M)", "eachrow(M)")
            right("for el in $over\n$write\nend"; updates="two!() = begin\nx += 1.0\nreturn 2.0\nend")
        end
    end
    right("for (j, el) in enumerate(eachcol(M))\nel[1] = 10.0 * j\nend")
    right("for el in eachcol(arr.at)\nel[1] = 9.0\nend\nout = arr.at[1, 2]", (:out,))
    right("A = 2 .* M\nfor el in eachcol(A)\nel[1] = 9.0\nend\nout = sum(A)")
    right("for el in eachcol(2 .* M)\nel[1] = 9.0\nout += sum(el)\nend")
    right("for el in eachcol(M)\nel[1] = 9.0\nend\nfor el in eachrow(M)\nel[1] += 1.0\nend")
    right("fills!(M)"; updates="fills!(A) = begin\nfor el in eachcol(A)\nel .= v\nend\nend")
    for read in ("M[1, 1]", "sum(M)")
        right("out = $read + stir!()"; updates="stir!() = begin\nfor el in eachcol(M)\nel[1] = 9.0\nend\nreturn 2.0\nend")
    end
    # A loop that reads alone, and one that reads a column before it is written.
    right("for el in eachcol(M)\nout += sum(el)\nend")
    right("for (j, el) in enumerate(eachcol(M))\nout += el[1]\nM[:, j] = v\nend")
end
@testset "what would miss a write by the variable of a loop, or one into its array, is refused" begin
    puts, moves = "puts!(p) = begin\np[1] = 9.0\nend", "moves!(p) = begin\nM .= 2 .* M\nout += p[1]\nend"
    refused(words, body; updates="") = @test_throws words build(updates, body, (:out, :M); inputs=WITH_MATRIX)
    column(part, wrote, read) =
        "goes over the $(part)s of `M` as `el`, writes into `$wrote`, and reads `$read` after that. In Julia `el` shows the $part"
    refused(column("column", "el", "M"), "for el in eachcol(M)\nputs!(el)\nend"; updates=puts)
    refused(column("row", "el", "M"), "for el in eachrow(M)\nputs!(el)\nend"; updates=puts)
    refused(column("column", "M", "el"), "for (j, el) in enumerate(eachcol(M))\nM[:, j] = v\nout += el[1]\nend")
    refused(column("column", "M", "el"), "for el in eachcol(M)\nmoves!(el)\nend"; updates=moves)
    # The build cannot say whether `el` is the column, or which one.
    refused(column("column", "el", "M"), "for el in eachcol(M)\nif c\nel = 2 .* el\nend\nel[1] = 9.0\nend")
    refused(column("column", "el", "M"), "for (j, el) in enumerate(eachcol(M))\nj = 1\nel[1] = 9.0\nend")
    refused("goes over the columns of `M'` as `el`, writes into `el`, and the caller gets `M` back", "for el in eachcol(M')\nel[1] = 9.0\nend")
    refused("gives the array `el` a second name, `t`, writes into `t`", "for el in eachcol(M)\nt = el\nt[1] = 9.0\nend")
    # What the words say to write.
    right(body; updates="") = @test gives_julias_values(body, (:out, :M); updates, inputs=WITH_MATRIX)
    right("for k in axes(M, 2)\nel = M[:, k]\nputs!(el)\nM[:, k] = el\nend"; updates=puts)
    right("for k in axes(M, 1)\nel = M[k, :]\nputs!(el)\nM[k, :] = el\nend"; updates=puts)
    right("for k in axes(M, 2)\nM[:, k] = v\nel = M[:, k]\nout += el[1]\nend")
end
# In Julia a loop goes on over the array that it began with, whatever the name of that array gets in a round.
@testset "the array that a loop goes over gets another value in the loop" begin
    right(body; updates="") = @test gives_julias_values(body, (:out, :M, :v); updates, inputs=WITH_MATRIX)
    grows = "grows!() = begin\nv = 2 .* v\nM = 2 .* M\nend"
    right("for e in v\nout += e\nv = 2 .* v\nend")
    right("for e in v\nv = 2 .* v\nout += e\nend")
    right("for (i, e) in enumerate(v)\nout += i * e\nif e < 0.3\nv = 2 .* v\nbreak\nend\nend")
    right("for el in eachcol(M)\nM = 2 .* M\nout += el[1]\nend")
    right("for el in eachcol(arr.at)\nout += el[1]\narr.at = 2 .* arr.at\nend")
    right("for e in v\nfor g in v\nout += e * g\nend\nv = 2 .* v\nend")
    # A write into the array reaches later rounds, and a new value before or after the loop is none in it.
    right("for e in v\nout += e\nv .= 2 .* v\nend")
    right("for i in 1:2\nfor e in v\nout += e\nend\ngrows!()\nend"; updates=grows)
    refused(words, body; updates="") = @test_throws words build(updates, body, (:out, :M, :v); inputs=WITH_MATRIX)
    refused("goes over `v` in a loop, and `v` gets another value in that loop", "for e in v\nout += e\ngrows!()\nend"; updates=grows)
    refused("go over `eachcol(rounds)`", "for el in eachcol(M)\nout += el[1]\ngrows!()\nend"; updates=grows)
    refused("goes over `v` in a loop that writes into that array and gives `v` another value as well",
        "for (i, e) in enumerate(v)\nv[3] = 5.0\nout += e\nif i == 2\nv = 2 .* v\nend\nend")
    refused("goes over `M'` in a loop that writes into `M`", "for el in eachcol(M')\nout += el[1]\nM[1, :] = [7.0, 7.0]\nend")
    # What the words say to write.
    right("rounds = copy(v)\nfor e in rounds\nout += e\ngrows!()\nend"; updates=grows)
    right("rounds = copy(M)\nfor el in eachcol(rounds)\nout += el[1]\ngrows!()\nend"; updates=grows)
    right("t = copy(v)\nfor (i, e) in enumerate(v)\nv[3] = 5.0\nout += e\nif i == 2\nt = 2 .* v\nend\nend\nv = t")
end

@testset "a write to a named tuple under one of two names, and a read under the other, is refused" begin
    refused(old, new, wrote, read, body, outputs=(:out,); updates="", by="go!", back=false) =
        @test_throws second("named tuple", old, new, wrote, read; by, back) build(updates, body, outputs)
    refused("z", "t", "`t.b`", "z.b", "t = z\nt.b = 9.0\nout = z.b")
    refused("z", "t", "`z.b`", "t.b", "t = z\nz.b = 9.0\nout = t.b")
    refused("z", "t", "`t.b`", "z.b", "t = z\nt.b = 9.0", (:z,); back=true)
    refused("z", "t.in", "`t.in.b`", "z.b", "t = held(z)\nt.in.b = 5.0\nout = z.b";
        updates="held(r) = begin\nreturn (; in=r, k=1.0)\nend")
    # Another array for the field, and a write into the one that it has.
    refused("z", "t", "`t.p`", "z.p", "t = z\nt.p = w\nout = sum(z.p)")
    refused("z", "t", "into `t.p`", "z.p", "t = z\nt.p[1] = 7.0\nout = sum(z.p)")
    refused("z", "s.in", "`s.in.b`", "z.b", "s = (; in=z, k=1.0)\ns.in.b = 5.0\nout = z.b")
    refused("z", "t", "`z.b`", "t.b", "t = z\ncopy!(z, (; p=w, b=1.0))\nout = t.b")
    refused("s", "r", "`z.b`, which stands for a part of it,", "r.in.b", "s = (; in=z, k=1.0)\nr = s\nz.b = 5.0\nout = r.in.b")
    @test_throws "gives the named tuple `r` a second name, `s`, writes into `y`, which stands for a part of it, and reads " *
        "`s.a` after that" build("", "r = (; a=y, b=1.0)\ns = r\ny[1] = 9.0\nout = sum(s.a)", (:out,))
    refused("z", "t", "`z.b`", "t.b", "t = z\nwhile out < 3.0\nout += t.b\nz.b = z.b + 1.0\nend")
    @testset "an argument whose default names the value: $act" for (act, call) in (
            ("z.b = 7.0\nout = q.b * x", "act!(x; q=z)"), ("z.b = 7.0\nout = q.b * x", "act!(x, q=z)"),
            ("nr!(z)\nout = q.b * x", "act!(x; q=z)"), ("nz!()\nout = q.b * x", "act!(x; q=z)"))
        refused("z", "q", "`z.b`", "q.b", "act!(1.0)"; by="act!",
            updates="nr!(r) = begin\nr.b = 7.0\nend\nnz!() = begin\nz.b = 7.0\nend\n$call = begin\n$act\nend")
    end
    # The other direction is built below.
    refused("q", "r", "`q.b`", "r.b", "act!(z)"; by="act!", updates="act!(q; r=q) = begin\nq.b = 5.0\nout = r.b\nend")
    refused("c", "r", "`r.b`", "c.b", "act!(z)"; by="act!",
        updates="act!(q; c=copy(q), r=c) = begin\nr.b = 5.0\nout = c.b\nend")
end

# Whether two names stand for one stream is asked where the method draws. A name that has got another stream by then is no
# second name.
@testset "a stream that had two names, or changes its name, before the draw" begin
    right(body, outputs=(:x, :out, :rng); updates="") = @test gives_julias_values(body, outputs; updates)
    refused(old, new, body, outputs=(:x, :out, :rng)) =
        @test_throws "`go!` gives the stream `$old` a second name, `$new`, and the method draws from " build("", body, outputs)
    two = "a = stream_at(n)\nb = random_stream(n)\n"
    # A swap: each stream has one name after it.
    right("mate = (; key=4, counter=0)\nrng, mate = mate, rng\nx = randn(rng)\nout = randn(mate)")
    right("mate = copy(rng)\nx = randn(rng)\nrng, mate = mate, rng\nout = randn(rng) + 10 * randn(mate)")
    right("$(two)a, b = b, a\nx = randn(a)\nout = randn(b)")
    right("$(two)x = randn(a)\na, b = b, a\nout = randn(b) + 10 * randn(a)")
    right("$(two)for i in 1:n\na, b = b, a\nx += randn(a)\nend\nout = randn(b)")
    right("$(two)if c\na, b = b, a\nend\nx = randn(a)\nout = randn(b)")
    right("t = (; from=rng, s=1.0)\nmate = random_stream(n)\nt.from, mate = mate, t.from\nx = randn(t.from)", (:x, :out))
    # The same in three lines. The third name has a stream that the method does not draw from under it.
    right("$(two)t = a\na = b\nb = t\nx = randn(a)\nout = 1.0 * b.key", (:x, :out))
    # The name gets another stream.
    right("t = rng\nt = (; key=4, counter=0)\nx = randn(t)\nout = randn(rng)")
    right("t = rng\nt = (; key=4, counter=0)\nx = randn(t)")
    right("t = (; from=rng, s=1.0)\nt.from = (; key=4, counter=0)\nx = randn(t.from)")
    right("t = (; from=rng, s=1.0)\nt = (; from=random_stream(n), s=2.0)\nx = randn(t.from)")
    right("other = rng\nmate = random_stream(n)\nother, mate = mate, other\nx = randn(other)")
    # One of the two streams has a second name still, or again.
    refused("a", "b", "$(two)t = a\na, b = b, a\nx = randn(b)\nout = randn(t)")
    refused("a", "b", "a = rng\nb = random_stream(n)\na, b = b, a\nx = randn(b)")
    refused("b", "a", "$(two)for i in 1:n\nx += randn(a)\nout += randn(b)\na = b\nend")
    refused("made", "other", "made = stream_at(n)\nother = random_stream(n)\nif c\nother = made\nend\nx = randn(other)\nout = randn(made)")
    # The draw came first.
    refused("rng", "other", "other = rng\nx = randn(other)\nother = random_stream(n)\nout = randn(other)")
end

# `made.counter` is a number. Read before the first draw it is Julia's under each name of the stream, and after it the draw is
# missing there. A round of a loop reads after the draws of the one before.
@testset "the counter of a stream is a number" begin
    right(body) = @test gives_julias_values("made = stream_at(n)\n$body\nout = 1.0 * at", (:x, :out))
    right("at = made.counter\nx = randn(made)")
    right("x = randn(made)\nat = made.counter")
    right("t = (; inner=made, k=1.0)\nx = randn(t.inner)\nat = t.inner.counter")
    right("t = (; inner=made, k=1.0)\nat = made.counter\nx = randn(t.inner)")
    right("other = made\nat = made.counter\nx = randn(other)")
    right("other = made\nat = 0\nfor i in 1:3\nat += made.counter\nend\nx = randn(other)")
    refused(body) = @test_throws "`go!` gives the stream `made` a second name, `other`, and the method draws from `other` " *
        "and uses `made` as well" build("", "made = stream_at(n)\nother = made\n$body\nout = 1.0 * at", (:x, :out))
    refused("x = randn(other)\nat = made.counter")
    refused("x = randn(other)\nat = 2 * made.counter")
    refused("at = 0\nx = 0.0\nfor i in 1:3\nat += made.counter\nx += randn(other)\nend")
    # The loop would not end: the draws never reach the counter that its condition reads.
    refused("at = 0\nx = 0.0\nwhile made.counter < 6\nx += randn(other)\nend")
    # One branch does not read after the other.
    right("other = made\nat = 0\nif c\nx = randn(other)\nelse\nat = made.counter\nend")
    right("other = made\nat = 0\nif c\nat = made.counter\nelse\nx = randn(other)\nend")
    refused("at = 0\nx = 0.0\nfor i in 1:3\nif c\nx += randn(other)\nelse\nat += made.counter\nend\nend")
end
# The same where an update reads it, and where an equation of the state does.
@testset "an update or an equation reads the counter of a stream" begin
    at_of = "at_of!(s) = begin\nout = 1.0 * s.counter\nend"
    @test gives_julias_values("made = stream_at(n)\nother = made\nat_of!(made)\nx = randn(other)", (:x, :out); updates=at_of)
    @test_throws "`go!` gives the stream `made` a second name, `other`, and the method draws from `other` and uses `made` as well" build(
        at_of, "made = stream_at(n)\nother = made\nx = randn(other)\nat_of!(made)", (:x, :out))
    # A line reads the counter, and then a step in it draws.
    stir = "stir!() = begin\nx = randn(rng)\nreturn 2.0\nend"
    for (use, body) in (("", "t = rng\nout = t.counter + stir!()"), ("", "t = (; from=rng, s=1.0)\nout = t.from.counter + stir!()"),
            ("use!(p) = begin\nout = p.counter + stir!()\nend\n", "use!(rng)"),
            ("use!(; p=rng) = begin\nout = p.counter + stir!()\nend\n", "use!()"))
        @test gives_julias_values(body, (:x, :out, :rng); updates=use * stir)
    end
    for line in ("out = stir!() + t.counter", "out = t.counter + stir!() + t.counter", "for i in 1:n\nout += t.counter + stir!()\nend")
        @test_throws "`go!` gives the stream `rng` a second name, `t`, and the method draws from `rng` and uses `t` as well" build(
            stir, "t = rng\n$line", (:x, :out, :rng))
    end
    # The same with more than the counter in the expression, and where the build holds the stream by its fields.
    number(body, outputs=(:x, :out, :rng)) = @test gives_julias_values(body, outputs)
    number("t = rng\nout = 2.0 * t.counter\nx = randn(rng)")
    number("t = rng\nout = 2.0 * t.counter + randn(rng)")
    number("other = rng\nout = 2.0 * rng.counter\nx = randn(other)", (:x, :out))
    number("t = (; from=rng, s=1.0)\nout = 2.0 * t.from.counter\nx = randn(rng)")
    for line in ("x = randn(rng)\nout = 2.0 * t.counter", "out = randn(rng) + 2.0 * t.counter",
            "for i in 1:n\nout += 2.0 * t.counter + randn(rng)\nend", "x = randn(rng)\nout = random_normal(t.key, t.counter)")
        @test_throws "`go!` gives the stream `rng` a second name, `t`, and the method draws from `rng` and uses `t` as well" build(
            "", "t = rng\n$line", (:x, :out, :rng))
    end
    # A line that hands on the value of the equation is asked in its place. Any other read of it is taken for a use of the
    # stream, also before the draw, where Julia gives the same number.
    seen = "seen = 2.0 * rng.counter"
    @test gives_julias_values("other = rng\nout = seen\nx = randn(other)", (:x, :out); updates=seen)
    for body in ("x = randn(other)\nout = seen", "x = randn(other)\nout = 3.0 * seen", "out = 3.0 * seen\nx = randn(other)")
        @test_throws "`go!` gives the stream `rng` a second name, `other`, and the method draws from `other` and uses `rng` " *
            "as well" build(seen, "other = rng\n$body", (:x, :out))
    end
end

# `r = s` in an update, where the call itself makes what it gives for `r`: the two are one value until the call ends. Where the
# caller has a name for that value, the line is refused ("a line gives an argument another value").
@testset "an argument that the update assigns" begin
    @test gives_julias_values("made = (; p=w, b=1.0)\nset!(copy(z), made)\nz.b = 7.0\nout = made.b", (:out,);
        updates="set!(r, s) = begin\nr = s\nend")
    refused(line, said) = @test_throws "`act!` gives the $said" build("act!(r, s) = begin\nr = s\n$line\nend",
        "made = $(occursin("randn", line) ? "stream_at(n)" : "(; p=w, b=1.0)")\n" *
        "act!(copy($(occursin("randn", line) ? "rng" : "z")), made)", (:x, :out))
    refused("s.b = 5.0\nout = r.b", "named tuple `s` a second name, `r`, writes `s.b` and reads `r.b` after that")
    refused("x = randn(s)\nout = randn(r)", "stream `s` a second name, `r`, and the method draws from ")
    refused("x = randn(s)\nout = 1.0 * r.counter", "stream `s` a second name, `r`, and the method draws from ")
end

# Lines that give a second name in another form than `z2 = y`.
@testset "a line that gives a second name beside another value, by a choice, or through an equation" begin
    refused(said, body; updates="") = @test_throws said build(updates, body, (:out,))
    shows(t, value, read) = "gives `$t` the value `$value`, which in Julia shows an array and is no copy of it. The method " *
        "writes into `$read` and reads "
    refused(shows("t", "w", "w") * "`t`", "t, s = w, 1.0\nw[1] = 9.0\nout = sum(t)")
    refused(shows("t", "w", "w") * "`t`", "s, t = 2 * x, w\nw[1] = 9.0\nout = sum(t)")
    refused(second("array", "w", "t", "into `w`", "t"), "t, y[1] = w, x\nw[1] = 9.0\nout = sum(t)")
    refused(second("array", "w", "t", "into `w`", "t"), "y[1], t = x, w\nw[1] = 9.0\nout = sum(t)")
    refused(second("array", "w", "t", "into `t`", "w"), "t, y[1] = w, x\nt[1] = 9.0\nout = sum(w)")
    refused("writes into `w`, which is that array too, and reads `t` after that",
        "other = w\nt, y[1] = other, x\nw[1] = 9.0\nout = sum(t)")
    refused("writes into `w` and reads `t` after that", "s, t = y[1], w\nw[1] = 9.0\nout = sum(t)")
    # The line writes a field of the named tuple to which it gives the second name. Julia assigns from the left.
    @testset "$line" for line in ("t, z.b = z, x", "z.b, t = x, z")
        refused(second("named tuple", "z", "t", "`z.b`", "t.b"), "$line\nout = t.b")
        @test gives_julias_values("$line\nout = sum(t.p) + z.b", (:out,))
    end
    @test gives_julias_values("t, z.b = copy(z), x\nout = t.b", (:out,))
    @test gives_julias_values("t, z.p = z.p, w\nout = sum(t)", (:out,))
    # A tuple for a tuple.
    refused("writes into `w` and reads `t` after that", "(t, s), x = (w, x), 2.0\nw[1] = 9.0\nout = sum(t)")
    @test gives_julias_values("(t, s), x = (copy(w), x), 2.0\nw[1] = 9.0\nout = sum(t) + s", (:out, :x))
    @test gives_julias_values("(w, y), x = (y, w), 2.0\nout = sum(w)", (:out, :w, :y))
    # A step on the right of `.=` changes nothing: the line writes into the array.
    twice = "twice!() = begin\nreturn 2 .* w\nend"
    @testset "$line" for line in ("y .= twice!()", "y .+= twice!()", "y .= 2 .* twice!()", "y .= c ? twice!() : w")
        refused(second("array", "y", "z2", "into `y`", "z2"), "z2 = y\n$line\nout = sum(z2)"; updates=twice)
    end
    chosen = "gives `t` the value `c ? z : t`, which in Julia can be the named tuple `z` itself and is no copy of it. The method "
    refused(chosen * "writes `t.b` and reads `z.b` after that", "t = copy(z)\nt = c ? z : t\nt.b = 5.0\nout = z.b")
    refused(chosen * "writes into `z.p` and reads `t.p` after that", "t = copy(z)\nt = c ? z : t\nz.p[1] = 5.0\nout = sum(t.p)")
    refused("gives `t` the value `z`, which in Julia can be the named tuple `z` itself", "t, s = z, 1.0\nt.b = 5.0\nout = z.b")
    @test gives_julias_values("t = copy(z)\nif c\nt = copy(z)\nend\nz.p[1] = 5.0\nout = sum(t.p)", (:out,))
    # Julia writes into the chosen array. Check both arrays, whichever one the condition selects.
    for c in (true, false)
        @test gives_julias_values("copy!(c ? w : y, 2 .* w)\nout = sum(w)", (:out, :w, :y); inputs=(; INPUTS..., c))
    end
    @test gives_julias_values("if c\ncopy!(w, 2 .* w)\nelse\ncopy!(y, 2 .* w)\nend\nout = sum(w)", (:out,))
    # A tuple holds the array in any of its places, and a copy of the tuple would hold it too.
    @testset "$pair" for pair in ("(y, w)", "(w, 2.0)", "(2.0, w)", "(2.0, w')")
        refused(shows("t", pair, "w") * "`t`", "t = $pair\nw[1] = 9.0\nout = sum(sum, t)")
        refused("put a copy into it, `copy(w)`", "t = $pair\nw[1] = 9.0\nout = sum(sum, t)")
    end
    @test gives_julias_values("t = (2.0, copy(w))\nw[1] = 9.0\nout = sum(sum, t)", (:out,))
    # The words have the author's text for the value of a field, and not the name that the build gives it.
    @testset "a field with $value" for value in ("w'", "vec(w)", "c ? w : y")
        refused("gives the array `$value` a second name, `r.a`, writes into `w`, which is that array too, and reads `r.a` after that",
            "r = (; a=$value)\nw[1] = 9.0\nout = sum(r.a)")
        refused("Take a copy where `r.a` gets its value, `copy($value)`", "r = (; a=$value)\nw[1] = 9.0\nout = sum(r.a)")
        # The build knows no shape for a choice that starts a name, with `copy` or without.
        occursin('?', value) || @test gives_julias_values("r = (; a=copy($value))\nw[1] = 9.0\nout = sum(r.a)", (:out,))
    end
    refused("Put a copy into it, `copy(w)`", "r = (; a=(2.0, w))\nw[1] = 9.0\nout = sum(sum, r.a)")
    # An equation of the state is computed again after the write. A name that took its value before is not.
    refused("gives the array `ew` a second name, `t`, writes into `w`, which is that array too, and reads `t` after that",
        "t = ew\nw[1] = 9.0\nout = sum(t)"; updates="ew = w")
    refused("the equation `ew = w` gives `ew` in Julia an array that `w` holds too, and no copy of it. The method writes into " *
        "`ew` and reads `w` after that", "ew[1] = 9.0\nout = sum(w)"; updates="ew = w")
    @test gives_julias_values("t = ew\nw[1] = 9.0\nout = sum(t)", (:out,); updates="ew = 2 .* w")
end

# In Julia the value of a `let` or of a block is that of its last line, and so `t = let v = w; v end` gives `w` a second name.
@testset "a second name that a `let` or a block gives" begin
    refused(said, body) = @test_throws said build("", body, (:out,))
    after = "w[1] = 9.0\nout = sum(t)"
    refused("gives `t` the value `let v = w; v end`, which in Julia shows an array and is no copy of it. The method writes into " *
        "`w` and reads `t` after that", "t = let v = w; v end\n$after")
    refused("take a copy, `t = copy(let v = w; v end)`", "t = let v = w; v end\n$after")
    @testset "$value" for value in ("let; local v = w; v end", "let v = w, u = v; u end", "let v = w; vec(v) end",
            "let v = w; let u = v; u end end", "let w = w; w end", "let g(e) = vec(e); g(w) end", "(x; w)",
            # The inner `w` ends with its `let`.
            "let s = (let w = 2 .* y; sum(w) end); s; w end")
        refused("writes into `w` and reads `t` after that", "t = $value\n$after")
    end
    @testset "a value of its own: $value" for value in ("let v = w; 2 .* v end", "let v = copy(w); v end", "let v = w; copy(v) end",
            "let w = 2 .* w; w end", "let v = w; sum(v) .* y end", "let s = (let w = 2 .* y; sum(w) end); s .* w end")
        @test gives_julias_values("t = $value\n$after", (:out,))
    end
    refused("which in Julia can be the named tuple `z` itself and is no copy of it. The method writes `t.b` and reads `z.b` " *
        "after that", "t = copy(z)\nt = let r = z; r end\nt.b = 5.0\nout = z.b")
    # `other` has the fields of a stream from its first line, and the build knows none for the value of the `let`.
    @test_throws "gives one value to `other`, which holds a named tuple with the fields (:key, :counter)" build("",
        "other = copy(rng)\nother = let r = rng; r end\nx = randn(other)\nout = randn(rng)", (:x, :out))
    # Without that line the build may know no fields at all, and then it refuses the text in other words.
    julias_or_refused(body, outputs) = try
        gives_julias_values(body, outputs)
    catch refusal
        refusal isa ArgumentError || rethrow()
        true
    end
    @testset "Julia's value or a refusal: $body" for (body, outputs) in (
            ("other = let r = rng; r end\nx = randn(other)\nout = randn(rng)", (:x, :out)),
            ("other = let r = rng; r end\nx = randn(rng)\nout = randn(other)", (:x, :out)),
            ("other = let r = rng; r end\nx = randn(other)", (:x, :rng)),
            ("t = let r = rng; (; inner=r) end\nx = randn(t.inner)\nout = randn(rng)", (:x, :out)),
            ("t = let r = z; r end\nt.b = 5.0\nout = z.b", (:out,)), ("t = let r = z; r end\nz.b = 5.0\nout = t.b", (:out,)),
            ("t = let r = z; r end\nz.p[1] = 5.0\nout = sum(t.p)", (:out,)),
            ("t = let r = z; r.p end\nz.p[1] = 5.0\nout = sum(t)", (:out,)))
        @test julias_or_refused(body, outputs)
    end
end

# A named tuple that a choice or a `let` makes holds the arrays and the streams that its text names.
@testset "a second name in a field of a named tuple that an expression makes" begin
    right(body, outputs=(:x, :out); kw...) = @test gives_julias_values(body, outputs; kw...)
    refused(said, body, outputs=(:x, :out); updates="", kw...) = @test_throws said build(updates, body, outputs; kw...)
    choice, after = "t = c ? (; p=w, s=1.0) : (; p=y, s=2.0)", "w[1] = 9.0\nout = sum(t.p)"
    refused("gives `t.p` the value `c ? w : y`, which in Julia shows an array and is no copy of it. The method writes into `w` " *
        "and reads `t.p` after that", "$choice\n$after")
    refused("Make `t.p` after the write, or put a copy into it, `copy(w)`", "$choice\n$after")
    @testset "$line" for line in (choice, "t = let v = w; (; p=v, s=1.0) end", "t = let r = (; p=w, s=1.0); r end",
            "t, x = c ? ((; p=w, s=1.0), 1.0) : ((; p=y, s=1.0), 2.0)", "t = c ? (; p=w, s=1.0) : (; p=copy(y), s=2.0)")
        refused("writes into `w` and reads `t.p` after that", "$line\n$after")
        refused("writes into `t.p` and reads `w` after that", "$line\nt.p[1] = 9.0\nout = sum(w)")
        right("$line\nout = sum(t.p) + sum(w)")
        # The name, and the field, have another value before the write.
        right("$line\nt.p = copy(w)\n$after")
        right("$line\nw[1] = 9.0\nt.p = 2 .* w\nout = sum(t.p)")
    end
    right("$choice\nw[1] = 9.0\nout = t.s")
    refused("gives `t.p` the value `let r = (; p = z.p, s = 1.0); r.p end`", "t = let r = (; p=z.p, s=1.0); r end\nz.p[1] = 9.0\nout = sum(t.p)")
    refused("reads `t.q.p` after that", "t = c ? (; q=(; p=w), s=1.0) : (; q=(; p=y), s=2.0)\nw[1] = 9.0\nout = sum(t.q.p)")
    # The build knows the fields of these by an example alone. In the last three `p` can be that of the state's `z`.
    hints = (; t=(; p=[0.0, 0.0], b=0.0))
    @testset "$line" for line in ("t = first(((; p=w, b=1.0), (; p=y, b=2.0)))", "t = c ? (; z..., p=w) : (; z..., p=y)")
        refused("writes into `w` and reads `t.p` after that", "$line\n$after"; hints)
        right("$line\nt.p = copy(w)\n$after"; hints)
    end
    @testset "$line" for line in ("t = c ? (; z...) : (; p=y, b=1.0)", "t = c ? merge(z, (; b=1.0)) : (; p=y, b=1.0)",
            "t = let r = z; (; p=r.p, b=1.0) end")
        refused("writes into `z.p` and reads `t.p` after that", "$line\nz.p[1] = 9.0\nout = sum(t.p)"; hints)
        right("$line\nt.p[1] = 9.0\nout = sum(t.p)"; hints)
    end
    right("t = c ? (; p=w, b=1.0, (; p=2 .* w)...) : (; p=y, b=1.0)\n$after"; hints)
    @testset "a value of its own: $line" for line in ("t = c ? (; p=copy(w), s=1.0) : (; p=copy(y), s=2.0)",
            "t = let v = w; (; p=2 .* v, s=1.0) end", "t = c ? (; p=copy(w), q=w) : (; p=y, q=w)",
            "t, x = c ? ((; p=copy(w), s=1.0), sum(w)) : ((; p=copy(y), s=1.0), 2.0)")
        right("$line\n$after")
    end
    # A stream, which the draw moves on.
    @testset "$line" for line in ("t = c ? (; from=made, s=1.0) : (; from=stream_at(1), s=2.0)", "t = let r = made; (; from=r, s=1.0) end")
        refused("gives the stream `made` a second name, `t.from`, and the method draws from `t.from` and uses `made` as well",
            "made = stream_at(n)\n$line\nx = randn(t.from)\nout = randn(made)")
        right("made = stream_at(n)\n$line\nx = randn(t.from)\nout = randn(t.from)")
    end
    refused("gives the stream `rng` a second name, `other`", "other = let r = rng; r end\nx = randn(other)", (:x, :rng))
    # An equation of the state makes it. It gives the value again after a write into `w`.
    ez = "ez = c ? (; p=w, b=n) : (; p=y, b=n)"
    refused("an equation gives `ez.p` the value `c ? w : y`, in Julia an array that `w` holds too, and no copy of it. The method " *
        "writes into `ez.p` and reads `w` after that", "ez.p[1] = 9.0\nout = sum(w)"; updates=ez)
    refused("put a copy into it, `copy(w)`", "ez.p[1] = 9.0\nout = sum(w)"; updates=ez)
    right("w[1] = 9.0\nout = sum(ez.p)"; updates=ez)
    right("ez = (; p=copy(w), b=n)\nez.p[1] = 9.0\nout = sum(w)"; updates=ez)
end

# How the text of such a line is followed, also where no build comes to it.
@testset "the value of a `let` in the names around it" begin
    followed(x) = ReactiveKernelMethods._with_lines_followed(x, @__MODULE__)
    @test followed(:(let v = w; v end)) == :w
    @test followed(:(let s = (let w = 2y; sum(w) end); s; w end)) == :w
    @test followed(:(let v = w; let u = v, v = 2y; u end end)) == :w
    @test followed(:(f(let v = w; v end, v))) == :(f(w, v))
    # The inner `let` gives the outer `v` another value.
    inner = followed(:(let v = 2y; let u = 1; v = w; end; v end))
    @test Meta.isexpr(inner, :kr_of) && :w in inner.args
    # Nothing else is changed.
    @testset "$x" for x in (:(c ? v : w), :([e for e in w]), :((; a=w, b=2)), :(map(e -> 2e, w)))
        @test followed(x) == x
    end
end

@testset "a line that makes a value of its own from one with a name" begin
    right(body; updates="") = @test gives_julias_values(body, (:out,); updates)
    @testset "$made" for made in ("[y[i] for i in 1:2]", "[y...]", "copy([y...])")
        right("w = $made\ny[1] = 9.0\nout = sum(w)")
    end
    right("t = z\nz = (; z..., p=copy(z.p))\nz.p[1] = 9.0\nout = sum(t.p)")
    right("r = (; a=w, b=y)\nr = copy(r)\nw[1] = 9.0\nout = sum(r.a)")
    # The field of `z` gets another array, and `t` is `z`.
    @test_throws second("named tuple", "z", "t", "`z.p`", "t.p") build("", "t = z\nz.p = copy(z.p)\nz.p[1] = 9.0\nout = sum(t.p)", (:out,))
    # `.=` copies the entries of what the step returns, and `=` gives the array a second name.
    whole = "whole!() = begin\nreturn w\nend"
    right("y .= whole!()\nw[1] = 9.0\nout = sum(y)"; updates=whole)
    @test_throws second("array", "w", "y", "into `w`", "y") build(whole, "y = whole!()\nw[1] = 9.0\nout = sum(y)", (:out,))
    right("t, s = copy(w), 1.0\nw[1] = 9.0\nout = sum(t)")
    right("t, y[1] = copy(w), x\nw[1] = 9.0\nout = sum(t)")
    # Two lines that read `w` and give `t` a value: the second one shows nothing.
    @testset "$view" for view in ("w'", "vec(w)")
        right("t = $view\nx = sum(t)\nt = 2 .* $view\nw .= 5.0 .* w\nout = x + sum(t)")
    end
end

# The text of `act!(s; r=z)` does not say that the call `act!(z)` gives `s` the value that the default names. The call does.
# Up to 0.1.98 `r` kept the value from before the write there, without an error.
@testset "an argument whose default names what the call gives for another one" begin
    act(head, lines) = "act!($head) = begin\n$lines\nend"
    refused(head, lines, call; updates="") = @test_throws "`act!` gives the named tuple " build(
        "$updates\n" * act(head, lines), call, (:out,))
    refused("s; r=s", "s.b = 9.0\nout = r.b", "act!(z)")
    refused("s; r=z", "z.b = 9.0\nout = r.b", "act!(1.0)")
    refused("s; r=z", "s.b = 9.0\nout = r.b", "act!(z)")
    refused("s, r=z", "s.b = 9.0\nout = r.b", "act!(z)")
    refused("s; r=z", "set!(s)\nout = r.b", "act!(z)"; updates="set!(t) = begin\nt.b = 9.0\nend")
    refused("s; r=rng", "s.counter = 5\nout = 1.0 * r.counter", "act!(rng)")
    right(head, lines, call, outputs=(:out, :z)) = @test gives_julias_values(call, outputs; updates=act(head, lines))
    # A write under the argument itself is one to the value that its default names.
    right("s; r=z", "r.b = 9.0\nout = s.b", "act!(z)")
    # An array that a default names is the caller's array itself. One that a line has replaced stays with the argument.
    right("s; r=z.p", "s.p[1] = 9.0\nout = sum(r)", "act!(z)")
    right("s; r=z.p", "s.p = 2 .* s.p\nout = sum(r)", "act!(z)")
    right("s; r=w", "s[1] = 9.0\nout = sum(r) + sum(s)", "act!(w)", (:out, :w))
    right("s; r=z", "out = r.b\ns.b = 9.0", "act!(z)")
    right("s; r=z", "out = r.b + s.b", "act!(z)")
    # The call gives a value of its own.
    right("s; r=z", "s.b = 9.0\nout = r.b", "q = copy(z)\nact!(q)")
    # A field that is a number gives no second name.
    right("s; r=z.b", "s.b = 9.0\nout = r", "act!(z)")
    right("s; r=rng", "x = randn(s)\nout = randn(r)", "act!(rng)", (:x, :out, :rng))
    # The counter is a number until the draw.
    right("s; r=rng", "out = 1.0 * r.counter\nx = randn(s)", "act!(rng)", (:x, :out, :rng))
    right("s; r=rng", "out = r.counter + randn(s)", "act!(rng)", (:out, :rng))
    @test_throws "`act!` gives the stream `rng` a second name, `r`, and the method draws from `rng` and uses `r` as well" build(
        act("s; r=rng", "x = randn(s)\nout = 1.0 * r.counter"), "act!(rng)", (:x, :out))
    right("s; r=w", "s[1] = 9.0\nout = sum(r) + sum(s)", "act!(copy(w))", (:out, :w))
end

# `f(copy(y), poke!())` computes its first argument before the step. The build holds that value, and no line of the text has a
# name for it.
@testset "a value that a call reads before a later step of its line" begin
    steps = "keep(p, c) = p\nsame(p) = p\ntotal(p, c) = sum(p) + c\nfield(p, c) = p.b + c\n" *
        "poke!() = begin\nw[1] = 7.0\nreturn 1.0\nend\nnudge!(q) = begin\nq.b = 9.0\nreturn 1.0\nend"
    right(body) = @test gives_julias_values(body, (:out,); updates=steps)
    right("out = field(copy(same(z)), nudge!(z))")
    right("out = field(copy(z), nudge!(z))")
    right("out = total(copy(w), poke!())")
    right("out = total(copy(same(w)), poke!())")
    right("t = copy(same(z))\nz.b = 5.0\nout = t.b")
    @test gives_julias_values("t = (; r=copy(rng), d=randn(rng))\nx = randn(t.r)\nout = randn(rng)", (:x, :out))
    # The step did not write into `y`, so `t` is `y` in Julia, as without the step.
    refused(body) = @test_throws "a second name, `t`, writes into `y` and reads `t` after that" build(steps, body, (:out,))
    refused("t = keep(y, poke!())\ny[1] = 9.0\nout = sum(t)")
    refused("t = keep(same(y), poke!())\ny[1] = 9.0\nout = sum(t)")
    # What `first` gives can be `w` itself. An older question asks that, in words that name the step.
    @test_throws "`first((w, y))` is computed before the later step `poke!(...)` of the same statement, which can write into " *
        "`w`" build(steps, "out = total(first((w, y)), poke!())", (:out,))
end

# What a function of `bindings` returns, the build knows at its end alone.
@testset "a second name for a value whose type the build learns at its end" begin
    bindings = (; list_of=u -> [u, 2 * u], pair_of=u -> (; mu=2 * u, n=u), number_of=u -> 3 * u)
    refused(what, by, uses, body) = @test_throws "`go!` gives the $what `v` a second name, `other`, $uses. In Julia both " *
        "names are one $what." build("", "v = $by(x + 2.0)\nother = v\n$body", (:out,); bindings)
    refused("array", "list_of", "writes into `other` and reads `v` after that", "other .= w\nout = sum(v)")
    refused("named tuple", "pair_of", "writes `other.mu` and reads `v.mu` after that", "other.mu = 5.0\nout = v.mu")
    right(body) = @test gives_julias_values(body, (:out,); bindings)
    right("v = list_of(x + 2.0)\nother = copy(v)\nother .= w\nout = sum(v) + 10.0 * sum(other)")
    right("v = list_of(x + 2.0)\nother = v\nother .= w\nout = sum(other)")
    right("v = number_of(x + 2.0)\nother = v\nother += 1.0\nout = v + 10.0 * other")
end

# `r.in = ...` puts another named tuple where `z` stood, and `z` stays as it is. A second name for `r` has the new one too.
@testset "a field that holds a named tuple gets another one" begin
    right(body) = @test gives_julias_values("r = (; in=z, k=1.0)\n$body", (:out,))
    right("r.in = (; p=w, b=4.0)\nout = z.b + 10.0 * r.in.b")
    right("r.in = (; p=2 .* w, b=4.0)\nout = sum(z.p) + 10.0 * sum(r.in.p)")
    right("r.in = (; r.in..., b=4.0)\nout = z.b + 10.0 * r.in.b")
    right("made = (; p=w, b=4.0)\nr.in = made\nout = z.b + 10.0 * r.in.b")
    right("r.in = copy(z)\nr.in.b = 5.0\nout = z.b")
    @test gives_julias_values("r = (; in=z, k=1.0)\nr.in = like_z(x + 2.0)\nr.in.b = 5.0\nout = z.b + sum(z.p)", (:out,);
        bindings=(; like_z=u -> (; p=[u, u], b=u)))
    @test gives_julias_values("r = (; in=z, k=1.0)\nr.in = made(x + 2.0)\nout = z.b + 10.0 * r.in.b", (:out,);
        updates="made(u) = begin\nreturn (; p=w, b=u)\nend")
    right("s = (; at=r.in)\nr.in = (; p=w, b=4.0)\nout = s.at.b + 10.0 * r.in.b")
    right("s = (; at=r)\ns.at.in = (; p=w, b=4.0)\nout = z.b")
    right("s = r\ns.in = (; s.in..., b=4.0)\nout = sum(r.in.p)")
    refused(old, new, body) = @test_throws "`go!` gives the named tuple `$old` a second name, `$new`, " build("",
        "r = (; in=z, k=1.0)\n$body", (:out,))
    refused("r", "s", "s = r\ns.in = (; p=w, b=4.0)\nout = r.in.b")
    refused("r", "s", "s = r\ns.in = (; p=2 .* w, b=4.0)\nout = sum(r.in.p)")
    refused("r", "s.at", "s = (; at=r)\ns.at.in = (; p=w, b=4.0)\nout = r.in.b")
    refused("made", "r.in", "made = (; p=w, b=4.0)\nr.in = made\nmade.b = 5.0\nout = r.in.b")
    # The field `p` of the new one still holds the array of `z`.
    refused("z", "r.in", "r.in = (; r.in..., b=4.0)\nr.in.p[1] = 9.0\nout = sum(z.p)")
end

# `ends.b` is `n` in every line, since an equation makes `ends`. A second name for it has fields of its own, and an array in
# it is the array that the equation names.
@testset "a second name for a named tuple that an equation makes" begin
    ends = "ends = (; p=y, b=n)\nboth = (; b=n, in=ends)"
    given(body, expected, outputs=(:out,)) = @test gives(expected, ends, body, outputs)
    given("mine = ends\nmine.b = 5\nout = ends.b + 10.0 * mine.b", (53.0,))
    given("mine = both\nmine.b = 5\nout = mine.in.b + 10.0 * mine.b", (53.0,))
    given("mine = ends\nmine.b = 5\nout = 1.0 * n", (3.0, 3), (:out, :n))
    given("mine = ends\nout = sum(mine.p)\ny[1] = 9.0", (3.0,))
    given("mine = copy(ends)\nmine.p[1] = 9.0\nout = sum(ends.p)", (3.0,))
    @test_throws "gives the named tuple `ends` a second name, `mine`, writes into `mine.p` and reads " build(ends,
        "mine = ends\nmine.p[1] = 9.0\nout = sum(ends.p)", (:out,))
end

# An equation gives its name the value that another name has, as `ew = w`, until a line gives it one.
@testset "a name with an equation" begin
    right(updates, body, outputs=(:out,)) = @test gives_julias_values(body, outputs; updates)
    refused(text, updates, body, outputs=(:out,)) = @test_throws text build(updates, body, outputs)
    shows(new, old) = "the equation `$new = $old` gives `$new` in Julia an array that `$(old[1:1])` holds too"
    refused(shows("ew", "w"), "ew = w", "ew[1] = 9.0\nout = sum(w)")
    refused(shows("ew", "w'"), "ew = w'", "ew[1] = 9.0\nout = sum(w)")
    refused("take a copy in the equation, `ew = copy(w)`", "ew = w", "ew[1] = 9.0", (:w,))
    right("ew = copy(w)", "ew[1] = 9.0\nout = sum(w)")
    refused("writes into `w`", "ew = w", "t = w\nw[1] = 9.0\nout = sum(t) + ew[1]")
    @testset "that a line gives $value" for value in ("2 .* w", "copy(w)", "copy(y)", "copy(ew)")
        right("ew = w", "ew = $value\new[1] = 9.0\nout = sum(w)", (:out, :w))
        right("ew = w", "if c\new = $value\new[1] = 9.0\nend\nout = sum(w)", (:out, :w))
    end
    # The other way through the text has the array of `w`.
    refused(shows("ew", "w"), "ew = w", "if c\new = copy(y)\nend\new[1] = 9.0\nout = sum(w)")
    @testset "that is written in a branch or a loop, and read" begin
        right("ew = w", "if c\new[1] = 9.0\nend\nout = sum(ew)")
        right("ew = w'", "for i in 1:n\new .= ew .+ 1.0\nend\nout = sum(ew)")
        right("ew = w", "i = 0\nwhile i < n\ni = i + 1\new[1] += 1.0\nend\nout = sum(ew)")
        refused(shows("ew", "w"), "ew = w", "if c\new[1] = 9.0\nend\nout = sum(w)")
        # After a write into `w` the equation gives the value again, and `w` has not seen the other write.
        refused(shows("ew", "w"), "ew = w", "if c\new[1] = 9.0\nend\nw[2] = 7.0\nout = sum(ew)")
        refused(shows("ew", "w"), "ew = w", "ew[1] = 9.0\nw[2] = 7.0\nout = sum(ew)")
        # A write under another name of `w` reaches the equation too.
        refused(second("array", "w", "t", "into `t`", "w"), "ew = 2 .* w",
            "if c\new[1] = 9.0\nend\nt = w\nt[1] = 7.0\nout = sum(ew)")
    end
    @testset "that gives a named tuple" begin
        both = "the equation `ez = z` gives `ez` in Julia the named tuple that `z` holds too"
        refused(both, "ez = z", "ez.b = 5.0\nout = z.b")
        refused(both, "ez = z", "ez.p[1] = 5.0", (:z,))
        refused(both, "ez = z", "t = z\nez.b = 5.0\nout = t.b")
        refused("gives the named tuple `ez` a second name, `t`, ", "ez = z", "t = ez\nz.p[1] = 5.0\nout = sum(t.p)")
        right("ez = z", "ez.b = 5.0\nout = ez.b")
        right("ez = z", "z.b = 5.0\nout = ez.b")
        right("ez = z", "z.p[1] = 5.0\nout = sum(ez.p)")
    end
    # Each name is asked once, and not once for each way to it.
    @testset "that others lead to in many ways" begin
        names = ["e$i" for i in 1:24]
        equations = join(["e1 = first((w, w))"; ["$b = first(($a, $a))" for (a, b) in zip(names, names[2:end])]], "\n")
        given = join(("$a = 2 .* w" for a in names), "\n")
        @test (@elapsed gives(plain(equations, "$given\nt = e24\nout = sum(t)", (:out,)), equations,
            "$given\nt = e24\nout = sum(t)", (:out,))) < 300
    end
end

@testset "a value that stays, or is copied onto its own name" begin
    refused(new, body; old="w") = @test_throws "`go!` gives the array `$old` a second name, `$new`, " build("", body, (:out,))
    right(body) = @test gives_julias_values(body, (:out,))
    # The line reads the value that has missed the write.
    refused("t", "t = w\nt[1] = 9.0\nw = copy(w)\nout = sum(w)")
    refused("t", "t = z.p\nt[1] = 9.0\nz.p = copy(z.p)\nout = sum(z.p)"; old="z.p")
    refused("t", "t = z.p\nt[1] = 9.0\nz = copy(z)\nout = sum(z.p)"; old="z.p")
    refused("t", "t = w\nw = w\nt[1] = 9.0\nout = sum(w)")
    refused("t", "t = z.p\nz.p = z.p\nt[1] = 9.0\nout = sum(z.p)"; old="z.p")
    @test_throws "gives the named tuple `z` a second name, `t`, " build("", "t = z\nz = z\nt.b = 9.0\nout = z.b", (:out,))
    right("t = w\nw = copy(w)\nt[1] = 9.0\nout = sum(w)")
    right("t = z.p\nz.p = copy(z.p)\nz.p[1] = 9.0\nout = sum(t)")
    right("t = z\nz.b = z.b\nout = t.b")
    right("t = z\nz = z\nout = t.b + z.b")
    # Another named tuple, with the arrays of the old one.
    right("t = z\nz = (; z...)\nt.b = 9.0\nout = z.b")
    refused("t", "t = z.p\nz = (; z..., b=1.0)\nz.p[1] = 9.0\nout = sum(t)"; old="z.p")
end

# The names on the left stand for other named tuples after the line. That is no write into the old ones.
@testset "named tuples that change their names in one line" begin
    q, s = "q = (; p=3 .* w, b=7.0)\n", "s = (; p=4 .* w, b=5.0)\n"
    right(body, outputs=(:out,); updates="") = @test gives_julias_values(body, outputs; updates)
    refused(old, new, body) = @test_throws "`go!` gives the named tuple `$old` a second name, `$new`, " build("", body, (:out,))
    right("$(q)z, q = q, z\nout = z.b + 10.0 * q.b + sum(z.p)")
    right("$(q)z, q = q, z\nz.b = 9.0\nz.p[1] = 8.0\nout = q.b + sum(q.p)")
    right("$(q)$(s)q, s = s, q\nout = q.b + 10.0 * s.b + sum(q.p)")
    right("$(q)for i in 1:n\nz, q = q, z\nend\nout = z.b + 10.0 * q.b")
    right("$(q)if c\nz, q = q, z\nend\nout = z.b + 10.0 * q.b")
    @testset "three in a ring: $line" for line in ("z, q, s = q, s, z", "z, q, s = s, z, q", "q, s, z = s, z, q")
        right("$q$s$line\nout = z.b + 10.0 * q.b + 100.0 * s.b + sum(s.p)")
    end
    # The names of two arguments change places, and the caller's named tuples stay as they are.
    @testset "arguments" begin
        change(l, line="l, k = k, l") = "change!($l) = begin\n$line\nreturn l.b + 10.0 * k.b\nend"
        for (call, arguments) in (("change!(z, q)", "l, k"), ("change!(q)", "l; k=z"))
            right("$(q)out = $call", (:out, :z); updates=change(arguments))
        end
        right("$(q)out = change!(copy(z), copy(q))"; updates=change("l, k"))
        right("$(q)out = change!(z, q)"; updates="change!(l, k) = begin\nm, j = k, l\nreturn m.b + 10.0 * j.b\nend")
    end
    # A field that the line writes beside them is still a write into the old one.
    right("$q$(s)q, s, z.b = s, q, x\nout = q.b + 10.0 * s.b + z.b")
    refused("z", "s", "$q$(s)q, s, z.b = s, z, x\nout = s.b")
    refused("q", "t", "$(q)t, q.b = q, x\nout = t.b")
    refused("z", "q", "$(q)q, z.b = z, x\nout = q.b")
    # Another name of the old one goes with it.
    refused("z", "q", "$(q)t = z\nz, q = q, z\nq.b = 5.0\nout = t.b")
    right("$(q)t = z\nz, q = q, z\nz.b = 5.0\nout = t.b + 10.0 * q.b")
end

@testset "a line that reads the name to which it gives a value" begin
    refused(new, text, body; kw...) = @test_throws "a line gives `$new` the value `$text`, which in Julia " build("", body, (:out,); kw...)
    right(body; kw...) = @test gives_julias_values(body, (:out,); kw...)
    # `t` can still have what it had.
    refused("t", "c ? t : y", "t = w\nt = c ? t : y\nt[1] = 9.0\nout = sum(w)")
    refused("w", "c ? w : y", "t = w\nw = c ? w : y\nw[1] = 9.0\nout = sum(t)")
    refused("t", "vec(t)", "t = w\nt = vec(t)\nt[1] = 9.0\nout = sum(w)")
    right("t = w\nt = t .+ 1.0\nt[1] = 9.0\nout = sum(w)")
    # `permutedims` makes a new matrix of a matrix, and shows a vector as one row.
    right("m = y * w'\nt = m\nm = permutedims(m)\nm[:, 1] = w\nout = t[2, 1]")
    refused("t", "permutedims(w)", "t = permutedims(w)\nw[1] = 9.0\nout = sum(t)")
    # Two results with one value, and two with values of their own.
    refused("s", "w", "t, s, x = w, w, 1.0\nt[1] = 9.0\nout = sum(s)")
    right("t, s, x = w, y, 1.0\nt[1] = 9.0\nout = sum(s)")
    # A named tuple by a choice, also where no other line gives a second name or reads the field.
    refused("t", "c ? z : t", "t = copy(z)\nt = c ? z : t\nt.b = 5.0\nout = 2 * z.b")
    @test_throws "a line gives `t` the value `c ? z : t`" build("", "t = copy(z)\nt = c ? z : t\nt.b = 5.0", (:z,))
    refused("t", "c ? (z, 1.0) : (t, 2.0)", "t = copy(z)\ns = 1.0\nt, s = c ? (z, 1.0) : (t, 2.0)\nt.b = 9.0\nout = z.b")
    right("t = copy(z)\nt = c ? z : t\nout = t.b + z.b")
    # A write into one field of `z` alone. The build joins `z` from its fields for the line then.
    bindings, hints = (; like_z=u -> (; p=[u, u], b=u)), (; t=(; p=[0.0, 0.0], b=0.0))
    refused("t", "c ? z : t", "t = like_z(x)\nt = c ? z : t\nz.b = 5.0\nout = t.b"; bindings)
    refused("t", "c ? z : t", "t = like_z(x)\nt = c ? z : t\nz.p[1] = 5.0\nout = sum(t.p)"; bindings)
    refused("t", "c ? q : t", "q = (; p=2 .* w, b=1.0)\nt = like_z(x)\nt = c ? q : t\nq.b = 5.0\nout = t.b"; bindings)
    right("t = like_z(x)\nt = c ? z : t\nz.b = 5.0\nout = t.p[1]"; bindings, hints)
    right("t = like_z(x)\nz.b = 5.0\nt = c ? z : t\nout = t.b + z.b"; bindings, hints)
    # The words have the places of the text.
    refused("t", "c ? z.p : w", "t = c ? z.p : w\nt[1] = 9.0\nout = sum(w)")
    @test_throws "put a copy into it, `copy(w)`" build("", "t, s = c ? (w, 1.0) : (y, 2.0)\nt[1] = 9.0\nout = sum(w)", (:out,))
end

@testset "a write into a whole array reads what it writes" begin
    refused(old, new, body) = @test_throws "gives the array `$old` a second name, `$new`, " build("", body, (:out,))
    right(body) = @test gives_julias_values(body, (:out,))
    refused("w", "saved", "saved = w\nw .= w .+ 1.0\nw .= saved\nout = sum(w)")
    refused("w", "saved", "saved = w\nw[1] = 9.0\nz.p .= saved\nout = sum(z.p)")
    right("saved = copy(w)\nw .= w .+ 1.0\nw .= saved\nout = sum(w)")
    right("saved = w\ny .= saved\ny[1] = 9.0\nout = sum(y) + sum(w)")
    # An entry on the left is no read of the array.
    right("t = y\nt[1] = 9.0\ns, y[2] = w, x\nout = sum(s)")
end

@testset "a named tuple with one name, or with a second one that misses no write" begin
    right(body, outputs=(:out, :z); updates="") = @test gives_julias_values(body, outputs; updates)
    right("t = z\nout = t.b\nz.b = 9.0")
    right("t = held(z)\nt.in.b = 5.0\nout = t.in.b", (:out,); updates="held(r) = begin\nreturn (; in=r, k=1.0)\nend")
    # Both ways out that the words name.
    right("z.b = 9.0\nout = z.b")
    right("t = copy(z)\nt.b = 9.0\nout = z.b")
    right("t = copy(z)\nt.p[1] = 9.0\nout = sum(z.p)")
    right("s = (; in=copy(z), k=1.0)\ns.in.b = 5.0\nout = z.b")
    right("s = (; in=copy(z), k=1.0, y, low=copy(w))\ns.low[1] = 5.0\ns.in.b = s.k\nout = z.b + sum(w) + sum(s.y)")
    # Another named tuple, with a field of its own.
    right("t = (; z..., b=8.0)\nt.b = 7.0\nout = z.b")
    right("t = z\nt = (; t..., b=8.0)\nt.b = 7.0\nout = z.b")
    right("t = z\nt.p = w\nout = sum(t.p)", (:out,))
    right("keep = z.p\nz.p = w\nout = sum(keep)")
    # `copy!` between named tuples gives each field a new value. The array that `keep` names stays as it was.
    right("keep = z.p\ncopy!(z, (; p=w, b=1.0))\nout = sum(keep)")
    right("saved = copy(z)\nkeep = z.p\nz.b = 5.0\ncopy!(z, saved)\nout = sum(keep) + z.b")
    right("copy!(z, (; p=w, b=1.0))\nz.p[1] = 9.0\nout = sum(w)", (:out, :z, :w))
    # `copy!` writes the values and gives no name: what is saved comes back.
    right("t = copy(z)\nz.b = 5.0\ncopy!(z, t)\nout = z.b")
    @testset "told to an update" begin
        right("act!(z)"; updates="act!(q; r=q) = begin\nr.b = 5.0\nout = q.b\nend")
        right("act!(z)"; updates="act!(q; r=q) = begin\nr.b = 5.0\nout = q.b + r.b\nend")
        right("act!(1.0)"; updates="act!(x; q=z) = begin\nq.b = 7.0\nout = z.b * x\nend")
        right("act!(1.0; q=z)"; updates="act!(x; q=z) = begin\nz.b = 7.0\nout = q.b * x\nend")
        right("act!(1.0)"; updates="act!(x; q=copy(z)) = begin\nz.b = 7.0\nout = q.b * x\nend")
    end
end

# An argument that holds a named tuple is the caller's, and a line can give the caller's name another one.
@testset "a name gets another named tuple while a second name stands for the one before" begin
    anew = "z = (; p=w, b=7.0)"
    act(lines) = "act!(r) = begin\n$lines\nend"
    right(updates, body="act!(z)", outputs=(:out, :z); kw...) = @test gives_julias_values(body, outputs; updates, kw...)
    refused(text, updates, body="act!(z)", outputs=(:out, :z); kw...) = @test_throws text build(updates, body, outputs; kw...)
    @testset "an argument keeps what the call gave" begin
        right(act("$anew\nout = r.b + sum(r.p)"))
        right(act("z = (; z..., b=7.0)\nout = r.b"))
        right(act("$anew\nout = r.b"), "z.b = 5.0\nact!(z)")
        right(act("$anew\nout = r.b"), "z.p[1] = 5.0\nact!(z)")
        right(act("$anew\nout = r.a.b + r.k"), "act!((; a=z, k=1.0))")
        right(act("$anew\nread!(r)") * "\nread!(q) = begin\nout = q.b\nend")
        right(act("renew!()\nout = r.b") * "\nrenew!() = begin\n$anew\nend")
        right(act("out = renew!() + r.b") * "\nrenew!() = begin\n$anew\nreturn 1.0\nend")
        right("act!(r; q=r) = begin\n$anew\nout = q.b\nend")
        right("act!(; q=z) = begin\n$anew\nout = q.b\nend", "act!()")
        # An equation gives the caller a second name. It is computed anew after the line, which the lines in plain Julia here
        # are not: 2.0 + 10 * 7.0.
        right("ez = z\n" * act("$anew\nout = r.b"), "act!(ez)")
        @test gives((72.0,), "ez = z\n" * act("$anew\nout = r.b + 10 * ez.b"), "act!(z)", (:out,))
        right(act("rng = (; key=n + 4, counter=n)\nout = 1.0 * r.counter"), "x = randn(rng)\nact!(rng)", (:out, :rng))
    end
    @testset "in a branch and a loop" begin
        right(act("if c\n$anew\nend\nout = r.b"))
        right(act("if !c\n$anew\nend\nout = r.b"))
        right(act("for i in 1:n\nout += r.b\n$anew\nend"))
        right(act("for i in 1:n\nz = (; p=w, b=z.b + 1.0)\nout += r.b\nend"))
        right(act("$anew\nout = r.b"), "for i in 1:n\nact!(z)\nend")
    end
    # Nothing reads the argument after the line, so its writes are the caller's as before.
    @testset "that is not read any more" begin
        right(act("r.b = 5.0\nout = r.b\n$anew"))
        right(act("r.b = 5.0\nif c\n$anew\nelse\nout = r.b\nend"))
        right(act("r.b = 5.0\nout = renew!(r.b)") * "\nrenew!(x) = begin\n$anew\nreturn x\nend")
    end
    @testset "beside a write into it" begin
        said = "`act!` gives `z` another value, and reads its argument `r` after that"
        refused(said, act("r.b = 5.0\n$anew\nout = r.b"))
        refused(said, act("z.b = 5.0\n$anew\nout = r.b"))
        refused(said, act("$anew\nr.b = 5.0\nout = r.b"))
        refused(said, act("$anew\nz.b = 5.0\nout = r.b"))
        refused(said, act("r.b = 5.0\nrenew!()\nout = r.b") * "\nrenew!() = begin\n$anew\nend")
        refused("`act!` gives `rng` another value", act("rng = (; key=n + 4, counter=n)\nout = randn(r)"), "act!(rng)", (:out, :rng))
        # What the words propose.
        right(act("r.b = 5.0\nbefore = r.b\n$anew\nout = before"))
    end
    # A line gives a field that holds the named tuple another value. In Julia a line that writes a field of the named tuple
    # itself changes what the argument has.
    @testset "the caller's name has a dot" begin
        inputs = (; k=(; a=(; p=[1.0, 4.0], b=2.0), n=3.0), w=[3.0, 5.0], out=0.0)
        a = "k.a = (; p=w, b=7.0)"
        held(updates, body="act!(k.a)") = right(updates, body, (:out, :k); inputs)
        held(act("$a\nout = r.b + sum(r.p)"))
        held(act("k = (; a=(; p=w, b=7.0), n=5.0)\nout = r.b"))
        held(act("k.a.b = 7.0\nout = r.b"))
        held(act("k.n = 7.0\nout = r.b"))
        held(act("$a\nout = r.a.b"), "act!(k)")
        held(act("renew!()\nout = r.b") * "\nrenew!() = begin\n$a\nend")
        held(act("k.a = made()\nout = r.b") * "\nmade() = begin\nreturn (; p=w, b=7.0)\nend")
        held("act!(r, s) = begin\ns.a = (; p=w, b=7.0)\nout = r.b\nend", "act!(k.a, k)")
        # Nothing reads the argument after the line, so its writes are the caller's as before.
        held(act("r.b = 5.0\nout = r.b\n$a"))
        held(act("r.b = 5.0\nk.n = 7.0\nout = r.b"))
        refused("`act!` gives `k.a` another value, and reads its argument `r` after that", act("$a\nr.b = 5.0\nout = r.b"),
            "act!(k.a)", (:out, :k); inputs)
        # A named tuple that a line made.
        right("act!(r, s) = begin\ns.a = (; p=w, b=7.0)\nout = r.b + sum(r.p)\nend", "t = (; a=copy(z), n=x)\nact!(t.a, t)\nout += 100 * t.a.b")
    end
    # The update stands outside of the state and is told the state itself. In plain Julia here it has the names of the state.
    @testset "the update is told the state, `$first_line`" for (first_line, read, given) in (
            ("s.z = (; p=s.w, b=7.0)", "p.b + sum(p.p)", "z"), ("if s.c\ns.z = (; p=s.w, b=7.0)\nend", "p.b", "z"),
            ("s.z.b = 7.0", "p.b", "z"), ("s.k.a = (; b=7.0, c=0.0)", "p.b", "k.a"), ("s.w = 2 .* s.w\na = p[1]", "sum(a)", "(w, y)"),
            ("s.w[1] = 9.0", "p[1]", "(total, y)"), ("s.x += 5.0", "p[1]", "(x, y)"))
        inputs = (; INPUTS..., k=(; a=(; b=2.0, c=1.0), n=3))
        name, lines = "told_state_$(STATES[] += 1)!", "$first_line\ns.out = $read"
        Core.eval(@__MODULE__, Meta.parse("@kernel $name(s, p) = begin\n$lines\nend"))
        julia = plain("total = sum(w)\n" * "act!(p) = begin\n$(replace(lines, r"\bs\." => ""))\nend", "act!($given)", (:out,); inputs)
        s = build("total = sum(w)", "$name(__self__, $given)", (:out,); inputs)
        @test run!(s).out ≈ only(julia) && transition!(prepare_julia(s)).out ≈ only(julia)
    end
    @test gives((2.0,), act("__self__.z = (; p=w, b=7.0)\nout = r.b"), "act!(z)", (:out,))
    # The update that gives it another value is called within a line that does something else with what it returns.
    @testset "by a call within $kind" for (kind, line, call) in (("a `return`", "return renew!() + r.b", "out = act!(z)"),
            ("the tuple of a `return`", "return (renew!(), r.b)", "x, out = act!(z)"),
            ("a `return`, which reads it before", "return pass!(r.b)", "out = act!(z)"),
            ("the head of a loop", "for i in 1:count!()\ny[i] = r.b\nend", "act!(z)\nout = y[2]"),
            ("a copy", "copy!(y, renewed!())\ny[1] = r.b", "act!(z)\nout = y[1] + y[2]"),
            ("a condition", "if renew!() > 0.0\ny[1] = r.b\nend", "act!(z)\nout = y[1]"))
        right(act(line) * join("\n$name = begin\n$anew\nreturn $value\nend" for (name, value) in
            ("renew!()" => "1.0", "count!()" => "2", "renewed!()" => "2 .* w", "pass!(e)" => "e")), call)
    end
    @testset "an entry of a tuple that an argument holds" begin
        both = "a, b = r\n"
        right(act("w = 2 .* w\n$(both)out = sum(a) + 10 * sum(b)"), "act!((w, y))\nout += 100 * sum(w)")
        right(act("w = 2 .* w\na = r[1]\nout = sum(a)"), "act!((w, y))")
        right(act("x = 5.0\nout = r[1]"), "act!((x, y))\nout += 100 * x")
        right(act("x += 5.0\nout = r[1]"), "act!((x, y))\nout += 100 * x")
        right(act("$anew\na = r[1]\nout = a.b"), "act!((z, x))\nout += 100 * z.b")
        right(act("$anew\na = r[1]\nout = sum(a)"), "act!((z.p, w))")
        # A write into the array reaches the entry, as in Julia.
        right(act("w[1] = 9.0\n$(both)out = sum(a) + 10 * sum(b)"), "act!((w, y))")
        right(act("z.b = 9.0\na = r[1]\nout = a.b"), "act!((z, x))")
        right(act("$(both)w = 2 .* w\nout = sum(a)"), "act!((w, y))")
        # An entry that an equation computes from what the line writes. The tuple has its value at the call.
        for (equation, line) in ("total = sum(w)" => "w[1] = 9.0", "total = sum(w)" => "w = 2 .* w", "total = sum(w)" => "copy!(w, y)",
                "total = 10 * z.b" => "z.b = 5.0", "total = sum(z.p)" => "z.p[1] = 5.0", "total = sum(z.p)" => "z.p .= y",
                "total = sum(w)" => "y[1] = 9.0", "total = 2x" => "x += 5.0")
            right("$equation\n" * act("$line\nout = r[1]"), "act!((total, y))")
        end
        right("twofold = 2 .* w\n" * act("w[1] = 9.0\na = r[1]\nout = sum(a)"), "act!((twofold, y))")
        right("total = sum(w)\n" * act("out = r[1]\nw[1] = 9.0"), "act!((total, y))")
        refused("`act!` gives `z` another value, and reads its argument `r[1]` after that",
            act("$anew\nz.b = 5.0\na = r[1]\nout = a.b"), "act!((z, x))")
    end
    # A name that a line of an update gives, or an equation.
    right("", "t = z\n$anew\nout = t.b")
    right("", "z.b = 5.0\nt = z\n$anew\nout = t.b")
    right("ez = z", "ez = (; p=w, b=7.0)\nout = z.b")
    refused("`go!` gives `ez` another value. An equation of the state makes `ez` a second name for `z`", "ez = z",
        "z.b = 5.0\nez = (; p=w, b=7.0)\nout = z.b")
    # The same with the write after the line, through an update that is told `z`, with the whole of `z`, and in an update that
    # `go!` does not call.
    second = "`go!` gives `ez` another value. An equation of the state makes `ez` a second name for `z`"
    refused(second, "ez = z", "ez = (; p=w, b=7.0)\nz.b = 5.0\nout = ez.b")
    refused(second, "ez = z\nlow!(q) = begin\nq.b = 5.0\nend", "low!(z)\nez = (; p=w, b=7.0)\nout = z.b")
    refused(second, "ez = z", "z = (; p=z.p, b=5.0)\nez = (; p=w, b=7.0)\nout = z.b")
    refused(second, "ez = z\nset!() = begin\nz.b = 5.0\nend", "ez = (; p=w, b=7.0)\nout = z.b")
    # What the words propose.
    right("ez = z", "z.b = 5.0\nmine = (; p=w, b=7.0)\nout = z.b + 10 * mine.b")
    right("ez = z", "z.b = 5.0\nez = z\nout = ez.b")
end

# States with an equation of their own, and one that holds another. Plain Julia has no such text, so the values here are by
# hand: `a` is 1.5, `b` is 0.5, and `total` is `u + 10t`. A kernel without an update makes a phase point.
@kernel weighed(u, t) = begin
    total = u + 10t
    set_u!(x) = begin
        u = x
    end
end
@kernel holder(u, t) = begin
    part = weighed(u, t)
    set_u!(x) = begin
        u = x
    end
end
@kernel lifted(u, t) = begin
    total = u - 10t
    set_u!(x) = begin
        u = x
    end
end
@kernel point(u, t) = begin
    total = u + 10t
end
@kernel other_point(u, t) = begin
    total = u - 10t
end
const OF_STATES = (; a=1.5, b=0.5, c=true, n=3, out=0.0)
function of_states(equations, body; outputs=(:out,))
    s = Core.eval(@__MODULE__, Meta.parse("@kernel states_$(STATES[] += 1)(a, b, c, n, out) = begin\n$equations\n" *
        "go!() = begin\n$body\nend\nend"))
    Base.invokelatest(compile_state_transition, s, :go!, OF_STATES; outputs)
end
function gives_out(value, equations, body)
    s = of_states(equations, body)
    run!(s).out ≈ value && transition!(prepare_julia(s)).out ≈ value
end

@testset "a copy of a state is a state of its own" begin
    right(value, equations, body) = @test gives_out(value, equations, body)
    @testset "each input keeps what it is given, $kind" for kind in ("weighed", "point")
        right(55.0, "inner = $kind(a, b)", "e = copy(inner)\ne.u = 50.0\nout = e.total")
        right(6.5, "inner = $kind(a, b)", "e = copy(inner)\ne.u = 50.0\nout = inner.total")
        right(6.5, "inner = $kind(a, b)", "k = (; in=copy(inner))\na = 50.0\nout = k.in.total")
    end
    # An input that an equation makes of another one has a value of its own in the copy.
    @testset "an input that is computed, $kind" for kind in ("weighed", "point")
        equations = "double = 2a\ninner = $kind(a, double)"
        right(3.0, equations, "e = copy(inner)\ne.u = 5.0\nout = e.t")
        right(35.0, equations, "e = copy(inner)\ne.u = 5.0\nout = e.total")
        right(25.0, equations, "e = copy(inner)\ne.u = 5.0\ne.t = 2.0\nout = e.total")
        right(31.5, equations, "e = copy(inner)\na = 5.0\nout = e.total")
        right(66.5, equations, "e = copy(inner)\nf = copy(e)\nf.u = 5.0\nout = f.total + e.total")
    end
    # The state inside follows the inputs of the one that holds it.
    @testset "a state that holds another one" begin
        equations = "outer = holder(a, b)"
        right(50.0, equations, "e = copy(outer)\ne.u = 50.0\nout = e.part.u")
        right(55.0, equations, "e = copy(outer)\ne.u = 50.0\nout = e.part.total")
        right(23.5, equations, "e = copy(outer)\ne.t = 2.0\nout = e.part.t + e.part.total")
        right(6.5, equations, "e = copy(outer)\ne.u = 50.0\nout = outer.part.total")
        right(125.0, equations, "e = copy(outer)\ne.u = 50.0\nf = copy(e)\nf.t = 2.0\nout = f.part.total + e.part.total")
        right(50.0, equations, "k = (; in=copy(outer))\nk.in.u = 50.0\nout = k.in.part.u")
        right(6.5, equations, "e = copy(outer)\nouter.u = 50.0\ncopy!(outer, e)\nout = outer.part.total")
    end
    # A choice between two states gives a state, with `?` as with `if`.
    @testset "a choice between two, $kind" for kind in ("weighed", "point")
        equations = "one = $kind(a, b)\nother = $kind(b, a)"
        for chosen in ("e = c ? one : other", "e = !c ? other : one", "e = n > 5 ? other : (c ? one : other)",
                "if c\ne = one\nelse\ne = other\nend")
            right(6.5, equations, "$chosen\nout = e.total")
            right(55.0, equations, "$chosen\ne.u = 50.0\nout = e.total")
            right(61.5, equations, "$chosen\nf = copy(e)\nf.u = 50.0\nout = f.total + e.total")
        end
        right(175.0, equations, "for i in 1:n\ne = i > 1 ? one : other\ne.u = 50.0\nout += e.total\nend")
        right(1.5, equations, "e = c ? a : b\nout = e")
    end
    # A named tuple that is no state is what the choice gives, as in Julia.
    @testset "a choice between two named tuples" begin
        equations = "p = (; q=a)\nr = (; q=b)"
        @test_throws "a line gives `e` the value `c ? p : r`, which in Julia can be the named tuple `p` itself and is no copy " *
            "of it. The method writes `e.q` and reads `a` after that" of_states(equations, "e = c ? p : r\ne.q = 4.0\nout = e.q + p.q")
        right(1.5, equations, "e = c ? p : r\nout = e.q")
        right(5.5, equations, "if c\ne = copy(p)\nelse\ne = copy(r)\nend\ne.q = 4.0\nout = e.q + p.q")
    end
end

# In Julia an argument is what the call gave until the update ends. Here one that stands for a state, or for a named tuple with a
# field that an equation computes, has the caller's quantities under it, and a read after a line that changes them is refused.
@testset "a state that an argument holds, and a line that gives the caller's name another, $kind" for kind in ("weighed", "point")
    equations = "inner = $kind(a, b)\nother = $kind(b, a)\n"     # `inner.u` is 1.5 and `inner.total` 6.5, `other.u` is 0.5
    act(body, head="q") = "act!($head) = begin\n$body\nend"
    right(value, update, call="act!(inner)") = @test gives_out(value, equations * update, call)
    refused(read, update, call="act!(inner)"; of="inner", by="act!", given=equations) = @test_throws "`$by` reads `$read` after a " *
        "line that gives `$of` another state. The call gave `$of` for `$(first(split(read, '.')))`" of_states(given * update, call)
    refused("q.u", act("inner = other\nout = q.u"))
    refused("q.total", act("inner = other\nout = q.total"))
    refused("q.u", act("if c\ninner = other\nend\nout = q.u"))
    refused("q.u", act("for i in 1:n\nout += q.u\ninner = other\nend"))
    refused("q.u", act("inner = c ? other : inner\nout = q.u"))
    refused("q.u", act("inner = copy(other)\nout = q.u"))
    refused("q.u", act("inner = other\nt = copy(q)\nout = t.u"))
    refused("q.u", act("inner = p\nout = q.u", "q, p"), "act!(inner, other)")
    refused("q.u", act("inner = other\nout = q.u", "; q"), "act!(; q=inner)")
    refused("q.u", "swap!() = begin\ninner = other\nend\n" * act("swap!()\nout = q.u"))
    refused("q.u", "reads!(p) = begin\nout = p.u\nend\n" * act("inner = other\nreads!(q)"))
    refused("p.u", "gives!(p) = begin\ninner = other\nout = p.u\nend\n" * act("gives!(q)"); by="gives!")
    refused("q.u", act("outer.part = other\nout = q.u"), "act!(outer.part)"; of="outer.part",
        given="outer = holder(a, b)\nother = weighed(b, a)\n")
    # The update would need a copy for the one line, and the caller's state for the other.
    for write in ("q.u = 5.0", "inner.u = 5.0")
        @test_throws "`act!` gives `inner` another value, and reads its argument `q` after that" of_states(equations *
            act("$write\ninner = other\nout = q.u"), "act!(inner)")
    end
    # A write into the state reaches both names, and what an equation makes of it follows.
    right(0.5, act("copy!(inner, other)\nout = q.u"))
    right(10.0, act("inner.u = 5.0\nout = q.total"))
    right(10.0, act("q.u = 5.0\nout = inner.total"))
    # Nothing reads the argument after the line, or the caller's name is read.
    right(1.5, act("out = q.u\ninner = other"))
    right(5.0, act("q.u = 5.0\nout = q.u\ninner = other"))
    right(0.5, act("inner = other\nout = inner.u"))
    right(2.0, act("out += q.u\ninner = other"), "act!(inner)\nact!(inner)")
    right(1.5, act("inner = other\nout = q"), "act!(inner.u)")
    right(1.5, act("inner = other\nout = q.s.u"), "act!((; s=inner))")
    # What the words propose.
    right(1.5, act("before = q.u\ninner = other\nout = before"))
    right(1.5, act("inner = other\nout = q.u"), "act!(copy(inner))")
    right(6.5, act("inner = other\nout = q.total"), "act!(copy(inner))")
end
@testset "a computed field of a named tuple that an argument holds" begin
    sums = "total = sum(w)\ne = (; p=w, a=total, k=x)\n"
    act(body, head="r") = "act!($head) = begin\n$body\nend"
    right(update, call="act!(e)"; given=sums) = @test gives_julias_values(call, (:out, :w, :x); updates=given * update)
    refused(read, changed, update, call="act!(e)"; by="act!", given=sums) = @test_throws "`$by` reads `$read` after a line that " *
        "changes `$changed`. The call gave `e` for `$(first(split(read, '.')))`" build(given * update, call, (:out, :w, :x))
    for line in ("w[1] = 9.0", "w = 2 .* w", "w .+= 1.0", "copy!(w, y)", "if c\nw[1] = 9.0\nend", "r.p[1] = 9.0", "copy!(r.p, y)", "stir!()")
        refused("r.a", "total", "stir!() = begin\nw[1] = 9.0\nend\n" * act("$line\nout = r.a"))
    end
    refused("r.k", "x", act("x = 5.0\nout = r.k"))
    refused("r.p", "w", act("w = 2 .* w\nout = sum(r.p)"))
    refused("r.a", "total", act("for i in 1:n\nout += r.a\nw[1] = 9.0\nend"))
    refused("r.a", "total", act("w[1] = 9.0\nif r.a > 9.0\nout = 1.0\nend"))
    refused("r.a", "total", act("w[1] = 9.0\nt = r\nout = t.a"))
    refused("r.a", "total", act("q[1] = 9.0\nout = r.a", "r, q"), "act!(e, w)")
    refused("r.a", "total", "reads!(q) = begin\nout = q.a\nend\n" * act("w[1] = 9.0\nreads!(r)"))
    refused("q.a", "total", "moves!(q) = begin\nw[1] = 9.0\nout = q.a\nend\n" * act("moves!(r)"); by="moves!")
    refused("r.a", "twofold", act("w[1] = 9.0\nout = sum(r.a)"); given="twofold = 2 .* w\ne = (; a=twofold, k=x)\n")
    @test_throws "`act!` reads `r[1].a` after a line that changes `total`" build(sums * act("w[1] = 9.0\nq = r[1]\nout = q.a"),
        "act!((e, y))", (:out,))
    # An update that holds a field still only reads the named tuple.
    @test_throws "`act!` gives the field `k` of `e` another value" build(sums * act("w[1] = 9.0\nr.k = 5.0\nout = r.k"), "act!(e)", (:out,))
    # Another field, a read before the line, and the array itself, which has one value under both names.
    right(act("w[1] = 9.0\nout = r.k"))
    right(act("y[1] = 9.0\nout = r.a"))
    right(act("out = r.a\nw[1] = 9.0"))
    right(act("w[1] = 9.0\nout = r.p[1]"))
    right(act("r.p[1] = 9.0\nout = w[1]"))
    # What the words propose, and a second name that a line gives.
    right(act("before = r.a\nw[1] = 9.0\nout = before"))
    right(act("w[1] = 9.0\nout = r.a"), "act!(copy(e))")
    right(act("t = r\nw[1] = 9.0\nout = t.a"))
    right(act("w[1] = 9.0\nout = r.a"), "act!((; a=total, k=x))")
    # An update that is built computes no field for a value that nothing reads, and holds none.
    for body in ("w[1] = 9.0\nout = r.k", "out = r.k\nw[1] = 9.0")
        text = program_text(build(sums * act(body), "act!(e)", (:out, :w)))
        @test !occursin("compute total", text) && !occursin("arg_r", text)
    end
end

# The equations of `inner = weighed(a, a)` read `a`, and nothing says there for which of the two inputs.
@testset "a copy of a state that was given one quantity for two inputs" begin
    equations = "inner = weighed(a, a)"
    right(value, body, given=equations) = @test gives_out(value, given, body)
    refused(read, body, given=equations) = @test_throws "`$(first(split(read, '.')))` is a copy of a state that was given one " *
        "quantity for its inputs `u` and `t`. A line gives one of them another value in the copy, and `$read` is read after that" of_states(given, body)
    refused("e.total", "e = copy(inner)\ne.t = 5.0\nout = e.total")
    refused("e.total", "e = copy(inner)\ne.u = 5.0\nout = e.total")
    refused("e.total", "e = copy(inner)\nif c\ne.t = 5.0\nend\nout = e.total")
    refused("e.total", "e = copy(inner)\nfor i in 1:n\nout += e.total\ne.t = 5.0\nend")
    refused("f.total", "e = copy(inner)\nf = copy(e)\nf.t = 5.0\nout = f.total")
    refused("e.part.total", "e = copy(outer)\ne.t = 5.0\nout = e.part.total", "outer = holder(a, a)")
    # While the two are the same, or what the equations make of them is not read, it is Julia's value.
    right(16.5, "e = copy(inner)\nout = e.total")
    right(6.5, "e = copy(inner)\ne.t = 5.0\nout = e.t + e.u")
    right(16.5, "e = copy(inner)\ne.t = 5.0\nout = inner.total")
    right(21.5, "e = copy(inner)\nout = e.total\ne.t = 5.0\nout += e.t")
    right(55.0, "e = copy(inner)\ne.t = 5.0\ne.u = 5.0\nout = e.total")
    right(5.5, "e = copy(inner)\ne.t = b\ne.u = b\nout = e.total")
    right(16.5, "e = copy(inner)\ne.t = 5.0\ncopy!(e, inner)\nout = e.total")
    right(49.5, "for i in 1:n\ne = copy(inner)\nout += e.total\ne.t = 5.0\nend")
    right(16.5, "e = copy(inner)\nf = copy(e)\nf.t = 5.0\nout = e.total")
    # What the words propose.
    right(51.5, "e = copy(inner)\ne.t = 5.0\nout = e.total", "again = copy(a)\ninner = weighed(a, again)")
    # A phase point has a quantity of its own for each input.
    right(51.5, "e = copy(inner)\ne.t = 5.0\nout = e.total", "inner = point(a, a)")
end

# `lifted` has the fields of `weighed` and another equation, `total = u - 10t`, and so has `other_point`.
@testset "a state for a name that holds one of another kind, $one and $other" for (one, other) in
        (("weighed", "lifted"), ("point", "other_point"))
    equations = "one = $one(a, b)\nother = $other(b, a)"
    right(value, body) = @test gives_out(value, equations, body)
    refused(e, body, of="other") = @test_throws "a line gives `$e` the state `$of`, and `$e` held a named tuple or a state of " *
        "another kind before. It takes the values, and not the equations. A line gives `$e.u` another value, and `$e.total` is " *
        "read after that" of_states(equations, body)
    # The values are those of the state that is taken.
    right(-14.5, "e = one\ne = other\nout = e.total")
    right(-14.5, "e = one\nif c\ne = other\nend\nout = e.total")
    right(6.5, "e = c ? one : other\nout = e.total")
    right(50.5, "e = copy(one)\nf = copy(other)\ne, f = f, e\nout = e.total + 10f.total")
    right(52.0, "e = one\ne = other\ne.u = 50.0\nout = e.u + e.t + 0.5")
    refused("e", "e = one\ne = other\ne.u = 50.0\nout = e.total")
    refused("e", "e = one\nif c\ne = other\nend\ne.u = 50.0\nout = e.total")
    refused("e", "e = one\nfor i in 1:n\nout += e.total\ne = other\ne.u = 50.0\nend")
    refused("e", "if c\ne = one\nelse\ne = other\nend\ne.u = 50.0\nout = e.total")
    refused("e", "e = copy(one)\nf = copy(other)\ne, f = f, e\ne.u = 50.0\nout = e.total", "f")
    refused("one", "one = other\none.u = 50.0\nout = one.total")
    refused("k.in", "k = (; in=copy(one))\nk.in = other\nk.in.u = 50.0\nout = k.in.total")
    refused("k.in", "k = (; in=copy(one))\nk = (; in=other)\nk.in.u = 50.0\nout = k.in.total")
    refused("e", "e = (; u=1.0, t=2.0, total=9.0)\ne = other\ne.u = 50.0\nout = e.total")
    @test_throws "`e` is what an expression made of the state `one`" of_states(equations, "e = c ? one : other\ne.u = 50.0\nout = e.total")
    # The kind that the name had, back again, and other values for all inputs.
    right(55.0, "e = copy(one)\nf = copy(e)\ne = other\ne = f\ne.u = 50.0\nout = e.total")
    # What the words propose.
    right(35.0, "e = one\nmine = copy(other)\nmine.u = 50.0\nout = mine.total")
    # `copy!` leaves the target its equations.
    right(15.5, "e = copy(one)\ncopy!(e, other)\nout = e.total")
    right(15.5, "copy!(one, other)\nout = one.total")
    right(65.0, "e = copy(one)\ncopy!(e, other)\ne.u = 50.0\nout = e.total")
end

# A state that stands in a named tuple. A line that names the tuple, or writes it out, hands the state on with its equations. An
# expression makes one value of it, and the build does not know what it made it of.
@testset "a state in a named tuple that a line hands on, $kind" for kind in ("weighed", "point")
    equations = "inner = $kind(a, b)\nother = $kind(b, a)"
    right(value, body) = @test gives_out(value, equations, body)
    refused(at, body) = @test_throws "`$at` is what an expression made of the state `inner`, and the build cannot tell whether that " *
        "is the state again. A line gives `$at.u` another value, and `$at.total` is read after that" of_states(equations, body)
    follows(e) = "$e.u = 50.0\nout = $e.total"
    right(55.0, "(; e, k) = (; e=inner, k=1.0)\n" * follows("e"))
    right(55.0, "(; k, e) = (; e=inner, k=a + 1.0)\n" * follows("e"))
    right(6.5, "(; e, k) = (; e=inner, k=1.0)\ne.u = 50.0\nout = inner.total")
    named = "z = (; in=inner, k=1.0)\ny = (; in=other, k=2.0)\nr = c ? z : y\n"
    right(55.0, named * follows("r.in"))
    right(55.0, named * "e = r.in\n" * follows("e"))
    right(6.5, named * "r.in.u = 50.0\nout = z.in.total")
    chosen = "r = c ? (; in=inner, k=1.0) : (; in=other, k=2.0)\n"
    refused("r.in", chosen * follows("r.in"))
    refused("e", chosen * "e = r.in\n" * follows("e"))
    refused("e", "(; e, k) = c ? (; e=inner, k=1.0) : (; e=other, k=2.0)\n" * follows("e"))
    refused("e", "r = let z = (; in=inner, k=1.0); z end\ne = r.in\n" * follows("e"))
    refused("r.of.in", "r = c ? (; of=(; in=inner), k=1.0) : (; of=(; in=other), k=2.0)\n" * follows("r.of.in"))
    # Where no line writes an input, or nothing reads what follows it, the values are Julia's.
    right(6.5, chosen * "out = r.in.total")
    right(50.5, chosen * "r.in.u = 50.0\nout = r.in.u + r.in.t")
    right(9.0, chosen * "r.in.u = 50.0\nr.in.total = 9.0\nout = r.in.total")
    # What the words propose.
    right(55.0, "if c\nr = (; in=inner, k=1.0)\nelse\nr = (; in=other, k=2.0)\nend\n" * follows("r.in"))
end

@kernel with_weights(u) = begin
    weights = 2 .* u
end
@testset "every entry of an array that a state in a named tuple computes" begin
    of_two(write) = build("inner = with_weights(y)\nother = with_weights(w)", "r = c ? (; in=inner, k=1.0) : (; in=other, k=2.0)\n" *
        "r.in.u = 3 .* w\n$write\nout = sum(r.in.weights)", (:out,))
    for (write, value) in ("r.in.weights .= 4.0" => 8.0, "r.in.weights .= 2 .* y" => 6.0)
        s = of_two(write)
        @test run!(s).out == value && transition!(prepare_julia(s)).out == value
    end
    @test_throws "A line gives `r.in.u` another value, and `r.in.weights` is read after that" of_two("r.in.weights .= 2 .* r.in.weights")
end

# A function can give back the state that it took, and the build sees one value with the state's fields.
back_again(s) = s
with_t(s, v) = merge(s, (; t=v))
sum_of(s) = (; both=s.u + s.t, total=s.total)
total_of(s) = s.total

@testset "a state that an expression gives back, $kind" for kind in ("weighed", "point")
    equations = "inner = $kind(a, b)"
    right(value, body, given=equations) = @test gives_out(value, given, body)
    refused(written, read, body, given=equations) = @test_throws "A line gives `$written` another value, and `$read` is read " *
        "after that, which `inner` computes from it" of_states(given, body)
    for f in ("identity(inner)", "back_again(inner)", "first((inner, 1.0))")
        refused("e.u", "e.total", "e = $f\ne.u = 50.0\nout = e.total")
    end
    refused("e.t", "e.total", "e = with_t(inner, 2.0)\ne.t = 5.0\nout = e.total")
    refused("e.u", "e.total", "e = identity(inner)\ne.u = 50.0\nout = total_of(e)")
    refused("e.u", "e.total", "e = identity(inner)\nif c\ne.u = 50.0\nend\nout = e.total")
    refused("e.u", "e.total", "e = identity(inner)\nfor i in 1:n\nout += e.total\ne.u = 50.0\nend")
    refused("f.u", "f.total", "e = identity(inner)\nf = identity(e)\nf.u = 50.0\nout = f.total")
    # Nothing of the state's equations is read after the write, or a line gives it a value too.
    right(6.5, "e = identity(inner)\nout = e.total")
    right(50.5, "e = identity(inner)\ne.u = 50.0\nout = e.u + e.t")
    right(56.5, "e = identity(inner)\nout = e.total\ne.u = 50.0\nout += e.u")
    right(7.0, "e = identity(inner)\ne.u = 50.0\ne.total = 7.0\nout = e.total")
    right(9.0, "e = identity(inner)\ne.u = 50.0\ne = (; u=1.0, t=2.0, total=9.0)\nout = e.total")
    right(8.5, "e = with_t(inner, 2.0)\nout = e.t + e.total")
    # Another value than the state.
    right(8.5, "e = sum_of(inner)\ne.both = 2.0\nout = e.both + e.total")
    right(6.5, "e = total_of(inner)\nout = e")
    # What the words propose.
    right(55.0, "e = copy(inner)\ne.u = 50.0\nout = e.total")
end

@testset "a name that `local` declares is said as the text has it" begin
    # `w`, `z` and `rng` are fields of the state too. The local of that name hides them, and has a name of its own in the build.
    said(updates, body) = try
        build(updates, body, (:out, :rng))
        ""
    catch err
        err = err isa LoadError ? err.error : err
        err isa ArgumentError ? err.msg : rethrow()
    end
    stream(old, new) = "`go!` gives the stream `$old` a second name, `$new`, and the method draws from `$new` and uses `$old` as well"
    @testset "$body" for (body, words, updates) in (
            ("local w = copy(y)\nz2 = w\nz2[1] = 9.0\nout = sum(w)", second("array", "w", "z2", "into `z2`", "w"), ""),
            ("local w = copy(y)\nlocal z2\nz2 = w\nw[1] = 9.0\nout = sum(z2)", second("array", "w", "z2", "into `w`", "z2"), ""),
            ("local z = copy(w)\nlocal r = (; a=z)\nz[1] = 9.0\nout = sum(r.a)", second("array", "z", "r.a", "into `z`", "r.a"), ""),
            ("local rng = stream_at(n)\nother = rng\nx = randn(other)\nout = randn(rng)", stream("rng", "other"), ""),
            # What an update returns takes the name of the local on the left.
            ("local other\nother = same(rng)\nx = randn(other)\nout = randn(rng)", stream("rng", "other"),
                "same(r) = begin\nreturn r\nend"),
            ("local w = copy(y)\nfor (i, v) in zip(w, y)\nout += v\nend",
                "`zip` needs tuples of parts of known length. Give w as a tuple", ""),
            ("local w = copy(y)\nout = w(2.0)", "`go!` calls `w` in `out = w(2.0)`, and `w` is a `local` of `go!`", ""))
        message = said(updates, body)
        @test occursin(words, message)
        @test !occursin("local_", message)
    end
    # The way out that the words name.
    @test gives_julias_values("local w = copy(y)\nz2 = copy(w)\nz2[1] = 9.0\nout = sum(w)", (:out, :w))
end

# `z[1]` and `z[:p]` are the array `z.p`. Plain Julia's side of this file has no such reading, so nothing is compared here.
@testset "a field by its number, in brackets or by a function of Base, $part" for part in ("z[1]", "z[:p]", "getfield(z, :p)",
        "(c ? z : s)[1]", "first(z)", "values(z)[1]", "Tuple(z)[1]", "first(values(z))", "first(c ? z : s)", "values(c ? z : s)[1]",
        # What the build does not take apart can be any array of the named tuple.
        "get(z, :p, y)", "pairs(z)[:p]", "merge(z, (; b=1.0)).p", "(; z..., b=1.0).p")
    # `t` has an earlier value, since the build knows no shape for `z[:p]`.
    reads = "s = copy(z)\nt = copy(y)\nt = $part\n"
    refused(text, body) = @test_throws text build("", body, (:out,))
    refused("writes into `z.p` and reads `t` after that", reads * "z.p[1] = 9.0\nout = sum(t)")
    refused("writes into `t` and reads `z.p` after that", reads * "t[1] = 9.0\nout = sum(z.p)")
    # With a call on the left, an older question answers first, and says `z`.
    @test_throws "writes into" build("", "s = copy(z)\ncopy!($part, y)\nout = sum(z.p)", (:out,))
    # Without a write after it, `t` has the values: z.p = [1.0, 4.0]. The same for a copy, and for a new array.
    @test run!(build("", reads * "out = sum(t) + sum(z.p)", (:out,))).out == 10.0
    @test run!(build("", "s = copy(z)\nt = copy(y)\nt = copy($part)\nz.p[1] = 9.0\nout = sum(t)", (:out,))).out == 5.0
    @test run!(build("", "s = copy(z)\nt = copy(y)\nt = 2 .* $part\nz.p[1] = 9.0\nout = sum(t)", (:out,))).out == 10.0
end
@testset "another array of the named tuple than the one that a line reads" begin
    # y = [1.0, 2.0] and w = [3.0, 5.0]
    out(body) = run!(build("", "q = (; u=copy(y), v=copy(w))\nt = copy(y)\n" * body, (:out,))).out
    @test out("t = first(q)\nq.v[1] = 9.0\nout = sum(t)") == 3.0
    @test out("t = last(q)\nq.u[1] = 9.0\nout = sum(t)") == 8.0
    @test out("t = values(q)[2]\nq.u[1] = 9.0\nout = sum(t)") == 8.0
    @test_throws "and reads `t` after that" out("t = last(q)\nq.v[1] = 9.0\nout = sum(t)")
end
# A call that makes a new array out of the named tuple, z.p = [1.0, 4.0] and z.b = 2.0, keeps the values from before a write.
# What a function of the author's gives back the build does not ask, also where it is an array of the named tuple.
twice_p(q) = 2 .* q.p
scaled_p(q; by) = by .* q.p
function moved_p(q)
    p = q.p .+ 1
    p .* q.b
end
raised(v) = first(v) .+ 1
twice(v) = 2 .* v
@testset "a new array that a call makes of the named tuple, $part" for (part, expected) in ("twice_p(z)" => 10.0,
        "scaled_p(z; by=2)" => 10.0, "moved_p(z)" => 14.0, "map(a -> 2 .* a, z).p" => 10.0, "vcat(z...)" => 7.0,
        "vcat(values(z)...)" => 7.0, "first(z) .+ last(z)" => 9.0, "merge(z, (; p=2 .* z.p)).p" => 10.0,
        "(; z..., p=2 .* z.p).p" => 10.0, "(c ? twice_p(z) : y)" => 10.0, "raised(values(z))" => 7.0, "raised(Tuple(z))" => 7.0),
        write in ("z.p[1] = 9.0", "z.p .+= 1")
    @test run!(build("", "t = copy(y)\nt = $part\n$write\nout = sum(t)", (:out,))).out == expected
end
# `get` with the name of a field, and one entry of all: a line reads one array of the named tuple, or a number.
@testset "one value of a named tuple by `get` and `values`" begin
    q = "q = (; u=copy(y), v=copy(w), n=x)\n"
    out(body) = run!(build("", q * body, (:out,))).out
    missed(body) = @test_throws "and reads `t` after that" out(body)
    @test out("t = 0.0\nt = get(z, :b, 0.0)\nz.p[1] = 5.0\nout = t") == 2.0
    @test out("t = 0.0\nt = get(q, :n, 0.0)\nq.u[1] = 5.0\nout = t") == 0.0
    @test out("t = copy(y)\nt = get(z, :q, w)\nz.p[1] = 9.0\nout = sum(t)") == 8.0
    missed("t = copy(y)\nt = get(z, :q, w)\nw[1] = 9.0\nout = sum(t)")
    missed("t = copy(y)\nt = get(z, :p, w)\nz.p[1] = 9.0\nout = sum(t)")
    missed("t = copy(y)\nt = map(a -> a, z).p\nz.p[1] = 9.0\nout = sum(t)")
    @test out("t = copy(y)\nt = get(z, :p, w)\nw[1] = 9.0\nout = sum(t)") == 5.0
    for all in ("values(q)", "Tuple(q)")
        @test out("t = copy(y)\nt = first($all)\nq.v[1] = 9.0\nout = sum(t)") == 3.0
        missed("t = copy(y)\nt = first($all)\nq.u[1] = 9.0\nout = sum(t)")
        @test out("t = copy(y)\nt = $all[2]\nq.u[1] = 9.0\nout = sum(t)") == 8.0
        missed("t = copy(y)\nt = $all[2]\nq.v[1] = 9.0\nout = sum(t)")
        @test out("t = copy(y)\nt = raised($all)\nq.u[1] = 9.0\nout = sum(t)") == 5.0
        @test out("t = copy(y)\nt = first(twice.($all))\nq.u[1] = 9.0\nout = sum(t)") == 6.0
        @test out("t = copy(y)\nt = first(map(a -> 2 .* a, $all))\nq.u[1] = 9.0\nout = sum(t)") == 6.0
        missed("t = copy(y)\nt = first(map(a -> a, $all))\nq.u[1] = 9.0\nout = sum(t)")
        missed("t = copy(y)\nt = first(map(a -> c ? a : 2 .* a, $all))\nq.u[1] = 9.0\nout = sum(t)")
    end
end

# An argument of an update is a second name for what the call gave.
act(lines, arguments="r") = "act!($arguments) = begin\n$lines\nend"
@testset "a line gives an argument another value" begin
    right(updates, body="act!(z)", outputs=(:out, :z); kw...) = @test gives_julias_values(body, outputs; updates, kw...)
    # Until the line that gives the name its new value, a write is the caller's in Julia, and the update has a copy.
    refused(updates, body="act!(z)"; name="r", by="act!") =
        @test_throws "`$by` gives its argument `$name` another value in one line, and in another one it writes a field of `$name`, " *
            "copies onto it or draws from it where `$name` can still be what the call gave. In Julia that changes the caller's " *
            "value" build(updates, body, (:out,))
    @testset "a number, an array and a function" begin
        right(act("r = 5.0\nout = r"), "act!(x)", (:out, :x))
        right(act("r += 1.0\nout = r"), "act!(x)", (:out, :x))
        right(act("r = 2 .* r\nout = sum(r)"), "act!(w)", (:out, :w))
        right(act("r += [1.0, 1.0]\nout = sum(r)"), "act!(w)", (:out, :w))
        right(act("r = z.p\nout = sum(r)"), "act!(w)", (:out, :w, :z))
        right(act("if c\nr = 2 .* r\nend\nout = sum(r)"), "act!(w)", (:out, :w))
        right(act("r, q = q, r\nout = sum(r) - 2sum(q)", "r, q"), "act!(w, y)", (:out, :w, :y))
    end
    @testset "a named tuple" begin
        right(act("r = (; p=w, b=7.0)\nout = r.b"))
        right(act("r = (; r..., b=7.0)\nout = r.b"))
        right(act("r = (; mu=7.0)\nout = r.mu"))
        right(act("if c\nr = (; r..., b=7.0)\nend\nout = r.b"))
        right(act("r = (; r..., b=7.0)\nout = r.b"), "z.b = 5.0\nact!(z)")
        right(act("r = (; r..., b=7.0)\nout = r.b"), "t = (; p=w, b=x)\nact!(t)\nout += t.b")
        right(act("r = q\nout = r.b", "r, q"), "t = copy(z)\nact!(z, t)")
        right(act("r, q = q, r\nout = r.b + q.b", "r, q"), "t = copy(z)\nact!(z, t)")
        right(act("r = (; mu=1.0, n=x)\nout = r.mu"), "t = (; in=(; mu=x, n=x), k=1.0)\nact!(t.in)\nout += t.in.mu")
        right(act("again!(r)") * "\nagain!(q) = begin\nq = (; q..., b=7.0)\nout = q.b\nend")
        right(act("r = (; r..., b=7.0)\nout = r.b", "; r=z"), "act!()")
        # From the line on, a write is one to the new value.
        right(act("r = (; r..., b=7.0)\nr.b = 8.0\nout = r.b"))
        right(act("r = (; p=copy(r.p), b=7.0)\nr.p[1] = 8.0\nout = sum(r.p)"))
        refused(act("r.b = 3.0\nr = (; r..., p=w)\nout = r.b"))
        refused(act("r.p[1] = 3.0\nr = (; r..., b=7.0)\nout = r.b"))
        refused(act("copy!(r, (; p=w, b=3.0))\nr = (; r..., b=7.0)\nout = r.b"))
        refused(act("if c\nr = (; r..., b=7.0)\nend\nr.b = 8.0\nout = r.b"))
        refused(act("again!(r)\nr = (; r..., b=7.0)\nout = r.b") * "\nagain!(q) = begin\nq.b = 3.0\nend")
        # The default of `r` names an argument that the call leaves out too.
        right(act("r = (; r..., b=7.0)\nout = r.b + q.b", "; q=z, r=q"), "act!()")
        refused(act("r.b = 3.0\nr = (; r..., b=7.0)\nout = r.b + q.b", "; q=z, r=q"), "act!()")
        # An entry of a bank is a new value as well, also where it has the same fields.
        right(act("part = (; p=w, b=4.0)\nrows = Vector{typeof(part)}(undef, 1)\nrows[1] = part\nr = rows[1]\nout = r.b"), "act!(z)\nout += z.b")
        # A text of this form was built up to 0.1.98 and gave the caller's field the new value (`q.b` is 3.0 in Julia).
        refused(act("r.b = 3.0\nr = (; p=w, b=7.0)\nout = q.b + r.b", "q; r=q"), "act!(z)")
    end
    @testset "a stream" begin
        right(act("r = (; r..., counter=0)\nout = randn(r)"), "act!(rng)", (:out, :rng))
        right(act("r = (; key=n + 4, counter=n)\nout = randn(r)"), "act!(rng)", (:out, :rng))
        @test_throws "The build does not know the fields of that value, so it cannot write them there. Give the value a name of " *
            "its own" build(act("r = stream_at(n)\nout = randn(r)"), "act!(rng)", (:out,))
        right(act("r, q = q, r\nout = randn(r) + randn(q)", "r, q"), "t = (; key=n + 4, counter=n)\nact!(rng, t)", (:out,))
        refused(act("out = randn(r)\nr = (; r..., counter=0)\nout += randn(r)"), "act!(rng)")
        refused(act("r.counter = 3\nr = (; r..., key=5)\nout = randn(r)"), "act!(rng)")
    end
    # What the call itself makes has no other name.
    @testset "what the call makes" begin
        right(act("r = (; r..., b=7.0)\nout = r.b"), "act!(copy(z))")
        right(act("r = (; r..., b=7.0)\nout = r.b + sum(r.p)"), "act!((; p=w, b=x))")
        right(act("r = (; mu=7.0)\nout = r.mu"), "act!((; p=w, b=x))")
        right(act("r = (; r..., b=7.0)\nout = r.b", "; r=copy(z)"), "act!()")
    end
    # Two arguments can stand for it. In Julia each gets another value alone, and up to 0.1.98 the other one had it too.
    @testset "what the call makes for two arguments: $call" for call in ("act!((; p=w, b=x))", "z.b = 2.0\nact!(copy(z))")
        # `q` keeps what the call gave, unless a line writes into it too.
        right(act("r = (; p=y, b=4.0)\nout = q.b", "q; r=q"), call)
        refused(act("r.b = 3.0\nr = (; p=y, b=4.0)\nout = q.b", "q; r=q"), call)
        # The write is to what the call made, which `r` still stands for after the line for `q`. One that `q` reads is missed.
        right(act("r.b = 3.0\nq = (; p=y, b=4.0)\nout = r.b", "q; r=q"), call)
        @test_throws "writes `q.b` and reads `r.b` after that" build(
            act("q.b = 3.0\nq = (; p=y, b=4.0)\nout = r.b", "q; r=q"), call, (:out,))
        rows = "part = (; p=y, b=4.0)\nrows = Vector{typeof(part)}(undef, 1)\nrows[1] = part\n"
        right(act("$(rows)r = rows[1]\nout = q.b", "q; r=q"), call)
        # A write to a field reaches both, and the new value can have a name of its own.
        right(act("r.b = 3.0\nout = q.b", "q; r=q"), call)
        right(act("r.b = 3.0\nmine = (; p=y, b=4.0)\nout = q.b + mine.b", "q; r=q"), call)
        right(act("r = (; r..., b=4.0)\nout = q.b + r.b", "q; r=copy(q)"), call)
    end
    # The build holds `z` as one value here, and `q` has a copy where a line gives `r` another value.
    @testset "what the call makes for two arguments, as one value" begin
        right(act("r = (; p=y, b=4.0)\nout = q.b", "q; r=q"), "act!(copy(z))")
        right(act("r.b = 3.0\nq = (; p=y, b=4.0)\nout = r.b", "q; r=q"), "act!(copy(z))")
        @test_throws "writes `copy(z).b` and reads `r.b` after that" build(
            act("q.b = 3.0\nq = (; p=y, b=4.0)\nout = r.b", "q; r=q"), "act!(copy(z))", (:out,))
        refused(act("r.b = 3.0\nr = (; p=y, b=4.0)\nout = q.b", "q; r=q"), "act!(copy(z))")
    end
    # What the words propose.
    @testset "a name of its own, and a write into the caller's" begin
        right(act("mine = (; r..., b=7.0)\nout = mine.b"))
        right(act("copy!(r, (; r..., b=7.0))\nout = r.b"))
        right(act("r.b = 7.0\nout = r.b"))
        right(act("copy!(r, stream_at(n))\nout = randn(r)"), "act!(rng)", (:out, :rng))
    end
end

@testset "a line writes into an array that an argument holds" begin
    right(updates, body="act!(w)", outputs=(:out,); kw...) = @test gives_julias_values(body, outputs; updates, kw...)
    refused(said, updates, body="act!(w)", outputs=(:out, :w)) = @test_throws said build(updates, body, outputs)
    told = "`go!` hands the array `w` to `act!` under the name `r`"
    entry = "r[1] = 9.0\nout = sum(r)"
    lines = (entry, "r .= 2 .* r\nout = sum(r)", "r .+= 1.0\nout = sum(r)", "copy!(r, y)\nout = sum(r)",
        "if c\nr[1] = 9.0\nend\nout = sum(r)", "for i in 1:2\nr[i] += 1.0\nend\nout = sum(r)")
    @testset "and the caller has the write: $line" for line in lines
        right(act(line), "act!(w)\nout += sum(w)", (:out, :w))
        right(act(line, "; r=w"), "act!()\nout += sum(w)", (:out, :w))
    end
    @testset "and nothing else reads the argument" begin
        right(act("r[1] = 9.0"), "act!(w)\nout = sum(w)", (:out, :w))
        right(act("r[1] += 1.0\nout = r[1]"), "act!(w)\nact!(w)", (:out, :w))
        right(act("r[1] += 1.0\nout += r[1]"), "for i in 1:n\nact!(w)\nend", (:out, :w))
        right(act("w[1] = 9.0\nout = sum(w)", ""), "act!()\nout += sum(w)", (:out, :w))
    end
    # The call hands over an array that has no name in the text, and the line of the call makes a copy of it.
    @testset "an expression that shows an array" begin
        shown(a) = "writes into `$a`, which in Julia shows an array and is no copy of it, and reads `w` after that. Here the " *
            "expression has values of its own, and `w` would stay as it is. Write into `w` by its name"
        refused(shown("view(w, 1:2)"), act(entry), "act!(view(w, 1:2))\nout += sum(w)", (:out,))
        refused(shown("c ? w : y"), act(entry), "act!(c ? w : y)\nout += sum(w)", (:out,))
    end
    @testset "and an update reads it by another name" begin
        right(act("w[1] = 9.0\nout = sum(r)"), "act!(w)", (:out, :w))
        right(act("w .= 2 .* w\nout = sum(r)"), "act!(w)", (:out, :w))
        right(act("r[1] = 9.0\nout = sum(w)"), "act!(w)", (:out, :w))
        right(act("r[1] = 9.0\nout = sum(q) + sum(r)", "r, q"), "act!(w, w)", (:out, :w))
        right(act("again!(r)\nout += sum(r)") * "\nagain!(q) = begin\nq[1] = 9.0\nout = sum(q)\nend", "act!(w)", (:out, :w))
    end
    # From a line that gives one of the two names another value, they are two arrays. The update has a copy for the whole call.
    @testset "and a line gives one of the two names another value" begin
        right(act("r = 2 .* r\nr[1] = 9.0\nout = sum(r)"), "act!(w)\nout += sum(w)", (:out, :w))
        refused("$told, writes into `r`, and the caller gets `w` back. In Julia both names are one array. Here `r` is a copy, and " *
            "a write under one name does not reach the other. Use `w` in `act!` by that name alone, or hand over a copy, `copy(w)`, " *
            "where it is to stay as it is. Or let `act!` return `r`, as in `w = act!(w)`", act("r[1] = 9.0\nr = 2 .* r\nout = sum(r)"))
        refused("$told, writes into `w` and reads `r` after that", act("w[1] = 9.0\nout = sum(r)\nw = [7.0, 8.0]"))
    end
    # A named tuple that the build holds as one value, and a stream.
    @testset "a field of what the argument holds" begin
        right(act("z.b = 9.0\nout = r.b"), "act!(z)")
        right(act("out = 1.0 * r.counter\nx = randn(rng)"), "act!(rng)")
        right(act("x = randn(rng)\nout = 1.0 * r"), "act!(rng.counter)")
    end
    @testset "and nobody misses it" begin
        right(act(entry))
        right(act(entry), "act!(w)\nw = [7.0, 8.0]\nout += sum(w)")
        right(act(entry), "act!(copy(w))\nout += sum(w)")
        right(act(entry), "act!(2 .* w)\nout += sum(w)")
        right(act("r = 2 .* r\nr[1] = 9.0\nout = sum(r)"), "act!(w)\nout += sum(w)")
        right(act("r[1] = 9.0\nreturn r"), "w = act!(w)\nout = sum(w)", (:out, :w))
        right(act("out = sum(r)\nw[1] = 9.0"), "act!(w)", (:out, :w))
        right(act("w = [7.0, 8.0]\nout = sum(r)"), "act!(w)", (:out, :w))
        right(act("r[1] = 9.0\nout = sum(q) + sum(r)", "r, q"), "act!(w, copy(w))")
        right(act("out = sum(r)"), "act!(w)\nw[1] = 9.0\nout += sum(w)", (:out, :w))
    end
end

# A write to a field of a factor reaches the caller. `copy!` onto the whole of one, which Julia does not have, is a write into
# the copy that the update has.
@kernel hands_a_factor(A, B, out) = begin
    F = cholesky(Symmetric(A))
    doubles!(r) = begin
        r.factors .= 2 .* r.factors
        out = r.factors[1, 1]
    end
    replaces!(r) = begin
        copy!(r, cholesky(Symmetric(B)))
        out = r.factors[1, 1]
    end
    a_field!() = begin
        doubles!(F)
        out += F.factors[1, 1]
    end
    the_whole!() = begin
        replaces!(F)
        out += F.factors[1, 1]
    end
    nobody_reads!() = begin
        replaces!(F)
    end
end
@testset "an update writes into a factor that an argument holds" begin
    built(update) = compile_state_transition(hands_a_factor, update, (; A=[4.0 0.0; 0.0 9.0], B=[25.0 0.0; 0.0 1.0], out=0.0); outputs=(:out,))
    for (update, value) in ((:a_field!, 8.0), (:nobody_reads!, 5.0))
        @test run!(built(update)).out == transition!(prepare_julia(built(update))).out == value
    end
    @test_throws "`the_whole!` hands the value `F` to `replaces!` under the name `r`, writes into `r` and reads `F" built(:the_whole!)
end

# The two ways after a branch, and each round of a loop, start with what is known before it. They share the tables of that
# until one of them writes.
@testset "what one way through a method learns stays with it" begin
    K = ReactiveKernelMethods
    known(at) = Dict(n => Dict(d) for (n, d) in at.same if !isempty(d))
    function learned()
        at = K._Known()
        K._same!(at, :a, :b, K._SameValue(0, 1))
        K._same!(at, :b, :c, K._SameValue(0, 2))
        at
    end
    at_first = known(learned())
    for change! in (at -> K._part!(at, :a, :b), at -> K._same!(at, :a, :b, K._SameValue(1, 3)), at -> K._same!(at, :a, :d, K._SameValue(0, 4)))
        # Either of the two writes after the copy. The one that was copied has written into its tables before.
        at = learned()
        other = copy(at)
        change!(other)
        @test known(at) == at_first != known(other)
        at = learned()
        other = copy(at)
        change!(at)
        @test known(other) == at_first != known(at)
        # A copy of a copy that has written.
        third = copy(at)
        K._same!(at, :a, :e, K._SameValue(0, 5))
        @test !haskey(known(third)[:c], :e) && !haskey(get(known(third), :a, Dict()), :e)
    end
end

end
