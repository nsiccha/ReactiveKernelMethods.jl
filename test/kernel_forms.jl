# Forms of an update's text that say something which another form says too (src/kernel_forms.jl). Each text is run as an update,
# in the interpreter and as compiled Julia, and in plain Julia.
module KernelForms
using Test
using ReactiveKernelMethods
using ReactiveKernelMethods: @kernel
using ReactiveKernels: @traceable

const INPUTS = (; x=[3.0, 1.0, 2.0], w=[5.0, 4.0, 6.0], M=[3.0 1.0; 2.0 4.0], r=(; low=[1.0, 2.0], high=3.0), n=2, y=0.0, z=1.0)
const STATES = Ref(0)
half(v) = v ./ 2
const FIELD = :low
function build(body, equations="")
    s = Core.eval(@__MODULE__, Meta.parse("@kernel forms_$(STATES[] += 1)($(join(keys(INPUTS), ", "))) = begin\n$equations\n" *
        "go!() = begin\n$body\nend\nend"))
    Base.invokelatest(compile_state_transition, s, :go!, INPUTS; outputs=(:x, :w, :M, :y))
end
function plain(body, equations="")
    given = Expr(:block, (:($n = $(deepcopy(v))) for (n, v) in pairs(INPUTS))...)
    Core.eval(@__MODULE__, Expr(:let, given, Meta.parse("begin\n$equations\n$body\n(; x, w, M, y)\nend")))
end
function right(body, equations="")
    s, expected = build(body, equations), plain(body, equations)
    @test run!(s) == expected
    @test transition!(prepare_julia(s)) == expected
end
# The macro's own error is around that of the build.
function refusal(body, equations="")
    try
        build(body, equations)
    catch err
        err isa LoadError && (err = err.error)
        return err isa ArgumentError ? err.msg : rethrow()
    end
    "a method was built"
end

@traceable weighted(p) = p[1] + 10p[2]
@traceable first_sum(p) = sum(p[1])
@testset "an update takes a tuple of names" begin
    right("take!((z, n))", "take!(p) = begin\ny = p[1] + p[2]\nend")
    right("take!((n, z))", "take!(p) = begin\ny = weighted(p)\nend")
    right("take!((z, y))\ny = pair[1]", "take!(p) = begin\npair = p\nend\npair = (y, z)")
    right("take!((z, n))", "take!(p) = begin\nmade = p\na = made[1]\ny = a + n\nend")
    right("take!((r, r))", "take!(p) = begin\nmade = p\na = made[1]\ny = a.high + z\nend")
    right("take!((r, n))", "take!(p) = begin\nentry = p[1]\ny = entry.high + z\nend")
    @test occursin("first, as in `entry = p[1]`, then read `entry.high`",
        refusal("take!((r, n))", "take!(p) = begin\ny = p[1].high + z\nend"))
    right("take!((z,))", "take!(p) = begin\nlocal made = p\ny = made[1]\nend")
    right("take!((n, z))", "take!(p) = begin\n(a, b) = p\ny = a + 10b\nend")
    right("take!((z, n))", "take!(p) = begin\nz = 8.0\ny = p[1] + p[2]\nend")
    right("take!((x, z))", "take!(p) = begin\nx[1] = 8.0\ny = sum(p[1])\nend")
    right("take!((x, z))", "take!(p) = begin\nmade = p\nx = 2x\ny = sum(made[1])\nend")
    # A saved tuple still refers to the same array. Reading the old array after a write would give 6 instead of 11.
    saved = "take!(p) = begin\nmade = p\nx[1] = 8.0\ny = sum(made[1])\nend"
    @test plain("take!((x, z))", saved).y == 11
    @test occursin("writes into `x`", refusal("take!((x, z))", saved))
    @test occursin("the tuple argument names `absent`", refusal("take!((absent, n, z))", "take!(p) = begin\ny = p[1] + p[2]\nend"))
end

# The entries of a tuple under a second name are the arrays and named tuples that it was made of. The build copies each, so a
# write that the other name would miss is refused. A text that is built gives Julia's values.
@testset "a tuple with two names, $name" for (name, body, equations) in (
        ("one entry", "take!((x,))", "take!(p) = begin\nmade = p\nx[1] = 8.0\ny = sum(made[1])\nend"),
        ("written in the tuple", "take!((x, z))", "take!(p) = begin\nmade = p\na = made[1]\na[1] = 8.0\ny = sum(x)\nend"),
        ("over two lines", "take!((x, z))", "take!(p) = begin\nmade = p\nother = made\nx[1] = 8.0\ny = sum(other[1])\nend"),
        ("a named tuple in it", "take!((r, z))", "take!(p) = begin\nmade = p\nr.low[1] = 8.0\na = made[1]\ny = sum(a.low)\nend"),
        ("read by a function", "take!((x, z))", "take!(p) = begin\nmade = p\nx[1] = 8.0\ny = first_sum(made)\nend"),
        ("in a loop", "take!((x, z))", "take!(p) = begin\nmade = p\nfor i in 1:n\ny += sum(made[1])\nx[1] = 8.0\nend\nend"),
        ("a tuple in a tuple", "take!(((x, z), n))", "take!(p) = begin\nmade = p\nx[1] = 8.0\ninner = made[1]\ny = sum(inner[1])\nend"),
        ("the tuple in a tuple by a name", "take!(((x, z), n))", "take!(p) = begin\ninner = p[1]\nmade = inner\nx[1] = 8.0\ny = sum(made[1])\nend"),
        ("in a field of an argument", "take!((; pair=(x, z)))", "take!(q) = begin\nmade = q.pair\nx[1] = 8.0\ny = sum(made[1])\nend"),
        ("with its named tuple", "take!((; pair=(x, z)))", "take!(q) = begin\nmade = q\nx[1] = 8.0\ny = sum(made.pair[1])\nend"),
        ("in an arm of the run", "take!((x, z))", "take!(p) = begin\nmade = p\nif z > 0\nmade = p\nelse\nmade = (w, z)\nend\nx[1] = 8.0\ny = sum(made[1])\nend"),
        ("written in an arm", "take!((x, z))", "take!(p) = begin\nmade = p\nif z > 0\nx[1] = 8.0\nend\ny = sum(made[1])\nend"),
        ("in an arm of the build", "take!((x, z))", "take!(p) = begin\nif length(x) > 2\nmade = p\nelse\nmade = (w, z)\nend\nx[1] = 8.0\ny = sum(made[1])\nend"),
        ("its entries in a loop over `zip`", "take!((x, w))", "take!(p) = begin\nmade = p\nfor (v,) in zip(made)\nx[1] = 8.0\ny += sum(v)\nend\nend"),
        ("an entry in a loop over `zip`", "take!((x, w))", "take!(p) = begin\nfor (v,) in zip(p)\nmade = v\nx[1] = 8.0\ny += sum(made)\nend\nend"),
        ("made in a loop over `zip`", "take!((x, w))", "take!(p) = begin\nfor (v,) in zip(p)\nmade = (v, z)\nx[1] = 8.0\ny += sum(made[1])\nend\nend"),
        ("made by the line", "pair = (x, z)\nx[1] = 8.0\ny = sum(pair[1])", ""),
        ("in a named tuple", "q = (; pair=(x, z))\nx[1] = 8.0\ny = sum(q.pair[1])", ""))
    said = refusal(body, equations)
    said == "a method was built" ? right(body, equations) : @test occursin("writes into `", said)
end
@testset "a tuple with two names is right, $name" for (name, body, equations) in (
        ("read before the write", "take!((x, z))", "take!(p) = begin\nmade = p\ny = sum(made[1])\nx[1] = 8.0\nend"),
        ("another array written", "take!((x, z))", "take!(p) = begin\nmade = p\nw[1] = 8.0\ny = sum(made[1])\nend"),
        ("numbers", "take!((n, z))", "take!(p) = begin\nmade = p\nx[1] = 8.0\ny = made[1] + made[2]\nend"),
        ("a copy in the tuple", "a = copy(x)\ntake!((a, z))", "take!(p) = begin\nmade = p\nx[1] = 8.0\ny = sum(made[1])\nend"),
        ("new entries of a `map`", "take!((x, w))", "doubled(v) = begin\nreturn 2 .* v\nend\ntake!(p) = begin\n" *
            "made = map(v -> doubled(v), p)\nx[1] = 8.0\ny = sum(made[1]) + sum(made[2])\nend"),
        ("another array for the entry", "take!((x, z))", "take!(p) = begin\nmade = p\nx = 2x\nx[1] = 8.0\ny = sum(made[1])\nend"),
        ("another value for the name", "take!((x, z))", "take!(p) = begin\nmade = p\nmade = (w, z)\nx[1] = 8.0\ny = sum(made[1])\nend"))
    right(body, equations)
end
@testset "the words for a tuple with two names" begin
    said = refusal("take!((x, z))", "take!(p) = begin\nmade = p\nx[1] = 8.0\ny = sum(made[1])\nend")
    @test occursin("`take!` gives the tuple `p` a second name, `made`, writes into `x`", said)
    @test occursin("and reads `made[1]` after that", said)
    @test occursin("make the tuple with a copy, `copy(x)`", said)
end

@testset "Julia's own macros in an update: $body" for body in ("y = (@inbounds w[2]) + 1", "@inbounds y = w[2]", "@inbounds w[2] = 9.0",
        "@inbounds for i in 1:2\ny += w[i]\nend", "@inbounds begin\nw[2] = 9.0\ny = w[2]\nend", "if (@inbounds w[2]) > 1\ny = 7.0\nend",
        "@inbounds for i in eachindex(w)\n@inbounds w[i] = x[i]\nend", "y = sum(map(e -> (@inbounds w[2]) * e, x))",
        "y = sum(@view w[1:2])", "y = z * (@view w[1:2])[2]", "y = sum(@view w[2:end])", "y = sum(@view w[begin:end-1])",
        "y = sum(@view M[end, :])", "y = sum(@view M[:, n])", "y = sum(@view r.low[1:1])", "y = sum(@view (w .+ x)[2:end])",
        "y = sum(@view w[w[1] > 1 ? (1:2) : (1:3)])", "y = sum(e for e in @view w[1:2])", "y = sum(sum(@view M[:, i]) for i in 1:2)",
        "for i in 1:2\ny += sum(@view M[i, :])\nend", "y = sum(half(@view w[1:2]))", "y = sum(Base.@view w[1:2])",
        "y = sum(@. 2w + x)", "w .= (@. 2w + x)", "w = @. 2w + x", "@. w = 2w + x", "@. w += x", "y = (@. 2w + x)[2]",
        "y = sum(@. ifelse(w > 4.5, w, x))", "y = sum(@. \$sum(w) + x)", "w = @.(2w + half(x))",
        "y = @fastmath z + w[1]", "@fastmath y += z", "y = @evalpoly z 1.0 2.0")
    right(body)
end
@testset "Julia's own macros in an equation: $equation" for (equation, line) in ("b = @. 2x + w" => "y = sum(b)",
        "b = sum(@. 2x + w)" => "y = b", "b = sum(@view x[1:2])" => "y = b", "b = sum(@view x[2:end])" => "y = b",
        "b = @inbounds x[2]" => "y = b", "b = z + @inbounds(x[2])" => "y = b", "b = @fastmath z + z" => "y = b",
        "b = @evalpoly z 1.0 2.0" => "y = b")
    right(line, equation)
end
@testset "a function of the state with a macro in it: $f" for (f, call) in ("helper(v) = v + @inbounds x[2]" => "helper(z)",
        "helper(v) = @. 2v + 1" => "sum(helper(x))", "helper(v) = sum(@view v[2:end])" => "helper(x)")
    right("y = $call", f)
end
@testset "another macro in an expression is refused by its name: $macro_name" for (macro_name, line) in ("@views" => "y = sum(@views w[1:2])",
        "@raw_str" => "y = length(raw\"abc\") + z", "@something" => "y = @something(nothing, z)", "@assert" => "y = @assert z > 0")
    @test startswith(refusal(line), "a kernel update cannot use `$macro_name` in an expression; write out what the macro makes of its text, or " *
        "call a function of your own that uses it")
end
@testset "a macro of the module with the name of Julia's is not Julia's" begin
    other = Module()
    Core.eval(other, :(using ReactiveKernelMethods: @kernel))
    Core.eval(other, :(macro inbounds(x) esc(:(2 * $x)) end))
    said = try
        Core.eval(other, Meta.parse("@kernel its_own(w, y) = begin\ngo!() = begin\ny = 1.0 + @inbounds(w[2])\nend\nend")); "read"
    catch err
        sprint(showerror, err isa LoadError ? err.error : err)
    end
    @test occursin("cannot use `@inbounds` in an expression", said)
end
@testset "the end of an array: $body" for body in ("y = w[end]", "y = w[begin]", "y = w[end-1]", "y = sum(w[2:end])", "y = M[end, 1]",
        "y = sum(M[:, end])", "y = r.low[end]", "y = w[M[end] > 1 ? 1 : 2]", "y = (2 .* w)[end]", "y = sum((x, w)[end])",
        "w[end] = 9.0", "w[end] += x[1]", "w[end-1] = w[end]", "M[:, end] .= 0.0", "for i in 1:n\nw[end] += i\nend",
        "y = sum(map(v -> v[end], (x, w)))", "y = sum(map(i -> w[end] * i, x))", "y = sum(v[end] for v in (x, w))",
        "y = let v = w; v[end] end", "y = sum(w[i] for i in 1:n if w[end] > i)")
    right(body)
end
# The brackets of q introduce their own end. A call to getindex inside the brackets of w keeps the end of w.
const NESTED_INDEX = quote
    go!() = begin
        a = w[end - 1]
        b = w[getindex(q, end - 1)]
        c = w[q[end - 1]]
        d = w[begin + 1]
        e = w[getindex(q, begin + 1)]
        f = w[q[begin + 1]]
    end
end
@eval @kernel nested_index(w, q, a, b, c, d, e, f) = begin
    $(NESTED_INDEX.args...)
end
@eval function julia_nested_index(w, q, a, b, c, d, e, f)
    $(NESTED_INDEX.args...)
    go!()
    (; a, b, c, d, e, f)
end
@testset "the brackets that own begin and end" begin
    inputs = (; w=[0.1, 0.2, 0.3, 0.4, 0.5, 0.6], q=[1, 2, 3, 4, 5, 6, 1, 1], a=0.0, b=0.0, c=0.0, d=0.0, e=0.0, f=0.0)
    expected = julia_nested_index(values(inputs)...)
    @test values(expected) == (0.5, 0.5, 0.1, 0.2, 0.2, 0.2)
    s = compile_state_transition(nested_index, :go!, inputs; outputs=keys(expected))
    @test run!(s) == expected
    @test transition!(prepare_julia(s)) == expected
    # Julia's ordinary vectors both start at 1. Check the array used to find the start as well.
    spelled(x) = ReactiveKernelMethods._forms_written_out(x, @__MODULE__)
    @test spelled(:(w[getindex(q, begin + 1)])) == :(w[getindex(q, $(GlobalRef(Base, :firstindex))(w) + 1)])
    @test spelled(:(w[q[begin + 1]])) == :(w[q[$(GlobalRef(Base, :firstindex))(q) + 1]])
end

@testset "the end of an array in a function of the state" begin
    right("y = last_of(w)", "last_of(v) = v[end]")
    right("y = b", "b = sum(w[2:end])")
end
# Julia reads a `$` in a quote alone. The text says the same as the one beside it.
@testset "what the module has under a name: $body" for (body, same) in ("y = sum(\$half(x))" => "y = sum(half(x))", "w = \$half.(x)" => "w = half.(x)",
        "y = sum(r.\$FIELD)" => "y = sum(r.low)", "y = \$sum(r.\$FIELD)" => "y = sum(r.low)", "y = \$Float64(n)" => "y = Float64(n)")
    s, expected = build(body), plain(same)
    @test run!(s) == expected && transition!(prepare_julia(s)) == expected
end
@testset "a splice of what the module does not have: $line" for (line, words) in ("y = \$unknown(x)" => "`\$unknown(x)`; `unknown` is no name of ",
        "y = r.\$unknown" => "`r.\$unknown`; `unknown` is no name of ", "y = r.\$half" => "`r.\$half`; `half` has another kind of value in ",
        "y = \$FIELD(x)" => "`\$FIELD(x)`; `FIELD` has another kind of value in ")
    @test startswith(refusal(line), "a kernel update cannot use " * words * "the module `KernelForms`. ")
end
@testset "a place that no name says, with an end" begin
    @test startswith(refusal("(n > 1 ? w : x)[end] = 1.0"), "a kernel update cannot use `(n > 1 ? w : x)[end]` on the left side; say the index")
end
# The words show the author's text, and not what the macro became.
@testset "a refusal says the view as an author does" begin
    @test occursin("no shape for the result of `v = view(w, 1:2)`", refusal("v = @view w[1:2]\ny = sum(v)"))
    @test occursin("no shape for the result of `v = half(w[1:2])`", refusal("v = \$half(w[1:2])\ny = sum(v)"))
    @test startswith(refusal("y = (n > 1 ? abs : exp)(\$sum(x))"), "the function that `(n > 1 ? abs : exp)(sum(x))` calls is computed from `n`")
    said = refusal("v = @view w[1:2]\nw[1] = 9.0\ny = sum(v)")
    @test startswith(said, "a line gives `v` the value `")
    @test !occursin("Base.", first(split(said, ", which in Julia")))
end
@test startswith(refusal("y = sum(@view x[(1,)..., end])"), "a kernel update cannot use `end` beside a splatted index; say which index each entry is")

@testset "the same expression in two positions" begin
    # Julia's let is a known value on the right, but it has not been checked inside a subscript.
    right("y = let i = n; w[i] end")
    said = refusal("y = w[let i = n; i end]")
    @test occursin("as an index on line", said)
    @test occursin("let i = n", said)
    @test occursin("give it a name", said)
    @test occursin("order of reads and writes", said)
    right("j = let i = n; i end\ny = w[j]")
    right("y = w[getindex((1, 2, 3), end)]")
    right("y = w[getindex((1, 2, 3), begin)]")
end

@testset "states and free updates check the author's syntax" begin
    expand(s) = macroexpand(@__MODULE__, Meta.parse("@kernel " * s); recursive=false)
    for text in ("step!(w, n, y) = begin y = w[let i = n; i end] end",
            "state(w, n, y) = begin t = w[let i = n; i end]; go!() = (y = t) end",
            "state(w, n, y; j=w[let i = n; i end]) = begin go!() = (y = j) end",
            "state(w, n, y) = begin value() = w[let i = n; i end]; go!() = (y = value()) end")
        @test_throws "as an index on line 1" expand(text)
    end
    @test_throws "as a function argument" expand("step!(n, y) = begin y = sum(Float64[i for i in 1:n]) end")
    # Keep a more specific diagnostic, even for syntax missing from the list.
    @test_throws "cannot use `global y = n`; a kernel gives a value to its own names, and to none of the module" expand(
        "step!(n, y) = begin global y = n end")
    # A pure kernel goes directly to ReactiveKernels.
    pure = expand("sample(w, n) = w[let i = n; i end]")
    @test Meta.isexpr(pure, :macrocall) && first(pure.args) == GlobalRef(ReactiveKernelMethods.ReactiveKernels, Symbol("@kernel"))
end

# Safeguard the whole set of known successes without building thousands of methods. The run of
# test/against_julia.jl separately checks values in a sample on the available execution routes.
include(joinpath(@__DIR__, "against_julia", "texts.jl"))
@testset "every recorded success has known syntax" begin
    R = ReactiveKernelMethods
    missing = String[]
    checked = 0
    for (place, kind) in Texts.forms()
        letters = get(Texts.OUTCOMES, (place, kind), "")
        for t in Texts.texts(place, kind)
            get(letters, t.number, '.') in ('R', 'r', 'j') || continue
            body = R._kr_semicolons(Meta.parse(Texts.whole(t).text))
            parts = Pair{Symbol,Any}[((R._kr_method(x) ? :method : :equation) => x) for x in R._statements(body)]
            pushfirst!(parts, :signature => R._kr_semicolons(Meta.parse("sample($(t.head))")))
            try
                R._check_kernel_forms(parts, nothing)
            catch e
                e isa ArgumentError || rethrow()
                push!(missing, "$(Texts.title(t)) – $(e.msg)")
            end
            checked += 1
        end
    end
    @test checked > 0
    @test isempty(missing)
end
end
