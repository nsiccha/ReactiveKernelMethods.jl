# Runs the texts of texts.jl by the package and in plain Julia, and says of each how the two compare.
#
# A text goes three routes: the interpreter (`run!`), compiled Julia (`prepare_julia`) and the emitted JAX module under
# `jit`. On each it is
#   right   every output has the value of plain Julia,
#   wrong   an output has another value, and nothing said so,
#   stops   an error: the text is refused where it is defined or built, or the route cannot take it,
#   untold  no verdict, since the comparison itself cannot hand the values to the route.
module Compare

using ReactiveKernelMethods
using ..Texts: Texts, Text
using ..Functions: Functions, Record

struct Outcome
    verdict::Symbol
    words::String      # the values, or what the error says
    seconds::Float64   # of the CPU, for the route alone
end

struct Case
    text::Text
    expected::Any                    # the outputs in plain Julia, or what its error says
    routes::Dict{Symbol,Outcome}     # `:build` alone where the text is not built
    seconds::Dict{Symbol,Float64}    # of the parts that belong to no route: `:plain`, `:define`, `:build`
end
const ROUTES = (:interpreter, :julia, :jax)

# Seconds of the CPU that this process has used. The hosts are shared, and the clock on the wall says little there.
cpu() = ccall(:clock, Clong, ()) / 1_000_000
# The value of `f`, with its seconds in `seconds[part]`, also where it stops.
function timed(f, seconds, part)
    t = cpu()
    try
        f()
    finally
        seconds[part] = cpu() - t
    end
end

short(x; most=300) = first(replace(x, r"\s+" => " "), most)
function said(err)
    while err isa LoadError
        err = err.error
    end
    string(nameof(typeof(err)), ": ", short(sprint(showerror, err)))
end
shown(x) = short(sprint(show, x; context=:compact => true))

# ---- The text in plain Julia ---------------------------------------------

# `$half` is `half`: the text stands in the module of the functions. In a string Julia itself reads the `$`.
given(x) = x
given(x::Expr) = x.head === :$ ? given(only(x.args)) : Expr(x.head, map(given, x.args)...)
# A named tuple that a text writes out is a record, but not on the left side of `=`.
records(x) = x
function records(x::Expr)
    Meta.isexpr(x, :tuple, 1) && Meta.isexpr(x.args[1], :parameters) &&
        return Expr(:call, Record, Expr(:tuple, Expr(:parameters, map(records, x.args[1].args)...)))
    if x.head in (:(=), :->)
        left = Meta.isexpr(x.args[1], (:ref, :.)) ? records(x.args[1]) : x.args[1]
        return Expr(x.head, left, map(records, x.args[2:end])...)
    end
    Expr(x.head, map(records, x.args)...)
end

# The arguments of the state: the inputs, and those of the text's own head, which may have one of them there.
function arguments(whole)
    own = strip(whole.head, [';', ' '])
    rest = [string(n) for n in keys(whole.inputs) if !Texts.names(own, string(n))]
    isempty(own) ? join(rest, ", ") : join(rest, ", ") * (startswith(whole.head, ";") ? "; " : ", ") * own
end

function in_plain_julia(text::Text)
    whole = Texts.whole(text; plain=true)
    keyword = startswith(whole.head, ";")
    own = [n for n in keys(whole.inputs) if keyword && Texts.names(whole.head, string(n))]
    f = Core.eval(Functions, records(given(Meta.parse("($(arguments(whole)),) -> $(whole.text)"))))
    inputs = map(x -> Functions.record(deepcopy(x)), whole.inputs)
    positional = Base.structdiff(inputs, NamedTuple{Tuple(own)})
    Functions.plain(Base.invokelatest(f, values(positional)...; NamedTuple{Tuple(own)}(inputs)...))
end

function by_hand(text::Text, julia)
    whole = Texts.whole(text)
    Tuple(get(julia, string(n), whole.inputs[n]) for n in whole.outputs)
end

# ---- The text by the package ---------------------------------------------

const DEFINED = Ref(0)
function defined(whole)
    name = Symbol(:state_, DEFINED[] += 1)
    Core.eval(Functions, Meta.parse("@kernel $name($(arguments(whole))) = $(whole.text)"))
    getfield(Functions, name)
end
built(state, whole) = compile_state_transition(state, :go!, deepcopy(whole.inputs); outputs=whole.outputs)

# What a module is called with: the inputs, and after them the arrays that the text itself makes without values, as
# `Vector{typeof(x)}(undef, n)`. The module has them from its caller, and they can hold anything.
entry(s, whole) = Tuple(get(whole.inputs, n, x) for (n, x) in pairs(s.inputs))

agrees(a::Number, b::Number) = isequal(a, b) || isapprox(a, b; rtol=1e-12, atol=1e-13)
agrees(a::AbstractArray, b::AbstractArray) = size(a) == size(b) && all(map(agrees, a, b))
agrees(a::NamedTuple, b::NamedTuple) = keys(a) == keys(b) && all(map(agrees, values(a), values(b)))
agrees(a::Tuple, b::Tuple) = length(a) == length(b) && all(map(agrees, a, b))
agrees(a::Base.RefValue, b::Base.RefValue) = agrees(a[], b[])
agrees(a, b) = isequal(a, b)

# One route of the text: `f` gives the outputs.
function outcome(f, expected)
    t = cpu()
    try
        actual = Tuple(Base.invokelatest(f))
        Outcome(agrees(actual, expected) ? :right : :wrong, shown(actual), cpu() - t)
    catch err
        err isa InterruptException && rethrow()
        Outcome(:stops, said(err), cpu() - t)
    end
end

# The text on every route but JAX, whose modules run together at the end (`run_jax!`): each is written to `dir`.
# `julia` has the outputs that differ from the inputs, for a text that plain Julia does not have.
function compare(text::Text; routes=ROUTES, dir=nothing, name="", julia=nothing)
    seconds, found = Dict{Symbol,Float64}(), Dict{Symbol,Outcome}()
    expected = timed(seconds, :plain) do
        try
            isnothing(julia) ? in_plain_julia(text) : by_hand(text, julia)
        catch err
            said(err)
        end
    end
    case = Case(text, expected, found, seconds)
    expected isa String && return case
    whole = Texts.whole(text)
    s = try
        state = timed(() -> defined(whole), seconds, :define)
        timed(() -> Base.invokelatest(built, state, whole), seconds, :build)
    catch err
        err isa InterruptException && rethrow()
        found[:build] = Outcome(:stops, said(err), 0.0)
        return case
    end
    :interpreter in routes && (found[:interpreter] = outcome(() -> values(run!(s)), expected))
    :julia in routes && (found[:julia] = outcome(() -> values(transition!(prepare_julia(s))), expected))
    if :jax in routes
        t = cpu()
        found[:jax] = try
            write(joinpath(dir, name * ".py"), Base.invokelatest(jax_source, s))
            took = cpu() - t
            try
                write(joinpath(dir, name * ".case"), "($(python(entry(s, whole))), $(python_output(expected)))")
                Outcome(:written, name, took)
            catch err
                Outcome(:untold, said(err), took)
            end
        catch err
            err isa InterruptException && rethrow()
            Outcome(:stops, said(err), cpu() - t)
        end
    end
    case
end

# ---- JAX -----------------------------------------------------------------

python(x::Bool) = x ? "True" : "False"
python(x::Integer) = "np.int64($x)"
python(x::AbstractIrrational) = python(Float64(x))
python(x::AbstractFloat) = "np.float64($(isfinite(x) ? repr(Float64(x)) : "'$(lowercase(string(x)))'"))"
python(x::Union{Tuple,NamedTuple}) = "(" * join((python(v) * "," for v in values(x)), " ") * ")"
python(x::AbstractVector) = "np.array([$(join(map(python, x), ", "))])"
python(x::AbstractMatrix) = "np.array([$(join(map(python, eachrow(x)), ", "))])"
python(::Nothing) = "None"
# An array of named tuples is a named tuple of arrays there.
python(x::AbstractVector{<:NamedTuple}) = python(NamedTuple{keys(first(x))}(Tuple(stacked(map(e -> e[n], x)) for n in keys(first(x)))))
stacked(x::AbstractVector{<:AbstractArray}) = permutedims(stack(x))
stacked(x) = x
python(x) = throw(ArgumentError("a $(typeof(x)) is no value for JAX"))
# A module gives a tuple of the outputs, and each named tuple among them as a dictionary.
python_output(x) = python(x)
python_output(x::Tuple) = "(" * join((python_output(v) * "," for v in x), " ") * ")"
python_output(x::NamedTuple) = "{" * join(("\"$k\": $(python_output(v))" for (k, v) in pairs(x)), ", ") * "}"

# Runs the modules that `compare` wrote to `dir`, all in one process of Python.
function run_jax!(cases, dir; python_command=ENV["RK_JAX_PYTHON"])
    waiting = Dict(c.routes[:jax].words => c for c in cases if haskey(c.routes, :jax) && c.routes[:jax].verdict === :written)
    isempty(waiting) && return 0.0
    table = joinpath(dir, "outcomes.tsv")
    run(`$python_command $(joinpath(@__DIR__, "compare_jax.py")) $dir $table`)
    startup = 0.0
    for row in eachline(table)
        name, verdict, seconds, words = split(row, '\t')
        name == "startup" && (startup = parse(Float64, seconds); continue)
        case = pop!(waiting, name)
        case.routes[:jax] = Outcome(Symbol(verdict), String(words), case.routes[:jax].seconds + parse(Float64, seconds))
    end
    isempty(waiting) || error("no outcome of JAX for $(join(sort!(collect(keys(waiting))), ", "))")
    startup
end

end
