# The functions and the held states that the texts of forms.toml call. Each text is defined in this module, and its form
# in plain Julia is evaluated here too, so both call the same functions.
module Functions

using LinearAlgebra
using ReactiveKernelMethods: @kernel
using ReactiveKernels: @traceable, random_normal
import ReactiveKernels, Random

@traceable half(a) = a / 2
@traceable less(a, b) = a < b
@traceable at(a, i) = a[i]
@traceable pair(a) = (; low=a, high=2a)
@traceable two(a) = (a, 3a)
@traceable up(a) = a .+ 1
@traceable spread(p) = p.low + 10p.high
@traceable addup(p) = p[1] + 10p[2]
@traceable choose(p, a, b) = p ? a : b
@traceable apply(f, a) = f(a)
@traceable adder(a) = b -> a + b
@traceable grid(m) = 1:m
@traceable scaler(a) = b -> a .* b
@traceable named(s, a) = s === :up ? a + 1 : a
@traceable many(a...) = +(a...)
@traceable kw_add(a; by=1.0, to=0.0) = a + by + to
@traceable kw_vec(a; by) = a .+ by
@traceable kw_way(a; way) = way === :up ? a + 1 : a
@traceable kw_fun(a; f) = f(a)
@traceable kw_opt(a; by) = isnothing(by) ? a : a + by
@traceable key_of(s) = s.key
@traceable tools(n) = (; half=half)
@traceable apply_in(r, a) = r.f(a)
double_it!(q) = 2q
const turned = (half, abs)
const PICKS = (half, abs)
# What a text takes with `$`: a line and the name of a field.
const LINES = :(lined = z + 1)
const FIELD = :low

module Mod
using ReactiveKernels: @traceable
@traceable thrice(a) = 3a
@traceable kw(a; by=1.0) = a + by
@traceable both(a) = (; low=a, high=2a)
function put!(a, p)
    a[1] = p
    a
end
end

# The held states `h` and `shelf`, and two updates that are given the whole state.
@kernel tally(total) = begin
    put_in!(p) = begin
        total = total + p
        return total
    end
end
@kernel rack(total) = begin
    scale(p; by=1.0) = begin
        return 2 * p * by
    end
end
@kernel weighed(u, t) = begin
    total = u + 10t
    set_t!(p) = begin
        t = p
    end
end
@kernel holder(u, t) = begin
    part = weighed(u, t)
    set_u!(p) = begin
        u = p
    end
end
@kernel touch!(s) = begin
    s.y = s.x + 1
end
@kernel outside!(s, f) = begin
    s.y = f(s.x)
end
@kernel tells!(s, act) = begin
    act(s.x)
    s.y = s.y + 1
end
# States that an equation of the text makes: one of a function, one that is given the whole state, and one that calls an
# update of the state that holds it.
@kernel measured(measure, q) = begin
    value = measure(q)
end
@kernel peeks(owner) = begin
    shows!() = begin
        owner.y = owner.x + 1
    end
end
@kernel walker(t; tell! = nothing) = begin
    advance!() = begin
        t += 1
        tell!(t)
    end
end

# In plain Julia a named tuple whose fields a text writes is a `Record`: the same names, and a field can be written. A
# name that is given a record has the record itself, as a name that is given an array has the array.
struct Record
    values::Dict{Symbol,Any}
    names::Vector{Symbol}
end
Record(x::NamedTuple) = Record(Dict{Symbol,Any}(n => record(v) for (n, v) in pairs(x)), collect(Symbol, keys(x)))
Record(r::Record) = r
record(x) = x
record(x::NamedTuple) = Record(x)
record(x::Vector{<:NamedTuple}) = map(record, x)
# The values of a plain run as named tuples again.
plain(x) = x
plain(r::Record) = NamedTuple{Tuple(getfield(r, :names))}(Tuple(plain(getproperty(r, n)) for n in getfield(r, :names)))
plain(x::Union{Tuple,NamedTuple}) = map(plain, x)
plain(x::Vector{<:Record}) = map(plain, x)

Base.getproperty(r::Record, n::Symbol) = getfield(r, :values)[n]
Base.propertynames(r::Record) = Tuple(getfield(r, :names))
function Base.setproperty!(r::Record, n::Symbol, v)
    n in getfield(r, :names) || error("no field $n")
    getfield(r, :values)[n] = record(v)
end
Base.convert(::Type{Record}, x::NamedTuple) = Record(x)
Base.copy(r::Record) = Record(copy(getfield(r, :values)), getfield(r, :names))
Base.copy!(a::Record, b::Record) = (merge!(getfield(a, :values), getfield(b, :values)); a)
Base.merge(a::NamedTuple, r::Record) = merge(a, NamedTuple{propertynames(r)}(Tuple(getproperty(r, n) for n in propertynames(r))))
Base.keys(r::Record) = propertynames(r)
Base.getindex(r::Record, n::Symbol) = getproperty(r, n)

# Draws from a stream that is a record: ReactiveKernels' numbers, and the counter goes on by as many.
function Random.randn(r::Record, ::Type{Float64}=Float64)
    drawn = random_normal(r.key, r.counter)
    r.counter += 1
    drawn
end
function Random.rand(r::Record)
    drawn = ReactiveKernels.random_uniform(r.key, r.counter)
    r.counter += 1
    drawn
end
function Random.rand(r::Record, range::AbstractUnitRange{<:Integer})
    drawn = range[ReactiveKernels.random_index(r.key, r.counter, length(range))]
    r.counter += 1
    drawn
end
Random.randn(r::Record, n::Integer) = [randn(r) for _ in 1:n]
Random.rand(r::Record, n::Integer) = [rand(r) for _ in 1:n]

end
