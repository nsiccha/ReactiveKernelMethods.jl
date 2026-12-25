using ReactiveKernelMethods, Test

# The package image holds compiled code: the builders of a method, of its resolved
# program and of its texts. A method that another package defines for its own type
# drops every cached function that called the same Base function on a value
# inference could not type, and the session compiles it again. JSON 1.14 does this
# with one `foreach` method; a first JAX text of NUTS then took 18 s where the image
# alone needed 3 s. A test that has such a package loaded cannot see what loading it
# drops. A fresh process here loads the image alone and defines each shape for a
# fresh type. ReactiveKernels' `test/test_image_invalidation.jl` does the same for
# its image; the shapes for Base are its.
#
# The compiler's record of what a definition drops names each function once, under
# the first call that reached it, and a function that an earlier shape dropped is
# missing from the later ones. The probe therefore reads the callers of every
# compiled function before anything is dropped and follows them from the calls each
# new method matches. That gives every call a function of this package makes into a
# dropped one, in any order of loading. The record is kept as the check: it must
# name no function of this package that the callers did not lead to.
#
# A function of this package fails the test when it makes a matched call itself or
# reaches one through Base and the standard libraries alone: those are this
# package's to repair. One that is dropped through another package is printed and
# counted, and the repair is that package's.
#
# The result depends on what the image holds. `test/precompile_consumer/runtests.jl`
# runs this file once more where the package's precompile workload is on.
const _IMAGE_PROBE = raw"""
using ReactiveKernelMethods
const RKM = ReactiveKernelMethods
const MI = Core.MethodInstance
owner(mi) = Base.moduleroot(mi.def.module)
standard(m) = m === Base || m === Core || (d = pkgdir(m); d !== nothing && startswith(d, Sys.STDLIB))
place(mi) = string(mi.def.name, " (", basename(string(mi.def.file)), ":", mi.def.line, ")")
signature(mi) = first(replace(string(mi.specTypes), "ReactiveKernelMethods." => ""), 240)
specializations(m) = MI[mi for mi in Base.specializations(m) if mi isa MI]
# The compiled callers of a compiled function. A caller through `invoke` is listed
# after the signature it named.
callers(mi) = isdefined(mi, :backedges) ? MI[x for x in mi.backedges if x isa MI && x.def isa Method] : MI[]
table(f) = typeof(f).name.mt
struct GuardMatrix <: AbstractMatrix{Float64} end
struct GuardVector <: AbstractVector{Float64} end
struct GuardValue end
struct GuardTag end
guard_predicate(x::Int) = x > 0
# Positive control: a function of this package that calls `guard_predicate` on a
# value of unknown type, compiled here.
Core.eval(RKM, :(_image_probe_control(f, values::Vector{Any}) = f(values[1])))
Base.invokelatest(RKM._image_probe_control, guard_predicate, Any[1, 2])
const RGF = RKM.RuntimeGeneratedFunctions
shapes = Any[
    "control" => guard_predicate => :(guard_predicate(::GuardValue) = false),
    "JSON foreach" => foreach => :(Base.foreach(f, ::GuardValue) = nothing),
    "JSON lastindex" => lastindex => :(Base.lastindex(::GuardValue) = 0),
    "SparseArrays _any" => Base._any => :(Base._any(f, ::GuardMatrix, ::Colon) = false),
    "SparseArrays _all" => Base._all => :(Base._all(f, ::GuardMatrix, ::Colon) = true),
    "SparseArrays resize!" => resize! => :(Base.resize!(x::GuardVector, l) = x),
    "SparseArrays eltype" => eltype => :(Base.eltype(::GuardVector) = Float64),
    "LLVM convert(Ptr)" => convert => :(Base.convert(::Type{Ptr{T}}, ::GuardValue) where {T} = Ptr{T}(0)),
    "LLVM convert(String)" => convert => :(Base.convert(::Type{String}, ::GuardValue) = ""),
    "StaticArrays convert(Array)" => convert =>
        :(Base.convert(::Type{Array{T,N}}, ::GuardValue) where {T,N} =
            Array{T,N}(undef, ntuple(_ -> 0, N))),
    "CategoricalArrays convert" => convert =>
        :(Base.convert(::Type{S}, ::GuardValue) where
            {S<:Union{AbstractChar,AbstractString,Number}} = error("no value")),
    "CategoricalArrays similar" => similar =>
        :(Base.similar(A::Vector, ::Type{GuardValue}, d::NTuple{N,Int} = size(A)) where {N} =
            error("no value")),
    "DataStructures zip" => zip => :(Base.zip(a::GuardValue, b::GuardValue...) = a),
    "SparseArrays vcat" => vcat =>
        :(Base.vcat(a::Union{GuardMatrix,GuardVector}, b::Union{GuardMatrix,GuardVector}...) = a),
    "OrderedCollections merge" => merge => :(Base.merge(a::GuardValue, b...) = a),
    # Each package that caches generated functions adds a method like this one.
    "RuntimeGeneratedFunctions tag" => RGF.generated_callfunc =>
        :(RGF.generated_callfunc(f::RGF.RuntimeGeneratedFunction{A,GuardTag,B,C}, args...) where
            {A,B,C} = nothing),
]
# Before anything is dropped: the calls that matched no method fully, by function,
# and the callers of everything that can be reached from a method of a shape.
const unmatched = IdDict{Any,Vector{Any}}()
const before = IdDict{Any,Vector{Method}}()
const pristine = IdDict{MI,Vector{MI}}()
let queue = MI[]
    for (_, (f, _)) in shapes
        haskey(before, f) && continue
        before[f] = collect(methods(f))
        unmatched[f] = isdefined(table(f), :backedges) ? copy(table(f).backedges) : Any[]
        append!(queue, (x for x in unmatched[f] if x isa MI && x.def isa Method))
        foreach(m -> append!(queue, specializations(m)), before[f])
    end
    while !isempty(queue)
        mi = pop!(queue)
        haskey(pristine, mi) && continue
        pristine[mi] = callers(mi)
        append!(queue, pristine[mi])
    end
end
# The functions that made a call the method with the signature `type` matches, by
# the compiler's rule: a call that no method covered, or one that an existing
# method covered which is not more specific than the new one.
function matched_calls(f, type)
    old = filter(m -> typeintersect(m.sig, type) !== Union{}, before[f])
    made = MI[]
    edges = unmatched[f]
    for i in 1:2:length(edges)-1
        caller = edges[i+1]
        caller isa MI && caller.def isa Method || continue
        common = typeintersect(edges[i], type)
        common === Union{} && continue
        any(m -> common <: m.sig && !Base.morespecific(type, m.sig), old) || push!(made, caller)
    end
    for m in old
        Base.morespecific(m.sig, type) && continue
        for mi in specializations(m)
            common = typeintersect(type, typeintersect(m.sig, mi.specTypes))
            common === Union{} && continue
            any(other -> other !== m && common <: other.sig && Base.morespecific(other.sig, type), old) && continue
            append!(made, get(pristine, mi, MI[]))
        end
    end
    made
end
# What is dropped with them: every caller, and the callers of those.
function dropped_with(made)
    reached = Base.IdSet{MI}()
    queue = copy(made)
    while !isempty(queue)
        mi = pop!(queue)
        mi in reached && continue
        push!(reached, mi)
        append!(queue, get(pristine, mi, MI[]))
    end
    reached
end
# The calls this package makes into what is dropped. Its own: a matched call, or a
# call of a function of Base or a standard library that leads to one through such
# functions alone. Through another package: any other call of a dropped function
# that is not this package's.
function calls_into(made, reached)
    own = Dict{String,Set{String}}()
    through = Dict{String,Int}()
    origin = IdDict{MI,MI}()
    queue = MI[]
    for mi in made
        if owner(mi) === RKM
            push!(get!(Set{String}, own, place(mi)), "makes the call, as " * signature(mi))
        elseif standard(owner(mi)) && !haskey(origin, mi)
            origin[mi] = mi
            push!(queue, mi)
        end
    end
    while !isempty(queue)
        callee = pop!(queue)
        for caller in get(pristine, callee, MI[])
            if owner(caller) === RKM
                push!(get!(Set{String}, own, place(caller)), string("calls ", nameof(owner(callee)), ": ",
                    signature(callee), callee === origin[callee] ? ", which makes the call" :
                    string(", and through it ", nameof(owner(origin[callee])), ": ", place(origin[callee]))))
            elseif standard(owner(caller)) && !haskey(origin, caller)
                origin[caller] = origin[callee]
                push!(queue, caller)
            end
        end
    end
    for callee in reached
        (owner(callee) === RKM || haskey(origin, callee)) && continue
        n = count(caller -> owner(caller) === RKM, get(pristine, callee, MI[]))
        n == 0 && continue
        text = string(nameof(owner(callee)), ": ", place(callee))
        through[text] = get(through, text, 0) + n
    end
    (; own, through)
end
for (name, (f, definition)) in shapes
    record = ccall(:jl_debug_method_invalidation, Any, (Cint,), 1)
    try
        Core.eval(Main, definition)
    finally
        ccall(:jl_debug_method_invalidation, Any, (Cint,), 0)
    end
    recorded = Base.IdSet{MI}()
    foreach(x -> x isa MI && x.def isa Method && owner(x) === RKM && push!(recorded, x), record)
    made = MI[]
    for m in methods(f)
        any(old -> old === m, before[f]) || append!(made, matched_calls(f, m.sig))
    end
    reached = dropped_with(made)
    (; own, through) = calls_into(made, reached)
    # SHAPE, name, this package's functions in the record, of those not reached,
    # this package's functions reached, its own calls, its calls through others.
    println(join(("SHAPE", name, length(recorded), count(mi -> !(mi in reached), recorded),
        count(mi -> owner(mi) === RKM, reached), sum(length, values(own); init=0), sum(values(through); init=0)), '\t'))
    for text in sort!(collect(keys(own))), how in sort!(collect(own[text]))
        println("OWN\t", name, "\t", text, " ", how)
    end
    name == "control" && continue
    for text in sort!(collect(keys(through)))
        println("THROUGH\t", name, "\t", text, "\t", through[text])
    end
    direct = sort!(unique!([string(nameof(owner(mi)), ": ", place(mi)) for mi in made
        if !standard(owner(mi)) && owner(mi) !== RKM && mi in reached]))
    foreach(text -> println("DIRECT\t", name, "\t", text), direct)
end
println("WORKLOAD\t", RKM._NUTS_WORKLOAD[])
"""

function image_invalidation_probe()
    command = `$(Base.julia_cmd()) --startup-file=no --project=$(Base.active_project()) -e $_IMAGE_PROBE`
    shapes = Dict{String,NTuple{5,Int}}()
    own, through, direct, workload = String[], String[], String[], "unknown"
    for line in eachline(pipeline(command; stderr = stderr))
        fields = split(line, '\t')
        if fields[1] == "SHAPE"
            shapes[fields[2]] = Tuple(parse.(Int, fields[3:7]))
        elseif fields[1] == "OWN"
            push!(own, string(fields[2], ": ", fields[3]))
        elseif fields[1] == "THROUGH"
            push!(through, string(fields[2], ": ", fields[4], " through ", fields[3]))
        elseif fields[1] == "DIRECT"
            push!(direct, string(fields[2], ": ", fields[3]))
        elseif fields[1] == "WORKLOAD"
            workload = fields[2]
        end
    end
    (; shapes, own, through, direct, workload)
end

# This reads the compiled callers as Julia 1.10 keeps them.
if VERSION < v"1.11-"
@testset "other packages' methods drop no code of this package's making from the image" begin
    (; shapes, own, through, direct, workload) = image_invalidation_probe()
    others = filter(!=("control") ∘ first, shapes)
    println("=== IMAGE INVALIDATION nuts_workload=", workload, " shapes=", length(shapes),
        " functions_dropped=", sum(s -> s[3], values(others); init=0),
        " own_calls=", sum(s -> s[4], values(others); init=0),
        " calls_through_other_packages=", sum(s -> s[5], values(others); init=0))
    for name in sort!(collect(keys(shapes)))
        recorded, unreached, reached, mine, theirs = shapes[name]
        println("=== SHAPE ", name, ": recorded=", recorded, " not_reached=", unreached, " dropped=", reached,
            " own_calls=", mine, " calls_through_other_packages=", theirs)
    end
    foreach(text -> println("=== OWN ", text), own)
    foreach(text -> println("=== THROUGH ", text), through)
    foreach(text -> println("=== MADE THE CALL ", text), direct)
    @test length(shapes) == 16
    # The probe sees a call of this package's own making: in the compiler's record
    # and by the callers.
    control = get(shapes, "control", (0, 0, 0, 0, 0))
    @test control[1] > 0
    @test control[4] > 0
    @test any(startswith("control: _image_probe_control"), own)
    for (name, shape) in shapes
        # The callers lead to every function of this package in the record.
        @test (name, shape[2]) == (name, 0)
        name == "control" && continue
        @test (name, shape[4]) == (name, 0)
    end
end
else
# Julia 1.11 and later keep these records in another form, which this file does not read. The
# set says so there and holds nothing: whether the same is true on those versions is not known.
@testset "other packages' methods drop no code of this package's making from the image" begin
    @test_skip VERSION < v"1.11-"
end
end
