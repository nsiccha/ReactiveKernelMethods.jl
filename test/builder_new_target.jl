module TestBuilderNewTarget

# A sampler is built for a target function, and every target is a type of its
# own. A builder whose signature holds that type is compiled again for each new
# target: at 0.1.93 Julia spent about thirty times the work of a build of
# Hamiltonian Monte Carlo on compiling for it. The type came in by two ways. The
# target was an ordinary argument of `hamiltonian_monte_carlo` and
# `metropolis_hastings`. And the bindings made of it went on by keyword: Julia
# compiles a call with keywords once for each type of its keywords, whatever the
# function says about them. The builders now take the target and its bindings
# before the `;` and as `@nospecialize` (the rule at the head of
# `src/bindings.jl`), so one compiled copy serves every target.
#
# The test builds for targets of its own and reads the signatures Julia has made
# of each builder: none may hold a target's type. Each build is a statement of
# its own, as in a script. A caller that Julia compiled for the target's type is
# another matter: Julia then infers the method that sorts the keywords for that
# type, since `Base.@nospecializeinfer` does not reach that method.
#
# The second part of the file asks the same of the kernels and routines inside
# one method, and the third of `reactive_nuts_method`, which takes its target by
# keyword.
using Test, ReactiveKernelMethods, LinearAlgebra
import ReactiveKernelMethods as R

# Whether `found` holds of a type or of a type somewhere among its parameters.
within(found, S::DataType) = found(S) || any(P -> within(found, P), S.parameters)
within(found, S::UnionAll) = within(found, Base.unwrap_unionall(S))
within(found, S::Union) = within(found, S.a) || within(found, S.b)
within(found, S::Core.TypeofVararg) = isdefined(S, :T) && within(found, S.T)
within(found, _) = false

# Every method that a module's functions and closures have, and the methods that
# sort the keywords of a call of one of them.
function module_methods(M::Module)
    found = Method[]
    for name in names(M; all=true)
        isdefined(M, name) || continue
        f = getglobal(M, name)
        F = f isa Function ? typeof(f) : f isa Type && f <: Function ? Base.unwrap_unionall(f) : continue
        for match in something(Base._methods_by_ftype(Tuple{F,Vararg{Any}}, -1, Base.get_world_counter()), ())
            match.method.module === M && push!(found, match.method)
        end
    end
    append!(found, m for m in methods(Core.kwcall) if m.module === M)
    unique!(found)
end

# What Julia makes of one function: its methods and, for a method with keywords,
# the method that holds its text (a function `#name#n` of its own) and the one
# that sorts the keywords of a call.
function pieces(f)
    M = parentmodule(f)
    body = Regex(string("^#\\Q", nameof(f), "\\E#\\d+\$"))
    bodies = Method[m for name in names(M; all=true) if occursin(body, string(name)) && getglobal(M, name) isa Function
        for m in methods(getglobal(M, name))]
    (; own=collect(methods(f)), bodies, sorters=collect(methods(Core.kwcall, Tuple{NamedTuple,typeof(f),Vararg{Any}})))
end

# The signatures Julia has made of these methods in which `found` holds of a
# type, and those that hold the type `T`.
made_with(ms, found) = Any[mi.specTypes for m in ms for mi in Base.specializations(m)
    if mi isa Core.MethodInstance && within(found, mi.specTypes)]
made_for(ms, T) = made_with(ms, P -> P === T)

# The builders that take the target or the bindings made of it.
const BUILDERS = (hamiltonian_monte_carlo, metropolis_hastings, R._standard_transition, R._update_method,
    R._requested_fields, R._kernel_entry)

joint(q, _) = (-dot(q, q) / 2, -q)
density(q, _) = -dot(q, q) / 2
other_density(q, _) = -dot(q, q) / 4
shifted(q, noise, scale, _) = (q .+ scale .* noise, 0.0)
const q0, draw = [0.25, -0.5], [0.5, 0.375]

const hmc = hamiltonian_monte_carlo(joint; position=q0, momentum=draw, uniform=0.2, step_size=0.125, n_steps=3,
    cached=joint(q0, ()))
const mh = metropolis_hastings(density; position=q0, noise=draw, uniform=0.2, scale=1.0,
    cached_logdensity=density(q0, ()))
# A proposal comes by keyword, as the interface has it.
const mh_shifted = metropolis_hastings(other_density; position=q0, noise=draw, uniform=0.2, scale=1.0,
    proposal=shifted, cached_logdensity=other_density(q0, ()))

# The probe's own check: two functions that take bindings as the builders did.
before_by_keyword(a; bindings) = nfields(bindings)
before_as_argument(a, bindings) = nfields(bindings)
before_by_keyword(q0; bindings=(; target=joint))
before_as_argument(q0, (; target=joint))

# The signatures of the package that hold `T`, by function. The builders are
# not all of it: a binding is a value of the target's type, and what makes one
# (`_sampler_binding`) is compiled for it.
function report(name, T)
    held = sort!([string(m.name, Base.unwrap_unionall(m.sig).parameters[1] === typeof(Core.kwcall) ? " (keywords)" : "")
        for m in module_methods(R) for _ in made_for([m], T)])
    println("=== NEW TARGET ", name, ": signatures_of_the_package_that_hold_its_type=", length(held),
        isempty(held) ? "" : ": " * join(held, ", "))
end

# This reads the signatures as Julia 1.10 keeps them.
if VERSION < v"1.11-"
@testset "a build for a new target compiles no builder again" begin
    @test hmc isa SamplerTransition && mh isa SamplerTransition && mh_shifted isa SamplerTransition
    # The probe sees a signature that holds the target's type, of each of the three kinds.
    J = typeof(joint)
    @test !isempty(made_for(pieces(before_by_keyword).bodies, J))
    @test !isempty(made_for(pieces(before_by_keyword).sorters, J))
    @test !isempty(made_for(pieces(before_as_argument).own, J))
    for f in BUILDERS
        p = pieces(f)
        # All but `_requested_fields` take keywords.
        found = f === R._requested_fields ? !isempty(p.own) : !any(isempty, p)
        @test (nameof(f), found) == (nameof(f), true)
        for T in (J, typeof(density), typeof(other_density)), kind in keys(p)
            @test (nameof(f), kind, T, made_for(p[kind], T)) == (nameof(f), kind, T, [])
        end
        # A function given by keyword is in the type of that call's keywords, and
        # Julia makes the method that sorts them for it. Nothing else is made.
        for kind in keys(p)
            f === metropolis_hastings && kind === :sorters && continue
            @test (nameof(f), kind, made_for(p[kind], typeof(shifted))) == (nameof(f), kind, [])
        end
    end
    report("hamiltonian_monte_carlo", J)
    report("metropolis_hastings", typeof(density))
    report("metropolis_hastings with a proposal", typeof(shifted))
end
end

# --- One compiled copy for every kernel of a method -------------------------------
#
# A method has a kernel for nearly every equation and a routine for every update,
# and each is of a type of its own: a pure kernel's type holds its argument names
# and its generated function, a routine's the types of its two closures. A
# builder function whose signature holds such a type is compiled once for each
# of them. In a first NUTS build at 0.1.94 Julia compiled 687 methods, of 212
# functions: 475 were a function compiled again for another type (a compile
# trace of 23 December 2026). The functions below are those the trace named that
# took a kernel, a routine or a tuple of names. They are now written by the rule
# at the head of `src/bindings.jl`.
#
# The test builds NUTS under both rules, with over forty kernels and two dozen
# routines, and reads the signatures Julia has made of each function: none may
# hold the type of one kernel, of one routine, or of names of one count. That is
# so whatever the process built before, so the test does not depend on the files
# that ran first.

# The type of one routine or of one kernel: `K` with its parameters given. `K`
# as the declared type of an argument is not one.
one_of(K) = S -> S.name === Base.unwrap_unionall(K).name && isconcretetype(S)
# A tuple that holds names and nothing else, of one count.
names_of_one_count(S) = S <: Tuple && isconcretetype(S) && !isempty(S.parameters) && all(P -> P === Symbol, S.parameters)

const ROUTINE, PURE, BLACK_BOX = one_of(R._KernelRoutine), one_of(R.PureKernel), one_of(R.BlackBoxKernel)
# What no signature of these functions may hold.
const EACH_KERNEL = (
    ("a routine's type", ROUTINE, (R._kernel_formals, R._kernel_optional, R._kernel_writes!, R._kernel_enter!,
        R._kernel_expand, R._kernel_expanded, R._kernel_known!)),
    ("a pure kernel's type", PURE, (R._literal_bool, R.Quantity, R.ResolvedCall)),
    ("a black-box kernel's type", BLACK_BOX, (R.Quantity, R.ResolvedCall)),
    ("names of one count", names_of_one_count, (R.Quantity, R.ResolvedCall, R._ValueFlow, R._name_set)),
)
specialized(f) = any(mi isa Core.MethodInstance for m in methods(f) for mi in Base.specializations(m))
# The signatures Julia has made of a method that reads a field, in which the
# value that is read is itself of a type `found` holds of.
read_of(m, found) = Any[mi.specTypes for mi in Base.specializations(m) if mi isa Core.MethodInstance &&
    (T = Base.unwrap_unionall(mi.specTypes).parameters[2]; T isa DataType && found(T))]

# A target of this part's own, so that the first part's signatures stay as they are.
nuts_joint(q, _) = (-dot(q, q) / 2, -q)
const nuts_target = BlackBoxKernel(:eval; native=NativeBinding(nuts_joint), jax=JAXBinding("rkm_nuts", "value_gradient"))
function nuts_program(rule)
    method = reactive_nuts_method(; value_and_gradient=nuts_target, rule)
    resolve_method(method; valid=nuts_inputs(method), outputs=(:position, :logdensity, :gradient, :n_states, :diverged))
end
const nuts_programs = map(nuts_program, (:blackjax, :dynamichmc))

# The signatures of the package in which `found` holds, counted by function. A
# closure, and the method that holds the text of a function with keywords, has
# a name Julia made, so it is printed with its place.
function report_each(label, found)
    count = Dict{String,Int}()
    for m in module_methods(R), _ in made_with([m], found)
        name = startswith(string(m.name), "#") ? "$(m.name) at $(basename(string(m.file))):$(m.line)" : string(m.name)
        count[name] = get(count, name, 0) + 1
    end
    most = sort!(collect(count); by=p -> (-last(p), first(p)))
    println("=== EACH KERNEL: signatures_of_the_package_that_hold_", label, "=", sum(values(count); init=0),
        " of_functions=", length(count), isempty(most) ? "" : ": " * join(("$n x$k" for (n, k) in first(most, 12)), ", "),
        length(most) > 12 ? ", and $(length(most) - 12) more" : "")
end

if VERSION < v"1.11-"
@testset "a build compiles no builder again for each kernel" begin
    @test all(program -> program isa R.ResolvedMethod, nuts_programs)
    # The probe tells the type of one routine or kernel from the declared type of
    # an argument, and names of one count from a tuple of any count.
    @test within(PURE, Tuple{typeof(sin),PureKernel{Int,Float64}}) && !within(PURE, Tuple{typeof(sin),PureKernel})
    @test within(ROUTINE, Tuple{Any,R._KernelRoutine{typeof(sin),typeof(cos)}}) && !within(ROUTINE, Tuple{Any,R._KernelRoutine})
    @test within(names_of_one_count, Tuple{Any,Tuple{Symbol,Symbol}})
    @test !within(names_of_one_count, Tuple{Any,Tuple{Vararg{Symbol}},Tuple,Tuple{},Tuple{Symbol,Int}})
    for (what, found, functions) in EACH_KERNEL, f in functions
        # The build ran the function, so Julia has made a signature of it.
        @test (nameof(f), specialized(f)) == (nameof(f), true)
        @test (nameof(f), what, made_with(methods(f), found)) == (nameof(f), what, [])
    end
    # A routine's fields are read through the package's one method of
    # `getproperty`, and Base's method is made for no routine. Of Base's method
    # the value that is read is asked alone: its signature for a named tuple, a
    # pair or a member method that holds a routine is no read of a routine's
    # field, and the files that ran before this one may have made such a one.
    own = which(getproperty, Tuple{R._KernelRoutine,Symbol})
    @test own.module === R
    @test made_with([own], ROUTINE) == []
    @test read_of(which(getproperty, Tuple{Any,Symbol}), ROUTINE) == []
    # Nothing written where a routine is inlined holds the routine, a closure
    # included: every method of src/kernel_methods.jl from `_kernel_optional` to
    # `_kernel_call_values`, by the lines of the methods.
    from, to = only(methods(R._kernel_optional)), only(methods(R._kernel_call_values))
    inlining = [m for m in module_methods(R) if m.file === from.file && from.line <= m.line < to.line]
    @test from.file === to.file && only(methods(R._kernel_enter!)) in inlining && only(methods(R._kernel_expanded)) in inlining
    @test any(m -> startswith(string(m.name), "#"), inlining)
    @test [(m.name, m.line, T) for m in inlining for T in made_with([m], ROUTINE)] == []
    report_each("a_routine's_type", ROUTINE)
    report_each("a_pure_kernel's_type", PURE)
end
end

# --- A NUTS method for a new target -------------------------------------------------
#
# `reactive_nuts_method` takes the target by keyword, so Julia makes its two
# methods for each target: the one that sorts the keywords and the one that
# holds its text. That text is one call. The builders behind it take the target
# and the bindings made of it before the `;` and as `@nospecialize`, as the
# builders of the first part do, and the scope that a method is built in takes
# its bindings so. At 0.1.94 a compile trace named four methods of the package
# for a new target here: the two that sort the keywords of `reactive_nuts_method`
# and of `kernel_method`, and the constructors of `_KernelScope` and `Quantity`.
other_nuts_joint(q, _) = (-dot(q, q) / 4, -q / 2)
const other_nuts_method = reactive_nuts_method(; value_and_gradient=BlackBoxKernel(:eval;
    native=NativeBinding(other_nuts_joint), jax=JAXBinding("rkm_nuts", "value_gradient")))
const NUTS_BUILDERS = (R._nuts_method, R._nuts_bindings, R._pieces_method, R._kernel_bodies, R._KernelScope)
# A type has its constructors; none of these takes keywords.
made_of(f) = f isa Type ? (; own=collect(methods(f))) : pieces(f)

if VERSION < v"1.11-"
@testset "a NUTS method for a new target compiles no builder again" begin
    @test other_nuts_method isa R.MethodSpec
    # The probe sees the target's type in the method that sorts the keywords.
    @test !isempty(made_for(pieces(reactive_nuts_method).sorters, typeof(other_nuts_joint)))
    for f in NUTS_BUILDERS
        p = made_of(f)
        # The build ran the builder, so Julia has made a signature of one of its methods.
        ran = any(mi isa Core.MethodInstance for ms in p for m in ms for mi in Base.specializations(m))
        @test (nameof(f), ran) == (nameof(f), true)
        for T in (typeof(nuts_joint), typeof(other_nuts_joint)), kind in keys(p)
            @test (nameof(f), kind, T, made_for(p[kind], T)) == (nameof(f), kind, T, [])
        end
    end
    report("reactive_nuts_method", typeof(other_nuts_joint))
end
end

end
