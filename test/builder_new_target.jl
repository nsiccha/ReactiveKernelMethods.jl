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
using Test, ReactiveKernelMethods, LinearAlgebra
import ReactiveKernelMethods as R

# Whether a type holds the type `T` somewhere among its parameters.
holds(S::DataType, T) = S === T || any(P -> holds(P, T), S.parameters)
holds(S::UnionAll, T) = holds(Base.unwrap_unionall(S), T)
holds(S::Union, T) = holds(S.a, T) || holds(S.b, T)
holds(S::Core.TypeofVararg, T) = isdefined(S, :T) && holds(S.T, T)
holds(_, T) = false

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

# The signatures Julia has made of these methods that hold the type `T`.
made_for(ms, T) = Any[mi.specTypes for m in ms for mi in Base.specializations(m)
    if mi isa Core.MethodInstance && holds(mi.specTypes, T)]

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

end
