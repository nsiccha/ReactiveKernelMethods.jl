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
# keyword. The fourth asks it of `riemannian_hmc` and of a state with methods of
# its own.
using Test, ReactiveKernelMethods, LinearAlgebra
import ReactiveKernelMethods as R
using ReactiveKernelMethods: @kernel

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
else
# Julia 1.11 and later keep these records in another form, which this file does not read. The
# set says so there and holds nothing: whether the same is true on those versions is not known.
@testset "a build for a new target compiles no builder again" begin
    @test_skip VERSION < v"1.11-"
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

# A record of one type: its names and the types of its values given.
one_record(S) = S <: NamedTuple && isconcretetype(S)

const ROUTINE, PURE, BLACK_BOX = one_of(R._KernelRoutine), one_of(R.PureKernel), one_of(R.BlackBoxKernel)
# What no signature of these functions may hold. Each function stands in the row of what it
# is handed, so that its row can fail:
#   - `_kernel_optional` takes a routine's record of defaults and never the routine, so no
#     signature of it could hold a routine's type; compiled for each routine it would hold
#     the type of that routine's record.
#   - `_kernel_known!` takes a name, a record of names or `()`, and a routine only where a
#     text hands an update on as an argument, which no NUTS text does. So it stands in the
#     row of names of one count as well.
const EACH_KERNEL = (
    ("a routine's type", ROUTINE, (R._kernel_formals, R._kernel_writes!, R._kernel_enter!,
        R._kernel_expand, R._kernel_expanded, R._kernel_known!, R._hold_renewed!, R._held_renewed!, R._writes_with_held)),
    ("the record of one routine's defaults", one_record, (R._kernel_optional,)),
    ("a pure kernel's type", PURE, (R._literal_bool, R.Quantity, R.ResolvedCall)),
    ("a black-box kernel's type", BLACK_BOX, (R.Quantity, R.ResolvedCall)),
    ("names of one count", names_of_one_count, (R.Quantity, R.ResolvedCall, R._ValueFlow, R._name_set,
        R._kernel_known!)),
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

# Exercise both ways an argument can keep a value across a later assignment.
# A closure collecting the writes for either argument used to capture the routine.
@kernel kept_arguments(z, w, y, out) = begin
    alter!(r, pair) = begin
        z = (; b=7.0)
        w = 2 .* w
        a, b = pair
        out = r.b + sum(a) + 10 * sum(b)
    end
    change!() = alter!(z, (w,y))
end
@testset "two arguments keep the values at the call" begin
    s = compile_state_transition(kept_arguments, :change!, (; z=(; b=2.0), w=[3.0,5.0], y=[1.0,2.0], out=0.0);
        outputs=(:out, :w, :z))
    expected = (; out=40.0, w=[6.0,10.0], z=(; b=7.0,))
    @test run!(s) == expected
    @test transition!(prepare_julia(s)) == expected
end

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
    @test within(names_of_one_count, Tuple{Any,@NamedTuple{a::Symbol, b::Symbol}})
    @test within(one_record, Tuple{Any,@NamedTuple{a::Int}}) && !within(one_record, Tuple{Any,NamedTuple})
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
else
# Julia 1.11 and later keep these records in another form, which this file does not read. The
# set says so there and holds nothing: whether the same is true on those versions is not known.
@testset "a build compiles no builder again for each kernel" begin
    @test_skip VERSION < v"1.11-"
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
# Up to 0.1.97 a `filter` compared the states of the pieces with those of the other rule. Julia
# compiled it for the types of all of them, field by field: 2.6 of the 15.5 s of code generation
# in the first build of a checkout (28 December 2026).
@testset "a NUTS build compares its states in code that names none of them" begin
    for f in (R._state_of_another, R._stands_in)
        signatures = [mi.specTypes for m in methods(f) for mi in Base.specializations(m) if mi isa Core.MethodInstance]
        @test (nameof(f), isempty(signatures)) == (nameof(f), false)
        @test (nameof(f), count(T -> occursin("_KernelState{", string(T)), signatures)) == (nameof(f), 0)
    end
    # What they answer: the first state that the other rule has and this one has not.
    mine, other = R._nuts_states(:dynamichmc), R._nuts_states(:blackjax)
    @test isnothing(R._state_of_another(mine, mine, other))
    @test R._state_of_another(other, mine, other) === first(s for s in other if !any(m -> m === s, mine))
    @test_throws("the pieces hold the text `nuts`, which is the text of another rule than this method's, `:blackjax`",
        reactive_nuts_method(; value_and_gradient=BlackBoxKernel(:eval; native=NativeBinding(other_nuts_joint)),
            rule=:blackjax, pieces=R.nuts_pieces(R.DynamicHMCRule(), :diagonal)))
end
else
# Julia 1.11 and later keep these records in another form, which this file does not read. The
# set says so there and holds nothing: whether the same is true on those versions is not known.
@testset "a NUTS method for a new target compiles no builder again" begin
    @test_skip VERSION < v"1.11-"
end
end

# --- A state that holds the NUTS tree, for a new target -----------------------------
#
# `nuts_tree` takes the target by keyword too. What it returns has one type for every
# target (`_ConfiguredState`), so a state that holds the tree is built by code that
# names no target.
held_joint(q, _) = (-dot(q, q) / 8, -q / 4)
@kernel holds_a_tree(z; step_size, max_depth, key) = begin
    tree = nuts(z; step_size, max_depth, key)
    step!() = begin
        step!(tree)
    end
end
const held_method = compile_state_transition(holds_a_tree, :step!,
    (; z=(; position=q0, inverse_mass=[1.0, 1.0]), step_size=0.1, max_depth=3, key=UInt64(1));
    bindings=(; nuts=nuts_tree(; value_and_gradient=held_joint)), outputs=(:z,))
if VERSION < v"1.11-"
@testset "a state that holds a NUTS tree for a new target compiles no builder again" begin
    @test held_method isa SamplerTransition
    # The probe sees the target's type in the method that sorts the keywords.
    @test !isempty(made_for(pieces(nuts_tree).sorters, typeof(held_joint)))
    for f in (R._nuts_tree, R._hold_state!, R._held_phase!, R._held_point!, R._check_phase_example, R._phase_axes!,
            R._entry_starts!, R._configured_scope, R._own_stem, R._own_slot, R._holders_view, R._held_layouts!,
            R._range_conditions, R._attach_kernel!)
        p = pieces(f)
        ran = any(mi isa Core.MethodInstance for ms in p for m in ms for mi in Base.specializations(m))
        @test (nameof(f), ran) == (nameof(f), true)
        @test [(nameof(f), kind) for kind in keys(p) if !isempty(made_for(p[kind], typeof(held_joint)))] == []
    end
    report("a state that holds nuts_tree", typeof(held_joint))
end
else
@testset "a state that holds a NUTS tree for a new target compiles no builder again" begin
    @test_skip VERSION < v"1.11-"
end
end

# --- Riemannian HMC, and a state with methods of its own ----------------------------
#
# `riemannian_hmc` takes two functions as arguments and a third, `metric_only`,
# by keyword. At 0.1.95 it took them as the builders of the first part did at
# 0.1.93, and it joined its bindings with `merge`, which Julia compiles for
# their types: a Riemannian HMC sampler for a new target took 0.46 s where one
# of Hamiltonian Monte Carlo took 0.02 s (a timing of 24 December 2026). It now
# takes the three as `@nospecialize` and makes its named tuple of bindings once.
#
# A state with methods of its own is built by
# `compile_state_transition(state, :method!, inputs; bindings)`. That method
# takes its functions by keyword, so Julia makes its two pieces for each new
# target, and its whole text was in them. Now they hand the bindings on, before
# a `;`, to `_state_transition`, which holds the text.
rm_joint(q, _) = (-dot(q, q) / 2, -q)
function rm_geometry(q, _)
    d = length(q)
    G = Matrix{eltype(q)}(I, d, d) + q * q'
    G, [(i == k) * q[j] + (j == k) * q[i] for i in 1:d, j in 1:d, k in 1:d]
end
other_rm_joint(q, _) = (-dot(q, q) / 4, -q / 2)
other_rm_geometry(q, control) = rm_geometry(q, control)
rm_metric(q, _) = Matrix{eltype(q)}(I, length(q), length(q)) + q * q'
const rm = riemannian_hmc(rm_joint, rm_geometry; position=q0, noise=draw, uniform=0.2, step_size=0.125, n_steps=3,
    cached=rm_joint(q0, ()))
# The metric alone comes by keyword, as the interface has it.
const rm_split = riemannian_hmc(other_rm_joint, other_rm_geometry; position=q0, noise=draw, uniform=0.2,
    step_size=0.125, n_steps=3, metric_only=rm_metric)

# A state with a method of its own that is given a function: `callback_math` of
# `test/kernel_methods.jl`, under another name.
@kernel given_function(x; abs) = begin
    y = 1 + abs(x + x)
    step!() = begin
        if abs(x) == 91
            x += 1
        end
    end
end
ninety_one(x) = 91
other_ninety_one(x) = 91
const state_method = compile_state_transition(given_function, :step!, (x=-2,); outputs=(:x, :y),
    bindings=(; abs=ninety_one))
# A dictionary of bindings builds the same transition, as it did.
const state_method_of_dictionary = compile_state_transition(given_function, :step!, (x=-2,); outputs=(:x, :y),
    bindings=Dict(:abs => other_ninety_one))

const RIEMANNIAN_BUILDERS = (riemannian_hmc, R._standard_transition, R._update_method, R._requested_fields,
    R._kernel_entry)
const STATE_BUILDERS = (R._state_transition, R._sampler_bindings, R._kernel_bodies, R._KernelScope)

if VERSION < v"1.11-"
@testset "Riemannian HMC and a state's method for a new target compile no builder again" begin
    @test rm isa SamplerTransition && rm_split isa SamplerTransition
    # if abs(x) == 91, x becomes -1, and y = 1 + abs(x + x) = 92
    @test run!(state_method) == run!(state_method_of_dictionary) == (x=-1, y=92)
    arguments = (typeof(rm_joint), typeof(rm_geometry), typeof(other_rm_joint), typeof(other_rm_geometry))
    for f in RIEMANNIAN_BUILDERS
        p = pieces(f)
        # All but `_requested_fields` take keywords.
        found = f === R._requested_fields ? !isempty(p.own) : !any(isempty, p)
        @test (nameof(f), found) == (nameof(f), true)
        for T in arguments, kind in keys(p)
            @test (nameof(f), kind, T, made_for(p[kind], T)) == (nameof(f), kind, T, [])
        end
        # `metric_only` is in the type of that call's keywords, and Julia makes the
        # method that sorts them for it. Nothing else is made.
        for kind in keys(p)
            f === riemannian_hmc && kind === :sorters && continue
            @test (nameof(f), kind, made_for(p[kind], typeof(rm_metric))) == (nameof(f), kind, [])
        end
    end
    # The probe sees the function in the method that sorts the keywords of the build.
    @test !isempty(made_for(pieces(compile_state_transition).sorters, typeof(ninety_one)))
    for f in STATE_BUILDERS
        p = made_of(f)
        # The build ran the builder, so Julia has made a signature of one of its methods.
        ran = any(mi isa Core.MethodInstance for ms in p for m in ms for mi in Base.specializations(m))
        @test (nameof(f), ran) == (nameof(f), true)
        for T in (typeof(ninety_one), typeof(other_ninety_one)), kind in keys(p)
            @test (nameof(f), kind, T, made_for(p[kind], T)) == (nameof(f), kind, T, [])
        end
    end
    report("riemannian_hmc", typeof(rm_joint))
    report("riemannian_hmc with the metric alone", typeof(rm_metric))
    report("a state's method", typeof(ninety_one))
end
else
# Julia 1.11 and later keep these records in another form, which this file does not read. The
# set says so there and holds nothing: whether the same is true on those versions is not known.
@testset "Riemannian HMC and a state's method for a new target compile no builder again" begin
    @test_skip VERSION < v"1.11-"
end
end

end
