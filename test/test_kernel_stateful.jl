# The stateful `@kernel` front end: the method metadata of object kernels,
# Mode-2 free-method recognition, the registered-kernel/intrinsic resolver with
# hygiene/rebind checks, `copy!!`, the frozen recipe/method source, the unique
# per-definition Token with the object/view skeletons, and the definition-time
# callee snapshot. ReactiveKernels' own tests cover the pure object parts.
#
# A method-bearing `@kernel` binds a `const` (a stable owner binding), so it MUST be
# defined at module top level — the fixtures below live outside the `@testset`.
#
# Isolated in a MODULE so the top-level fixtures (`leapfrog!`, `nuts!!`, `step_f`, `gf`,
# `M`, `mycallee`, …) cannot shadow package exports in the shared Main; it still
# nests under runtests.jl's outer `@testset`.
module TestKernelStateful
using ReactiveKernels, Test
using ReactiveKernelMethods: @kernel, copy!!
import ReactiveKernelMethods

const RKS = ReactiveKernelMethods

# GENERIC soundness assertion: every reachable node in a frozen recipe-source value
# is either a frozen wrapper / immutable composite (recursed) or an immutable leaf —
# i.e. NO mutable object of ANY kind (`Expr`, `Vector`, `Dict`, `Set`, a mutable
# struct, …) survives. The terminal check is `!ismutable`, so it is not tied to the
# specific container types this fixture happens to use.
_frozen_all_immutable(x::RKS._FrozenExpr) = all(_frozen_all_immutable, x.args)
_frozen_all_immutable(x::RKS._FrozenQuoteNode) = _frozen_all_immutable(x.value)
_frozen_all_immutable(x::RKS._FrozenVector) = all(_frozen_all_immutable, x.elems)
_frozen_all_immutable(x::RKS._FrozenDict) =
    all(p -> _frozen_all_immutable(p.first) && _frozen_all_immutable(p.second), x.pairs)
_frozen_all_immutable(x::Tuple) = all(_frozen_all_immutable, x)
_frozen_all_immutable(x::NamedTuple) = all(_frozen_all_immutable, values(x))
_frozen_all_immutable(x::Pair) =
    _frozen_all_immutable(x.first) && _frozen_all_immutable(x.second)
_frozen_all_immutable(::Symbol) = true   # interned atom: ismutable-true but un-mutatable
_frozen_all_immutable(::String) = true   # builtin immutable string (NOT AbstractString broadly)
# generic reachable-mutability check, independent of the freezer: recurse into an
# immutable struct's fields too, so a hidden Set/Dict/mutable-AbstractString (an immutable
# wrapper of mutable state) is still caught, not only a bare Expr/Vector/Dict.
function _frozen_all_immutable(x)
    isbits(x) && return true
    ismutable(x) && return false
    return all(i -> _frozen_all_immutable(getfield(x, i)), 1:nfields(x))
end

# A mutable leaf the freezer must REJECT (never silently retain).
mutable struct _AdvMutableLeaf
    v::Int
end

# A MUTABLE custom `AbstractString` (backed by a mutable buffer) — the freezer must
# reject it, never retain it by identity (RK repro on bb3cbcd).
mutable struct _EvilString <: AbstractString
    buf::Vector{UInt8}
end

# Recursively assert `typeof` matches at every corresponding node — a `Vector{Int}` that
# thawed as `Vector{Any}`, or a `Dict{Symbol,Int}` as a base `Dict{Any,Any}`, must FAIL
# even though `==` would pass.
function _types_match(a, b)
    typeof(a) === typeof(b) || return false
    if a isa Expr
        length(a.args) == length(b.args) || return false
        return all(i -> _types_match(a.args[i], b.args[i]), eachindex(a.args))
    elseif a isa QuoteNode
        return _types_match(a.value, b.value)
    elseif a isa Vector
        length(a) == length(b) || return false
        return all(i -> _types_match(a[i], b[i]), eachindex(a))
    elseif a isa AbstractDict
        keys(a) == keys(b) || return false
        return all(k -> _types_match(a[k], b[k]), keys(a))
    elseif a isa Tuple || a isa NamedTuple
        return all(i -> _types_match(a[i], b[i]), 1:length(a))
    elseif a isa Pair
        return _types_match(a.first, b.first) && _types_match(a.second, b.second)
    else
        return true                       # leaf: top-level typeof already matched
    end
end

# Structural/value equality independent of Julia's `Expr ==` implementation.
# Julia 1.13 deliberately stopped treating separately allocated Expr nodes as
# equal, while this gate needs to prove that freeze/thaw preserves the complete
# tree and mutable-container contents across supported Julia versions.
function _ast_roundtrip_equal(a, b)
    typeof(a) === typeof(b) || return false
    if a isa Expr
        a.head === b.head || return false
        length(a.args) == length(b.args) || return false
        return all(i -> _ast_roundtrip_equal(a.args[i], b.args[i]), eachindex(a.args))
    elseif a isa QuoteNode
        return _ast_roundtrip_equal(a.value, b.value)
    elseif a isa AbstractVector
        length(a) == length(b) || return false
        return all(i -> _ast_roundtrip_equal(a[i], b[i]), eachindex(a))
    elseif a isa AbstractDict
        length(a) == length(b) || return false
        return all(k -> haskey(b, k) && _ast_roundtrip_equal(a[k], b[k]), keys(a))
    elseif a isa NamedTuple
        keys(a) == keys(b) || return false
        return all(k -> _ast_roundtrip_equal(getproperty(a, k), getproperty(b, k)), keys(a))
    elseif a isa Tuple
        length(a) == length(b) || return false
        return all(i -> _ast_roundtrip_equal(a[i], b[i]), eachindex(a))
    elseif a isa Pair
        return _ast_roundtrip_equal(a.first, b.first) &&
               _ast_roundtrip_equal(a.second, b.second)
    end
    isequal(a, b)
end

# --- top-level stateful fixtures (method-bearing ⇒ const ⇒ top-level only) ---
# V7 implicit-field pivot: nested methods declare NO `self` formal; bare unshadowed
# names are the owner's fields; `__self__` appears ONLY as the first actual of a
# sibling object-pass call.
@kernel StatefulObjFixture(ham, pos, mom) = begin
    derived = ham
    leapfrog!() = begin
        @. pos += mom
    end
    function refresh!(rng)
        mom = rng
    end
end

# kwargs/defaults, typed args + `where`, and a return `::` annotation.
@kernel StatefulSigFixture(a) = begin
    r = a
    fit!(x; target = 0.8) = begin
        r = x + target
    end
    m!(x::S) where {S} = begin
        r = x
    end
    function n!()::Nothing
        r = 0
        nothing
    end
end

# Keyword `; kwargs...` splat (the ReactiveHMC fidelity signature), a positional
# `xs...` vararg, and a mixed named-kwarg + keyword-splat block. Bodies are raw AST
# (Increment 1 does not lower them), so the annotations/names need not resolve.
@kernel StatefulSplatFixture(a) = begin
    r = a
    step!(x::AbstractMatrix; kwargs...) = begin
        r = x
    end
    scan!(xs...) = begin
        r = xs
    end
    tune!(y; target = 0.8, opts...) = begin
        r = y + target
    end
end

# Recipe-source provenance: conditional (`? :`), index (`[]`), and `Ref(...)` call
# structure in the recipe portion — the exact shapes poc's MethodIR must recover.
# (The `Ref` here exercises arbitrary-AST capture fidelity; it is NOT production
# NUTS storage, which is the no-Ref concrete backend.)
@kernel StatefulRecipeSrcFixture(fwdbwd, gofwd) = begin
    fwd = Ref(fwdbwd[gofwd ? 1 : 2])
    bwd = Ref(fwdbwd[gofwd ? 2 : 1])
    swap!() = begin
        fwd = bwd
    end
end

@kernel StatefulOneFixture(a) = begin
    r = a
    m!() = begin
        r = 1
    end
end
@kernel StatefulTwoFixture(a) = begin
    r = a
    m!() = begin
        r = 1
    end
end

# Implicit-receiver sibling object-pass: `drive!` invokes sibling `refresh!` with
# `__self__` as the synthetic receiver actual → a recorded receiver edge.
@kernel StatefulSiblingFixture(a) = begin
    r = a
    refresh!(x) = begin
        r = x
    end
    drive!(x) = begin
        refresh!(__self__, x)
    end
end

# Mode-2 free methods: a METHODLESS body mutating the FIRST positional subject's
# fields (`@.` broadcast + augmented assign). `leapfrog!` (bang, not `!!`) with the
# canonical sign-corrected integrator; `nuts!!` (strong same-object update).
@kernel leapfrog!(phasepoint; stepsize) = begin
    @. phasepoint.mom -= 0.5 * stepsize * phasepoint.dham_dpos
    @. phasepoint.pos +=       stepsize * phasepoint.dham_dmom
    @. phasepoint.mom -= 0.5 * stepsize * phasepoint.dham_dpos
end
# `nuts!!` — the strong same-object update ENTRY in its exact delegation form: it
# mutates `state` through a registered/delegated call (`step!`), NOT a direct field
# write, so it is the `!!` REGISTRATION (not a `state.field =` mutation) that routes
# it Mode-2 (locked Form C).
@kernel nuts!!(state; rng) = begin
    step!(state, rng)
    return state
end

# Mode-2 with a RICH authored signature (positional + typed positional-default +
# keyword-default) to probe full signature retention (order/default/annotation).
@kernel richmode!(p, s::Float64 = 2.0; tol = 0.001) = begin
    @. p.pos += s * tol
end

# D: owners whose method bodies CALL registered kernels — for callee-registration
# snapshotting. A genuine bare call, a qualified call, and a call through a NON-const
# name that we rebind after definition (rebind-before-access).
@kernel owner_calls_leapfrog(pp) = begin
    driver!(x) = leapfrog!(pp; stepsize = x)
end
M = ReactiveKernelMethods                   # module-alias binding, rebound in the D probe
@kernel owner_calls_qualified(d) = begin
    refresh!(s) = M.copy!!(d, s)
end
mycallee = leapfrog!                        # NON-const binding, rebound in the D probe
@kernel owner_calls_rebindable(pp) = begin
    m!(x) = mycallee(pp; stepsize = x)
end
# An object with a pure endpoint (`double`) and a stateful method (`bump!`).
@kernel ScaledFixture(scale) = begin
    double(x::Float64)::Float64 = scale * x
    bump!(x) = begin
        scale = x
    end
end
# a plain stateless @kernel — a DIRECT call to it is the rejected provenance category.
@kernel plain_stateless(x) = begin
    y = x + 1
end
# Owner-field exclusion: a registered GLOBAL `step_f` vs a nuts_state KWARG `step_f` — the
# `step_f(fwd)` call is factory-time FIELD resolution, NOT a global capture.
@kernel step_f(pp; stepsize) = begin
    @. pp.pos += stepsize
end
@kernel nuts_state_fielded(ham; step_f) = begin
    fwd = ham
    drive!(x) = step_f(fwd)
end
# Two-method collision: a formal `gf` in method A must not suppress a genuine global `gf`
# call in method B (per-body exclusion).
@kernel gf(pp; stepsize) = begin
    @. pp.pos += stepsize
end
@kernel owner_two_methods(pp) = begin
    a!(gf) = gf
    b!(x) = gf(pp; stepsize = x)
end

@testset "stateful @kernel front end" begin
    @testset "@kernel forwards plain bodies; objects stay pure-usable" begin
        @kernel fplain(f, x) = begin
            y = f(x)
        end
        @test fplain isa KernelSpec
        @test prepare(fplain)(x -> x + 1, 2) == 3
        @test StatefulObjFixture isa ReactiveKernels._KernelObjectSkeleton
        @test ReactiveKernels._kernel_pure_skeleton(StatefulObjFixture) isa
              ReactiveKernels._StatefulKernelSkeleton
        @test ReactiveKernels.kernel_spec(StatefulObjFixture) isa KernelSpec
        @test :double in ReactiveKernels.kernel_endpoint_names(ScaledFixture)
        @test ScaledFixture.double isa KernelSpec
        @test prepare(ScaledFixture.double)(2.0, 3.0) == 6.0
        @test Set(m.name for m in RKS.kernel_methods(ScaledFixture)) == Set((:double, :bump!))
    end

    @testset "(1)+(2) short/long extraction with kwargs/typed/where/return-ann" begin
        ms = RKS.kernel_methods(StatefulSigFixture)
        @test length(ms) == 3
        # fit!(x; target = 0.8): positional x, keyword target (implicit receiver)
        @test (ms[1].name, ms[1].form, ms[1].argnames) ==
              (:fit!, :short, (:x, :target))
        # m!(x::S) where {S}: typed arg through `where`
        @test (ms[2].name, ms[2].form, ms[2].argnames) ==
              (:m!, :short, (:x,))
        # function n!()::Nothing: return annotation peeled, no formals
        @test (ms[3].name, ms[3].form, ms[3].argnames) ==
              (:n!, :long, ())
        # (5) argnames is an immutable Tuple, not a Vector
        @test all(m -> m.argnames isa Tuple, ms)
        # the exposed metadata hands poc the FULL authored signature + peeled call
        # + raw body (sufficient for Increment 2's MethodIR emission).
        @test all(m -> hasproperty(m, :signature) && hasproperty(m, :call) &&
                       hasproperty(m, :body), ms)
        @test occursin("where", string(ms[2].signature))   # m!(...) where {S}
        @test occursin("Nothing", string(ms[3].signature)) # n!(self)::Nothing
    end

    @testset "kwargs-splat + positional-vararg extraction (forwarding-ready)" begin
        ms = RKS.kernel_methods(StatefulSplatFixture)
        @test length(ms) == 3

        # step!(x::AbstractMatrix; kwargs...) — the ReactiveHMC fidelity sig (implicit
        # receiver): x is the one scalar positional; `kwargs` is stored as the keyword
        # splat, NOT as an argname.
        s = ms[1]
        @test (s.name, s.form, s.argnames) == (:step!, :short, (:x,))
        @test s.vararg === nothing
        @test s.kwargs_splat === :kwargs
        # forwarding AST preserved verbatim — the raw signature + peeled call both
        # still carry `; kwargs...` (and the typed positional), so lowering can
        # forward the splat to the reference source.
        @test occursin("kwargs...", string(s.signature))
        @test occursin("kwargs...", string(s.call))
        @test occursin("AbstractMatrix", string(s.signature))

        # scan!(xs...) — positional vararg recorded in `vararg`, not argnames.
        v = ms[2]
        @test (v.name, v.argnames) == (:scan!, ())
        @test v.vararg === :xs
        @test v.kwargs_splat === nothing
        @test occursin("xs...", string(v.call))

        # tune!(y; target = 0.8, opts...) — named kwarg stays in argnames,
        # the trailing `opts...` is the keyword splat.
        t = ms[3]
        @test (t.name, t.argnames) == (:tune!, (:y, :target))
        @test t.vararg === nothing
        @test t.kwargs_splat === :opts
        @test occursin("opts...", string(t.signature))

        # the exposed metadata carries the new immutable splat slots
        @test all(m -> hasproperty(m, :vararg) && hasproperty(m, :kwargs_splat), ms)
    end

    @testset "implicit-receiver sibling edge on the object's method metadata" begin
        # the fixture exposes the edge on its `drive!` method.
        sib = RKS.kernel_methods(StatefulSiblingFixture)
        drive = sib[findfirst(m -> m.name === :drive!, sib)]
        @test drive.sibling_calls == (:refresh!,)
    end

    @testset "Mode-2 free-method recognition (subject field mutation)" begin
        # discriminator: a body mutating the first positional's field ⇒ Mode-2,
        # NOT stateless and NOT Mode-1 (object kernel).
        @test leapfrog! isa RKS._Mode2KernelSkeleton
        @test !(leapfrog! isa KernelSpec)
        @test !(leapfrog! isa RKS._StatefulKernelSkeleton)
        @test RKS.kernel_subject(leapfrog!) === :phasepoint
        # shallow authored effect roots on the subject (top owned fields)
        @test RKS.kernel_write_roots(leapfrog!) == (:mom, :pos)
        @test RKS.kernel_read_roots(leapfrog!) == (:dham_dpos, :dham_dmom)
        @test !RKS.kernel_is_bangbang(leapfrog!)          # `!` is not `!!`
        @test RKS.kernel_token(leapfrog!) isa Symbol
        @test RKS.kernel_module(leapfrog!) === @__MODULE__
        @test RKS.kernel_recipe_ast(leapfrog!) isa Expr    # frozen body thaws fresh
        @test RKS.kernel_spec(leapfrog!) isa KernelSpec     # ports-only recipe spec

        # `!!` routes Mode-2 via the strong-update REGISTRATION even though the body
        # mutates through a delegated call (`step!(state, rng)`), not a direct field
        # write — so the declared direct roots are empty (the delegated effects resolve
        # through the registered-call resolver, poc's lane).
        @test nuts!! isa RKS._Mode2KernelSkeleton
        @test RKS.kernel_subject(nuts!!) === :state
        @test RKS.kernel_write_roots(nuts!!) == ()
        @test RKS.kernel_read_roots(nuts!!) == ()
        @test RKS.kernel_is_bangbang(nuts!!)
        @test RKS.kernel_token(leapfrog!) !== RKS.kernel_token(nuts!!)  # def-unique Tokens
        # a `!!` free method with no subject at all is rejected
        @test_throws Exception @macroexpand @kernel bad!!() = begin
            noop()
        end

        # the discriminator: mutation of the first positional vs a bare READ / recipe
        @test !ReactiveKernels._kernel_body_mutates_subject(:(begin y = f(x) end), :x)
        @test !ReactiveKernels._kernel_body_mutates_subject(:(begin y = x.field end), :x)  # read ≠ mutation
        @test ReactiveKernels._kernel_body_mutates_subject(:(begin x.a = 1 end), :x)
        @test ReactiveKernels._kernel_body_mutates_subject(:(begin @. x.a -= 1 end), :x)
        @test ReactiveKernels._kernel_body_mutates_subject(:(begin x.a.b = 1 end), :x)     # nested owner path

        # direct effect-root scan: read/write classification incl. a field both ways
        r = RKS._kernel_subject_effect_roots(:(begin
            @. p.mom -= p.g
            p.pos = p.mom
        end), :p)
        @test r.writes == (:mom, :pos)
        @test r.reads == (:g, :mom)   # `p.mom` on the RHS of `p.pos = p.mom` is a read
    end

    @testset "registered-kernel resolver + hygiene/rebind + core intrinsic" begin
        # Mode-2 free method → registered with Token + subject + effect roots + !! flag
        reg = RKS.kernel_registration(leapfrog!)
        @test reg isa RKS._KernelRegistration
        @test reg.kind === :free_method
        @test reg.subject === :phasepoint
        @test reg.token === RKS.kernel_token(leapfrog!)
        @test reg.write_roots == (:mom, :pos)
        @test reg.read_roots == (:dham_dpos, :dham_dmom)
        @test !reg.is_bang_bang
        @test RKS.kernel_registration(nuts!!).is_bang_bang            # `!!` metadata carried

        # Mode-1 object kernel → registered by Token
        obj = RKS.kernel_registration(StatefulObjFixture)
        @test obj.kind === :object_kernel
        @test obj.token === RKS.kernel_token(StatefulObjFixture)

        # a stateless kernel → recognized by value (no Token in Increment 1)
        @kernel plainreg(f, x) = begin
            y = f(x)
        end
        sreg = RKS.kernel_registration(plainreg)
        @test sreg.kind === :stateless
        @test sreg.token === nothing

        # an ordinary Julia callable / value is NOT registered ⇒ opaque
        @test RKS.kernel_registration(sin) === nothing
        @test RKS.kernel_registration(42) === nothing

        # RK-core intrinsic: the SAME resolver accommodates an intrinsic Token + `!!`
        ireg = RKS.kernel_registration(RKS.copy!!)
        @test ireg.kind === :intrinsic
        @test ireg.is_bang_bang
        @test ireg.subject === :dest
        @test ireg.token === RKS.kernel_token(RKS.copy!!)
        @test ireg.write_roots == () && ireg.read_roots == ()        # structural, no field list
        # intrinsic token and @kernel-def tokens are distinct identities
        @test ireg.token !== reg.token
        @test ireg.token !== obj.token
        @test reg.token !== obj.token

        # hygienic name→registration hop (by module binding identity, no eval)
        @test RKS.kernel_registration(@__MODULE__, :leapfrog!).token === RKS.kernel_token(leapfrog!)
        @test RKS.kernel_registration(@__MODULE__, :a_name_that_is_undefined_xyz) === nothing

        # rebind discriminator (Token-registered)
        cap = RKS.kernel_registration(leapfrog!)
        @test !RKS.kernel_rebound(cap, leapfrog!)                     # same binding
        @test RKS.kernel_rebound(cap, nuts!!)                         # different Token
        @test RKS.kernel_rebound(cap, sin)                            # no longer a kernel

        # FIX (4): token-less STATELESS rebind is SOUND (value identity) — two distinct
        # stateless specs read as a rebind; it never reports unchanged for lack of Token.
        @kernel sa_spec(x) = begin
            y = x + 1
        end
        @kernel sb_spec(x) = begin
            y = x + 2
        end
        capA = RKS.kernel_registration(sa_spec)
        @test capA.token === nothing                                 # stateless: no Token
        @test !RKS.kernel_rebound(capA, sa_spec)                     # same spec ⇒ unchanged
        @test RKS.kernel_rebound(capA, sb_spec)                      # DISTINCT stateless ⇒ rebind
        @test RKS.kernel_rebound(capA, leapfrog!)                    # rebound to a Token kind
    end

    @testset "copy!! RK-core intrinsic — registration contract boundary" begin
        reg = RKS.kernel_registration(copy!!)
        @test reg.kind === :intrinsic
        @test reg.subject === :dest
        @test reg.is_bang_bang
        @test reg.token === RKS.kernel_token(copy!!)
        @test reg.token isa Symbol                       # stable intrinsic Token (not a gensym)
        @test reg.write_roots == () && reg.read_roots == ()   # NO manual roots / effect closure
        # direct/unprepared execution REJECTS actionably — no hidden plan/deepcopy/fallback
        @test_throws ArgumentError copy!!(zeros(2), ones(2))
        @test_throws ArgumentError copy!!(1, 2)
        # exported for unqualified HMC author use
        @test copy!! === ReactiveKernelMethods.copy!!
    end

    @testset "recipe-source provenance: frozen capture + kernel_recipe_ast" begin
        skel = StatefulRecipeSrcFixture
        ast = RKS.kernel_recipe_ast(skel)
        @test ast isa Expr && ast.head === :block

        # (gate 2) recipe SOURCE round-trips the conditional/index/Ref statements in
        # authored order, structure intact.
        stmts = filter(s -> !(s isa LineNumberNode), ast.args)
        @test length(stmts) == 2
        @test stmts[1] == :(fwd = Ref(fwdbwd[gofwd ? 1 : 2]))
        @test stmts[2] == :(bwd = Ref(fwdbwd[gofwd ? 2 : 1]))

        # (gate 3) each call thaws a FRESH copy; mutating one does not change a later
        # read.
        ast2 = RKS.kernel_recipe_ast(skel)
        @test ast2 == ast && ast2 !== ast
        empty!(ast.args); push!(ast.args, :corrupted)     # corrupt the first copy
        ast3 = RKS.kernel_recipe_ast(skel)
        @test ast3 != ast                                  # stored source untouched
        @test filter(s -> !(s isa LineNumberNode), ast3.args)[1] ==
              :(fwd = Ref(fwdbwd[gofwd ? 1 : 2]))

        # (gate 4) capture is a value fixed at expansion — no runtime-state input, so
        # repeated reads are stable regardless of prior mutation.
        @test RKS.kernel_recipe_ast(skel) == ast2

        # (gate 5) NO Expr / Vector / Dict lives in the stored frozen form.
        stored = getfield(skel, :recipe_source)
        @test stored isa Tuple
        @test _frozen_all_immutable(stored)
        @test all(n -> n isa RKS._FrozenExpr, stored)

        # definition module retained for hygienic resolution of the captured names.
        @test RKS.kernel_module(skel) isa Module
    end

    @testset "freeze/thaw AST round-trips; no mutable node survives freezing" begin
        for src in (:(fwd = Ref(fwdbwd[gofwd ? 1 : 2])),
                    :(bwd = Ref(fwdbwd[gofwd ? 2 : 1])),
                    :(y = f(:sym, x[i], a ? b : c)))
            fr = RKS._kernel_freeze_ast(src)
            @test fr isa RKS._FrozenExpr
            @test _frozen_all_immutable(fr)                      # (gate 5) exact structure
            thawed = RKS._kernel_thaw_ast(fr)
            @test _ast_roundtrip_equal(thawed, src) && thawed !== src # (gate 2) round-trip, fresh
        end

        # a thawed copy is fully detached — mutating it can't reach the frozen node.
        fr = RKS._kernel_freeze_ast(:(fwd = Ref(fwdbwd[gofwd ? 1 : 2])))
        t1 = RKS._kernel_thaw_ast(fr)
        t1.args[1] = :zzz
        @test _ast_roundtrip_equal(
            RKS._kernel_thaw_ast(fr), :(fwd = Ref(fwdbwd[gofwd ? 1 : 2])))

        # a QuoteNode wrapping an Expr is frozen too — no raw Expr survives (gate 5).
        qn = Expr(:(=), :x, QuoteNode(Expr(:call, :+, :a, :b)))
        frq = RKS._kernel_freeze_ast(qn)
        @test _frozen_all_immutable(frq)
        @test _ast_roundtrip_equal(RKS._kernel_thaw_ast(frq), qn)
    end

    @testset "freeze soundness: mutable containers round-trip, others reject" begin
        # (gate 5, generic) raw / QuoteNode-nested Vector+Dict and a Tuple-containing-
        # mutable all freeze so NO mutable object survives, and thaw a FRESH exact copy.
        for src in (Expr(:call, :f, [1, 2, 3]),                    # raw Vector leaf
                    Expr(:call, :g, Dict(:a => 1, :b => 2)),       # raw Dict leaf
                    Expr(:(=), :x, QuoteNode([1, 2])),             # QuoteNode-nested Vector
                    Expr(:(=), :y, QuoteNode(Dict(1 => 2))),       # QuoteNode-nested Dict
                    Expr(:call, :h, (1, [2, 3], Dict(:k => 4))),   # Tuple hiding mutables
                    Expr(:call, :k, (a = 1, b = [2, 3])),          # NamedTuple hiding a Vector
                    Expr(:call, :m, :p => Dict(1 => 2)))           # Pair hiding a Dict
            fr = RKS._kernel_freeze_ast(src)
            @test _frozen_all_immutable(fr)                        # no mutable object survives
            thawed = RKS._kernel_thaw_ast(fr)
            @test _ast_roundtrip_equal(thawed, src) && thawed !== src # exact fresh round-trip
            @test _types_match(thawed, src)                        # …incl. EXACT concrete typeof
        end

        # a thawed container is fully detached — mutating it can't reach the frozen store.
        fr = RKS._kernel_freeze_ast(Expr(:call, :f, [1, 2, 3]))
        t = RKS._kernel_thaw_ast(fr)
        push!(t.args[2], 99)                                       # mutate the thawed Vector
        @test _ast_roundtrip_equal(
            RKS._kernel_thaw_ast(fr), Expr(:call, :f, [1, 2, 3]))

        # an UNSUPPORTED mutable leaf is REJECTED, not silently retained — bare, and
        # nested inside a QuoteNode or a Tuple.
        @test_throws ArgumentError RKS._kernel_freeze_ast(Expr(:call, :f, Set([1, 2])))
        @test_throws ArgumentError RKS._kernel_freeze_ast(Expr(:call, :f, _AdvMutableLeaf(1)))
        @test_throws ArgumentError RKS._kernel_freeze_ast(QuoteNode(Set([1])))
        @test_throws ArgumentError RKS._kernel_freeze_ast(Expr(:call, :f, (1, Set([2]))))
        # a non-`Dict` AbstractDict is not generically reconstructable → REJECT (do NOT
        # silently thaw it as a base `Dict`).
        @test_throws ArgumentError RKS._kernel_freeze_ast(Expr(:call, :f, IdDict(1 => 2)))

        # concrete container types are reconstructed EXACTLY, not widened to Any.
        @test typeof(RKS._kernel_thaw_ast(RKS._kernel_freeze_ast([1, 2, 3]))) === Vector{Int}
        @test typeof(RKS._kernel_thaw_ast(RKS._kernel_freeze_ast(Dict(:a => 1)))) ===
              Dict{Symbol,Int}
        @test typeof(RKS._kernel_thaw_ast(RKS._kernel_freeze_ast((1, [2, 3])))) ===
              Tuple{Int,Vector{Int}}

        # a MUTABLE custom AbstractString reaches mutable storage → REJECT (bare,
        # QuoteNode-nested, Expr-nested); it is NEVER retained by identity.
        @test_throws ArgumentError RKS._kernel_freeze_ast(_EvilString(UInt8[0x61]))
        @test_throws ArgumentError RKS._kernel_freeze_ast(QuoteNode(_EvilString(UInt8[0x61])))
        @test_throws ArgumentError RKS._kernel_freeze_ast(Expr(:call, :f, _EvilString(UInt8[0x61])))

        # a plain String is the exceptional safe atom; a genuinely-immutable string wrapper
        # (SubString: a String + Ints) passes the GENERIC recursive field proof and is
        # retained (safe — immutable) and round-trips.
        @test RKS._kernel_thaw_ast(RKS._kernel_freeze_ast("s")) === "s"
        let ss = SubString("hello", 1, 3)
            @test _frozen_all_immutable(RKS._kernel_freeze_ast(ss))
            @test RKS._kernel_thaw_ast(RKS._kernel_freeze_ast(ss)) === ss
        end

        # generic assertion on the REAL captured fixture: no mutable object in the store.
        @test _frozen_all_immutable(getfield(StatefulRecipeSrcFixture, :recipe_source))
    end

    @testset "(4) short/long detection on the plain fixture" begin
        obj = StatefulObjFixture
        @test obj isa RKS._StatefulKernelSkeleton
        @test RKS.kernel_spec(obj) isa KernelSpec
        ms = RKS.kernel_methods(obj)
        @test length(ms) == 2
        @test (ms[1].name, ms[1].form, ms[1].argnames) ==
              (:leapfrog!, :short, ())
        @test (ms[2].name, ms[2].form, ms[2].argnames) ==
              (:refresh!, :long, (:rng,))
    end

    @testset "definition module is exposed for hygienic op GlobalRefs" begin
        @test RKS.kernel_module(StatefulOneFixture) === @__MODULE__
        @test RKS.kernel_module(StatefulObjFixture) isa Module
    end

    @testset "(2) unique per-definition Token + object/view skeletons" begin
        @test RKS.kernel_token(StatefulOneFixture) !== RKS.kernel_token(StatefulTwoFixture)
        tok = RKS.kernel_token(StatefulOneFixture)
        object = RKS.KernelObject{tok,Nothing,Nothing}(nothing, nothing)
        @test RKS.kernel_token(object) === tok
        @test RKS.kernel_token(typeof(object)) === tok
        view = RKS.KernelView{typeof(object),:fwd}(object)
        @test RKS.kernel_view_path(view) === :fwd
        @test RKS.kernel_view_parent(view) === object
        @test typeof(RKS.KernelView{typeof(object),:bwd}(object)) !== typeof(view)
    end

    @testset "Mode-2 retains full authored signature + peeled call (A)" begin
        m = only(RKS.kernel_methods(richmode!))
        @test m.name === :richmode!
        sig = m.signature
        @test sig isa Expr && sig.head === :call
        @test sig.args[1] === :richmode!
        @test sig.args[3] === :p                              # first positional, IN ORDER
        @test sig.args[4] isa Expr && sig.args[4].head === :kw  # `s` carries a default
        s = string(sig)
        @test occursin("Float64", s) && occursin("2.0", s)    # annotation + positional default
        @test occursin("tol", s) && occursin("0.001", s)      # keyword name + default
        @test m.call isa Expr && m.call.head === :call        # peeled call present
        # leapfrog!'s positional + keyword retained verbatim — poc reads the signature,
        # it does NOT reconstruct one from spec port keys.
        lm = only(RKS.kernel_methods(leapfrog!))
        @test occursin("phasepoint", string(lm.signature)) &&
              occursin("stepsize", string(lm.signature))
        @test :phasepoint in RKS.kernel_port_names(leapfrog!)
    end

    @testset "method AST fresh/frozen isolation + type fidelity (B)" begin
        # Mode-1: fresh thawed ASTs each call — distinct objects, equal content
        a = RKS.kernel_methods(StatefulSigFixture)
        b = RKS.kernel_methods(StatefulSigFixture)
        @test a[1].signature == b[1].signature && a[1].signature !== b[1].signature
        @test a[1].call == b[1].call && a[1].call !== b[1].call
        @test a[1].body == b[1].body && a[1].body !== b[1].body
        # corrupting a thawed copy cannot reach the store or a later read
        orig = deepcopy(a[2].signature)
        empty!(a[2].signature.args)
        push!(a[2].signature.args, :corrupted)
        @test RKS.kernel_methods(StatefulSigFixture)[2].signature == orig
        # type fidelity: the `where`-clause signature round-trips as an Expr with `where`
        @test occursin("where", string(RKS.kernel_methods(StatefulSigFixture)[2].signature))
        # Mode-2 signature/call are frozen/thawed too
        m1 = only(RKS.kernel_methods(leapfrog!))
        m2 = only(RKS.kernel_methods(leapfrog!))
        @test m1.signature == m2.signature && m1.signature !== m2.signature
        @test m1.call !== m2.call
    end

    @testset "Mode-2 owner-spec snapshot: fresh reconstruct each call" begin
        @test RKS.kernel_spec(leapfrog!) isa KernelSpec
        @test RKS.kernel_spec(leapfrog!) !== RKS.kernel_spec(leapfrog!)
    end

    @testset "registered-callee identity snapshot at definition time (D)" begin
        CR = RKS._CapturedCalleeRef
        # genuine BARE call → captured registration, keyed by the AUTHORED SLOT. A key
        # reconstructed FRESH from the authored GlobalRef/field (not reused from the
        # stored tuple) finds the capture — value-semantic ==/hash.
        bref = CR(GlobalRef(@__MODULE__, :leapfrog!), nothing)
        reg = RKS.kernel_callee_registration(owner_calls_leapfrog, bref)
        @test reg !== nothing
        @test reg.token === RKS.kernel_token(leapfrog!) && reg.kind === :free_method
        @test bref == CR(GlobalRef(@__MODULE__, :leapfrog!), nothing)   # value-semantic key
        @test hash(bref) == hash(CR(GlobalRef(@__MODULE__, :leapfrog!), nothing))
        # keys carry the authored SLOT (GlobalRef + field), never a raw Expr
        @test all(cc -> cc.ref isa CR && cc.ref.slot isa GlobalRef,
                  RKS.kernel_callee_registrations(owner_calls_leapfrog))
        # retained target/source are deeply-immutable registered classes, NOT a live spec
        for cc in RKS.kernel_callee_registrations(owner_calls_leapfrog)
            @test !(cc.target isa KernelSpec) && !(cc.registration.source isa KernelSpec)
        end

        # QUALIFIED `M.f` → key is (module-slot, field). Bare `copy!!` and `M.copy!!` do
        # NOT collapse to the same key.
        qref = CR(GlobalRef(@__MODULE__, :M), Symbol("copy!!"))
        qreg = RKS.kernel_callee_registration(owner_calls_qualified, qref)
        @test qreg !== nothing && qreg.kind === :intrinsic && qreg.token === RKS.kernel_token(copy!!)
        @test qref != CR(GlobalRef(@__MODULE__, Symbol("copy!!")), nothing)

        # tokenless STATELESS direct call REJECTED; `:quote`/deferred + sibling not scanned
        @test_throws ArgumentError RKS._kernel_capture_callees(@__MODULE__, (:plain_stateless,))
        @test isempty(RKS._kernel_body_callee_refs(:(y = :(leapfrog!(z))), Set{Symbol}()))
        @test isempty(RKS._kernel_body_callee_refs(:(sib!(x)), Set((:sib!,))))

        # OWNER FIELD/KWARG exclusion: a registered global `step_f` does NOT get captured
        # from `step_f(fwd)` where `step_f` is the owner kwarg (factory-time field).
        @test RKS.kernel_callee_registration(nuts_state_fielded,
                  CR(GlobalRef(@__MODULE__, :step_f), nothing)) === nothing
        @test isempty(RKS.kernel_callee_registrations(nuts_state_fielded))

        # TWO-METHOD collision (PER-BODY): a formal `gf` in method A must NOT suppress the
        # genuine global `gf` call in method B.
        greg = RKS.kernel_callee_registration(owner_two_methods, CR(GlobalRef(@__MODULE__, :gf), nothing))
        @test greg !== nothing && greg.token === RKS.kernel_token(gf)

        # REBIND-BEFORE-ACCESS via a NON-const alias: the captured identity is DETACHED.
        aref = CR(GlobalRef(@__MODULE__, :mycallee), nothing)
        @test RKS.kernel_callee_registration(owner_calls_rebindable, aref).token ===
              RKS.kernel_token(leapfrog!)
        @test !RKS.kernel_callee_rebound(owner_calls_rebindable, aref)   # not yet rebound
        global mycallee = nuts!!                                          # rebind the alias
        @test RKS.kernel_callee_registration(owner_calls_rebindable, aref).token ===
              RKS.kernel_token(leapfrog!)                                 # STILL leapfrog! (detached)
        @test RKS.kernel_callee_rebound(owner_calls_rebindable, aref)     # drift detected

        # REBIND the QUALIFIER MODULE M: the accessor still finds the authored key and
        # reports rebound — never downgrades to opaque.
        @test !RKS.kernel_callee_rebound(owner_calls_qualified, qref)     # M still ReactiveKernelMethods
        global M = Base                                                   # rebind the module
        @test RKS.kernel_callee_registration(owner_calls_qualified, qref).kind === :intrinsic
        @test RKS.kernel_callee_rebound(owner_calls_qualified, qref)      # M.copy!! no longer resolves
    end
end

end # module TestKernelStateful
