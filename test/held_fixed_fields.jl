# A field that an equation of a held state fixes when the method is built: `centering` of `inner`, which is `nothing` where
# the method is given no prior. The run has no quantity for it. The held state's own text was always built for the value.
# The text that holds the state read `inner.centering` as a quantity `inner_centering`. Up to 0.1.105 the build stopped
# there, and where the call gave an input of that name, the holder took the arm for a value and the held state the other.
#
# Each text is built with a prior and without one. The numbers are those of Julia, written down by hand.
module TestHeldFixedFields

using Test, ReactiveKernelMethods
import ReactiveKernelsJAX
using ReactiveKernelMethods: @kernel

@kernel part(n, prior) = begin
    centering = isnothing(prior) ? nothing : prior.shift
    add!() = begin
        if isnothing(centering)
            n += 1
        else
            n += centering
        end
    end
end
@kernel middle(n, prior) = begin
    inner = part(n, prior)
    go!() = begin
        add!(inner)
    end
end
@kernel taker(m, by) = begin
    bump!() = begin
        if isnothing(by)
            m += 1
        else
            m += by
        end
    end
end
@kernel tell!(t, out) = begin
    if isnothing(t.centering)
        out.v = 10.0
    else
        out.v = 20.0 + t.centering
    end
end
@kernel moded(n, cfg) = begin
    mode = cfg.mode
    enabled = cfg.on
    add!() = begin
        if mode === :plain
            n += 1
        else
            n += 100
        end
        n += enabled ? 0.25 : 0.5
    end
end
@kernel switched(n, cfg) = begin
    enabled = cfg.on
    add!() = begin
        n += enabled ? 1 : 100
    end
end
@kernel optional(n; by=nothing) = begin
    add!() = begin
        if isnothing(by)
            n += 1
        else
            n += by
        end
    end
end
@kernel clears(n) = begin
    clear!() = begin
        n += 1
        seen = nothing
    end
end
# The header has an input with the name that the field of `inner` has in the method.
@kernel names_it(n, prior, inner_centering) = begin
    inner = part(n, prior)
    go!() = begin
        add!(inner)
        kept = isnothing(inner.centering) ? 10.0 + inner_centering : 20.0
    end
end
whole(t) = t.enabled ? 10.0 : 20.0
asked(t) = isnothing(t.centering) ? 10.0 : 20.0 + t.centering
first_asked(t) = asked(t[1]) + t[2]
fields(t) = Float64(length(t))
mode_of(t) = t.mode === :plain ? 10.0 : 20.0
tabled(t) = t.cfg.mode === :plain ? 10.0 : 20.0

# The state `t` of the lines `equations` and of an update `step!` of the lines `update`.
const TEXTS = Ref(0)
text(header, equations, update) = Core.eval(@__MODULE__, Meta.parse(
    "@kernel text_$(TEXTS[] += 1)($header) = begin\n$equations\nstep!() = begin\n$update\nend\nend"))
built(state, inputs, outputs; options...) =
    Base.invokelatest(compile_state_transition, state, :step!, inputs; outputs, options...)
# What the method gives, by the interpreter and as compiled Julia.
function gives(state, inputs, expected; options...)
    method = built(state, inputs, keys(expected); options...)
    @test isequal(NamedTuple(Base.invokelatest(run!, method)), expected)
    @test isequal(NamedTuple(Base.invokelatest(transition!, Base.invokelatest(prepare_julia, method))), expected)
end
const PART = "inner = part(n, prior)"
const ASKS = """
    if isnothing(READ)
        r = 10.0
    else
        r = 20.0 + READ
    end"""
asks(read) = replace(ASKS, "READ" => read)
# A text, the name that the field has in `inputs` and `outputs`, and `(n, r)` without a prior and with the shift 0.5.
const ARMS = [
    "a condition in an update" => (PART, "add!(inner)\n$(asks("inner.centering"))", :inner_centering, (2.0, 10.0), (1.5, 20.5)),
    "`!== nothing`" => (PART, "add!(inner)\nr = inner.centering !== nothing ? 20.0 + inner.centering : 10.0",
        :inner_centering, (2.0, 10.0), (1.5, 20.5)),
    "an equation" => ("$PART\nshown = isnothing(inner.centering) ? 1.0 : 2.0 * inner.centering", "add!(inner)\nr = shown",
        :inner_centering, (2.0, 1.0), (1.5, 1.0)),
    "two dots deep" => ("outer = middle(n, prior)", "go!(outer)\n$(asks("outer.inner.centering"))", :outer_inner_centering,
        (2.0, 10.0), (1.5, 20.5)),
    "the input of another state" => ("$PART\nm = 3.0\nother = taker(m, inner.centering)",
        "add!(inner)\nbump!(other)\nr = other.m", :inner_centering, (2.0, 4.0), (1.5, 3.5)),
    "a name that an equation gives the field" => ("$PART\nmine = inner.centering", "add!(inner)\n$(asks("mine"))",
        :inner_centering, (2.0, 10.0), (1.5, 20.5)),
    "a name that an update gives the field" => (PART, "add!(inner)\nmine = inner.centering\n$(asks("mine"))",
        :inner_centering, (2.0, 10.0), (1.5, 20.5)),
    "a field of a named tuple" => (PART, "add!(inner)\nrec = (; at=inner.centering, more=1.0)\n$(asks("rec.at"))",
        :inner_centering, (2.0, 10.0), (1.5, 20.5)),
    "an argument" => ("$PART\nshow!(by) = begin\n$(asks("by"))\nend", "add!(inner)\nshow!(inner.centering)",
        :inner_centering, (2.0, 10.0), (1.5, 20.5)),
    "the name alone" => (PART, "add!(inner)\n$(asks("inner_centering"))", :inner_centering, (2.0, 10.0), (1.5, 20.5)),
    "a write that the other arm has" => (PART, """
        add!(inner)
        r = 1.0
        if !isnothing(inner.centering)
            inner.centering = 3.0
            r = 2.0
        end""", :inner_centering, (2.0, 1.0), (1.5, 2.0)),
    "a copy that is written back" => (PART, "snap = inner\nadd!(inner)\nadd!(inner)\ninner = snap\nadd!(inner)\n" *
        asks("inner.centering"), :inner_centering, (2.0, 10.0), (1.5, 20.5)),
]
const NONE, SOME = (; n=1.0, r=0.0, prior=nothing), (; n=1.0, r=0.0, prior=(; shift=0.5))

@testset "the holder reads what its held state fixed: $name" for (name, (equations, update, slot, none, some)) in ARMS
    state = text("n, prior, r", equations, update)
    gives(state, NONE, NamedTuple{(:n, :r)}(none))
    gives(state, SOME, NamedTuple{(:n, :r)}(some))
    # An input with the name of the field changes nothing, as where the state is held by none (below).
    gives(state, merge(NONE, NamedTuple{(slot,)}((7.0,))), NamedTuple{(:n, :r)}(none))
end

@testset "a state that is held by none" begin
    state = text("prior, r", "centering = isnothing(prior) ? nothing : prior.shift", asks("centering"))
    gives(state, (; r=0.0, prior=nothing), (; r=10.0))
    gives(state, (; r=0.0, prior=nothing, centering=7.0), (; r=10.0))
end

@testset "an update that is handed the held state" begin
    state = text("n, prior, out", PART, "add!(inner)\ntell!(inner, out)")
    gives(state, (; n=1.0, prior=nothing, out=(; v=0.0)), (; n=2.0, out=(; v=10.0)))
    gives(state, (; n=1.0, prior=nothing, out=(; v=0.0), inner_centering=7.0), (; n=2.0, out=(; v=10.0)))
    gives(state, (; n=1.0, prior=(; shift=0.5), out=(; v=0.0)), (; n=1.5, out=(; v=20.5)))
end

@testset "a `Symbol` and a `Bool` of a table of `constants`" begin
    state = text("n, r", "inner = moded(; n, cfg=rule)", """
        add!(inner)
        if inner.mode === :plain
            r = 10.0
        else
            r = 20.0
        end
        r += inner.enabled ? 1.0 : 2.0""")
    inputs = (; n=1.0, r=0.0)
    for (mode, on, expected) in ((:plain, true, (; n=2.25, r=11.0)), (:plain, false, (; n=2.5, r=12.0)),
            (:other, true, (; n=101.25, r=21.0)), (:other, false, (; n=101.5, r=22.0)))
        constants = (; rule=(; mode, on))
        gives(state, inputs, expected; constants)
        gives(state, merge(inputs, (; inner_enabled=!on)), expected; constants)
    end
    # The same value in a copy, for a function that takes the state whole, and as a number.
    for (update, r) in ("snap = inner\nadd!(inner)\nr = snap.enabled ? 10.0 : 20.0" => 10.0,
            "add!(inner)\nr = whole(inner)" => 10.0, "add!(inner)\nr = 3.0 * inner.enabled" => 3.0)
        state = text("n, r", "inner = switched(; n, cfg=rule)", update)
        for more in ((;), (; inner_enabled=false))
            gives(state, merge(inputs, more), (; n=2.0, r); constants=(; rule=(; on=true)))
        end
    end
end

# A copy and a splat have names of their own for the fields, and a line can give one a value of the run.
@testset "a copy of the held state: $name" for (name, equations, update, none, some) in (
        ("asked", PART, "snap = inner\nadd!(inner)\n$(asks("snap.centering"))", 10.0, 20.5),
        ("`copy(inner)`", PART, "snap = copy(inner)\nadd!(inner)\n$(asks("snap.centering"))", 10.0, 20.5),
        ("of a copy", PART, "snap = inner\nlast = snap\n$(asks("last.centering"))", 10.0, 20.5),
        ("asked by the name that the method gives the field", PART, "snap = inner\n$(asks("snap_centering"))", 10.0, 20.5),
        ("as an argument", "$PART\nshow!(by) = begin\n$(asks("by"))\nend", "snap = inner\nshow!(snap.centering)", 10.0, 20.5),
        ("to a function", PART, "snap = inner\nadd!(inner)\nr = asked(snap)", 10.0, 20.5),
        ("to a function that counts its fields", PART, "snap = inner\nr = fields(snap)", 3.0, 3.0),
        ("in a tuple", PART, "snap = inner\nr = first_asked((snap, 1.0))", 11.0, 21.5),
        ("a splat", PART, "rec = (; inner..., extra=2.0)\nadd!(inner)\n$(asks("rec.centering"))", 10.0, 20.5),
        ("a splat to a function", PART, "rec = (; inner..., extra=2.0)\nr = asked(rec)", 10.0, 20.5),
        ("a splat that the line gives a value", PART, "rec = (; inner..., centering=3.0)\n$(asks("rec.centering"))", 23.0, 23.0),
        # A line before the read gives the field a value of the run.
        ("written, then read", PART, "snap = inner\nsnap.centering = 3.0\nr = snap.centering", 3.0, 3.0),
        ("written, then asked", PART, "snap = inner\nsnap.centering = 3.0\n$(asks("snap.centering"))", 23.0, 23.0),
        ("written in both arms", PART, "snap = inner\nif n > 5\nsnap.centering = 3.0\nelse\nsnap.centering = 4.0\nend\n" *
            asks("snap.centering"), 24.0, 24.0),
        ("written and asked in one arm", PART, "snap = inner\nif n < 5\nsnap.centering = 3.0\n$(asks("snap.centering"))\nend",
            23.0, 23.0),
        ("written and asked in a loop", PART, "snap = inner\nfor i in 1:2\nsnap.centering = 3.0\n$(asks("snap.centering"))\nend",
            23.0, 23.0),
        ("written and asked by that name in a loop", PART, "snap = inner\nfor i in 1:2\nsnap.centering = 3.0\n" *
            "$(asks("snap_centering"))\nend", 23.0, 23.0),
        ("of a copy that was written", PART, "snap = inner\nsnap.centering = 3.0\nlast = snap\n$(asks("last.centering"))",
            23.0, 23.0),
        ("written by an update that asks it then", "$PART\nset!(t) = begin\nt.centering = 3.0\n$(asks("t.centering"))\nend",
            "snap = inner\nset!(snap)", 23.0, 23.0))
    state = text("n, prior, r", equations, update)
    gives(state, NONE, (; r=none))
    gives(state, SOME, (; r=some))
end
@testset "a copy of a held state with a `Symbol`" for (mode, r) in ((:plain, 10.0), (:other, 20.0))
    for update in ("snap = inner\nif snap.mode === :plain\nr = 10.0\nelse\nr = 20.0\nend", "snap = inner\nr = mode_of(snap)")
        gives(text("n, r", "inner = moded(; n, cfg=rule)", update), (; n=1.0, r=0.0), (; r); constants=(; rule=(; mode, on=true)))
    end
end
# The fourth gave 20 without an error up to 0.1.105, where Julia gives 10: its read asks only whether the field is `nothing`.
@testset "refused, a copy's field that holds both: $name" for (name, update, words) in (
        ("asked, then written", "snap = inner\n$(asks("snap.centering"))\nsnap.centering = 3.0", "another line gives"),
        ("in a loop", "snap = inner\nfor i in 1:2\n$(asks("snap.centering"))\nsnap.centering = 3.0\nend", "another line gives"),
        ("to a function, then written", "snap = inner\nr = asked(snap)\nsnap.centering = 3.0", "another line gives"),
        ("written under a condition", "snap = inner\nif n > 5\nsnap.centering = 3.0\nend\n" *
            "r = isnothing(snap.centering) ? 10.0 : 20.0", "under a condition or in a loop"),
        ("written under a condition, asked under another", "snap = inner\nif n > 5\nsnap.centering = 3.0\nend\nif n < 5\n" *
            "r = isnothing(snap.centering) ? 10.0 : 20.0\nend", "under a condition or in a loop"),
        ("asked in the line that writes it", "snap = inner\nsnap.centering = isnothing(snap.centering) ? 1.0 : 2.0\n" *
            "r = snap.centering", "another line gives"))
    state = text("n, prior, r", PART, update)
    @test_throws words built(state, NONE, (:r,))
    @test_throws "`inner.field`" built(state, NONE, (:r,))
    # With a prior the field is a value of the run in the copy too.
    @test built(state, SOME, (:r,)) isa Any
end

# A line writes the copy's field in some runs only, here in none, and the copy is used as a whole after it. The field is
# `nothing` in Julia then, and the run has no value for it.
@testset "a copy's field that only some runs write: $(said), $name" for (said, write) in (
            ("under a condition", "if n > 5\nsnap.centering = 3.0\nend"),
            ("in a loop that takes no step", "for i in 1:m\nsnap.centering = 3.0\nend")),
        (name, use, out) in (
            ("asked", "r = isnothing(snap.centering) ? 10.0 : 20.0", :r),
            ("asked by the name that the method gives the field", "r = isnothing(snap_centering) ? 10.0 : 20.0", :r),
            ("to a function", "r = asked(snap)", :r),
            ("to a function that counts its fields", "r = fields(snap)", :r),
            ("in a tuple", "r = first_asked((snap, 1.0))", :r),
            ("a copy of it, asked", "last = snap\nr = isnothing(last.centering) ? 10.0 : 20.0", :r),
            ("a copy of it, to a function", "last = snap\nr = asked(last)", :r),
            ("a splat of it, asked", "rec = (; snap..., extra=2.0)\nr = isnothing(rec.centering) ? 10.0 : 20.0", :r),
            ("a splat of it, to a function", "rec = (; snap..., extra=2.0)\nr = asked(rec)", :r),
            ("an output", "r = 1.0", :snap),
            ("a copy of it as an output", "last = snap", :last),
            ("a splat of it as an output", "rec = (; snap..., extra=2.0)", :rec))
    state = text("n, prior, r, m", PART, "snap = inner\n$write\n$use")
    none, some = merge(NONE, (; m=0)), merge(SOME, (; m=0))
    @test_throws "under a condition or in a loop" built(state, none, (out,))
    @test built(state, some, (out,)) isa Any
end
@testset "a copy's field that a line writes in every run after that" begin
    first_write = "snap = inner\nif n > 5\nsnap.centering = 3.0\nend\n"
    state = text("n, prior, r", PART, first_write * "snap.centering = 4.0\nr = asked(snap)")
    gives(state, NONE, (; r=24.0, snap=(; n=1.0, prior=nothing, centering=4.0)))
    # A field of the copy that is a value of the run in every run can be read beside it.
    gives(text("n, prior, r", PART, first_write * "r = snap.n"), NONE, (; r=1.0))
end

# The copy is made a second time, after a line gave its field a value of the run. Julia's field is the one of `inner` again,
# which is `nothing` without a prior. The run has no value for that, so the second copy is refused.
@testset "a copy that is made a second time, $name: $(rsplit(make, " = "; limit=2)[2])" for
        make in ("snap = inner", "snap = copy(inner)", "snap = (; inner..., extra=2.0)"),
        (name, again, centering) in (
            ("after the write", make, 0.5),
            ("and written again", "$make\nsnap.centering = 4.0", 4.0),
            ("in an arm that the run takes", "if n < 5\n$make\nend", 0.5),
            ("in an arm that the run does not take", "if n > 5\n$make\nend", 3.0),
            ("in both arms", "if n > 5\n$make\nelse\n$make\nend", 0.5))
    lines = "$make\nsnap.centering = 3.0\n$again\n"
    for (use, r) in (("r = asked(snap)", 20.0 + centering), ("r = isnothing(snap.centering) ? 1.0 : 2.0", 2.0),
            ("r = isnothing(snap_centering) ? 1.0 : 2.0", 2.0))
        state = text("n, prior, r", PART, lines * use)
        @test_throws "`inner_centering`, which is nothing, fixed when the method is built" built(state, NONE, (:r,))
        gives(state, SOME, (; r))
    end
    state = text("n, prior, r", PART, lines)
    @test_throws "`inner_centering`, which is nothing, fixed when the method is built" built(state, NONE, (:snap,))
    @test Base.invokelatest(run!, built(state, SOME, (:snap,))).snap.centering == centering
end
@testset "a copy that each round of a loop makes again, $name" for (name, round, r) in (
        ("before the write", "snap = inner\nsnap.centering = 3.0", 23.0), ("after the write", "snap.centering = 3.0\nsnap = inner", 20.5))
    state = text("n, prior, r", PART, "snap = inner\nfor i in 1:2\n$round\nend\nr = asked(snap)")
    @test_throws r"which is nothing|is nothing, which the build knew" built(state, NONE, (:r,))
    gives(state, SOME, (; r))
end

# Two entries of one method, as the warm-up chain has them (src/warmuphmc.jl). Each is run by itself here.
function two_entries(state, inputs, output)
    R = ReactiveKernelMethods
    ctx = R._transition_source(inputs, (;), (output,), :runtime)
    bodies, records, storage = R._kernel_bodies(ctx, (state,), (:first!, :second!), (;), (;), (;); phases=(;), stored_outside=())
    kept = get(records, output, output)
    graph = R.method_graph(ctx, bodies...; outputs=filter(n -> n isa Symbol, Any[kept]))
    map(bodies) do body
        R._sampler_transition(R.MethodSpec(graph, body), R.method_prototypes(ctx), R._entry_with_storage(keys(inputs), storage),
            (R._output_slot(records, output),); names=(output,), cache_mode=:auto, hinted=(), listed=n -> R._listed(ctx, n))
    end
end
@testset "two entries make the copy, $name" for (name, first_lines, second_lines, centerings) in (
        ("the first writes its field", "snap = inner\nsnap.centering = 3.0", "snap = inner", (3.0, 0.5)),
        ("the second writes its field", "snap = inner", "snap = inner\nsnap.centering = 3.0", (0.5, 3.0)),
        ("both write its field", "snap = inner\nsnap.centering = 3.0", "snap = inner\nsnap.centering = 4.0", (3.0, 4.0)),
        ("the second writes it under a condition", "snap = inner\nsnap.centering = 3.0",
            "snap = inner\nif n > 5\nsnap.centering = 4.0\nend", (3.0, 0.5)))
    for (use, output, value) in (("r = asked(snap)", :r, c -> 20.0 + c), ("r = isnothing(snap.centering) ? 1.0 : 2.0", :r, c -> 2.0),
            ("", :snap, c -> (; n=1.0, prior=(; shift=0.5), centering=c)))
        name = "two_$(TEXTS[] += 1)"
        state = Core.eval(@__MODULE__, Meta.parse("@kernel $name(n, prior, r) = begin\n$PART\n" *
            "first!() = begin\n$first_lines\n$use\nend\nsecond!() = begin\n$second_lines\n$use\nend\nend"))
        @test_throws r"which is nothing|read as nothing|is nothing, which the build knew" two_entries(state, NONE, output)
        for (method, centering) in zip(two_entries(state, SOME, output), centerings)
            @test only(Base.invokelatest(run!, method)) == value(centering)
        end
    end
end

@testset "a function that is given the whole state" begin
    state = text("n, prior, r", PART, "add!(inner)\nr = asked(inner)")
    gives(state, NONE, (; n=2.0, r=10.0))
    gives(state, merge(NONE, (; inner_centering=7.0)), (; n=2.0, r=10.0))
    gives(state, SOME, (; n=1.5, r=20.5))
    # It gets every field: `n`, `prior` and `centering`.
    state = text("n, prior, r", PART, "r = fields(inner)")
    gives(state, NONE, (; r=3.0))
    gives(state, SOME, (; r=3.0))
    state = text("n, r", "inner = moded(; n, cfg=rule)", "r = mode_of(inner)")
    gives(state, (; n=1.0, r=0.0), (; r=10.0); constants=(; rule=(; mode=:plain, on=true)))
    gives(state, (; n=1.0, r=0.0), (; r=20.0); constants=(; rule=(; mode=:other, on=true)))
    # A record among the outputs has such a field only where the run has a value for it.
    state = text("n, prior, r", PART, "snap = inner\nr = asked(inner)")
    gives(state, NONE, (; r=10.0, snap=(; n=1.0, prior=nothing)))
    gives(state, SOME, (; r=20.5, snap=(; n=1.0, prior=(; shift=0.5), centering=0.5)))
end

@testset "a table with a `Symbol` in a value of the run" for (mode, r) in ((:plain, 10.0), (:other, 20.0))
    cfg, inputs = (; mode, on=true), (; n=1.0, r=0.0)
    constants = (; rule=cfg)
    gives(text("n, r", "inner = moded(; n, cfg=rule)", "r = tabled(inner)"), inputs, (; r); constants)
    # As an output, in a named tuple of the run and by itself in one.
    gives(text("n, r", "", "rec = (; n, cfg=rule)\nn += 1"), inputs, (; n=2.0, rec=(; n=1.0, cfg)); constants)
    gives(text("n, r", "", "rec = (; n, at=rule.mode)\nn += 1"), inputs, (; n=2.0, rec=(; n=1.0, at=mode)); constants)
end

# A function on JAX gets such a field too, and one that the function does not use is no harm. C++ is in `update_syntax.jl`.
const JAX_RUN = """
import importlib, sys
sys.dont_write_bytecode = True
sys.path.insert(0, sys.argv[1])
import jax
for name, given, expected in CASES:
    transition = importlib.import_module(name).transition
    for run in (transition, jax.jit(transition)):
        result = tuple(float(x) for x in run(*given))
        assert result == expected, (name, result, expected)
print("the modules agree")
"""
twice(t) = 2.0 * t.n
says(t) = t.on ? 10.0 : 20.0
both(t) = t.mode === :plain ? 10.0 * t.n : 20.0 + t.n
sized(t) = sum(zeros(t.k) .+ t.n)
count_to(t, k) = sum(zeros(Int(k)) .+ t.n)
# A name, the equations and the update, and `(n, r)` from `n = 1` for the modes `:plain` and `:other`.
const HOLDS = "inner = moded(; n, cfg=rule)"
const DECIDED = (
    ("field", HOLDS, "r = mode_of(inner)", (1.0, 10.0), (1.0, 20.0)),
    ("nested", HOLDS, "r = tabled(inner)", (1.0, 10.0), (1.0, 20.0)),
    ("updated", HOLDS, "add!(inner)\nr = both(inner)", (2.25, 22.5), (101.25, 121.25)),
    # The copy keeps the number that it was made with.
    ("copied", HOLDS, "snap = inner\nadd!(inner)\nr = both(snap)", (2.25, 10.0), (101.25, 21.0)),
    ("joined", HOLDS, "if n > 0\nadd!(inner)\nend\nr = both(inner)", (2.25, 22.5), (101.25, 121.25)),
    ("looped", HOLDS, "i = 0\nwhile i < 2\nadd!(inner)\nr += both(inner)\ni += 1\nend", (3.5, 57.5), (201.5, 342.75)),
    ("record", "", "rec = (; n, mode=rule.mode)\nn += 1\nr = both(rec)", (2.0, 10.0), (2.0, 21.0)),
    # A size that the build fixed is known to the function in the same way.
    ("sized", "", "rec = (; n, k=rule.k)\nn += 1\nr = sized(rec)", (2.0, 3.0), (2.0, 3.0)))
@testset "a function that is given the whole state, on JAX" begin
    constants = (; rule=(; mode=:plain, on=true))
    moding(update) = text("n, r", "inner = moded(; n, cfg=rule)", update)
    inputs = (; n=1.0, r=0.0)
    asking = built(text("n, r, prior", PART, "r = asked(inner)"), (; n=1.0, r=0.0, prior=nothing), (:n, :r))
    unused = built(moding("r = twice(inner)"), inputs, (:n, :r); constants)
    for (method, r) in ((asking, 10.0), (unused, 2.0))
        @test NamedTuple(Base.invokelatest(run!, method)) == (; n=1.0, r)
    end
    # JAX holds no `Symbol`, so the function is printed together with the call that built the record.
    decided = map(DECIDED) do (name, equations, update, plain, other)
        map((:plain => plain, :other => other)) do (mode, expected)
            method = built(text("n, r", equations, update), inputs, (:n, :r); constants=(; rule=(; mode, on=true, k=3)))
            @test Tuple(Base.invokelatest(run!, method)) == expected
            "$(name)_$mode" => (method, expected)
        end
    end
    mktempdir() do dir
        write(joinpath(dir, "asking.py"), Base.invokelatest(jax_source, asking))
        write(joinpath(dir, "unused.py"), Base.invokelatest(jax_source, unused))
        cases = ["('asking', (1.0, 0.0, None), (1.0, 10.0))", "('unused', (1.0, 0.0), (1.0, 2.0))"]
        for (name, (method, expected)) in Iterators.flatten(decided)
            write(joinpath(dir, "$name.py"), Base.invokelatest(jax_source, method))
            push!(cases, "('$name', (1.0, 0.0), $expected)")
        end
        write(joinpath(dir, "run.py"), replace(JAX_RUN, "CASES" => "[" * join(cases, ", ") * "]"))
        python = get(ENV, "RK_JAX_PYTHON", "")
        if isempty(python)
            @test_skip "set RK_JAX_PYTHON to run the modules"
        else
            @test occursin("the modules agree", read(`$python -I $(joinpath(dir, "run.py")) $dir`, String))
        end
    end
end

# An input that stays the same for a run can be declared data, which makes the size known. One that the method assigns
# cannot, so the refusal does not advise it.
@testset "what a refused size on JAX advises" begin
    constants = (; rule=(; mode=:plain, on=true))
    assigned = built(text("n, r", HOLDS, "n += 1\nr = count_to(inner, n)"), (; n=1.0, r=0.0), (:n, :r); constants)
    refusal = try; Base.invokelatest(jax_source, assigned); "" catch err; sprint(showerror, err) end
    @test occursin("an array whose length depends on data", refusal)
    @test !occursin("declared data", refusal)
    given = built(text("n, r, k", HOLDS, "n += 1\nr = count_to(inner, k)"), (; n=1.0, r=0.0, k=2), (:n, :r); constants)
    @test_throws "computed from the entry inputs `k`." Base.invokelatest(jax_source, given)
    @test Base.invokelatest(jax_source, given; data=(:k,)) isa String
end

# The line only asks whether a value is there, which the build knows.
@testset "`on = $question`" for (question, none) in ("isnothing(prior)" => true, "!isnothing(prior)" => false,
        "prior === nothing" => true, "prior !== nothing" => false, "nothing === prior" => true)
    held = "asking_$(TEXTS[] += 1)"
    Core.eval(@__MODULE__, Meta.parse(
        "@kernel $held(n, prior) = begin\non = $question\nadd!() = begin\nn += 1\nend\nend"))
    for (given, on) in ((NONE, none), (SOME, !none))
        # By itself, in a state that is held, and in an update.
        gives(text("n, prior, r", "on = $question", "r = on ? 1.0 : 2.0"), given, (; r=on ? 1.0 : 2.0))
        gives(text("n, prior, r", "on = $question", "r = 3.0 * on"), given, (; r=3.0 * on))
        gives(text("n, prior, r", "", "on = $question\nr = on ? 1.0 : 2.0"), given, (; r=on ? 1.0 : 2.0))
        gives(text("n, prior, r", "inner = $held(n, prior)", "r = inner.on ? 1.0 : 2.0"), given, (; r=on ? 1.0 : 2.0))
        gives(text("n, prior, r", "inner = $held(n, prior)", "r = says(inner)"), given, (; r=on ? 10.0 : 20.0))
    end
end
@testset "`on = isnothing(...)` of a field that the build fixed" begin
    for (equations, update) in (("$PART\non = isnothing(inner.centering)", "r = on ? 1.0 : 2.0"),
            (PART, "on = isnothing(inner.centering)\nr = on ? 1.0 : 2.0"),
            (PART, "snap = inner\non = isnothing(snap.centering)\nr = on ? 1.0 : 2.0"))
        gives(text("n, prior, r", equations, update), NONE, (; r=1.0))
        gives(text("n, prior, r", equations, update), SOME, (; r=2.0))
    end
end

@testset "an input of the held state that is left out" begin
    state = text("n, r", "inner = optional(n)", "add!(inner)\n$(asks("inner.by"))")
    gives(state, (; n=1.0, r=0.0), (; n=2.0, r=10.0))
    # Here the name is that of an input, and the call gives it.
    gives(state, (; n=1.0, r=0.0, inner_by=3.0), (; n=4.0, r=23.0))
end

@testset "a field to which an update of the held state gives `nothing`" begin
    state = text("n, r", "inner = clears(n)", "clear!(inner)\nr = isnothing(inner.seen) ? 10.0 : 20.0")
    gives(state, (; n=1.0, r=0.0), (; n=2.0, r=10.0))
end

@testset "an input of the text's own header with the name of the field" begin
    update = "add!(inner)\nr = isnothing(inner.centering) ? 10.0 + inner_centering : 20.0"
    given = merge(NONE, (; inner_centering=7.0))
    gives(text("n, prior, r, inner_centering", PART, update), given, (; n=2.0, r=17.0))
    gives(text("n, prior, r; inner_centering=3.0", PART, update), NONE, (; n=2.0, r=13.0))
    # In the text of a state that is held in turn.
    state = text("n, prior, r, x", "outer = names_it(n, prior, x)", "go!(outer)\nr = outer.kept")
    gives(state, merge(NONE, (; x=7.0)), (; n=2.0, r=17.0))
end

@testset "refused: $name" for (name, update, outputs, words) in (
        ("read as a number", "add!(inner)\nr = n + inner.centering", (:n, :r),
            "a part that is `nothing` here is read as a value"),
        ("written", "add!(inner)\ninner.centering = 3.0", (:n, :r),
            "`inner.centering` is nothing, fixed when the method is built"),
        ("an output", "add!(inner)", (:n, :inner_centering), "the output `inner_centering` is nothing, fixed when the " *
            "method is built, and the run has no value to give back for it. Leave it out of `outputs`"))
    for more in ((;), (; inner_centering=7.0))
        @test_throws words built(text("n, prior, r", PART, update), merge(NONE, more), outputs)
    end
end
@testset "refused: an output that an equation of the state itself fixed" begin
    state = text("prior, r", "centering = isnothing(prior) ? nothing : prior.shift", "r = 1.0")
    @test_throws "the output `centering` is nothing, fixed when the method is built" built(state, (; r=0.0, prior=nothing),
        (:r, :centering))
end

end
