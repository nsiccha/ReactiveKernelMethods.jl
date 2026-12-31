# A name of an update that holds what the build alone knows: `nothing`, or a `Symbol` of `constants`. The run has no
# quantity for it, so the build follows the name through the text, and only where that is what every run does:
#
# - Every way of the run to a read has passed the assignment, with no other write of the name in between. A loop can run no
#   round, so an assignment in its body serves the reads that it reaches in the same round, and none after the loop.
# - A name that holds a value of the run takes none of the build in the same call. The other way round is taken.
# - Another update writes the name only if it leaves the same value of the build. An input, an observer and an update that is
#   handed the state whole are texts of which the build does not know that, so a name that one of them has is refused.
# - A field lasts from one call to the next. That one call leaves it with a value of the run and another with one of the
#   build is refused always. That two calls leave it with two values of the build is refused where a call reads it before
#   it writes it.
#
# Each text of `BUILT` runs in plain Julia, by the interpreter and as compiled Julia, and its values were written down by
# hand. Each text of `REFUSED` is one that the build would get wrong, and is refused in words that name the cause.
module TestBuildValuesOfNames

using Test, ReactiveKernelMethods
using ReactiveKernelMethods: @kernel

made(x) = 10.0 * x
is_absent(pair) = isnothing(pair[2])
const INPUTS = (; a=1.0, x=[1.0, 2.0], n=2, stop=false, prior=nothing, p=nothing)
const SHIFT = (; prior=(; shift=4.0))
const STATES = Ref(0)
# A text: the methods of a state, the update `go!` being one of them, the fields that last from one call to the next and
# are read before they are written, and what `constants` gives.
text(lines; fields=(), constants=(;), inputs=(;)) = (; lines, fields, constants, inputs)
function state_of(t)
    name = "held_$(STATES[] += 1)"
    names = (keys(INPUTS)..., keys(t.inputs)..., keys(t.constants)...)
    Core.eval(@__MODULE__, Meta.parse("@kernel $name($(join(names, ", "))) = begin\n$(t.lines)\nend"))
end
build(t, given=(;); outputs=(:a,), kw...) = Base.invokelatest(compile_state_transition, Base.invokelatest(state_of, t), :go!,
    merge(INPUTS, t.inputs, given); outputs, constants=t.constants, kw...)
# Julia has no `copy` of a named tuple; `deepcopy` stands for it there.
function in_julia(t, given)
    names = (Expr(:(=), n, QuoteNode(deepcopy(v))) for (n, v) in pairs(merge(INPUTS, t.inputs, given, t.constants)))
    lines = Meta.parse("begin\n$(isempty(t.fields) ? "" : "local $(join(t.fields, ", "))")\n" *
        "$(replace(t.lines, "copy(r)" => "deepcopy(r)"))\ngo!()\na\nend")
    Core.eval(@__MODULE__, Expr(:let, Expr(:block, names...), lines))
end
function refusal(t, given=(;); kw...)
    try
        build(t, given; kw...)
        ""
    catch err
        # What `@kernel` refuses while it is expanded arrives in a `LoadError`.
        while err isa LoadError
            err = err.error
        end
        err isa ArgumentError || rethrow()
        sprint(showerror, err)
    end
end

const BUILT = [
    # `nothing`, and then a value of the run in an arm that the build decides.
    "a name and an arm" => text("""
        go!() = begin
            frame = nothing
            if !isnothing(prior)
                frame = (; shift=prior.shift)
            end
            a = isnothing(frame) ? a + 1 : a + frame.shift
        end""") => [(;) => 2.0, SHIFT => 5.0],
    "both arms of a choice" => text("""
        go!() = begin
            part = isnothing(prior) ? nothing : prior.shift
            a += isnothing(part) ? 1.0 : part
        end""") => [(;) => 2.0, SHIFT => 5.0],
    # A field of a named tuple, and what a method returns.
    "a field of a record" => text("""
        unit(k) = begin
            r = (; mean=x[k], shift=isnothing(prior) ? nothing : prior.shift, scale=isnothing(prior) ? x[k] : nothing)
            return r
        end
        go!() = begin
            u = unit(2)
            a = isnothing(u.shift) ? a + u.mean + u.scale : a + u.mean + u.shift
        end""") => [(;) => 5.0, SHIFT => 7.0],
    # A symbol of `constants` under another name.
    "a symbol" => text("""
        go!() = begin
            own = kind
            a += own === :wide ? 10.0 : 1.0
        end"""; constants=(; kind=:wide)) => [(;) => 11.0],

    # A `return` of the run before both assignments leaves none between them.
    "a return before both assignments" => text("""
        go!() = begin
            stop && return
            frame = nothing
            if !isnothing(prior)
                frame = (; shift=prior.shift)
            end
            a = isnothing(frame) ? a + 1 : a + frame.shift
        end""") => [(;) => 2.0, (; stop=true) => 1.0, SHIFT => 5.0, (; SHIFT..., stop=true) => 1.0],
    # As `frame` and `totals` in `iteration!` of src/svi_iteration.jl, read below a second `return`.
    "a read below a second return" => text("""
        go!() = begin
            stop && return
            frame = nothing
            if !isnothing(prior)
                frame = (; shift=prior.shift)
            end
            a += 1
            a > 100 && return
            totals = isnothing(p) ? nothing : p[1]
            if a > 0
                a += isnothing(frame) ? 1 : frame.shift
            end
            a += isnothing(totals) ? 1 : totals
        end""") => [(;) => 4.0, (; a=100.0) => 101.0, (; stop=true) => 1.0, (; SHIFT..., p=[10.0, 20.0]) => 16.0,
        (; SHIFT..., a=100.0) => 101.0],
    "a return in one arm alone" => text("""
        go!() = begin
            if stop
                a += 100
                return
            else
                part = isnothing(prior) ? nothing : prior.shift
                a += isnothing(part) ? 1 : part
            end
        end""") => [(;) => 2.0, (; stop=true) => 101.0, SHIFT => 5.0, (; SHIFT..., stop=true) => 101.0],

    # A loop: the round that reads the name has written it before.
    "a round that writes and reads" => text("""
        go!() = begin
            for i in 1:n
                part = isnothing(prior) ? nothing : prior.shift
                a += isnothing(part) ? x[i] : part
            end
        end""") => [(;) => 4.0, (; n=0) => 1.0, SHIFT => 9.0, (; SHIFT..., n=0) => 1.0],
    # As `block!` calls `iteration!`: the loop stands around the call.
    "an update that a loop calls" => text("""
        step!() = begin
            part = isnothing(prior) ? nothing : prior.shift
            a += isnothing(part) ? 1 : part
        end
        go!() = begin
            for t in 1:n
                step!()
            end
        end""") => [(;) => 3.0, (; n=0) => 1.0, SHIFT => 9.0, (; SHIFT..., n=0) => 1.0],
    "an update with a return that a loop calls" => text("""
        step!(t) = begin
            a > 2 && return
            part = nothing
            if !isnothing(prior)
                part = prior.shift
            end
            a += isnothing(part) ? 1 : part
        end
        go!() = begin
            for t in 1:n
                step!(t)
            end
        end""") => [(;) => 3.0, (; n=0) => 1.0, (; n=5) => 3.0, (; SHIFT..., n=5) => 5.0],
    # As `sites_batch` and `visits` there.
    "an argument in a round" => text("""
        add!(v; by=nothing) = begin
            a += isnothing(by) ? v : v * by
        end
        go!() = begin
            for t in 1:n
                add!(x[t]; by=isnothing(p) ? nothing : p[t])
            end
        end""") => [(;) => 4.0, (; n=0) => 1.0, (; p=[10.0, 20.0]) => 51.0, (; p=[10.0, 20.0], n=0) => 1.0],

    # What a call hands on.
    "a literal nothing as an argument" => text("""
        pick(v, extra=nothing) = begin
            r = isnothing(extra) ? sum(v) : sum(v) + sum(extra)
            return r
        end
        go!() = begin
            a += pick(x, nothing) + pick(x, x)
        end""") => [(;) => 10.0],
    "a name handed on" => text("""
        inner(v; shift=nothing) = begin
            isnothing(shift) && return v
            return v + shift
        end
        outer(v; shift=nothing) = begin
            return 2 * inner(v; shift)
        end
        go!() = begin
            own = isnothing(prior) ? nothing : prior.shift
            a = outer(a; shift=own)
        end""") => [(;) => 2.0, SHIFT => 10.0],
    # The arm that is not taken reads a field of `nothing`, so the text is built where the build knows the flag.
    "a literal flag" => text("""
        add(v; whole) = begin
            if whole
                return sum(v)
            else
                return prior.shift
            end
        end
        go!() = begin
            a += add(x; whole=true)
        end""") => [(;) => 4.0],
    "a literal flag that its update assigns, true" => text("""
        f!(; open) = begin
            a += open ? 1.0 : 10.0
            open = a > 5
            a += open ? 100.0 : 1000.0
        end
        go!() = begin
            f!(; open=true)
        end""") => [(;) => 1002.0, (; a=9.0) => 110.0],
    "a literal flag that its update assigns, false" => text("""
        f!(; open) = begin
            a += open ? 1.0 : 10.0
            open = a > 5
            a += open ? 100.0 : 1000.0
        end
        go!() = begin
            f!(; open=false)
        end""") => [(;) => 111.0, (; a=-20.0) => 990.0],
    "a literal flag updated with |=" => text("""
        f!(; open) = begin
            open |= a > 5
            a += open ? 100.0 : 1000.0
        end
        go!() = begin
            f!(; open=false)
        end""") => [(;) => 1001.0, (; a=9.0) => 109.0],
    "a literal flag assigned in a loop" => text("""
        f!(; open=true) = begin
            for i in 1:n
                a += open ? 1.0 : 10.0
                open = false
            end
        end
        go!() = begin
            f!(; open=true)
            f!(; open=false)
        end""") => [(;) => 32.0, (; n=0) => 1.0, (; n=3) => 52.0],
    "a literal flag assigned under a condition" => text("""
        f!(; open) = begin
            if stop
                open = false
            end
            a += open ? 1.0 : 10.0
        end
        go!() = begin
            f!(; open=true)
        end""") => [(;) => 2.0, (; stop=true) => 11.0],
    "a literal flag handed on to another update that assigns it" => text("""
        inner!(; open) = begin
            a += open ? 1.0 : 10.0
            open = a > 5
            a += open ? 100.0 : 1000.0
        end
        outer!(; open) = begin
            inner!(; open=open)
            a += open ? 10000.0 : 20000.0
        end
        go!() = begin
            outer!(; open=true)
            outer!(; open=false)
        end""") => [(;) => 31112.0, (; a=9.0) => 30220.0],
    "a while on a literal flag that the loop assigns" => text("""
        f!(; open) = begin
            k = 0
            while open
                k += 1
                a += 1.0
                open = k < n
            end
        end
        go!() = begin
            f!(; open=true)
            f!(; open=false)
        end""") => [(;) => 3.0, (; n=3) => 4.0, (; n=0) => 2.0],
    "a while on a literal flag that no line assigns" => text("""
        f!(; open) = begin
            while open
                a += 1.0
                a > 3 && break
            end
            a += 0.5
        end
        go!() = begin
            f!(; open=false)
            f!(; open=true)
        end""") => [(;) => 4.0],
    "a while on a literal false that no line assigns, without break" => text("""
        f!(; open) = begin
            while open
                a += 1.0
            end
            a += 0.5
        end
        go!() = begin
            f!(; open=false)
        end""") => [(;) => 1.5],
    # A method without `!` has names of its own in each call.
    "the names of two calls" => text("""
        twice(v; by=nothing) = begin
            part = nothing
            if !isnothing(by)
                part = v * by
            end
            r = isnothing(part) ? v : part
            return r
        end
        go!() = begin
            a = twice(a; by=5.0) + twice(a) + twice(a; by=7.0)
        end""") => [(;) => 13.0],
    "a method in each cell" => text("""
        cell(k) = begin
            part = nothing
            before = isnothing(part) ? 1.0 : 100.0
            part = x[k]
            r = isnothing(part) ? 100.0 : before + part
            return r
        end
        go!() = begin
            v = [cell(k) for k in eachindex(x)]
            a += v[1] + 10 * v[2]
        end""") => [(;) => 33.0],

    # The field of a named tuple that a line writes, and one named tuple after another in one call.
    "a symbol in a field" => text("""
        go!() = begin
            r = (; at=kind, by=x[1])
            a += r.at === :wide ? r.by : 10.0
            r = (; at=nothing, by=x[2])
            a += isnothing(r.at) ? r.by : 10.0
        end"""; constants=(; kind=:wide)) => [(;) => 4.0],
    "a value that an update returns" => text("""
        absent!(v) = begin
            a += v
            r = nothing
            return r
        end
        go!() = begin
            u = absent!(x[1])
            a += isnothing(u) ? 1.0 : 10.0
        end""") => [(;) => 3.0],
    # A copy holds what the record held, whatever the name holds after it.
    "a copy of a record" => text("""
        go!() = begin
            r = (; last=nothing, v=x[1])
            q = copy(r)
            r = (; last=made(x[2]), v=x[1])
            a += (isnothing(q.last) ? 1 : 100) + r.last
        end""") => [(;) => 22.0],

    # A `true` or `false` that a text writes into a field is a value of the run, which later lines change.
    "a flag in a field that a round renews" => text("""
        go!() = begin
            rule = (; on=false, by=1.0)
            for k in eachindex(x)
                rule = (; on=!rule.on, by=rule.by + x[k])
            end
            a = rule.on ? rule.by : -rule.by
        end""") => [(;) => -4.0, (; x=[1.0, 2.0, 3.0]) => 7.0],
    "a flag in a field under a condition" => text("""
        go!() = begin
            rule = (; on=false, by=1.0)
            if stop
                rule = (; on=true, by=2.0)
            end
            a = rule.on ? 10 + rule.by : rule.by
        end""") => [(;) => 1.0, (; stop=true) => 12.0],
    "a flag that a call was given, in a field" => text("""
        hold!(; flag) = begin
            rule = (; on=flag)
            a += rule.on ? 1.0 : 10.0
            rule = (; on=a > 5)
            a += rule.on ? 100.0 : 1000.0
        end
        go!() = begin
            hold!(; flag=true)
            hold!(; flag=false)
        end""") => [(;) => 1112.0],
    "a flag in a field, and the same one in a later line" => text("""
        flip!(r) = begin
            a += r.on ? 1.0 : 10.0
            r = (; on=!r.on)
            a += r.on ? 100.0 : 1000.0
        end
        go!() = begin
            for i in 1:n
                flip!((; on=false))
            end
            q = (; on=false)
            a += q.on ? 1e4 : 1e5
        end""") => [(;) => 100221.0],

    # A field that lasts: every way to the read leaves the same value there.
    "a field that every call leaves absent" => text("""
        mark!() = begin
            stop && return
            last = nothing
        end
        go!() = begin
            last = nothing
            mark!()
            mark!()
            a += isnothing(last) ? 1 : 100
        end"""; fields=(:last,)) => [(;) => 2.0, (; stop=true) => 2.0],
    "a write before the read in every call" => text("""
        hold!(v) = begin
            last = v
            a += last
        end
        go!() = begin
            hold!(x[1])
            hold!(x[2])
        end"""; fields=(:last,)) => [(;) => 4.0],
]

# A loop over `zip` is built once for each part, and the parts run one after the other.
const PARTS = (; inputs=(; xs=([1.0, 2.0], [3.0]), bys=(10.0, nothing), on=(true, true)))
const TURNED = (; xs=([3.0], [1.0, 2.0]), bys=(nothing, 10.0))
const ZIPPED = [
    # As `frame` in `prepare_field_sweeps!` of src/svi_sweep.jl: a part with a centering and one without, of two sizes.
    "a name that each part gives" => text("""
        go!() = begin
            for (part, by) in zip(xs, bys)
                frame = isnothing(by) ? nothing : part .* by
                a += isnothing(frame) ? sum(part) : sum(frame)
            end
        end"""; PARTS...) => [(;) => 34.0, TURNED => 34.0],
    "a name from outside the loop" => text("""
        go!() = begin
            last = nothing
            for (part, moves) in zip(xs, on)
                a = isnothing(last) ? 10 * a : a + last
                last = sum(part)
            end
            a += isnothing(last) ? 1000 : 100
        end"""; PARTS...) => [(;) => 113.0, (; xs=(), bys=(), on=()) => 1001.0],
    "a continue before both assignments" => text("""
        go!() = begin
            for (part, by, moves) in zip(xs, bys, on)
                moves || continue
                frame = nothing
                if !isnothing(by)
                    frame = part .* by
                end
                a += isnothing(frame) ? sum(part) : sum(frame)
            end
        end"""; PARTS...) => [(;) => 34.0, (; on=(false, true)) => 4.0, (; on=(true, false)) => 31.0, TURNED => 34.0],
]

# The words name the name and what stands in the way.
const REFUSED = [
    # Whether the run left before the second assignment decides what the name holds.
    "a return between the assignments" => text("""
        go!() = begin
            frame = nothing
            stop && return
            frame = made(x[1])
            a += frame
        end""") => (;) => ("`frame`", "`return`"),
    "unlike arms of the run" => text("""
        go!() = begin
            if a > 0
                frame = nothing
            else
                frame = x[1]
            end
            a += isnothing(frame) ? 1 : frame
        end""") => (;) => ("`frame`", "under a condition"),
    "one arm of the run" => text("""
        go!() = begin
            frame = nothing
            if a > 0
                frame = x[1]
            end
            a += isnothing(frame) ? 1 : frame
        end""") => (;) => ("`frame`", "under a condition"),
    "nothing after a value of the run" => text("""
        go!() = begin
            frame = x[1]
            a += frame
            frame = nothing
            a += isnothing(frame) ? 1 : 100
        end""") => (;) => ("`frame`", "nothing"),
    "nothing in a loop after a value of the run" => text("""
        go!() = begin
            frame = x[1]
            for i in 1:n
                frame = nothing
            end
            a += isnothing(frame) ? 1 : frame
        end""") => (;) => ("`frame`", "loop"),
    # The first round reads what stood there before the loop, and the next what this one wrote.
    "a read at the head of a round" => text("""
        go!() = begin
            last = nothing
            for i in 1:n
                a += isnothing(last) ? 1 : last
                last = x[i]
            end
        end""") => (;) => ("`last`", "loop"),
    # The loop can run no round, and then nothing has written the name.
    "a read after the loop that assigns it" => text("""
        go!() = begin
            for i in 1:n
                part = nothing
            end
            a += isnothing(part) ? 1 : 10
        end""") => (;) => ("`part`", "loop"),
    # The test of a `while` is read again after each round. Decided once, it would never leave the loop.
    "the test of a while" => text("""
        go!() = begin
            found = nothing
            while isnothing(found)
                found = x[1]
            end
            a += found
        end""") => (;) => ("`found`", "loop"),
    "a while that asks nothing without assigning it" => text("""
        f!(; limit=nothing) = begin
            k = 0
            while k < n && (isnothing(limit) || k < limit)
                k += 1
                a += 1.0
            end
        end
        go!() = begin
            f!()
        end""") => (;) => ("`limit`", "if isnothing(limit)"),
    "a while that calls an update assigning the tested name" => text("""
        mark!() = begin
            last = x[1]
        end
        go!() = begin
            k = 0
            last = nothing
            while k < n && isnothing(last)
                k += 1
                mark!()
            end
            a += k
        end""") => (;) => ("`last`", "found = false"),
    # The run chooses what the argument is.
    "an argument that the run chooses" => text("""
        add!(v; by=nothing) = begin
            a += isnothing(by) ? v : v * by
        end
        go!() = begin
            add!(x[1]; by=a > 0 ? nothing : x[2])
        end""") => (;) => ("`by`", "a > 0"),
    "a continue past the value of a name from outside" => text("""
        go!() = begin
            last = nothing
            for (part, by, moves) in zip(xs, bys, on)
                moves || continue
                last = sum(part)
            end
            a += isnothing(last) ? 1 : last
        end"""; PARTS...) => (;) => ("`last`",),
    "a continue between the assignments" => text("""
        go!() = begin
            for (part, by, moves) in zip(xs, bys, on)
                frame = nothing
                moves || continue
                frame = sum(part)
                a += frame
            end
        end"""; PARTS...) => (;) => ("`frame`", "`continue`"),

    # One field that two calls leave with what the run holds and with what it does not.
    ("a field of two kinds: $(join(calls, ", "))" => text("""
        hold!(v) = begin
            last = v
        end
        go!() = begin
            $(join(calls, "\n"))
            a += 1
        end""") => (;) => ("`last`", "`hold!(x[1])`", "`hold!(nothing)`") for calls in
        (("hold!(x[1])", "hold!(nothing)"), ("hold!(nothing)", "hold!(x[1])"), ("hold!(x[1])", "hold!(nothing)", "hold!(x[1])")))...,
    # The next round reads what the last one left. The caller gives the name its value here, or its default does.
    "an argument that a round gives nothing" => text("""
        add!(v) = begin
            for i in 1:n
                a += isnothing(v) ? 1.0 : 10.0
                v = nothing
            end
        end
        go!() = begin
            add!(x[1])
        end""") => (;) => ("`v`", "loop"),
    "a parameter left out that a round gives a symbol" => text("""
        add!(v; by=nothing) = begin
            for i in 1:n
                a += isnothing(by) ? v : v * 10.0
                by = kind
            end
        end
        go!() = begin
            add!(x[1])
        end"""; constants=(; kind=:wide)) => (;) => ("`by`", ":wide", "loop"),
    # Neither value is in the run, and they are not the same.
    "a field that two calls leave with two values of the build" => text("""
        mark!(v) = begin
            a += isnothing(last) ? 1 : 10
            last = v
        end
        go!() = begin
            last = nothing
            mark!(kind)
            mark!(nothing)
        end"""; fields=(:last,), constants=(; kind=:wide)) => (;) => ("`last`", ":wide", "nothing"),
    "the same in a record" => text("""
        mark!(v) = begin
            a += isnothing(r.last) ? 1 : 10
            r = (; last=v)
        end
        go!() = begin
            r = (; last=nothing)
            mark!(kind)
            mark!(nothing)
        end"""; fields=(:r,), constants=(; kind=:wide)) => (;) => ("last", ":wide", "nothing"),
    "a call that can leave before it writes" => text("""
        keep!(v) = begin
            a += isnothing(last) ? 1 : 10
            stop && return
            last = v
        end
        go!() = begin
            last = nothing
            for i in 1:n
                keep!(x[i])
            end
        end"""; fields=(:last,)) => (;) => ("`last`",),
    "a read before any write" => text("""
        go!() = begin
            a += isnothing(last) ? 1 : 10
            last = nothing
        end""") => (;) => ("`last`",),

    # Another text of the build has the name.
    "another update writes it" => text("""
        find!() = begin
            found = x
        end
        go!() = begin
            found = nothing
            find!()
            a += isnothing(found) ? 1 : 10
        end"""; fields=(:found,)) => (;) => ("`found`", "`find!()`"),
    "an input has the name" => text("""
        go!() = begin
            prior = nothing
            a += isnothing(prior) ? 1 : 10
        end""") => SHIFT => ("`prior`", "input"),
    "the state goes on whole" => text("""
        go!() = begin
            found = nothing
            finds!(__self__)
            a += isnothing(found) ? 1 : 10
        end""") => (;) => ("`found`", "finds!"),
]
@kernel finds!(t) = begin
    t.found = t.x[1]
end
@kernel tells_a_step(a) = begin
    go!() = begin
        found = nothing
        observe_step!()
        a += isnothing(found) ? 1 : 10
    end
end
@kernel watches_found(found) = begin
    observe_step!() = begin
        seen = found
    end
end

@testset "in plain Julia: $name" for (name, (t, values)) in [BUILT; ZIPPED]
    @testset "$given" for (given, expected) in values
        @test in_julia(t, given) == expected
    end
end
@testset "built: $name" for (name, (t, values)) in [BUILT; ZIPPED]
    @testset "$given" for (given, expected) in values
        s = build(t, given)
        @test only(Base.invokelatest(run!, s)) == expected
        @test only(Base.invokelatest(transition!, Base.invokelatest(prepare_julia, s))) == expected
    end
end
@testset "refused: $name" for (name, (t, (given, words))) in REFUSED
    said = refusal(t, given)
    @test !isempty(said)
    # The words that 0.1.102 had for every such name.
    @test !occursin("that is not taken yet", said)
    @testset "$word" for word in words
        @test occursin(word, said)
    end
end
# An observer is another text of the build: a name in its header is read from the method (src/kernel_extensions.jl).
@testset "refused: an observer reads the name" begin
    R = ReactiveKernelMethods
    built(pieces, outputs) = begin
        ctx = R.MethodSource(; inputs=(; a=1.0))
        method = R.kernel_method(ctx, pieces, :go!)
        R.run!(R._sampler_transition(method, R.method_prototypes(ctx), (:a,), outputs))
    end
    pieces = R._KernelPieces((tells_a_step,); points=(:observe_step!,))
    @test built(pieces, (:a,)).a == 2.0
    said = try
        built(merge(pieces, watches_found), (:a, :seen))
        ""
    catch err
        err isa ArgumentError ? err.msg : rethrow()
    end
    @test occursin("`found`", said) && occursin("watches_found", said)
end
# A state that another one holds: its update leaves a field without a value of the run, and the holder reaches the field.
@kernel flagged_held(a) = begin
    own!(; open) = begin
        a += open ? 1.0 : 10.0
        open = a > 5
        a += open ? 100.0 : 1000.0
    end
end
@testset "a literal flag given to a held state's update" begin
    @kernel outer_flagged(a) = begin
        z = flagged_held(a)
        go_true!() = begin
            own!(z; open=true)
            a = z.a
        end
        go_false!() = begin
            own!(z; open=false)
            a = z.a
        end
    end
    for (entry, cases) in (:go_true! => ((1.0, 1002.0), (9.0, 110.0)), :go_false! => ((1.0, 111.0), (-20.0, 990.0)))
        s = compile_state_transition(outer_flagged, entry, (; a=1.0); outputs=(:a,))
        p = prepare_julia(s)
        for (a, expected) in cases
            @test only(run!(s; a)) == expected
            @test only(transition!(p; a)) == expected
        end
    end
end
@kernel gated(x) = begin
    keep!(v) = begin
        last = v
    end
    ask!() = begin
        r = isnothing(last) ? 1.0 : 2.0
        return r
    end
end
@testset "a field of a held state" begin
    holder(lines) = Core.eval(@__MODULE__, Meta.parse("@kernel held_$(STATES[] += 1)(a, x) = begin\n" *
        "gate = gated(x)\nspare = gated(x)\ngo!() = begin\n$lines\nend\nend"))
    made(lines) = Base.invokelatest(compile_state_transition, holder(lines), :go!, (; a=1.0, x=[1.0, 2.0]); outputs=(:a,))
    s = made("keep!(gate, nothing)\nkeep!(spare, x[2])\na += ask!(gate) + 10 * ask!(spare)")
    @test only(Base.invokelatest(run!, s)) == 22.0
    for (lines, words) in ("keep!(gate, nothing)\ngate.last = x[1]\na += ask!(gate)" => ("`last`", "`keep!(gate, nothing)`"),
            "gate.last = x[1]\nkeep!(gate, nothing)\na += ask!(gate)" => ("`last`", "`keep!(gate, nothing)`"),
            "keep!(gate, nothing)\nsnap = copy(gate)\na += snap.last" => ("`last`", "copies a whole state"),
            "keep!(gate, nothing)\na += gate.last" => ("`nothing`",))
        said = try
            made(lines)
            ""
        catch err
            err isa ArgumentError ? err.msg : rethrow()
        end
        @test all(w -> occursin(w, said), words)
    end
end
# Julia has no such line for a named tuple, so the values are written down here alone.
@testset "a line that writes a field which held a flag, and one that gives a field a number of `constants`" begin
    s = build(text("""
        go!() = begin
            rule = (; on=false, left=n)
            rule.on = stop
            rule.left = limits.rounds
            a = rule.on ? 10.0 * rule.left : rule.left + 0.5
        end"""; constants=(; limits=(; rounds=3))))
    for (stop, value) in ((false, 3.5), (true, 30.0))
        @test only(Base.invokelatest(run!, s; stop)) == value
        @test only(Base.invokelatest(transition!, Base.invokelatest(prepare_julia, s); stop)) == value
    end
end
@testset "refused: an output that ends as $word" for (word, value) in (("nothing", "nothing"), (":wide", "kind"))
    t = text("""
        go!() = begin
            found = $value
            a += 1
        end"""; constants=(; kind=:wide))
    said = refusal(t; outputs=(:a, :found))
    @test occursin("`found`", said) && occursin(word, said)
    @test !occursin("that is not taken yet", said)
end
# A pair with such a name in it goes to a function as one value: right, or refused in words that name it.
@testset "a tuple with the name in it" begin
    t = text("""
        go!() = begin
            own = nothing
            a += is_absent((a, own)) ? 1 : 10
        end""")
    @test in_julia(t, (;)) == 2.0
    said = refusal(t)
    @test isempty(said) ? only(Base.invokelatest(run!, build(t))) == 2.0 : occursin("`own`", said)
end

end
