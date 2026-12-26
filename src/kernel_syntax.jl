# Ordinary Julia in an update body, rewritten to the few statements that
# `_kr_block` compiles: assignments, calls of update methods, `if`, `while` and
# counted loops. The pass moves expressions only. It evaluates nothing, and a
# body that already uses those statements comes back as it was written.
#
# Five private forms carry what Julia's syntax has no head for:
#   Expr(:kr_call, targets, call)       assign the values a method returns
#   Expr(:kr_beside, statement, asked, said)
#                                       the statement of a step, with what the build is
#                                       asked of the names that stand before the step in
#                                       one expression (`_asked_beside`), and the step in
#                                       the words of a refusal
#   Expr(:kr_while, test, flag, body)   run `test` before each check of `flag`
#   Expr(:kr_record, name => value...)  a named tuple; `nothing => r` splats `r`
#   Expr(:kr_map, cell, arguments, ranks, results, numbers)
#                                       a kernel at every slice of a last axis

struct _SyntaxScope
    caller::Module
    formals::Set{Symbol}
    methods::Set{Symbol}          # methods of the enclosing state
    pure::Set{Symbol}             # those among them that write nothing
    used::Set{Symbol}             # names the author wrote
    fresh::Vector{Symbol}         # names this pass added; they are private locals
    early::Vector{Symbol}         # those among them that hold what a call reads before a later step (`_hold!`)
    kept::Vector{Symbol}          # those among `early` that hold a name where the text keeps a name (`_hold_name!`)
    results::Vector{Symbol}       # where `return` leaves its values
    returned::Base.RefValue{Union{Nothing,Symbol}}
    written::Dict{Symbol,Any}     # what the author wrote where one of `fresh` stands now, for the words of a refusal (`_with_texts`)
    state::Any                    # the methods and equations of the enclosing state as they are written (`_StateTexts`)
    arguments::Vector{Symbol}     # `formals` in their order
    beside::Vector{Any}           # the names before the step that is being lowered of which the build can be asked
    before::Dict{Symbol,Vector{Any}}   # the steps that one of `early` was held before
    within::Vector{Pair{Any,Bool}}     # the arms around the part of an operand that is read, for `_arm_by_arm`
end
_SyntaxScope(caller, formals; methods=Set{Symbol}(), pure=Set{Symbol}(), used=Set{Symbol}(), state=_StateTexts()) =
    _SyntaxScope(caller, Set{Symbol}(formals), methods, pure, used, Symbol[], Symbol[], Symbol[], Symbol[],
        Ref{Union{Nothing,Symbol}}(nothing), Dict{Symbol,Any}(), state, collect(Symbol, formals), Any[],
        Dict{Symbol,Vector{Any}}(), Pair{Any,Bool}[])

# The flags of the loop around a statement: `more` ends it, `skip` leaves the
# rest of one iteration.
struct _SyntaxLoop
    more::Symbol
    skip::Symbol
end

function _syntax_names!(names, x)
    x isa Symbol && push!(names, x)
    x isa QuoteNode && x.value isa Symbol && push!(names, x.value)
    x isa Expr && foreach(a -> _syntax_names!(names, a), x.args)
    names
end

function _fresh!(s::_SyntaxScope, stem::Symbol)
    name, i = stem, 1
    while name in s.used
        i += 1
        name = Symbol(stem, "_", i)
    end
    push!(s.used, name)
    push!(s.fresh, name)
    name
end

_refuse(what, instead) = throw(ArgumentError("a kernel update cannot use $what; $instead"))

const _KERNEL_CONSTANTS = (:Inf, :NaN, :π, :nothing, :missing, Symbol(":"))
_is_dotted_name(x) = (x isa Symbol && x ∉ _KERNEL_CONSTANTS) || (Meta.isexpr(x, :., 2) && x.args[2] isa QuoteNode && _is_dotted_name(x.args[1]))
_strip_block(x) = Meta.isexpr(x, :block) && count(a -> !(a isa LineNumberNode), x.args) == 1 ?
    _strip_block(only(filter(a -> !(a isa LineNumberNode), x.args))) : x
_statements(x) = Meta.isexpr(x, :block) ? copy(x.args) : Any[x]
_block(xs) = Expr(:block, xs...)

const _COPIES = (:copy!, :copy!!, :copyto!)
_is_function_name(s, x) = x isa Symbol && x ∉ s.formals && isdefined(s.caller, x) && getglobal(s.caller, x) isa Union{Function,Type}

# ---- Draws ---------------------------------------------------------------

# `rand(rng)`, `randn(rng, length(x))` and `randexp(rng)` take a value from the
# generator `rng` and advance it, so each is a call of an update on `rng`. The
# pass gives the call the name of that update. What the update does depends on
# what `rng` is, and is chosen when the method is built (random_draws.jl).
const _DRAW_FUNCTIONS = (:rand, :randn, :randexp)
const _DRAW_METHODS = (uniform=Symbol("rand(rng)"), bool=Symbol("rand(rng, Bool)"),
    uniforms=Symbol("rand(rng, length(x))"), normal=Symbol("randn(rng)"),
    normals=Symbol("randn(rng, length(x))"), exponential=Symbol("randexp(rng)"), index=Symbol("rand(rng, 1:n)"),
    uniforms64=Symbol("rand(rng, Float64, length(x))"), normals64=Symbol("randn(rng, Float64, length(x))"))
# The names are the forms as they are written, and a refusal lists them. The
# page on draws has the same list, which a test compares.
const _DRAW_FORMS = join(("`$form`" for form in values(_DRAW_METHODS)), ", ", " or ")

# The first argument of a draw names its generator: an argument or a local of
# the update. `rand(Float64)` and `rand(values)` of a global draw from Julia's
# own generator and stay ordinary calls.
function _is_generator_name(s, g, formals=s.formals)
    _is_dotted_name(g) || return false
    while g isa Expr
        g = first(g.args)
    end
    g in formals || !isdefined(s.caller, g)
end

function _draw_call(s, x)
    f, g, shape... = x.args
    type = nothing
    if !isempty(shape) && first(shape) isa Symbol && first(shape) ∉ s.formals && isdefined(s.caller, first(shape)) &&
            getglobal(s.caller, first(shape)) isa Type
        type, shape = getglobal(s.caller, first(shape)), shape[2:end]
    end
    unsupported() = _refuse("`$x`", "draw with $_DRAW_FORMS")
    kind = if isempty(shape)
        type === Bool && f === :rand ? :bool :
            type in (nothing, Float64) ? (f === :rand ? :uniform : f === :randn ? :normal : :exponential) : unsupported()
    elseif length(shape) == 1 && isnothing(type) && f === :rand && Meta.isexpr(only(shape), :call, 3) &&
            first(only(shape).args) === :(:) && only(shape).args[2] === 1
        # A uniform index in 1:n. The count is a value of the step and may differ from call to call.
        shape = Any[last(only(shape).args)]
        :index
    elseif length(shape) == 1 && type in (nothing, Float64) && f !== :randexp
        # The length is that of a quantity, which every backend knows when it compiles.
        n = only(shape)
        Meta.isexpr(n, :call, 2) && first(n.args) === :length && _is_dotted_name(last(n.args)) || unsupported()
        shape = Any[last(n.args)]
        # A written `Float64` is kept: the vector is then 64-bit numbers
        # whatever the type of the vector whose length it takes.
        isnothing(type) ? (f === :rand ? :uniforms : :normals) : (f === :rand ? :uniforms64 : :normals64)
    else
        unsupported()
    end
    Expr(:call, getfield(_DRAW_METHODS, kind), g, shape...)
end

function _mark_draws(s, x)
    x isa Expr || return x
    x.head === :-> && return x
    x = Expr(x.head, (_mark_draws(s, a) for a in x.args)...)
    x.head === :call && first(x.args) in _DRAW_FUNCTIONS && length(x.args) >= 2 &&
        !Meta.isexpr(x.args[2], :parameters) && _is_generator_name(s, x.args[2]) || return x
    _draw_call(s, x)
end

"""Is `name(...)` a call of an update method, rather than of an ordinary Julia function?"""
function _is_method(s::_SyntaxScope, name, formals=s.formals)
    name isa Symbol || return false
    name in s.methods && return true
    name in values(_DRAW_METHODS) && return true
    name in _COPIES && return false
    isdefined(s.caller, name) && name ∉ formals && return getglobal(s.caller, name) isa _KernelRoutine
    endswith(String(name), "!")
end
_is_method_call(s, x) = Meta.isexpr(x, :call) && _is_method(s, first(x.args))
_broadcasts_method(s, x) = Meta.isexpr(x, :., 2) && Meta.isexpr(last(x.args), :tuple) && _is_method(s, first(x.args))
# `rows[i].moment`: a field of one entry of a bank, or of a record of arrays.
_is_entry_field(x) = Meta.isexpr(x, :., 2) && x.args[2] isa QuoteNode && Meta.isexpr(x.args[1], :ref, 2)
# Does `x` hold a step of its own: a method call, the read of an entry's field, or a choice that the build decides with
# an assignment in an arm?
_holds_step(s, x) = _holds_call(s, x) || _holds_assigning_choice(x)
function _holds_call(s, x)
    x isa Expr || return false
    x.head === :-> && return false
    _is_method_call(s, x) || _broadcasts_method(s, x) || _is_entry_field(x) || any(a -> _holds_call(s, a), x.args)
end
# The arms of such a choice are statements in front of the line (`_lower_choices!`). Every other assignment that stays in
# an expression is refused.
_holds_assigning_choice(x) = x isa Expr && !_binds_names(x) && x.head ∉ _KEEPS_CHOICES &&
    (_is_build_choice(x) && any(arm -> !isnothing(_assignment_in(arm)), x.args[2:3]) || any(_holds_assigning_choice, x.args))
_writes_state(s, x) = _calls_writer(s, x) || !isnothing(_assignment_in(x))
_calls_writer(s, x) = x isa Expr && x.head !== :-> &&
    ((_is_method_call(s, x) && first(x.args) ∉ s.pure) || any(a -> _calls_writer(s, a), x.args))
# Can the call `x` run a method that draws, though it has the name of one of this state's that changes nothing? On a
# state that this one holds, `peek(gate)` runs that state's `peek` (`_kernel_callee`). So can a method whose text has
# such a call. The statements keep the order that they have for the state's own method, and the build, which knows the
# method, refuses the text where that order gives another value than Julia's (`_note_late!`, `_late_beside`).
_can_run_held(s, x, formals=s.formals) = first(x.args) in s.pure &&
    (first(x.args) in s.state.on_held || _can_be_on_held(x, formals, s.state.held))
_holds_held_call(s, x) = x isa Expr && x.head !== :-> &&
    (_is_method_call(s, x) && _can_run_held(s, x) || any(a -> _holds_held_call(s, a), x.args))
# Can the first argument of the call `x` be a state that this one holds? So it is with a name that an equation gives a
# state (`held`), with an argument of the method, and with a field, as in `peek(m.inner)`. An input of the state is none
# by its own name, and neither is a value that the method computes.
function _can_be_on_held(x, formals, held)
    at = findfirst(a -> !Meta.isexpr(a, (:parameters, :kw)), x.args[2:end])
    isnothing(at) && return false
    a = x.args[1 + at]
    a isa Symbol ? a in formals || a in held : _is_dotted_name(a)
end

# ---- Expressions ---------------------------------------------------------

function _save!(s, out, x, stem=:value, written=x)
    name = _fresh!(s, stem)
    s.written[name] = written
    _lower_choices!(s, out, name, x)
    name
end

# ---- A choice that the build decides -------------------------------------

# A condition that the build of a method decides whatever its names hold
# (kernel_static.jl): `isnothing(x)`, also written `x === nothing`, `x isa T`,
# a size compared with an integer, and `!`, `&&`, `||` of these. A name alone
# can hold a value of the run, so `c ? a : b` on a name stays a value
# (`_kr_chosen`).
function _is_build_condition(c)
    c = _strip_block(c)
    c isa Expr || return false
    if c.head === :call
        f, args = c.args[1], c.args[2:end]
        f === :! && length(args) == 1 && return _is_build_condition(args[1])
        f === :isnothing && length(args) == 1 && return _is_dotted_name(args[1])
        # `x === nothing` and `x !== nothing`, with `nothing` on either side.
        f in _IDENTITY_COMPARISONS && length(args) == 2 && :nothing in args &&
            return all(a -> a === :nothing || _is_dotted_name(a), args)
        f === :isa && length(args) == 2 && return _is_dotted_name(args[1])
        return f in _SIZE_COMPARISONS && length(args) == 2 && any(_is_size, args) &&
            all(a -> a isa Integer || _is_size(a), args)
    end
    c.head in (:&&, :||) && all(_is_build_condition, c.args)
end
# `===` and `!==`, also as `≡` and `≢`. A size is an `Int`, and of two `Int`s they mean `==` and `!=` (`_static_compare`).
const _IDENTITY_COMPARISONS = (:(===), :(!==), :≡, :≢)
const _SIZE_COMPARISONS = (:(==), :(!=), :≠, :<, :(<=), :≤, :>, :(>=), :≥, _IDENTITY_COMPARISONS...)
# `a .=== b` has an operator of its own in the text.
const _DOTTED_IDENTITIES = (:.===, :.!==, :.≡, :.≢)
# The operator that the text has at `f`, as in `a === b`, `a .=== b`, `Base.:(===)(a, b)` and `map(===, a, b)`, or
# `nothing`. ReactiveKernels writes the function itself where it puts a kernel's equations into an arm.
function _written_comparison(@nospecialize(f))
    f isa QuoteNode && f.value isa Function && (f = f.value)
    f === (===) && return :(===)
    f === (!==) && return :(!==)
    Meta.isexpr(f, :., 2) && last(f.args) isa QuoteNode && _is_dotted_name(first(f.args)) && (f = last(f.args).value)
    f isa Symbol && (f in _IDENTITY_COMPARISONS || f in _DOTTED_IDENTITIES) ? f : nothing
end
_holds_identity(@nospecialize(x)) = !isnothing(_written_comparison(x)) || x isa Expr && any(_holds_identity, x.args)
_is_size(x) = (Meta.isexpr(x, :call, 3) && x.args[1] === :size && _is_dotted_name(x.args[2]) && x.args[3] isa Integer) ||
    (Meta.isexpr(x, :call, 2) && x.args[1] === :length && _is_dotted_name(x.args[2]))

# `c ? a : b` with such a `c`. In one of `_KEEPS_CHOICES` it stays where it is.
_is_build_choice(x) = Meta.isexpr(x, (:if, :elseif), 3) && _is_build_condition(x.args[1])
const _KEEPS_CHOICES = (:->, :comprehension, :typed_comprehension, :generator, :quote, :kr_map)
# The first such choice of `x` that is evaluated whenever `x` is, or that
# stands in the body of a loop or of a named function there: not one inside an
# anonymous function, a comprehension, or a branch of another choice. It comes
# with the names that are bound around it, `own`, and with the outermost part
# that binds one, or `nothing`. A condition that reads one of these names is no
# question for the build.
function _build_choice(x, own=Symbol[], outer=nothing)
    x isa Expr && x.head ∉ _KEEPS_CHOICES || return nothing
    if x.head in (:if, :elseif)
        return _is_build_choice(x) && !_reads_any(x.args[1], own) ? (; choice=x, own, outer) : nothing
    end
    _binds_names(x) && (outer = something(outer, x))
    parts = _parts_with_names(x, own)
    _first_found(((part, names),) -> _build_choice(part, names, outer), x.head in (:&&, :||) ? parts[1:1] : parts)
end
_replace_node(x, node, value) = x === node ? value :
    x isa Expr ? Expr(x.head, (_replace_node(a, node, value) for a in x.args)...) : x

# `lhs = rhs`, where `rhs` holds no step. `x = c ? a : b` with a `c` that the
# build decides is `if c; x = a; else; x = b; end`: only the chosen branch is
# built, so the two can differ in shape, be `nothing` or a named tuple, and
# read a part that the other does not have. Inside a larger expression the
# choice takes a name first. One inside a `let`, a loop or a function goes
# around the whole right side: in front of it, its arms could not read what is
# bound there, and a name for a `let` would have no shape (`_layout_expr` reads
# none).
function _lower_choices!(s, out, lhs, rhs)
    found = _build_choice(rhs)
    isnothing(found) && return push!(out, Expr(:(=), lhs, rhs))
    choice = found.choice
    if !isnothing(found.outer)
        Meta.isexpr(found.outer, :let) && _check_let_choice(s, found, lhs, rhs)
        # Each arm is one value, also where it is a block with a function in it.
        choice = Expr(:if, choice.args[1], (_block(Any[_replace_node(rhs, choice, arm)]) for arm in choice.args[2:3])...)
    elseif choice !== rhs
        name = _fresh!(s, :choice)
        s.written[name] = choice
        _lower_choices!(s, out, name, choice)
        return _lower_choices!(s, out, lhs, _replace_node(rhs, choice, name))
    end
    arms = map(choice.args[2:3]) do arm
        body = Any[]
        statements = _statements(arm)
        _lower_statements!(s, body, statements[1:end-1], nothing)
        _lower_assignment!(s, body, Expr(:(=), lhs, statements[end]))
        _block(body)
    end
    push!(out, Expr(:if, _strip_block(choice.args[1]), arms...))
end

# An assignment to a name outside the `let` cannot be a statement of an arm: it can read what the `let` binds, and a line
# of the `let` can read what it assigns. The words have the line up to the head of the `let`.
function _check_let_choice(s, found, lhs, rhs)
    inner = _first_found(arm -> _assignment_in(arm, found.own), found.choice.args[2:3])
    isnothing(inner) && return nothing
    ours = rhs !== found.outer || lhs isa Symbol && (lhs in s.fresh || lhs in s.results)
    line, instead = _let_said(found.outer)
    _refuse("the assignment `$(_text_said(inner))` inside the `let` of `$(ours ? "" : "$(_text_said(lhs)) = ")$line`", instead)
end
# A `let` up to its head, and what to write in its place.
function _let_said(x)
    heads = String[_text_said(a) for a in _let_lines(x) if Meta.isexpr(a, :(=), 2)]
    before = isempty(heads) ? "" : "$(join(("`$h`" for h in heads), ", ", " and ")) before the line, under " *
        "$(length(heads) == 1 ? "a name" : "names") that the state does not have, and "
    string("let ", join(heads, ", "), isempty(heads) ? "" : " ", "... end"), "write $(before)the line without the `let`"
end
# What a line holds of the methods of the state is moved in front of it (`_lift!`). Out of a `let`, a loop or a function
# it cannot be moved where it reads a name that is bound there, and an update would run once and at another time.
function _check_lifted(s, x)
    found = _bound_step(s, x, Symbol[], false)
    isnothing(found) && return nothing
    what = "`$(_text_said(found))`, with a method, a draw or the field of an entry,"
    if x.head === :let
        line, instead = _let_said(x)
        _refuse("$what inside `$line`", instead)
    elseif x.head in (:for, :while)
        _refuse("$what inside a loop of an expression", "write the loop as a statement before the line")
    end
    holds(y) = y === found || y isa Expr && any(holds, y.args)
    place = x.head === :block && !any(line -> _defines(line) && holds(line), x.args) ? "after" : "inside"
    _refuse("$what $place a function of an expression", "make the function a method of the state")
end
# The first part of `x` that cannot be moved. `bound` says that a loop or a function is around it, or that names are bound.
function _bound_step(s, x, own, bound::Bool)
    x isa Expr && x.head !== :-> && _holds_call(s, x) || return nothing
    moved = _is_method_call(s, x) || _is_entry_field(x) || x.head in (:if, :elseif, :&&, :||)
    (moved && _reads_any(x, own) || bound && _is_method_call(s, x) && first(x.args) ∉ s.pure) && return x
    inside = bound || _is_function(x) || x.head in (:for, :while)
    _first_found(((part, names),) -> _bound_step(s, part, names, inside || !isempty(names)), _parts_with_names(x, own))
end
# A call in `x` that can run the method of a held state is moved in front of `x` with the others. Out of a loop or a
# function that is right only where the method changes nothing. Behind a name that is bound, what stands before the call in
# `x` is read after it.
function _note_behind_names!(s, x)
    function find(y, own, bound, repeated)
        y isa Expr && y.head !== :-> || return :none
        bound && _is_method_call(s, y) && _can_run_held(s, y) && return repeated ? :repeated : :bound
        again = repeated || _is_function(y) || y.head in (:for, :while)
        found = Symbol[find(part, names, bound || again || !isempty(names), again)
            for (part, names) in _parts_with_names(y, own)]
        :repeated in found ? :repeated : :bound in found ? :bound : :none
    end
    found = find(x, Symbol[], false, false)
    found === :repeated ? _note_moved!(s) : found === :bound && _note_late!(s, x, Any[x])
    nothing
end
# `x` binds names, and `_check_lifted` has let it pass: an update in it stands before all of them, in the first value of a
# `let` or in a line before a function. So nothing that Julia reads after the names are bound has to be held. An assignment
# in `x` gives one of these names another value, or is refused with the whole line (`_assignment_within`).
function _lift_bound!(s, out, x)
    if x.head === :block
        from = findfirst(_defines, x.args)
        return Expr(:block, Any[(i < from ? _lift! : _lift_unheld!)(s, out, line) for (i, line) in enumerate(x.args)]...)
    end
    head, body = x.args
    lines = x.head === :let ? _let_lines(x) : ()
    if !isempty(lines) && Meta.isexpr(first(lines), :(=), 2) && !_is_function(first(lines))
        name, value = first(lines).args
        head = Expr(:block, Expr(:(=), name, _lift!(s, out, value)), lines[2:end]...)
    end
    Expr(x.head, _lift_unheld!(s, out, head), _lift_unheld!(s, out, body))
end
function _lift_unheld!(s, out, x)
    _holds_step(s, x) || return x
    taken = _is_method_call(s, x) || _broadcasts_method(s, x) || _is_entry_field(x) || x.head in (:if, :elseif, :&&, :||, :generator)
    taken ? _lift!(s, out, x) : Expr(x.head, Any[_lift_unheld!(s, out, a) for a in x.args]...)
end

# The field's array has the entries along its first axis, so the read is a step
# that takes a whole row, with a name for its index. In a larger expression
# `rows.moment[i]` would be one number of a matrix.
function _entry_field!(s, out, x)
    bank, i = x.args[1].args
    _kr_is_open_index(i) && _refuse("`$x`", "write the index of one entry, as in `$bank[i].$(x.args[2].value)`")
    i = _lift!(s, out, i)
    _is_entry_index(i) || (i = _save!(s, out, i, :index))
    Expr(:., Expr(:ref, bank, i), x.args[2])
end
# The indices that a step reads without a value of their own: `i` and `i + 1`.
_is_entry_index(i) = _is_dotted_name(i) ||
    (Meta.isexpr(i, :call, 3) && i.args[1] === :+ && i.args[3] === 1 && _is_dotted_name(i.args[2]))

# The places `at` of the arguments `args` in the order in which Julia computes
# them: from left to right, and those after a `;` last. Julia's syntax tree has
# the part after the `;` first.
_in_order(args, at=eachindex(args)) = Int[Int[i for i in at if !Meta.isexpr(args[i], :parameters)];
    Int[i for i in at if Meta.isexpr(args[i], :parameters)]]
# The same for the arguments of a call with a dot, `f.(a, k=x, b; l=y)`, which are a tuple. There Julia computes
# every keyword after the arguments that are none: those written with a comma first, then those after the `;`.
_in_dotted_order(args) = Int[Int[i for i in eachindex(args) if !Meta.isexpr(args[i], (:kw, :parameters))];
    Int[i for i in eachindex(args) if Meta.isexpr(args[i], :kw)];
    Int[i for i in eachindex(args) if Meta.isexpr(args[i], :parameters)]]

# Can a step inside the later argument `x` overwrite what `a` reads? Before a
# positional argument with a step every value is held. A draw writes only its
# generator, so before a keyword that draws only what reads the generator is
# held, and a table of data is not copied.
function _overwrites(s, x, a)
    Meta.isexpr(x, (:kw, :parameters)) && isnothing(_assignment_in(x)) || return _writes_state(s, x)
    read = _syntax_names!(Set{Symbol}(), a)
    apart(call) = first(call.args) in values(_DRAW_METHODS) && _kr_root(call.args[2]) ∉ read
    writes(y) = y isa Expr && y.head !== :-> &&
        ((_is_method_call(s, y) && first(y.args) ∉ s.pure && !apart(y)) || any(writes, y.args))
    writes(x)
end
# When Julia (1.10 to 1.13) reads the argument `a` of `call`, among the arguments
# that it computes after `a` (`_in_order`, `_in_dotted_order`):
# - `:now`, before all of them. So it is for every argument of a call without a
#   keyword, and for every value that is computed.
# - `:called`, when it makes the call, after all of them. In a call with a keyword
#   that is a name that stands alone before the `;`, as `n` in `f(n; k=step!(z))`,
#   in `f(n, k=step!(z))` and in `f(n, step!(z); k=1)`, and a field one dot deep,
#   if the call has no dot.
# - `:gathered`, where it gathers the keywords: after the arguments before the `;`
#   and before those after it. That is such a name or field as the value of a
#   keyword written with a comma, as `n` in `f(a=n, step!(z); k=step!(z))`, which
#   is read between the two steps. Where nothing stands after the `;`, or the call
#   has none, that is when the call is made: `:called`.
# The arguments of `f.(...)` are a tuple. There a keyword written with a comma is
# computed like one after the `;`, in its place among the keywords: `:now`.
function _read_when(call, a)
    call.head in (:call, :tuple) || return :now
    split = any(b -> Meta.isexpr(b, :parameters) && !isempty(b.args), call.args)
    split || any(b -> Meta.isexpr(b, :kw), call.args) || return :now
    comma = Meta.isexpr(a, :kw, 2)
    comma && call.head === :tuple && return :now
    comma && (a = last(a.args))
    Meta.isexpr(a, :..., 1) && (a = only(a.args))
    a isa Symbol || (call.head === :call && _is_dotted_name(a) && first(a.args) isa Symbol) || return :now
    comma && split ? :gathered : :called
end
# The argument `x` with the values that it reads now, under a name of their own.
# This pass cannot tell a value that the build fixes from a quantity. The build
# is told the name, which stands for such a value itself (`_kernel_bind!`).
# `later` are the steps that it is held before, where the statement can have another one after these (`_held_beside!`).
# `written` is the text that the name shows, where that is another one.
function _hold!(s, out, x, later=Any[], written=x)
    Meta.isexpr(x, (:kw, :(=)), 2) && return Expr(x.head, first(x.args), _hold!(s, out, last(x.args), later))
    Meta.isexpr(x, :..., 1) && return Expr(:..., _hold!(s, out, only(x.args), later))
    _reads_quantity(s, x) && x ∉ s.fresh || return x
    name = _save!(s, out, x, :value, written)
    push!(s.early, name)
    s.before[name] = later
    name
end
# The same for a name at a place that keeps a name as a name: an argument of an update, a field of a named tuple
# and a value of a `return` of several values. Julia reads the name there when it comes to it, before the steps of
# what follows. This pass cannot tell a number from a stream, and the build decides what the held name is
# (`_kernel_keeps`): a copy of a number or an array, and the record, the stream, the state or the function itself,
# which Julia hands on as the same object. The build is told these names apart from the others.
function _hold_name!(s, out, x, later=Any[])
    held = _hold!(s, out, x, later)
    held === x || push!(s.kept, held)
    held
end
# The lowered text `x` with what each name of `kept` holds in the place of that name, for what asks which names a text
# writes. A record is held as itself (`_kernel_keeps`), so `value = m` and then `put!(value, c)` write a field of `m`.
function _named_again(x, kept)
    isempty(kept) && return x
    named = Dict{Symbol,Any}()
    is_hold(y) = Meta.isexpr(y, :(=), 2) && y.args[1] in kept
    again(y) = y isa Symbol ? (haskey(named, y) ? again(named[y]) : y) : !(y isa Expr) ? y :
        Expr(y.head, Any[again(a) for a in y.args if !is_hold(a)]...)
    find!(y) = y isa Expr && (is_hold(y) ? (named[y.args[1]] = y.args[2]; nothing) : foreach(find!, y.args))
    find!(x)
    again(x)
end
# A number, a function, a `Symbol` and `nothing` are no quantity, and an
# anonymous function reads its names when it is called, as in `(i -> w)(1)`.
_reads_quantity(s, x) = x isa Symbol ? x ∉ _KERNEL_CONSTANTS && !_is_function_name(s, x) :
    x isa Expr && x.head !== :-> && (any(a -> _reads_quantity(s, a), x.head === :call ? x.args[2:end] : x.args) ||
        (x.head === :call || x.head === :. && Meta.isexpr(last(x.args), :tuple)) && _reads_when_called(s, first(x.args)))
function _reads_when_called(s, f)
    Meta.isexpr(f, :->) || return !_is_dotted_name(f) && _reads_quantity(s, f)
    given = _function_arguments(f)
    read = _syntax_names!(Set{Symbol}(), Expr(:block, last(f.args), (last(a.args) for a in given if _has_default(a))...))
    any(n -> _reads_quantity(s, n), setdiff(read, foldl(_bound_names!, given; init=Symbol[])))
end

# ---- A name before a later step ------------------------------------------

# Julia hands a call what a name stood for where it read the name. A later step of the same call that writes into
# that value is seen through it, and one that assigns the name anew is not. So a name before a later step is
# - left as it is where the steps write into its value and do not assign it anew: the call gets the value itself,
#   with what they wrote;
# - held where they assign it anew and none writes into the old value: the call gets the one from before;
# - refused where a write into the old value can stand beside an assignment, since no statement gives both.
# What the steps do is read from the texts of the state's methods (`_StateTexts`). What the pass cannot say of a step
# goes to the build with it (`_ask_beside`), which knows what the step can write and refuses the text where the call
# would not get Julia's value (`_kernel_beside`).
#
# What the steps of one path through a text do to the value that a name had before them. A set of these, one bit
# each, is what a text can do.
const _UNTOUCHED = 0x01            # nothing
const _WRITTEN = 0x02              # write into it
const _ANEW = 0x04                 # assign the name anew: what follows is done to another value
const _WRITTEN_THEN_ANEW = 0x08    # write into it and then assign the name anew
function _then(a::UInt8, b::UInt8)
    (a == 0x00 || b == 0x00) && return 0x00
    out = a & (_ANEW | _WRITTEN_THEN_ANEW)
    a & _UNTOUCHED != 0x00 && (out |= b)
    if a & _WRITTEN != 0x00
        b & (_UNTOUCHED | _WRITTEN) != 0x00 && (out |= _WRITTEN)
        b & (_ANEW | _WRITTEN_THEN_ANEW) != 0x00 && (out |= _WRITTEN_THEN_ANEW)
    end
    out
end
struct _Done
    falls::UInt8       # by the paths that reach the end of the text
    leaves::UInt8      # by those that leave before it, with `return`, `break` or `continue`
    unread::Bool       # a step on one of them cannot be read for the name
    as_own::Bool       # a call made on the name is read by the text of the state's own method. Where the name is a state
                       # that this one holds, the call runs that state's update (`_kernel_callee`)
end
const _NOTHING_DONE = _Done(_UNTOUCHED, 0x00, false, false)
const _UNREAD = _Done(_UNTOUCHED, 0x00, true, false)
_done(what::UInt8) = _Done(what, 0x00, false, false)
_then(a::_Done, b::_Done) = _Done(_then(a.falls, b.falls), a.leaves | _then(a.falls, b.leaves),
    a.unread | (a.falls != 0x00 && b.unread), a.as_own | (a.falls != 0x00 && b.as_own))
_or(a::_Done, b::_Done) = _Done(a.falls | b.falls, a.leaves | b.leaves, a.unread | b.unread, a.as_own | b.as_own)
# A loop makes no round, or one after another. A round that is cut short is taken as one that goes on, which adds
# paths and takes none away.
function _rounds(round::_Done)
    once, done = round.falls | round.leaves, _UNTOUCHED
    while true
        next = done | _then(done, once)
        next == done && break
        done = next
    end
    _Done(done, round.leaves == 0x00 ? 0x00 : done, round.unread, round.as_own)
end

# A method of the state as it is read for this: its arguments, their defaults and its text.
struct _MethodText
    positional::Vector{Symbol}
    keywords::Vector{Symbol}
    defaults::Dict{Symbol,Any}
    body::Any
    layered::Bool      # `next(...)` in it calls the routine that it replaces
end
# What the pass knows of the state around a method. A free update has none of it.
struct _StateTexts
    methods::Dict{Symbol,_MethodText}
    # A name that an equation of the state gives the value of another one, without a copy of it, as in `near = m` or
    # `row = vec(w)` => the parts of that name. `:some` where the name is one of several, where it is one only if the
    # caller leaves an input out, as in `state(w; v=w)`, and where a method gives the name a value of its own.
    shared::Dict{Symbol,Any}
    held::Set{Symbol}      # the names that an equation can give a state of its own, as `gate = averaging(rng)`
    on_held::Set{Symbol}   # the methods with a call that can run a method of such a state (`_can_run_held`)
end
_StateTexts() = _StateTexts(Dict{Symbol,_MethodText}(), Dict{Symbol,Any}(), Set{Symbol}(), Set{Symbol}())
function _state_texts(caller, defs, layered=(), equations=(), defaults=())
    texts = _StateTexts()
    for d in defs
        sig = first(d.args)
        positional, keywords, defaults_of = Symbol[], Symbol[], Dict{Symbol,Any}()
        function name!(names, a)
            if Meta.isexpr(a, :kw, 2) && first(a.args) isa Symbol
                defaults_of[first(a.args)] = last(a.args)
                a = first(a.args)
            end
            a isa Symbol && push!(names, a)
        end
        for a in sig.args[2:end]
            Meta.isexpr(a, :parameters) ? foreach(k -> name!(keywords, k), a.args) : name!(positional, a)
        end
        texts.methods[first(sig.args)] = _MethodText(positional, keywords, defaults_of, last(d.args), first(sig.args) in layered)
    end
    function share!(name, x, always)
        name isa Symbol || return
        names = _handed_on(caller, x)
        isempty(names) && return
        alone = always && !Meta.isexpr(_strip_block(x), (:if, :tuple)) && length(names) == 1
        texts.shared[name] = alone && !haskey(texts.shared, name) ? _name_parts(only(names)) : :some
    end
    for x in equations
        Meta.isexpr(x, :(=), 2) || continue
        lhs, rhs = x.args
        lhs isa Symbol && _can_make_state(caller, rhs) && push!(texts.held, lhs)
        if Meta.isexpr(lhs, :tuple) && Meta.isexpr(rhs, :tuple) && length(lhs.args) == length(rhs.args)
            foreach((n, v) -> share!(n, v, true), lhs.args, rhs.args)
        else
            share!(lhs, rhs, true)
        end
    end
    foreach(((n, x),) -> share!(n, x, false), defaults)
    function part!(x, own)
        x isa Expr || return
        if _is_assigning(x) && !startswith(String(x.head), ".")
            for n in (Meta.isexpr(x.args[1], :tuple) ? x.args[1].args : x.args[1:1])
                n isa Symbol && n ∉ own && haskey(texts.shared, n) && (texts.shared[n] = :some)
            end
        end
        foreach(a -> part!(a, own), x.args)
    end
    foreach(m -> part!(m.body, [m.positional; m.keywords]), values(texts.methods))
    calls_held(x, own) = x isa Expr && x.head !== :-> && (Meta.isexpr(x, :call) && haskey(texts.methods, first(x.args)) &&
        (first(x.args) in texts.on_held || _can_be_on_held(x, own, texts.held)) || any(a -> calls_held(a, own), x.args))
    while true
        found = [f for (f, m) in texts.methods if f ∉ texts.on_held &&
            any(x -> calls_held(x, [m.positional; m.keywords]), Any[m.body; collect(values(m.defaults))])]
        isempty(found) && return texts
        union!(texts.on_held, found)
    end
end
# Can `x` be the call of a state, as `averaging(rng)`? The module can get the name later, and the block around the text can
# give it to a state, whatever the module has under it. No state has the name of one of Julia's functions.
_can_make_state(caller, x) = Meta.isexpr(x, :call) && first(x.args) isa Symbol && isnothing(_julia_name(caller, first(x.args)))

# The parts of an expression that Julia hands on without a copy. The value of `c ? a : b` is that of `a` or of `b`, a
# tuple and a named tuple hold what stands in them, and `vec(a)`, `a'` and `@view a[1:2]` are other views of `a`.
# `name` is called for each name among these parts and `other` for every other part, and what they return stands in
# the expression that comes back. These functions of Base and LinearAlgebra hand on their first argument, and those of
# `_SHARING_EACH` one of several. An entry of a written tuple, as `(a, b)[1]`, is one of its parts.
const _VIEWS = (:vec, :adjoint, :transpose, :reshape, :view, :selectdim, :dropdims,
    :Symmetric, :Hermitian, :LowerTriangular, :UpperTriangular, :UnitLowerTriangular, :UnitUpperTriangular)
const _SHARING = (_VIEWS..., :identity)
# `caller` is the module of the text, or the scope of a method, whose names hide the module's.
const _SHARING_EACH = (:ifelse, :something, :coalesce)
_is_sharing(caller, f, among=_SHARING) = _julia_name(caller, f) in among
# The name that Base or LinearAlgebra has for the function that `f` is there, or `nothing`: `:copy` for `copy`, for
# `Base.copy` and for `again` after `const again = copy`.
function _julia_name(caller::Module, @nospecialize(f))
    f isa Symbol && !isdefined(caller, f) && return isdefined(Base, f) ? f : nothing
    value = _named_there(caller, f)
    value isa Union{Function,DataType,UnionAll} || return nothing
    for name in (f isa Symbol ? f : f.args[2].value, nameof(value)), m in (Base, LinearAlgebra)
        isdefined(m, name) && getglobal(m, name) === value && return name
    end
    nothing
end
_julia_name(s::_SyntaxScope, @nospecialize(f)) = _is_dotted_name(f) && first(_name_parts(f)) ∉ s.formals ? _julia_name(s.caller, f) : nothing
# What the module has under the name `f` or `M.f`, or `nothing`.
function _named_there(caller::Module, @nospecialize(f))
    f isa Symbol && return isdefined(caller, f) ? getglobal(caller, f) : nothing
    _is_dotted_name(f) || return nothing
    m = _named_there(caller, f.args[1])
    m isa Module ? _named_there(m, f.args[2].value) : nothing
end
# `arms` runs what is done for the two arms of a choice.
function _each_handed(name, other, caller, x, arms=(condition, yes, no) -> (yes(), no()))
    again(y) = _each_handed(name, other, caller, y, arms)
    x = _strip_block(x)
    _is_dotted_name(x) && return _is_function_of(caller, x) ? x : name(x)
    x isa Expr || return other(x)
    if x.head in (:if, :elseif) && length(x.args) == 3
        condition = x.args[1]
        condition = _is_build_condition(condition) ? condition : other(condition)
        return Expr(:if, condition, arms(condition, () -> again(x.args[2]), () -> again(x.args[3]))...)
    elseif x.head === :tuple
        field(a) = a isa Symbol ? Expr(:kw, a, again(a)) : Meta.isexpr(a, :., 2) && a.args[2] isa QuoteNode ?
            Expr(:kw, a.args[2].value, again(a)) : Meta.isexpr(a, (:kw, :(=)), 2) ? Expr(a.head, a.args[1], again(a.args[2])) : other(a)
        return Expr(:tuple, (Meta.isexpr(a, :parameters) ? Expr(:parameters, map(field, a.args)...) :
            Meta.isexpr(a, :(=)) ? field(a) : Meta.isexpr(a, :...) ? other(a) : again(a) for a in x.args)...)
    elseif x.head === Symbol("'")
        return Expr(x.head, again(only(x.args)))
    elseif x.head === :ref && _is_tuple(x.args[1])
        return Expr(:ref, again(x.args[1]), map(a -> _each_name(other, caller, a), x.args[2:end])...)
    elseif Meta.isexpr(x, :., 2) && x.args[2] isa QuoteNode && _is_tuple(x.args[1])
        return Expr(:., again(x.args[1]), x.args[2])
    elseif x.head === :call && any(a -> Meta.isexpr(a, :...), x.args)
        return other(x)
    elseif x.head === :call && _is_sharing(caller, x.args[1])
        first_given = findfirst(a -> !Meta.isexpr(a, (:parameters, :kw)), x.args[2:end])
        isnothing(first_given) && return other(x)
        return Expr(:call, x.args[1],
            (i == first_given ? again(a) : _each_name(other, caller, a) for (i, a) in enumerate(x.args[2:end]))...)
    elseif x.head === :call && _is_sharing(caller, x.args[1], _SHARING_EACH)
        chosen = x.args[1] === :ifelse ? 2 : 1
        return Expr(:call, x.args[1], (i < chosen ? other(a) : again(a) for (i, a) in enumerate(x.args[2:end]))...)
    elseif x.head === :macrocall && x.args[1] === Symbol("@view") && Meta.isexpr(last(x.args), :ref)
        array, at... = last(x.args).args
        return Expr(:macrocall, x.args[1:end-1]..., Expr(:ref, again(array), map(a -> _each_name(other, caller, a), at)...))
    end
    other(x)
end
# Whether `x` is a tuple or a named tuple as it is written, or a choice between two.
function _is_tuple(x)
    x = _strip_block(x)
    Meta.isexpr(x, :tuple) || (Meta.isexpr(x, (:if, :elseif), 3) && _is_tuple(x.args[2]) && _is_tuple(x.args[3]))
end
# `x` with `f(n)` in the place of each name `n` that it reads. The index of a view stays an index, as in `1:n`, and so
# does a tuple of them. Another expression, as `at[1]`, is one value, unless it reads the array's `end`.
function _each_name(f, caller, x)
    again(a) = _each_name(f, caller, a)
    _is_dotted_name(x) && return _is_function_of(caller, x) || x in (:end, :begin) ? x : f(x)
    x isa Expr || return x
    x.head === :call && return Expr(:call, x.args[1], map(again, x.args[2:end])...)
    x.head === :tuple && return Expr(:tuple, map(again, x.args)...)
    x.head === :parameters && return Expr(:parameters, (a isa Symbol ? Expr(:kw, a, again(a)) : again(a) for a in x.args)...)
    x.head in (:kw, :(=)) && return Expr(x.head, x.args[1], again(x.args[2]))
    _reads_end(x) ? x : f(x)
end
_reads_end(x) = x in (:end, :begin) || (x isa Expr && any(_reads_end, x.head === :ref ? x.args[1:1] : x.args))
_is_function_of(caller::Module, x) = x isa Symbol && isdefined(caller, x) && getglobal(caller, x) isa Union{Function,Type}
_is_function_of(s::_SyntaxScope, x) = _is_function_name(s, x)
# The names among these parts.
function _handed_on(caller, x)
    names = Any[]
    _each_handed(n -> (push!(names, n); n), identity, caller, x)
    unique(names)
end
# What is done for a part of an operand, with an arm of its own for each arm of a choice that the build decides: the
# build takes one of the two and does not read the other. `at` holds the statements in front of the part, and those
# that a part of an arm needs stand in an `if` with the same condition.
function _arm_by_arm(s, at::Ref)
    function (condition, yes, no)
        _is_build_condition(condition) || return yes(), no()
        front, made = at[], (Any[], Any[])
        values = map(((yes, true), (no, false)), made) do (arm, taken), statements
            push!(s.within, condition => taken)
            at[] = statements
            value = arm()
            pop!(s.within)
            value
        end
        at[] = front
        all(isempty, made) || push!(front, Expr(:if, condition, map(_block, made)...))
        values
    end
end
# `f(y)` for each name that `x` hands on, or with `other` for each other part, in the arm where it stands.
_visit_names(f, s, x) = (_each_handed(n -> (f(n); n), identity, s, x, _arm_by_arm(s, Ref(Any[]))); nothing)
_visit_others(f, s, x) = (_each_handed(identity, y -> (f(y); y), s, x, _arm_by_arm(s, Ref(Any[]))); nothing)
# `f(arm)` for the value of each arm of a choice with statements in its arms, which is the last of them.
function _visit_arms(f, s, x)
    Meta.isexpr(x, (:if, :elseif), 3) || return f(x)
    visit(arm) = () -> _visit_arms(f, s, last(_statements(arm)))
    _arm_by_arm(s, Ref(Any[]))(x.args[1], visit(x.args[2]), visit(x.args[3]))
    nothing
end

# ---- What a value can be itself --------------------------------------------

# What a call returns can be what it was given: `keep(w)` is `w` for `keep(v) = v`. So a later step that writes into `w`
# is seen through it, and the pass, which computes the call before the step, has the value from before. The names whose
# value an expression can be itself, or hold, are read
# - in the text of a method of the state, which can also return a quantity of the state that it was not given;
# - in the text of an update from outside and in the equations of a kernel, by the build (`_kernel_hands_on`);
# - for a function of Base or LinearAlgebra by its name: those of `_MAKES_NEW` return a new value;
# - for any other function not at all: it can return each of its arguments.
struct _Way
    name::Any                        # a name of the text that is being lowered
    part::Union{Nothing,Vector{Any}} # where it stands in the value: `:a` in `(; a=w)`, 2 in `(v, w)`, both in `(v, (; a=w))`,
                                     # and empty where the value is that of the name. `nothing` where that is not known.
                                     # A function holds what a call of it gives at `_CALLED`
    calls::Vector{Any}               # what only the build can say and what has to hold for this way, the innermost first:
                                     # - a call that it went through and that has to hand on its argument, `(f, update, on, at)`,
                                     #   where `on` is the first argument of an update, which can be a state with an update
                                     #   `f` of its own, and `at` the place or the keyword of the argument. `update` is
                                     #   `false` for a function, `:bound` for one that counts only if `bindings` or the
                                     #   block around the text gives `f`, `:held` where only an update of such a state
                                     #   counts, and `nothing` for a function that hands on the entries of a tuple alone
                                     #   (`_OF_ENTRIES`). `:anew` and `:left_out` ask whether a name of Julia's stands for
                                     #   another function (`_PLACED`, and the copy that `_hold_lent!` leaves out);
                                     # - a condition of the build and the arm in which the way stands, `condition => taken`;
                                     # - at most one `_Among`, at the front
    before::Vector{Any}              # the steps that the pass held the name before
end
_Way(name) = _Way(name, Any[], Any[], Any[])
_way_with(w::_Way; name=w.name, part=w.part, calls=w.calls, before=w.before) = _Way(name, part, calls, before)
# The ways by which a name that a text assigns can be the same value, by their `calls`: one of them has to hold. Each
# assignment, and each round of a loop, adds the calls of its own line alone, since a way through another assigned name
# begins with the `_Among` of that one. The paths themselves are never written out: a text of helper functions, as a step
# of Runge and Kutta, has more of them with every line.
mutable struct _Among
    ways::Vector{Vector{Any}}
end
# Adds `ways` to those of an assigned name, `found`. Says whether one of them is another value than those that it had.
function _gather!(found::Vector{_Way}, ways)
    more = false
    for w in ways
        i = findfirst(o -> o.name == w.name && o.part == w.part && issetequal(o.before, w.before), found)
        if isnothing(i)
            push!(found, _way_with(w; calls=Any[_Among([w.calls])]))
            more = true
        else
            among = only(found[i].calls)
            among === get(w.calls, 1, nothing) && length(w.calls) == 1 && continue
            any(calls -> issetequal(calls, w.calls), among.ways) || push!(among.ways, w.calls)
        end
    end
    more
end
# Whether the way with `calls` holds as it stands: whatever the calls hand on, and with `arms` whatever the build decides.
_holds_anyway(calls, arms::Bool=false) = isempty(calls) ||
    _comes_back(first(_way_table([[calls]], c -> arms && c isa Pair)), 1, identity)
# The ways without an `_Among` that holds anyway, as that of `a` after `a = w`.
_settled(ways) = _Way[!isempty(w.calls) && first(w.calls) isa _Among && _holds_anyway(w.calls[1:1]) ?
    _way_with(w; calls=w.calls[2:end]) : w for w in ways]
# The way with the arms of the build that are being read around it.
_within_arms(s, w::_Way) = _way_with(w; calls=unique(Any[w.calls; reverse(s.within)]))
# `roots` as numbers, for the code of the build and for a routine: each root has several ways, and one of them has to hold.
# In the table each entry is a list of ways, first those of `roots`, and each way is a list of what has to hold: `i` for
# the i-th of the calls that come with the table, and `-i` for the i-th entry of the table. `known` says of a call whether
# it holds, or `nothing` where the build is to say it.
function _way_table(roots, known=_ -> nothing)
    table, asked, places = Vector{Vector{Int}}[Vector{Int}[] for _ in roots], Any[], IdDict{Any,Int}()
    open = Pair{Int,Any}[i => ways for (i, ways) in enumerate(roots)]
    function place(among)
        haskey(places, among) && return places[among]
        push!(table, Vector{Int}[])
        push!(open, length(table) => among.ways)
        places[among] = length(table)
    end
    while !isempty(open)
        i, ways = popfirst!(open)
        for calls in ways
            answers = Any[c isa _Among ? nothing : known(c) for c in calls]
            any(a -> a === false, answers) && continue
            line = Int[]
            for (c, answer) in zip(calls, answers)
                answer === true && continue
                c isa _Among || c in asked || push!(asked, c)
                push!(line, c isa _Among ? -place(c) : findfirst(==(c), asked))
            end
            line in table[i] || push!(table[i], line)
        end
    end
    table, asked
end
# Whether one of the ways of the entry `at` of a table holds, where `holds` says it of the i-th call. An entry is read once:
# a way that comes back to it adds nothing.
_comes_back(table::Vector{Vector{Vector{Int}}}, at::Int, @nospecialize(holds)) = _comes_back(table, at, holds, Set{Int}(), Dict{Int,Bool}())
function _comes_back(table::Vector{Vector{Vector{Int}}}, at::Int, @nospecialize(holds), seen::Set{Int}, known::Dict{Int,Bool})
    at in seen && return false
    push!(seen, at)
    for way in table[at]
        all(Iterators.reverse(way)) do i
            i < 0 && return _comes_back(table, -i, holds, seen, known)
            haskey(known, i) || (known[i] = holds(i)::Bool)
            known[i]
        end && return true
    end
    false
end
# A text that puts a value into itself, as `a = (; a, b)` in a loop, has no last way. Beyond this depth the part is not known.
const _DEEPEST_PART = 6
const _CALLED = :->
# The ways of a value that holds one with the ways `ways` at `at`, and those of the part `at` of a value.
_held_at(ways, at) = _Way[_way_with(w; part=isnothing(w.part) || length(w.part) == _DEEPEST_PART ? nothing : Any[at; w.part]) for w in ways]
_somewhere(ways) = _Way[_way_with(w; part=nothing) for w in ways]
# Whether the way is that of something in a tuple or in a function, and not that of the value itself.
_in_a_part(w::_Way) = !isnothing(w.part) && !isempty(w.part)
function _part_of(ways, at)
    found = _Way[]
    for w in ways
        if isnothing(w.part)
            push!(found, w)
        elseif isempty(w.part)
            # The value of the name: its field has a name too. An entry, as `rows[1]`, is said by the whole.
            push!(found, at isa Symbol && length(_name_parts(w.name)) < _DEEPEST_PART ?
                _way_with(w; name=Expr(:., w.name, QuoteNode(at))) : _way_with(w; part=nothing))
        elseif first(w.part) == at
            push!(found, _way_with(w; part=w.part[2:end]))
        elseif typeof(first(w.part)) !== typeof(at)
            push!(found, _way_with(w; part=nothing))        # `(; a=w)[1]`
        end
    end
    found
end
# The text that is read for them: the one that is being lowered, or that of a method of the state that it calls.
struct _WayText
    given::Dict{Symbol,Vector{_Way}}    # its arguments, and the names that it binds or assigns, with what each can be
    reading::Vector{Symbol}             # the methods whose text is being read
end
_WayText() = _WayText(Dict{Symbol,Vector{_Way}}(), Symbol[])

# These give a new array or a number for arrays and numbers. What a tuple or a function that is written in the call holds
# or returns can come back as it is, as in `collect((w, v))` and `map(() -> w)`. Not among them, though they compute
# something for other arguments: `float(w)`, `real(w)`, `repeat(w)` and `max(w, v)` can be `w` itself, and `permutedims(w)`
# has its entries.
const _MAKES_NEW = Set{Symbol}([:+, :-, :*, :/, :\, :^, :copy, :deepcopy, :similar, :zero, :one, :zeros, :ones, :fill,
    :collect, :Array, :Vector, :Matrix, :vcat, :hcat, :cat, :reverse, :sort, :sortperm, :circshift, :map, :filter,
    :cumsum, :cumprod, :diff, :sum, :prod, :maximum, :minimum, :extrema, :argmax, :argmin, :findmax, :findmin,
    :findfirst, :findlast, :findall, :count, :any, :all, :length, :size, :axes, :eachindex, :ndims,
    :inv, :pinv, :dot, :norm, :det, :logdet, :tr, :kron, :cross, :diag, :diagm, :triu, :tril, :cholesky, :lu, :qr,
    :|, :&, :xor, :⊻, :~, :!, :<, :>, :<=, :>=, :≤, :≥, :(==), :(!=), :≠, :≈, :in, :∈, :isequal, :isapprox, :isless,
    :isnan, :isinf, :isfinite, :iszero, :isone, :isodd, :iseven, :isempty, :issorted, :signbit,
    :abs, :abs2, :sign, :inv, :sqrt, :cbrt, :exp, :exp2, :exp10, :expm1, :log, :log2, :log10, :log1p, :hypot, :sin, :cos,
    :tan, :asin, :acos, :atan, :sinh, :cosh, :tanh, :asinh, :acosh, :atanh, :floor, :ceil, :round, :trunc, :div, :÷, :rem,
    :%, :mod, :mod1, :fld, :cld, :divrem, :<<, :>>])
# Of one argument, `+a` and `*(a)` can be `a`, and `==(a)` is a function that holds it.
const _OF_TWO = (:+, :*, :filter, :<, :>, :<=, :>=, :≤, :≥, :(==), :(!=), :≠, :≈, :in, :∈, :isequal, :isapprox)
# Of a tuple or a named tuple that they are given by its name, these can hand on an entry.
const _OF_ENTRIES = (:reverse, :collect, :map, :filter, :sort, :vcat, :hcat, :sum, :prod, :maximum, :minimum, :extrema, :findmax, :findmin)
# Those of the arguments `given` of the call of `f` that its value can be or hold.
function _can_come_back(s, @nospecialize(f), given)
    f in _DRAW_FUNCTIONS || _is_dotted_operator(f) ? empty(given) : _known_to_hand_on(_julia_name(s, f), given)
end
_known_to_hand_on(::Nothing, given) = given
_known_to_hand_on(f::Symbol, given) = f in _SHARING ? given[1:min(end, 1)] : f in (:oftype, :convert) ? given[2:end] :
    f in _MAKES_NEW && !(f in _OF_TWO && length(given) == 1) ? filter(a -> _holds_values(last(a)), given) : given
# Whether `x` is a view of an array, or the array itself, so that what stands at an index of it is a number or a new array.
_gives_array(s, x) = (x = _strip_block(x); Meta.isexpr(x, Symbol("'")) || Meta.isexpr(x, :macrocall) && x.args[1] === Symbol("@view") ||
    Meta.isexpr(x, :call) && _julia_name(s, first(x.args)) in _VIEWS)
_holds_values(x) = Meta.isexpr(_strip_block(x), (:tuple, :vect, :comprehension, :generator, :->))
# The same for a name that the text binds: `t` in `let t = (w, v); collect(t) end`.
_name_holds_values(s, x, t) = _is_dotted_name(x) && haskey(t.given, first(_name_parts(x))) && any(_in_a_part, _name_ways(s, x, t))

function _ways(s, x, t::_WayText=_WayText())
    x = _strip_block(x)
    ways(y) = _ways(s, y, t)
    all_ways(ys) = reduce(vcat, map(ways, ys); init=_Way[])
    _is_dotted_name(x) && return _name_ways(s, x, t)
    x isa Expr || return _Way[]
    h = x.head
    if h in (:if, :elseif)
        condition, arms = x.args[1], x.args[2:end]
        # In another text the names of a condition can be that text's own.
        _is_build_condition(condition) && !any(n -> haskey(t.given, n) || (!isempty(t.reading) && n in s.formals),
            _syntax_names!(Set{Symbol}(), condition)) || return all_ways(arms)
        return _Way[_way_with(w; calls=unique(Any[w.calls; condition => i == 1])) for (i, arm) in enumerate(arms) for w in ways(arm)]
    elseif h === :call
        return _call_ways(s, x, t)
    elseif h === :. && Meta.isexpr(last(x.args), :tuple)
        # A broadcast makes a new array of what the function gives, and over a tuple another tuple.
        f, given = x.args[1], last(x.args).args
        written = filter(a -> _holds_values(a) || _name_holds_values(s, a, t), given)
        return isempty(written) ? _function_gives(s, f, t) : _call_ways(s, Expr(:call, f, written...), t)
    elseif h === :ref
        # `w[1:2]` is a new array. `rows[1]` can be a record that a tuple of the state holds.
        _gives_array(s, x.args[1]) && return _Way[]
        entry = length(x.args) == 2 && x.args[2] isa Int
        return entry ? _part_of(ways(x.args[1]), x.args[2]) : _is_dotted_name(x.args[1]) ? _Way[] : _somewhere(ways(x.args[1]))
    elseif h === :. && x.args[2] isa QuoteNode && x.args[2].value isa Symbol
        return _part_of(ways(x.args[1]), x.args[2].value)
    elseif h in (:., Symbol("'"))
        return _somewhere(ways(x.args[1]))
    elseif h === :macrocall && first(x.args) === Symbol("@__dot__")
        return ways(macroexpand(s.caller, x))
    elseif h === :macrocall
        # `@view w[1:2]` is `w` in part.
        return _somewhere(all_ways(Any[Meta.isexpr(a, :ref) ? first(a.args) : a for a in x.args[3:end]]))
    elseif h === :block && any(a -> _kr_method(a) && any(n -> !haskey(t.given, n), _let_targets(a)), x.args)
        # A function that the block defines for its last line.
        return _value_ways_of(s, x, _WayText(copy(t.given), t.reading))
    elseif h in (:block, :&&, :||)
        return isempty(x.args) ? _Way[] : ways(last(x.args))
    elseif _is_function(x)
        return _held_at(_function_ways(s, x, t), _CALLED)
    elseif h in (:kw, :(=)) && length(x.args) == 2
        return ways(x.args[2])
    elseif h in (:tuple, :vect)
        open = any(a -> Meta.isexpr(a, :...), x.args)
        return reduce(vcat, Any[Meta.isexpr(a, (:kw, :(=)), 2) ? _held_at(ways(a.args[2]), a.args[1]) : Meta.isexpr(a, :parameters) ?
            ways(a) : open ? _somewhere(ways(a)) : _held_at(ways(a), i) for (i, a) in enumerate(x.args)]; init=_Way[])
    elseif h === :parameters
        keywords = Any[_given_keywords(Expr(:parameters, a)) for a in x.args]
        return reduce(vcat, Any[isnothing(k) ? _somewhere(ways(a)) : _held_at(ways(last(only(k))), first(only(k)))
            for (a, k) in zip(x.args, keywords)]; init=_Way[])
    elseif h === :kr_record
        return reduce(vcat, Any[isnothing(n) ? _somewhere(ways(v)) : _held_at(ways(v), n) for (n, v) in x.args]; init=_Way[])
    elseif h === :...
        return _somewhere(ways(x.args[1]))
    elseif h === :let
        inner = _WayText(copy(t.given), t.reading)
        for line in _let_lines(x)
            # The right side is read with the names of the lines before it, and a function sees its own name.
            _kr_method(line) && foreach(n -> inner.given[n] = _Way[], _let_targets(line))
            made = _kr_method(line) ? Any[n => _ways(s, line, inner) for n in _let_targets(line)] : Meta.isexpr(line, :(=), 2) ?
                Any[n => _ways(s, v, inner) for (n, v) in _each_given!(Pair{Symbol,Any}[], line.args...)] : Any[]
            foreach(n -> inner.given[n] = _Way[], _let_targets(line))
            foreach(((n, v),) -> inner.given[n] = v, made)
        end
        foreach(n -> inner.given[n] = _Way[], _let_locals(x))
        return _value_ways_of(s, x.args[2], inner)
    elseif h in (:comprehension, :typed_comprehension) && Meta.isexpr(last(x.args), :generator)
        return _somewhere(ways(last(x.args)))
    elseif h === :generator
        # An element of a tuple is a part of it, and one of an array is a number. The text says which of the two it is where
        # it writes the tuple or binds its name, and the build where the name is that of a quantity.
        term, _, targets, ranges = _generator_parts(x)
        inner = _WayText(copy(t.given), t.reading)
        for (target, range) in zip(targets, ranges)
            made = _somewhere(_is_dotted_name(range) ? Any[_in_a_part(w) ? w : _way_with(w; calls=unique(Any[w.calls; (:collect, nothing, nothing, 1)]))
                for w in ways(range)] : ways(range))
            foreach(n -> inner.given[n] = made, _bound_names!(Symbol[], target))
        end
        return _ways(s, term, inner)
    elseif h === :do && Meta.isexpr(first(x.args), :call)
        return ways(_do_as_call(x))
    elseif h in (:vcat, :hcat, :row, :typed_vcat, :typed_hcat)
        # A new array for arrays and numbers. A tuple that is written in it stands in it as it is.
        return _somewhere(all_ways(filter(_holds_values, x.args)))
    elseif _is_assignment(x) && startswith(String(h), ".")
        return ways(x.args[1])
    end
    # These make a number, a text or a type, and a statement has no value that a call is given. What a `return` gives is
    # read apart (`_value_ways_of`). A value of any other form can be each value in it.
    h in _WITHOUT_VALUE || _is_assignment(x) ? _Way[] : _somewhere(all_ways(x.args))
end
const _WITHOUT_VALUE = (:comparison, :string, :quote, :inert, :curly, :isdefined, :return, :break, :continue, :for, :while,
    :local, :global, :const, :meta, :line, :kr_map, :kr_call, :kr_while)
# What a call of the function that `x` writes out can return, whatever its arguments are given: `r` for `i -> r` and for
# `pick(i) = r`. An argument with a default can be that.
function _function_ways(s, x, t::_WayText)
    inner = _WayText(copy(t.given), t.reading)
    for a in _function_arguments(x)
        made = _has_default(a) ? _ways(s, last(a.args), inner) : _Way[]
        foreach(n -> inner.given[n] = made, _bound_names!(Symbol[], a))
    end
    _value_ways_of(s, last(x.args), inner)
end
# The arguments in the header of the function that `x` writes out, those behind the `;` among them, as they stand there.
function _function_arguments(x)
    header = _kr_signature_call(first(x.args))
    given = _kr_method(x) ? header.args[2:end] : Meta.isexpr(header, (:tuple, :block)) ? header.args : Any[header]
    Any[b for a in given for b in (Meta.isexpr(a, :parameters) ? a.args : (a,))]
end
_has_default(a) = Meta.isexpr(a, (:kw, :(=)), 2)
# What a call of `f` can give of what the function itself holds, where the text writes the function out or binds its name.
# Any other name is that of a function that holds nothing of the state.
function _function_gives(s, f, t::_WayText)
    _is_dotted_name(f) && !haskey(t.given, first(_name_parts(f))) && return _Way[]
    reduce(vcat, (_in_a_part(w) ? _part_of([w], _CALLED) : _somewhere([w]) for w in _ways(s, f, t)); init=_Way[])
end
function _name_ways(s, x, t::_WayText)
    root, fields = first(_name_parts(x)), _name_parts(x)[2:end]
    of_field(ways) = foldl(_part_of, fields; init=ways)
    haskey(t.given, root) && return of_field(t.given[root])
    if !isempty(t.reading)
        # A name of the state in the text of one of its methods. The text that is being lowered can have an argument of that name.
        root in _KERNEL_CONSTANTS || (isempty(fields) && _is_function_of(s.caller, root)) && return _Way[]
        return _Way[_Way(_parts_said(s, _state_parts(s, _name_parts(x))))]
    elseif root in s.fresh
        # A name that this pass added stands for what it holds.
        found, held = _Way[], get(s.before, root, ())
        _visit_arms(s, get(s.written, root, nothing)) do arm
            append!(found, of_field(_Way[_within_arms(s, _way_with(w; before=unique(Any[w.before; held...]))) for w in _ways(s, arm)]))
        end
        return found
    end
    _reads_quantity(s, x) ? _Way[_Way(x)] : _Way[]
end
# `f(a; k) do b ... end` as the call that it is, `f(b -> ..., a; k)`.
function _do_as_call(x::Expr)
    f, given... = first(x.args).args
    behind = Meta.isexpr(get(given, 1, nothing), :parameters)
    Expr(:call, f, given[1:behind]..., last(x.args), given[behind+1:end]...)
end
# The arguments of the call `x`, each with its place among those before the `;`, its keyword, or `nothing` for `args...`.
function _call_given(x)
    found, at = Pair{Any,Any}[], 0
    for a in x.args[2:end]
        if Meta.isexpr(a, (:parameters, :kw))
            keywords = _given_keywords(a)
            isnothing(keywords) ? append!(found, Any[nothing => b for b in (a.head === :kw ? Any[a] : a.args)]) : append!(found, keywords)
        elseif Meta.isexpr(a, :..., 1)
            push!(found, nothing => only(a.args))
            at = typemin(Int)
        else
            push!(found, (at < 0 ? nothing : at += 1) => a)
        end
    end
    found
end
function _call_ways(s, x, t::_WayText)
    f, given = first(x.args), _call_given(x)
    # With the calls that the build reads. A name that the text binds is no name of the module or of the state there.
    function through(update, given=given)
        bound = !(f isa Symbol) || (isempty(t.reading) ? haskey(t.given, f) : haskey(t.given, f) || f in s.formals)
        on = nothing    # the name of the state that an update is called on
        if update in (true, :held) && !isempty(given) && first(first(given)) === 1
            first_ways = _ways(s, last(first(given)), t)
            on = _is_dotted_name(last(first(given))) && length(first_ways) == 1 && _holds_anyway(only(first_ways).calls, true) ?
                only(first_ways).name : nothing
        end
        update === :held && isnothing(on) && return _Way[]
        found = _Way[]
        for (at, a) in given
            call = bound || isnothing(at) ? Any[] : Any[(f, update, on, at)]
            append!(found, (_way_with(w; part=nothing, calls=unique(Any[w.calls; call])) for w in _ways(s, a, t)))
        end
        found
    end
    f isa Symbol || return [through(false, _can_come_back(s, f, given)); _function_gives(s, f, t)]
    f in values(_DRAW_METHODS) && return _Way[]
    own = !haskey(t.given, f) && !(isempty(t.reading) && f in s.formals)
    if own && haskey(s.state.methods, f)
        # On a state that this one holds, the call runs that state's update, whatever this one calls so.
        return [_method_ways(s, x, t); through(:held)]
    elseif own && f in t.reading
        return through(false)
    elseif _is_method(s, f)
        # An update that the method is given can be one of the state's, which returns a quantity that it was not given.
        given_one = f in s.formals && isempty(t.reading) ? _Way[_way_with(_Way(:__self__); part=nothing, calls=Any[(f, true, nothing, :__self__)])] : _Way[]
        return [through(true); given_one; _function_gives(s, f, t)]
    end
    own || return [through(false); _function_gives(s, f, t)]
    back, entries = _can_come_back(s, f, given), _Way[]
    if _julia_name(s, f) in _OF_ENTRIES
        # The text says it of a name that it binds, and the build of a quantity.
        append!(back, filter(a -> _name_holds_values(s, last(a), t) && !any(b -> b === a, back), given))
        entries = through(nothing, filter(a -> _is_dotted_name(last(a)) && !any(b -> b === a, back), given))
    end
    # A name of Base can be that of a function in `bindings`, where the build looks first.
    [through(false, back); entries; Base.isidentifier(f) ? through(:bound, filter(a -> !any(b -> b === a, back), given)) : _Way[]]
end
# What the call `x` of a method of the state can return, by the text of the method.
function _method_ways(s, x, t::_WayText)
    f = first(x.args)
    text = s.state.methods[f]
    given = Dict{Symbol,Vector{_Way}}()
    for (at, a) in _call_given(x)
        n = at isa Int ? get(text.positional, at, nothing) : at in text.keywords ? at : nothing
        # With `args...` it is not known which argument is which.
        isnothing(at) && return _somewhere([_Way(:__self__); reduce(vcat, Any[_ways(s, last(v), t) for v in _call_given(x)])])
        # No call of this method, but one of a state that this one holds.
        isnothing(n) && return _Way[]
        given[n] = _ways(s, a, t)
    end
    f in t.reading && return _somewhere(reduce(vcat, values(given); init=_Way[]))
    inner = _WayText(given, [t.reading; f])
    for n in Symbol[text.positional; text.keywords]
        haskey(given, n) || (given[n] = haskey(text.defaults, n) ? _ways(s, text.defaults[n], inner) : _Way[])
    end
    _value_ways_of(s, _method_body(s, f, text), inner)
end
# What the text `body` gives back: the values of its `return`s and of its last line. A name that it assigns can be
# everything that it assigns to it.
function _value_ways_of(s, body, t::_WayText)
    assigned = _assigned_values!(Pair{Symbol,Any}[], body)
    for n in unique(first.(assigned))
        # A name that the text gives to a function of its own is no quantity.
        had = haskey(t.given, n) ? t.given[n] : any(((m, v),) -> m === n && _kr_method(v), assigned) ? _Way[] : _name_ways(s, n, t)
        t.given[n] = _Way[]
        _gather!(t.given[n], had)
    end
    # The last time around finds no value that is new to a name, and has read every line with all that the names can be.
    while count(((n, v),) -> _gather!(t.given[n], _ways(s, v, t)), assigned) > 0
    end
    _settled(reduce(vcat, Any[_ways(s, v, t) for r in _collect_returns!(Vector{Any}[], body) for v in r]; init=_ways(s, body, t)))
end
# The names that `x` assigns, each with its value (`_each_given!`), and those of the functions that it defines.
function _assigned_values!(found, x)
    x isa Expr && x.head ∉ (:->, :quote, :inert, :let, :generator) || return found
    if _kr_method(x)
        foreach(n -> push!(found, n => x), _let_targets(x))
    elseif x.head === :(=) && length(x.args) == 2
        value = x.args[2]
        while Meta.isexpr(value, :(=), 2)
            value = last(value.args)
        end
        _each_given!(found, x.args[1], value)
    elseif x.head === :tuple
        foreach(a -> _assigned_values!(found, Meta.isexpr(a, :(=), 2) ? last(a.args) : a), x.args)
        return found
    end
    foreach(a -> _assigned_values!(found, a), x.args)
    found
end
# The names that `lhs = value` gives a value, each with a text for its own: `a => value[1]` for `(a, b) = value`, and
# `p => (; w=value)` for `p.w = value`, which puts the value into `p`.
function _each_given!(found, lhs, value)
    if lhs isa Symbol
        lhs === :_ || push!(found, lhs => value)
    elseif Meta.isexpr(lhs, :tuple) && length(lhs.args) == 1 && Meta.isexpr(only(lhs.args), :parameters)
        foreach(n -> n isa Symbol && push!(found, n => Expr(:., value, QuoteNode(n))), only(lhs.args).args)
    elseif Meta.isexpr(lhs, :tuple)
        for (i, n) in enumerate(lhs.args)
            Meta.isexpr(n, :...) ? _each_given!(found, only(n.args), Expr(:tuple, Expr(:..., value))) :
                _each_given!(found, n, Expr(:ref, value, i))
        end
    elseif Meta.isexpr(lhs, :., 2) && lhs.args[2] isa QuoteNode
        _each_given!(found, lhs.args[1], Expr(:tuple, Expr(:parameters, Expr(:kw, lhs.args[2].value, value))))
    elseif lhs isa Expr && !isempty(lhs.args)
        _each_given!(found, lhs.args[1], Expr(:tuple, Expr(:..., value)))        # an entry, as in `rows[i] = value`
    end
    found
end
# What an update's value can be or hold of what the update is given, as its text says it: `names` are arguments, and
# `:__self__` where it can be a quantity of its state. The i-th of them counts if the i-th entry of `table` holds
# (`_way_table`). `calls` are the calls of the text that decide it and that the build looks up, each as in `_Way`: a function
# can be given in `bindings`, an update can be defined after the text that calls it, and what it is called on can be a state.
struct _Gives
    caller::Module
    names::Vector{Symbol}
    table::Vector{Vector{Vector{Int}}}
    calls::Vector{Any}
    place::Any    # a function for the place of the text, where the block around it binds one of the functions (`_kr_gives`)
end
_Gives(caller::Module, names, table, calls) = _Gives(caller, names, table, calls, nothing)
_gives_all(names) = _Gives(@__MODULE__, collect(Symbol, names), [[Int[]] for _ in names], Any[])
# This is what a text that calls the update is told of it (`_kernel_hands_on`).
function _returned_arguments(caller, name, positional, keywords, body, defaults; methods, pure, state, free::Bool)
    s, t = _SyntaxScope(caller, [positional; keywords]; methods, pure, state), _WayText()
    foreach(n -> t.given[n] = [_Way(n)], s.formals)
    for (n, value) in defaults
        t.given[n] = [_Way(n); _ways(s, value, t)]
    end
    ways = _value_ways_of(s, _method_body(s, name, _MethodText(positional, keywords, Dict{Symbol,Any}(), body, false)), t)
    names, roots = Symbol[], Vector{Any}[]
    for w in ways
        root = w.name === :__self__ ? :__self__ : first(_name_parts(w.name))
        root in s.formals || (free ? continue : (root = :__self__))
        root in names || (push!(names, root); push!(roots, Any[]))
        push!(roots[findfirst(==(root), names)], w.calls)
    end
    table, calls = _way_table(roots, call -> _known_in_text(s, call))
    _Gives(caller, names, table, calls)
end
# What the text of an update says of a call in it, or `nothing` where the build looks the name up. A name that the update
# is given can be any function. An arm can be the one that the build takes. Whether a name holds a tuple is not known there.
_known_in_text(s, arm::Pair) = true
_known_in_text(s, (f, update, on, at)::Tuple) = isnothing(update) ? false : f in s.formals ? true : nothing
# The names that `x` gives to a call whose value can be one of them, for the parts of `x` that are no name.
function _lent(s, x)
    found = _Way[]
    _visit_others(y -> append!(found, (_within_arms(s, w) for w in _ways(s, y))), s, x)
    found
end
# `.+` and the others of a broadcast, whose result is a value of its own.
_is_dotted_operator(f) = f isa Symbol && ncodeunits(String(f)) > 1 && startswith(String(f), ".")

# The name that is asked about, by its parts, as `_outer_parts` gives them.
struct _AskedName
    name::Vector{Symbol}
    reading::Vector{Symbol}          # the methods whose text is being read
    record::Bool                     # read as a record, which a call hands on as itself (`_touched`)
    others::Vector{Vector{Symbol}}   # the other names that the steps write or hand to an update: one of them can stand
                                     # for the same value, which the build knows (`_kernel_beside`)
    result::Bool                     # what a call returns that can be the name's value (`_ways`)
    on_held::Bool      # a call that can run the method of a held state counts, whatever this state's own of the name does
end
_AskedName(name, reading, record, others, result=false) = _AskedName(name, reading, record, others, result, false)
# The text that is being read: what each of its arguments was given, in the names of the method that is being lowered.
struct _Reading
    given::Dict{Symbol,Any}
    called::Bool       # the text of a method that is called, and not of the one that is being lowered
    layered::Bool
end
# An argument of the method that is being lowered goes by a name that no field has: a field of the state can have the
# name of the argument, and the texts that the method calls know the field by it.
_argument_part(n::Symbol) = Symbol("argument ", n)
_is_own_argument(s, part::Symbol) = any(n -> _argument_part(n) === part, s.arguments)
_own_reading(s) = _Reading(Dict{Symbol,Any}(n => Symbol[_argument_part(n)] for n in s.formals), false, :next in s.methods)
_name_parts(x) = x isa Symbol ? Symbol[x] : push!(_name_parts(first(x.args)), x.args[2].value)
# The parts of the dotted name `x` of the text that is being read, in the names of the method that is being lowered,
# and whether it names an argument that a call gave. An argument is what the call gave it: the parts of a name,
# `nothing` for a value of its own, or `:unread`. `__self__.w` is `w`, and a name that an equation gives the value of
# another one is that other one.
function _outer_parts(s, x, r::_Reading)
    parts, argument = _name_parts(x), false
    if haskey(r.given, first(parts))
        actual, argument = r.given[first(parts)], r.called
        actual isa Vector{Symbol} || return actual, argument
        parts = Symbol[actual; parts[2:end]]
    end
    _state_parts(s, parts), argument
end
function _state_parts(s, parts::Vector{Symbol})
    followed = Set{Symbol}()
    while !isempty(parts)
        root = first(parts)
        root === :__self__ && (popfirst!(parts); continue)
        shared = get(s.state.shared, root, nothing)
        shared isa Vector{Symbol} && root ∉ followed || break
        push!(followed, root)
        parts = Symbol[shared; parts[2:end]]
    end
    parts
end
# The parts of a name of the state or of an argument, as a name in the text of the method that is being lowered.
function _parts_said(s, parts)
    isempty(parts) && return :__self__
    argument = findfirst(n -> _argument_part(n) === first(parts), s.arguments)
    root = !isnothing(argument) ? s.arguments[argument] :
        first(parts) in s.formals ? Expr(:., :__self__, QuoteNode(first(parts))) : first(parts)
    foldl((x, field) -> Expr(:., x, QuoteNode(field)), parts[2:end]; init=root)
end

# What one thing done to the dotted name `target` does to the name asked about: an assignment (`:anew`), a write in
# place (`:written`), or a draw from it (`:drawn`).
function _touched(s, q::_AskedName, target, kind::Symbol, r::_Reading)
    parts, argument = _outer_parts(s, target, r)
    isnothing(parts) && return _NOTHING_DONE
    parts === :unread && return _UNREAD
    # What a method does to its own argument, by an assignment or by a write into it, reaches the caller where the
    # call gave a record, which is handed on as itself: there the build writes what the call gave. A number or an
    # array is the method's own copy, and nothing of it reaches the caller. The pass cannot tell which the name is,
    # so every name is read both ways (`_beside`).
    own = argument && target isa Symbol && kind in (:anew, :written)
    own && !q.record && return _NOTHING_DONE
    p = q.name
    _apart!(q, parts) && return _NOTHING_DONE
    below, above = length(p) > length(parts), length(p) < length(parts)
    # The fields of that record get another value where the method assigns its argument.
    own && !(kind === :anew && below) && (kind = :written)
    if kind === :anew
        # `m.w = ...` writes into `m`, and assigns `m.w` and `m.w.x` anew.
        _done(above ? _WRITTEN : _ANEW)
    elseif kind === :drawn
        # A draw advances the stream, which is itself after it, and assigns its fields anew.
        _done(below ? _ANEW : _WRITTEN)
    else
        # A write into `q` is one into what holds `q`. What it does to a part of `q` depends on what the part is: a
        # number is assigned anew, an array is written. The build knows which.
        below ? _UNREAD : _done(_WRITTEN)
    end
end
# Whether `parts` name neither the name asked about, nor a part of it, nor what holds it. Such a name is kept for the build.
function _apart!(q::_AskedName, parts::Vector{Symbol})
    n = min(length(q.name), length(parts))
    q.name[1:n] == parts[1:n] && return false
    parts in q.others || push!(q.others, parts)
    true
end
# The same for the left side of an assignment, which can index into the name, name several, and hold steps.
function _assigned(s, q::_AskedName, lhs, kind::Symbol, r::_Reading)
    if Meta.isexpr(lhs, :tuple)
        targets = length(lhs.args) == 1 && Meta.isexpr(only(lhs.args), :parameters) ? only(lhs.args).args : lhs.args
        return foldl((d, t) -> _then(d, _assigned(s, q, t, kind, r)), targets; init=_NOTHING_DONE)
    end
    lhs === :_ && return _NOTHING_DONE
    done = _NOTHING_DONE
    while true
        if Meta.isexpr(lhs, :ref) && !isempty(lhs.args)
            done = foldl((d, i) -> _then(d, _does(s, q, i, r)), lhs.args[2:end]; init=done)
            lhs, kind = first(lhs.args), :written
        elseif Meta.isexpr(lhs, :., 2) && lhs.args[2] isa QuoteNode && !_is_dotted_name(lhs)
            lhs, kind = first(lhs.args), :written       # the field of an entry, `rows[i].moment`
        else
            break
        end
    end
    _is_dotted_name(lhs) ? _then(done, _touched(s, q, lhs, kind, r)) : _then(done, _UNREAD)
end
# What the assignment `x` itself does, apart from the steps in its value: `=` and `w += y` assign the name, and
# `w .= y` and `w .+= y` write into it. `a = b = y` assigns both.
function _assigns(s, q::_AskedName, x, r::_Reading)
    inner = Meta.isexpr(x.args[2], :(=), 2) ? _assigns(s, q, x.args[2], r) : _NOTHING_DONE
    _then(inner, _assigned(s, q, x.args[1], startswith(String(x.head), ".") ? :written : :anew, r))
end
_is_assigning(x) = x isa Expr && length(x.args) == 2 && (x.head in (:(=), :.=) || haskey(_kr_updates, x.head))
# What a call gives an argument for which `a` stands: the parts of a name, `:unread` where names stand in a tuple, or
# `nothing` for a value that is computed, which is one of its own.
_given_part(s, a, r::_Reading) = _is_dotted_name(a) ? first(_outer_parts(s, a, r)) : Meta.isexpr(a, :tuple) ? :unread : nothing
# The keywords in the argument `a` of a call, each with what is given: `k=v` as it stands, and after the `;` also `k`
# for `k=k` and `r.k` for `k=r.k`. `nothing` where they cannot be read, as in `kw...`.
function _given_keywords(a)
    found = Pair{Symbol,Any}[]
    for kw in (Meta.isexpr(a, :parameters) ? a.args : Meta.isexpr(a, :kw) ? Any[a] : ())
        push!(found, kw isa Symbol ? kw => kw : Meta.isexpr(kw, :., 2) && kw.args[2] isa QuoteNode ? kw.args[2].value => kw :
            Meta.isexpr(kw, :kw, 2) ? kw.args[1] => kw.args[2] : return nothing)
    end
    found
end
# What the arguments of the call `x` of the method with the text `text` are given, for `_Reading`: the name that
# stands there, in the names of the method that is being lowered.
function _given_parts(s, x, text::_MethodText, r::_Reading)
    given = Dict{Symbol,Any}()
    positional = Any[a for a in x.args[2:end] if !Meta.isexpr(a, (:kw, :parameters))]
    length(positional) <= length(text.positional) && !any(a -> Meta.isexpr(a, :...), positional) || return nothing
    for (n, a) in zip(text.positional, positional)
        given[n] = _given_part(s, a, r)
    end
    for a in x.args[2:end]
        keywords = _given_keywords(a)
        isnothing(keywords) && return nothing
        for (k, v) in keywords
            k in text.keywords || return nothing
            given[k] = _given_part(s, v, r)
        end
    end
    # An argument left out is its default. Where that is a name, as in `noisy(; r=rng) = randn(r)`, it is that value.
    for n in Symbol[text.positional; text.keywords]
        haskey(given, n) && continue
        d = get(text.defaults, n, nothing)
        given[n] = _is_dotted_name(d) ? first(_outer_parts(s, d, _Reading(given, true, false))) : nothing
    end
    given
end
# The text of the method `f` with its last expression as the value it returns, as the pass reads it when it lowers the
# method: a call that is a value is no statement.
_method_body(s, f, text::_MethodText) = _block(_implicit_return(s, _statements(text.body), endswith(String(f), "!")))
# What the call `x` itself does, apart from its arguments.
function _called(s, q::_AskedName, x, r::_Reading, statement::Bool)
    f, formals = first(x.args), keys(r.given)
    if f in _COPIES && length(x.args) == 3
        return _assigned(s, q, x.args[2], :written, r)
    elseif f in values(_DRAW_METHODS) || (f in _DRAW_FUNCTIONS && length(x.args) >= 2 &&
            !Meta.isexpr(x.args[2], :parameters) && _is_generator_name(s, x.args[2], formals))
        return _is_dotted_name(x.args[2]) ? _touched(s, q, x.args[2], :drawn, r) : _UNREAD
    end
    f isa Symbol || return _NOTHING_DONE
    f === :next && r.layered && return _UNREAD
    is_update = _is_method(s, f, formals) || (statement && _is_statement_call(s, x, formals))
    if f in formals && is_update
        # An update that the call was given: a method of the state, which can write each of the state's fields, or one
        # from outside, which knows what it is given here. Which one the caller of this method gives is not known.
        actual = r.given[f]
        r.called && actual isa Vector{Symbol} && length(actual) == 1 && !_is_own_argument(s, only(actual)) || return _UNREAD
        f = only(actual)
        haskey(s.state.methods, f) || return _handed_over(s, q, x, r)
    elseif f in formals
        return _NOTHING_DONE
    end
    if haskey(s.state.methods, f)
        f in q.reading && return _UNREAD
        text = s.state.methods[f]
        given = _given_parts(s, x, text, r)
        # A call that this method cannot take is one of a state that this one holds.
        isnothing(given) && return _handed_over(s, q, x, r)
        inner = _Reading(given, true, text.layered)
        push!(q.reading, f)
        done = _NOTHING_DONE
        # The default of an argument that the call leaves out is computed first.
        for n in Symbol[text.positional; text.keywords]
            haskey(text.defaults, n) && !_gives(x, n, text) && (done = _then(done, _does(s, q, text.defaults[n], inner)))
        end
        done = _then(done, _does(s, q, _method_body(s, f, text), inner, true))
        pop!(q.reading)
        # On a state that this one holds the call runs that state's update, whatever this one calls so.
        on = isempty(text.positional) || (q.result && f in s.pure && !(q.on_held && _can_run_held(s, x, formals))) ? nothing :
            given[first(text.positional)]
        return _Done(done.falls | done.leaves, 0x00, done.unread, done.as_own | (on isa Vector{Symbol} && !_apart!(q, on)))
    end
    is_update ? _handed_over(s, q, x, r) : _NOTHING_DONE
end
# What the call `x` does of an update whose text the state does not have: one from outside, or one of a state that it
# holds. The update knows a name of this state only by what it is given. A record it can write into, on some path; a
# number or an array is its own copy. A method of this state that it is given can write each of the state's fields.
function _handed_over(s, q::_AskedName, x, r::_Reading)
    done = _NOTHING_DONE
    function hand!(a)
        if Meta.isexpr(a, :tuple)
            foreach(b -> hand!(Meta.isexpr(b, (:(=), :...)) ? last(b.args) : b), filter(b -> !Meta.isexpr(b, :parameters), a.args))
            for b in a.args, (_, v) in something(_given_keywords(b), ())
                hand!(v)
            end
        elseif Meta.isexpr(a, :...)
            done = _then(done, _UNREAD)
        elseif _is_dotted_name(a)
            parts = first(_outer_parts(s, a, r))
            isnothing(parts) && return
            parts === :unread && return done = _then(done, _UNREAD)
            length(parts) == 1 && haskey(s.state.methods, only(parts)) && return done = _then(done, _UNREAD)
            # An argument of that text can have the name of a function, as `last`.
            !haskey(r.given, a) && _is_function_name(s, a) && return
            _apart!(q, parts) && return
            # What holds the name: whether the update writes into the value or assigns the field anew, its text says.
            length(q.name) > length(parts) && return done = _then(done, _UNREAD)
            q.record && (done = _then(done, _done(_UNTOUCHED | _WRITTEN)))
        end
        nothing
    end
    for a in x.args[2:end]
        keywords = _given_keywords(a)
        isnothing(keywords) && return _UNREAD
        Meta.isexpr(a, (:parameters, :kw)) ? foreach(k -> hand!(last(k)), keywords) : hand!(a)
    end
    done
end
# Whether the call `x` gives the argument `n` of the method with the text `text`, so that its default is not computed.
function _gives(x, n, text::_MethodText)
    at = findfirst(==(n), text.positional)
    isnothing(at) || return count(a -> !Meta.isexpr(a, (:kw, :parameters)), x.args[2:end]) >= at
    any(a -> any(k -> first(k) === n, something(_given_keywords(a), ())), x.args[2:end])
end
# What the text `x` does to the name asked about. `statement` says that `x` stands as a statement, where a call is
# an update by more names than inside an expression (`_is_statement_call`).
function _does(s, q::_AskedName, x, r::_Reading, statement::Bool=false)
    x isa Expr || return _NOTHING_DONE
    h = x.head
    h in (:->, :generator, :quote, :inert) && return _NOTHING_DONE
    does(y, st=false) = _does(s, q, y, r, st)
    seq(ys, st=false) = foldl((d, y) -> _then(d, does(y, st)), ys; init=_NOTHING_DONE)
    if h === :block
        return seq(x.args, true)
    elseif h in (:if, :elseif)
        arms = _Done[does(a, true) for a in x.args[2:end]]
        length(arms) == 1 && push!(arms, _NOTHING_DONE)
        return _then(does(x.args[1]), foldl(_or, arms))
    elseif h in (:&&, :||)
        return _then(does(x.args[1]), _or(_NOTHING_DONE, seq(x.args[2:end])))
    elseif h === :while
        test, body = does(x.args[1]), does(x.args[2], true)
        return _then(test, _rounds(_then(body, test)))
    elseif h === :for
        return _then(does(x.args[1]), _rounds(does(x.args[2], true)))
    elseif h === :return
        done = seq(x.args)
        return _Done(0x00, done.falls | done.leaves, done.unread, done.as_own)
    elseif h in (:break, :continue)
        return _Done(0x00, _UNTOUCHED, false, false)
    elseif h === :macrocall && x.args[1] === Symbol("@__dot__")
        return does(_statement_form(s, x), statement)       # `@. w = w / 2` is `w .= w ./ 2`
    elseif _is_assigning(x)
        # The value is computed first. `a = b = y` holds another assignment there.
        value = x.args[2]
        while Meta.isexpr(value, :(=), 2)
            value = value.args[2]
        end
        return _then(does(value), _assigns(s, q, x, r))
    elseif h === :call
        return _then(seq(x.args[_in_order(x.args, 2:length(x.args))]), _called(s, q, x, r, statement))
    elseif h === :kw && length(x.args) == 2
        return does(x.args[2])
    elseif h === :tuple
        # `(m=2.0, c=1.0)` names two fields, and assigns nothing.
        return seq(Any[Meta.isexpr(a, :(=), 2) ? last(a.args) : a for a in x.args[_in_order(x.args)]])
    elseif h === :let
        # A name that a `let` binds is its own, whatever the state calls so.
        done, inner = _NOTHING_DONE, _Reading(copy(r.given), r.called, r.layered)
        for line in _let_lines(x)
            Meta.isexpr(line, :(=), 2) && (done = _then(done, _does(s, q, last(line.args), inner)))
            # The right side is read with the names of the lines before it.
            given = Meta.isexpr(line, :(=), 2) && first(line.args) isa Symbol ? _given_part(s, last(line.args), inner) : nothing
            foreach(n -> inner.given[n] = nothing, _let_targets(line))
            isnothing(given) || (inner.given[first(line.args)] = given)
        end
        foreach(n -> inner.given[n] = nothing, _let_locals(x))
        return _then(done, _does(s, q, x.args[2], inner, true))
    end
    seq(x.args)
end

# What the refusal of the name `a` before a later step advises, here and where a method is built (`_kernel_beside`).
_say_which(a) = "say which of the two the call takes: give the value a name in a statement before the call, as in " *
    "`before = $a`, or write the step in a statement before the call"
# What the pass makes of the name `a`, which Julia reads before the arguments `later` of `x`:
#   :itself   they write into its value and do not assign it anew: no hold
#   :before   every path through them assigns it anew, and none writes into the old value: the value from before
#   :maybe    some paths assign it anew and the others leave it alone
#   :tip      they do nothing to it that the pass can read: as the pass held a name before it read the steps
# `plain` is what that is where the name is a number or an array, and `what` where it is a record, which a method also
# writes through its argument. `given` says that a record is written and also assigned anew where a number or an array
# is only assigned anew: `what` is then the same as `plain`, and the name goes to the build, which knows which it is.
# `asks` says that the build is asked in any case: a step cannot be read for the name, or does something to another
# name, which can stand for the same value.
function _beside(s, a, later, x)
    r, others = _own_reading(s), Vector{Symbol}[]
    name = first(_outer_parts(s, a, r))
    function read(record)
        q = _AskedName(name, Symbol[], record, others)
        done = foldl((d, b) -> _then(d, _does(s, q, b, r)), later; init=_NOTHING_DONE)
        all = done.falls | done.leaves
        what = all & _WRITTEN_THEN_ANEW != 0x00 || (all & _ANEW != 0x00 && all & _WRITTEN != 0x00) ? :both :
            all & _WRITTEN != 0x00 ? :itself : all == _ANEW ? :before : all & _ANEW != 0x00 ? :maybe : :tip
        what, done.unread | done.as_own
    end
    (plain, asks_plain), (what, asks) = read(false), read(true)
    if plain === :both
        _refuse("`$a` before a later step of `$(_text_said(x))` that writes into it and also assigns it anew", _say_which(a))
    end
    given = what === :both
    (; what=given ? plain : what, plain, given, asks=asks_plain | asks | !isempty(others))
end
# The name `a` as the call is given it. `tip` says whether the pass held it before it read the steps, and `keep`
# whether it did so at a place that keeps a name (`_hold_name!`). `writes` says that the place can write into the
# value, as an update can into its argument.
function _name_beside!(s, out, a, later, x, tip::Bool, keep::Bool, writes::Bool=false)
    a in s.fresh && return _held_beside!(s, a, later, x)
    found = _beside(s, a, later, x)
    held = if found.what === :itself
        # Where only a method's own argument is written, that is the name's value for a record alone. A number or an
        # array is held, as before any other step: a later one can change what an equation computes it from.
        found.plain === :itself || !tip ? a : _hold_name!(s, out, a, later)
    elseif found.what === :before || found.what === :maybe
        # Where some paths leave the name alone, what the place writes into a record is the caller's on these. The build
        # can take one of them alone, and then nothing asks (`_kernel_beside`).
        found.what === :maybe && writes ? _hold_name!(s, out, a, later) : _hold!(s, out, a, later)
    else
        tip ? (keep ? _hold_name!(s, out, a, later) : _hold!(s, out, a, later)) : a
    end
    # The copy is right for a number and for an array, which a call takes as plain values. For a record it is not
    # where the record is also written: by a method that was given it, or by the update that takes it here, whose
    # write is the caller's on the paths that leave the name alone. The build refuses the record.
    _note_beside!(s, a, found, held === a ? :no : held in s.kept ? :name : :copy, found.given || (found.what === :maybe && writes))
    held
end
# A name that this pass added holds a value of its own, which no step reaches. Julia hands on `w` itself where the name
# holds `w` before an inner step, as in `f((w, look!()), poke!())`, or a choice with a step in one arm, as
# `flag ? w : renewed!()`, and no statement of the pass gives the call both.
function _held_beside!(s, a::Symbol, later, x)
    v = get(s.written, a, nothing)
    choice = Meta.isexpr(v, (:if, :elseif), 3)
    instead = choice ? "write the choice as an `if` around the statement, or write the step in a statement before it" :
        "write the steps before that one in statements before the line"
    _visit_arms(s, v) do arm
        _visit_names(s, arm) do name
            for w in (name in s.fresh ? _name_ways(s, name, _WayText()) : _reads_quantity(s, name) ? _Way[_Way(name)] : _Way[])
                all(c -> c isa Pair, w.calls) || continue
                before = Any[w.before; get(s.before, a, ())...]
                # The steps that the name was held before have been asked about it there.
                isempty(before) || _reaches(s, w.name, later) || continue
                _copy_beside!(s, w.name, v, Any[before; later], x, instead)
            end
        end
        _converted_beside!(s, arm, later, x)
        foreach(w -> _note_lent!(s, w, a, v), _reached(s, _lent(s, arm), later, true))
    end
    a
end
# The calls `oftype(w, v)` in the value `v`, which the pass holds in a copy. Where `v` has the type of `w`, Julia hands on
# `v` itself, and otherwise a new value. The pass cannot tell which.
_converted_beside!(s, v, later, x) = _visit_others(s, v) do c
    Meta.isexpr(c, :call, 3) && _is_sharing(s, c.args[1], (:oftype,)) || return
    for n in _handed_on(s, last(c.args))
        _copy_beside!(s, n, c, later, x, "write `$(_text_said(c))` and the step in two statements, in the order that you mean")
    end
end
# The name `n`, which the value `v` can hand on, where the pass holds `v` in a copy: a later step must not write into it.
function _copy_beside!(s, n, v, later, x, instead::String)
    _reads_quantity(s, n) || return nothing
    found = _beside(s, n, later, x)
    found.plain === :itself && _refuse("`$(_text_said(_with_texts(s.written, v)))` before a later step of `$(_text_said(x))` that writes into `$n`", instead)
    _note_beside!(s, n, found, :copy, found.given || found.what === :itself)
end
_note_beside!(s, a, found, held::Symbol, assigned::Bool) = (found.asks || assigned) &&
    push!(s.beside, (; name=a, held, assigned, result=nothing, call="", calls=Any[], within=copy(s.within)))
# The build is asked what `result` holds, the value of `call`: a number is a value of its own, and anything else can be
# what the name of the way stands for (`_kernel_beside`).
_note_lent!(s, w::_Way, result::Symbol, call) = push!(s.beside, (; w.name, held=:result, assigned=false, result,
    call=_text_said(_with_texts(s.written, call)), w.calls, within=copy(s.within)))
# What the operand `a` reads is read when the statement runs, after a call among `later` that can run the method of a held
# state (`_can_run_held`). The build is asked whether that method changes it.
function _note_late!(s, a, later)
    any(b -> _holds_held_call(s, b), later) || return nothing
    note!(n) = push!(s.beside, (; name=n, held=:late, assigned=false, result=nothing, call="", calls=Any[],
        within=copy(s.within)))
    names(x) = foreach(n -> first(_name_parts(n)) in s.fresh || !_reads_quantity(s, n) || note!(n), _paths_read!(Any[], s, x))
    function visit(x)
        x = _strip_block(x)
        Meta.isexpr(x, (:if, :elseif), 3) || return names(x)
        names(x.args[1])
        _arm_by_arm(s, Ref(Any[]))(x.args[1], () -> visit(x.args[2]), () -> visit(x.args[3]))
        nothing
    end
    visit(_value_of(a))
end
# The value `v` of an argument or a field, which `result` holds from before such a call.
_note_saved!(s, result::Symbol, v, later) = any(b -> _holds_held_call(s, b), later) &&
    foreach(w -> _note_lent!(s, w, result, v), _reached(s, _ways(s, v), later, true))
# What the build is asked where such a call is moved out of a loop, a function or a chained comparison: Julia can run it
# more than once, or not at all, so its method must not change anything.
_note_moved!(s) = push!(s.beside, (; name=:__self__, held=:moved, assigned=false, result=nothing, call="", calls=Any[],
    within=copy(s.within)))
# The names that `x` reads, each with the fields that follow it. A name that `x` itself binds can be among them. A call of
# a method in `x` stands in front of the line, and so do its arguments.
function _paths_read!(found, s, x)
    _is_dotted_name(x) && return x in found ? found : push!(found, x)
    x isa Expr && !_is_method_call(s, x) || return found
    parts = x.head in (:kw, :(=)) ? x.args[2:end] : x.head === :call && _is_dotted_name(first(x.args)) ? x.args[2:end] : x.args
    foreach(a -> _paths_read!(found, s, a), parts)
    found
end
# Those of `ways` into whose value one of the steps `later` can write, as far as the pass can say.
# `on_held` counts the calls that can run the method of a held state too: no statement changes for them, and the build is
# only asked (`_can_run_held`).
_reached(s, ways, later, on_held=false) = _Way[w for w in ways if _reaches(s, w.name, later, on_held) &&
    (isempty(w.before) || _reaches(s, w.name, Any[w.before; later], on_held))]
function _reaches(s, n, later, on_held=false)
    n === :__self__ || _reads_quantity(s, n) || return false
    r, others = _own_reading(s), Vector{Symbol}[]
    name = first(_outer_parts(s, n, r))
    any((false, true)) do record
        q = _AskedName(name, Symbol[], record, others, true, on_held)
        done = foldl((d, b) -> _then(d, _does(s, q, b, r)), later; init=_NOTHING_DONE)
        _writes_into(done) || done.unread || done.as_own || !isempty(others)
    end
end
_writes_into(done::_Done) = (done.falls | done.leaves) & (_WRITTEN | _WRITTEN_THEN_ANEW) != 0x00
# A call of one of these functions has its place in the order from what Julia's function does: a view and an argument that is
# chosen are taken after the later steps. `bindings` and the block around the text can give such a name another function. The
# build is asked about each name that the call hands on and that a later step can write into, and only where the name has
# another function there (`_named_anew`).
const _PLACED = (_SHARING..., _SHARING_EACH..., :oftype)
function _note_placed!(s, v, later)
    v isa Expr || return nothing
    visit(y) = _note_placed!(s, y, later)
    if Meta.isexpr(v, (:if, :elseif), 3)
        visit(v.args[1])
        _arm_by_arm(s, Ref(Any[]))(v.args[1], () -> visit(v.args[2]), () -> visit(v.args[3]))
        return nothing
    end
    f = v.head === :call ? first(v.args) : nothing
    if f isa Symbol && _julia_name(s, f) in _PLACED
        parts = _julia_name(s, f) === :oftype ? Any[last(a) for a in _call_given(v)] : Any[v]
        for part in parts, n in _handed_on(s, part)
            n in s.fresh || isempty(_reached(s, [_Way(n)], later)) || _ask_named!(s, n, f, :anew)
        end
    end
    foreach(visit, v.args)
end
_ask_named!(s, name, f::Symbol, asked::Symbol) = push!(s.beside, (; name, held=:placed, assigned=false, result=nothing,
    call=String(f), calls=Any[(f, asked, nothing, nothing)], within=copy(s.within)))
# `v` with a name in the place of each part that can be the value of one of its names itself (`_lent`), where a later
# step can write into that value. The name holds what the part gives before the steps.
function _hold_lent!(s, out, v, later, x)
    _note_placed!(s, v, later)
    at = Ref(out)
    function held(y)
        # A name that stands for a condition or for an index is not handed on.
        _is_dotted_name(y) && return y
        # What this pass holds has a value of its own, so `copy(keep(m))` is held without the copy.
        if Meta.isexpr(y, :call, 2) && _julia_name(s, y.args[1]) in (:copy, :deepcopy)
            value = y.args[2]
            isempty(_reached(s, _ways(s, value), later)) && return y
            y.args[1] isa Symbol && _ask_named!(s, :__self__, y.args[1], :left_out)
            value in s.fresh || return _hold!(s, at[], value, later, y)
            s.written[value] = Expr(:call, y.args[1], s.written[value])
            return value
        end
        ways = _reached(s, _ways(s, y), later)
        isempty(ways) && return y
        result = _hold!(s, at[], y, later)
        result isa Symbol && foreach(w -> _note_lent!(s, w, result, y), ways)
        result
    end
    _each_handed(identity, held, s, v, _arm_by_arm(s, at))
end
_value_of(a) = Meta.isexpr(a, (:kw, :(=)), 2) ? _value_of(last(a.args)) : Meta.isexpr(a, :..., 1) ? _value_of(only(a.args)) : a
_on_value(f, a) = Meta.isexpr(a, (:kw, :(=)), 2) ? Expr(a.head, first(a.args), _on_value(f, last(a.args))) :
    Meta.isexpr(a, :..., 1) ? Expr(:..., _on_value(f, only(a.args))) : f(a)
_is_names(a) = Meta.isexpr(a, :tuple) && !isempty(a.args) && all(_is_dotted_name, a.args)
# The value `v`, which is no name, before the later steps `later`. Where it hands on a name whose value they write into,
# as `flag ? w : v` and `(w, 2.0)` do, what comes back is to be computed after the steps: that name is left in it, and
# what they can change is held. Otherwise `nothing` comes back: `v` is computed before the steps.
function _value_beside!(s, out, v, later, x, tip::Bool, keep::Bool=false, writes::Bool=false)
    _visit_names(n -> n in s.fresh && _held_beside!(s, n, later, x), s, v)
    _converted_beside!(s, v, later, x)
    found = Any[]
    _visit_names(s, v) do n
        n in s.fresh || !_reads_quantity(s, n) || push!(found, (n, _beside(s, n, later, x), copy(s.within)))
    end
    isempty(found) && return nothing
    if any(f -> f[2].what === :itself, found)
        at = Ref(out)
        return _each_handed(n -> _name_beside!(s, at[], n, later, x, tip, keep, writes),
            y -> tip ? _hold!(s, at[], y, later) : y, s, v, _arm_by_arm(s, at))
    end
    for (n, f, within) in found
        append!(s.within, within)
        _note_beside!(s, n, f, tip || f.given ? :copy : :no, f.given)
        resize!(s.within, length(s.within) - length(within))
    end
    nothing
end
# The operand `a` of `x`, which Julia has read before the operands `later`.
function _operand_beside!(s, out, a, later, x)
    a = _on_value(v -> _hold_lent!(s, out, v, later, x), a)
    tip = any(b -> _overwrites(s, b, a), later)
    v = _value_of(a)
    _is_dotted_name(v) && return _on_value(n -> _name_beside!(s, out, n, later, x, tip, false), a)
    noted = length(s.beside)
    apart = _value_beside!(s, out, v, later, x, tip)
    isnothing(apart) || return _on_value(_ -> apart, a)
    (tip || any(b -> b.assigned, s.beside[noted+1:end])) && return _hold!(s, out, a, later)
    _note_late!(s, a, later)
    a
end
# Can the update that `x` calls write into the argument that it names `formal`?
function _writes_argument(s, x, formal)
    f = first(x.args)
    f isa Symbol && f ∉ s.formals && haskey(s.state.methods, f) && formal isa Symbol || return true
    text = s.state.methods[f]
    given = _given_parts(s, x, text, _own_reading(s))
    (isnothing(given) || !haskey(given, formal)) && return true
    # Of the other arguments only the updates count.
    for (n, parts) in given
        parts isa Vector{Symbol} && length(parts) == 1 && haskey(s.state.methods, only(parts)) || (given[n] = nothing)
    end
    given[formal] = Symbol[_argument_part(formal)]
    done = _does(s, _AskedName(given[formal], Symbol[f], true, Vector{Symbol}[]), _method_body(s, f, text),
        _Reading(given, true, text.layered), true)
    done.unread || (done.falls | done.leaves) != _UNTOUCHED
end
# What the build is asked of the names that stand before the step `x` in a larger expression, for `_kernel_beside`:
# - `held`: how the pass holds the name, `:no`, `:copy` or `:name` (`_hold_name!`), or `:result` where `result` holds what
#   `call` makes of it (`_hold_lent!`). `:late` and `:moved` are asked at a call that can run the method of a held state
#   and is taken for one that changes nothing (`_note_late!`, `_note_moved!`). `:placed` is asked where `call` is
#   the name of one of Julia's functions and stands for another one, which is given the name (`_note_placed!`);
# - `unread`: the pass cannot say what the step does to the name's value;
# - `as_own`: it can, if the name is no state that this one holds;
# - `through`: an equation of the state can give the name the value of another one, and which one is not known here;
# - `assigned`: the step gives the name another value on some path, which is wrong for a record;
# - `others`: the other names that the step writes or hands on. Where one of them stands for the same value, the pass
#   has not read what the step does to it;
# - `within`: the arms of the build around the name. Nothing is asked of an arm that the build does not take;
# - `table` and `calls`: the ways by which a result can be the name's value (`_way_table`), and the calls and arms of which
#   the build says whether they hold. `calls` is empty where one of the ways holds whatever the build says.
function _asked_beside(s, x)
    found = Any[]
    isempty(s.beside) && return found
    r = _own_reading(s)
    for e in s.beside
        if e.held in (:late, :moved)
            question = (; e.name, e.held, unread=true, as_own=false, through=false, assigned=false, others=(), e.result, e.call,
                e.within)
            Meta.isexpr(x, :call) && _can_run_held(s, x) && all(o -> first(o) != question, found) &&
                push!(found, question => Any[])
            continue
        end
        name, others = first(_outer_parts(s, e.name, r)), Vector{Symbol}[]
        done = map((false, true)) do record
            q = _AskedName(name, Symbol[], record, others, e.held in (:result, :placed), true)
            _is_assigning(x) ? _assigns(s, q, x, r) : _called(s, q, x, r, true)
        end
        unread, as_own = any(d -> d.unread, done), any(d -> d.as_own, done)
        # Whether a result is the name's value itself, the pass does not know, so what the step does goes to the build.
        e.held in (:result, :placed) && (unread |= any(_writes_into, done))
        assigned = e.assigned && any(d -> (d.falls | d.leaves) != _UNTOUCHED, done)
        unread || as_own || assigned || !isempty(others) || continue
        through = !isempty(name) && get(s.state.shared, first(name), nothing) === :some
        question = (; e.name, e.held, unread, as_own, through, assigned, others=Tuple(Any[_parts_said(s, o) for o in others]),
            e.result, e.call, e.within)
        i = findfirst(o -> first(o) == question, found)
        isnothing(i) ? push!(found, question => Any[e.calls]) : push!(last(found[i]), e.calls)
    end
    # A value can be that of a name by several ways, and one that holds is enough to ask about it. The question stands in
    # the arms `within`.
    map(found) do (question, ways)
        isempty(ways) && return (; question..., table=Any[], calls=Any[])
        table, calls = _way_table([ways], call -> call in question.within ? true : nothing)
        _comes_back(table, 1, _ -> false) && empty!(calls)
        (; question..., table, calls)
    end
end
# The lowered statement of the step `x`, with what the build is asked there. This is the one place that makes the form.
function _ask_beside(s, statement, x)
    asked = _asked_beside(s, x)
    isempty(asked) && return statement
    f = Meta.isexpr(x, :call) ? first(x.args) : nothing
    said = isnothing(f) ? _text_said(x) : f in values(_DRAW_METHODS) ? String(f) : "$f(...)"      # a draw is called by its form
    Expr(:kr_beside, statement, Tuple(asked), said)
end
# The statement that calls a method and gives `targets` its values, as written `x` and lowered `call`. This is the one
# place that makes it. `targets` is `nothing` for a call that stands as a statement, which stays a call.
_step_statement(s, targets, call, x) = _ask_beside(s, isnothing(targets) ? call : Expr(:kr_call, targets, call), x)
# The assignment `x`, with what the build is asked there. It stands in an arm of an expression, if names stand before it.
function _lower_asked!(s, out, x)
    from = length(out)
    _lower_assignment!(s, out, x)
    _ask_assignment!(s, out, from, x)
end
# The same for the statements that `x` added to `out` after the first `from`.
function _ask_assignment!(s, out, from::Int, x)
    (isempty(s.beside) || length(out) == from) && return nothing
    statement = length(out) == from + 1 ? last(out) : _block(out[from+1:end])
    asked = _ask_beside(s, statement, x)
    asked === statement && return nothing
    resize!(out, from)
    push!(out, asked)
    nothing
end

# Move the steps of `x` in front of the statement that uses it, in Julia's
# order of evaluation.
function _lift!(s, out, x)
    _holds_step(s, x) || return x
    if x.head === :while || _binds_names(x) && x.head !== :generator
        _check_lifted(s, x)
        if any(!isempty ∘ last, _parts_with_names(x, Symbol[]))
            pending = length(s.beside)
            _note_behind_names!(s, x)
            lifted = _lift_bound!(s, out, x)
            resize!(s.beside, pending)
            return lifted
        end
    end
    if x.head in (:&&, :||)
        name = _save!(s, out, _lift!(s, out, x.args[1]), :holds, x)
        rest = Any[]
        push!(rest, Expr(:(=), name, _lift!(s, rest, x.args[2])))
        push!(out, Expr(:if, x.head === :&& ? name : Expr(:call, :!, name), _block(rest)))
        return name
    elseif x.head in (:if, :elseif)
        length(x.args) == 3 || _refuse("the value of an `if` without `else`", "give both branches a value")
        _is_build_choice(x) && !_holds_call(s, x) && return _save!(s, out, x, :choice)
        name = _fresh!(s, :value)
        s.written[name] = x
        condition = _lift!(s, out, _strip_block(x.args[1]))
        arms = Any[]
        for arm in x.args[2:3]
            body = Any[]
            statements = _statements(arm)
            _lower_statements!(s, body, statements[1:end-1], nothing)
            push!(body, Expr(:(=), name, _lift!(s, body, statements[end])))
            push!(arms, _block(body))
        end
        push!(out, Expr(:if, condition, arms...))
        return name
    elseif _is_method_call(s, x)
        # A local takes its layout from a quantity of the same name, so a draw's
        # result is not named `value`, which states often call a field.
        name = _fresh!(s, first(x.args) in values(_DRAW_METHODS) ? :draw : :value)
        s.written[name] = x
        push!(out, _step_statement(s, (name,), _method_call!(s, out, x), x))
        return name
    elseif _broadcasts_method(s, x)
        _refuse("$(first(x.args)).(...)", "call the method in a loop, or broadcast an ordinary Julia function")
    elseif _is_entry_field(x)
        return _save!(s, out, _entry_field!(s, out, x), :entry, x)
    elseif x.head === :generator
        # A step has one place in the order of the method. The term of a
        # generator has one for every element of its range.
        _refuse("a method, a draw or the field of an entry inside a generator",
            "write a loop over its range and make each of them a statement there")
    end
    # Julia gives the operands of `a < b < c` no order, and runs a later one only where the comparison before it holds.
    x.head === :comparison && _writes_state(s, x) && _refuse(
        "a method that changes the state, an assignment, or a draw in the chained comparison `$x`",
        "write the comparisons with `&&`, as in `a < b && b < c`, where each side has its place")
    # `f(x; scale)` says the name of the argument by the name of its value, which can change here.
    x.head === :parameters && (x = _kr_name_keywords(x))
    args = copy(x.args)
    operands = x.head === :tuple && any(a -> Meta.isexpr(a, :kw), args) ? _in_dotted_order(args) :
        _in_order(args, x.head === :. && x.args[2] isa QuoteNode ? (1:1) : x.head in (:call, :.) ? (2:length(args)) :
            x.head in (:kw, :(=)) ? (2:2) :
            x.head === :comparison ? (1:2:length(args)) : (1:length(args)))
    gathered, pending = Int[], length(s.beside)
    x.head === :comparison && _holds_held_call(s, x) && _note_moved!(s)
    for (n, i) in enumerate(operands)
        # Julia gathers the keywords here. One written with a comma that names a quantity is read now, after the steps
        # before the `;`, which stand in `out`, and before those after it.
        if Meta.isexpr(x.args[i], :parameters)
            for j in gathered
                args[j] = _operand_beside!(s, out, args[j], Any[x.args[i]], x)
            end
        end
        args[i] = _lift!(s, out, args[i])
        # A later argument can change a quantity that Julia has already read (`_operand_beside!`).
        when = _read_when(x, args[i])
        when === :gathered && push!(gathered, i)
        when === :now || continue
        args[i] = _operand_beside!(s, out, args[i], Any[x.args[j] for j in operands[n+1:end]], x)
    end
    resize!(s.beside, pending)
    Expr(x.head, args...)
end

# The fields of `(; a, z.b, c=x, r...)`, each with the name of its value.
_is_record(x) = Meta.isexpr(x, :tuple) && !isempty(x.args) &&
    (Meta.isexpr(first(x.args), :parameters) || all(a -> Meta.isexpr(a, :(=)), x.args))
function _record_literal(s, out, x)
    entries = Meta.isexpr(first(x.args), :parameters) ? first(x.args).args : x.args
    length(x.args) == 1 || entries === x.args || _refuse("`$x`", "write a named tuple as `(; a, b=x)`")
    # Julia computes the fields from left to right. A name before a field with a step is read before that step
    # (`_name_beside!`); `later` are the values of the fields that follow.
    # `after` are the fields whose value is computed after every step (`_value_beside!`).
    pending, after = length(s.beside), Pair{Symbol,Any}[]
    function named(v, stem, later)
        steps = any(b -> _writes_state(s, b), later)
        # `copy(w)` is `w` here, since the fields of a named tuple are copied. Before a step it is copied at once.
        _is_copy(v) && return steps ? _hold!(s, out, last(v.args)) : last(v.args)
        _is_record(v) || (v = _hold_lent!(s, out, _lift!(s, out, v), later, x))
        _is_dotted_name(v) && return _name_beside!(s, out, v, later, x, steps, true)
        apart = _value_beside!(s, out, v, later, x, steps, true)
        if !isnothing(apart)
            push!(after, _fresh!(s, stem) => apart)
            return first(last(after))
        end
        if !_is_record(v)
            saved = _save!(s, out, v, stem)
            _note_saved!(s, saved, v, later)
            return saved
        end
        name = _fresh!(s, stem)
        push!(out, Expr(:(=), name, _record_literal(s, out, v)))
        name
    end
    value(e) = Meta.isexpr(e, :...) ? only(e.args) : e isa Symbol || Meta.isexpr(e, :., 2) ? e : last(e.args)
    record = Expr(:kr_record, map(eachindex(entries)) do i
        e, later = entries[i], Any[value(b) for b in entries[i+1:end]]
        Meta.isexpr(e, :...) && return nothing => named(only(e.args), :record, later)
        k, v = e isa Symbol ? (e, e) : Meta.isexpr(e, :., 2) ? (e.args[2].value, e) : e.args
        k => named(v, k, later)
    end...)
    resize!(s.beside, pending)
    foreach(((name, v),) -> _lower_assignment!(s, out, Expr(:(=), name, v)), after)
    record
end
_is_copy(x) = Meta.isexpr(x, :call, 2) && first(x.args) in (:copy, :deepcopy) && _is_dotted_name(last(x.args))

# A method takes names: evaluate every other argument first. Julia reads a name when it comes to it. `later` are
# the arguments that it computes after `a`: where one of them has a step that can overwrite what `a` names, the
# name is held before that step or left as it is (`_name_beside!`). A name that Julia reads only when it makes the
# call is given no `later`, and one that it reads where it gathers the keywords is asked there, against the steps
# after the `;` (`_read_when`).
function _method_call!(s, out, x)
    # `late` are the arguments whose value is computed after every step (`_value_beside!`).
    pending, late = length(s.beside), Pair{Symbol,Any}[]
    # `formal` is the name that the update has for the argument, where the pass has the update's text.
    function argument(a, stem, later, formal)
        steps = any(b -> _overwrites(s, b, a), later)
        a = _hold_lent!(s, out, _lift!(s, out, a), later, x)
        _is_dotted_name(a) && return _name_beside!(s, out, a, later, x, steps, true, _writes_argument(s, x, formal))
        if _is_names(a)
            return Expr(:tuple, Any[_name_beside!(s, out, b, later, x, steps, true, true) for b in a.args]...)
        end
        apart = _value_beside!(s, out, a, later, x, steps, true, true)
        if !isnothing(apart)
            push!(late, _fresh!(s, stem) => apart)
            return first(last(late))
        end
        if _is_record(a) || _is_copy(a)
            name = _fresh!(s, stem)
            _lower_assignment!(s, out, Expr(:(=), name, a))
            return name
        end
        saved = _save!(s, out, a, stem)
        _note_saved!(s, saved, a, later)
        saved
    end
    positional, keywords, gathered = Any[], Any[], Int[]
    text = first(x.args) isa Symbol && first(x.args) ∉ s.formals ? get(s.state.methods, first(x.args), nothing) : nothing
    order = _in_order(x.args, 2:length(x.args))
    for (n, i) in enumerate(order)
        a, after = x.args[i], x.args[order[n+1:end]]
        if Meta.isexpr(a, :parameters) || Meta.isexpr(a, :kw)
            comma = a.head === :kw
            given = comma ? Any[a] : a.args
            # Julia gathers the keywords here: a name that one written with a comma was given is read now, after the
            # steps before the `;`, which stand in `out`, and before those after it.
            if !comma
                for at in gathered
                    k, v = keywords[at].args
                    keywords[at] = Expr(:kw, k, _is_dotted_name(v) ?
                        _name_beside!(s, out, v, Any[a], x, _overwrites(s, a, v), true, _writes_argument(s, x, k)) :
                        _overwrites(s, a, v) ? _hold_name!(s, out, v) : v)
                end
            end
            for (m, kw) in enumerate(given)
                Meta.isexpr(kw, :...) && _refuse("splatted keywords in $(first(x.args))", "name each keyword")
                k, v = kw isa Symbol ? (kw, kw) : Meta.isexpr(kw, :., 2) ? (kw.args[2].value, kw) : kw.args
                # The keywords after a `;` are computed from left to right, after every other argument.
                when = comma ? _read_when(x, Expr(:kw, k, v)) : :now
                push!(keywords, Expr(:kw, k, argument(v, k, when === :now ? Any[given[m+1:end]; after] : Any[], k)))
                when === :gathered && push!(gathered, length(keywords))
            end
        else
            Meta.isexpr(a, :...) && _refuse("splatted arguments in $(first(x.args))", "name each argument")
            formal = isnothing(text) ? nothing : get(text.positional, length(positional) + 1, nothing)
            push!(positional, argument(a, :argument, _read_when(x, a) === :now ? after : Any[], formal))
        end
    end
    resize!(s.beside, pending)
    foreach(((name, v),) -> _lower_assignment!(s, out, Expr(:(=), name, v)), late)
    isempty(keywords) ? Expr(:call, first(x.args), positional...) :
        Expr(:call, first(x.args), Expr(:parameters, keywords...), positional...)
end

# `map(f, (a, b))` over a literal tuple is the tuple of its calls.
function _expand_maps(x)
    x isa Expr || return x
    args = Any[_expand_maps(a) for a in x.args]
    if x.head === :call && length(args) == 3 && args[1] === :map && args[2] isa Symbol && Meta.isexpr(args[3], :tuple)
        return Expr(:tuple, (Expr(:call, args[2], a) for a in args[3].args)...)
    end
    Expr(x.head, args...)
end

# ---- Generators ------------------------------------------------------------

# `sum(v[k] * k for k in eachindex(v) if k > 1; init=0.5)`: a generator is
# Julia's, and ReactiveKernels takes it in an equation. The front end reads it
# as it reads an anonymous function. Its variables are names of its own in its
# term and its condition, not quantities, and `for k in range` assigns nothing.
# Julia reads every range before the variables have a value, so a range is
# read with the names around the generator.

# The names that `for variable in range` binds: `for (i, x) in ...` binds two.
function _generator_names!(names::Vector{Symbol}, variable)
    if variable isa Symbol
        push!(names, variable)
    elseif Meta.isexpr(variable, :tuple)
        for part in variable.args
            _generator_names!(names, part)
        end
    else
        throw(ArgumentError("write the variable of `for $variable in ...` in a generator as a name, or as names in a tuple"))
    end
    names
end

# The term of a generator, its condition or `nothing`, its variables, and what
# each of them runs over.
function _generator_parts(x::Expr)
    condition, clauses = nothing, x.args[2:end]
    if length(clauses) == 1
        held = clauses[1]
        if Meta.isexpr(held, :filter)
            condition, clauses = held.args[1], held.args[2:end]
        end
    end
    variables, ranges = Any[], Any[]
    for clause in clauses
        clause isa Expr && clause.head === :(=) && length(clause.args) == 2 ||
            throw(ArgumentError("write each range of a generator as `for name in range`, which `$clause` is not"))
        push!(variables, clause.args[1])
        push!(ranges, clause.args[2])
    end
    x.args[1], condition, variables, ranges
end
function _generator_names(x::Expr)
    names = Symbol[]
    for variable in _generator_parts(x)[3]
        _generator_names!(names, variable)
    end
    names
end

# The generator with `walk(part, names)` in the place of each part, where
# `names` are the names the generator binds for that part: none for a range.
function _walk_generator(walk, x::Expr)
    term, condition, variables, ranges = _generator_parts(x)
    names, none, clauses = _generator_names(x), Symbol[], Any[]
    for i in eachindex(variables)
        push!(clauses, Expr(:(=), variables[i], walk(ranges[i], none)))
    end
    term = walk(term, names)
    isnothing(condition) && return Expr(:generator, term, clauses...)
    Expr(:generator, term, Expr(:filter, walk(condition, names), clauses...))
end

# ---- Comprehensions ------------------------------------------------------

# `terms = [cell(A[:, j], b) for j in axes(A, 2)]` is the kernel `cell` at every
# slice of the last axis of `A`. A result is read by name over all slices:
# `[t.value for t in terms]` where a cell gives one number, and
# `stack(t.slope for t in terms)` where it gives an array. The three become one
# `kr_map`, which assigns a name to every result that is read.

# `for j in axes(A, d)` or `for j in eachindex(v)`: the index, the array, the axis.
function _slice_range(x)
    Meta.isexpr(x, :(=), 2) && x.args[1] isa Symbol || return nothing
    j, range = x.args
    Meta.isexpr(range, :call, 3) && range.args[1] === :axes && range.args[3] isa Int &&
        return j, range.args[2], range.args[3]
    Meta.isexpr(range, :call, 2) && range.args[1] === :eachindex && return j, range.args[2], 1
    nothing
end
# Each part gets a name before it is asked about: `Meta.isexpr` tells Julia the
# type of a name, not of `x.args[2]`, and `all` over a value of unknown type is
# a call that another package's method takes out of the package image.
function _is_slice_map(x)
    Meta.isexpr(x, :(=), 2) && x.args[1] isa Symbol || return false
    made = x.args[2]
    Meta.isexpr(made, :comprehension, 1) || return false
    generator = only(made.args)
    Meta.isexpr(generator, :generator) || return false
    all(r -> !isnothing(_slice_range(r)), generator.args[2:end])
end
_mentions(x, name) = x === name || (x isa Expr && any(a -> _mentions(a, name), x.args))

# `[t.f for t in terms]` or `stack(t.f for t in terms)`: the comprehension that
# is read, the result, and whether every cell gives one number.
function _slice_read(x)
    number = Meta.isexpr(x, :comprehension, 1)
    number || (Meta.isexpr(x, :call, 2) && x.args[1] === :stack) || return nothing
    generator = last(x.args)
    Meta.isexpr(generator, :generator, 2) || return nothing
    cell, range = generator.args
    Meta.isexpr(range, :(=), 2) && range.args[1] isa Symbol && range.args[2] isa Symbol || return nothing
    Meta.isexpr(cell, :., 2) && cell.args[1] === range.args[1] && cell.args[2] isa QuoteNode || return nothing
    range.args[2], cell.args[2].value, number
end

function _slice_map(s, x, results)
    name, generator = x.args[1], only(x.args[2].args)
    supported = "`[cell(A[:, j], b) for j in axes(A, 2)]`"
    length(generator.args) == 2 || _refuse("a comprehension over more than one axis",
        "count the cells along one last axis, as in $supported")
    cell, (j, array, axis) = generator.args[1], _slice_range(generator.args[2])
    Meta.isexpr(cell, :call) && cell.args[1] isa Symbol && !Base.isoperator(cell.args[1]) &&
        !any(a -> Meta.isexpr(a, :parameters) || Meta.isexpr(a, :kw) || Meta.isexpr(a, :...), cell.args[2:end]) ||
        _refuse("the comprehension `$(x.args[2])`", "call one kernel in its cell, with its inputs by position, as in $supported")
    cell.args[1] in s.methods && _refuse("the method $(cell.args[1]) in the cell of a comprehension",
        "call a kernel there, as in $supported, and a method in a loop")
    arguments, ranks = Any[], Int[]
    for a in cell.args[2:end]
        sliced = Meta.isexpr(a, :ref) && length(a.args) >= 2 && a.args[end] === j && all(==(:(:)), a.args[2:end-1])
        whole = sliced ? a.args[1] : a
        _mentions(whole, j) && _refuse("`$a` in the cell of a comprehension",
            "give the cell a whole value, or a slice that counts along the last axis, as in `A[:, $j]`")
        push!(arguments, whole)
        push!(ranks, sliced ? length(a.args) - 1 : 0)
    end
    any(i -> arguments[i] == array && ranks[i] == axis, eachindex(ranks)) ||
        _refuse("`for $j in $(generator.args[2].args[2])` without a slice of that axis in the cell",
            "slice the array it counts, as in $supported")
    isempty(results) && _refuse("the comprehension `$name` without a read of its results",
        "read each result by name, as in `[t.value for t in $name]` or `stack(t.slope for t in $name)`")
    targets = [r[2] for r in results]
    Expr(:(=), length(targets) == 1 ? only(targets) : Expr(:tuple, targets...),
        Expr(:kr_map, cell.args[1], Expr(:tuple, arguments...), Tuple(ranks),
            Tuple(r[1] for r in results), Tuple(r[3] for r in results)))
end

function _lower_comprehensions(s, body)
    names = Symbol[]
    find(x) = x isa Expr && (_is_slice_map(x) && push!(names, x.args[1]); foreach(find, x.args))
    find(body)
    isempty(names) && return body
    allunique(names) || _refuse("two comprehensions with one name", "give each a name of its own")
    # For every comprehension, the results that are read: the result, the name
    # it gets here, and whether every cell gives one number.
    reads = Dict(n => Tuple{Symbol,Symbol,Bool}[] for n in names)
    function read(x)
        x isa Expr || return x
        found = _slice_read(x)
        isnothing(found) || haskey(reads, found[1]) || (found = nothing)
        isnothing(found) && return Expr(x.head, (read(a) for a in x.args)...)
        name, result, number = found
        i = findfirst(r -> r[1] === result, reads[name])
        if isnothing(i)
            push!(reads[name], (result, _fresh!(s, Symbol(name, :_, result)), number))
            return reads[name][end][2]
        end
        reads[name][i] = (result, reads[name][i][2], number || reads[name][i][3])
        reads[name][i][2]
    end
    define(x) = x isa Expr ? (_is_slice_map(x) ? _slice_map(s, x, reads[x.args[1]]) : Expr(x.head, (define(a) for a in x.args)...)) : x
    body = define(read(body))
    for n in names
        _mentions(body, n) && _refuse("`$n` as one value",
            "read each result of its cells by name, as in `[t.value for t in $n]` or `stack(t.slope for t in $n)`")
    end
    body
end

# ---- Statements ----------------------------------------------------------

# Where control can go after a statement: on to the next one, or out.
struct _Exits
    falls::Bool
    leaves::Bool       # break, continue or return
    returns::Bool
end
const _FALLS = _Exits(true, false, false)
_either(a::_Exits, b::_Exits) = _Exits(a.falls | b.falls, a.leaves | b.leaves, a.returns | b.returns)

# `if only_saves_work(c) ... end` is a statement of its own: no `else`, no way
# out of its statements, no reader of its value, and no other use of the name.
const _GUARD_FORM = "write `if only_saves_work(c) ... end` around statements that change no result " *
    "when `c` is false, and test that claim with `check_only_saves_work`"
# The name may be written with a module (`ReactiveKernels.only_saves_work`).
_guard_name(f) = f === :only_saves_work || (Meta.isexpr(f, :., 2) && f.args[2] === QuoteNode(:only_saves_work))
_is_guard_call(x) = Meta.isexpr(x, :call) && _guard_name(first(x.args))
function _check_guards(x, statement::Bool=true)
    x isa Expr || return nothing
    if x.head === :if && _is_guard_call(_strip_block(x.args[1]))
        statement || _refuse("the value of an `if only_saves_work(c) ... end`", _GUARD_FORM)
        condition = _strip_block(x.args[1])
        length(condition.args) == 2 && !Meta.isexpr(condition.args[2], (:parameters, :kw, :...)) ||
            _refuse("`only_saves_work` with other than one condition", _GUARD_FORM)
        length(x.args) == 2 || _refuse("`only_saves_work` with an `else`", _GUARD_FORM)
        _leaves(x.args[2]) && _refuse("`return`, `break` or `continue` under `only_saves_work`", _GUARD_FORM)
        _check_guards(condition.args[2], false)
        return _check_guards(x.args[2])
    end
    _is_guard_call(x) && _refuse("`only_saves_work` outside the condition of an `if`", _GUARD_FORM)
    # What stands in a block is a statement, except the last expression of a
    # block whose value is read. An arm of an `if`, the body of a `let` and
    # what a macro stands in front of are read exactly when the whole is. The
    # body of a loop is never read. Anything else reads what it holds.
    if x.head === :block
        value = findlast(a -> !(a isa LineNumberNode), x.args)
        foreach(i -> _check_guards(x.args[i], statement || i != value), eachindex(x.args))
    elseif x.head in (:if, :elseif, :let)
        _check_guards(x.args[1], false)
        foreach(a -> _check_guards(a, statement), x.args[2:end])
    elseif x.head in (:for, :while)
        _check_guards(x.args[1], false)
        foreach(a -> _check_guards(a, true), x.args[2:end])
    elseif x.head === :macrocall
        foreach(a -> _check_guards(a, false), x.args[1:end-1])
        _check_guards(last(x.args), statement)
    else
        foreach(a -> _check_guards(a, false), x.args)
    end
    nothing
end

function _leaves(x)
    x isa Expr || return false
    x.head in (:break, :continue, :return) && return true
    # A `break` or `continue` inside an inner loop stays there; a `return` does not.
    x.head in (:for, :while) && return _returns(last(x.args))
    x.head === :-> && return false
    any(_leaves, x.args)
end
function _returns(x)
    x isa Expr || return false
    x.head === :return || (x.head !== :-> && any(_returns, x.args))
end

function _lower_statements!(s, out, xs::Vector{Any}, loop)
    exits = _Exits(false, false, false)
    for (i, x) in enumerate(xs)
        rest = xs[i+1:end]
        x = _statement_form(s, x)
        if x isa Expr && x.head === :if && _leaves(x) && any(r -> !(r isa LineNumberNode), rest)
            # The rest belongs to the branches that reach it.
            condition = _lift!(s, out, _strip_block(x.args[1]))
            arms = Any[x.args[2], length(x.args) == 3 ? x.args[3] : _block(())]
            if any(_never_falls, arms)
                lowered = Tuple{Vector{Any},_Exits}[]
                for arm in arms
                    body = Any[]
                    reach = _never_falls(arm) ? _statements(arm) : vcat(_statements(arm), rest)
                    push!(lowered, (body, _lower_statements!(s, body, reach, loop)))
                end
                push!(out, Expr(:if, condition, (_block(first(a)) for a in lowered)...))
                return _either(exits, _either(last(lowered[1]), last(lowered[2])))
            end
            x = Expr(:if, condition, arms...)
        end
        here = _lower_statement!(s, out, x, loop)
        here.leaves || continue
        exits = _either(exits, _Exits(false, true, here.returns))
        here.falls || return exits
        any(r -> !(r isa LineNumberNode), rest) || return _either(exits, here)
        left = isnothing(loop) ? _returned!(s) : loop.skip
        body = Any[]
        after = _lower_statements!(s, body, rest, loop)
        push!(out, Expr(:if, Expr(:call, :!, left), _block(body)))
        return _either(exits, after)
    end
    _either(exits, _FALLS)
end

_never_falls(x) = _never_falls(_statements(x))
function _never_falls(xs::Vector)
    any(xs) do x
        x isa Expr || return false
        x.head in (:break, :continue, :return) && return true
        x.head === :block && return _never_falls(x)
        x.head === :(||) || x.head === :(&&) && return false
        x.head in (:if, :elseif) && length(x.args) == 3 && _never_falls(x.args[2]) && _never_falls(x.args[3])
    end
end

function _returned!(s)
    isnothing(s.returned[]) && (s.returned[] = _fresh!(s, :returned))
    s.returned[]
end

# `a && statement` and `a || statement` are the short forms of `if`.
function _statement_form(s, x)
    x isa Expr || return x
    if x.head in (:&&, :||)
        condition = x.head === :&& ? x.args[1] : Expr(:call, :!, x.args[1])
        return Expr(:if, condition, _block((x.args[2],)))
    elseif x.head === :elseif
        return Expr(:if, x.args...)
    elseif x.head === :macrocall && first(x.args) === Symbol("@__dot__")
        return macroexpand(s.caller, x)
    end
    x
end

function _lower_block(s, xs, loop)
    out = Any[]
    exits = _lower_statements!(s, out, _statements(xs), loop)
    _block(out), exits
end

function _lower_statement!(s, out, x, loop)
    (x isa Union{Nothing,Bool,Number} || x === :nothing) && return _FALLS
    x isa Expr || (push!(out, x); return _FALLS)
    x = _statement_form(s, x)
    if x.head === :block
        return _lower_statements!(s, out, x.args, loop)
    elseif x.head === :if
        condition = _lift!(s, out, _strip_block(x.args[1]))
        lowered = [_lower_block(s, arm, loop) for arm in x.args[2:end]]
        push!(out, Expr(:if, condition, first.(lowered)...))
        exits = foldl(_either, last.(lowered))
        return length(lowered) == 1 ? _either(exits, _FALLS) : exits
    elseif x.head in (:for, :while)
        return _lower_loop!(s, out, x, loop)
    elseif x.head in (:break, :continue)
        isnothing(loop) && _refuse("`$(x.head)` outside a loop", "use `return` to leave the method")
        x.head === :break && push!(out, Expr(:(=), loop.more, false))
        push!(out, Expr(:(=), loop.skip, true))
        return _Exits(false, true, false)
    elseif x.head === :return
        _lower_return!(s, out, x)
        _leave_by_return!(s, out, loop)
        return _Exits(false, true, true)
    elseif x.head === :call
        push!(out, _step_statement(s, nothing, _method_call!(s, out, x), x))
        return _FALLS
    elseif x.head === :(=) || (x.head === :.= && _holds_step(s, x))
        _lower_asked!(s, out, x)
        return _FALLS
    elseif haskey(_kr_updates, x.head)
        lhs, rhs = x.args
        from = length(out)
        if _holds_step(s, rhs) || _is_entry_field(lhs)
            _lower_assignment!(s, out, Expr(:(=), lhs, Expr(:call, _kr_updates[x.head], lhs, rhs)))
        else
            push!(out, x)
        end
        _ask_assignment!(s, out, from, x)
        return _FALLS
    elseif x.head === :local
        # Every local is private already; a declaration can carry a value.
        for a in x.args
            Meta.isexpr(a, :(=)) && _lower_asked!(s, out, a)
        end
        return _FALLS
    elseif x.head in (:try, :let, :macrocall, :function, :->, :global, :do)
        what = x.head === :macrocall ? "$(first(x.args))" : "`$(x.head)`"
        _refuse(what, "write the update with assignments, `if`, `for`, `while` and method calls")
    end
    push!(out, _lift!(s, out, x))
    _is_assigning(x) && _ask_assignment!(s, out, length(out) - 1, x)
    _FALLS
end

# An argument that names an update, as in `step!(f, z) = f(z)`, is known only
# when the method is built. So is the update of a state held under a name, as
# in `empty!(window)`: a name ending in `!` is an update wherever it stands as
# a statement, whatever Julia function shares the name.
_is_statement_call(s, x, formals=s.formals) = first(x.args) isa Symbol &&
    (first(x.args) in formals || !isdefined(s.caller, first(x.args)) ||
        (first(x.args) ∉ _COPIES && endswith(String(first(x.args)), "!")))

function _lower_assignment!(s, out, x)
    lhs, rhs = x.args[1], _expand_maps(x.args[2])
    if Meta.isexpr(rhs, :(=))       # a = b = value
        _lower_asked!(s, out, rhs)
        rhs = first(rhs.args)
    end
    # `a, _ = f(x)` drops that result: each `_` is a name of its own that
    # nothing reads. A line that keeps no result computes nothing of the method.
    if lhs === :_ || (Meta.isexpr(lhs, :tuple) && !isempty(lhs.args) && all(t -> t === :_, lhs.args))
        _refuse("`$lhs = ...`, which keeps none of the results", "name the result that the line is for, as in `a, _ = f(x)`")
    elseif Meta.isexpr(lhs, :tuple) && any(t -> t === :_, lhs.args)
        lhs = Expr(:tuple, (t === :_ ? _fresh!(s, :dropped) : t for t in lhs.args)...)
    end
    if Meta.isexpr(lhs, :tuple) && length(lhs.args) == 1 && Meta.isexpr(only(lhs.args), :parameters)
        # (; a, b) = record
        names = only(lhs.args).args
        all(n -> n isa Symbol, names) || _refuse("`$lhs` on the left of an assignment", "name each field")
        record = _lift!(s, out, rhs)
        _is_dotted_name(record) || (record = _save!(s, out, record, :record))
        push!(out, Expr(:(=), Expr(:tuple, names...), Expr(:tuple, (Expr(:., record, QuoteNode(n)) for n in names)...)))
    elseif Meta.isexpr(rhs, :kr_map)
        # The mapped kernel takes names: evaluate every other argument first.
        arguments = Any[]
        for a in rhs.args[2].args
            a = _lift!(s, out, a)
            push!(arguments, _is_dotted_name(a) ? a : _save!(s, out, a, :argument))
        end
        push!(out, Expr(:(=), lhs, Expr(:kr_map, rhs.args[1], Expr(:tuple, arguments...), rhs.args[3:end]...)))
    elseif _is_record(rhs) && _is_dotted_name(lhs)
        push!(out, Expr(:(=), lhs, _record_literal(s, out, rhs)))
    elseif _is_record(rhs) && Meta.isexpr(lhs, :ref)
        # pending[level] = (; value, moment): an entry takes the record by a name
        name = _fresh!(s, :entry)
        push!(out, Expr(:(=), name, _record_literal(s, out, rhs)))
        push!(out, Expr(:(=), lhs, name))
    elseif _is_method_call(s, rhs)
        targets = Meta.isexpr(lhs, :tuple) ? Tuple(lhs.args) : (lhs,)
        call = _method_call!(s, out, rhs)
        if all(t -> _is_dotted_name(t), targets)
            push!(out, _step_statement(s, targets, call, rhs))
        else                         # an indexed target takes the value in a second step
            names = map(_ -> _fresh!(s, :value), targets)
            push!(out, _step_statement(s, names, call, rhs))
            foreach((t, n) -> push!(out, Expr(:(=), t, n)), targets, names)
        end
    elseif _is_entry_field(rhs)
        push!(out, Expr(:(=), lhs, _entry_field!(s, out, rhs)))
    else
        # A choice that the build decides and that is the whole right side needs no name.
        whole = _is_build_choice(rhs) && !_holds_call(s, rhs)
        _lower_choices!(s, out, lhs, whole ? rhs : _lift!(s, out, rhs))
    end
end

# ---- Return --------------------------------------------------------------

_return_values(x) = isempty(x.args) || only(x.args) === nothing ? Any[] :
    Meta.isexpr(only(x.args), :tuple) && !_is_record(only(x.args)) ? only(x.args).args : Any[only(x.args)]

function _lower_return!(s, out, x)
    values = _return_values(x)
    length(values) == length(s.results) || throw(ArgumentError(
        "every `return` of a kernel update must return the same number of values"))
    isempty(values) && return
    if length(values) == 1 && (_is_method_call(s, only(values)) || _is_record(only(values)) || _is_copy(only(values)))
        _lower_assignment!(s, out, Expr(:(=), only(s.results), only(values)))
        return
    end
    # Julia computes the values from left to right: one before a later value with a step is read before that step. A
    # name is taken as at the other places that keep a name (`_name_beside!`), and a computed value as in a tuple.
    lifted, pending = Any[], length(s.beside)
    for (i, v) in enumerate(values)
        steps = any(b -> _writes_state(s, b), values[i+1:end])
        v = _hold_lent!(s, out, _lift!(s, out, v), values[i+1:end], x)
        if _is_dotted_name(v)
            v = _name_beside!(s, out, v, values[i+1:end], x, steps, true)
        else
            apart = _value_beside!(s, out, v, values[i+1:end], x, steps, true)
            isnothing(apart) && !steps && _note_late!(s, v, values[i+1:end])
            v = something(apart, steps ? _hold!(s, out, v) : v)
        end
        push!(lifted, v)
    end
    resize!(s.beside, pending)
    # The results that do not already hold their value, and those values.
    targets, sources = Any[], Any[]
    for (i, v) in enumerate(lifted)
        r = s.results[i]
        r === v && continue
        push!(targets, r)
        push!(sources, v)
    end
    isempty(targets) && return
    length(targets) == 1 && return _lower_choices!(s, out, only(targets), only(sources))
    # A choice that the build decides takes a name before the values are assigned together.
    for (i, v) in enumerate(sources)
        isnothing(_build_choice(v)) || (sources[i] = _save!(s, out, v, :value))
    end
    push!(out, Expr(:(=), Expr(:tuple, targets...), Expr(:tuple, sources...)))
end
function _leave_by_return!(s, out, loop)
    push!(out, Expr(:(=), _returned!(s), true))
    isnothing(loop) || push!(out, Expr(:(=), loop.more, false), Expr(:(=), loop.skip, true))
end

function _collect_returns!(found, x)
    x isa Expr || return found
    x.head === :return && push!(found, _return_values(x))
    x.head === :-> || foreach(a -> _collect_returns!(found, a), x.args)
    found
end

# Julia's value of a method body is its last expression.
function _implicit_return(s, xs, named_update)
    i = findlast(x -> !(x isa LineNumberNode), xs)
    isnothing(i) && return xs
    x = xs[i]
    as_return(y) = _block(_implicit_return(s, _statements(y), named_update))
    if x isa Expr && x.head in (:if, :elseif) && length(x.args) == 3 && !named_update
        return Any[xs[1:i-1]..., Expr(x.head, x.args[1], as_return(x.args[2]), as_return(x.args[3]))]
    end
    value = if _is_dotted_name(x)
        !named_update
    elseif x isa Expr
        x.head in (:tuple, :ref, :comparison, :vect, :.) || (x.head in (:&&, :||) && !_has_statement(s, x)) ||
            (x.head === :call && first(x.args) ∉ _COPIES &&
                (!named_update || (!_is_method(s, first(x.args)) && !_is_statement_call(s, x))))
    else
        x isa Union{Number,Bool}
    end
    value ? Any[xs[1:i-1]..., Expr(:return, x)] : xs
end
# Whether `x` is a statement, or `&&`, `||`, a block or an `if` with one in a part of it: `flag && begin n += 1; x = n end`
# as the last line of an update is no value of it.
_has_statement(s, x) = x isa Expr && (x.head in (:return, :break, :continue, :for, :while) || _is_assignment(x) ||
    (x.head === :call && (_is_method(s, first(x.args)) || _is_statement_call(s, x) || first(x.args) in _COPIES)) ||
    (x.head === :macrocall && _has_statement(s, last(x.args))) ||
    (x.head in (:&&, :||, :block, :if, :elseif) && any(a -> _has_statement(s, a), x.args)))

# ---- Loops ---------------------------------------------------------------

_plus(x, n::Int) = n == 0 ? x : x isa Integer ? x + n : n > 0 ? Expr(:call, :+, x, n) : Expr(:call, :-, x, -n)
_nonnegative(x) = x isa Integer ? max(x, 0) : Expr(:call, :max, x, 0)

"""The number of iterations of `range`, and the assignments that begin iteration `k`."""
function _iteration!(s, out, target, range, k)
    range = _strip_block(range)
    named(x, stem) = _is_dotted_name(x) || x isa Integer ? x : _save!(s, out, _lift!(s, out, x), stem)
    if Meta.isexpr(range, :call) && range.args[1] === :(:) && length(range.args) == 3
        first_value, last_value = range.args[2:3]
        if first_value isa Integer
            n = _plus(_lift!(s, out, last_value), 1 - first_value)
            # `1:n` counts to the name itself, which must not be negative.
            n = _is_dotted_name(n) ? n : _nonnegative(n)
            return n, Any[Expr(:(=), target, _plus(k, first_value - 1))]
        end
        low = named(first_value, :low)
        n = _nonnegative(_plus(Expr(:call, :-, _lift!(s, out, last_value), low), 1))
        return n, Any[Expr(:(=), target, _plus(Expr(:call, :+, low, k), -1))]
    elseif Meta.isexpr(range, :call) && range.args[1] === :(:) && length(range.args) == 4
        low, step = named(range.args[2], :low), named(range.args[3], :stride)
        high = _lift!(s, out, range.args[4])
        n = _nonnegative(Expr(:call, :fld, Expr(:call, :+, Expr(:call, :-, high, low), step), step))
        return n, Any[Expr(:(=), target, Expr(:call, :+, low, Expr(:call, :*, _plus(k, -1), step)))]
    elseif Meta.isexpr(range, :call, 2) && range.args[1] in (:eachcol, :eachrow, :eachindex, :enumerate)
        kind = range.args[1]
        if kind === :enumerate
            Meta.isexpr(target, :tuple, 2) || _refuse("`$target in $range`", "write `(i, x) in $range`")
            n, begins = _iteration!(s, out, target.args[2], range.args[2], k)
            return n, pushfirst!(begins, Expr(:(=), target.args[1], k))
        end
        x = named(range.args[2], :collection)
        kind === :eachindex && return Expr(:call, :length, x), Any[Expr(:(=), target, k)]
        n = Expr(:call, :size, x, kind === :eachcol ? 2 : 1)
        slice = kind === :eachcol ? Expr(:ref, x, :(:), k) : Expr(:ref, x, k, :(:))
        return n, Any[Expr(:(=), target, slice)]
    elseif Meta.isexpr(range, :call, 3) && range.args[1] === :axes
        return Expr(:call, :size, named(range.args[2], :collection), range.args[3]), Any[Expr(:(=), target, k)]
    elseif _is_dotted_name(range)
        return Expr(:call, :length, range), Any[Expr(:(=), target, Expr(:ref, range, k))]
    end
    _refuse("the loop `$target in $range`",
        "loop over `a:b`, `a:step:b`, `eachindex(v)`, `axes(X, d)`, `eachcol(X)`, `eachrow(X)`, `enumerate(...)` or a vector")
end

function _lower_loop!(s, out, x, outer)
    head, body = x.args
    if x.head === :for && Meta.isexpr(head, :block)
        # `for i in a, j in b` is a nest. Its `continue` goes to the next round
        # of the last range, as the `continue` of that loop does. Its `break`
        # would leave every range.
        inner = foldr((h, b) -> Expr(:for, h, b), filter(h -> !(h isa LineNumberNode), head.args); init=body)
        (_breaks(body) || _returns(body)) &&
            _refuse("`break` or `return` in a loop over several ranges", "write the loops one inside the other")
        return _lower_loop!(s, out, inner, outer)
    end
    statements = _statements(body)
    returns = _returns(body)
    leaves = returns || any(_breaks, statements)
    # A loop that only skips ahead still counts to its end.
    function body_block(begins=Any[])
        any(_leaves, statements) || return first(_lower_block(s, _block(vcat(begins, statements)), nothing))
        skip = _SyntaxLoop(:_, _fresh!(s, :skip))
        out = Any[Expr(:(=), skip.skip, false)]
        _lower_statements!(s, out, vcat(begins, statements), skip)
        _block(out)
    end
    if x.head === :for
        target, range = head.args
        simple = target isa Symbol && Meta.isexpr(range, :call, 3) && range.args[1] === :(:) && range.args[2] === 1
        k = simple && !leaves ? target : _fresh!(s, :index)
        n, begins = _iteration!(s, out, target, range, k)
        target === :_ && (begins = Any[])
        filter!(b -> b.args[1] !== b.args[2], begins)
        if !leaves
            n = _is_dotted_name(n) ? n : _save!(s, out, n, :count)
            push!(out, Expr(:for, Expr(:(=), target === :_ ? :_ : k, Expr(:call, :(:), 1, n)), body_block(begins)))
            return _FALLS
        end
        n = _save!(s, out, n, :count)
        push!(out, Expr(:(=), k, 0))
        condition = Expr(:call, :<, k, n)
        begins = Any[Expr(:(=), k, Expr(:call, :+, k, 1)), begins...]
    else
        condition, begins = _strip_block(head), Any[]
        if !leaves
            if !_holds_step(s, condition)
                push!(out, Expr(:while, condition, body_block()))
            else
                test = Any[]
                flag = _fresh!(s, :more)
                push!(test, Expr(:(=), flag, _lift!(s, test, condition)))
                push!(out, Expr(:kr_while, _block(test), flag, body_block()))
            end
            return _FALLS
        end
    end
    loop = _SyntaxLoop(_fresh!(s, :more), _fresh!(s, :skip))
    split = findlast(_leaves, statements)
    # A counted loop that can end only with the last statement of an iteration
    # knows at the start of each one whether another follows, unless it is left.
    # The body then stands in the loop itself, not under a condition: JAX copies
    # all that a condition reads once per chain, also data that chains share.
    if x.head === :for && all(s -> s isa LineNumberNode, statements[split+1:end])
        push!(out, Expr(:(=), loop.more, condition))
        round = Any[first(begins), Expr(:(=), loop.more, condition), Expr(:(=), loop.skip, false)]
        _lower_statements!(s, round, vcat(begins[2:end], statements), loop)
        push!(out, Expr(:while, loop.more, _block(round)))
        return _after_loop!(s, out, outer, returns)
    end
    # Otherwise everything up to the last statement that can leave the loop is
    # part of its test, which runs before every iteration and once more on the
    # way out. What remains then runs only when the loop continues.
    test = Any[]
    push!(test, Expr(:(=), loop.more, _lift!(s, test, condition)))
    head_body = Any[Expr(:(=), loop.skip, false)]
    # `continue` keeps `more` and must still skip the rest of the body.
    exits = _lower_statements!(s, head_body, vcat(begins, statements[1:split]), loop)
    push!(test, Expr(:if, loop.more, _block(head_body)))
    tail = Any[]
    _lower_statements!(s, tail, statements[split+1:end], nothing)
    if _continues(statements[1:split])
        tail = Any[Expr(:if, Expr(:call, :!, loop.skip), _block(tail))]
    end
    push!(out, Expr(:kr_while, _block(test), loop.more, _block(tail)))
    _after_loop!(s, out, outer, returns)
end
# Hand a `return` on to the loop around this one.
function _after_loop!(s, out, outer, returns)
    returns || return _FALLS
    isnothing(outer) || push!(out, Expr(:if, _returned!(s),
        _block((Expr(:(=), outer.more, false), Expr(:(=), outer.skip, true)))))
    _Exits(true, true, true)
end
function _breaks(x)
    x isa Expr || return false
    x.head === :break || (x.head ∉ (:for, :while, :->) && any(_breaks, x.args))
end
function _continues(x)
    x isa Vector && return any(_continues, x)
    x isa Expr || return false
    x.head === :continue || (x.head ∉ (:for, :while, :->) && any(_continues, x.args))
end

# ---- An assignment inside an expression ----------------------------------
#
# In Julia `x = flag ? (n += 1.0; 2.0) : 3.0` gives `n` a value too. Here such a right side is one equation, which gives
# a value to its result alone, so `n` would keep the one that it had. The text is refused. The question is asked of the
# lowered text: what Julia runs as a statement is one there, as `b = 1.0` of `a = b = 1.0` and the arms of a choice that
# the build decides.

# `=`, `+=`, `.=` and every other operator with `=`, except the short form of a function, `f(a) = ...`.
_is_assignment(x) = x isa Expr && endswith(String(x.head), "=") && !_is_function(x)
_is_function(x) = x isa Expr && (x.head in (:->, :function) ||
    Meta.isexpr(x, :(=), 2) && Meta.isexpr(_kr_signature_call(first(x.args)), :call))
# The defaults of the arguments in the header of a function.
function _header_defaults(header)
    found = Any[]
    for a in (header isa Expr ? header.args : ())
        Meta.isexpr(a, :parameters) ? append!(found, _header_defaults(a)) : Meta.isexpr(a, (:kw, :(=)), 2) && push!(found, last(a.args))
    end
    found
end
# The first that is found in one of the parts `xs`, or `nothing`.
function _first_found(find, xs)
    for x in xs
        found = find(x)
        isnothing(found) || return found
    end
    nothing
end
# The first assignment that stands inside an expression of the statement `x`, or `nothing`.
function _assignment_within(x)
    x isa Expr || return nothing
    if x.head in (:block, :kr_while, :local, :global, :const)
        return _first_found(_assignment_within, x.args)
    elseif x.head === :macrocall
        return _assignment_within(last(x.args))
    elseif x.head in (:if, :elseif, :while)
        found = _assignment_in(first(x.args))
        return isnothing(found) ? _first_found(_assignment_within, x.args[2:end]) : found
    elseif x.head === :for
        found = _first_found(range -> _assignment_in(last(range.args)), _loop_ranges(x))
        return isnothing(found) ? _assignment_within(last(x.args)) : found
    elseif x.head === :kr_call
        return _first_found(_assignment_in, Any[first(x.args)..., x.args[2]])
    elseif x.head === :kr_beside
        return _assignment_within(first(x.args))
    end
    _is_assignment(x) ? _first_found(_assignment_in, x.args) : _assignment_in(x)
end
_loop_ranges(x) = filter(a -> Meta.isexpr(a, :(=), 2), Meta.isexpr(first(x.args), :block) ? first(x.args).args : x.args[1:1])
# The same for the expression `x`. `own` are the names that a function, a generator, a loop or a `let` around it binds:
# an assignment to one of them is no write to a name of the method.
function _assignment_in(x, own=Symbol[])
    x isa Expr && x.head !== :quote || return nothing
    x.head === :kr_record && return _first_found(field -> _assignment_in(last(field), own), x.args)
    # `(a=1, b=2)` is a named tuple.
    x.head === :tuple && return _first_found(a -> _assignment_in(Meta.isexpr(a, :(=), 2) ? last(a.args) : a, own), x.args)
    _is_assignment(x) && !_is_function(x) && !_assigns_own(first(x.args), own) && return x
    _first_found(((part, names),) -> _assignment_in(part, names), _parts_with_names(x, own))
end
# The parts of the expression `x` in Julia's order, each with the names that are bound where it stands: `own`, which are
# those around `x`, and what a function, a generator, a loop, a `let` or a line `g(a) = ...` of a block binds for it.
function _parts_with_names(x::Expr, own::Vector{Symbol})
    if _is_function(x)
        header = _kr_signature_call(first(x.args))
        names = _bound_names!(copy(own), Meta.isexpr(header, :call) ? Expr(:tuple, header.args...) : header)
        return Any[(part, names) for part in Any[_header_defaults(header); last(x.args)]]
    elseif x.head === :generator
        term, condition, _, ranges = _generator_parts(x)
        names = [own; _generator_names(x)]
        return Any[Any[(range, own) for range in ranges]; (term, names); (condition, names)]
    elseif x.head === :for
        ranges = _loop_ranges(x)
        names = foldl((names, range) -> _bound_names!(names, first(range.args)), ranges; init=copy(own))
        return Any[Any[(last(range.args), own) for range in ranges]; (last(x.args), names)]
    elseif x.head === :let
        parts, names = Any[], copy(own)
        for line in _let_lines(x)
            bound = Meta.isexpr(line, :(=), 2) || _is_function(line)
            bound && push!(parts, (_is_function(line) ? line : last(line.args), names))
            names = append!(copy(names), _let_targets(line))
        end
        return push!(parts, (x.args[2], append!(copy(names), _let_locals(x))))
    elseif x.head === :block
        # `g(a) = ...` gives the lines from there on a `g`.
        parts, names = Any[], own
        for line in x.args
            _defines(line) && (names = append!(copy(names), _let_targets(line)))
            push!(parts, (line, names))
        end
        return parts
    end
    Any[(part, own) for part in x.args]
end
_binds_names(x::Expr) = _is_function(x) || x.head in (:generator, :for, :let) || x.head === :block && any(_defines, x.args)
_defines(line) = _is_function(line) && line.head !== :->
# Whether `x` reads one of `names`. A field of another name, as `n` in `q.n`, is none of them, and neither is the name of
# a keyword or of a field, as `n` in `f(u; n=u)` and `(n=u,)`.
function _reads_any(x, names)
    x isa Symbol && return x in names
    x isa Expr || return false
    any(a -> _reads_any(x.head === :tuple && Meta.isexpr(a, :(=), 2) ? last(a.args) : a, names), x.head === :kw ? x.args[2:end] : x.args)
end
function _assigns_own(target, own)
    target isa Symbol && return target in own
    target isa Expr || return false
    target.head in (:tuple, :parameters) && return all(a -> _assigns_own(a, own), target.args)
    target.head in (:., :ref, :(::), :...) && _assigns_own(first(target.args), own)
end
const _ASSIGN_BEFORE = "write it before the line that uses the value"

# ---- Whole methods -------------------------------------------------------

# Drop the assignments of compiler flags that nothing reads.
function _read_names!(names, x)
    x isa Symbol && push!(names, x)
    x isa Expr || return names
    if x.head === :(=) && x.args[1] isa Symbol
        _read_names!(names, x.args[2])
    elseif x.head === :kr_call
        _read_names!(names, x.args[2])
    elseif x.head === :kr_record
        foreach(p -> _read_names!(names, last(p)), x.args)
    elseif x.head === :kr_beside
        _read_names!(names, first(x.args))
    else
        foreach(a -> _read_names!(names, a), x.args)
    end
    names
end
function _drop_unread(x, flags)
    x isa Expr || return x
    x.head === :block || return Expr(x.head, (_drop_unread(a, flags) for a in x.args)...)
    kept = Any[_drop_unread(a, flags) for a in x.args
        if !(Meta.isexpr(a, :(=)) && a.args[1] in flags && a.args[2] isa Bool)]
    _block(kept)
end

# `layered` names the methods that a layer puts in place of a routine, each
# written `state.routine(...) = ...`. In the text of such a method `next(...)`
# calls the routine it replaces, which may write (kernel_extensions.jl). In
# every other method `next` is a name as any other.
function _pure_methods(defs, layered=())
    names = Set{Symbol}(first(first(d.args).args) for d in defs)
    pure = copy(names)
    # A draw advances its generator.
    writes(x) = x isa Expr && x.head ∉ (:->, :generator) && (x.head in (:(=), :.=) || haskey(_kr_updates, x.head) ||
        (x.head === :call && first(x.args) isa Symbol && first(x.args) ∉ pure &&
            (first(x.args) in names || endswith(String(first(x.args)), "!") ||
                (first(x.args) in _DRAW_FUNCTIONS && length(x.args) >= 2))) || any(writes, x.args))
    passes_on(d) = first(first(d.args).args) in layered && _kr_calls_next(last(d.args))
    while true
        impure = [first(first(d.args).args) for d in defs
            if first(first(d.args).args) in pure && (writes(last(d.args)) || passes_on(d))]
        isempty(impure) && return names, pure
        setdiff!(pure, impure)
    end
end

"""
    _lower_method(caller, name, formals, body; methods, pure)

Rewrite an update body. Returns the new body, the names it returns, the
private names it added, those of them that `_hold!` made, those of these that
hold a name, and for a body with `===` or `!==` the names it added with what the
author wrote in their place. `reserved` holds names the pass must not add again:
those of the same update's other parts, such as the defaults of its arguments.
"""
function _lower_method(caller, name, formals, body; methods=Set{Symbol}(), pure=Set{Symbol}(), reserved=Symbol[],
        state=_StateTexts())
    used = union!(_syntax_names!(Set{Symbol}(formals), body), reserved)
    s = _SyntaxScope(caller, formals; methods, pure, used, state)
    identity = _holds_identity(body)
    _check_guards(body)
    body = _mark_draws(s, body)
    named_update = endswith(String(name), "!")
    statements = _implicit_return(s, _statements(_lower_comprehensions(s, body)), named_update)
    found = _collect_returns!(Vector{Any}[], _block(statements))
    if !isempty(found)
        arity = length(first(found))
        all(r -> length(r) == arity, found) || throw(ArgumentError("every `return` of $name must return the same number of values"))
        for i in 1:arity
            values = unique(Any[r[i] for r in found])
            v = only(first(values, 1))
            # A name that every `return` gives is its own result, unless a later value of a `return` has a step:
            # the result is then what the name held before that step.
            keep = length(values) == 1 && v isa Symbol && v ∉ s.results &&
                !any(r -> any(b -> _writes_state(s, b), r[i+1:end]), found)
            push!(s.results, keep ? v : _fresh!(s, :result))
        end
    end
    out = Any[]
    exits = _lower_statements!(s, out, statements, nothing)
    if !isempty(s.results) && exits.falls && exits.leaves
        throw(ArgumentError("$name returns a value on some paths only; end it with `return ...`"))
    end
    isnothing(s.returned[]) || pushfirst!(out, Expr(:(=), s.returned[], false))
    flags = [n for n in s.fresh if n ∉ s.results]
    lowered = _block(out)
    while true
        unread = Set{Symbol}(setdiff(flags, _read_names!(Set{Symbol}(), lowered)))
        next = _drop_unread(lowered, unread)
        next == lowered && break
        lowered = next
    end
    inner = _assignment_within(lowered)
    isnothing(inner) || _refuse("the assignment `$(_text_said(_with_texts(s.written, inner)))` inside an expression",
        "$_ASSIGN_BEFORE, as a statement of its own. One in an arm of `c ? a : b` goes into an arm of `if c ... else ... end`")
    lowered, Tuple(s.results), Tuple(s.fresh), Tuple(s.early), Tuple(s.kept),
        identity ? collect(Pair{Symbol,Any}, s.written) : Pair{Symbol,Any}[]
end
