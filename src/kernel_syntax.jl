# Ordinary Julia in an update body, rewritten to the few statements that
# `_kr_block` compiles: assignments, calls of update methods, `if`, `while` and
# counted loops. The pass moves expressions only. It evaluates nothing, and a
# body that already uses those statements comes back as it was written.
#
# The private forms carry what Julia's syntax has no head for:
#   Expr(:kr_call, targets, call, cell, lookup)  assign the values a method returns. A cell checks for writes.
#                                       With lookup, the first argument decides between a method and a function.
#   Expr(:kr_cells, generator, paths, numbers)  compute the requested fields together
#   Expr(:kr_collect, value, index, range, axis, number)  store one result of this round
#   Expr(:kr_gathered, cell)            the values that the name `cell` had in the parts of the loop over `zip` before
#                                       it, as a tuple (`_map_list!`)
#   Expr(:kr_beside, statement, asked, said)
#                                       the statement of a step, with what the build is
#                                       asked of the names that stand before the step in
#                                       one expression (`_asked_beside`), and the step in
#                                       the words of a refusal
#   Expr(:kr_while, test, flag, body)   run `test` before each check of `flag`
#   Expr(:kr_record, name => value...)  a named tuple; `nothing => r` splats `r`, and a `_CopiedField` is `name=copy(value)`
#   Expr(:kr_map, cell, arguments, ranks, results, numbers)
#                                       a kernel at every slice of a last axis
#   Expr(:kr_unheld, statements, names, heads)
#                                       steps, the names read before them that the pass took for the module's, and
#                                       those among them that stand in the head of a call
#   Expr(:kr_picks, index, part, said)  before the statement `said`, which writes into `part`, a `values[index]`
#   Expr(:kr_told, call, name, part, ways, value)  before `call` of an update, which is told `part` under `name`, a value
#                                       of its own that can be what a place of the text holds (`_value_ways`), or what a
#                                       call or a tuple hands on (`value`, `_asked_value`)
#   Expr(:kr_given, value, part, said)  before the statement `said`, which writes into `part`, the value of a call (`_ask_given`)

struct _SyntaxScope
    caller::Module
    formals::Set{Symbol}
    methods::Set{Symbol}          # methods of the enclosing state
    pure::Set{Symbol}             # those among them that write nothing
    given::Set{Symbol}            # names to which the text or its state gives a value, and their arguments
    used::Set{Symbol}             # names the author wrote
    fresh::Vector{Symbol}         # names this pass added; they are private locals
    early::Vector{Symbol}         # those among them that hold what a call reads before a later step (`_hold!`)
    made::Vector{Symbol}          # those among them that hold what an argument of a call made itself (`_method_call!`)
    kept::Vector{Symbol}          # those among `early` that hold a name where the text keeps a name (`_hold_name!`)
    results::Vector{Symbol}       # where `return` leaves its values
    returned::Base.RefValue{Union{Nothing,Symbol}}
    # For the words of a refusal: one of `fresh` => the expression whose value it holds, and a draw as this pass writes it =>
    # the author's call (`_made_text`, `_as_written`); the statement being lowered; and the last expressions of the method
    # that `_implicit_return` made a `return` (`_Authored`).
    texts::Dict{Any,Any}
    said::Base.RefValue{Union{Nothing,Expr}}
    ends::IdDict{Any,Expr}
    state::Any                    # the methods and equations of the enclosing state as they are written (`_StateTexts`)
    arguments::Vector{Symbol}     # `formals` in their order
    beside::Vector{Any}           # the names before the step that is being lowered of which the build can be asked
    before::Dict{Symbol,Vector{Any}}   # the steps that one of `early` was held before
    within::Vector{Pair{Any,Bool}}     # the arms around the part of an operand that is read, for `_arm_by_arm`
    unheld::Vector{Any}           # the names before a later step that `_hold!` left as they are, for `_ask_unheld!`
    outside::Set{Symbol}          # the names that the text knows outside of a `let` and a `do` block (`_names_outside`)
    entries::Set{Symbol}          # the names that the text gives the entries of its arguments (`_entries_given`)
end
_SyntaxScope(caller, formals; methods=Set{Symbol}(), pure=Set{Symbol}(), given=Set{Symbol}(formals), used=Set{Symbol}(),
        state=_StateTexts(), outside=Set{Symbol}(), entries=Set{Symbol}()) =
    _SyntaxScope(caller, Set{Symbol}(formals), methods, pure, given, used, Symbol[], Symbol[], Symbol[], Symbol[], Symbol[],
        Ref{Union{Nothing,Symbol}}(nothing), Dict{Any,Any}(), Ref{Union{Nothing,Expr}}(nothing), IdDict{Any,Expr}(), state,
        collect(Symbol, formals), Any[], Dict{Symbol,Vector{Any}}(), Pair{Any,Bool}[], Any[], outside, entries)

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

function _fresh!(used::Set{Symbol}, stem::Symbol)
    name, i = stem, 1
    while name in used
        i += 1
        name = Symbol(stem, "_", i)
    end
    push!(used, name)
    name
end
function _fresh!(s::_SyntaxScope, stem::Symbol)
    name = _fresh!(s.used, stem)
    push!(s.fresh, name)
    name
end

_refuse(what, instead) = throw(ArgumentError(_local_words("a kernel update cannot use $what; $instead")))

const _KERNEL_CONSTANTS = (:Inf, :NaN, :π, :nothing, :missing, Symbol(":"))
# In a subscript Julia binds `begin` and `end` to the indexed dimension.
_kernel_literal(x) = x in _KERNEL_CONSTANTS || x in (:begin, :end)
_is_dotted_name(x) = (x isa Symbol && x ∉ _KERNEL_CONSTANTS) || (Meta.isexpr(x, :., 2) && x.args[2] isa QuoteNode && _is_dotted_name(x.args[1]))
_strip_block(x) = Meta.isexpr(x, :block) && count(a -> !(a isa LineNumberNode), x.args) == 1 ?
    _strip_block(only(filter(a -> !(a isa LineNumberNode), x.args))) : x
# The statements of a body, of an arm or of a loop. A `begin ... end` that stands among them is read as its own
# statements in its place, at any depth: a block opens no scope in Julia, so the text means the same with it and
# without it. A body that is filled with a quoted block, as in `@eval @kernel name(x) = $BLOCK`, arrives with the
# block inside the block of the body. Whoever looks for something among the statements of a body asks here: the
# methods and the equations of a state (`@kernel`), the last expression that is a method's value (`_implicit_return`),
# and what follows a `return` under an `if` (`_lower_statements!`). A block without a statement stays as it is.
_statements(x) = Meta.isexpr(x, :block) ? _open_blocks!(Any[], x.args) : Any[x]
function _open_blocks!(out, xs)
    for x in xs
        Meta.isexpr(x, :block) && any(a -> !(a isa LineNumberNode), x.args) ? _open_blocks!(out, x.args) : push!(out, x)
    end
    out
end
_block(xs) = Expr(:block, xs...)

const _COPIES = (:copy!, :copy!!, :copyto!)
# A function or a type of the module. A name that the text or its state gives a value is a quantity, whatever the
# module has under that name: Base alone has a function `position`, `count`, `first`, `last` and `step`.
_is_function_name(s, x) = x isa Symbol && x ∉ s.given && isdefined(s.caller, x) && getglobal(s.caller, x) isa Union{Function,Type}
# Julia's reductions that can take a function first, as `sum(abs2, v)` does.
const _REDUCTIONS = (:sum, :prod, :maximum, :minimum, :all, :any)
# Where in `args`, the arguments of a call of `f`, the name stands that a reduction can take as its function, or `nothing`.
# The function is the first argument by position, and another follows it. Julia's parser puts what stands after a `;` before
# all of them: `sum(abs2, v; init=0.0)` has its keywords first, `sum(abs2, v, init=0.0)` last.
function _reduced_by(f, args)
    f in _REDUCTIONS || return nothing
    placed = findall(a -> !Meta.isexpr(a,(:parameters,:kw)),args)
    length(placed) >= 2 && args[first(placed)] isa Symbol ? first(placed) : nothing
end
# The same where the name is a function of the module `caller` too, so that the text means that function by it.
function _reduced_function(f, args, caller::Module)
    at = _reduced_by(f, args)
    isnothing(at) || !(isdefined(caller, args[at]) && getglobal(caller, args[at]) isa Function) ? nothing : at
end

# The names to which the text `x` gives a value: `a`, `a, b`, `(; a, b)`, the `a` of `a[i]` and of `a.b`, and the
# variables of its loops.
function _given_names!(names, x)
    x isa Expr && x.head ∉ (:->, :generator, :quote) || return names
    (x.head in (:(=), :.=) || haskey(_kr_updates, x.head)) && _target_names!(names, first(x.args))
    foreach(a -> _given_names!(names, a), x.args)
    names
end
function _target_names!(names, t)
    t isa Symbol && t !== :_ && push!(names, t)
    Meta.isexpr(t, (:., :ref)) && _target_names!(names, first(t.args))
    Meta.isexpr(t, (:tuple, :parameters)) && foreach(a -> _target_names!(names, a), t.args)
    names
end

# ---- What a refusal says -------------------------------------------------

# An assignment that this pass makes of a part of a statement is none of the author's, and a refusal of it says what the
# author wrote. This stands in front of such an assignment, or of an `if` whose condition is not as written. It is no
# expression, so a walk over the body goes past it as past a line number, and `_kr_block` alone reads it.
#
# `said` is `Expr(:kr_arm, written, arm, made...)`: the author's statement, or the condition or the range that is
# lowered; the arm of a choice in it that the assignment is, or nothing; and `name = expression` for each name of this
# pass in the assignment, with what the author wrote there.
struct _Authored
    said::Expr
end
# This stands in front of the line that begins a round of a loop with a part of what the loop goes over, as `el = M[:, k]`
# for `el in eachcol(M)` and `x = v[k]` for `x in v`. No expression either. The line gives `name` a part of `of`, which the
# text calls `said`. `kind` is `:eachcol`, `:eachrow`, or `:entries` for any other loop. With `back` the line is none of the
# author's: `M[:, k] = el` after a line that writes into `el` (`_write_back`).
struct _RoundLine
    kind::Symbol
    name::Any
    of::Any
    said::Any
    back::Bool
end
# What stands between the statements of a lowered body and is none.
const _BESIDE_LINES = Union{LineNumberNode,_Authored,_RoundLine}

# `x` as the author wrote it: without the names and the draws of this pass.
function _as_written(s, x)
    x isa Symbol && return haskey(s.texts, x) ? _as_written(s, s.texts[x]) : x
    x isa Expr || return x
    x.head === :call && first(x.args) in values(_DRAW_METHODS) && haskey(s.texts, x) && (x = s.texts[x])
    Expr(x.head, Any[_as_written(s, a) for a in x.args]...)
end
function _names_made!(made, s, x)
    x isa Symbol && haskey(s.texts, x) && push!(made, Expr(:(=), x, _as_written(s, x)))
    x isa Expr && foreach(a -> _names_made!(made, s, a), x.args)
    made
end
# `built` is about to be a statement, and `computed` is the part of it that is computed. A number is refused for nothing,
# and a flag too, which is a condition by its name (`_branch!`). A name can be: where it holds one value, a name that
# holds a named tuple does not take it. `names` is the part whose names of this pass a refusal can show, and `made` is
# what the author wrote for one that `texts` does not have.
function _tell_written!(s, out, built, computed=built, made...; names=computed)
    said = s.said[]
    (isnothing(said) || !(computed isa Union{Expr,Symbol})) && return
    written, arm = _as_written(s, said.args[1]), said.args[2]
    isnothing(arm) && written == built && return
    push!(out, _Authored(Expr(:kr_arm, written, _as_written(s, arm), _names_made!(Any[], s, names)..., made...)))
end
_assign!(s, out, lhs, rhs, made...) = _by_maps!(s, out, rhs) do out, rhs
    built = Expr(:(=), lhs, rhs)
    _tell_written!(s, out, built, rhs, made...)
    push!(out, built)
end
# Make the statement `f(out, rhs)`, with the calls of `map` in `rhs` over tuples written out (`_maps_names`). `kept` are those
# that stay as they are: a list, since a tuple would be of another type in each call of this method by itself.
function _by_maps!(f, s, out, rhs, kept::Vector{Any}=Any[])
    mapped = _maps_names(s, rhs, kept)
    isnothing(mapped) && return f(out, rhs)
    each, whole = Any[], Any[]
    cells = _map_list!(s, each, _with_header(s, mapped))
    _by_maps!(f, s, each, _replace_node(rhs, mapped, cells), kept)
    _by_maps!(f, s, whole, rhs, Any[kept..., mapped])
    push!(out, Expr(:if, Expr(:call, _ALL_LISTS, mapped.args[3:end]...), _block(each), _block(whole)))
end

# The first call in `x` such as `map(at -> at.y, points)` or `map(zero, xs)`, whose function calls no method, over names and
# outside of what binds names or may not run. Where each list is a tuple of known length, the build writes the call out for
# each entry (`_map_list!`), and so knows the parts of the result. Over an array it stays a part of its equation. Which of
# the two it is, the text does not say: the build chooses (`_static_lists`).
function _maps_names(s, @nospecialize(x), kept::Vector{Any})
    x isa Expr && x.head in _ALWAYS_COMPUTED && !any(k -> k === x, kept) || return nothing
    if x.head === :call && first(x.args) === :map && length(x.args) >= 3 && all(_is_dotted_name, x.args[3:end])
        f, n = x.args[2], length(x.args) - 2
        _is_dotted_name(f) && return x
        if Meta.isexpr(f, :->, 2)
            header, cell = first(f.args), _strip_block(last(f.args))
            names = Meta.isexpr(header, :tuple) ? header.args : Any[header]
            length(names) == n && all(a -> a isa Symbol, names) && !Meta.isexpr(cell, :block) && isnothing(_assignment_in(cell)) &&
                return x
        end
        return nothing
    end
    _first_found(a -> _maps_names(s, a, kept), x.args)
end
const _ALWAYS_COMPUTED = (:call, :tuple, :parameters, :kw, :..., :ref, :., :vect, :vcat, :hcat, :row)
# `map(f, xs)` with a name `f`, as `map(x -> f(x), xs)`.
function _with_header(s, x)
    f = x.args[2]
    Meta.isexpr(f, :->) && return x
    names = Symbol[_fresh!(s, :part) for _ in x.args[3:end]]
    Expr(:call, :map, Expr(:->, Expr(:tuple, names...), Expr(:call, f, names...)), x.args[3:end]...)
end
_all_lists(xs...) = all(x -> x isa Tuple, xs)
const _ALL_LISTS = GlobalRef(@__MODULE__, :_all_lists)
function _branch!(s, out, condition, arms...)
    condition isa Symbol || _tell_written!(s, out, _condition_said(condition), condition)
    push!(out, Expr(:if, condition, arms...))
end
# A condition is said without the `!` in front, as `_kr_block` builds its test.
_condition_said(c) = (c = _strip_block(c); Meta.isexpr(c, :call, 2) && c.args[1] === :! ? c.args[2] : c)
_said_alone(x) = Expr(:kr_arm, x, nothing)

# Lower the arm of a choice whose value `f` takes. An arm of one expression is said as the arm of the statement, also
# one inside another arm. One of several statements has its value on a line of its own, which is said by itself. With
# `whole` the arm is one value, also where it is a block with a function in it.
function _in_arm!(f, s, arm; whole=false)
    body = Any[]
    statements = whole ? Any[arm] : _statements(arm)
    _lower_statements!(s, body, statements[1:end-1], nothing)
    before, value = s.said[], statements[end]
    alone = count(x -> !(x isa LineNumberNode), statements) == 1
    shown = Meta.isexpr(value, :elseif) ? Expr(:if, value.args...) : value
    s.said[] = alone && !isnothing(before) ? Expr(:kr_arm, first(before.args), shown) : _said_alone(shown)
    f(body, value)
    s.said[] = before
    _block(body)
end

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

# `x` with each draw as the author writes it.
function _as_drawn(x)
    x isa Expr && x.head ∉ (:quote, :inert) || return x
    args = Any[_as_drawn(a) for a in x.args]
    x.head === :call && first(args) in values(_DRAW_METHODS) || return Expr(x.head, args...)
    put(a) = a === :rng ? args[2] : a in (:x, :n) ? args[3] : a isa Expr ? Expr(a.head, Any[put(b) for b in a.args]...) : a
    put(Meta.parse(String(first(args))))
end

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
    call = _draw_call(s, x)
    s.texts[call] = x
    call
end

# A name that ends in `!` names an update. An operator does not: `!done` and
# `.!flags` negate.
_names_update(name::Symbol) = Base.isidentifier(name) && endswith(String(name), "!")

"""Is `name(...)` a call of an update method, rather than of an ordinary Julia function?"""
function _is_method(s::_SyntaxScope, name, formals=s.formals)
    name isa Symbol || return false
    name in s.methods && return true
    name in values(_DRAW_METHODS) && return true
    name in _COPIES && return false
    isdefined(s.caller, name) && name ∉ formals && return getglobal(s.caller, name) isa _KernelRoutine
    _names_update(name)
end
# A state can hold another state without declaring any of its methods itself.
# Its equation can also make an ordinary value. Only the build knows which.
# A function of the module keeps its ordinary lowering. The build checks
# for a collision there too (`_kernel_operand`).
function _may_call_member(s, x)
    name = first(x.args)
    name isa Symbol && name ∉ s.formals && !isdefined(s.caller, name) && Base.isidentifier(name) || return false
    receiver = _call_receiver(x)
    _is_dotted_name(receiver) || return false
    root = _kr_root(receiver)
    (root in s.formals || root in s.entries) && return _method_of_a_state(s.caller, name)
    root in s.state.held || return false
    # A phase point has fields but no methods. In particular a binding
    # applied to `p.position` stays in the expression that called it.
    eq = get(s.state.computed, root, nothing)
    !(Meta.isexpr(eq, :call) && first(eq.args) isa Symbol &&
        _named_there(s.caller, first(eq.args)) isa ReactiveKernels.KernelSpec)
end
_is_method_call(s, x) = Meta.isexpr(x, :call) && (_is_method(s, first(x.args)) || _may_call_member(s, x))
_broadcasts_method(s, x) = Meta.isexpr(x, :., 2) && Meta.isexpr(last(x.args), :tuple) && _is_method(s, first(x.args))
# `rows[i].moment`: a field of one entry of a bank, or of a record of arrays.
_is_entry_field(x) = Meta.isexpr(x, :., 2) && x.args[2] isa QuoteNode && Meta.isexpr(x.args[1], :ref, 2)
# Does `x` hold a step of its own: a method call, the read of an entry's field, or a choice that the build decides with
# an assignment in an arm?
_holds_step(s, x) = _holds_call(s, x) || _holds_assigning_choice(x)
function _holds_call(s, x)
    x isa Expr || return false
    x.head === :-> && return false
    _is_method_call(s, x) || _broadcasts_method(s, x) || _is_entry_field(x) || _maps_method(s, x) ||
        any(a -> _holds_call(s, a), x.args)
end
# `map(part -> method(part), parts)`. A method runs as a statement, so the build writes one for each part (`_map_list!`).
# So it does where the function only reads fields of states that this one holds as a list: an equation takes no state.
_maps_method(s, x) = Meta.isexpr(x, :call) && length(x.args) >= 3 && first(x.args) === :map &&
    Meta.isexpr(x.args[2], :->, 2) &&
    (_holds_call(s, last(x.args[2].args)) || any(list -> list isa Symbol && list ∉ s.formals && list in s.state.held, x.args[3:end]))
# The arms of such a choice are statements in front of the line (`_lower_choices!`). Every other assignment that stays in
# an expression is refused.
_holds_assigning_choice(x) = x isa Expr && !_binds_within(x) && x.head ∉ _KEEPS_CHOICES &&
    (_is_build_choice(x) && any(arm -> !isnothing(_assignment_in(arm)), x.args[2:3]) || any(_holds_assigning_choice, x.args))
# The names that a text knows outside of a `let` and a `do` block: those of its state, its arguments, what it assigns there
# and the variables of its loops.
_names_outside(fields, formals, body) =
    union!(_assigned_outside!(union!(Set{Symbol}(formals), fields), body), keys(_loop_names!(Dict{Symbol,Int}(), body)))
_writes_state(s, x) = _calls_writer(s, x) || !isnothing(_assignment_in(x))
_calls_writer(s, x) = x isa Expr && x.head !== :-> &&
    ((_is_method_call(s, x) && first(x.args) ∉ s.pure) || any(a -> _calls_writer(s, a), x.args))
# Can the call `x` run a method that draws, though it has the name of one of this state's that changes nothing? On a
# state that this one holds, `peek(gate)` runs that state's `peek` (`_kernel_callee`). So can a method whose text has
# such a call. The statements keep the order that they have for the state's own method, and the build, which knows the
# method, refuses the text where that order gives another value than Julia's (`_note_late!`, `_late_beside`).
_can_run_held(s, x, formals=s.formals) = first(x.args) in s.pure &&
    (first(x.args) in s.state.on_held || _can_be_on_held(x, formals, s.state.held) || _call_receiver(x) in s.entries)
_holds_held_call(s, x) = x isa Expr && x.head !== :-> &&
    (_is_method_call(s, x) && _can_run_held(s, x) || any(a -> _holds_held_call(s, a), x.args))
# The first positional argument, also when the call has keywords.
_first_positional(args, start=1) = findnext(a -> !Meta.isexpr(a, (:parameters, :kw)), args, start)
function _call_receiver(x)
    i = _first_positional(x.args, 2)
    isnothing(i) ? nothing : x.args[i]
end
# Can the first argument of the call `x` be a state that this one holds? So it is with a name that an equation gives a
# state (`held`), with an argument of the method or the name of an entry of one (`_entries_given`), and with a field, as in
# `peek(m.inner)`. An input of the state is none by its own name, and neither is a value that the method computes.
function _can_be_on_held(x, formals, held)
    a = _call_receiver(x)
    a isa Symbol ? a in formals || a in held : _is_dotted_name(a)
end

# ---- What a function `f!` is given ---------------------------------------

# Julia lets `f!` write into an array that the statement made itself, as the copy in `sort!(copy(x))`. The front end
# takes parts out of a statement and gives them names: this pass a draw, the value of a method, what is read before a
# step and a choice that the build decides, and `_kr_assign` the calls of a right side. An equation reads such a name
# as an input, and ReactiveKernels refuses a kernel that writes into one. So `f!` is given `_own_value(name)`: an array
# in a copy, a tuple or an array of arrays with a copy of each, and any other value as it is. The refusals of this package
# leave the call out (`_without_own_values`). That of ReactiveKernels for a write shows it, beside the names of the parts.
#
# A name of the text gets no copy. `sort!(x)` writes into the quantity `x`, and stays refused. Both follow what
# ReactiveKernels takes for a write into a name (its `src/statement_writes.jl`).
@traceable _own_value(x) = x
@traceable _own_value(x::AbstractArray) = copy(x)
@traceable _own_value(x::AbstractArray{<:Union{AbstractArray,Tuple,NamedTuple}}) = map(_own_value, x)
@traceable _own_value(x::Union{Tuple,NamedTuple}) = map(_own_value, x)
# In an update a name of a line has its value anew each time the line runs. In an equation of a state it is a quantity,
# which the next value of the equation reads again. So there `f!` is given `_own_quantity(name)`: a copy of any value that
# can hold an array, as the factor in `lowrankupdate!(cholesky(A), v)`.
@traceable _own_quantity(x) = deepcopy(x)
@traceable _own_quantity(x::Union{Number,Symbol,AbstractString,Nothing}) = x
@traceable _own_quantity(x::AbstractArray{<:Number}) = copy(x)
@traceable _own_quantity(x::AbstractArray{<:Union{AbstractArray,Tuple,NamedTuple}}) = map(_own_quantity, x)
@traceable _own_quantity(x::Union{Tuple,NamedTuple}) = map(_own_quantity, x)
const _OWN_VALUE = GlobalRef(@__MODULE__, :_own_value)
const _OWN_QUANTITY = GlobalRef(@__MODULE__, :_own_quantity)

# The name of a function that is called by its name, as `f` or `M.f`; or what stands there instead.
_called_name(f) = f isa GlobalRef ? f.name : Meta.isexpr(f, :., 2) && f.args[2] isa QuoteNode ? f.args[2].value : f
_is_writing_name(f) = (name = _called_name(f); name isa Symbol && name ∉ (:!, :.!) && endswith(String(name), "!"))
# Does the call with the parts `args`, the function first, write into an argument? `f!(a)` does by Julia's convention. So
# does a call of another function that writes, as `(v -> maximum(f!(v)))(a)`, and one that is handed such a function at any
# place, as `map(f!, a)`, `a |> f!` and `mapreduce(g, (u, v) -> u .+= v, a)`.
_writes_arguments(args, caller) = any(a -> _writes_given(a, caller), args)
# Whether the value of `f` can be a function that writes into what it is given: `f!`, `v -> maximum(f!(v))`, `sum ∘ f!`.
function _writes_given(f, caller)
    _is_writing_name(f) && return true
    f isa Expr && f.head ∉ (:quote, :inert) || return false
    again(x) = _writes_given(x, caller)
    f.head === :do && return again(_do_as_call(f))
    f.head in (:->, :function) && return _can_write(last(f.args), caller) || again(last(f.args))
    f.head === :call || _is_dotted_call(f) || return any(again, f.args)
    # The function that a call names is called there. One that the call is given can come back from it. But of a function that
    # Julia's `sum`, `map` and the like are given, only what it returns comes back.
    returned(g) = Meta.isexpr(g, (:->, :function)) ? again(last(g.args)) :
        !(_is_writing_name(g) || (Meta.isexpr(g, :call) && _julias_name(first(g.args), caller) === :∘)) && again(g)
    given = _given_in(f)
    called = _called_places(_julias_name(first(f.args), caller), given)
    any(((i, a),) -> i in called ? returned(a) : again(a), enumerate(given))
end
# Which of the arguments `given` Julia's function `name` calls, without ever handing them on.
function _called_places(name, given)
    places = findall(!_is_keyword, given)
    name === :|> ? last(places, 1) : first(places, name in _MAP_REDUCING ? 2 : name in _CALLING ? 1 : 0)
end
# Whether `x` has a write in it, or a call that is handed a function that writes.
_can_write(x, caller) = x isa Expr && x.head ∉ (:quote, :inert, :kr_gives) && (_is_write(x) ||
    (x.head in (:call, :.) && _writes_arguments(x.args[2:end], caller)) || any(a -> _can_write(a, caller), x.args))
_has_write(x) = x isa Expr && x.head !== :kr_gives && (_is_write(x) || any(_has_write, x.args))
_is_write(x) = x.head in (:call, :.) ? _is_writing_name(first(x.args)) :
    (x.head in (:(=), :.=) || haskey(_kr_updates, x.head)) &&
        (startswith(String(x.head), ".") || any(a -> Meta.isexpr(a, (:ref, :.)), _targets(first(x.args))))
# What `a = ...` and `(a, b[1]) = ...` write to.
_targets(x) = Meta.isexpr(x, :tuple) ? x.args : Any[x]
# `x` where whatever it writes into one of the names `made` goes into a value of its own by the function `own`. First what
# its calls `f!` are given (`_own_given`). A name of `made` that is written into after that has another name in `x`, as
# `made_1` in `let a = made_1; a[1] = 0.0; sum(a) end`, or stands in the argument of a function that `x` defines. It stands
# where the author wrote what makes the value, so each such place gives a value of its own (`_own_places`). An array of the
# state that `made_1` can be, as for `identity(y)`, has been asked for by then (`_ask_given`).
function _own_writes(x, made, caller, own=_OWN_VALUE)
    given = _own_given(x, made, caller, own)
    _has_write(given) || return given
    written = _written_names(given, caller, made)
    isempty(written) ? given : _own_places(given, written, own)
end
# `x` with `own(n)` for each name `n` of `written`, or `own(n.a)` for a field of one, but not where the text writes
# `n[1] = b` itself.
function _own_places(x, written, own)
    _is_dotted_name(x) && return _kr_root(x) in written ? Expr(:call, own, x) : x
    x isa Expr && x.head ∉ (:quote, :inert) && !_is_own_value(x) || return x
    Expr(x.head, Any[i == 1 && _writes_left(x) ? a : _own_places(a, written, own) for (i, a) in enumerate(x.args)]...)
end
# `x` with its calls that write into an argument, where each argument that is one of the names `made`, or is read from
# one, is a value of its own by the function `own`. Every argument is asked: `map!(f, a, b)` writes into its second. An
# anonymous function and a generator run more than once and hold no such name.
function _own_given(x, made, caller, own)
    x isa Expr && x.head ∉ (:quote, :inert, :macrocall, :->, :generator) || return x
    args = Any[_own_given(a, made, caller, own) for a in x.args]
    owned(given) = Any[_own_argument(a, made, caller, own) for a in given]
    if x.head === :do
        f, given... = first(args).args
        _writes_arguments(Any[f, last(args), given...], caller) && (args[1] = Expr(:call, f, owned(given)...))
    elseif x.head === :call
        _writes_arguments(args, caller) && (args = Any[first(args), owned(args[2:end])...])
    elseif _is_dotted_call(x)
        given = last(args).args
        _writes_arguments(Any[first(args), given...], caller) && (args[2] = Expr(:tuple, owned(given)...))
    end
    Expr(x.head, args...)
end
# Functions whose value is a view of an argument, or that argument: a write into the one is a write into the other.
const _VIEWS = (:view, :reshape, :vec, :transpose, :adjoint, :parent, :identity, :selectdim, :eachcol, :eachrow,
    :eachslice, :PermutedDimsArray, :reinterpret, :Transpose, :Adjoint, :Symmetric, :Hermitian, :Diagonal,
    :LowerTriangular, :UpperTriangular, :UnitLowerTriangular, :UnitUpperTriangular)
# Which part of `x` is what `x` is a view of, as the second of `vec(a)`; nothing where `x` is no view. The function has to be
# Julia's own in the module `caller`. Without `caller` its name alone counts, as for ReactiveKernels.
function _viewed_place(x, caller=nothing)
    Meta.isexpr(x, (Symbol("'"), :(::))) && return 1
    Meta.isexpr(x, :call) || return nothing
    name = isnothing(caller) ? _called_name(first(x.args)) : _julias_name(first(x.args), caller)
    name in _VIEWS || return nothing
    # The array follows a type in `reinterpret(T, a)`.
    find = name === :reinterpret ? findlast : findfirst
    place = find(a -> !Meta.isexpr(a, (:parameters, :kw)), x.args[2:end])
    isnothing(place) ? nothing : place + 1
end
# `a` with `change` made of each part that its value can be, hold or share memory with: `vec(change(x))` for `vec(x)`,
# `(change(x), change(y))[1]` for `(x, y)[1]`, and `f(change(x))` for a function `f` that can hand on what it is given.
function _change_parts(change, a, caller)
    a isa Expr || return change(a)
    again(x) = _change_parts(change, x, caller)
    each(from) = Expr(a.head, Any[i < from ? x : again(x) for (i, x) in enumerate(a.args)]...)
    place = _viewed_place(a, caller)
    if _is_own_value(a)
        change(a)
    elseif !isnothing(place)
        Expr(a.head, Any[i == place ? again(x) : x for (i, x) in enumerate(a.args)]...)
    elseif a.head in (:tuple, :vect, :parameters, :..., :block, :let, :if, :elseif, :&&, :||, :try)
        each(1)
    elseif a.head in (:kw, :(=))
        each(2)
    elseif a.head === :do
        f, given... = again(_do_as_call(a)).args
        deleteat!(given, Meta.isexpr(first(given), :parameters) ? 2 : 1)      # the function, which stands behind `; k`
        Expr(:do, Expr(:call, f, given...), last(a.args))
    elseif a.head === :call || _is_dotted_call(a)
        given = _given_in(a)
        # A call that writes was given values of its own.
        _writes_arguments(Any[first(a.args), given...], caller) && return a
        _can_hold_entries(a, caller) || _is_asked(a, caller) || return a
        a.head === :call ? each(2) : Expr(:., first(a.args), Expr(:tuple, map(again, given)...))
    elseif _is_typed_list(a, caller)
        each(2)
    elseif _is_read_from_name(a, caller)
        change(a)
    elseif a.head in (:., :ref, :kr_at)
        Expr(a.head, again(first(a.args)), a.args[2:end]...)
    else
        a
    end
end
# Whether `x` is a name, or a field or an entry of what a name holds, as `p.q[1]`.
_is_read_from_name(x, caller) = x isa Symbol || (Meta.isexpr(x, (:., :ref, :kr_at)) && !_is_dotted_call(x) &&
    !_is_typed_list(x, caller) && _is_read_from_name(first(x.args), caller))
_is_own_value(x) = Meta.isexpr(x, :call, 2) && first(x.args) in (_OWN_VALUE, _OWN_QUANTITY)
_own_argument(a, made, caller, own) = _change_parts(x -> _kr_root(x) in made ? Expr(:call, own, x) : x, a, caller)
# The argument as it was before, for a function of `bindings`, which is called and not written into an equation. An argument
# that is more than a name gets an equation of its own, so one that writes keeps the values that it writes into, as `v` in
# `f(let v = copy(w); v[1] = 0.0; sum(v) end)`.
_given_argument(a, caller) = _has_write(a) ? a : _change_parts(x -> _is_own_value(x) ? last(x.args) : x, a, caller)
_without_own_values(x) = !(x isa Expr) ? x : _is_own_value(x) ?
    _without_own_values(last(x.args)) : Expr(x.head, Any[_without_own_values(a) for a in x.args]...)

# The rewritten `body` of an update, in which `fresh` are the names that this pass added, and `counting` those that count
# a loop of the text. A name that holds what the text names, as `x` before the draw in `append!(x, randn(rng, length(x)))`,
# gets no copy, and the line is refused like `append!(x, y)`.
function _own_arguments(body, fresh, counting, known, caller, texts)
    named, chosen = Set{Symbol}(), Dict{Symbol,Vector{Any}}()
    function look(x)
        x isa Expr || return
        x.head === :for && Meta.isexpr(first(x.args), :(=)) && _syntax_names!(counting, first(first(x.args).args))
        if x.head === :(=) && first(x.args) in fresh && !_held_copy(last(x.args), get(texts, first(x.args), nothing), caller)
            value = _ValueNames(_spelled_out(last(x.args), caller), counting)
            all(n -> n in fresh && n ∉ named, value.names) || push!(named, first(x.args))
            fields = get!(Vector{Any}, chosen, first(x.args))
            append!(fields, value.fields)
            foreach(n -> append!(fields, copy(get(Vector{Any}, chosen, n))), value.names)
        end
        foreach(look, x.args)
    end
    look(body)
    isempty(fresh) && return body
    said = _values_said!(Dict{Symbol,Any}(), body, fresh, texts, caller)
    told(n) = haskey(said, n) ? (said[n], _value_ways(said[n], counting, known, caller), _asked_value(said[n], caller)) : nothing
    # A name that the pass made is no part of what the author wrote, on the left side either.
    shown(x) = _put_back(Meta.isexpr(x, :(=)) && haskey(said, first(x.args)) ? last(x.args) : x, said)
    _own_statements(body, setdiff(fresh, named), chosen, told, shown, caller)
end
# Before a later step a name holds `p` for the author's `copy(p)` (`_hold_lent!`). Its `text` has the copy: what the name
# holds is a value of its own.
_makes_copy(x, caller) = Meta.isexpr(x, :call, 2) && _julias_name(first(x.args), caller) in (:copy, :deepcopy)
_held_copy(x, text, caller) = _makes_copy(text, caller) && !_makes_copy(x, caller)
# The value of each name in `fresh`, in the author's words. Where the lowering put `argument = p` and `argument = q` into the
# branches of an `if`, that is `c ? p : q` again. `texts` has what the author wrote for a name (`_SyntaxScope`).
function _values_said!(said, x, fresh, texts, caller)
    x isa Expr || return said
    if x.head === :(=) && first(x.args) in fresh
        n, text = first(x.args), get(texts, first(x.args), nothing)
        value = _put_back(_record_copies(last(x.args), text, said, caller), said)
        said[n] = _held_copy(last(x.args), text, caller) ? Expr(:call, first(text.args), value) : value
    elseif x.head === :kr_call
        targets, call = x.args
        call = _as_drawn(_put_back(call, said))
        for (i, n) in enumerate(targets)
            n in fresh && (said[n] = length(targets) == 1 ? call : Expr(:ref, call, i))
        end
    elseif x.head === :if && length(x.args) == 3
        yes, no = (_values_said!(copy(said), x.args[i], fresh, _arm_texts(texts, x, i), caller) for i in 2:3)
        for n in union(keys(yes), keys(no))
            a, b = get(yes, n, nothing), get(no, n, nothing)
            said[n] = a == b || isnothing(b) ? a : isnothing(a) ? b : Expr(:if, _put_back(first(x.args), said), a, b)
        end
    else
        foreach(a -> _values_said!(said, a, fresh, texts, caller), x.args)
    end
    said
end
# The texts of the names in the arm `i` of the `if` statement `x`. The lowering writes the choice `n = c ? a : b` as such an
# `if`, in which both arms give `n` its value, and `texts` has the whole choice for `n`.
function _arm_texts(texts, x, i)
    split(n) = Meta.isexpr(texts[n], (:if, :elseif), 3) && all(a -> _gives_value(a, n), x.args[2:3])
    names = filter(split, collect(keys(texts)))
    isempty(names) ? texts : merge(texts, Dict{Symbol,Any}(n => _strip_block(texts[n].args[i]) for n in names))
end
_gives_value(x, n) = x isa Expr && ((x.head === :(=) && first(x.args) === n) || any(a -> _gives_value(a, n), x.args))
# The named tuple `x` with each `copy(p)` that its `text` gives a field. The lowering puts `p` there, since a new named
# tuple has a copy of what it is given, and before a later step a name that holds `p` (`_record_literal`). `said` has what
# such a name holds.
function _record_copies(x, text, said, caller)
    Meta.isexpr(x, :kr_record) && _is_record(text) || return x
    entries = Meta.isexpr(first(text.args), :parameters) ? first(text.args).args : text.args
    length(entries) == length(x.args) || return x
    given = Any[Meta.isexpr(e, :...) ? only(e.args) : last(_entry_pair(e)) for e in entries]
    copied(v, value) = _is_copy(caller, v) && last(v.args) == _put_back(value, said)
    Expr(:kr_record, (k => (copied(v, value) ? v : value) for ((k, value), v) in zip((x::Expr).args, given))...)
end
function _put_back(x, said)
    x isa Symbol && return get(said, x, x)
    x isa Expr && x.head ∉ (:quote, :inert) || return x
    x.head === :kr_record || return Expr(x.head, Any[_put_back(a, said) for a in x.args]...)
    entry((name, value)) = (value = _put_back(value, said); isnothing(name) ? Expr(:..., value) : Expr(:kw, name, value))
    Expr(:tuple, Expr(:parameters, map(entry, x.args)...))
end
# The places of the text that `x` can be, for each way that its choices can go: `p` where `c` holds and `q` where it does
# not, for `c ? p : q`. `known` are the names of quantities. An entry stays as it is written, `bank[i]`: it is a copy
# wherever it is read, and the build looks at what `bank` holds.
function _value_ways(x, counting, known, caller, conditions=())
    choice = _first_choice(x)
    if isnothing(choice)
        spelled = _spelled_out(x, caller, true)
        Meta.isexpr(x, :ref) && Meta.isexpr(spelled, :ref) &&
            return _is_dotted_name(first(spelled.args)) && _kr_root(spelled) in known ? Any[(conditions, Any[x])] : Any[]
        places = filter!(place -> _kr_root(place) in known, unique(_ValueNames(spelled, counting).places))
        return isempty(places) ? Any[] : Any[(conditions, places)]
    end
    c, yes, no = choice.args
    way(arm, holds) = _value_ways(_replace_node(x, choice, _strip_block(arm)), counting, known, caller,
        (conditions..., (c, holds)))
    append!(way(yes, true), way(no, false))
end
function _first_choice(x)
    x isa Expr && x.head ∉ (:->, :comprehension, :typed_comprehension, :generator, :quote, :inert) || return nothing
    x.head in (:if, :elseif) && length(x.args) == 3 && return x
    for a in x.args
        found = _first_choice(a)
        isnothing(found) || return found
    end
    nothing
end
# The right sides and the conditions are equations. A call that is a statement calls an update, which takes names. The
# pass has written every `elseif` as an `if` inside the `else` by now, so a statement can stand in front of each condition.
# `chosen` has, for a name, each `values[p.q]` that its value can be: the entry of the author's `values` where the build
# knows `p.q` as the name of a field (`_kr_chosen`), and an array of its own where `p.q` holds indices. So a statement
# that writes into such a name follows one that asks the build (`_kernel_picks_no_field`). `told` gives, for a name,
# its value as the author wrote it, the places of the text that it can be, and the text of a call that it can come from.
# The call of an update that is told such a name follows a question too: the build knows whether the update writes there
# (`_kernel_tells_no_part`). `shown` puts the author's words back into a statement, in the place of the names of this pass.
function _own_statements(x, made, chosen, told, shown, caller)
    x isa Expr || return x
    if x.head in (:call, :kr_call)
        call = x.head === :call ? x : x.args[2]
        # A method without `!` writes nothing that it is given (`_check_given_argument`). A draw does, and `next` can.
        called = first(call.args)
        called isa Symbol && !endswith(String(called), "!") && called !== :next && called ∉ values(_DRAW_METHODS) && return x
        asked = Any[]
        for n in sort!(collect(_syntax_names!(Set{Symbol}(), Expr(:tuple, call.args[2:end]...))))
            part, ways, value = something(told(n), (nothing, (), nothing))
            isempty(ways) && isnothing(value) || push!(asked, Expr(:kr_told, QuoteNode.((call, n, part, ways, value))...))
        end
        return isempty(asked) ? x : Expr(:block, asked..., x)
    end
    assigns = x.head in (:(=), :.=) || haskey(_kr_updates, x.head)
    assigns || x.head in (:if, :elseif) ||
        return Expr(x.head, Any[_own_statements(a, made, chosen, told, shown, caller) for a in x.args]...)
    value = assigns ? last(x.args) : first(x.args)
    given = _own_writes(value, made, caller)
    statement = assigns ? Expr(x.head, first(x.args), given) :
        Expr(x.head, given, Any[_own_statements(a, made, chosen, told, shown, caller) for a in x.args[2:end]]...)
    asked = Any[Expr(:kr_picks, last(field.args), QuoteNode(field),
        QuoteNode(shown(_replace_node(assigns ? x : value, n, field)))) for n in _owned_names!(Symbol[], given)
        for field in unique(get(Vector{Any}, chosen, n))]
    isempty(asked) ? statement : Expr(:block, asked..., statement)
end
function _owned_names!(names, x)
    x isa Expr || return names
    _is_own_value(x) && push!(names, _kr_root(last(x.args)))
    foreach(a -> _owned_names!(names, a), x.args)
    unique!(names)
end

# The names whose array the value of an expression is, or is read from, by ReactiveKernels' rule: a name, a field, one
# entry or a view of it. None where the statement makes the value. `counting` are the names that count a loop.
# `places` has each as the text reads it, as `z.A` for the name `z`, and `fields` are the `values[p.q]` of the expression.
struct _ValueNames
    names::Vector{Symbol}
    places::Vector{Any}
    fields::Vector{Any}
end
_ValueNames(x, counting) = _value_names!(_ValueNames(Symbol[], Any[], Any[]), x, counting)
function _value_names!(found::_ValueNames, x, counting)
    follow(a) = _value_names!(found, a, counting)
    name(n, place) = (push!(found.names, n); push!(found.places, place); found)
    x isa Symbol && return name(x, x)
    x isa Expr || return found
    place = _viewed_place(x)
    if !isnothing(place)
        follow(x.args[place])
    elseif x.head in (:if, :elseif)
        foreach(follow, x.args[2:end])
    elseif x.head in (:&&, :||)
        foreach(follow, x.args)
    elseif x.head === :block
        follow(last(x.args))
    elseif x.head === :ref       # `x[1:2]`, `A[:, 1]` and `x[order]` are arrays of their own
        all(i -> _is_one_index(i, counting), x.args[2:end]) && follow(first(x.args))
        _is_choice_of_field(x) && push!(found.fields, x)
    elseif x.head === :. && !Meta.isexpr(last(x.args), :tuple)       # `bank[i].p` is a field of one entry
        root = _kr_root(x)
        root isa Symbol ? name(root, x) : follow(root)
    end
    found
end
# `values[family.scale]`, which the build reads as a field where it knows the name `family.scale`.
_is_choice_of_field(x) = Meta.isexpr(x, :ref, 2) && Meta.isexpr(x.args[2], :., 2) && _is_dotted_name(x.args[2]) &&
    _kr_isfield(x.args[1])
# Whether the index `i` takes one entry, as far as its spelling says, by the rule of ReactiveKernels.
function _is_one_index(i, counting)
    i isa Symbol && return i in counting || i in (:end, :begin)
    Meta.isexpr(i, :call) || return i isa Integer
    name = _called_name(first(i.args))
    name in (:length, :firstindex, :lastindex) || (name === :size && length(i.args) == 3) ||
        (name in (:+, :-, :*, :÷, :%, :div, :rem, :mod, :mod1, :min, :max) &&
            all(a -> _is_one_index(a, counting), i.args[2:end]))
end

# ---- A write into what the text names ------------------------------------

# Julia's own functions whose value can be an argument as it is, one entry of it, or an array on its memory. For
# ReactiveKernels such a value is an array of its own, so a write into it would be lost or would change a quantity
# behind the build. `_spelled_out` writes such a call as what it can hand on: `flag ? x : w` for `ifelse(flag, x, w)`.
#
# The list was held against the functions that Base, LinearAlgebra, Random and Statistics of Julia 1.10.12 export, but for
# those of files, tasks and printing: each was called with arrays in 38 forms, and asked whether the result is an
# argument, or changes one when it is written into. Left out are the views that ReactiveKernels follows itself
# (`_VIEWS`), and those that hand on an entry of a tuple or of an array of arrays, or the value of a function that they are
# given, which the build answers by the types (`_can_hold_entries`).
#
# The refusal where a text is defined goes by the call. `_HANDS_ON_BY_TYPE` are those that hand on the array or make a new
# one by its type, as `float(x)` of whole numbers and `permutedims(A)` of a matrix do. The build knows the type and answers
# for them (`_makes_by_type`).
const _HANDS_ON_LAST = (:oftype, :convert)
const _HANDS_ON_BY_TYPE = (:float, :real, :conj, :permutedims, _HANDS_ON_LAST...)
const _HANDS_ON_ONLY = (:float, :real, :conj, :values, :dropdims, :permutedims, :UpperHessenberg, :htol, :ltoh)
const _HANDS_ON_ANY = (:something, :coalesce, :Bidiagonal, :Tridiagonal, :SymTridiagonal)
# Those of numbers, and of an array of numbers. They hand on an array only where a function of Julia's writes into it: a
# function `f!` of the author can take a number first, as in `scale!(maximum(x), copy(y))`.
const _HANDS_ON_LARGEST = (:max, :min, :clamp)
const _HANDS_ON_ENTRY = (:first, :last, :only, :maximum, :minimum)

# The name of the function of Julia's own that a text calls as `f` or `M.f`, or nothing: `:copy` for `copy`, for `Base.copy`
# and for `again` after `const again = copy`. It is the function's own name, `:in` for `∈` and `:Colon` for `:`.
function _julias_name(f, caller)
    name = _called_name(f)
    within = f isa GlobalRef ? f.mod : f isa Symbol ? caller : Meta.isexpr(f, :., 2) ? _kr_module(first(f.args), caller) : nothing
    within isa Module && name isa Symbol && isdefined(within, name) || return nothing
    found = getglobal(within, name)
    found isa Function || (found isa Type && Base.unwrap_unionall(found) isa DataType) || return nothing
    home = nameof(Base.moduleroot(parentmodule(found)))
    home in (:Base, :Core, :LinearAlgebra, :Random, :Statistics) ? nameof(found) : nothing
end
# `x` with every such call spelled out. `julias`: a function of Julia's own writes into the value. The calls
# of `left` stay as they are. For a write, ask about the conversion as a whole. If ReactiveKernels sees the plain
# call in this check it also counts a write into its argument, even when the conversion makes a new array.
function _spelled_out(x, caller, julias=false, left=())
    x isa Expr && x.head ∉ (:quote, :inert) || return x
    if x.head === :macrocall
        Meta.isexpr(last(x.args), :ref) && _called_name(first(x.args)) === Symbol("@view") || return x
        return Expr(:call, GlobalRef(Base, :view), Any[_spelled_out(a, caller, julias, left) for a in last(x.args).args]...)
    end
    called = x.head === :call ? _julias_name(first(x.args), caller) : nothing
    called === :|> && length(x.args) == 3 && return _spelled_out(Expr(:call, x.args[3], x.args[2]), caller, julias, left)
    x.head in (:call, :.) && _is_writing_name(first(x.args)) && (julias = !isnothing(_julias_name(first(x.args), caller)))
    parts = Any[_spelled_out(a, caller, julias, left) for a in x.args]
    whole = Expr(x.head, parts...)
    listed(a) = _is_typed_list(a, caller) ? Expr(:vect, a.args[2:end]...) : a
    # The names of a value that the build follows are not those of a text, so it is read in `Base` (`_given_places!`).
    entry(all, at, whole) = _entry_spelled_out(all, at, whole, caller === Base)
    x.head === :ref && return entry(listed(first(parts)), parts[2:end], whole)
    x.head === :. && last(parts) isa QuoteNode && return entry(first(parts), parts[2:end], whole)
    isnothing(called) && return whole
    if left === :writes
        if called in _HANDS_ON_LAST
            checked = _checked_conversion(whole, caller)
            isnothing(checked) || return checked
        elseif called in _HANDS_ON_BY_TYPE
            return whole
        end
    elseif called in left
        return whole
    end
    given = Any[a for a in parts[2:end] if !Meta.isexpr(a, (:parameters, :kw))]
    n = length(given)
    any(a -> Meta.isexpr(a, :...), given) || n == 0 ? whole :
        called === :ifelse && n == 3 ? Expr(:if, given...) :
        called in _HANDS_ON_LAST && n == 2 ? last(given) :
        called in _HANDS_ON_ONLY && n == 1 ? only(given) :
        called === :repeat && length(x.args) == 2 ? only(given) :        # with nothing said of how often
        called in _HANDS_ON_ANY || (julias && called in _HANDS_ON_LARGEST) ? _one_of(given) :
        called in _HANDS_ON_ENTRY && n == 1 ?
            entry(listed(only(given)), [], julias ? Expr(:ref, only(given), 1) : whole) :
        called === :getindex && n > 1 ? entry(listed(first(given)), given[2:end], Expr(:ref, given...)) :
        called in (:getfield, :getproperty) && n == 2 && last(given) isa QuoteNode ?
            entry(first(given), given[2:2], Expr(:., given...)) :
        called === :get && n == 3 ?
            _one_of(Any[entry(first(given), given[2:2], julias ? Expr(:ref, first(given), 1) : nothing), last(given)]) :
        called in (:promote, :reim) ? Expr(:tuple, given...) :
        called === :minmax ? Expr(:tuple, _one_of(given), _one_of(given)) : whole
end
_one_of(parts) = foldr((a, b) -> Expr(:if, true, a, b), parts)
# Whether `x` is a list with the type of its entries, as `Any[x, w]`, which the parser reads as an entry of `Any`.
function _is_typed_list(x, caller)
    Meta.isexpr(x, :ref) || return false
    T = first(x.args)
    _function_named(Meta.isexpr(T, :curly) ? first(T.args) : T, caller) isa Type
end
# One entry of `(x, w)`, `[x, w]` or `(; a=x)`, which the text writes out: the one at a number or a name, and any of them
# at an index that the text does not say. `(x, w)[2:2]` is `(w,)`, and stays as it is where the text does not say which
# entries these are. `whole` stands for the entry of any other value. In a value that the build follows (`built`) an index
# that is no number can be a vector of them, as a field can.
function _entry_spelled_out(all, at, whole, built)
    # One entry of `(x, w)[1:n]` can be any of the list.
    some = Meta.isexpr(all, :ref, 2) && _names_several(all.args[2:2]) && length(at) < 2 && !_names_several(at)
    some && return (one = _entry_spelled_out(first(all.args), [], nothing, false); isnothing(one) ? whole : one)
    Meta.isexpr(all, (:tuple, :vect)) && !isempty(all.args) && length(at) < 2 || return whole
    entries = Meta.isexpr(first(all.args), :parameters) ? first(all.args).args : all.args
    # The other entries are not read, but a write in one of them is made.
    any(a -> Meta.isexpr(a, :...) || _has_write(a), entries) && return whole
    named(a) = Meta.isexpr(a, (:kw, :(=))) ? first(a.args) : a
    value(a) = Meta.isexpr(a, (:kw, :(=))) ? last(a.args) : a
    i = isempty(at) ? nothing : only(at)
    i isa Integer && return i in eachindex(entries) ? value(entries[i]) : whole
    i isa QuoteNode && return (k = findfirst(a -> named(a) === i.value, entries); isnothing(k) ? whole : value(entries[k]))
    if _names_several(at)
        places = _places_named(i, eachindex(entries))
        return isnothing(places) || entries !== all.args ? Expr(:ref, all, i) : Expr(all.head, entries[places]...)
    end
    built && !isnothing(i) ? whole : _one_of(Any[value(a) for a in entries])
end
# Whether the index `at` is written as one of several entries: `:`, `1:n` or `[2, 1]`.
_names_several(at) = length(at) == 1 && (i = only(at);
    i isa Colon || Meta.isexpr(i, :vect) || _called_name(Meta.isexpr(i, :call) ? first(i.args) : i) === :(:))
# The places among `all` that such an index names, or nothing if the text does not say them.
function _places_named(i, all)
    Meta.isexpr(i, (:vect, :call)) || return all
    numbers = i.head === :vect ? i.args : i.args[2:end]
    Base.all(n -> n isa Integer && !(n isa Bool), numbers) || return nothing
    places = i.head === :vect ? Int[numbers...] : length(numbers) == 2 ? range(numbers...) :
        length(numbers) == 3 && !iszero(numbers[2]) ? (numbers[1]:numbers[2]:numbers[3]) : return nothing
    issubset(places, all) ? places : nothing
end

# Refuse each statement of a text that writes into what the text names through such a call, whichever update or equation
# it stands in. ReactiveKernels refuses the others, as `sort!(x)`, and says which argument a call writes into. `known` are
# the names of quantities, also where the module has a function of the name. `updates` says of a name whether a call of it
# is one of an update: such a call is told values, and the build asks what the update writes (`_kernel_tells_no_part`).
function _check_writes(updates, caller, update, known, x, line=LineNumberNode(0, nothing))
    x isa LineNumberNode && return x
    x isa Expr || return line
    again(a) = (line = _check_writes(updates, caller, update, known, a, line))
    check(value, said) = _check_write(updates, caller, update, known, value, said, line)
    if x.head in (:block, :return, :local, :&&, :||)
        foreach(again, x.args)
    elseif x.head in (:if, :elseif, :while)
        check(first(x.args), first(x.args))
        foreach(again, x.args[2:end])
    elseif x.head === :for
        again(last(x.args))
    elseif x.head in (:(=), :.=) || haskey(_kr_updates, x.head)
        check(last(x.args), x)
    elseif x.head ∉ (:->, :function, :quote, :macrocall)
        check(x, x)
    end
    line
end
# The names among `names` into whose values the text `x` writes, by ReactiveKernels' own check of an equation.
_written_names(x, caller, names, counting=()) = ReactiveKernels._written_values(x, caller, names, counting)
function _check_write(updates, caller, update, known, x, said, line)
    plain = _without_updates(updates, x)
    spelled = _spelled_out(plain, caller, false, :writes)
    spelled == plain && return
    quantities = filter!(_syntax_names!(Set{Symbol}(), spelled)) do n
        n in known || !(n in _KERNEL_CONSTANTS || (isdefined(caller, n) && getglobal(caller, n) isa Union{Function,Type,Module}))
    end
    written(e) = _written_names(e, caller, quantities)
    # The names that `e` writes into only through such a call: what is still written where the value of each such call is
    # copied is ReactiveKernels' to refuse. Its check sees through some of these calls itself, and more of them from 0.2.363
    # on, so what it sees in the plain text does not tell the two apart.
    function behind(e)
        e = _without_updates(updates, e)
        setdiff(written(_spelled_out(e, caller, false, :writes)), written(_with_copies(e, _handing_on!(Any[], e, caller))))
    end
    names = behind(x)
    isempty(names) && return
    part, places = something(_part_to_copy(behind, x, caller), (nothing, names))
    _through_entries(x, part) &&
        _refuse_write(update, places, said, part, line; is="can be or hold", copied=:deepcopy)
    _refuse_write(update, places, said, part, line)
end
# Whether what `x` writes into is an entry of `part`: in `sort!(part[1])`, and where a function gets each entry, as in
# `map(sort!, part)`, `sort!.(part)` and `sum(sort!(v)[1] for v in part)`. A `copy` of `part` has the same entries. But
# `part[1] = 0.0` and `part[1:2] .= 0.0` write into `part` itself. `part[1] .= 0.0` writes into the array that is the entry,
# and `part.a .= 0.0` into that of the field. So does `part[i] .= 0.0` where `i` is a number, which the text does not say.
function _through_entries(x, part)
    x isa Expr && x.head ∉ (:quote, :inert) || return false
    _reads_entry(x, part) && return true
    if (x.head in (:(=), :.=) || haskey(_kr_updates, x.head)) && any(t -> _reads_entry(t, part), _targets(first(x.args)))
        target = first(x.args)
        several = Meta.isexpr(target, :ref) && any(i -> _names_several((i,)), target.args[2:end])
        return startswith(String(x.head), ".") && !several
    end
    given = _is_dotted_call(x) ? last(x.args).args :
        x.head === :call && _called_name(first(x.args)) in _CALLING ? x.args[2:end] :
        x.head in (:generator, :filter) ? Any[last(a.args) for a in x.args[2:end] if Meta.isexpr(a, :(=))] : Any[]
    any(a -> a === part, given) || any(a -> _through_entries(a, part), x.args)
end
# `x` with the arguments of each call of an update in the place of the call.
function _without_updates(updates, x)
    x isa Expr && x.head ∉ (:quote, :inert) || return x
    args = Any[_without_updates(updates, a) for a in x.args]
    x.head === :call && updates(first(x.args)) || return Expr(x.head, args...)
    given = Any[]
    for a in args[2:end]
        Meta.isexpr(a, :parameters) ? append!(given, a.args) : push!(given, a)
    end
    Expr(:tuple, Any[Meta.isexpr(a, :kw) ? last(a.args) : a for a in given]...)
end
# The part of `x` to copy so that one of the names in `names(x)` is not there any more, and what of the text that part can
# be; or nothing. The parts are copied one after the other, the innermost first: in `lmul!(maximum(x), float(x))` the copy
# of `maximum(x)` changes nothing, and that of `float(x)` does.
function _part_to_copy(names, x, caller)
    left = names(x)
    parts = isempty(left) ? Any[] : _handing_on!(Any[], x, caller)
    for i in eachindex(parts)
        now = names(_with_copies(x, parts[1:i]))
        if length(now) < length(left)
            shown = _ValueNames(_spelled_out(parts[i], caller, true), Set{Symbol}())
            places = unique!(Any[place for (n, place) in zip(shown.names, shown.places) if n in left])
            isempty(places) || return parts[i], places
            # The part has a name of the text's own for what is written, as `[f][1]` in `[f][1][1]` behind `f = (y,)[1:1]`. A
            # copy of that is a new list with the same arrays. So the largest part is to be copied whose copy does as much. What
            # `=` puts a value into is an entry of the array that is written, and no array itself.
            assigned = _assigned_parts!(Any[], x)
            part = findlast(parts) do p
                !any(a -> a === p, assigned) && issubset(names(_with_copies(x, Any[parts[1:i-1]..., p])), now)
            end
            return parts[something(part, i)], Any[setdiff(left, now)...]
        end
        left = now
    end
    nothing
end
# The left sides of `=`, `+=` and the like in `x`, without those of `.=` and `.+=`, which write into the array that they name.
function _assigned_parts!(found, x)
    x isa Expr && x.head ∉ (:quote, :inert) || return found
    (x.head === :(=) || (haskey(_kr_updates, x.head) && !startswith(String(x.head), "."))) &&
        append!(found, _targets(first(x.args)))
    foreach(a -> _assigned_parts!(found, a), x.args)
    found
end
# The calls in `x` that can hand on what the text names, the innermost first.
function _handing_on!(parts, x, caller)
    x isa Expr && x.head ∉ (:quote, :inert) || return parts
    foreach(a -> _handing_on!(parts, a, caller), x.args)
    spelled = _spelled_out(x, caller, true)
    spelled == x || isempty(_ValueNames(spelled, Set{Symbol}()).names) || push!(parts, x)
    parts
end
# `x` with a copy of each of `parts` in its place, also of one that stands inside another.
function _with_copies(x, parts)
    x isa Expr || return x
    y = Expr(x.head, Any[_with_copies(a, parts) for a in x.args]...)
    any(p -> p === x, parts) ? Expr(:call, GlobalRef(Base, :copy), y) : y
end
# `is` says whether `part` is what the text names, can be or hold it, or can share memory with it, and `copied` which
# function copies it.
@noinline function _refuse_write(update, places, said, part, line; is="can be", copied=:copy)
    said, part = _kr_written(said), _kr_written(part)
    shown = join(("`$n`" for n in places), ", ", " or ")
    itself = isnothing(part) ? "" : ", where `$(_statement_said(part))` $is " *
        (length(places) == 1 ? shown : "one of them") * (endswith(is, "with") ? "" : " itself")
    throw(ArgumentError(string(isnothing(update) ? "an equation" : "`$update`", " writes into $shown in `",
        _statement_said(said), "`$itself. A value is computed once and shared, so what reads `$(first(places))` could find ",
        "it as it was before the write or after it. Write into a copy, `$copied($(_statement_said(something(part, first(places)))))`, ",
        "and assign `$(first(places))` its new value where it has to change.", _place_said(line))))
end

# `called` is an update that writes a field of `part`, a copy of what `places` name; or with `returned` one that writes `part`,
# the value of a call, where `places` has what the author can have meant. With `way` it writes a field of a part of that
# value, as of `wrapped(p).inner`, and `places` has what the part can be.
@noinline function _refuse_told(update, called, part, places, line; returned=false, way::Tuple=())
    said, one = _statement_said(part), length(places) == 1
    all_of_them(last) = join(("`$n`" for n in places), ", ", last)
    itself = isempty(way) ? "what it is told there" : "`$(_statement_said(_part_said(part, way)))`" *
        (isempty(places) ? "" : ", which can be $(all_of_them(" or "))")
    lost, instead = if returned
        "The value of `$said` has no name, so nothing reads the write after the call",
        (isempty(way) ? "Call `$called` with the name of what it is to write$(isempty(places) ? "" : ", as `$(first(places))`"); " *
            "or give the value" : "Give the value") *
            " a name first, as in `r = $said`, and call `$called` with `r`; or, if `$called` alone needs the new value, " *
            "give that a name of its own there"
    else
        place = first(places)
        "That is a named tuple of its own, so $(all_of_them(" and ")) would stay as $(one ? "it is" : "they are")",
        Meta.isexpr(place, :ref) ?
            "Give the entry a name, as in `row = $place`, call `$called` with that name, and then write `$place = row`" :
            "Call `$called` with the name of what it is to write, as `$place`" *
                (one ? "" : ", in an `if` with a call for each of them") * "; or with `copy($place)` where `$place` is to stay as it is"
    end
    throw(ArgumentError(string(isnothing(update) ? "an equation" : "`$update`", " calls `$called` with `$said`, and `$called` ",
        "writes $(returned && isempty(way) ? "" : "a field of ")", itself, ". ", lost, ". ", instead, ".", _place_said(line))))
end
# The part of `x` that `way` leads to: `x.inner[1]` for `(:inner, 1)`.
_part_said(x, way::Tuple) = foldl((a, at) -> at isa Symbol ? Expr(:., a, QuoteNode(at)) : Expr(:ref, a, at), way; init=x)

# ---- Expressions ---------------------------------------------------------

# `text` is the expression that a refusal shows for the value (`_made_text`): `x` where the author wrote it, the
# author's whole expression where `x` is a part of it, and `_NO_TEXT` where this pass wrote `x`.
function _save!(s, out, x, stem=:value; text=x)
    name = _fresh!(s, stem)
    text === _NO_TEXT || (s.texts[name] = text)
    _lower_choices!(s, out, name, x)
    name
end
# The same for a lifted value that can be a named tuple or a copy, each of which is assigned in a way of its own.
function _save_whole!(s, out, x, stem)
    _is_record(x) || _is_copy(s, x) || return _save!(s, out, x, stem)
    name = _fresh!(s, stem)
    s.texts[name] = x
    _lower_assignment!(s, out, Expr(:(=), name, x))
    name
end
# The text of the expression whose value the name `n` of `fresh` holds, as the author wrote it, or `nothing` where
# there is none to show: a refusal says a value that has no name in the text by its expression (`_said_name`).
# - The names that this pass put into the expression are written out again, each as its own expression.
# - There is no text where one of them has none, as the counter of a loop; where the expression holds a form of
#   this pass or a draw, which the author did not write so; and where it prints on several lines, as a value
#   with `if` does, which a sentence of a refusal cannot hold.
# - The number of rounds of a loop has none: this pass computes it from the range, as `length(v)` for `x in v` and
#   `max(n - 1, 0)` for `2:n`, and the author wrote neither.
# - The name for `a && f!(z)` holds the value of the whole, so its text is the whole and not the left side that it
#   is first given.
struct _NoText end
const _NO_TEXT = _NoText()
function _made_text(s::_SyntaxScope, n::Symbol)
    x = _written_out(s, get(s.texts, n, _NO_TEXT), Symbol[n])
    x === _NO_TEXT && return nothing
    text = string(x)
    occursin('\n', text) ? nothing : text
end
# `open` are the added names that are being written out, so that none is written out inside itself.
function _written_out(s::_SyntaxScope, @nospecialize(x), open::Vector{Symbol})
    if x isa Symbol
        Base.isidentifier(x) || Base.isoperator(x) || return _NO_TEXT
        x in s.fresh || return x
        haskey(s.texts, x) && x ∉ open || return _NO_TEXT
        return _written_out(s, s.texts[x], Symbol[open; x])
    end
    x isa Expr || return x isa Union{Number,AbstractString,AbstractChar,QuoteNode,Nothing} ? x : _NO_TEXT
    startswith(String(x.head), "kr_") && return _NO_TEXT
    args = Any[]
    for a in x.args
        a = _written_out(s, a, open)
        a === _NO_TEXT && return _NO_TEXT
        push!(args, a)
    end
    Expr(x.head, args...)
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
        f === _ALL_LISTS && return true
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
# anonymous function, a comprehension, a branch of another choice, or a later
# operand of `a < b < c`, which Julia may not compute. It comes
# with the names that are bound around it, `own`, and with the outermost part
# that binds one, or `nothing`. A condition that reads one of these names is no
# question for the build.
function _build_choice(x, own=Symbol[], outer=nothing)
    x isa Expr && x.head ∉ _KEEPS_CHOICES || return nothing
    if x.head in (:if, :elseif)
        return _is_build_choice(x) && !_reads_any(x.args[1], own) ? (; choice=x, own, outer) : nothing
    end
    _binds_within(x) && (outer = something(outer, x))
    parts = _parts_with_names(x, own)
    x.head in (:&&, :||) && (parts = parts[1:1])
    x.head === :comparison && (parts = Any[(a, own) for (i, a) in enumerate(x.args) if !_can_be_skipped(x, i)])
    _first_found(((part, names),) -> _build_choice(part, names, outer), parts)
end
_replace_node(x, node, value) = x === node ? value :
    x isa Expr ? Expr(x.head, (_replace_node(a, node, value) for a in x.args)...) : x

# `lhs = rhs`, where `rhs` holds no step. `x = c ? a : b` with a `c` that the
# build decides is `if c; x = a; else; x = b; end`: only the chosen branch is
# built, so the two can differ in shape, be `nothing` or a named tuple, and
# read a part that the other does not have. Inside a larger expression the
# choice takes a name first. One inside a `let`, a loop or a function goes
# around the whole right side: in front of it, its arms could not read what is
# bound there.
function _lower_choices!(s, out, lhs, rhs)
    found = _build_choice(rhs)
    isnothing(found) && return _assign!(s, out, lhs, rhs)
    choice, whole = found.choice, !isnothing(found.outer)
    if whole
        Meta.isexpr(found.outer, :let) && _check_let_choice(s, found, lhs, rhs)
        choice = Expr(:if, choice.args[1], (_replace_node(rhs, choice, arm) for arm in choice.args[2:3])...)
    elseif choice !== rhs
        name = _fresh!(s, :choice)
        s.texts[name] = choice
        _lower_choices!(s, out, name, choice)
        return _lower_choices!(s, out, lhs, _replace_node(rhs, choice, name))
    end
    arms = map(choice.args[2:3]) do arm
        _in_arm!((body, value) -> _lower_assignment!(s, body, Expr(:(=), lhs, value)), s, arm; whole)
    end
    push!(out, Expr(:if, _strip_block(choice.args[1]), arms...))
end

# An assignment to a name outside the `let` cannot be a statement of an arm: it can read what the `let` binds, and a line
# of the `let` can read what it assigns. The words have the line up to the head of the `let`.
function _check_let_choice(s, found, lhs, rhs)
    inner = _first_found(arm -> _assignment_in(arm, found.own), found.choice.args[2:3])
    isnothing(inner) && return nothing
    ours = rhs !== found.outer || lhs isa Symbol && (lhs in s.fresh || lhs in s.results)
    line, instead = _let_said(s, found.outer)
    _refuse("the assignment `$(_text_said(inner))` inside the `let` of `$(ours ? "" : "$(_text_said(lhs)) = ")$line`", instead)
end
# A `let` up to its head, and what to write in its place. The words quote what the head gives, which is to stand before the
# line. What a `local` of the `let` gives, or a function that it defines, cannot be quoted as such a line.
function _let_said(s, x)
    said(y) = _statement_said(_as_written(s, y))
    lines = filter(a -> !(a isa LineNumberNode), _let_lines(x))
    values = filter(a -> Meta.isexpr(a, :(=), 2) && !_kr_method(a), lines)
    bound = last(last(_named_parts(x)))
    quoted = !isempty(lines) && length(values) == length(lines) &&
        issubset(bound, foldl(_target_names!, (first(a.args) for a in values); init=Symbol[]))
    before = quoted ? join(("`$(said(a))`" for a in values), ", ", " and ") : "what the `let` binds"
    under = quoted && length(bound) == 1 ? "a name" : "names"
    made = any(_kr_method, [lines; _statements(x.args[2])]) ? "a function as a method of the state, " : ""
    "let $(isempty(lines) ? "" : join(map(said, lines), ", ") * " ")... end", isempty(bound) ? "write the line without the `let`" :
        "write $before before the line, under $under that the state does not have, $(made)and the line without the `let`"
end
# What a line holds of the methods of the state is moved in front of it (`_lift!`). Out of a `let`, a loop or a function
# it cannot be moved where it reads a name that is bound there: in front of the line the state's quantity of that name
# would be read. An update would run once and at another time.
function _check_moved(s, x)
    found = _bound_step(s, x, Symbol[], false)
    isnothing(found) && return nothing
    what = "`$(_statement_said(_as_written(s, found)))`, with a method, a draw or the field of an entry,"
    if x.head === :let
        line, instead = _let_said(s, x)
        _refuse("$what inside `$line`", instead)
    elseif x.head in (:for, :while)
        _refuse("$what inside a loop of an expression", "write the loop as a statement before the line")
    elseif x.head === :try
        caught = reduce(vcat, map(last, _named_parts(x)))
        _refuse("$what inside a `try` of an expression", _reads_any(found, caught) ? "write what it is given as a line before " *
            "this one, under a name that the state does not have" : "write it as a line before this one")
    end
    holds(y) = y === found || y isa Expr && any(holds, y.args)
    place = x.head === :block && !any(line -> _defines(line) && holds(line), x.args) ? "after" : "inside"
    _refuse("$what $place a function of an expression", "make the function a method of the state")
end
# The first part of `x` that cannot be moved. `bound` says that a loop, a function
# or a `try` is around it, or that names are bound.
function _bound_step(s, x, own, bound::Bool)
    x isa Expr && x.head !== :-> && _holds_call(s, x) || return nothing
    moved = _is_method_call(s, x) || _is_entry_field(x) || x.head in (:if, :elseif, :&&, :||) || _can_skip_step(s, x)
    (moved && _reads_any(x, own) || bound && _is_method_call(s, x) && first(x.args) ∉ s.pure) && return x
    inside = bound || _is_function(x) || x.head in (:for, :while, :try)
    _first_found(((part, names),) -> _bound_step(s, part, names, inside || !isempty(names)), _parts_with_names(x, own))
end
# A call in `x` that can run the method of a held state is moved in front of `x` with the others. Out of a loop or a
# function that is right only where the method changes nothing. Behind a name that is bound, what stands before the call in
# `x` is read after it.
function _note_behind_names!(s, x)
    function find(y, own, bound, repeated)
        y isa Expr && y.head !== :-> || return :none
        bound && _is_method_call(s, y) && _can_run_held(s, y) && return repeated ? :repeated : :bound
        again = repeated || _is_function(y) || y.head in (:for, :while, :try)
        found = Symbol[find(part, names, bound || again || !isempty(names), again)
            for (part, names) in _parts_with_names(y, own)]
        :repeated in found ? :repeated : :bound in found ? :bound : :none
    end
    found = find(x, Symbol[], false, false)
    found === :repeated ? _note_moved!(s) : found === :bound && _note_late!(s, x, Any[x])
    nothing
end
# A `let` that `_check_moved` would refuse, as `let n = 2u; plus(n) end`, is taken apart where that has Julia's value: each
# value of its head gets a name of this pass, in the order in which Julia computes them, and what comes back is the value of
# the `let` with these names in it, lifted. Otherwise `nothing` comes back, and `out` is as it was.
# - Behind the first value nothing changes the state, draws or can run the method of a held state, and nothing gives a name
#   another value. So whatever the `let` binds has one value wherever it is read, and a name of the state can stand for itself.
# - The head gives plain names their values, none of which is called, and the body is one expression.
# - A body that is a name of the state alone is left: Julia reads it in the `let`, and what stands around the line can read a
#   bare name later (`_read_when`).
function _open_let!(s, out, x)
    x.head === :let && !isnothing(_bound_step(s, x, Symbol[], false)) || return nothing
    lines, body = Any[a for a in _let_lines(x) if !(a isa LineNumberNode)], _strip_block(x.args[2])
    !isempty(lines) && all(a -> Meta.isexpr(a, :(=), 2) && first(a.args) isa Symbol, lines) || return nothing
    names, values = Symbol[first(a.args) for a in lines], Any[_strip_block(last(a.args)) for a in lines]
    later = Any[values[2:end]; body]
    (Meta.isexpr(body, :block) || !isempty(_let_locals(x))) && return nothing
    any(b -> _calls_writer(s, b) || _holds_held_call(s, b) || !isnothing(_assignment_in(b)) || _has_defaults(b), later) && return nothing
    called = Set{Symbol}()
    foreach(b -> _src_called!(called, b), later)
    any(in(called), names) && return nothing
    # The names of the state that stand for themselves must not come below a part that binds the same name.
    kept = Symbol[first(_name_parts(v)) for v in values if _is_dotted_name(v)]
    any(b -> _binds_one_of(b, kept), later) && return nothing
    if _is_dotted_name(body)
        at = findlast(==(first(_name_parts(body))), names)
        (isnothing(at) || _is_dotted_name(values[at])) && return nothing
    end
    given = Dict{Symbol,Any}()
    for i in eachindex(names)      # a `zip` of values without a type is dropped from the image by other packages
        value = _lift!(s, out, _put_names(values[i], given))
        given[names[i]] = value isa Expr && !_is_dotted_name(value) ? _save_whole!(s, out, value, :value) : value
    end
    _lift!(s, out, _put_names(body, given))
end
# `x` with what `given` has for a name in the place of the name. One that a part of `x` binds is that part's own, and the
# name of a field or of a keyword is no name that is read: `f(x; n)` becomes `f(x; n=value)`.
function _put_names(x, given)
    x isa Symbol && return get(given, x, x)
    x isa Expr && x.head ∉ (:quote, :inert, :$) && !isempty(given) || return x
    inside(part, bound) = _put_names(part, filter(pair -> first(pair) ∉ bound, given))
    x.head === :-> && return Expr(:->, first(x.args), inside(last(x.args), _arrow_names(x)))
    x.head === :generator && return _walk_generator(inside, x)
    _binds_names(x) && return _walk_names(inside, x)
    x.head === :parameters && (x = _kr_name_keywords(x))
    # `f(x; n=y)`, `(; n=y)` and `(n=y, m=z)`.
    x.head in (:kw, :(=)) && return Expr(x.head, first(x.args), _put_names(last(x.args), given))
    Expr(x.head, Any[_put_names(a, given) for a in x.args]...)
end
_has_explicit_local(x) = x isa Expr && (x.head === :local || any(_has_explicit_local, x.args))
function _explicit_name(a)
    target = Meta.isexpr(a, :(=)) ? first(a.args) : a
    Meta.isexpr(target, :(::)) && throw(ArgumentError("a typed `local` declaration cannot be built. " *
        "Use an untyped local if the value already has the intended type"))
    Meta.isexpr(target, :tuple) && throw(ArgumentError("a tuple after `local` cannot be built. " *
        "Declare each name on its own line and assign each value separately"))
    target isa Symbol || throw(ArgumentError("expected a name after `local`, got `$target`"))
    target
end

# In `(; a) = r` the destination can be private while the field is still `a`. Write the field reads
# before following the returned values and the arrays they may hold, so both see the same `r.a` as the build.
_field_assignment(targets, fields, record) =
    Expr(:(=), Expr(:tuple, targets...), Expr(:tuple, (Expr(:., record, QuoteNode(n)) for n in fields)...))
_takes_fields(target) = Meta.isexpr(target, :tuple, 1) && Meta.isexpr(only(target.args), :parameters)
_local_target(x, names) = Meta.isexpr(x, (:tuple, :parameters)) ?
    Expr(x.head, Any[_local_target(a, names) for a in x.args]...) : _put_names(x, names)

# The private name of a loop's variable begins so (`_local_scope`), and that of a `local` does not.
const _LOOP_STEM = :loop_
_names_loop(name::Symbol) = startswith(String(name), String(_LOOP_STEM))
# Whether `x` calls `f`, or hands it to a function that calls it for each entry, as in `sum(f, x)`.
function _is_called(x, f::Symbol)
    x isa Expr && x.head !== :quote || return false
    if x.head === :call
        called, given... = filter(a -> !Meta.isexpr(a, :parameters), x.args)
        (called === f || called in _OVER_ENTRIES && length(given) > 1 && first(given) === f) && return true
    end
    x.head === :. && first(x.args) === f && Meta.isexpr(last(x.args), :tuple) && return true
    any(a -> _is_called(a, f), x.args)
end
# Give each declaration a private name before the state collects its fields and follows its methods' calls. The variable of
# a loop gets one where its name is among `taken`, the names that mean something outside of the loop: a method writes the
# state by name, so the loop would write there. It gets one too where an earlier loop has the name: the two can hold values
# of two types. And it gets one where the loop calls it: a function of the module can have the name, and the build would call
# that one, where Julia calls the loop's value. `declared` keeps the spelling for diagnostics, and has the variables of the
# other loops under their own names. Defaults and other methods see the state's name. With `locals=false` a declaration stays
# as it is.
function _local_scope(body, outer, used, declared, arguments, taken; locals=true)
    names = copy(outer)
    function private!(names, stem, n)
        fresh = _fresh!(used, Symbol(stem, n))
        declared[fresh] = n
        names[n] = fresh
    end
    for n in (locals ? unique!(_declared_names!(Symbol[], body; explicit=true)) : Symbol[])
        n in arguments && throw(ArgumentError("`local $n` conflicts with the argument `$n` of this scope"))
        private!(names, :local_, n)
    end
    function loop(x)
        # What a name means in the body, and what it means in a later range, where a field of the round's record has no
        # name yet.
        own, ranges, begins = copy(names), Dict{Symbol,Any}(names), Any[]
        bound, around = Symbol[], copy(taken)
        function header(a)
            Meta.isexpr(a, :block) && return Expr(:block, Any[header(b) for b in a.args]...)
            Meta.isexpr(a, :(=), 2) || return a
            target, range = first(a.args), _put_names(last(a.args), ranges)
            inside = _bound_names!(Symbol[], target)
            hides = false
            for n in inside
                # `_` is a name that nothing reads.
                hidden = (n in around || haskey(declared, n) || _is_called(x, n)) && n !== :_
                hidden ? private!(own, _LOOP_STEM, n) : delete!(own, n)
                hidden || n === :_ || (declared[n] = n)
                hides |= hidden
                ranges[n] = get(own, n, n)
            end
            union!(bound, inside)
            union!(around, inside)
            hides || return Expr(:(=), target, range)
            _takes_fields(target) || return Expr(:(=), _local_target(target, own), range)
            record = private!(Dict{Symbol,Symbol}(), _LOOP_STEM, :record)
            push!(begins, _field_assignment(Any[ranges[n] for n in inside], inside, record))
            foreach(n -> ranges[n] = Expr(:., record, QuoteNode(n)), inside)
            Expr(:(=), record, range)
        end
        head = header(first(x.args))
        body = _local_scope(last(x.args), own, used, declared, bound, around; locals)
        Expr(:for, head, isempty(begins) ? body : _block(Any[begins; body.args]))
    end
    function statement(x)
        if Meta.isexpr(x, :for, 2)
            return loop(x)
        elseif Meta.isexpr(x, :while, 2)
            return Expr(:while, _put_names(first(x.args), names),
                _local_scope(last(x.args), names, used, declared, Symbol[], taken; locals))
        elseif x isa Expr && x.head in (:block, :if, :elseif, :&&, :||, :local, :macrocall)
            return Expr(x.head, Any[statement(a) for a in x.args]...)
        elseif Meta.isexpr(x, :(=), 2) && !_kr_method(x)
            # Here the left side is a target. In a keyword or named tuple it is a label.
            lhs, rhs = first(x.args), statement(last(x.args))
            target = _local_target(lhs, names)
            if target != lhs && _takes_fields(lhs)
                fields, targets = only(lhs.args).args, only(target.args).args
                all(n -> n isa Symbol, fields) || _refuse("`$lhs` on the left of an assignment", "name each field")
                _is_dotted_name(rhs) && return _field_assignment(targets, fields, rhs)
                # Take a computed record once even when several fields are requested.
                record = _fresh!(used, :local_record)
                declared[record] = record
                return Expr(:block, Expr(:(=), record, rhs), _field_assignment(targets, fields, record))
            end
            return Expr(:(=), target, rhs)
        end
        _put_names(x, names)
    end
    statement(body)
end

# Whether a part of `x` binds one of `names` for itself. `own` are the names that are bound around `x`.
_binds_one_of(x, names, own=Symbol[]) = any(in(own), names) || x isa Expr && x.head !== :quote &&
    any(((part, bound),) -> _binds_one_of(part, names, bound), _parts_with_names(x, own))
# Whether an anonymous function in `x` has an argument with a default.
_has_defaults(x) = x isa Expr && (x.head === :-> && !isempty(_header_defaults(first(x.args))) || any(_has_defaults, x.args))

# `x` binds names, and `_check_moved` has let it pass: an update in it stands before all of them, in the first value of a
# `let` or in a line before a function. So nothing that Julia reads after the names are bound has to be held. An assignment
# in `x` gives one of these names another value, or is refused with the whole line (`_assignment_within`).
function _lift_bound!(s, out, x)
    if x.head === :block
        from = findfirst(_defines, x.args)
        return Expr(:block, Any[(i < from ? _lift! : _lift_unheld!)(s, out, line) for (i, line) in enumerate(x.args)]...)
    end
    x.head === :try && return Expr(:try, Any[_lift_unheld!(s, out, a) for a in x.args]...)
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
    taken = _is_method_call(s, x) || _broadcasts_method(s, x) || _is_entry_field(x) ||
        x.head in (:if, :elseif, :&&, :||, :generator) || _can_skip_step(s, x)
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
    Meta.isexpr(x, (:kw, :parameters)) && isnothing(_assignment_in(x)) ? _writes_apart(s, x, a) : _writes_state(s, x)
end
# Whether `x` calls a method that writes something, other than a draw from a stream that `a` does not read.
function _writes_apart(s, x, a)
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
# `text` is the text that the name shows, where that is another one. Where `x` is left as it is, the names in it that
# the module defines (`_reads_quantity`) are noted for the build (`_ask_unheld!`).
function _hold!(s, out, x, later=Any[]; text=x)
    Meta.isexpr(x, (:kw, :(=)), 2) && return Expr(x.head, first(x.args), _hold!(s, out, last(x.args), later))
    Meta.isexpr(x, :..., 1) && return Expr(:..., _hold!(s, out, only(x.args), later))
    x in s.fresh && return x
    passed = (; names=Symbol[], heads=Symbol[])
    if !_reads_quantity(s, x, passed)
        all(isempty, passed) || push!(s.unheld, passed)
        return x
    end
    name = _save!(s, out, x; text)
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
# The build knows whether a name that `_hold!` left as it is stands for a quantity of another state, and whether the
# steps that follow it write that (`_kernel_unheld`). An expression notes how many names were there before its own,
# `from`, and where its steps begin for each of its operands (`_unheld_at!`). When all of them are lowered, the
# statements after each such place stand in the question (`_ask_unheld!`).
function _unheld_at!(s, out, from::Int)
    for i in from+1:length(s.unheld)
        entry = s.unheld[i]::NamedTuple
        haskey(entry, :statements) || (s.unheld[i] = (; entry..., statements=length(out)))
    end
end
function _ask_unheld!(s, out, from::Int)
    for u in Iterators.reverse(s.unheld[from+1:end])
        steps = _block(out[u.statements+1:end])
        push!(resize!(out, u.statements), Expr(:kr_unheld, steps, Tuple(u.names), Tuple(u.heads)))
    end
    resize!(s.unheld, from)
    nothing
end
_reads_quantity(s, x) = _reads_quantity(s, x, (; names=Symbol[], heads=Symbol[]))
# A number, a function, a `Symbol` and `nothing` are no quantity. An anonymous
# function that is an argument itself reads its names when it is called, which
# is after every argument. `passed` gets each name that is taken for the
# module's: it can be a quantity of another state of the build, which this text
# does not show. `passed.heads` gets it where it stands in the head of a call.
function _reads_quantity(s, x, passed)
    x isa Symbol || return x isa Expr && x.head !== :-> && _reads_inside(s, x, passed)
    _is_function_name(s, x) && (push!(passed.names, x); return false)
    x ∉ _KERNEL_CONSTANTS
end
# The same of a part `x` of an argument.
# - The argument runs a function that is written in it, as `sum(y -> y * n, 1:3)` does, so what the function reads is
#   read here. `own` are the names that such a function, a generator, a loop or a `let` binds (`_parts_with_names`).
# - A larger head of a call, as in `steps[n](2.0)`, stays as it is written (`_src_operands`), so a name there that the
#   text does not give a value and the module does is the module's.
# - Elsewhere the name of a function counts, since it can be a quantity of another state of the build. The `f` of
#   `sum(f, x)` is the module's function.
function _reads_inside(s, x, passed, own=Symbol[], head=false)
    if x isa Symbol
        (x in own || x in _KERNEL_CONSTANTS) && return false
        reads = x in s.given || !isdefined(s.caller, x) || !head && !(getglobal(s.caller, x) isa Type)
        reads || push!(head ? passed.heads : passed.names, x)
        return reads
    end
    x isa Expr || return false
    x.head === :kw && return _reads_inside(s, last(x.args), passed, own, head)
    _binds_within(x) && return any(((part, names),) -> _reads_inside(s, part, passed, names, head), _parts_with_names(x, own))
    parts = x.args
    if x.head === :call || (x.head === :. && Meta.isexpr(last(x.args), :tuple))
        f, parts = first(x.args), x.args[2:end]
        _is_dotted_name(f) || _reads_inside(s, f, passed, own, true) && return true
        at = _reduced_by(f, parts)
        isnothing(at) || _is_function_name(s, parts[at]) && deleteat!(parts, at)
    end
    any(a -> _reads_inside(s, a, passed, own, head), parts)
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
    handed::Bool       # an update whose text the state does not have is given the name: where that is an array, the
                       # update can write into it
end
const _NOTHING_DONE = _Done(_UNTOUCHED, 0x00, false, false, false)
const _UNREAD = _Done(_UNTOUCHED, 0x00, true, false, false)
const _HANDED = _Done(_UNTOUCHED, 0x00, false, false, true)
_done(what::UInt8) = _Done(what, 0x00, false, false, false)
_then(a::_Done, b::_Done) = _Done(_then(a.falls, b.falls), a.leaves | _then(a.falls, b.leaves),
    a.unread | (a.falls != 0x00 && b.unread), a.as_own | (a.falls != 0x00 && b.as_own), a.handed | (a.falls != 0x00 && b.handed))
_or(a::_Done, b::_Done) = _Done(a.falls | b.falls, a.leaves | b.leaves, a.unread | b.unread, a.as_own | b.as_own,
    a.handed | b.handed)
# A loop makes no round, or one after another. A round that is cut short is taken as one that goes on, which adds
# paths and takes none away.
function _rounds(round::_Done)
    once, done = round.falls | round.leaves, _UNTOUCHED
    while true
        next = done | _then(done, once)
        next == done && break
        done = next
    end
    _Done(done, round.leaves == 0x00 ? 0x00 : done, round.unread, round.as_own, round.handed)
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
    names::Set{Symbol}     # the names of the state
    computed::Dict{Symbol,Any}   # a name that an equation gives a value => the right side of that equation
    around::Set{Symbol}    # the inputs and the names that an equation gives a value, which Julia's methods have in common
end
_StateTexts(names=(), around=()) = _StateTexts(Dict{Symbol,_MethodText}(), Dict{Symbol,Any}(), Set{Symbol}(), Set{Symbol}(),
    Set{Symbol}(names), Dict{Symbol,Any}(), Set{Symbol}(around))
# `entries` are the names of the states that a text takes out of a list (`_name_entries`).
function _state_texts(caller, defs, layered=(), equations=(), defaults=(), fields=(), around=(), entries=())
    # A field with the name of a function of the module is a quantity.
    texts, s = _StateTexts(fields, around), _SyntaxScope(caller, Symbol[]; given=Set{Symbol}(fields))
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
        names = _handed_on(s, x)
        isempty(names) && return
        alone = always && !Meta.isexpr(_strip_block(x), (:if, :tuple)) && length(names) == 1
        texts.shared[name] = alone && !haskey(texts.shared, name) ? _name_parts(only(names)) : :some
    end
    for x in equations
        Meta.isexpr(x, :(=), 2) || continue
        lhs, rhs = x.args
        foreach(n -> n isa Symbol && (texts.computed[n] = rhs), Meta.isexpr(lhs, :tuple) ? lhs.args : Any[lhs])
        make!(n, v) = n isa Symbol && _can_make_state(caller, v) && push!(texts.held, n)
        make!(lhs, rhs)
        lhs isa Symbol && _makes_states(caller, rhs) && push!(texts.held, lhs)
        if Meta.isexpr(lhs, :tuple) && Meta.isexpr(rhs, :tuple) && length(lhs.args) == length(rhs.args)
            foreach((n, v) -> (make!(n, v); share!(n, v, true)), lhs.args, rhs.args)
        else
            share!(lhs, rhs, true)
        end
    end
    foreach(((n, x),) -> share!(n, x, false), defaults)
    union!(texts.held, entries)
    foreach(m -> union!(texts.held, _made_here!(Symbol[], m.body, caller, keys(texts.methods))), values(texts.methods))
    isempty(texts.held) || foreach(m -> _note_entries!(texts.held, m.body), values(texts.methods))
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
    own_names(m) = (own = [m.positional; m.keywords]; [own; collect(_entries_given(own, m.body))])
    while true
        found = [f for (f, m) in texts.methods if f ∉ texts.on_held &&
            any(x -> calls_held(x, own_names(m)), Any[m.body; collect(values(m.defaults))])]
        isempty(found) && return texts
        union!(texts.on_held, found)
    end
end
# Can `x` be the call of a state, as `averaging(rng)`? The module can get the name later, and the block around the text can
# give it to a state, whatever the module has under it. No state has the name of one of Julia's functions. The build can
# choose between two such calls, or between one and `nothing` (`_kr_chosen`).
function _can_make_state(caller, x)
    x isa Expr || return false
    x.head === :block && return !isempty(x.args) && _can_make_state(caller, last(x.args))
    x.head in (:if, :elseif) && return any(a -> _can_make_state(caller, a), x.args[2:end])
    x.head === :call && first(x.args) isa Symbol && isnothing(_julias_name(first(x.args), caller))
end

# Does `x` make a list of states, as `map(member, xs)` does where the module has the state `member`? The build holds one state
# for each entry (`_kernel_instances!`), entry 2 of the list `parts` as `parts_2`. It can choose such a list, as it can a state.
function _makes_states(caller, x)
    x isa Expr || return false
    x.head === :block && return !isempty(x.args) && _makes_states(caller, last(x.args))
    x.head in (:if, :elseif) && return any(a -> _makes_states(caller, a), x.args[2:end])
    x.head === :call && length(x.args) >= 3 && first(x.args) === :map && _named_state(caller, x.args[2])
end
_named_state(caller, f) = f isa Symbol && isdefined(caller, f) && getglobal(caller, f) isa _KernelState
# Is `x` the call of such a state, as `counter(0, 0.0)`? In an update the line `c = counter(0, 0.0)` makes one (`_kr_state_here`).
_makes_one_state(caller, x) = Meta.isexpr(x, :call) && _named_state(caller, first(x.args))
# Each name that an assignment in `x` gives a value, as often as one does. A write into a part, as `c.sum = 0.0`, is none.
function _names_given!(names::Vector{Symbol}, x)
    x isa Expr && x.head ∉ (:quote, :inert, :->) || return names
    _is_assigning(x) && foreach(t -> t isa Symbol && push!(names, t),
        Meta.isexpr(first(x.args), :tuple) ? first(x.args).args : x.args[1:1])
    foreach(a -> _names_given!(names, a), x.args)
    names
end
# The names that the lines of `x` give such a state. `own` are the methods of the text, where its calls still have the names
# that the author wrote: a method goes before a state of the module that has the same name.
function _made_here!(names::Vector{Symbol}, x, caller, own=())
    x isa Expr && x.head ∉ (:quote, :inert, :->) || return names
    Meta.isexpr(x, :(=), 2) && first(x.args) isa Symbol && _makes_one_state(caller, last(x.args)) &&
        first(last(x.args).args) ∉ own && push!(names, first(x.args))
    foreach(a -> _made_here!(names, a, caller, own), x.args)
    names
end
# The same text with `parts_2` for `parts[2]`, where `parts` is such a list and nothing in the text gives it another value.
# The names go to `found`.
function _name_entries(x, lists, found::Set{Symbol})
    x isa Expr && x.head ∉ (:quote, :inert) && !isempty(lists) || return x
    Meta.isexpr(x, :ref, 2) && first(x.args) in lists && last(x.args) isa Int &&
        return (push!(found, Symbol(first(x.args), :_, last(x.args))); Symbol(first(x.args), :_, last(x.args)))
    own = x.head === :-> ? _arrow_names(x) : x.head === :generator ? _generator_names(x) : Symbol[]
    any(in(lists), own) && return x
    _binds_names(x) && return _walk_names((part, names) -> _name_entries(part, setdiff(lists, names), found), x)
    Expr(x.head, Any[_name_entries(a, lists, found) for a in x.args]...)
end
# Has a state of the module a method `name`? Then the call of it on an argument, as `scaled(unit, x)`, can be that of a state
# which the method was handed, and the build is asked. A call of any other name keeps its place in its expression.
function _method_of_a_state(caller::Module, name::Symbol)
    for n in names(caller; all=true, imported=true)
        isdefined(caller, n) && !Base.isdeprecated(caller, n) || continue
        state = getglobal(caller, n)
        state isa _KernelState && isdefined(state.methods, name) && return true
    end
    false
end
# The names that the text `x` gives the entries of the lists in `held`: those of a loop over `zip` and of the function in a
# `map`. A call on such a name is asked of the build, as a call on the name of a held state is (`_may_call_member`).
function _note_entries!(held::Set{Symbol}, x)
    x isa Expr || return held
    names, lists = if x.head === :for && Meta.isexpr(first(x.args), :(=), 2) && Meta.isexpr(last(first(x.args).args), :call) &&
            first(last(first(x.args).args).args) === :zip
        first(first(x.args).args), last(first(x.args).args).args[2:end]
    elseif Meta.isexpr(x, :call) && length(x.args) >= 3 && first(x.args) === :map && Meta.isexpr(x.args[2], :->, 2)
        first(x.args[2].args), x.args[3:end]
    else
        nothing, ()
    end
    names = Meta.isexpr(names, :tuple) ? names.args : Any[names]
    for (n, list) in zip(names, lists)
        n isa Symbol && list isa Symbol && list in held && push!(held, n)
    end
    foreach(a -> _note_entries!(held, a), x.args)
    held
end

# The names that the text `x` gives the entries of the lists among `formals`, its arguments. Such a list can hold states, as
# an argument can be one. A call on such a name is asked of the build where a call on an argument is (`_method_of_a_state`).
_entries_given(formals, x) = setdiff!(_note_entries!(Set{Symbol}(formals), x), formals)

# The parts of an expression that Julia hands on without a copy. The value of `c ? a : b` is that of `a` or of `b`, a
# tuple and a named tuple hold what stands in them, and `vec(a)`, `a'` and `@view a[1:2]` are other views of `a`.
# `name` is called for each name among these parts and `other` for every other part, and what they return stands in
# the expression that comes back. These functions of Base and LinearAlgebra hand on their first argument, and those of
# `_SHARING_EACH` one of several. An entry of a written tuple, as `(a, b)[1]`, is one of its parts.
const _FIRST_SHARED = (:vec, :adjoint, :transpose, :reshape, :view, :selectdim, :dropdims,
    :Symmetric, :Hermitian, :LowerTriangular, :UpperTriangular, :UnitLowerTriangular, :UnitUpperTriangular)
const _SHARING = (_FIRST_SHARED..., :identity)
# `caller` is the module of the text, or the scope of a method, whose names hide the module's.
const _SHARING_EACH = (:ifelse, :something, :coalesce)
_is_sharing(caller, f, among=_SHARING) = _julias_name(f, caller) in among
# The functions of Julia that this package reads itself where a text calls them: a copy that it leaves out or makes, what
# hands on an argument or is a view of one, what a condition of the build asks, the range of a loop, `map` over a written
# tuple, `stack` of the results of a kernel, and a draw. For the module of the text `_julias_name` says whether the name is Julia's there.
# `bindings` and the block around the text can give the name another function too, and the pass sees neither. So every text
# with such a call asks the build once (`_kr_reads_julia`).
const _READ_BY_NAME = (:copy, :deepcopy, :copy!, :copyto!, _SHARING..., _SHARING_EACH..., _VIEWS..., :oftype, :convert,
    :isnothing, :isa, :!, :length, :size, _SIZE_COMPARISONS...,
    :Colon, :axes, :eachindex, :eachcol, :eachrow, :enumerate, :zip, :pairs, :map, :stack)
_is_read_by_name(caller::Module, f::Symbol) = f in _DRAW_FUNCTIONS || _julias_name(f, caller) in _READ_BY_NAME
_julias_name(f, s::_SyntaxScope) = _is_dotted_name(f) && first(_name_parts(f)) ∉ s.formals ? _julias_name(f, s.caller) : nothing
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
        return Expr(:tuple, (Meta.isexpr(a, :parameters) ? Expr(:parameters, Any[field(b) for b in a.args]...) :
            Meta.isexpr(a, :(=)) ? field(a) : Meta.isexpr(a, :...) ? other(a) : again(a) for a in x.args)...)
    elseif x.head === Symbol("'")
        return Expr(x.head, again(only(x.args)))
    elseif x.head === :ref && _is_tuple(x.args[1])
        return Expr(:ref, again(x.args[1]), Any[_each_name(other, caller, a) for a in x.args[2:end]]...)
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
        chosen = _julias_name(x.args[1], caller) === :ifelse ? 2 : 1
        return Expr(:call, x.args[1], (i < chosen ? other(a) : again(a) for (i, a) in enumerate(x.args[2:end]))...)
    elseif x.head === :macrocall && x.args[1] === Symbol("@view") && Meta.isexpr(last(x.args), :ref)
        array, at... = last(x.args).args
        return Expr(:macrocall, x.args[1:end-1]..., Expr(:ref, again(array), Any[_each_name(other, caller, a) for a in at]...))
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
    x.head === :call && return Expr(:call, x.args[1], Any[again(a) for a in x.args[2:end]]...)
    x.head === :tuple && return Expr(:tuple, Any[again(a) for a in x.args]...)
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
                                     #   (`_OF_ENTRIES`);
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
        i = findfirst(o -> (o.name === w.name || !(w.name isa Symbol) && o.name == w.name) && o.part == w.part &&
            (isempty(o.before) ? isempty(w.before) : issetequal(o.before, w.before)), found)
        if isnothing(i)
            push!(found, _way_with(w; calls=Any[_Among([w.calls])]))
            more = true
        else
            among = only(found[i].calls)
            among === get(w.calls, 1, nothing) && length(w.calls) == 1 && continue
            any(calls -> _same_calls(calls, w.calls), among.ways) || push!(among.ways, w.calls)
        end
    end
    more
end
# Whether the new list `b` says no more than `a`, which the name has already: it is as long and has every call of `a`,
# in whatever order. Then `b` asks for all that `a` asks for, so leaving it out loses no way, also if a call stood
# twice in a list. Every line of a long text brings hundreds of ways here, each to be compared with all that its name
# has. So no `Set` is made, and two calls are told apart by their functions first, which are names.
function _same_calls(a, b)
    length(a) == length(b) || return false
    for x in a
        found = false
        for y in b
            found = x === y || (x isa Tuple ? y isa Tuple && getfield(x, 1) === getfield(y, 1) && isequal(x, y) :
                x isa Pair && y isa Pair && isequal(x, y))
            found && break
        end
        found || return false
    end
    true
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
            for (c, answer) in zip(calls::Vector, answers)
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
    f in _DRAW_FUNCTIONS || _is_dotted_operator(f) ? empty(given) : _known_to_hand_on(_julias_name(f, s), given)
end
_known_to_hand_on(::Nothing, given) = given
_known_to_hand_on(f::Symbol, given) = f in _SHARING ? given[1:min(end, 1)] : f in (:oftype, :convert) ? given[2:end] :
    f in _MAKES_NEW && !(f in _OF_TWO && length(given) == 1) ? filter(a -> _holds_values(last(a)), given) : given
# Whether `x` is a view of an array, or the array itself, so that what stands at an index of it is a number or a new array.
_gives_array(s, x) = (x = _strip_block(x); Meta.isexpr(x, Symbol("'")) || Meta.isexpr(x, :macrocall) && x.args[1] === Symbol("@view") ||
    Meta.isexpr(x, :call) && _julias_name(first(x.args), s) in _FIRST_SHARED)
_holds_values(x) = Meta.isexpr(_strip_block(x), (:tuple, :vect, :comprehension, :generator, :->))
# The same for a name that the text binds: `t` in `let t = (w, v); collect(t) end`.
_name_holds_values(s, x, t) = _is_dotted_name(x) && haskey(t.given, first(_name_parts(x))) && any(_in_a_part, _name_ways(s, x, t))

function _ways(s, x, t::_WayText=_WayText())
    x = _strip_block(x)
    ways(y) = _ways(s, y, t)
    all_ways(ys) = reduce(vcat, Any[ways(y) for y in ys]; init=_Way[])
    _is_dotted_name(x) && return _name_ways(s, x, t)
    x isa Expr || return _Way[]
    h = x.head
    if h in (:if, :elseif)
        condition, arms = x.args[1], x.args[2:end]
        # In another text the names of a condition can be that text's own.
        _is_build_condition(condition) && !any(n -> haskey(t.given, n) || (!isempty(t.reading) && n in s.formals),
            _syntax_names!(Set{Symbol}(), condition)) || return all_ways(arms)
        return _Way[_way_with(w; calls=unique(Any[w.calls..., condition => i == 1]))
            for (i, arm) in enumerate(arms) for w in ways(arm)]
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
        root in _KERNEL_CONSTANTS || (isempty(fields) && _is_function_of(s, root)) && return _Way[]
        return _Way[_Way(_parts_said(s, _state_parts(s, _name_parts(x))))]
    elseif root in s.fresh
        # A name that this pass added stands for what it holds.
        found, held = _Way[], get(s.before, root, ())
        _visit_arms(s, get(s.texts, root, nothing)) do arm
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
    if _julias_name(f, s) in _OF_ENTRIES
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
# `fields` are the names of its state, and `own` those that it assigns and owns, as a method without `!` does.
function _returned_arguments(caller, name, positional, keywords, body, defaults; methods, pure, state, free::Bool, fields=(), own=())
    formals = [positional; keywords]
    given = _given_names!(union!(Set{Symbol}(formals), fields), body)
    s, t = _SyntaxScope(caller, formals; methods, pure, given, state, entries=_entries_given(formals, body)), _WayText()
    foreach(n -> t.given[n] = [_Way(n)], s.formals)
    for (n, value) in defaults
        t.given[n] = [_Way(n); _ways(s, value, t)]
    end
    ways = _value_ways_of(s, _method_body(s, name, _MethodText(positional, keywords, Dict{Symbol,Any}(), body, false)), t)
    names, roots = Symbol[], Vector{Any}[]
    for w in ways
        root = w.name === :__self__ ? :__self__ : first(_name_parts(w.name))
        root in s.formals || (free || root in own ? continue : (root = :__self__))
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
    # call gave a record, which is handed on as itself: there the build writes what the call gave. Of a number or an
    # array the method has a copy where it assigns the name, and nothing of that reaches the caller. A write into an array
    # does (`_shares_array`). The pass cannot tell which the name is, so every name is read both ways (`_beside`).
    own = argument && target isa Symbol && kind in (:anew, :written)
    own && !q.record && kind === :anew && return _NOTHING_DONE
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
        return _Done(done.falls | done.leaves, 0x00, done.unread, done.as_own | (on isa Vector{Symbol} && !_apart!(q, on)),
            done.handed)
    end
    is_update ? _handed_over(s, q, x, r) : _NOTHING_DONE
end
# What the call `x` does of an update whose text the state does not have: one from outside, or one of a state that it
# holds. The update knows a name of this state only by what it is given. A record it can write into, on some path. So it can
# into an array, and a number it cannot change: which of the two the name is, and what the update writes, the build knows
# (`_HANDED`). A method of this state that it is given can write each of the state's fields.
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
            done = _then(done, q.record ? _done(_UNTOUCHED | _WRITTEN) : _HANDED)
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
        return _Done(0x00, done.falls | done.leaves, done.unread, done.as_own, done.handed)
    elseif h in (:break, :continue)
        return _Done(0x00, _UNTOUCHED, false, false, false)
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
# The same for the target `a` of a copy. A name for its value holds a copy of an array, and that one would take the write.
_say_copy_after(a) = "give the step's result a name in a statement before the copy, which then writes into what `$a` " *
    "holds after the step"
_say_fill_after(a) = "give the step's result a name in a statement before the line, which then writes into what `$a` " *
    "holds after the step"
# What the pass makes of the name `a`, which Julia reads before the arguments `later` of `x`:
#   :itself   they write into its value and do not assign it anew: no hold
#   :before   every path through them assigns it anew, and none writes into the old value: the value from before
#   :maybe    some paths assign it anew and the others leave it alone
#   :tip      they do nothing to it that the pass can read: as the pass held a name before it read the steps
# `plain` is what that is where the name is a number or an array, and `what` where it is a record, which a method also
# writes through its argument. `given` says that a record is written and also assigned anew where a number or an array
# is only assigned anew: `what` is then the same as `plain`, and the name goes to the build, which knows which it is.
# `asks` says that the build is asked in any case: a step cannot be read for the name, hands it to an update that it cannot
# read, or does something to another name, which can stand for the same value.
function _beside(s, a, later, x, instead::String=_say_which(a))
    r, others = _own_reading(s), Vector{Symbol}[]
    name = first(_outer_parts(s, a, r))
    function read(record)
        q = _AskedName(name, Symbol[], record, others)
        done = foldl((d, b) -> _then(d, _does(s, q, b, r)), later; init=_NOTHING_DONE)
        all = done.falls | done.leaves
        what = all & _WRITTEN_THEN_ANEW != 0x00 || (all & _ANEW != 0x00 && all & _WRITTEN != 0x00) ? :both :
            all & _WRITTEN != 0x00 ? :itself : all == _ANEW ? :before : all & _ANEW != 0x00 ? :maybe : :tip
        what, done.unread | done.as_own | done.handed
    end
    (plain, asks_plain), (what, asks) = read(false), read(true)
    if plain === :both
        _refuse("`$a` before a later step of `$(_text_said(x))` that writes into it and also assigns it anew", instead)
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
# The name `a` that the copy `x` writes, as `w` in `copy!(w, step!(z))`. Julia takes the value of the name before the step
# and writes into it after it. A step that leaves the name alone or writes into its value changes nothing about that, so
# the name stands as it is: a held copy would take the write, and the name would keep what it had. Where every path
# through the steps gives the name another value, the copy goes into the old one, which no name has any longer, and so it
# goes into a held one here. Where only some paths do, no one statement is right.
function _copied_onto!(s, out, a, later, x)
    instead = _say_copy_after(a)
    found = _beside(s, a, later, x, instead)
    found.plain === :maybe && _refuse("`$a` before a later step of `$(_text_said(x))` that gives it another value on some " *
        "of its paths", instead)
    anew = found.plain === :before
    held = anew ? _hold!(s, out, a, later) : a
    # A held copy is right for a number and for an array alone, and the build is asked which the name is.
    _note_beside!(s, a, found, anew ? :onto_copy : :onto, anew)
    held
end
# The same for the name `a` whose array the line `x` writes entry by entry, as `w` in `w .= v .* step!()`: Julia finds the
# array before the step. Where only some paths of the step give the name another one, the build is asked whether the step
# that it has built can (`_kernel_beside`).
function _filled_beside!(s, out, a, later, x)
    (a in s.fresh || !_reads_quantity(s, a)) && return a
    found = _beside(s, a, later, x, _say_fill_after(a))
    anew = found.plain === :before
    held = anew ? _hold!(s, out, a, later) : a
    maybe = found.plain === :maybe
    _note_beside!(s, a, found, anew ? :fill_copy : maybe ? :fill_maybe : :fill, anew || maybe)
    held
end
# A name that this pass added holds a value of its own, which no step reaches. Julia hands on `w` itself where the name
# holds `w` before an inner step, as in `f((w, look!()), poke!())`, or a choice with a step in one arm, as
# `flag ? w : renewed!()`, and no statement of the pass gives the call both.
function _held_beside!(s, a::Symbol, later, x)
    v = get(s.texts, a, nothing)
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
    found.plain === :itself && _refuse("`$(_text_said(_as_written(s, v)))` before a later step of `$(_text_said(x))` that writes into `$n`", instead)
    _note_beside!(s, n, found, :copy, found.given || found.what === :itself)
end
# How such a name is held => the question whether a layer leaves the new value out: for the target of a copy and for the array
# that a line fills with words of their own.
const _HELD_ANEW = (; copy=:anew, name=:anew, onto_copy=:onto_anew, fill_copy=:fill_anew)
_is_held_anew(held::Symbol) = held in values(_HELD_ANEW)
# A name is held as the value from before where a step gives it another one. A layer in the place of that step can leave
# this out, so the build is asked whether one stands there (`_layer_left_out`).
function _note_beside!(s, a, found, held::Symbol, assigned::Bool)
    note!(held, assigned) = push!(s.beside, (; name=a, held, assigned, result=nothing, call="", calls=Any[], within=copy(s.within)))
    (found.asks || assigned) && note!(held, assigned)
    found.what in (:before, :maybe) && haskey(_HELD_ANEW, held) && note!(_HELD_ANEW[held], false)
    nothing
end
# The build is asked what `result` holds, the value of `call`: a number is a value of its own, and anything else can be
# what the name of the way stands for (`_kernel_beside`).
_note_lent!(s, w::_Way, result::Symbol, call) = push!(s.beside, (; w.name, held=:result, assigned=false, result,
    call=_text_said(_as_written(s, call)), w.calls, within=copy(s.within)))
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
# `v` with a name in the place of each part that can be the value of one of its names itself (`_lent`), where a later
# step can write into that value. The name holds what the part gives before the steps.
function _hold_lent!(s, out, v, later, x)
    at = Ref(out)
    function held(y)
        # A name that stands for a condition or for an index is not handed on.
        _is_dotted_name(y) && return y
        # What this pass holds has a value of its own, so `copy(keep(m))` is held without the copy.
        if Meta.isexpr(y, :call, 2) && _julias_name(y.args[1], s) in (:copy, :deepcopy)
            value = y.args[2]
            isempty(_reached(s, _ways(s, value), later)) && return y
            value in s.fresh || return _hold!(s, at[], value, later; text=y)
            s.texts[value] = Expr(:call, y.args[1], s.texts[value])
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
# The operand `a` of `x`, which Julia has read before the operands `later`. Where `x` is computed entry by entry (`joined`),
# such an operand is computed with it, after the steps, and before them Julia reads the operands of that one. That makes a
# difference where a step can write into a value that `a` reads. Elsewhere its value is held whole, as any other.
function _operand_beside!(s, out, a, later, x, joined::Bool=false)
    # A draw writes into its stream alone.
    steps = joined && _is_joined(a) ? filter(b -> !isnothing(_assignment_in(b)) || _writes_apart(s, b, a), later) : Any[]
    any(n -> _reaches(s, n, steps), _paths_read!(Any[], s, a)) && return _joined_beside!(s, out, a, later, x)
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
function _joined_beside!(s, out, a, later, x)
    operand(b) = Meta.isexpr(b, :parameters) ? Expr(:parameters, Any[operand(c) for c in b.args]...) :
        _operand_beside!(s, out, b, later, x, true)
    a.head === :. ? Expr(:., first(a.args), Expr(:tuple, Any[operand(b) for b in a.args[2].args]...)) :
        Expr(:call, first(a.args), Any[operand(b) for b in a.args[2:end]]...)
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
#   and is taken for one that changes nothing (`_note_late!`, `_note_moved!`). `:anew`, `:onto_anew` for the target
#   of a copy and `:fill_anew` for the array that a line fills are asked at a step that gives the name another value, for a
#   layer that leaves this out (`_note_beside!`);
# - `unread`: the pass cannot say what the step does to the name's value;
# - `as_own`: it can, if the name is no state that this one holds with an update of the same name;
# - `handed`: it gives the name to an update whose text the pass does not have, which can write into an array;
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
            question = (; e.name, e.held, unread=true, as_own=false, handed=false, through=false, assigned=false, others=(),
                e.result, e.call, e.within)
            Meta.isexpr(x, :call) && _can_run_held(s, x) && all(o -> first(o) != question, found) &&
                push!(found, question => Any[])
            continue
        end
        name, others = first(_outer_parts(s, e.name, r)), Vector{Symbol}[]
        done = map((false, true)) do record
            q = _AskedName(name, Symbol[], record, others, e.held === :result, true)
            _is_assigning(x) ? _assigns(s, q, x, r) : _called(s, q, x, r, true)
        end
        unread, as_own, handed = any(d -> d.unread, done), any(d -> d.as_own, done), any(d -> d.handed, done)
        if _is_held_anew(e.held)
            any(d -> (d.falls | d.leaves) & (_ANEW | _WRITTEN_THEN_ANEW) != 0x00, done) || continue
            question = (; e.name, e.held, unread=false, as_own=false, handed=false, through=false, assigned=true, others=(),
                e.result, e.call, e.within)
            all(o -> first(o) != question, found) && push!(found, question => Any[])
            continue
        end
        # Whether a result is the name's value itself, the pass does not know, so what the step does goes to the build.
        e.held === :result && (unread |= handed | any(_writes_into, done))
        assigned = e.assigned && any(d -> (d.falls | d.leaves) != _UNTOUCHED, done)
        unread || as_own || handed || assigned || !isempty(others) || continue
        through = !isempty(name) && get(s.state.shared, first(name), nothing) === :some
        question = (; e.name, e.held, unread, as_own, handed, through, assigned,
            others=Tuple(Any[_parts_said(s, o) for o in others]), e.result, e.call, e.within)
        i = findfirst(o -> first(o) == question, found)
        isnothing(i) ? push!(found, question => Any[e.calls]) : push!(last(found[i]), e.calls)
    end
    # A value can be that of a name by several ways, and one that holds is enough to ask about it. The question stands in
    # the arms `within`.
    asked = NamedTuple[]
    for (q, ways) in found
        question = q::NamedTuple
        if isempty(ways)
            push!(asked, (; question..., table=Any[], calls=Any[]))
        else
            table, calls = _way_table([ways], call -> call in question.within ? true : nothing)
            _comes_back(table, 1, _ -> false) && empty!(calls)
            push!(asked, (; question..., table, calls))
        end
    end
    asked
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
function _step_statement(s, targets, call, x)
    _note_call_written!(call, x)
    step = isnothing(targets) ? call : Expr(:kr_call, targets, call, false, !_is_method(s, first(call.args)))
    _ask_beside(s, step, x)
end
# The left side of the assignment `x`, with what Julia (1.10 to 1.13) reads of it before a step on the right and the step can
# change in names of their own:
# - with `.=` and `.+=` every index, as in `m[:, k] .= step!()`;
# - with `+=` an index that is computed, as in `w[3 - k] += step!()`. A name, or a field one dot deep, is read again when the
#   value is written;
# - with each of them and with `=` every index of an entry whose field is written, as in `table[k].b = step!()`. Else `=` finds
#   the place after the step.
# With `.=` and `.+=` Julia writes into the array that the name had before the step, also where the step gives the name
# another one, as `w .= v .* step!()` can (`_filled_beside!`).
function _place_before!(s, out, x)
    lhs, rhs = x.args
    _holds_step(s, rhs) || return lhs
    all = startswith(String(x.head), ".")
    onto(p) = all && _is_dotted_name(p) ? _filled_beside!(s, out, p, Any[rhs], x) : p
    Meta.isexpr(lhs, (:ref, :.)) || return onto(lhs)
    # The build refuses one entry of a matrix, in the words of the text (`_kr_entry_write`).
    Meta.isexpr(lhs, :ref) && count(!=(:(:)), lhs.args[2:end]) != 1 && return lhs
    again(i) = !(i isa Expr) || _is_dotted_name(i) && first(i.args) isa Symbol
    changed(i) = any(_paths_read!(Any[], s, i)) do n
        first(_name_parts(n)) in s.fresh || !_reads_quantity(s, n) && return false
        # An equation of the state can compute the name from what the step changes.
        found = _beside(s, n, Any[rhs], x)
        found.what !== :tip || found.asks || first(_name_parts(n)) in s.state.names
    end
    # The build has no `end` on the left, and refuses it in the words of the text.
    index(i) = i isa Union{Expr,Symbol} && i !== :(:) && !_mentions(i, :end) && changed(i) ?
        _operand_beside!(s, out, i, Any[rhs], x) : i
    object(p) = Meta.isexpr(p, :ref) ? Expr(:ref, object(first(p.args)), Any[index(i) for i in p.args[2:end]]...) :
        Meta.isexpr(p, :., 2) && !_is_dotted_name(p) ? Expr(:., object(first(p.args)), last(p.args)) : onto(p)
    (all || Meta.isexpr(lhs, :.)) && return object(lhs)
    x.head === :(=) && return lhs
    Expr(:ref, object(first(lhs.args)), Any[again(i) ? i : index(i) for i in lhs.args[2:end]]...)
end
# The assignment `x`, with what the build is asked there. It stands in an arm of an expression, if names stand before it.
# Of `a = b = value`, where `chained` says that `x` is `b = value`, Julia finds each place after the value.
function _lower_asked!(s, out, x, chained::Bool=false)
    from, pending = length(out), length(s.beside)
    chained |= x.head === :(=) && Meta.isexpr(last(x.args), :(=))
    _lower_place!(s, out, chained ? first(x.args) : _place_before!(s, out, x), last(x.args), x, chained)
    resize!(s.beside, pending)
    _ask_assignment!(s, out, from, x)
end
# Lower the step on the right before the write. Keep `.=` for a slice too, so that the result fills the selected
# shape and converts to its entry type. `place` already holds the array and indices that Julia selects before the step.
# A dotted update of a name such as `v .+= step!()` likewise writes into the array that `v` holds.
function _lower_place!(s, out::Vector{Any}, place, rhs, x, chained::Bool=false)
    fills = (x.head === :.= && Meta.isexpr(place, :ref)) || (startswith(String(x.head), '.') && _is_dotted_name(place))
    fills || return _lower_assignment!(s, out, Expr(:(=), place, rhs), chained)
    from = length(out)
    if _is_method_call(s, rhs)
        name = _fresh!(s, :value)
        _lower_assignment!(s, out, Expr(:(=), name, rhs))
        _assign!(s, out, place, name, Expr(:(=), name, _as_written(s, rhs)))
    else
        _lower_assignment!(s, out, Expr(:(=), place, rhs), chained)
    end
    map!(statement -> _filling(statement, place), @view(out[from+1:end]), @view(out[from+1:end]))
    nothing
end
_filling(x, place) = x
_filling(x::Expr, place) = Meta.isexpr(x, :(=), 2) && first(x.args) == place ? Expr(:.=, x.args...) :
    x.head in (:if, :elseif, :block) ? Expr(x.head, Any[_filling(a, place) for a in x.args]...) : x
# The same for the statements that `x` added to `out` after the first `from`.
function _ask_assignment!(s, out::Vector{Any}, from::Int, x)
    (isempty(s.beside) || length(out) == from) && return nothing
    statement = length(out) == from + 1 ? last(out) : _block(out[from+1:end])
    asked = _ask_beside(s, statement, x)
    asked === statement && return nothing
    resize!(out, from)
    push!(out, asked)
    nothing
end

# Whether `x` is computed entry by entry, as `f.(a)` and `a .+ b` are. Inside a larger one Julia computes it with that one.
_is_joined(x) = _is_dotted_call(x) || Meta.isexpr(x, :call) && _is_dotted_operator(first(x.args))

# Move the steps of `x` in front of the statement that uses it, in Julia's
# order of evaluation. `joined` says that the operands of `x` are those of such an expression.
function _lift!(s, out, x, joined::Bool=_is_joined(x))
    _holds_step(s, x) || return x
    if Meta.isexpr(x, :comprehension, 1)
        return only(_collect_cells!(s, out, only(x.args), (nothing,), (true,)))
    elseif Meta.isexpr(x, :call, 2) && first(x.args) === :stack ||
            Meta.isexpr(x, :call) && first(x.args) === :sum
        term = last(x.args)
        generator = Meta.isexpr(term, :comprehension, 1) ? only(term.args) : term
        if Meta.isexpr(generator, :generator) && _holds_step(s, generator)
            stack = first(x.args) === :stack
            collected = only(_collect_cells!(s, out, generator, (nothing,), (!stack,)))
            return stack ? collected : Expr(:call, x.args[1:end-1]..., collected)
        end
    end
    _maps_method(s, x) && return _map_list!(s, out, x)
    if _binds_within(x) && x.head !== :generator
        opened = _open_let!(s, out, x)
        isnothing(opened) || return opened
        _check_moved(s, x)
        if any(!isempty ∘ last, _parts_with_names(x, Symbol[]))
            pending = length(s.beside)
            _note_behind_names!(s, x)
            lifted = _lift_bound!(s, out, x)
            resize!(s.beside, pending)
            return lifted
        end
    end
    if x.head in (:&&, :||)
        name = _save!(s, out, _lift!(s, out, x.args[1]), :holds; text=x)
        rest = Any[]
        _assign!(s, rest, name, _lift!(s, rest, x.args[2]))
        push!(out, Expr(:if, x.head === :&& ? name : Expr(:call, :!, name), _block(rest)))
        return name
    elseif x.head in (:if, :elseif)
        length(x.args) == 3 || _refuse("the value of an `if` without `else`", "give both branches a value")
        _is_build_choice(x) && !_holds_call(s, x) && return _save!(s, out, x, :choice)
        name = _fresh!(s, :value)
        s.texts[name] = x
        condition = _lift!(s, out, _strip_block(x.args[1]))
        arms = Any[]
        for arm in x.args[2:3]
            push!(arms, _in_arm!((body, value) -> _assign!(s, body, name, _lift!(s, body, value)), s, arm))
        end
        _branch!(s, out, condition, arms...)
        return name
    elseif _is_method_call(s, x)
        # A local takes its layout from a quantity of the same name, so a draw's
        # result is not named `value`, which states often call a field.
        name = _fresh!(s, first(x.args) in values(_DRAW_METHODS) ? :draw : :value)
        s.texts[name] = x
        push!(out, _step_statement(s, (name,), _method_call!(s, out, x), x))
        return name
    elseif _broadcasts_method(s, x)
        _refuse("$(first(x.args)).(...)", "call the method in a loop, or broadcast an ordinary Julia function")
    elseif _is_entry_field(x)
        return _save!(s, out, _entry_field!(s, out, x), :entry; text=x)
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
    if _can_skip_step(s, x)
        any(_is_dotted_operator, x.args[2:2:end]) && _refuse(
            "a method or the field of an entry in the chained comparison `$x`, which has operators with and without a dot",
            "give the value a name in a line before this one")
        pending = length(s.beside)
        _holds_held_call(s, x) && _note_moved!(s)
        name = _lift_chain!(s, out, x)
        resize!(s.beside, pending)
        return name
    end
    # `f(x; scale)` says the name of the argument by the name of its value, which can change here.
    x.head === :parameters && (x = _kr_name_keywords(x))
    args = copy(x.args)
    operands = x.head === :tuple && any(a -> Meta.isexpr(a, :kw), args) ? _in_dotted_order(args) :
        _in_order(args, x.head === :. && x.args[2] isa QuoteNode ? (1:1) : x.head in (:call, :.) ? (2:length(args)) :
            x.head in (:kw, :(=)) ? (2:2) :
            x.head === :comparison ? (1:2:length(args)) : (1:length(args)))
    gathered, pending, unheld = Int[], length(s.beside), length(s.unheld)
    x.head === :comparison && _holds_held_call(s, x) && _note_moved!(s)
    for (n, i) in enumerate(operands)
        # Julia gathers the keywords here. One written with a comma that names a quantity is read now, after the steps
        # before the `;`, which stand in `out`, and before those after it.
        if Meta.isexpr(x.args[i], :parameters)
            for j in gathered
                args[j] = _operand_beside!(s, out, args[j], Any[x.args[i]], x)
            end
            _unheld_at!(s, out, unheld)
        end
        args[i] = joined && x.head === :. ? _lift!(s, out, args[i], true) : _lift!(s, out, args[i])
        # A later argument can change a quantity that Julia has already read (`_operand_beside!`).
        when = _read_when(x, args[i])
        when === :gathered && push!(gathered, i)
        when === :now || continue
        args[i] = _operand_beside!(s, out, args[i], Any[x.args[j] for j in operands[n+1:end]], x, joined)
        _unheld_at!(s, out, unheld)
    end
    resize!(s.beside, pending)
    _ask_unheld!(s, out, unheld)
    Expr(x.head, args...)
end

# `a < b < c` is `a < b && b < c` to Julia, with `b` computed once. So a later operand is computed only where the
# comparisons before it hold, and what is read there, as the root of a negative number, can be an error elsewhere. With
# dotted operators alone every operand is computed.
_can_be_skipped(x, i) = x.head === :comparison && i >= 5 && isodd(i) && !all(_is_dotted_operator, x.args[2:2:end])
_can_skip_step(s, x) = any(i -> _can_be_skipped(x, i) && _holds_step(s, x.args[i]), eachindex(x.args))
# Such a comparison, where a later operand has a call that comes to stand in front of the line: it stands in a branch there,
# as the right side of `&&` does (`_lift!`).
function _lift_chain!(s, out, x)
    left, middle = _lift!(s, out, x.args[1]), _lift!(s, out, x.args[3])
    middle isa Expr && !_is_dotted_name(middle) && (middle = _save!(s, out, middle, :operand; text=x.args[3]))
    name = _save!(s, out, Expr(:call, x.args[2], left, middle), :holds; text=x)
    later = length(x.args) == 5 ? Expr(:call, x.args[4], middle, x.args[5]) : Expr(:comparison, middle, x.args[4:end]...)
    rest = Any[]
    _assign!(s, rest, name, _lift!(s, rest, later))
    push!(out, Expr(:if, name, _block(rest)))
    name
end

# The fields of `(; a, z.b, c=x, r...)`, each with the name of its value.
_is_record(x) = Meta.isexpr(x, :tuple) && !isempty(x.args) &&
    (Meta.isexpr(first(x.args), :parameters) || all(a -> Meta.isexpr(a, :(=)), x.args))
# The field and the value of one entry of a named tuple as it is written, `a`, `z.a` or `a = x`. Another entry, as `r...`,
# names no field here: `(nothing, entry)`.
_entry_pair(e) = e isa Symbol ? (e, e) : Meta.isexpr(e, :., 2) && e.args[2] isa QuoteNode ? (e.args[2].value, e) :
    Meta.isexpr(e, (:kw, :(=)), 2) && first(e.args) isa Symbol ? (e.args[1], e.args[2]) : (nothing, e)
function _record_literal(s, out, x)
    entries = Meta.isexpr(first(x.args), :parameters) ? first(x.args).args : x.args
    length(x.args) == 1 || entries === x.args || _refuse("`$x`", "write a named tuple as `(; a, b=x)`")
    # Julia computes the fields from left to right. A name before a field with a step is read before that step
    # (`_name_beside!`); `later` are the values of the fields that follow.
    # `after` are the fields whose value is computed after every step (`_value_beside!`).
    pending, unheld, after = length(s.beside), length(s.unheld), Pair{Symbol,Any}[]
    function named(v, stem, later)
        steps = any(b -> _writes_state(s, b), later)
        # `copy(w)` is `w` here, since the fields of a named tuple are copied. Before a step it is copied at once. The build
        # is told that the author wrote it (`_CopiedField`).
        _is_copy(s, v) && return steps ? _hold!(s, out, last(v.args); text=v) : last(v.args)
        _is_record(v) || (v = _hold_lent!(s, out, _lift!(s, out, v), later, x))
        _is_dotted_name(v) && return _name_beside!(s, out, v, later, x, steps, true)
        apart = _value_beside!(s, out, v, later, x, steps, true)
        if !isnothing(apart)
            name = _fresh!(s, stem)
            s.texts[name] = v
            push!(after, name => apart)
            return name
        end
        if !_is_record(v)
            saved = _save!(s, out, v, stem)
            _note_saved!(s, saved, v, later)
            return saved
        end
        name = _fresh!(s, stem)
        s.texts[name] = v
        push!(out, Expr(:(=), name, _record_literal(s, out, v)))
        name
    end
    value(e) = Meta.isexpr(e, :...) ? only(e.args) : e isa Symbol || Meta.isexpr(e, :., 2) ? e : last(e.args)
    record = Expr(:kr_record, map(eachindex(entries)) do i
        e, later = entries[i], Any[value(b) for b in entries[i+1:end]]
        k, v = Meta.isexpr(e, :...) ? (nothing, only(e.args)) : e isa Symbol ? (e, e) :
            Meta.isexpr(e, :., 2) ? (e.args[2].value, e) : e.args
        given = named(v, something(k, :record), later)
        _unheld_at!(s, out, unheld)
        _is_copy(s, v) ? _CopiedField(k, given) : k => given
    end...)
    resize!(s.beside, pending)
    _ask_unheld!(s, out, unheld)
    foreach(((name, v),) -> _lower_assignment!(s, out, Expr(:(=), name, v)), after)
    record
end
# The field `name=copy(value)` of a named tuple. It reads as the pair `name => value`.
struct _CopiedField
    name::Union{Nothing,Symbol}
    value::Any
end
Base.first(f::_CopiedField) = f.name
Base.last(f::_CopiedField) = f.value
Base.iterate(f::_CopiedField, i=1) = i > 2 ? nothing : (getfield(f, i), i + 1)
_is_copy(caller, x) = Meta.isexpr(x, :call, 2) && first(x.args) isa Symbol && _is_dotted_name(last(x.args)) &&
    _julias_name(first(x.args), caller) in (:copy, :deepcopy)

# A method takes names: evaluate every other argument first. Julia reads a name when it comes to it. `later` are
# the arguments that it computes after `a`: where one of them has a step that can overwrite what `a` names, the
# name is held before that step or left as it is (`_name_beside!`). A name that Julia reads only when it makes the
# call is given no `later`, and one that it reads where it gathers the keywords is asked there, against the steps
# after the `;` (`_read_when`).
#
# An argument that the author gave by a name is a value that someone holds under that name, also where this pass holds
# it before a step. Every other argument is a value that the call itself made, and the build is told the name that this
# pass gives it (`s.made`, `_kernel_made!`): nobody else holds it, or the build refuses an update that writes it
# (`_kernel_tells_no_part`).
function _method_call!(s, out, x)
    # `late` are the arguments whose value is computed after every step (`_value_beside!`).
    pending, unheld, late = length(s.beside), length(s.unheld), Pair{Symbol,Any}[]
    # `formal` is the name that the update has for the argument, where the pass has the update's text.
    function argument(a, stem, later, formal)
        steps, named = any(b -> _overwrites(s, b, a), later), _is_dotted_name(a)
        a = _hold_lent!(s, out, _lift!(s, out, a), later, x)
        if _is_dotted_name(a)
            named || a isa Symbol && push!(s.made, a)
            return _name_beside!(s, out, a, later, x, steps, true, _writes_argument(s, x, formal))
        end
        if _is_names(a)
            return Expr(:tuple, Any[_name_beside!(s, out, b, later, x, steps, true, true) for b in a.args]...)
        end
        apart = _value_beside!(s, out, a, later, x, steps, true, true)
        if !isnothing(apart)
            name = _fresh!(s, stem)
            s.texts[name] = a
            push!(s.made, name)
            push!(late, name => apart)
            return name
        end
        name = _save_whole!(s, out, a, stem)
        _note_saved!(s, name, a, later)
        push!(s.made, name)
        name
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
                _unheld_at!(s, out, unheld)
            end
            for (m, kw) in enumerate(given)
                Meta.isexpr(kw, :...) && _refuse("splatted keywords in $(first(x.args))", "name each keyword")
                k, v = kw isa Symbol ? (kw, kw) : Meta.isexpr(kw, :., 2) ? (kw.args[2].value, kw) : kw.args
                # The keywords after a `;` are computed from left to right, after every other argument.
                when = comma ? _read_when(x, Expr(:kw, k, v)) : :now
                push!(keywords, Expr(:kw, k, argument(v, k, when === :now ? Any[given[m+1:end]; after] : Any[], k)))
                _unheld_at!(s, out, unheld)
                when === :gathered && push!(gathered, length(keywords))
            end
        else
            Meta.isexpr(a, :...) && _refuse("splatted arguments in $(first(x.args))", "name each argument")
            formal = isnothing(text) ? nothing : get(text.positional, length(positional) + 1, nothing)
            onto = isempty(positional) && first(x.args) in _COPIES && length(x.args) == 3 && _is_dotted_name(a)
            push!(positional, onto ? _copied_onto!(s, out, a, after, x) :
                argument(a, :argument, _read_when(x, a) === :now ? after : Any[], formal))
            _unheld_at!(s, out, unheld)
        end
    end
    resize!(s.beside, pending)
    _ask_unheld!(s, out, unheld)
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
# `names` are the names the generator binds for that part: none for a range. A
# `local` in the term is the term's own too.
function _walk_generator(walk, x::Expr)
    term, condition, variables, ranges = _generator_parts(x)
    names, none, clauses = _generator_names(x), Symbol[], Any[]
    for i in eachindex(variables)
        push!(clauses, Expr(:(=), variables[i], walk(ranges[i], none)))
    end
    term = walk(term, _declared_names!(copy(names), term))
    isnothing(condition) && return Expr(:generator, term, clauses...)
    Expr(:generator, term, Expr(:filter, walk(condition, names), clauses...))
end
# Whether the expression `x` binds names for its own parts: a `let`, a loop, a function that it defines, as `f(u) = 2u`, or
# a `try`. Such a name is gone with it, so it is none of the method's or of the state's, which may have one that is
# called the same. A generator and `u -> 2u` have their own walks.
_binds_names(x) = x isa Expr && (x.head in (:let, :for, :while, :try) || Meta.isexpr(x, :function, 2) || _kr_method(x))
# Such an expression with `walk(part, names)` in the place of each part, in the order in which the parts run. A value of
# the head has the names that the head has bound before it: a value of a `let`, a range, or the default of an argument.
# The body has all of them, and those that it declares. What stands on the left in the head stays as it is written.
function _walk_names(walk, x::Expr)
    block(names, body) = walk(body, _declared_names!(names, body))
    # The name behind `catch` is read in the block that it begins. A part that the text leaves out is `false`.
    x.head === :try && return Expr(:try, Any[i == 2 || a === false ? a :
        block(i == 3 && x.args[2] isa Symbol ? Symbol[x.args[2]] : Symbol[], a) for (i, a) in enumerate(x.args)]...)
    head, body = x.args
    names = Symbol[]
    function bound(a)
        Meta.isexpr(a, (:block, :parameters)) && return Expr(a.head, Any[bound(b) for b in a.args]...)
        made = _kr_method(a) ? walk(a, copy(names)) : Meta.isexpr(a, (:(=), :kw), 2) ?
            Expr(a.head, first(a.args), walk(last(a.args), copy(names))) : a
        _bound_names!(names, a)
        made
    end
    if x.head in (:let, :for)
        head = bound(head)
    elseif x.head === :while
        head = walk(head, copy(names))
    else
        call = _kr_signature_call(head)
        arguments = copy(call.args)
        # The defaults of the keywords come last. The parser puts them first.
        for i in sort(eachindex(arguments); by=i -> Meta.isexpr(arguments[i], :parameters))
            arguments[i] = bound(arguments[i])
        end
        _bound_types!(names, head)
        head = _replace_node(head, call, Expr(call.head, arguments...))
    end
    Expr(x.head, head, block(names, body))
end
# The names that the target or the argument `t` binds: `a`, `a::T`, `a, b`, `(; a, b)`, `a...`, and `a` with a value. Of
# a function that is defined it is the function's. `::T` binds none, and `outer a` is a name that is bound already.
function _bound_names!(names, t)
    t isa Symbol && push!(names, t)
    t isa Expr || return names
    # The parser reads the arguments of `(a; b) -> ...` as a block.
    if t.head in (:tuple, :parameters, :block)
        foreach(a -> _bound_names!(names, a), t.args)
    elseif t.head in (:(=), :kw, :..., :call, :where, :<:) || Meta.isexpr(t, :(::), 2)
        _bound_names!(names, first(t.args))
    elseif t.head !== :(::) && t.head !== :outer
        throw(ArgumentError("an expression of a kernel cannot give a value to `$t` where a name begins; write a plain name " *
            "there, or plain names in a tuple"))
    end
    names
end
# The parameters of a method, as the `T` of `f(x::T) where T<:Real`.
function _bound_types!(names, header)
    Meta.isexpr(header, (:where, :(::))) || return names
    header.head === :where && foreach(t -> _bound_names!(names, t), header.args[2:end])
    _bound_types!(names, first(header.args))
end
# The names that the body `x` declares for the whole of it: by a `local`, also in a block and in an arm, which bind none
# themselves, and by the definition of a function. When separating a method's explicit locals, take only `local`
# declarations and check that each names a variable the method can assign.
function _declared_names!(names, x; explicit=false)
    x isa Expr && x.head ∉ (:->, :generator, :quote) || return names
    if x.head === :local
        for a in x.args
            explicit ? push!(names, _explicit_name(a)) : _bound_names!(names, a)
        end
    elseif _binds_names(x)
        !explicit && _kr_method(x) && _bound_names!(names, first(x.args))
    else
        foreach(a -> _declared_names!(names, a; explicit), x.args)
    end
    names
end
# The names of the body of `x`, an anonymous function: its arguments, and what the body declares.
_arrow_names(x::Expr) = _declared_names!(_kr_own_names(first(x.args)), last(x.args))
# These parts, each with its names, for whoever collects something of them.
function _named_parts(x::Expr)
    parts = Pair{Any,Vector{Symbol}}[]
    _walk_names((part, names) -> (push!(parts, part => names); part), x)
    parts
end
# Whether `x` reads one of `names`. What a function, a generator, a loop or a `let` in it binds is its own, and the name
# of a keyword or of a field, as in `f(x; n=y)` and `(; n=y)`, is none that it reads.
function _reads_any(x, names)
    x isa Symbol && return x in names
    x isa Expr && !isempty(names) || return false
    inside(part, bound) = _reads_any(part, setdiff(names, bound))
    x.head === :-> && return inside(last(x.args), _arrow_names(x))
    if x.head === :generator
        found = false
        _walk_generator((part, bound) -> (found |= inside(part, bound); part), x)
        return found
    end
    _binds_names(x) && return any(((part, bound),) -> inside(part, bound), _named_parts(x))
    x.head === :kw && return _reads_any(last(x.args), names)
    any(a -> _reads_any(x.head === :tuple && Meta.isexpr(a, :(=), 2) ? last(a.args) : a, names), x.args)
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
function _is_slice_map(s, x)
    Meta.isexpr(x, :(=), 2) && x.args[1] isa Symbol || return false
    made = x.args[2]
    Meta.isexpr(made, :comprehension, 1) || return false
    generator = only(made.args)
    Meta.isexpr(generator, :generator) || return false
    all(r -> !isnothing(_slice_range(r)), generator.args[2:end]) ||
        length(generator.args) == 2 && _holds_call(s, first(generator.args))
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
    Meta.isexpr(cell, :., 2) && _is_dotted_name(cell) || return nothing
    path = _name_parts(cell)
    first(path) === range.args[1] || return nothing
    range.args[2], length(path) == 2 ? path[2] : Tuple(path[2:end]), number
end

# For `n = length(v)` followed by `1:n`, the result has the length of v.
# A scalar layout for n alone cannot tell us how many elements to store.
function _cell_counted_range(s, out, var, upper)
    if upper isa Symbol && upper ∉ s.state.around && upper ∉ s.formals
        for line in Iterators.reverse(out)
            if Meta.isexpr(line, :(=)) && first(line.args) === upper
                upper = last(line.args)
                break
            end
            assigned = Symbol[]
            _kernel_locals!(assigned, line)
            (upper in assigned || _calls_writer(s, line)) && return nothing
        end
    end
    Meta.isexpr(upper, :call, 2) && first(upper.args) === :length && _is_dotted_name(last(upper.args)) ||
        return nothing
    var, last(upper.args), 0
end

# The receiver of a call may be a held state. Only the build knows
# which method it calls and whether that method advances a stream.
function _check_cell_call!(x)
    x isa Expr || return
    if x.head === :kr_call
        x.args[3] = true
    elseif x.head !== :quote
        foreach(_check_cell_call!, x.args)
    end
end

# Read all requested fields in the same round. The record returned by
# the call has one cell's lifetime, even when several fields are kept.
function _collect_cells!(s, out, generator, paths, numbers)
    Meta.isexpr(generator, :generator, 2) && Meta.isexpr(last(generator.args), :(=), 2) ||
        _refuse("a method in this generator", "call it over one array or axis")
    cell, (var, range) = first(generator.args), last(generator.args).args
    draws(x) = x isa Expr && (x.head === :call && first(x.args) in values(_DRAW_METHODS) || any(draws, x.args))
    if draws(cell) || _kr_calls_update(cell, false)
        _refuse("a method, a draw or the field of an entry inside a generator",
            "write a loop over its range and make each of them a statement there")
    end
    slice = _slice_range(last(generator.args))
    counted = Meta.isexpr(range, :call, 3) && first(range.args) === :(:) && range.args[2] == 1
    counted && (slice = _cell_counted_range(s, out, var, last(range.args)))
    var isa Symbol && (!isnothing(slice) || _is_dotted_name(range)) ||
        _refuse("a method in `$generator`", "call it over an array, `eachindex` or `axes`")
    source = isnothing(slice) ? range : slice[2]
    axis = isnothing(slice) ? -1 : first(range.args) === :eachindex ? 0 : slice[3]
    _is_dotted_name(source) || (source = _save!(s, out, _lift!(s, out, source), :collection))
    i, v = _fresh!(s, :index), _fresh!(s, :element)
    count = axis <= 0 ? Expr(:call, :length, source) : Expr(:call, :size, source, axis)
    n = _save!(s, out, count, :count; text=_NO_TEXT)
    body = Any[]
    isnothing(slice) && _assign!(s, body, v, Expr(:ref, source, i))
    cell = _put_names(cell, Dict(var => (isnothing(slice) ? v : i)))
    term = _fresh!(s, :cell)
    _lower_assignment!(s, body, Expr(:(=), term, cell))
    foreach(_check_cell_call!, body)
    results = map(paths, numbers) do path, number
        field = isnothing(path) ? term : foldl((x, key) -> Expr(:., x, QuoteNode(key)),
            path isa Symbol ? (path,) : path; init=term)
        target = _fresh!(s, :collected)
        push!(body, Expr(:(=), target, Expr(:kr_collect, field, i, source, axis, number)))
        target
    end
    push!(out, Expr(:for, Expr(:(=), i, Expr(:call, :(:), 1, n)), _block(body)))
    results
end

# `map((x, y) -> cell, xs, ys)` whose cell calls a method, over tuples whose length the build knows: the loop
# `for (x, y) in zip(xs, ys)`, which the build writes once for each entry (`_kernel_zip`), with the cell as its body. The
# name of the cell stands for another value in each of them, and the loop hands these on as a tuple. So the cells can
# differ in size, be records, and hold what the build fixed.
function _map_list!(s, out, x)
    (header, cell), lists = x.args[2].args, x.args[3:end]
    names, cell = Meta.isexpr(header, :tuple) ? header.args : Any[header], _strip_block(cell)
    said = "`$(_as_written(s, Expr(:call, :map, Expr(:->, header, cell), lists...)))`"
    length(names) == length(lists) && all(n -> n isa Symbol, names) && all(_is_dotted_name, lists) ||
        _refuse("a method in $said", "give the function one name for each list, and each list a name of its own")
    Meta.isexpr(cell, :block) && _refuse("a method in a function of several lines in `map`",
        "make these lines a method of the state, and call it for each entry")
    _kr_calls_update(cell, false) && _refuse("an update or a draw in $said",
        "write a loop over `zip` and make the call a statement there")
    parts = Symbol[_fresh!(s, n === :_ ? :part : n) for n in names]
    for of_list in (s.state.held, s.entries), (n, part) in zip(names, parts)
        n in of_list && push!(of_list, part)
    end
    term, body = _fresh!(s, :cell), Any[]
    _lower_assignment!(s, body, Expr(:(=), term, _put_names(cell, Dict{Symbol,Any}(zip(names, parts)))))
    foreach(_check_cell_call!, body)
    range = Expr(:call, :zip, Expr(:parameters, Expr(:kw, :gather, QuoteNode(term))), lists...)
    push!(out, Expr(:for, Expr(:(=), Expr(:tuple, parts...), range), _block(body)))
    made = _fresh!(s, :mapped)
    s.texts[made] = x
    push!(out, Expr(:(=), made, Expr(:kr_gathered, QuoteNode(term))))
    made
end

# A field is a name or a path of names. Collect both in one element type:
# widening a vector as the first path appears calls Base.similar on an
# unknown type, so loading a new method of similar can invalidate the builder.
_slice_paths(results) = Tuple(Union{Symbol,Tuple}[r[1] for r in results])

function _slice_map(s, x, results)
    name, generator = x.args[1], only(x.args[2].args)
    # A numerical comprehension is one equation. It can index any
    # dimension and have more than one axis or a choice in the cell.
    isempty(results) && return x
    if _holds_call(s, first(generator.args)) || any(r -> r[1] isa Tuple, results)
        return Expr(:(=), Expr(:tuple, (r[2] for r in results)...),
            Expr(:kr_cells, generator, _slice_paths(results), Tuple(r[3] for r in results)))
    end
    # Fold reads of individual numbers into the cell expression before
    # handing the comprehension to ReactiveKernels. No array of records
    # crosses an equation boundary.
    function projected()
        all(last, results) || _refuse("stacked results over these axes",
            "stack slices along one last axis, or use a loop")
        statements = Any[]
        for (field, target, _) in results
            term = Expr(:., first(generator.args), QuoteNode(field))
            terms = Expr(:comprehension, Expr(:generator, term, generator.args[2:end]...))
            push!(statements, Expr(:(=), target, terms))
        end
        _block(statements)
    end
    supported = "`[cell(A[:, j], b) for j in axes(A, 2)]`"
    length(generator.args) == 2 || return projected()
    cell, (j, array, axis) = generator.args[1], _slice_range(generator.args[2])
    Meta.isexpr(cell, :call) && cell.args[1] isa Symbol && !Base.isoperator(cell.args[1]) &&
        !any(a -> Meta.isexpr(a, :parameters) || Meta.isexpr(a, :kw) || Meta.isexpr(a, :...), cell.args[2:end]) ||
        _refuse("the comprehension `$(_as_written(s, x.args[2]))`", "call one kernel in its cell, with its inputs by position, as in $supported")
    cell.args[1] in s.methods && _refuse("the method $(cell.args[1]) in the cell of a comprehension",
        "call a kernel there, as in $supported, and a method in a loop")
    arguments, ranks = Any[], Int[]
    for a in cell.args[2:end]
        sliced = Meta.isexpr(a, :ref) && length(a.args) >= 2 && a.args[end] === j && all(==(:(:)), a.args[2:end-1])
        whole = sliced ? a.args[1] : a
        _mentions(whole, j) && return projected()
        push!(arguments, whole)
        push!(ranks, sliced ? length(a.args) - 1 : 0)
    end
    any(i -> arguments[i] == array && ranks[i] == axis, eachindex(ranks)) ||
        _refuse("`for $j in $(_as_written(s, generator.args[2].args[2]))` without a slice of that axis in the cell",
            "slice the array it counts, as in $supported")
    targets = [r[2] for r in results]
    Expr(:(=), length(targets) == 1 ? only(targets) : Expr(:tuple, targets...),
        Expr(:kr_map, cell.args[1], Expr(:tuple, arguments...), Tuple(ranks),
            _slice_paths(results), Tuple(r[3] for r in results)))
end

function _lower_comprehensions(s, body)
    names = Symbol[]
    find(x) = x isa Expr && (_is_slice_map(s, x) && push!(names, x.args[1]); foreach(find, x.args))
    find(body)
    isempty(names) && return body
    allunique(names) || _refuse("two comprehensions with one name", "give each a name of its own")
    read_here = _read_names!(Set{Symbol}(), body)
    for name in names
        name in read_here || name in s.state.around || name in s.formals ||
            _refuse("the comprehension `$name` without a read of its results",
                "read each result by name, as in `[t.value for t in $name]` or `stack(t.slope for t in $name)`")
    end
    # For every comprehension, the results that are read: the result, the name
    # it gets here, and whether every cell gives one number.
    reads = Dict(n => Tuple{Union{Symbol,Tuple},Symbol,Bool}[] for n in names)
    function read(x)
        x isa Expr || return x
        found = _slice_read(x)
        isnothing(found) || haskey(reads, found[1]) || (found = nothing)
        isnothing(found) && return Expr(x.head, (read(a) for a in x.args)...)
        name, result, number = found
        i = findfirst(r -> r[1] === result, reads[name])
        if isnothing(i)
            label = result isa Symbol ? result : join(result, "_")
            push!(reads[name], (result, _fresh!(s, Symbol(name, :_, label)), number))
            s.texts[reads[name][end][2]] = x
            return reads[name][end][2]
        end
        reads[name][i] = (result, reads[name][i][2], number || reads[name][i][3])
        reads[name][i][2]
    end
    define(x) = x isa Expr ? (_is_slice_map(s, x) ? _slice_map(s, x, reads[x.args[1]]) : Expr(x.head, (define(a) for a in x.args)...)) : x
    body = define(read(body))
    for n in names
        isempty(reads[n]) && continue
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
            before, s.said[] = s.said[], _said_alone(_condition_said(x.args[1]))
            condition = _lift!(s, out, _strip_block(x.args[1]))
            arms = Any[x.args[2], length(x.args) == 3 ? x.args[3] : _block(())]
            if any(_never_falls, arms)
                lowered = Tuple{Vector{Any},_Exits}[]
                for arm in arms
                    body = Any[]
                    reach = _never_falls(arm) ? _statements(arm) : vcat(_statements(arm), rest)
                    push!(lowered, (body, _lower_statements!(s, body, reach, loop)))
                end
                _branch!(s, out, condition, (_block(first(a)) for a in lowered)...)
                s.said[] = before
                return _either(exits, _either(last(lowered[1]), last(lowered[2])))
            end
            s.said[] = before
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

# A write into one of two places, as in `copy!(c ? w : v, y)`, `(c ? w : v) .= y` and `(c ? p : q).x[1] += 2`, is that write
# in each arm of an `if`. Julia takes the condition first and the right side after it, in both texts. Only `place[i] = y`
# takes the right side first, so a call there that can write is refused.
function _write_in_arms(s, x)
    at = x.head === :call ? (length(x.args) == 3 && first(x.args) in _COPIES ? 2 : 0) : Int(_is_assigning(x))
    choice = iszero(at) ? nothing : _chosen_place(x.args[at])
    isnothing(choice) && return x
    if x.head === :(=) && Meta.isexpr(x.args[1], :ref) && any(a -> _holds_step(s, a), x.args)
        order = "for indexed `=`, Julia evaluates the whole right side first, then selects the array and evaluates the indices in order. "
        advice = if _holds_step(s, x.args[1])
            "Keep steps in the choice or indices at those points, under their original conditions"
        else
            "Save the whole right side in a fresh local name, keeping earlier reads and guards in place. Assign that value " *
                "to the original target. If the right side chooses between different types, compute and write each value inside its arm"
        end
        _refuse("`$(_text_said(x))`, which combines a step with an indexed write to a choice of arrays", order * advice)
    end
    function arm(place)
        value = _strip_block(place)
        y = copy(x)
        # In `(c ? m[:, i] : w) .= step!()` Julia takes the value of the slice, a copy. Substitution would
        # turn it into a view. Give the copy a name in its arm before running the right side, even when the
        # result is discarded. In `(c ? m : n)[:, i] .= step!()` the indexing belongs to the write itself.
        if x.args[at] === choice && startswith(String(x.head), '.')
            if _chosen_slice(value)
                name = _fresh!(s, :slice)
                y.args[at] = name
                return _block((Expr(:(=), name, value), y))
            elseif Meta.isexpr(value, :ref) || !(_written_root(value) isa Symbol || Meta.isexpr(value, (:if, :elseif), 3))
                _refuse("`$(_text_said(value))` as a choice of where to write in `$(_text_said(x))`",
                    "the build cannot tell which array would change. Keep the choice before the right side. " *
                    "For a view, write through the original array at the corresponding indices in that arm")
            end
        end
        y.args[at] = _replace_node(x.args[at], choice, value)
        _block((y,))
    end
    Expr(:if, choice.args[1], arm(choice.args[2]), arm(choice.args[3]))
end
_chosen_slice(x) = Meta.isexpr(x, :ref) && _is_dotted_name(first(x.args)) && :(:) in x.args[2:end]
# The choice that `place` starts from: `c ? w : v` itself, and that of `(c ? p : q).x` and of `(c ? w : v)[i]`.
_chosen_place(x) = Meta.isexpr(x, (:if, :elseif), 3) ? (any(a -> Meta.isexpr(_strip_block(a), :block), x.args[2:3]) ? nothing : x) :
    Meta.isexpr(x, (:., :ref)) ? _chosen_place(first(x.args)) : nothing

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
    _write_in_arms(s, x)
end

function _lower_block(s, xs, loop)
    out = Any[]
    exits = _lower_statements!(s, out, _statements(xs), loop)
    _block(out), exits
end

function _lower_statement!(s, out, x, loop)
    (x isa Union{Nothing,Bool,Number} || x === :nothing) && return _FALLS
    x isa Expr && x.head !== :kr_given || (push!(out, x); return _FALLS)
    before, x = s.said[], _statement_form(s, x)
    s.said[] = x.head === :if ? _said_alone(_condition_said(x.args[1])) : get(s.ends, x, _said_alone(x))
    exits = _lower_authored!(s, out, x, loop)
    s.said[] = before
    exits
end
function _lower_authored!(s, out, x, loop)
    if x.head === :block
        return _lower_statements!(s, out, x.args, loop)
    elseif x.head === :if
        condition = _lift!(s, out, _strip_block(x.args[1]))
        lowered = [_lower_block(s, arm, loop) for arm in x.args[2:end]]
        _branch!(s, out, condition, first.(lowered)...)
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
        from, pending = length(out), length(s.beside)
        if _holds_step(s, rhs) || _is_entry_field(lhs)
            lhs = _place_before!(s, out, x)
            _lower_place!(s, out, lhs, Expr(:call, _kr_updates[x.head], lhs, rhs), x)
            resize!(s.beside, pending)
        else
            _update_by_maps!(s, out, x)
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
    lifted = _lift!(s, out, x)
    from = length(out)
    Meta.isexpr(lifted, :.=, 2) ? _update_by_maps!(s, out, lifted) : push!(out, lifted)
    _is_assigning(x) && _ask_assignment!(s, out, from, x)
    _FALLS
end
# The assignment `x`, as `a += sum(map(f, xs))` or `a .= map(f, xs)`, whose sides hold no step.
function _update_by_maps!(s, out, x)
    lhs, rhs = x.args
    _by_maps!((out, v) -> push!(out, v === rhs ? x : Expr(x.head, lhs, v)), s, out, rhs)
end

# An argument that names an update, as in `step!(f, z) = f(z)`, is known only
# when the method is built. So is the update of a state held under a name, as
# in `empty!(window)`: a name ending in `!` is an update wherever it stands as
# a statement, whatever Julia function shares the name.
_is_statement_call(s, x, formals=s.formals) = first(x.args) isa Symbol &&
    (first(x.args) in formals || !isdefined(s.caller, first(x.args)) ||
        (first(x.args) ∉ _COPIES && _names_update(first(x.args))))

# `a, = value`, or `(a,) = value`: in Julia `a` is the first entry of the value. One name beside one value is taken as
# a plain assignment here (`_kr_names_assignment`, `_src_math`), which would give `a` the value whole. An equation of
# a state with a call on the right takes each name's entry by its index, and gives the call's result the layout of
# the names on the left alone (`_kr_assign`), so one name beside a call with two results is not known to build. The
# form is refused where the definition is read, in an update and in an equation. `(a,) = (x,)` is the one entry of a
# tuple that the text writes, and `(; a) = r` is a field by its name: both mean what they mean in Julia.
_takes_first_entry(lhs, rhs) = Meta.isexpr(lhs, :tuple, 1) && !Meta.isexpr(only(lhs.args), :parameters) &&
    !(Meta.isexpr(rhs, :tuple, 1) && !Meta.isexpr(only(rhs.args), (:parameters, :(=), :kw)))
# The same form as a part of a larger left side, as `(b,)` in `a, (b,) = value`, at any depth: in Julia `b` is the
# first entry of that part's value. The build takes the names of a left side one after the other (`_source_names!`),
# and the lowering of a call of an update hands a part that is no plain name its result whole (`_lower_assignment!`),
# so `b` would take all of it. `(; b)` as a part is a field by its name and is none.
function _first_entry_part(lhs)
    Meta.isexpr(lhs, :tuple) || return nothing
    for part in lhs.args
        Meta.isexpr(part, :tuple) || continue
        Meta.isexpr(part, :tuple, 1) && !Meta.isexpr(only(part.args), :parameters) && return part
        found = _first_entry_part(part)
        isnothing(found) || return found
    end
    nothing
end
# What to write in its place depends on what stands on the right, which only the build knows. The words name, for
# each kind of right side, a form that the tests build, and none that stops for one of them: `a, _ = ...` stops for
# an array and for values under names whose target has no shape, `a = r[1]` has no shape for one number, one name
# does not take the several results of an update.
function _refuse_first_entry(lhs)
    name = only(lhs.args)
    throw(ArgumentError("`$name, = ...` is not built. In Julia it gives `$name` the first entry of what stands on the " *
        "right. What to write depends on the right side. A call with several results: a name for each other one, as " *
        "in `$name, b = ...`, and in an update a `_` drops one, `$name, _ = ...`. A tuple or an array under a name: " *
        "read the entry, as in `$name = r[1]`. An array that the right side computes: keep it under a name first, as " *
        "in `r = ...` and `$name = r[1]`. Values under names: keep them under a name and read the first by its name, " *
        "as in `r = ...` and `$name = r.low`. One number: `$name = ...` without the comma"))
end
# `part` is `(b,)` in the left side `lhs`, as the text has it. The words name a form for a part that is an array and
# for one that is one number. A part that holds several values is not taken apart by the build: what a function of
# Julia returns together has a shape only where each of its parts is a number (`_joint_example`). For such a part the
# words name the form with a name for each value.
# A part that stands inside another part, as `(c,)` in `a, (b, (c,)) = ...`, is inside a part with several values,
# and a name in its place would leave that one: the words name the same form alone.
function _refuse_first_entry(part, lhs)
    name = only(part.args)
    said = "`$part` on the left of `$(join(lhs.args, ", ")) = ...` is not built. In Julia it gives `$name` the first " *
        "entry of its part of the right side. "
    side_by_side = "let the right side return its values side by side, and give each a name on the left"
    any(p -> p === part, lhs.args) || throw(ArgumentError(said * "It stands inside another part of the left side, " *
        "and the build does not take a part with several values apart: $side_by_side"))
    throw(ArgumentError(said * "Where that part is an array, give it a name of its own, `r` in the place of `$part`, " *
        "and read the entry in a line of its own, `$name = r[1]`. Where it is one number, write `$name` in the place " *
        "of `$part`. Where it holds several values, the build does not take it apart: $side_by_side"))
end

# `(; b, c)` as a part of a larger left side, as in `a, (; b, c) = p, q`, at any depth. In Julia each of its names takes
# the field of that name of the part's value. The build takes fields by their names where `(; b, c)` is the whole left
# side of a line, so this form is refused where the definition is read, in an update and in an equation, and the words
# give the two lines in its place.
function _fields_part(lhs)
    Meta.isexpr(lhs, :tuple) && length(lhs.args) > 1 || return nothing
    for part in lhs.args
        Meta.isexpr(part, :tuple) || continue
        Meta.isexpr(part, :tuple, 1) && Meta.isexpr(only(part.args), :parameters) && return part
        found = _fields_part(part)
        isnothing(found) || return found
    end
    nothing
end
_with_name(x, part, name::Symbol) = x === part ? name :
    Meta.isexpr(x, :tuple) ? Expr(:tuple, Any[_with_name(a, part, name) for a in x.args]...) : x
# The equations that stand for `place = value`, a part of an equation between two tuples. Among a state's equations a named
# tuple as it is written goes to one name and not to names of fields (`_kr_assign_leaf`), so each name takes its field.
# Behind `r...` the text does not tell whose field a name gets, and the equation stays as it is.
function _part_equations(place, value)
    if Meta.isexpr(place, :tuple, 1) && Meta.isexpr(only(place.args), :parameters) && _is_record(value)
        entries = Meta.isexpr(first(value.args), :parameters) ? first(value.args).args : value.args
        fields = Dict{Any,Any}(_entry_pair(e) for e in entries)
        names = only(place.args).args
        !isempty(names) && !haskey(fields, nothing) && all(n -> n isa Symbol && haskey(fields, n), names) &&
            return ["`$n = $(_kr_written(fields[n]))`" for n in names]
    end
    ["`$place = $(_kr_written(value))`"]
end
# `values` is the right side of an equation. The equations of a state have no order, so a right side that is written as
# a tuple gives one equation for each part. The lines of an update have one, and there every value is read before a name
# takes one, so the part gets a name in the same line.
function _refuse_fields_part(part, lhs, values=nothing)
    left(x) = join(x.args, ", ")
    said = "`$part` on the left of `$(left(lhs)) = ...` is not built: the names of fields are the whole left side of a " *
        "line. "
    each = Meta.isexpr(values, :tuple, length(lhs.args)) && !_is_record(values) && any(p -> p === part, lhs.args)
    each && throw(ArgumentError(said * "Write an equation for each part, as " *
        join(reduce(vcat, map(_part_equations, lhs.args, values.args)), ", ", " and ")))
    # A name that the left side does not have: `part` may stand there for another part already.
    own, k = :part, 1
    while _mentions(lhs, own)
        own = Symbol(:part_, k += 1)
    end
    throw(ArgumentError(said * "Give that part a name of its own, as in `$(left(_with_name(lhs, part, own))) = ...`, " *
        "and take it apart in a line of its own, `$part = $own`"))
end

# The left side with a name of its own for each `_`, also in a tuple inside a tuple.
_name_dropped!(s, t) = t === :_ ? _fresh!(s, :dropped) :
    Meta.isexpr(t, :tuple) ? Expr(:tuple, Any[_name_dropped!(s, a) for a in t.args]...) : t

# `n, x = y, step!()`: a name on the left takes a name or a number on the right at once in Julia (1.10 to 1.13), before a
# later part of the line runs, so `step!` reads and writes the new `n` (`_takes_at_once`). Every other value waits for the last
# part, and is computed where it stands: in `x, n, z = n, y, step!()` before `n` takes `y`. What comes back is the rest of
# the line.
function _take_at_once!(s, out, lhs, rhs)
    Meta.isexpr(lhs, :tuple) && Meta.isexpr(rhs, :tuple, length(lhs.args)) && !_is_record(rhs) || return lhs, rhs
    any(a -> Meta.isexpr(a, (:..., :parameters)), Any[lhs.args; rhs.args]) && return lhs, rhs
    parts, values, x = eachindex(lhs.args), copy(rhs.args), Expr(:(=), lhs, rhs)
    taken = filter(i -> _takes_at_once(s, lhs, rhs, i), parts)
    isempty(taken) && return lhs, rhs
    given(i) = Expr(:(=), lhs.args[i], rhs.args[i])
    pending, unheld = length(s.beside), length(s.unheld)
    for i in first(parts):last(taken)
        i in taken && (_lower_assignment!(s, out, given(i)); continue)
        later = Any[j in taken ? given(j) : rhs.args[j] for j in i+1:last(parts)]
        values[i] = _operand_beside!(s, out, _lift!(s, out, rhs.args[i]), later, x)
        _unheld_at!(s, out, unheld)
    end
    resize!(s.beside, pending)
    _ask_unheld!(s, out, unheld)
    left = setdiff(parts, taken)
    length(left) == 1 && return lhs.args[only(left)], values[only(left)]
    Expr(:tuple, lhs.args[left]...), Expr(:tuple, values[left]...)
end
# Whether the part `i` of `lhs = rhs` is given its value at once, where a later part has a step. Julia does so for a name, if
# - its value is a name or a literal, but not `true` or `false`;
# - no later part has the name in its text, also not as that of a field, a keyword or a form of its syntax, as `call`;
# - no part of the left side has the value in its text.
# That is seen where a method that the step calls has the name too, which is then an input or one that an equation gives. What
# an equation gives is an expression here, on either side: it is computed where the line reads it. Where the later parts
# leave the name alone, both orders give the same, and the line stays as it is. So it does where a step can write into the
# array `y` and does not have the name in its text: both names stand for one array, which is read after the step.
function _takes_at_once(s, lhs, rhs, i)
    n, v, later = lhs.args[i], rhs.args[i], rhs.args[i+1:end]
    n isa Symbol && !(v isa Union{Expr,Bool}) && any(a -> _holds_step(s, a), later) || return false
    n in s.state.around && n ∉ s.formals || return false
    (any(a -> _says(a, n), later) || any(a -> _says(a, v), lhs.args)) && return false
    (_is_computed(s, v) || _reads_name(s, n, later, false)) && return false
    _reads_name(s, n, later, true) || _reaches(s, n, later) && !(v isa Symbol && _reaches(s, v, later))
end
# Whether Julia finds `n` in the text `x`, also as the name of a field or of a form of the syntax.
_says(x, n) = x === n || x isa QuoteNode && x.value === n || x isa Expr && (x.head === n || any(a -> _says(a, n), x.args))
# Whether an equation of the state gives the name `x` of the method its value. An argument of that name is the argument.
_is_computed(s, x) = haskey(s.state.computed, x) && x ∉ s.formals
# Whether one of `parts` has the name `n` of the method in its text, or in that of an equation whose name it has. With `calls`
# the texts of the methods that it calls count too.
function _reads_name(s, n, parts, calls::Bool)
    asked = Set{Symbol}()
    function reads(x, own)
        x === n && return n ∉ own
        x isa Symbol && return x ∉ own && x ∉ asked && haskey(s.state.computed, x) &&
            (push!(asked, x); reads(s.state.computed[x], ()))
        x isa Expr || return false
        Meta.isexpr(x, :., 2) && x.args[1] === :__self__ && x.args[2] isa QuoteNode && return reads(x.args[2].value, ())
        if calls && _is_method_call(s, x) && first(x.args) ∉ asked && haskey(s.state.methods, first(x.args))
            push!(asked, first(x.args))
            m = s.state.methods[first(x.args)]
            any(a -> reads(a, [m.positional; m.keywords]), Any[m.body; collect(values(m.defaults))]) && return true
        end
        any(a -> reads(a, own), x.args)
    end
    any(x -> reads(x, setdiff(s.formals, (n,))), parts)
end
# `(a, b), c = (x, y), z` as `a, b, c = x, y, z`, where the text has a tuple for a tuple on both sides.
function _flat_sides(lhs, rhs)
    plain(x) = Meta.isexpr(x, :tuple) && !any(a -> Meta.isexpr(a, (:..., :parameters, :(=), :kw)), x.args)
    plain(lhs) && plain(rhs) && length(lhs.args) == length(rhs.args) || return lhs, rhs
    left, right = Any[], Any[]
    from, to = (lhs::Expr).args, (rhs::Expr).args
    for i in eachindex(from)
        l, r = _flat_sides(from[i], to[i])
        both = plain(l) && plain(r) && length(l.args) == length(r.args)
        both ? (append!(left, l.args); append!(right, r.args)) : (push!(left, l); push!(right, r))
    end
    Expr(:tuple, left...), Expr(:tuple, right...)
end
function _lower_assignment!(s, out, x, chained::Bool=false)
    lhs, rhs = x.args[1], _expand_maps(x.args[2])
    if Meta.isexpr(rhs, :kr_cells)
        collected = _collect_cells!(s, out, rhs.args...)
        foreach((t, v) -> _assign!(s, out, t, v), lhs.args, collected)
        return
    end
    if Meta.isexpr(rhs, :(=))       # a = b = value
        _lower_asked!(s, out, rhs, true)
        rhs = first(rhs.args)
    end
    part = _first_entry_part(lhs)
    isnothing(part) || _refuse_first_entry(part, lhs)
    part = _fields_part(lhs)
    isnothing(part) || _refuse_fields_part(part, lhs)
    # `a, _ = f(x)` drops that result: each `_` is a name of its own that
    # nothing reads. A line that keeps no result computes nothing of the method.
    if lhs === :_ || (Meta.isexpr(lhs, :tuple) && !isempty(lhs.args) && all(t -> t === :_, _left_places(lhs)))
        _refuse("`$lhs = ...`, which keeps none of the results", "name the result that the line is for, as in `a, _ = f(x)`")
    elseif Meta.isexpr(lhs, :tuple)
        lhs = _name_dropped!(s, lhs)
    end
    _takes_first_entry(lhs, rhs) && _refuse_first_entry(lhs)
    # In a chain Julia makes the tuple first.
    chained || ((lhs, rhs) = _take_at_once!(s, out, _flat_sides(lhs, rhs)...))
    if Meta.isexpr(lhs, :tuple) && length(lhs.args) == 1 && Meta.isexpr(only(lhs.args), :parameters)
        # (; a, b) = record
        names = only(lhs.args).args
        all(n -> n isa Symbol, names) || _refuse("`$lhs` on the left of an assignment", "name each field")
        # A named tuple that the text writes gets a name as in `r = (; a=x, b=y)`: a state in it keeps its equations.
        record = _is_record(rhs) ? rhs : _lift!(s, out, rhs)
        _is_dotted_name(record) || (record = _save_whole!(s, out, record, :record))
        built = _field_assignment(names, names, record)
        # The words go by the names of the text on the left, and never by that of the value with these fields.
        _tell_written!(s, out, built; names=nothing)
        push!(out, built)
    elseif Meta.isexpr(lhs, :tuple) && any(t -> Meta.isexpr(t, :ref), lhs.args)
        # A step on the right can change an index. Take all its results before
        # finding the destinations, then write them in order (also for a swap).
        for (i, t) in enumerate(lhs.args)
            Meta.isexpr(t, :ref) || continue
            _holds_step(s, t) && _refuse("a step in the index of `$lhs`",
                "take the results in names first and write each entry on its own line")
            # A bare array on the right would still see a preceding write to
            # that array in Julia. A temporary in an update holds a copy.
            if Meta.isexpr(rhs, :tuple) && any(j -> rhs.args[j] == first(t.args), i+1:length(rhs.args))
                _refuse("a later result that shares the array of `$t` in `$lhs = $rhs`",
                    "read the array after the write on its own line, or use `copy` for its earlier value")
            end
        end
        names = [_fresh!(s, :entry) for _ in lhs.args]
        _lower_assignment!(s, out, Expr(:(=), Expr(:tuple, names...), rhs), true)
        # In `t, y[1] = w, x` the second name of `w` is `t`. Show the
        # corresponding right side in a refusal about that name.
        if Meta.isexpr(rhs, :tuple, length(names)) && !_is_record(rhs) && !any(a -> Meta.isexpr(a, :...), rhs.args)
            for i in eachindex(names)
                s.texts[names[i]] = rhs.args[i]
            end
        end
        foreach((t, n) -> _assign!(s, out, t, n), lhs.args, names)
    elseif Meta.isexpr(rhs, :kr_map)
        # The mapped kernel takes names: evaluate every other argument first.
        arguments = Any[]
        for a in rhs.args[2].args
            a = _lift!(s, out, a)
            push!(arguments, _is_dotted_name(a) ? a : _save!(s, out, a, :argument))
        end
        push!(out, Expr(:(=), lhs, Expr(:kr_map, rhs.args[1], Expr(:tuple, arguments...), rhs.args[3:end]...)))
    elseif _is_record(rhs) && _is_dotted_name(lhs)
        record = _record_literal(s, out, rhs)
        # `return (; a, b)`: the text has no name on the left.
        lhs in s.results && _tell_written!(s, out, Expr(:(=), lhs, rhs))
        push!(out, Expr(:(=), lhs, record))
    elseif _is_record(rhs) && Meta.isexpr(lhs, :ref)
        # pending[level] = (; value, moment): an entry takes the record by a name
        name = _fresh!(s, :entry)
        push!(out, Expr(:(=), name, _record_literal(s, out, rhs)))
        _assign!(s, out, lhs, name)
    elseif _is_method_call(s, rhs)
        targets = Meta.isexpr(lhs, :tuple) ? Tuple(lhs.args) : (lhs,)
        call = _method_call!(s, out, rhs)
        if all(t -> _is_dotted_name(t), targets)
            push!(out, _step_statement(s, targets, call, rhs))
        else                         # an indexed target takes the value in a second step
            names = map(_ -> _fresh!(s, :value), targets)
            push!(out, _step_statement(s, names, call, rhs))
            wrote = _as_written(s, rhs)
            foreach((t, n) -> _assign!(s, out, t, n, Expr(:(=), n, wrote)), targets, names)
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

# `return a, b` gives two results. `return (a,)` gives one, the tuple with that part, and `return (; a)` a named tuple.
_return_values(x) = isempty(x.args) || only(x.args) === nothing ? Any[] :
    Meta.isexpr(only(x.args), :tuple) && length(only(x.args).args) != 1 && !_is_record(only(x.args)) ? only(x.args).args : Any[only(x.args)]

function _lower_return!(s, out, x)
    values = _return_values(x)
    length(values) == length(s.results) || throw(ArgumentError(
        "every `return` of a kernel update must return the same number of values"))
    isempty(values) && return
    if length(values) == 1 && (_is_method_call(s, only(values)) || _is_record(only(values)) || _is_copy(s, only(values)))
        _lower_assignment!(s, out, Expr(:(=), only(s.results), only(values)))
        return
    end
    # Julia computes the values from left to right: one before a later value with a step is read before that step. A
    # name is taken as at the other places that keep a name (`_name_beside!`), and a computed value as in a tuple.
    lifted, pending, unheld = Any[], length(s.beside), length(s.unheld)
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
        _unheld_at!(s, out, unheld)
    end
    resize!(s.beside, pending)
    _ask_unheld!(s, out, unheld)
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
    _assign!(s, out, Expr(:tuple, targets...), Expr(:tuple, sources...))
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

# Julia's value of a method body is its last expression. `within` is the `c ? a : b` that `xs` is an arm of, for the
# words of a refusal. An arm of an `if` over lines has its value on a line of its own.
function _implicit_return(s, xs, named_update, within=nothing)
    i = findlast(x -> !(x isa LineNumberNode), xs)
    isnothing(i) && return xs
    x = xs[i]
    if x isa Expr && x.head in (:if, :elseif) && length(x.args) == 3 && !named_update
        short = !any(a -> Meta.isexpr(a, :block), x.args[2:3])
        as_return(y) = _block(_implicit_return(s, _statements(y), named_update, short ? something(within, x) : nothing))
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
    value || return xs
    given = Expr(:return, x)
    s.ends[given] = isnothing(within) ? _said_alone(x) : Expr(:kr_arm, within, x)
    Any[xs[1:i-1]..., given]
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
    elseif Meta.isexpr(range, :ref) && any(==(:(:)), range.args[2:end])
        # Take the slice once, even if the body changes the array or its index.
        # Julia visits its entries in column order, including for a plane of a tensor.
        xs = named(range, :collection)
        return _iteration!(s, out, target, _save!(s, out, Expr(:call, :vec, xs), :entries), k)
    elseif _is_dotted_name(range)
        return Expr(:call, :length, range), Any[Expr(:(=), target, Expr(:ref, range, k))]
    end
    _refuse("the loop `$target in $(_as_written(s, range))`",
        "loop over `a:b`, `a:step:b`, `eachindex(v)`, `axes(X, d)`, `eachcol(X)`, `eachrow(X)`, `enumerate(...)` or a vector")
end

# The author's name for the number of the round, where the loop has one: that of `1:n`, of `eachindex(v)` and of
# `axes(X, d)`, and the first of the two of `enumerate(...)`. The loop then counts with it, and nothing copies it.
function _round_name(target, range)
    range = _strip_block(range)
    Meta.isexpr(range, :call) || return nothing
    f = first(range.args)
    if f === :enumerate
        # The loop needs a name here, since the second one is read with it.
        name = Meta.isexpr(target, :tuple, 2) ? first(target.args) : nothing
        return name isa Symbol && name !== :_ ? name : nothing
    end
    counts = f in (:eachindex, :axes) || (f === :(:) && length(range.args) == 3 && range.args[2] === 1)
    counts && target isa Symbol ? target : nothing
end

# The name of a part stands for the part itself until the body gives the
# name a new value. The latter is local to this pass through the loop.
function _zip_rebindings!(s, statements, parts)
    names = Dict{Symbol,Symbol}()
    rename(x) = isempty(names) ? x :
        _local_scope(x, names, s.used, Dict{Symbol,Symbol}(), Symbol[], Set{Symbol}(); locals=false)
    for (i, statement) in pairs(statements)
        line = rename(statement)
        if Meta.isexpr(line, :(=)) && first(line.args) in parts && first(line.args) !== :_
            n = first(line.args)
            names[n] = _fresh!(s, n)
            line = Expr(:(=), names[n], last(line.args))
        end
        assigned = Symbol[]
        _kernel_locals!(assigned, line)
        # A conditional rebind needs the old value on the untaken path.
        before = Any[]
        for n in intersect(assigned, parts)
            names[n] = _fresh!(s, n)
            push!(before, Expr(:(=), names[n], n))
        end
        isempty(before) || (line = _block(Any[before; rename(line)]))
        statements[i] = line
    end
end

# In Julia a loop goes on over the array that it began with, also after the body gives the name of that array another value.
# Each round here reads the array by its name, so the loop goes over a name of its own then. The range `range`, with that name.
function _held_range!(s, out, range, statements)
    x = _strip_block(range)
    if Meta.isexpr(x, :call, 2) && first(x.args) in (:eachcol, :eachrow, :enumerate)
        return Expr(:call, first(x.args), _held_range!(s, out, x.args[2], statements))
    end
    _is_dotted_name(x) || return range
    given = foldl(_assigned_parts!, statements; init=Any[])
    around(y) = y in given || y isa Expr && around(first(y.args))
    around(x) ? _save!(s, out, x, :collection) : range
end
# The lines `begins` of a round, with a mark in front of the one that reads a part of the collection.
function _mark_rounds(s, begins)
    marked = Any[]
    for b in begins
        rhs = last(b.args)
        if Meta.isexpr(rhs, :ref) && _is_dotted_name(first(rhs.args))
            at = findfirst(==(:(:)), rhs.args[2:end])
            kind = isnothing(at) ? :entries : at == 1 ? :eachcol : :eachrow
            push!(marked, _RoundLine(kind, first(b.args), first(rhs.args), _as_written(s, first(rhs.args)), false))
        end
        push!(marked, b)
    end
    marked
end

# In Julia the variable `el` of `for el in eachcol(M)` is a view: a write into it is one into `M`. Here it is a copy, which most
# loops only read. So each line that writes into `el` is followed by `M[:, k] = el`. That holds as long as `el` is the column:
# no line gives `el`, `M` or the number `k` of the round another value before it, also not in an earlier round of a loop inside.
# Any other write, as one by an update that is given `el`, has no such line. The build knows from the mark of the round that the
# two are one array, and refuses what would miss a write (kernel_names.jl).
mutable struct _Column
    begins::Union{Nothing,_RoundLine}   # the mark of the round, or nothing for a loop over something else
    slice::Any                          # `M[:, k]`
    holds::Bool                         # whether `el` is the column at this line
end
function _Column(begins::Vector{Any})
    at = findfirst(b -> b isa _RoundLine && b.kind !== :entries && b.name isa Symbol, begins)
    isnothing(at) ? _Column(nothing, nothing, false) : _Column(begins[at], last(begins[at+1].args), false)
end
_part_names(c::_Column) = (c.begins.name, c.slice.args...)
function _ends_column(c::_Column, x)
    given = _assigned_parts!(Any[], x)
    _kernel_locals!(given, x; fills=false)       # with the names that take the results of a call
    around(y) = y in given || Meta.isexpr(y, :.) && around(first(y.args))
    any(around, _part_names(c))
end
function _write_back(x, c::_Column)
    x isa Expr && !isnothing(c.begins) || return x
    if x.head === :block
        out, header = Any[], false
        for a in x.args
            if a === c.begins
                header = true
                push!(out, a)
                continue
            elseif !(a isa Expr)
                push!(out, a)
                continue
            elseif header
                header, c.holds = false, true
                push!(out, a)
                continue
            end
            held = c.holds
            inside = a.head in _HOLDS_LINES
            push!(out, inside ? _write_back(a, c) : a)
            inside && continue
            c.holds = held && !_ends_column(c, a)
            if c.holds && !isempty(_kr_written_arguments!(Symbol[], a, (c.begins.name,)))
                push!(out, _RoundLine(c.begins.kind, c.begins.name, c.begins.of, c.begins.said, true),
                    Expr(:(=), copy(c.slice), c.begins.name))
            end
        end
        return Expr(:block, out...)
    elseif x.head in (:if, :elseif)
        before, after = c.holds, c.holds
        arms = map(x.args[2:end]) do arm
            c.holds = before
            arm = _write_back(Meta.isexpr(arm, :block) ? arm : _block((arm,)), c)
            after &= c.holds
            arm
        end
        c.holds = after
        return Expr(x.head, x.args[1], arms...)
    elseif x.head in _HOLDS_LINES
        # What the last round of a loop inside does stands before its first line.
        x.head in (:for, :while, :kr_while) && c.holds && _ends_column(c, x) && (c.holds = false)
        return Expr(x.head, Any[_write_back(a, c) for a in x.args]...)
    end
    x
end
# The forms of a lowered body that have lines inside.
const _HOLDS_LINES = (:block, :if, :elseif, :for, :while, :kr_while, :kr_unheld)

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
    s.said[] = _said_alone(_strip_block(x.head === :for ? last(head.args) : head))
    column = _Column(nothing, nothing, false)
    if x.head === :for
        target, range = head.args
        if Meta.isexpr(range, :call) && first(range.args) === :zip
            lists = range.args[2:end]
            Meta.isexpr(target, :tuple, length(lists)) && !isempty(lists) && all(t -> t isa Symbol, target.args) ||
                _refuse("`$target in $range`", "give one loop name per tuple, as in `(x, y) in zip(xs, ys)`")
            at = findfirst(!_is_dotted_name, lists)
            isnothing(at) || _refuse("`$target in $range`", "`zip` takes names, so give `$(lists[at])` one before the loop, as in " *
                "`xs = $(lists[at])`")
            leaves && _refuse("`break` or `return` in a loop over `zip`", "skip a part with `continue`")
            _zip_rebindings!(s, statements, target.args)
            push!(out, Expr(:for, head, body_block()))
            return _FALLS
        end
        # A loop that the text can leave counts by itself, in a name of its own: the author's may be assigned in a round.
        own = leaves ? nothing : _round_name(target, range)
        k = isnothing(own) ? _fresh!(s, :index) : own
        n, begins = _iteration!(s, out, target, _held_range!(s, out, range, statements), k)
        # A part that the text calls `_` is not read, as in `for (_, x) in enumerate(v)`.
        filter!(b -> b.args[1] !== :_ && b.args[1] !== b.args[2], begins)
        begins = _mark_rounds(s, begins)
        column = _Column(begins)
        if !leaves
            n = _is_dotted_name(n) ? n : _save!(s, out, n, :count; text=_NO_TEXT)
            push!(out, Expr(:for, Expr(:(=), target === :_ ? :_ : k, Expr(:call, :(:), 1, n)), _write_back(body_block(begins), column)))
            return _FALLS
        end
        n = _save!(s, out, n, :count; text=_NO_TEXT)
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
                _assign!(s, test, flag, _lift!(s, test, condition))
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
        push!(out, Expr(:while, loop.more, _write_back(_block(round), column)))
        return _after_loop!(s, out, outer, returns)
    end
    # Otherwise everything up to the last statement that can leave the loop is
    # part of its test, which runs before every iteration and once more on the
    # way out. What remains then runs only when the loop continues.
    test = Any[]
    _assign!(s, test, loop.more, _lift!(s, test, condition))
    head_body = Any[Expr(:(=), loop.skip, false)]
    # `continue` keeps `more` and must still skip the rest of the body.
    exits = _lower_statements!(s, head_body, vcat(begins, statements[1:split]), loop)
    push!(test, Expr(:if, loop.more, _write_back(_block(head_body), column)))
    tail = Any[]
    _lower_statements!(s, tail, statements[split+1:end], nothing)
    if _continues(statements[1:split])
        tail = Any[Expr(:if, Expr(:call, :!, loop.skip), _block(tail))]
    end
    push!(out, Expr(:kr_while, _block(test), loop.more, _write_back(_block(tail), column)))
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
    elseif x.head in (:kr_beside, :kr_unheld)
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
# The parts of the expression `x`, each with the names that are bound where it stands: `own`, which are those around `x`, and
# what `x` binds for it. That is what `_named_parts` gives, also for `u -> 2u` and for a generator. A line `g(a) = ...` of a
# block gives the lines from there on a `g`. In any other expression each part has the names `own`.
function _parts_with_names(x::Expr, own::Vector{Symbol})
    with(names) = isempty(names) ? own : [own; names]
    if x.head === :->
        header, body = x.args
        names = _bound_names!(Symbol[], header)
        parts = Any[(default, with(names)) for default in _header_defaults(header)]
        return push!(parts, (body, with(_declared_names!(names, body))))
    elseif x.head === :generator
        parts = Any[]
        _walk_generator((part, names) -> (push!(parts, (part, with(names))); part), x)
        return parts
    elseif _binds_names(x)
        return Any[(part, with(names)) for (part, names) in _named_parts(x)]
    elseif x.head === :block
        parts, names = Any[], own
        for line in x.args
            _defines(line) && (names = [names; _let_targets(line)])
            push!(parts, (line, names))
        end
        return parts
    end
    Any[(part, own) for part in x.args]
end
# Whether one of these parts has names that `x` binds.
_binds_within(x::Expr) = x.head in (:->, :generator) || _binds_names(x) || x.head === :block && any(_defines, x.args)
_defines(line) = _is_function(line) && line.head !== :->
function _assigns_own(target, own)
    target isa Symbol && return target in own
    target isa Expr || return false
    # A write into what a call gives, as `view(v, 1:2) .= 0.0`, gives no name a value. Whether it can change a quantity of the
    # state is asked of the whole line (`_kernel_asks_given`).
    target.head in (:call, :macrocall) && return true
    target.head in (:tuple, :parameters) && return all(a -> _assigns_own(a, own), target.args)
    target.head in (:., :ref, :(::), :...) && _assigns_own(first(target.args), own)
end
# The first `global` of the text `x`, or `nothing`.
_global_in(x) = !(x isa Expr) || x.head === :quote ? nothing : x.head === :global ? x : _first_found(_global_in, x.args)
# The words for it. A line has the module's value of a name as an input of the kernel.
function _global_said(x)
    name, said = first(x.args), "`$(_text_said(x))`; "
    name isa Symbol || return said * "a kernel gives a value to its own names, and to none of the module"
    said * "where a line needs the module's `$name`, give it to the kernel as an input, under a name that no other quantity has"
end
const _ASSIGN_BEFORE = "write it before the line that uses the value"

# The assignment alone does not say what Julia reads first or whether it runs at all. Describe the write at its
# original point in the expression. A choice has an example only when we can show the write in every arm.
function _assign_before(x)
    root = _written_root(first(x.args))
    order = "split the expression into statements in evaluation order. Keep the write under the same conditions and " *
        "in the same loop. Save earlier reads before the write"
    root isa Expr && root.head ∉ (:tuple, :parameters) && !startswith(String(root.head), "kr_") || return order
    unnamed = Any[]
    text = _choice_written(x, root, unnamed)
    if isnothing(text)
        part = _text_said(first(unnamed))
        arms = Meta.isexpr(root, :if, 3) ? "Keep both arms of the choice. " : ""
        if _chosen_slice(first(unnamed))
            return "$order. $(arms)Take `$part` as a value in its arm. For an ordinary array this is a copy. " *
                "Give the copy a local name for the write and run the right side even if the copy is discarded"
        end
        return "$order. $(arms)Check whether `$part` shares storage. For a view, write through the original array " *
            "at the corresponding indices"
    end
    "$order. If the condition can run before the right side, write `$text`"
end
# What the left side `target` writes into: `a` for `a[1]`, `a.b` and `a.b[1].c`.
_written_root(target) = Meta.isexpr(target, (:ref, :(::))) || Meta.isexpr(target, :., 2) && target.args[2] isa QuoteNode ?
    _written_root(first(target.args)) : target
_with_root(target, old, new) = target === old ? new : Expr(target.head, _with_root(first(target.args), old, new), target.args[2:end]...)
# The assignment `x` with `arm` in the place of `root`, as an `if` for a choice. Nothing for an arm that is no name, which
# goes to `unnamed`.
function _choice_written(x, root, unnamed, arm=root)
    if _is_dotted_name(arm)
        target, value = _with_root(first(x.args), root, arm), last(x.args)
        # Keep the operator. With `.=` the chosen array itself takes the write.
        return _text_said(Expr(x.head, target, value))
    end
    Meta.isexpr(arm, :if, 3) || (push!(unnamed, arm); return nothing)
    condition = _text_said(first(arm.args))
    yes, no = (_choice_written(x, root, unnamed, a) for a in arm.args[2:3])
    (isnothing(yes) || isnothing(no)) && return nothing
    "if $condition; $yes; else; $no; end"
end

# In Julia `catch r` gives the exception to an `r` that has a value around the `try`, as an assignment does. The name behind
# the first such `catch` in `x`, of the names `given`, which have a value there, or nothing. `own` are as above.
function _caught_name(x, given, own=Symbol[])
    x isa Expr && x.head !== :quote || return nothing
    x.head === :try && x.args[2] isa Symbol && x.args[2] in given && x.args[2] ∉ own && return x.args[2]
    _first_found(((part, names),) -> _caught_name(part, given, names), _parts_with_names(x, own))
end
# `given` with the names that `x` assigns and that nothing in it binds.
function _assigned_outside!(given, x, own=Symbol[])
    x isa Expr && x.head !== :quote || return given
    _is_assignment(x) && !_is_function(x) && union!(given, setdiff!(_target_names!(Set{Symbol}(), first(x.args)), own))
    # `(a=1, b=2)` is a named tuple.
    inside(part) = x.head === :tuple && Meta.isexpr(part, :(=), 2) ? last(part.args) : part
    foreach(((part, names),) -> _assigned_outside!(given, inside(part), names), _parts_with_names(x, own))
    given
end
# `found` with the names in `x` that nothing in it binds, read or assigned. The label of a keyword or of a field in
# `(; a=1)` is taken for one too.
function _unbound_names!(found, x, own=Symbol[])
    x isa Symbol && x ∉ own && push!(found, x)
    x isa Expr && x.head ∉ (:quote, :inert) || return found
    foreach(((part, names),) -> _unbound_names!(found, part, names), _parts_with_names(x, own))
    found
end
# What a refusal says of it.
function _caught_said(name, given)
    other = first(n for n in (:err, :e, :exception, gensym(:err)) if n ∉ given)
    "`catch $name`: `$name` has a value outside the `try`, and Julia gives it the exception; write a name of its own there, " *
        "as in `catch $other`"
end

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

# The methods of a state, and those among them whose call writes nothing of the state, streams included.
#
# A method without `!` is one unless it draws or calls something that may write, in its body or in a default.
# The names it assigns are its own, and the build checks at every call that it writes nothing else but the
# streams it draws from (`_check_changes_nothing`, kernel_methods.jl). A method with `!` is none, whatever
# its body.
#
# `layered` names the methods that a layer puts in place of a routine, each written
# `state.routine(...) = ...`. Such a method assigns the fields of the state it is written in, also where
# the routine it replaces has a name without `!`, so its body is asked: it writes nothing if it assigns
# nothing, draws nothing and calls nothing that writes. In its text `next(...)` calls the routine it
# replaces, which may write (kernel_extensions.jl). In every other method `next` is a name as any other.
function _pure_methods(defs, layered=())
    name(d) = first(first(d.args).args)
    names = Set{Symbol}(name(d) for d in defs)
    pure = Set{Symbol}(n for n in names if n in layered || !endswith(String(n), "!"))
    assigns(x) = x.head in (:(=), :.=) || haskey(_kr_updates, x.head)
    # A draw advances its generator.
    calls(x) = x.head === :call && first(x.args) isa Symbol && first(x.args) ∉ pure &&
        (first(x.args) in names || _names_update(first(x.args)) ||
            (first(x.args) in _DRAW_FUNCTIONS && length(x.args) >= 2))
    # `fields`: an assignment of a name is one of a field.
    writes(x, fields) = x isa Expr && x.head ∉ (:->, :generator) &&
        ((fields && assigns(x)) || calls(x) || any(a -> writes(a, fields), x.args))
    passes_on(d) = _kr_calls_next(last(d.args))
    while true
        impure = [name(d) for d in defs if name(d) in pure &&
            (any(x -> writes(x, name(d) in layered), d.args) || (name(d) in layered && passes_on(d)))]
        isempty(impure) && return names, pure
        setdiff!(pure, impure)
    end
end

# How many loops of `x` count with each name: `for i in 1:n` does, and `for v in eachcol(A)` gives `v` an array.
function _loop_names!(counts, x)
    x isa Expr && x.head ∉ (:->, :generator, :quote) || return counts
    if x.head === :for
        for header in (Meta.isexpr(first(x.args), :block) ? first(x.args).args : x.args[1:1])
            Meta.isexpr(header, :(=)) || continue
            i, range = header.args
            over = Meta.isexpr(range, :call) ? first(range.args) : nothing
            over === :enumerate && (i = Meta.isexpr(i, :tuple) ? first(i.args) : nothing)
            i isa Symbol && over in (:(:), :eachindex, :axes, :enumerate) && (counts[i] = get(counts, i, 0) + 1)
        end
    end
    foreach(a -> _loop_names!(counts, a), x.args)
    counts
end

"""
    _lower_method(caller, name, formals, body; methods, pure, fields)

Rewrite an update body. Returns the new body, the names it returns, the
private names it added, those of them that `_hold!` made, for each added name
the text of the expression whose value it holds, or `nothing` (`_made_text`),
those of the added names that hold what an argument of a call made itself
(`_method_call!`), those that `_hold!` made for a name (`_hold_name!`), for a
body with `===` or `!==` the added names with what the author wrote in their
place, and the text of each returned value in the names around the body
(`_returned_values`). `reserved` holds names the pass must not add again: those
of the same update's other parts, such as the defaults of its arguments.
`fields` are the names of the state that the update belongs to, and `state` has
its texts. With `changes` a name that the body assigns can be a field of the
state.
"""
function _lower_method(caller, name, formals, body; methods=Set{Symbol}(), pure=Set{Symbol}(), reserved=Symbol[], fields=(),
        changes=false, state=_StateTexts(), declared=(;))
    used = union!(_syntax_names!(Set{Symbol}(formals), body), reserved)
    s = _SyntaxScope(caller, formals; methods, pure, given=_given_names!(union!(Set{Symbol}(formals), fields), body), used, state,
        outside=_names_outside(fields, formals, body), entries=_entries_given(formals, body))
    identity = _holds_identity(body)
    _check_guards(body)
    # A name that a loop counts and nothing else assigns is one index, in every pass of the loop.
    assigned, loops = _assignments!(Dict{Symbol,Int}(), body), _loop_names!(Dict{Symbol,Int}(), body)
    counting = Set{Symbol}(n for (n, count) in loops if assigned[n] == count)
    known = union!(Set{Symbol}(formals), fields, keys(assigned))
    updates(f) = _is_method(s, f)
    _check_writes(updates, caller, name, known, body)
    written = body
    outside = _global_in(body)
    isnothing(outside) || throw(ArgumentError("a kernel update cannot use " * _global_said(outside)))
    body = _mark_draws(s, _ask_given(updates, caller, counting, body))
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
            # What every `return` gives in this place, where it is one expression, is what the result holds.
            keep || length(values) != 1 || (s.texts[last(s.results)] = v)
        end
    end
    out = Any[]
    exits = _lower_statements!(s, out, statements, nothing)
    if !isempty(s.results) && exits.falls && exits.leaves
        throw(ArgumentError("$name returns a value on some paths only; end it with `return ...`"))
    end
    isnothing(s.returned[]) || pushfirst!(out, Expr(:(=), s.returned[], false))
    flags = [n for n in s.fresh if n ∉ s.results]
    lowered = _own_arguments(_block(out), s.fresh, counting, known, caller, s.texts)
    while true
        unread = Set{Symbol}(setdiff(flags, _read_names!(Set{Symbol}(), lowered)))
        next = _drop_unread(lowered, unread)
        next == lowered && break
        lowered = next
    end
    own(n) = !changes || n in s.fresh || n in s.formals || haskey(declared, n)
    given = _assigned_outside!(union!(Set{Symbol}(formals), fields), written)
    caught = _caught_name(written, given)
    isnothing(caught) || throw(ArgumentError("a kernel update cannot use " * _caught_said(caught, given)))
    inner = _assignment_within(lowered)
    if !isnothing(inner)
        inner = _as_written(s, inner)
        _refuse("the assignment `$(_text_said(inner))` inside an expression", _assign_before(inner))
    end
    lowered, Tuple(s.results), Tuple(s.fresh), Tuple(s.early), Tuple(Any[n => _made_text(s, n) for n in s.fresh]), Tuple(s.made),
        Tuple(s.kept), Pair{Symbol,Any}[n => _as_written(s, n) for n in (identity ? s.fresh : ()) if haskey(s.texts, n)],
        isempty(s.results) ? Any[] : _returned_values(caller, formals, own, _as_drawn(_block(statements)), length(s.results))
end
