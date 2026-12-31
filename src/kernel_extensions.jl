# Extending a method that is built from states. Public from 0.1.95 on, and in
# the manual ("Adding code to a sampler"): observers at the points of a NUTS
# method, an example of every input that an observer adds, the package's
# accumulators held by an observer, the rule types with `nuts_pieces` and
# `merge(pieces, observer)`, and the two doors (the implicit step of
# `riemannian_hmc`, the step-size rule of the warm-up). Layers and `replace`
# are in the package and are not promised: their spellings are open.
#
# Points. The author of a method names its points: routines that the method's
# text calls and that do nothing by themselves. A point passes its values by
# name, as in
#
#     observe_leaf!(; z, energy_error, index=n_states)
#
# A state given as an observer listens at a point by defining a routine of that
# name, which takes those of the point's values that it reads:
#
#     @kernel energy_watch() = begin
#         observe_leaf!(; energy_error) = begin
#             worst = max(worst, abs(energy_error))
#         end
#     end
#
# A point has any number of listeners, and they run in the order given. All of
# it is settled while the method is built: a point without a listener leaves no
# instruction, and a listener is inlined like any other routine.
#
# An observer may assign only what is its own: the fields its text assigns, and
# what those hold. It may not assign a quantity of the method or of another
# observer, by name or through a value the point passes. A name in its header
# is an input and none of its own: it reads that and never assigns it, also not
# through a state that it holds, and not through a second name for a record
# that the header names (`_extension_own`). The method therefore
# computes with an observer what it computes without it. What belongs to the
# method is read from the method as it is built, not from a list.
#
# A state that an extension holds. An extension keeps a running statistic with
# the accumulators of the package (`welford`, `dual_averaging`,
# `shifted_sums`) as a state of the method does: it holds one and calls its
# updates. An accumulator keeps its values where its holder says. For an
# extension that is in fields of the extension's own, which its text assigns:
#
#     @kernel leaf_moments(eye) = begin
#         acc = welford(count, centre, scatter; eye)
#         observe_initial!(; z) = begin
#             count = 0
#             centre = zero(z.position)
#             scatter = zero(eye)
#         end
#         observe_leaf!(; z) = begin
#             fit!(acc, z.position)
#         end
#     end
#
# The assignment is the field's start and its shape. An update of the held
# state writes those fields and the state's own values, and nothing else
# (`_check_update`): no name in the extension's header, no value that a point
# passes, no value that another state of the extension keeps as its own, and
# no quantity of the method, which the extension's text cannot name in the
# first place. A value that the held state only reads, as `eye`,
# is an input in the extension's header, given where the state is held. It is
# not given under the name of the state's slot (`acc_eye`): one spelling, and
# the input is read where the text names it (`_check_added`). A name that the
# state is given and that no text of the extension assigns is no field of the
# extension, and the update that writes it is refused at the point. The state
# held is the one that the extension's text names: a rule that a builder's
# caller put in place of the chain's `dual_averaging` does not stand in for an
# observer's own, nor for that of a state which the observer holds
# (`_held_reader`). Only a text of the method takes what a builder bound under
# the name of a state.
#
# On a builder that takes examples the caller owns the loop over transitions.
# There a statistic begins at `observe_initial!`, and one that is to go on
# over several transitions is the caller's to carry: in as an input of the
# extension's own, out as an output. A method that takes a prototype has the
# loop inside, and this holds for it: the fields of an extension are zero in a
# new state of a chain (a flag is `false`), and they keep their values from
# one transition and from one round to the next. A chain has a point of its
# own that it calls once, before its first transition (`_NUTS_CHAIN_POINTS`).
# A statistic over a whole run starts there:
#
#     observe_chain_start!(; position) = begin
#         count = 0
#         centre = zero(position)
#         scatter = zero(eye)
#     end
#
# Layers. The author of a method also names the routines that are open. A state
# given as a layer replaces one by defining it under the name of the state that
# owns it, as Julia extends a function of another module. Inside, `next` calls
# the routine it replaces:
#
#     @kernel zero_is_a_turn() = begin
#         nuts.turns(u, v, rho) = next(u, v, rho) | (dot(u, rho) == 0) | (dot(v, rho) == 0)
#     end
#
# `next` is that routine in the text of the routine which replaces it, and
# there it wins over whatever else has the name, so that a layer means the same
# in every module and under every builder. It loses nothing by that: a layer
# reads no function of `bindings` (below), and a function of its own module
# that is named `next` it calls under another name. In every other text `next`
# is a name as any other: a method of a state, an observer's routine or a
# routine that a layer's own text calls finds a function of `bindings`, a
# kernel of its module or an update under it as it would under any name. The
# macro knows the one kind of text from the other by its spelling,
# `state.routine(...) = ...`. A free routine has no such spelling, and its
# text is read both ways (`_bound_layer`).
#
# Layers apply in the order given: the last one is what the method calls, and
# its `next` is the layer before it. A layer changes what the method computes
# through the result of the routine it replaces. In that routine it writes its
# own fields and, of its arguments, what the routine it replaces writes; no
# input and no other quantity of the method (`_check_layer`). Where the method
# calls that routine in the statements of an `only_saves_work`, it writes no
# field at all: a target that does not test the guard makes those calls
# always, and a count kept there would differ between targets
# (`_check_guarded`). NUTS's test of a turn by DynamicHMC's rule and Stan's is
# called so; BlackJAX's is not. A value that a layer changes goes into the call
# of `next` as an expression, as in `next(u, v, 2 .* rho)` (`turns_on_nothing`,
# test/extensions.jl). A value that takes several steps is the result of a
# kernel of the module, called in that expression (`turns_on_emptied`). An
# argument of that call is a name or an expression (`turns_on_emptied_sum`).
# A layer may listen at points too, and there it assigns only its own, as an
# observer does.
#
# Which routine the author may open. One that assigns a number of the method may
# always be opened. One that assigns an array or a record of the method is
# opened only if no statement of the method names it before the routine's call:
# neither in the statement that calls the routine, nor in one that calls a
# method which calls the routine in turn. Where a statement has `w` in front of
# such a call, the syntax pass keeps what `w` is there, since the routine gives
# `w` another value. A layer may leave that assignment out. The statement then
# has the value from before, where Julia has `w` itself, and the two differ
# where the layer, a later step, or the update that is given `w` writes into
# it. The build refuses such a statement where a layer stands in the place of
# the routine (`_layer_left_out`). No statement of the package's methods names
# what an open routine assigns before a call that reaches it.
#
# What an extension reads. The text of an extension names its arguments (what a
# point passes, what the routine it replaces takes), its own fields, and what
# is in its header. Any other name of the method is refused when the method is
# built, also behind `self.`, as a group of the method, and in the text of a
# state that the extension holds. A name is asked when its text is read, and
# once more when the method is built (`_check_named`): a value that only an
# update of a held state assigns has no quantity before. A header names
#
#   - an input of the method. It reads the quantity of that name as it is when
#     the extension's text runs: a method that assigns an input of its own, as
#     a transition assigns `position`, has moved it by then;
#   - a field that the method's author offers for reading (`offered` of the
#     pieces), as `num_doublings` of NUTS;
#   - an input of the extension's own, of which the builder takes an example,
#     as in `inputs=(; limit=0.5)`, under a name that the method does not have
#     (`_check_added`). A floating-point example takes the method's
#     floating-point type, whatever precision it was written in: a method of
#     single precision has no double in it, in Julia, in JAX and in C++. An
#     integer stays an integer and a flag a flag. A value given for the input
#     later is taken as an entry takes its own (`_as_example`): a real number
#     for a floating-point input, an integer for an integer, a flag for a
#     flag, an array of as many dimensions for an array. Any other value is
#     refused, by the Julia entries and by the emitted JAX entry alike; C takes
#     a typed record and has nothing to refuse. Every example is of an input
#     that a text of an extension reads: one that no header names, as a
#     misspelt name, and one that a header names and no text reads are refused
#     with their names when the method is built.
#
# A method that is called again and again keeps its state among its inputs:
# the warm-up and the fixed-metric chain take theirs as a prototype, and the
# leaf step is told whether a transition is under way. Nobody promised the
# names of that state, so a header names none of it but what the method offers
# (`_check_kept`), and the settings of the prototype: what the builder of the
# prototype takes by keyword and no state of the method has
# (`_chain_settings`). On a method that takes a prototype, an input of the
# extension's own is given as on every builder, by its example, and is no field
# of the prototype (`_add_inputs!`). The method keeps the example, which is the
# input's value in every chain. A prototype that a chain's state is made from
# may have a field of the name: then that is the chain's value, taken at the
# example's type (`_whmc_added`). The list that a Python driver builds a chain
# from writes every `UInt64` as a key of the chain, so an example of that type
# is refused on these two builders (`_chain_examples`).
#
# The header is therefore the list of what an extension depends on besides the
# points and routines it is written for. Every other value that the method
# computes reaches it only as an argument.
#
# In place of a part. Two more ways put a text in place of a part of a method,
# and it is read as an extension's is. A builder binds a routine in place of
# an open free routine, as `riemannian_hmc(...; bindings)` does for the
# implicit step; it is a layer without a state, and calls the routine it
# replaces as `next`. A builder binds a state in place of one that another
# state holds, as `warmuphmc_method(...; step_size_rule)` does (below).
#
# Two spellings give an extension to a method. The builder's keywords, as in
# `reactive_nuts_method(...; layers=(patient_turns,), observers=(energy_watch,))`,
# and the verb that a pure kernel and an RKPPL model have, with the same
# keyword for what is replaced and the same rule that the base stays as it was:
#
#     pieces = merge(nuts_pieces(DynamicHMCRule()), patient_turns; replace=(:turns,))
#     pieces = merge(pieces, energy_watch)

"""The texts of a method: the states it is built from, the points at which
added code may listen, the routines that a layer may replace, the fields that
the header of an extension may name, and the states that extend it, in the
order they apply."""
struct _KernelPieces
    states::Tuple
    points::Tuple{Vararg{Symbol}}
    open::Tuple{Vararg{Symbol}}
    offered::Tuple{Vararg{Symbol}}
    extensions::Tuple
    # The inputs that the builder's caller added for the extensions (`_check_added`).
    added::Tuple{Vararg{Symbol}}
    # The rule that the pieces are of, where they say one: the pieces of a NUTS method do (`nuts_pieces`),
    # and a builder takes from it what the text of that rule holds fixed.
    rule::Union{Nothing,Symbol}
end
_KernelPieces(states::Tuple; points=(), open=(), offered=(), rule=nothing) =
    _KernelPieces(states, Tuple(points), Tuple(open), Tuple(offered), (), (), rule)
# The same pieces with other states or other extensions. They stay of the rule they were of.
_pieces(p::_KernelPieces; states=p.states, points=p.points, extensions=p.extensions, offered=p.offered, added=p.added) =
    _KernelPieces(states, Tuple(points), p.open, Tuple(offered), extensions, Tuple(added), p.rule)

_extension_names(state::_KernelState) = _julia_names(fieldnames(typeof(getfield(state, :methods))))
_replaced(state::_KernelState) = Symbol[first(pair) for pair in state.replaces]
_is_layer(state::_KernelState) = !isempty(state.replaces)
_extension_kind(state::_KernelState) = _is_layer(state) ? "layer" : "observer"
_replaced_names(state::_KernelState) = join(("`$owner.$name`" for (name, owner) in state.replaces), ", ")

"""The pieces with `layers` and then `observers` behind the extensions they have."""
# An extension is in a method once. The same state a second time is refused by identity, before any text
# is read: read twice it would assign its own fields a second time, and the words for that
# (`_check_assigned`) are for two states that share a name. `first` says where the first one came from.
_refuse_twice(extension::_KernelState, first::String, again::String) = throw(ArgumentError(
    "the $(_extension_kind(extension)) `$(extension.name)` is in this method twice: $first, and $again. Give it once"))

# `held` says where the extensions came from that the pieces have already.
function _with_extensions(pieces::_KernelPieces; layers=(), observers=(),
        held::String="the pieces given as `pieces=` hold it")
    for layer in layers
        layer isa _KernelState && _is_layer(layer) || throw(ArgumentError(
            "a layer is a state that replaces a routine, which its text defines under the name of the state " *
            "that owns it, as in `@kernel mine() = begin nuts.turns(u, v, rho) = ... end`; got " *
            (layer isa _KernelState ? "`$(layer.name)`, which replaces none" : "a $(typeof(layer))")))
    end
    for observer in observers
        observer isa _KernelState || throw(ArgumentError(
            "an observer is a state with routines, defined with `@kernel name(...) = begin ... end`; got a $(typeof(observer))"))
        _is_layer(observer) && throw(ArgumentError(
            "`$(observer.name)` replaces $(_replaced_names(observer)), so it is a layer and no observer: " *
            "an observer leaves what the method computes as it is"))
    end
    seen = Pair{Any,String}[extension => held for extension in pieces.extensions]
    for (keyword, given) in (("layers", layers), ("observers", observers)), extension in given
        at = findfirst(pair -> first(pair) === extension, seen)
        isnothing(at) || _refuse_twice(extension, last(seen[at]), "`$keyword` gives it again")
        push!(seen, extension => "`$keyword` gives it")
    end
    _pieces(pieces; extensions=(pieces.extensions..., layers..., observers...))
end

"""
    merge(pieces, extension; replace=())

The pieces with one more extension behind those they have. As for a pure
kernel, `merge` adds: without `replace` the extension is an observer, which
listens at points and leaves what the method computes as it is. The routines
of the method that the extension replaces are named in `replace`. `pieces`
stays as it was.
"""
function Base.merge(pieces::_KernelPieces, extension::_KernelState; replace=())
    named = replace isa Symbol ? Symbol[replace] : Symbol[replace...]
    replaced = _replaced(extension)
    isempty(setdiff(replaced, named)) || throw(ArgumentError(
        "`$(extension.name)` replaces $(_replaced_names(extension)), and `merge` leaves the method as it was " *
        "unless it is told what to replace: write `merge(pieces, $(extension.name); replace=$(Tuple(replaced)))`"))
    unknown = setdiff(named, replaced)
    isempty(unknown) || throw(ArgumentError(
        "`replace` names `$(first(unknown))`, which `$(extension.name)` does not replace: " *
        (isempty(replaced) ? "its text replaces no routine" : "it replaces $(_replaced_names(extension))") *
        ". An extension replaces a routine by defining it as `state.$(first(unknown))(...) = ...`"))
    any(held -> held === extension, pieces.extensions) && throw(ArgumentError(
        "the $(_extension_kind(extension)) `$(extension.name)` is in these pieces already: `merge` adds an " *
        "extension once"))
    _pieces(pieces; extensions=(pieces.extensions..., extension))
end

"""Does any extension listen at a point? A method without a listener is built
with its points switched off."""
_listens(pieces::_KernelPieces) =
    any(state -> any(in(pieces.points), _extension_names(state)), pieces.extensions)

# One listener at a point. `reader` is that of the extension that brings it; a
# state of the method that listens has none, and neither has a state that holds
# the text with the point. That one gives an update of its own, which runs on
# the holder's fields (`_configured_scope`).
struct _KernelListener
    routine::Union{_KernelRoutine,_GivenMethod}
    reader::Union{Nothing,_KernelReader}
end

# A point's entry in the routine table: its listeners in the order they run,
# and the keywords under which the method's text passes values there.
struct _KernelPoint
    name::Symbol
    listeners::Vector{_KernelListener}
    passed::Set{Symbol}
end

# A layer's entry in the routine table. `next` is the entry it replaces: the
# routine of the method, or the layer before it.
struct _KernelLayer
    routine::_KernelRoutine
    next::Any
    reader::_KernelReader
end

# The routine of the method under the layers that replace it, where `next`
# reaches it. Its text is the method's, and reads what the method reads.
struct _KernelReplaced
    routine::_KernelRoutine
end

# The fields of a state, and its inputs where no field has the name, by the
# state they belong to.
function _note_names!(theirs::Dict{Symbol,Symbol}, state::_KernelState; inputs::Bool=true)
    for name in _julia_names(state.fields)
        theirs[name] = state.name
    end
    inputs || return theirs
    for name in _julia_names(state.inputs)
        get!(theirs, name, state.name)
    end
    theirs
end

# The routine table of the states, with every layer in front of the routine it
# replaces and a list of listeners for every point; and the states with the
# extensions behind them: their equations and fields are set up after those of
# the method; and for every extension what its text may read.
function _extend_table(@nospecialize(members::NamedTuple), @nospecialize(states::Tuple), pieces::_KernelPieces)
    # The state that owns each open routine.
    owners = Dict{Symbol,Symbol}()
    for name in pieces.open, state in states
        state isa _KernelState && isdefined(getfield(state, :methods), name) && (owners[name] = state.name)
    end
    opened = join(("`$(owners[name]).$name`" for name in pieces.open if haskey(owners, name)), ", ")
    isempty(opened) && (opened = "none")
    # What belongs to the states of the method, read from the states it is built from.
    theirs = Dict{Symbol,Symbol}()
    for state in states
        state isa _KernelState && _note_names!(theirs, state)
    end
    readers = IdDict{Any,_KernelReader}()
    for state in pieces.extensions
        others = copy(theirs)
        for other in pieces.extensions
            other === state || _note_names!(others, other; inputs=false)
        end
        readers[state] = _KernelReader(state, others, nothing, pieces.offered)
    end
    points = Dict{Symbol,_KernelPoint}()
    for name in pieces.points
        # A state of the method itself may listen too, as the warm-up's chain does.
        listeners = isdefined(members, name) ? [_KernelListener(getfield(members, name), nothing)] : _KernelListener[]
        points[name] = _KernelPoint(name, listeners, Set{Symbol}())
    end
    for state in pieces.extensions
        routines, reader = getfield(state, :methods), readers[state]
        replaced = Dict{Symbol,Symbol}(state.replaces)
        for name in _extension_names(state)
            if !haskey(replaced, name)
                haskey(points, name) || throw(ArgumentError(
                    "the $(_extension_kind(state)) `$(state.name)` defines `$name`, which is no point of this method; " *
                    "its points are $(pieces.points). " * (_is_layer(state) ? "Beside what it replaces, a layer" :
                        "An observer") * " defines routines under the names of points alone. A helper is a " *
                    "routine of the module, written as `@kernel $name(...) = begin ... end`, or an update of a " *
                    "state that the extension holds"))
                push!(points[name].listeners, _KernelListener(getfield(routines, name), reader))
                continue
            end
            owner = replaced[name]
            get(owners, name, nothing) === owner || throw(ArgumentError(
                "the layer `$(state.name)` replaces `$owner.$name`, which is no routine that this method opens; " *
                "the routines a layer may replace are $opened"))
            below = getfield(members, name)
            below isa _KernelLayer && name ∉ state.nexts && throw(ArgumentError(
                "the layers `$(below.reader.owner.name)` and `$(state.name)` both replace `$owner.$name`, and " *
                "`$(state.name)` does not call `next`, so `$(below.reader.owner.name)` would have no effect; " *
                "call `next(...)` in `$(state.name)`, or leave one of the two out"))
            below isa _KernelRoutine && (below = _KernelReplaced(below))
            members = merge(members, NamedTuple{(name,)}((_KernelLayer(getfield(routines, name), below, reader),)))
        end
    end
    table = merge(members, NamedTuple{pieces.points}(Tuple(Any[points[n] for n in pieces.points])))
    table, (states..., pieces.extensions...), readers
end

# ---- Points ----------------------------------------------------------------

# What the point passes to one listener: the leading positional values and the
# keywords that the listener names.
Base.@nospecializeinfer function _listener_arguments(p::_KernelPoint, l::_KernelListener, @nospecialize(args), @nospecialize(kws))
    routine = _kernel_routine(l.routine)
    passed = _julia_names(fieldnames(typeof(kws)))
    taken = Symbol[n for n in _julia_names(routine.keywords) if n in passed || !isdefined(routine.defaults, n)]
    who = l.routine isa _GivenMethod ? "`$(routine.name)`" : isnothing(l.reader) ? "a listener" :
        "the $(_extension_kind(l.reader.owner)) `$(l.reader.owner.name)`"
    length(routine.positional) <= nfields(args) && issubset(taken, passed) || throw(ArgumentError(
        "the point `$(p.name)` passes $(nfields(args)) positional value$(nfields(args) == 1 ? "" : "s") and the keywords " *
        "$(Tuple(passed)); $who takes the leading positional values and any of the keywords, " *
        "not $(routine.positional) and $(routine.keywords)"))
    positional = Tuple(Any[getfield(args, i) for i in 1:length(routine.positional)])
    positional, NamedTuple{Tuple(taken)}(Tuple(Any[getfield(kws, n) for n in taken]))
end

# ---- What an extension may name ---------------------------------------------

# The scope that the text of the extension `reader` is built in.
_kernel_reading(s, reader) = s.reader === reader ? s : _KernelScope(s.source, s.bindings, s.constants, s.groups,
    s.methods, s.arguments, s.handed, s.records, s.members, s.prologue, s.active, reader)

# The inputs of the method as a message lists them: a method that carries its
# state has a long list, of which the first are shown.
function _method_inputs(s)
    names = sort!(collect(s.source.entries))
    length(names) <= 16 ? "$(Tuple(names))" : "$(Tuple(names[1:16])) and $(length(names) - 16) more"
end

# A name in the text of an extension that is none of its arguments. It may be a
# field of its own or an input in its header. Any other name of the method is
# refused. A name the method does not have is Julia's: a function, a constant.
function _kernel_reads(s, n::Symbol)
    reader = s.reader::_KernelReader
    state = reader.owner
    # An input in its header that its text names is read (`_check_added`).
    n in _own_inputs(state) && push!(reader.read, n)
    (n in _own_fields(state) || n in _own_inputs(state) || n === :__self__) && return
    # The method names its scratch values so. A text has its own as arguments, which do not come here.
    first(String(n)) == '#' && throw(ArgumentError(
        "$(_reader_said(reader)) names `$n`, which it does not take: a name that begins with `#` is a scratch value " *
        "of the method, and such a name moves whenever the method's text does. $(_NOT_OPEN)"))
    isnothing(reader.held) || return _held_reads(s, reader, n)
    what = if n in reader.offered && haskey(reader.theirs, n)
        "is a field that the method offers for reading: name it in the header, as in " *
            "`@kernel $(state.name)($n) = begin ... end`"
    elseif n in s.source.entries
        "is an input of the method: name it in the header, as in `@kernel $(state.name)($n) = begin ... end`"
    elseif isdefined(s.methods, n)
        "is a routine of the method: an extension calls the routine it replaces as `next`, and no other"
    elseif haskey(reader.theirs, n)
        "belongs to `$(reader.theirs[n])`"
    elseif !isnothing(_slot_holder(s, n))
        # Asked before the values of the method: one that only an update of the
        # held state assigns is among those as soon as that update was read, and
        # the words do not depend on which text was read first.
        "is a value that `$(_slot_holder(s, n))` keeps, a state that the method holds"
    elseif haskey(s.records, n) || haskey(s.members, n) || isdefined(s.groups, n) || _declared(s.source, n)
        "is a value of the method"
    elseif isdefined(s.constants, n) || isdefined(s.bindings, n)
        "is bound when the method is built"
    else
        return _note_named!(reader, n)
    end
    throw(ArgumentError("$(_reader_said(reader)) names `$n`, which it does not take: `$n` $what. $(_reader_takes(reader))"))
end
# What a refusal says of a value that is not open to an extension.
const _NOT_OPEN = "A value of the method that none of these gives is not open to an extension: it reaches one " *
    "where the method's author passes it at a point or offers it for reading"
# The state held in this method that keeps a value under the name `n`: its
# slots are `name_field`, also those of the states that it holds itself.
function _slot_holder(s, n::Symbol)
    for (name, member) in s.members
        n in member.own && return name
    end
    nothing
end
# What the author of a text spliced into it, `$(:name)`. A name given so is a
# quantity of the method by its name, past the lookup that every other name of
# the text takes. To a text of the method the value is given back as it is, and
# an expression reads the quantity of that name; one that is read as an
# extension's names what it takes itself. Where an update assigns a value, no
# text has a spliced name: that is refused where the update's writes are
# collected, before the text comes here (`_kr_member`, `_spliced_place`).
function _kernel_spliced(s, @nospecialize(value))
    reader = s.reader
    isnothing(reader) && return value
    name = _spliced_name(value)
    isnothing(name) && return value
    throw(ArgumentError(
        "$(_reader_said(reader)) splices the name `$name` into its text, as `\$(:$name)`, which would name a quantity of " *
        "the method past what the text takes. Write the name itself, `$name`: it is then an argument, a field of " *
        "the text's own or an input in its header, or it is refused with the way to take it"))
end
# The first name in what a text spliced: the name itself, or one that a tuple
# holds at any depth, as the lowering's own names for a record are.
function _spliced_name(@nospecialize(value))
    value isa Symbol && return value
    value isa Union{Tuple,NamedTuple} || return nothing
    for i in 1:nfields(value)
        name = _spliced_name(getfield(value, i))
        isnothing(name) || return name
    end
    nothing
end
# A field that a value passed to an extension does not have: the phase point at
# a point holds its own six, and not the metric it was made with.
Base.@nospecializeinfer function _kernel_no_field(s, @nospecialize(x::NamedTuple), field::Symbol)
    throw(ArgumentError(
        "$(_reader_said(s.reader)) reads `$field` of a value it was passed, which holds $(keys(x)) and no `$field`. " *
        "What else the method has reaches an extension through its header: an input of the method, or a field " *
        "that the method offers for reading"))
end
# A field named through the receiver, `self.field`, and `t.field` in a free
# update that was given the state whole (`_kernel_field`, `_kernel_peek`): what
# the name alone is in that text, past the arguments of the update
# (`_kernel_named`). In a text that is read as an extension's it is a name
# like any other, and one that the text takes. In a state that another state
# holds it is the held state's own value of the name, and what an equation of
# the state fixed is fixed through the receiver too.
# The build asks what it knows by the same name, where a condition reads the
# field and where an assignment writes it (`_kernel_known_field`,
# `_kernel_whole`): asked by the field's bare name, `self.record` would be the
# method's `record` of `constants`, past the reader.
function _kernel_own(s, field::Symbol)
    isnothing(s.reader) || _kernel_reads(s, field)
    _kernel_named(s, field)
end
_own_fields(state::_KernelState) = state.fields
_own_inputs(state::_KernelState) = state.inputs
_own_fields(@nospecialize(routine::_KernelRoutine)) = ()
_own_inputs(@nospecialize(routine::_KernelRoutine)) = ()

# Who a text that stands in place of a part of the method is, and what it reads.
function _reader_said(reader::_KernelReader)
    owner = reader.owner
    isnothing(reader.held) && return "the $(_extension_kind(owner)) `$(owner.name)`"
    owner isa _KernelRoutine && return "the routine `$(owner.name)`, bound in place of `$(reader.held)`,"
    holder = reader.holder
    isnothing(holder) && return "the state `$(owner.name)`, held in place of `$(reader.held)`,"
    # Held by a text that is read with a reader: an extension's own, or that of a state which is held.
    _extends(holder) ? "the state `$(owner.name)`, which an extension holds," :
        "the state `$(owner.name)`, which `$(holder.owner.name)` holds,"
end

# What such a text may name, for a refusal.
function _reader_takes(reader::_KernelReader)
    owner = reader.owner
    owner isa _KernelRoutine && return "A routine bound in place of another reads its arguments and what they hold, " *
        "and calls the routine it replaces as `next`"
    isnothing(reader.held) && return "The text of an extension reads its arguments (what a point passes, or what the " *
        "routine it replaces takes), its own fields $(owner.fields) and the inputs in its header $(owner.inputs). $(_NOT_OPEN)"
    "The text of a held state reads its arguments, its fields $(owner.fields) and its inputs $(owner.inputs); " *
        "what it needs of the method is an input in its header that the state holding it gives"
end

# A name that nothing of the method answered to when the text was read. It is
# taken for Julia's, a function or a constant, and kept with the words of its
# refusal until the method is built (`_check_named`).
function _note_named!(reader::_KernelReader, n::Symbol)
    entry = (_reader_said(reader), _reader_takes(reader), n)
    entry in reader.named || push!(reader.named, entry)
    nothing
end

# When every entry of the method is built: no text that was read as an
# extension's named a value of the method. A name is checked when its text is
# read, and a value that only an update of a held state assigns (`da_t`) has no
# quantity before that update is taken in. Nor does the scope of a held state
# have the states that the method holds: it has its own. So the names that were
# taken for Julia's are asked once more here, where the method has every value
# it will have: those of the extensions (`readers`) and of the states they
# hold, and those of what a builder bound in place of a part.
function _check_named(s, readers)
    lists = Any[]
    isnothing(readers) || foreach(reader -> push!(lists, reader.named), values(readers))
    for i in 1:nfields(s.bindings)
        bound = getfield(s.bindings, i)
        bound isa _KernelReader && push!(lists, bound.named)
        bound isa _KernelLayer && push!(lists, bound.reader.named)
    end
    for named in lists, (said, takes, n) in named
        holder = _slot_holder(s, n)
        # A name that a text uses as a value is a quantity by that use alone. So what is declared here
        # is a value that the method came to have, or a name that nothing has, as a misspelt one is.
        what = !isnothing(holder) ? "is a value that `$holder` keeps, a state that the method holds" :
            _declared(s.source, n) ? "is a value of the method, or a name that nothing gives a value, as a misspelt name is" :
            continue
        throw(ArgumentError("$said names `$n`, which it does not take: `$n` $what. $takes"))
    end
end

# ---- A state held in place of another ----------------------------------------
#
# A state can hold another one, as in `da = dual_averaging(; target)`, call its
# updates and read its values. A builder that binds a state under that name,
# `bindings = (; dual_averaging=_held_binding(:dual_averaging, my_rule, promise))`,
# has the bound one held instead. What the holder uses of it is a promise that
# the builder writes down and checks (`_check_held`): the `inputs` it gives,
# the fields it `offered` to a header, the `updates` it calls and the `values`
# it reads. The text of the bound state names its inputs, its fields and its
# arguments, and nothing else of the method. Its updates write its own values
# and not what they are told (`_check_update`). It may hold a state in turn,
# also the one whose name it is bound under: a binding under the name of a
# state stands for it in a text of the method and in no other (`_held_reader`).

# Whether `reader` is that of an extension's own text: an observer's or a layer's, and not that of a
# state or a routine which stands in place of another.
_extends(reader) = reader isa _KernelReader && isnothing(reader.held) && reader.owner isa _KernelState
# Whether `reader` is that of a state's own text which is read with a reader: a state that an extension
# holds, at any depth, or a state held in place of a state of the method, or a state that one of these holds.
_is_held(reader) = reader isa _KernelReader && !isnothing(reader.held) && reader.owner isa _KernelState

function _held_reader(s, state::_KernelState)
    # A binding under the name of a state stands for it where a text of the method holds it, and nowhere
    # else. Every text that is read with a reader holds the state that its own text names. What is bound
    # when the method is built is not open to an extension, so a rule that a builder's caller put in place
    # of `dual_averaging` is not what an observer's own `dual_averaging` becomes, nor that of a state which
    # the observer holds. And a rule held in place of `dual_averaging` whose own text holds
    # `dual_averaging` holds the package's state, and not itself.
    bound = isnothing(s.reader) && isdefined(s.bindings, state.name) ? getfield(s.bindings, state.name) : state
    bound isa _KernelReader && return bound      # a builder's `_held_binding`
    if bound !== state
        # A binding under the name of a state that another one holds stands for that state.
        bound isa _KernelState || throw(ArgumentError(
            "the binding `$(state.name)` is a `$(typeof(bound))`. It stands for a state that another one holds, so it is " *
            "a state itself, as in `@kernel my_rule(fields...; inputs...) = begin ... end`"))
        # Held by a text of the method itself, as a caller of `kernel_method` may bind it past every
        # builder: its list of free names is its own and nothing asks it again.
        return _KernelReader(bound, Dict{Symbol,Symbol}(), state.name, (), Any[])
    end
    # A state held by a text that is itself read with a reader: by an
    # extension, by a state held in place of another, or by a state that one
    # of these holds. What its holder may not name it may not name, and
    # nothing of its holder. It knows its holder, for the words of a refusal.
    isnothing(s.reader) && return nothing
    theirs, holder = copy(s.reader.theirs), s.reader.owner
    holder isa _KernelState && _note_names!(theirs, holder)
    _KernelReader(state, theirs, state.name, (), s.reader.named, Set{Symbol}(), s.reader)
end

# The slots in which a state that is read with a reader keeps values, noted
# where it is held (`_kernel_instance!`), before its own equations are set up.
# They are its own, which is every name of its record that its holder did not
# give, and of what its holder gave it those that the holder lends. An
# extension lends its own fields, less what another state that it holds keeps
# as its own (`_extension_lends`). A state that is held lends what it keeps,
# and that has no value of a state inside it, since it is noted before the
# state's equations hold one. A text of the method gives a state held in place
# of one of its own
# nothing to write: what the chain gives a step-size rule, the rule reads. A
# state that such a state holds in turn writes what it is given of these
# (`_check_update`). So a rule held in place of `dual_averaging` can hold the
# package's `dual_averaging`, give it the five values that the chain carries
# for the rule, and call its updates.
function _note_keeps!(reader::_KernelReader, s, record::NamedTuple, actual::AbstractDict, names)
    given = Set{Symbol}()
    for n in names
        haskey(actual, n) ? _kernel_write!(given, actual[n]) : _kernel_write!(reader.keeps, getfield(record, n))
    end
    holder = s.reader
    # The state is not among the holder's yet (`_kernel_instance!`), so every state that is, is another one.
    lent = _extends(holder) ? _extension_lends(s, holder.owner, nothing) : _is_held(holder) ? holder.keeps : return
    union!(reader.keeps, Iterators.filter(slot -> !isnothing(_part_in(s.source, slot, lent)), given))
    nothing
end

# What an extension lends a state that it holds, to keep values in and to
# write: the extension's own (`_extension_own`), less what another state that
# it holds keeps as its own. One state keeps a value, so the sums of
# `sums = shifted_sums(...)` are written by the updates of `sums` and by no
# update of a second state, however that one came by them. `mine` is the name
# under which the extension's text holds the state that is lent to, and
# `nothing` for a state that is not among the extension's states.
function _extension_lends(s, state::_KernelState, mine)
    lent = _extension_own(s, state)
    for name in _julia_names(state.fields)
        name === mine || !haskey(s.members, name) || setdiff!(lent, _member_own(s.members[name]))
    end
    lent
end

# The binding with which a builder puts `state` in place of the state that
# another one holds as `name`, under the promise it has checked (`_check_held`).
_held_binding(name::Symbol, state::_KernelState, promise::NamedTuple) =
    _KernelReader(state, Dict{Symbol,Symbol}(), name, Tuple(promise.offered))
# What the holder gives a state held under `promise`, and therefore does not carry for it.
_held_given(promise::NamedTuple) = (promise.inputs..., promise.offered...)

# What a builder bound in place of a part of a method: each is told the names
# of the method's states, so that it is refused one whether or not the method
# has computed it by then.
function _note_bound!(@nospecialize(bindings::NamedTuple), @nospecialize(states::Tuple))
    for i in 1:nfields(bindings)
        bound = getfield(bindings, i)
        reader = bound isa _KernelReader ? bound : bound isa _KernelLayer ? bound.reader : continue
        for state in states
            state isa _KernelState && _note_names!(reader.theirs, state)
        end
    end
end

# An update of a state whose text is read as an extension's writes that state's
# own values: its fields and what its holder carries for it. It does not write
# what its holder gives it or tells it, with one exception. A state that an
# extension holds keeps its values where the extension says, and the extension
# has storage of its own: the fields that its text assigns. Given one of
# those, as in `acc = welford(count, centre, scatter; eye)`, the state's
# updates write it. That set (`_extension_own`) has no name of the extension's
# header in it and no quantity of the method: the checks at a point and in a
# layer compare with the same one (`_check_listener`, `_check_layer`). What
# another state of the extension keeps as its own is in that set, since an
# extension's own text may call that state's updates at a point, and it is not
# lent to this state (`_extension_lends`).
#
# The same one level down. A state that is itself held gives a state that it
# holds what it keeps values in (`_note_keeps!`), and the inner state's updates
# write that: `inner = dual_averaging(mu, m, hbar, log_step, log_step_bar;
# target)` in the text of a step-size rule, with the rule's own five names.
#
# So one line refuses a write of a value that another state of the same holder
# keeps as its own, in an extension as in a rule, and however the update came
# by the value: the state was given it where it is held
# (`other = resets(sums.delta)`), the update is told it at the call and
# assigns the name (`clear!(cleaner, sums.delta)`), or the update is handed
# the state and assigns a field of it (`clear!(cleaner, sums)`). It asks what
# the update writes and not what it is told: a state that is given such a
# value, or told it, and only reads it is built.
#
# What counts as written is what the text of the update assigns
# (`_kernel_writes!`), with each name it is told standing for what the call
# gave. A value that is told at a call is held in a copy across the call where
# the update can overwrite it (`_kernel_expand`), so an assignment to the name
# of such an argument changes the copy when the method runs, and not the
# caller's value. The check refuses the text all the same, as it refuses an
# assignment to the acceptance rate that a rule is told
# (`rule_that_overwrites`): the text says that it writes a value which is not
# the state's. Through a state that is handed whole the write arrives.
#
# `writes` are the quantities that this call of the update writes (`_asked_twice`). The build can hold a named tuple or a
# stream as one value, and then a field of it that the update writes is the state's where the value is (`_foreign`).
Base.@nospecializeinfer function _check_update(s, @nospecialize(f::_MemberMethod), writes::Set{Symbol})
    reader, own = f.scope.reader::_KernelReader, Set{Symbol}()
    # The name under which the calling text holds the state.
    mine = nothing
    for (held, member) in s.members
        member.scope === f.scope || continue
        mine = held
        union!(own, _member_own(member))
    end
    # A member that was handed on is not among the caller's: then it is what its record holds, and what its
    # update writes of its holder's is noted where it is held, as for a call by its name there (`_check_handed`).
    # A state that the caller holds and that has nothing of its own (no field, no state in it, every input given)
    # has nothing to write but what its holder lends it, below: its record names only what it was given.
    # Where what it was given is a value of the method, the check of the text around the call refuses the
    # write before this one is reached: that of an update, of a point, of a replaced routine. A call with
    # no text around it, among the equations of the text that holds the state, is refused where the text
    # is read (`_kr_block`: a call that stands by itself among the equations of a state). Whoever takes
    # that refusal out makes this check the only one for such a call.
    # Where what it was given is a value that another state of the same holder keeps as its own, as in
    # `other = resets(inner.t)` in the text of a step-size rule, the chain's check of the rule's update
    # passes the write, since what a state holds is among the values that the rule's updates write. Then
    # this check is the only one that refuses it (`rule_clears_anothers`, test/extensions.jl). The same
    # for the states of an observer, where the check at the point passes the write (`_check_listener`).
    # A state cannot be bound past the builders from outside: `bindings` takes no state (`_sampler_binding`).
    if isnothing(mine)
        _kernel_write!(own, f.scope.groups)
        for (_, member) in s.source.build.held_states
            member.scope === f.scope && union!(own, _member_own(member))
        end
        _check_handed(s, reader, f.scope, writes)
    else
        _check_shared(s.source, Any[s.groups], reader, mine, writes, own)
    end
    # The text that calls the update is an extension's own: what that extension lends is the state's to
    # write, which is the extension's own less what another state that it holds keeps as its own.
    holder = s.reader
    extends = _extends(holder)
    extends && union!(own, _extension_lends(s, holder.owner, mine))
    # The text that calls the update is that of a state which is itself held (`_is_held`). Such a state
    # gives a state that it holds what it keeps values in itself (`_note_keeps!`): that is the inner
    # state's to write, wherever the text calls its update.
    inner = _is_held(holder)
    inner && union!(own, holder.keeps)
    foreign = _foreign(s.source, writes, own)
    isempty(foreign) && return
    name = first(foreign)
    # For the words alone: whose the value is, where another state of the same holder keeps it as its own.
    kept = isnothing(reader.holder) ? nothing : _kept_by_another(s, reader.holder, mine, name)
    whose = isnothing(kept) ? "" :
        ": `$(first(kept))`, another state that the same text holds, keeps it as its own, as `$(last(kept))`"
    # The words name the two ways by which a write of the holder's arrives: the state was given the value
    # where it is held, or it has the holder whole and assigns a field of it. They say once what an
    # assignment to the name of an argument does, and promise no write by it. A field of the holder's own
    # that an update is told and assigns is not met here. The update is refused where its body is built,
    # unless it reads or returns the name afterwards (`_kernel_unread`; `tells_two`, test/extensions.jl).
    rule = extends ?
        "An update of a state that an extension holds writes the state's own values, and a field of the " *
        "extension's own that the state was given where it is held: one of those which the text of " *
        "`$(holder.owner.name)` assigns, $(holder.owner.fields), which an update also writes through the extension " *
        "handed whole, as in `whole.field = value`. `$name` is neither$whose" :
        inner ?
        "An update of a state that `$(holder.owner.name)` holds writes the state's own values, and what the " *
        "state was given where it is held of that which `$(holder.owner.name)` keeps values in: the own values " *
        "of `$(holder.owner.name)`, and of what `$(holder.owner.name)` was given itself that which its holder " *
        "lets it write. `$name` is neither$whose" :
        "An update of a held state writes that state's own values; it does not write what it is told"
    throw(ArgumentError(
        "$(_reader_said(reader)) writes `$name` in its update `$(f.routine.name)`, which is not its own. " *
        rule * ". An assignment to the name of an argument changes the caller's value where that is a named tuple " *
        "or a random stream, and the update's copy of any other value. Keep the value in a field of the state's own, " *
        "under another name: " *
        "`mine = $name`, and assign `mine`"))
end

# Two states that one text holds do not write the same slot of what the text
# gave them. A state that keeps its values where another one does is that
# state once more, and its update is the other's, run a second time: dual
# averaging would take two steps for each acceptance rate, and the build would
# say nothing. What a held state may write of its holder's is noted where it
# is held (`_note_keeps!`), and what an update writes of that is known where
# the update is called. There the holder's reader notes, for each such slot,
# the state that wrote it, under the name by which the holder's text holds it
# (`mine`), and an update of another state that writes the same slot is
# refused. The update can be called in another text than the holder's, on a
# state that was handed there: it is noted in the same way (`_check_handed`).
# Two states that are given the same slot and of which at most one
# writes it are not met: an input that both read, as `eye` or `target`, and a
# value that one keeps and the other reads. `own` are the slots that the state
# holds under a name of its own, which no two states share
# (`_kernel_instance!`). A state can be given a named tuple or a stream that the
# build holds as one value, and write a field of it: that is the slot that the
# holder's reader notes, and a state that writes the whole of the value, or the
# same field, writes what the other does.
#
# A value that one state keeps as its own is none of this: no holder lends it
# to another state (`_note_keeps!`, `_extension_lends`), so it is in the
# `keeps` of no second state, and the check of the update refuses the write as
# not the state's own (`_check_update`).
#
# Not met either: two states whose updates are both told one field of their
# holder at the call, and both assign the name they are told. Nothing was given
# where the states are held, so no state keeps its values where the other does,
# and each assignment is to the copy in which the value is held across its call
# (`_kernel_expand`). An update that does not read or return the name
# afterwards is refused for that, in any text (`_kernel_unread`; `tells_two`,
# test/extensions.jl). A rule and an observer are the same in this.
#
# `records` are those of the holder's text, for the words: the record of the
# text that makes the call where it holds the state, and else what
# `_check_handed` found.
function _check_shared(ctx, records::Vector{Any}, reader::_KernelReader, mine::Symbol, writes, own)
    holder = reader.holder
    isnothing(holder) && return
    for slot in _foreign(ctx, writes, own)
        given = _part_in(ctx, slot, reader.keeps)
        isnothing(given) && continue
        get!(holder.lent, slot, mine)
        same(n) = _is_part_of(ctx, slot, n) || _is_part_of(ctx, n, slot)
        shared = sort!(Symbol[n for (n, who) in holder.lent if who !== mine && same(n)])
        isempty(shared) && continue
        other = holder.lent[first(shared)]
        # The name that the holder's text has for what the state was given, where its record gives it one.
        said = given
        for record in records, n in fieldnames(typeof(record))
            getfield(record, n) === given && (said = n)
        end
        throw(ArgumentError("$(_reader_said(holder)) gives `$said` to two states that it holds, `$other` and `$mine`, " *
            "and an update of each writes it. One state keeps a value: hold one state and call its update twice, or " *
            "give each state a value of its own to keep. Two states may both read a value that both are given"))
    end
end

# The same for an update that runs on a state in a text which does not hold
# it. A call hands a held state on as itself (`_kernel_handing`), so the update
# of another state can call its update: `add!(p, x)` in
# `add_to!(p, x) = begin add!(p, x) end`, with `add_to!(third, again, x)` in the
# text that holds both. The state writes there what it writes where that text
# calls the update by the state's name. So the write is noted with the same
# reader and under the same name, and a second state that keeps its values
# where another one does is refused in the same words, wherever the two
# updates are called. Else the text of a third state would be a way round the
# check: every value would be taken twice, and the build would say nothing
# (`counts_twice`, test/extensions.jl).
#
# `mine` is the name under which the build keeps the state, which is the one
# that its holder's text has for it (`_kernel_instance!`). The records for the
# words are those of the holder: of each state that is read with the holder's
# reader, since a builder's binding is one reader wherever its state is held
# (`_held_reader`). An extension's own text has none. It is built in the scope
# of the method, and the method has no other name for a field that an
# extension assigns (`_check_assigned`).
function _check_handed(s, reader::_KernelReader, scope, writes)
    holder = reader.holder
    isnothing(holder) && return
    held = s.source.build.held_states
    at = findfirst(h -> last(h).scope === scope, held)
    isnothing(at) && error("an update of the state `$(reader.owner.name)` runs on a state that the build did not " *
        "note where it is held (`_kernel_instance!`)")
    mine, member = held[at]
    records = Any[other.scope.groups for (_, other) in held if other.scope.reader === holder]
    _check_shared(s.source, records, reader, mine, writes, _member_own(member))
end

# The state that the text of `holder` holds besides `mine` and that keeps
# `slot` as its own, itself or in a named tuple, with the value as that text
# names it (`sums.delta`), for the words of a refusal; `nothing` where no such
# state keeps it. The scope of
# an extension shares the table of held states with the whole method, so only
# a state whose reader has the same holder is asked.
function _kept_by_another(s, holder::_KernelReader, mine, slot::Symbol)
    for other in sort!(collect(keys(s.members)))
        member = s.members[other]
        theirs = member.scope.reader
        other !== mine && theirs isa _KernelReader && theirs.holder === holder || continue
        kept = _part_in(s.source, slot, _member_own(member))
        isnothing(kept) && continue
        for n in fieldnames(typeof(member.record))
            getfield(member.record, n) === kept && return (other, "$other.$n$(_part_path(s.source, slot, kept))")
        end
        # A value of a state inside `other`, which the holder's text has no name for.
        return (other, "$slot")
    end
    nothing
end

# The prototype of a method carries what the state held as `stem` carries, and
# nothing that another state in its place would: `how` builds the right one.
function _check_carried(stem::Symbol, state::_KernelState, prototype::NamedTuple, given::Tuple, role::String, how::String)
    said = "the $role `$(state.name)`"
    for n in state.inputs
        n in given || isdefined(state.defaults, n) || haskey(prototype, Symbol(stem, :_, n)) || throw(ArgumentError(
            "the prototype has no `$(stem)_$n`, which $said carries; build it with `$how`"))
    end
    prefix = string(stem, "_")
    for slot in keys(prototype)
        startswith(String(slot), prefix) || continue
        Symbol(chopprefix(String(slot), prefix)) in state.inputs && continue
        throw(ArgumentError("the prototype has `$slot`, which $said does not carry: it was built for another " *
            "$role. Build it with `$how`"))
    end
end

# The names under which a state holds its values, for a state held by a text
# that is read as an extension's: none is a name of the method. An input in the
# holder's own header may carry an input of the state it holds, which that state
# reads: an input of the method, under the slot's name. A value that the state
# assigns is not carried so: a name in a header is an input, and nobody assigns
# it. An input of the extension's own is not carried so either: it is given
# where the state is held, and an example under a slot's name is refused when
# the method is built (`_check_added`, `_not_carried`).
function _check_slots(s, name::Symbol, state::_KernelState, record::NamedTuple, actual::AbstractDict)
    reader = s.reader::_KernelReader
    # An update among the inputs is no value, and the record has no slot for it (`_kernel_instance!`).
    inputs = filter!(!_names_update, _julia_names(state.inputs))
    for n in Symbol[inputs; _julia_names(state.fields)]
        haskey(actual, n) && continue
        slot = getfield(record, n)::Symbol
        what = if haskey(reader.theirs, slot)
            "belongs to `$(reader.theirs[slot])`"
        elseif isdefined(s.groups, slot)
            "is a value of the method"
        elseif isdefined(s.constants, slot) || isdefined(s.bindings, slot)
            "is bound when the method is built"
        elseif slot in _own_fields(reader.owner) || (n in inputs && slot in _own_inputs(reader.owner))
            continue
        elseif slot in s.source.entries
            # A field of a prototype that no text of a state names, a setting for one.
            "is an input of the method"
        elseif _declared(s.source, slot)
            "is a value of the method"
        else
            continue
        end
        throw(ArgumentError("$(_reader_said(reader)) would hold a value of `$name` as `$slot`, which $what; " *
            "give the state it holds another name than `$name`"))
    end
end

# A routine that a builder binds in place of the free routine `standard`, which
# the method's text calls as `name`: a layer without a state. A free routine
# has no spelling that says it is bound so, and where it is not, `next` in its
# text is a name as any other. The macro therefore reads a text that calls
# `next` both ways (`_kernel_readings`), and the layer takes the reading in
# which `next` is the routine it replaces.
function _bound_layer(name::Symbol, routine::_KernelRoutine, standard::_KernelRoutine)
    other = routine.layered
    other isa _NoReading && other.layer && throw(ArgumentError("`$(routine.name)` is bound in place of `$name`, " *
        "where `next` is the routine it replaces, and its text is refused when it is read so: $(other.message)"))
    mine = other isa _KernelRoutine ? other : routine
    _KernelLayer(mine, _KernelReplaced(standard), _KernelReader(mine, Dict{Symbol,Symbol}(), name))
end

function _held_reads(s, reader::_KernelReader, n::Symbol)
    owner = reader.owner
    # The scope of a held state has that state's own updates, and the states it
    # holds, under their names.
    owner isa _KernelState && (isdefined(s.methods, n) || haskey(s.members, n)) && return
    what = if haskey(reader.theirs, n)
        "belongs to `$(reader.theirs[n])`"
    elseif n in s.source.entries
        "is an input of the method"
    elseif isdefined(s.methods, n)
        "is a routine of the method"
    elseif _declared(s.source, n) || haskey(s.records, n) || haskey(s.members, n) || isdefined(s.groups, n)
        "is a value of the method"
    elseif isdefined(s.constants, n) || isdefined(s.bindings, n)
        "is bound when the method is built"
    else
        # Not known here: the states that the method holds, and a value that only an
        # update of one assigns. The name is asked again when the method is built.
        return _note_named!(reader, n)
    end
    throw(ArgumentError("$(_reader_said(reader)) names `$n`, which it does not take: `$n` $what. $(_reader_takes(reader))"))
end

# What a state uses of one it holds: the `inputs` it gives, the `updates` it
# calls with their number of arguments, and the `values` it reads. A state
# bound in its place gives all of them.
function _check_held(@nospecialize(state), promise::NamedTuple, role::String)
    state isa _KernelState || throw(ArgumentError(
        "the $role is a `$(typeof(state))`; it is a state, as in `@kernel my_rule(fields...; inputs...) = begin ... end`"))
    said = "the $role `$(state.name)`"
    for n in promise.inputs
        n in state.inputs || throw(ArgumentError(
            "$said takes no input `$n`, which the state holding it gives; its header names $(state.inputs)"))
    end
    for (n, count) in pairs(promise.updates)
        isdefined(state.methods, n) || throw(ArgumentError(
            "$said has no update `$n`, which the state holding it calls; its updates are $(keys(state.methods))"))
        routine = getfield(state.methods, n)
        length(routine.positional) == count && isempty(routine.keywords) || throw(ArgumentError(
            "the update `$n` of $said takes $((routine.positional..., routine.keywords...)); " *
            "the state holding it calls it with $count argument$(count == 1 ? "" : "s")"))
    end
    for n in promise.values
        n in state.fields || n in state.inputs || throw(ArgumentError(
            "$said gives no value `$n`, which the state holding it reads; it gives $((state.inputs..., state.fields...))"))
    end
    state
end

# The values that a holder carries for a state it holds as `stem`: `da_mu` for
# the input `mu`. `start` gives an example of each by the held state's own
# names. Every input that the holder does not give needs one, or a default;
# `settings` are those with a default, which the holder may carry too.
function _held_slots(stem::Symbol, state::_KernelState, start::NamedTuple, given::Tuple)
    carried = filter(n -> n ∉ given, state.inputs)
    for n in keys(start)
        n in carried || throw(ArgumentError(
            "the start of `$(state.name)` names `$n`, which is no input of it that its holder carries; those are $carried"))
    end
    for n in carried
        haskey(start, n) || isdefined(state.defaults, n) || throw(ArgumentError(
            "the start of `$(state.name)` has no value for its input `$n`; give one for each of " *
            "$(filter(n -> !isdefined(state.defaults, n), carried)), as in `(; $n=...)`"))
    end
    slots(names) = NamedTuple{map(n -> Symbol(stem, :_, n), names)}(map(n -> start[n], names))
    (; settings=slots(filter(n -> isdefined(state.defaults, n), keys(start))),
        fields=slots(filter(n -> !isdefined(state.defaults, n), keys(start))))
end

# Every input in the header of an extension is an input of the method: one the
# method has, or one that the builder was given an example of for the extension.
function _check_header(s, reader::_KernelReader)
    state = reader.owner
    for name in _julia_names(state.inputs)
        name in s.source.entries && continue
        name in reader.offered && haskey(reader.theirs, name) && continue
        computed = isdefined(s.groups, name) ? _computed_slots(s, name) : Symbol[]
        # A group that stands for inputs alone is an input: a low-rank metric.
        isdefined(s.groups, name) && isempty(computed) && continue
        why = if !isempty(computed)
            ": it stands for values that the method computes, `$(first(computed))` among them"
        elseif haskey(reader.theirs, name)
            ": it belongs to `$(reader.theirs[name])`"
        elseif _declared(s.source, name) || haskey(s.records, name) || haskey(s.members, name) ||
                isdefined(s.bindings, name) || isdefined(s.constants, name) || isdefined(s.methods, name)
            ": the method computes or binds it"
        elseif isdefined(state.defaults, name)
            continue    # its default computes it, so it is the extension's own
        else
            ""
        end
        throw(ArgumentError(
            "the $(_extension_kind(state)) `$(state.name)` takes `$name` in its header, which is no input of this method$why. " *
            "A header names inputs of the method, which are $(_method_inputs(s)), fields that the method offers " *
            "for reading, which are $(Tuple(n for n in reader.offered if haskey(reader.theirs, n))), and inputs of " *
            "the extension's own, of which the builder's caller gives an example, as in `inputs=(; $name=...)`. Any other " *
            "value that the method computes reaches an extension as an argument: at a point, or of the routine it replaces"))
    end
end
# The names that belong to the states a method is built from, each with the
# state it belongs to: their fields and the inputs in their headers, and what a
# group stands for.
function _method_names(pieces::_KernelPieces, @nospecialize(groups::NamedTuple))
    theirs = Dict{Symbol,Symbol}()
    for state in pieces.states
        state isa _KernelState && _note_names!(theirs, state)
    end
    for name in fieldnames(typeof(groups))
        slots = Symbol[]
        _kernel_write!(slots, getfield(groups, name))
        foreach(slot -> get!(theirs, slot, name), slots)
        theirs[name] = name
    end
    theirs
end

# ---- What the builder's caller may add --------------------------------------
#
# The caller of a builder gives an example of every input that an extension
# adds (`inputs=`), and the header of an extension names such an input. So the
# caller's word is asked what a header is asked: the name is none that the
# method has. Otherwise a header would take through the caller a field that
# nobody offered, as `n_states`, and the caller's example would stand where the
# method keeps a value.
#
# Three places ask. Before the texts are read the source has the method's own
# inputs and the results that it was given examples of (`_add_inputs!`), and
# the pieces have the names of the method's states and of what is bound
# (`_check_added_names`). When the method is built it has every other name:
# what its instructions assign, the keywords under which a point passes its
# values, and the names under which a state that it holds keeps a value
# (`_check_added`).
#
# The same place asks the other way round: every input that the caller added
# is read by a text of an extension. A name that no header takes is most
# likely misspelt. One that a header takes and no text reads is an input on
# which nothing depends: no entry of the method would take it, while the
# method's prototypes asked for its value.
_not_added(name::Symbol, what) = "`inputs` gives an example of `$name`, which $what. An input that an extension " *
    "adds has a name that the method does not have, and `inputs` gives an extension no value of the method. Such a " *
    "value reaches an extension as an argument, at a point or of the routine it replaces, or as a field that the " *
    "method offers for reading"

# An example under the name of a slot of a state that an extension holds
# itself, as `gate_limit` for `gate = gated()` with `gated(limit)`. The same
# name is refused on every builder for a state of the method (`_check_added`),
# and here too: an input of the extension's own reaches a state that the
# extension holds where the extension gives it, which its text then reads.
function _not_carried(name::Symbol, holder::Symbol, state::_KernelState, member)
    record, held = member.record, member.state
    at = findfirst(n -> getfield(record, n) === name, keys(record))
    said = "`inputs` gives an example of `$name`, which is the name under which `$holder` would keep "
    whose = ": a state that the $(_extension_kind(state)) `$(state.name)` holds. "
    n = isnothing(at) ? nothing : keys(record)[at]
    n in _julia_names(held.inputs) || return said * (isnothing(n) ? "a value" : "its value `$n`") * whose *
        "What a state keeps for itself is no input, and no caller gives it"
    said * "its input `$n`" * whose * "An input of the extension's own is given where the state is held. Take it " *
        "in the header under a name of its own, as in `@kernel $(state.name)($n) = begin ... end`, and pass it " *
        "there, as in `$holder = $(held.name)(; $n)`"
end
# A state that a text read as an extension's holds, and an input of it that
# its holder does not give (`_kernel_instance!`). In a method's own text the
# value can be carried under the slot's name, which the source then declares.
# An extension has no such name: it gives the state what the state keeps.
# A state that is itself held (`_is_held`) has in its header what its holder gives it and what the method
# carries for it, and gives the state that it holds one of those names or a field of its own.
_held_lacks(s, name::String, state::_KernelState, n::Symbol) =
    "$name has no value for its input $n; pass it, or give it a default: $(_reader_said(s.reader)) gives a state " *
    "that it holds every value which the state keeps. " * (_is_held(s.reader) ?
    "That is a name of its own header or a field that its own text assigns, as in `$name = $(state.name)(; $n)`" :
    "That is a field which its own text assigns for a value " *
    "that the state's updates write, and an input in its header for one that the state only reads, as in " *
    "`acc = welford(count, centre, scatter; eye)`. $_CHANGING_INPUT")
# What a state only reads and what changes while the state is used has one place, whoever holds the state.
const _CHANGING_INPUT = "A value that the state only reads and that changes while the state is used is a field of the " *
    "holder's own. The `count` of `shifted_sums` is one: the holder's text sets it to 0 where it starts the sums and " *
    "adds one to it beside each `add!`"

# The inputs that the caller added, behind the method's own in the source.
function _add_inputs!(source, added::NamedTuple)
    for (name, example) in pairs(added)
        what = name in source.entries ? "is an input of this method already" :
            _declared(source, name) || (!isnothing(source.layouts) && haskey(source.layouts.values, name)) ?
                "is a value that this method computes" : nothing
        isnothing(what) || throw(ArgumentError(_not_added(name, what)))
        push!(source.entries, _source_slot(source, name))
        _record_layout!(source, name, example)
    end
    source
end

# The quantities that the instructions of a built body assign: `_assigned!`, in
# kernel_extension_bodies.jl, which is included after the instructions' types.

# The point that passes a value under the keyword `name`, if one does.
function _passing_point(s, name::Symbol)
    for i in 1:nfields(s.methods)
        p = getfield(s.methods, i)
        p isa _KernelPoint && name in p.passed && return p.name
    end
    nothing
end

# Before a text is read: no input that the caller added has the name of a state
# of the method, of a group or of what is bound. These need no text, and asked
# here they are refused in their own words whatever the type of the example. A
# text of the method that came first would meet the example's layout under its
# own name.
function _check_added_names(pieces::_KernelPieces, @nospecialize(bindings::NamedTuple),
        @nospecialize(constants::NamedTuple), @nospecialize(groups::NamedTuple))
    isempty(pieces.added) && return
    theirs = _method_names(pieces, groups)
    for name in pieces.added
        what = haskey(theirs, name) ? "belongs to `$(theirs[name])` of this method" :
            isdefined(bindings, name) || isdefined(constants, name) ? "is bound when the method is built" : continue
        throw(ArgumentError(_not_added(name, what)))
    end
end

# When the bodies are built: no input that the caller added is a name that the
# method came to have, and a text of an extension reads each (`readers`).
#
# A state that the method holds keeps a value for every input that its holder
# does not give it, under the name of its slot (`da_gamma`). Where the
# method's prototype does not carry that slot, the state's default gives the
# value, unless the source has the name already; an example under it would
# stand in for the default, and the chain's step-size rule would run on the
# caller's number. So such a name is refused on every builder, as it is where
# the prototype carries the slot.
function _check_added(s, pieces::_KernelPieces, bodies, readers=nothing)
    isempty(pieces.added) && return
    theirs = _method_names(pieces, s.groups)
    assigned = Set{Symbol}()
    foreach(body -> _assigned!(assigned, body), bodies)
    for name in pieces.added
        point, holder = _passing_point(s, name), _slot_holder(s, name)
        what = if haskey(theirs, name)
            "belongs to `$(theirs[name])` of this method"
        elseif isdefined(s.bindings, name) || isdefined(s.constants, name) || isdefined(s.methods, name)
            "is bound when the method is built"
        elseif name in assigned || !isnothing(_quantity(s.source, name).kernel)
            "is a value that this method computes"
        elseif !isnothing(point)
            "is a keyword under which the point `$point` passes a value of the method"
        elseif !isnothing(holder)
            # The state is one that an extension holds itself: the words are that case's.
            keeper = findfirst(state -> holder in _julia_names(_own_fields(state)), pieces.extensions)
            isnothing(keeper) || throw(ArgumentError(_not_carried(name, holder, pieces.extensions[keeper], s.members[holder])))
            "is a name under which `$holder`, a state that this method holds, keeps a value"
        else
            continue
        end
        throw(ArgumentError(_not_added(name, what)))
    end
    isnothing(readers) && return
    for name in pieces.added
        takers = [state for state in pieces.extensions if name in _julia_names(state.inputs)]
        if isempty(takers)
            headers = unique!(Symbol[n for state in pieces.extensions for n in _julia_names(state.inputs)])
            throw(ArgumentError("`inputs` gives an example of `$name`, which no extension of this method takes. " *
                (isempty(pieces.extensions) ? "The method has no extension" :
                    isempty(headers) ? "No header of its extensions names an input" :
                    "The headers of its extensions name $(Tuple(headers))") *
                ". An input that an extension adds is one that its header names, as in " *
                "`@kernel watch($name) = begin ... end`, so a misspelt name comes to be refused here"))
        end
        any(state -> name in readers[state].read, takers) && continue
        state = first(takers)
        throw(ArgumentError("`inputs` gives an example of `$name`, which the $(_extension_kind(state)) " *
            "`$(state.name)` takes in its header and no text of it reads in this method. Nothing would depend on " *
            "such an input, and no entry of the method would take it: read it in a routine that the method " *
            "calls, or take it out of the header and of `inputs`"))
    end
end

# The quantities that a built body assigns in the statements of an
# `only_saves_work`: `_guarded!`, in kernel_extension_bodies.jl, which is
# included after the instructions' types.

# A call of `next` with a changed value in the place of the routine's last
# argument, for the words of a refusal: `next(u, v, 2 .* rho)`.
function _next_example(routine::_KernelRoutine)
    names = String[String(n) for n in _julia_names(routine.positional)]
    isempty(names) && return "next(...)"
    names[end] = "2 .* " * names[end]
    "next(" * join(names, ", ") * ")"
end

# When the bodies are built: no extension assigns a field of its own in the
# statements of an `only_saves_work`. Compiled Julia tests the guard and
# can skip them. Emitted JAX runs them always. See `check_only_saves_work`
# for the other targets.
# NUTS tests a turn of two single states once and, under its guard, three
# times for longer runs (`join`, nuts.jl), so a layer that counts the calls of
# the test it replaces would count more on the targets that do not test the
# guard. A method whose result differs between targets is not built.
#
# What the method itself assigns there is the claim of the guard's author,
# which `check_only_saves_work` tests. A field of an extension is a value that
# a caller reads, and nobody claimed that of it. The build cannot tell a count
# from a value that is written again with the same number, so every field is
# refused: a count belongs at a point, and a value that a routine needs
# between its own operations takes no name. The scratch of an extension's own
# expressions has no name that a caller reads, and is no field.
function _check_guarded(s, pieces::_KernelPieces, bodies)
    isempty(pieces.extensions) && return
    guarded = Set{Symbol}()
    foreach(body -> _guarded!(guarded, body), bodies)
    isempty(guarded) && return
    for state in pieces.extensions
        own = filter!(name -> first(String(name)) != '#', _extension_own(s, state))
        # A field of the extension's named tuple is written there as the named tuple is.
        written = sort!(Symbol[n for n in (_part_in(s.source, slot, own) for slot in guarded) if !isnothing(n)])
        isempty(written) && continue
        name = first(written)
        said = "the $(_extension_kind(state)) `$(state.name)` assigns its field `$name` " *
            (_is_layer(state) ? "in a routine that it replaces ($(_replaced_names(state)))" : "at a point") *
            ", in statements that this method runs under `only_saves_work`. A target that does not test that guard " *
            "runs them always, so `$name` would differ between targets, and a method whose result differs between " *
            "targets is not built. "
        points = isempty(pieces.points) ? "" : " (the points of this method are $(pieces.points))"
        _is_layer(state) || throw(ArgumentError(said * "A field is assigned at a point that stands under no guard$points"))
        routine = getfield(getfield(state, :methods), first(_replaced(state)))
        throw(ArgumentError(said * "Keep a count at a point, which stands under no guard$points, and read it in the " *
            "routine. A value that the routine changes or needs between its own operations takes no name: write it " *
            "into the expression that uses it, also in the call of `next`, as in `$(_next_example(routine))`"))
    end
end

# The examples for a method that carries its state from call to call. The list
# from which a Python driver builds a chain's state writes a `UInt64` as the
# chain's key (`_whmc_spec_value`), so an input with such an example would be a
# number in Julia and the chain's key in Python. It is refused here, by its
# name. A chain that draws from a stream keeps its keys as `Int64`, and the
# list knows those by their names (`_WHMC_STREAM_KEYS`) and not by their
# type: an `Int64` example stays a number there, also under one of those
# names that the method does not have (`warmuphmc_state_spec`).
function _chain_examples(::Type{T}, inputs) where {T}
    added = _examples(T, inputs)
    for (name, example) in pairs(added)
        example isa UInt64 && throw(ArgumentError(
            "`inputs` gives `$name` the example `$(repr(example))`, a `UInt64`. The list that a Python driver builds " *
            "a chain from writes every `UInt64` as a key of the chain, and would put the chain's key " *
            "where this input stands. Give a whole number as an `Int`, as in `inputs=(; $name=$(Int(example % Int64)))`"))
    end
    added
end

# The settings of a method that takes a prototype: what the caller gave the
# builder of the prototype by keyword and the prototype keeps under that name,
# where no state of the method has the name. They are read from the arguments
# of that builder, so that an argument it gains is sorted without a second
# list. A state has the names that its text assigns and the inputs in its
# header, and the phase point is a group: so `position`, `inverse_mass`,
# `control` and the keys, which the chain moves, are no settings, and
# `n_draws` and `max_windows` are. This rests on the chain's texts: a value
# that only a bound kernel wrote between rounds, under a name that no text of
# a state has, would not be seen here.
#
# A setting is a keyword of the prototype's builder, which is public. So a
# header names a setting as it is, without a word from the caller, and reads
# the value that the chain uses: where a driver writes a setting into a
# chain's state at its start, as a Python fit writes the fixed-metric chain's
# `warmup` and `n_draws`, that is the value.
function _chain_settings(builder, prototype::NamedTuple, pieces::_KernelPieces, @nospecialize(groups::NamedTuple))
    theirs = _method_names(pieces, groups)
    # `Base.kwarg_decl` is not public. Should a version of Julia give it another meaning, the settings would
    # come out empty and every header that names one would be refused in other words: say it here.
    arguments = unique!(Symbol[name for m in methods(builder) for name in Base.kwarg_decl(m)])
    isempty(arguments) && error("`Base.kwarg_decl` names no keyword of `$builder` on Julia $VERSION: the settings " *
        "of a method that takes a prototype are read from the keywords of the prototype's builder")
    Tuple(name for name in arguments if haskey(prototype, name) && !haskey(theirs, name))
end
# The inputs in which such a method keeps its state: every field of the
# prototype but its settings.
_kept_fields(prototype::NamedTuple, settings) = Tuple(name for name in keys(prototype) if name ∉ settings)

# What a header may not name on a method that keeps its state among its inputs.
function _check_kept(pieces::_KernelPieces, kept, @nospecialize(groups::NamedTuple), settings=())
    isempty(kept) && return
    for state in pieces.extensions, name in _julia_names(state.inputs)
        name in pieces.offered && continue
        what = if name in kept
            "which is state that this method keeps between its calls"
        elseif isdefined(groups, name)
            slots = Symbol[]
            _kernel_write!(slots, getfield(groups, name))
            sort!(filter!(in(kept), slots))
            isempty(slots) && continue
            "which stands for state that this method keeps between its calls, `$(first(slots))` among it"
        else
            continue
        end
        throw(ArgumentError(
            "the $(_extension_kind(state)) `$(state.name)` takes `$name` in its header, $what. Nobody promised the " *
            "names of that state: a header names of it what the method offers for reading, which is $(pieces.offered)" *
            (isempty(settings) ? "" : ", and the settings of its prototype, which are $(Tuple(settings))")))
    end
end

# The quantities that a group of the method stands for and that are no input of it.
function _computed_slots(s, name::Symbol)
    slots = Symbol[]
    _kernel_write!(slots, getfield(s.groups, name))
    sort!(filter!(n -> n ∉ s.source.entries, slots))
end

# No name that the text of an extension assigns may be one the method has by
# then: a field or an input of a state before it, a quantity of the source the
# method is built on, or a phase point (`phases` of `kernel_method`). A phase
# point is a record under its name and no quantity, and it need not stand in the
# header of a state. The names of the records that a state's text makes are
# fields and inputs of that state.
function _check_assigned(s, reader::_KernelReader, @nospecialize(states::Tuple), i::Int)
    state = reader.owner
    for name in _julia_names(state.fields)
        # `(; energy) = z` assigns `energy` too, and in that form a name cannot be changed alone.
        own = "an extension may assign only its own fields, so give this one another name. Where `(; $name) = record` " *
            "takes it out of a record, write `own_$name = record.$name`"
        for j in 1:i-1
            other = getfield(states, j)
            other isa _KernelState || continue
            name in _julia_names(other.fields) || name in _julia_names(other.inputs) || continue
            throw(ArgumentError("the $(_extension_kind(state)) `$(state.name)` assigns `$name`, which belongs to `$(other.name)`; $own"))
        end
        # A value of a state that the method holds, which no text of a state names.
        holder = _slot_holder(s, name)
        isnothing(holder) || throw(ArgumentError("the $(_extension_kind(state)) `$(state.name)` assigns `$name`, " *
            "under which `$holder`, a state that the method holds, keeps a value; $own"))
        what = if _declared(s.source, name) || isdefined(s.bindings, name) || isdefined(s.constants, name) ||
                isdefined(s.groups, name)
            "a quantity of the method"
        elseif haskey(s.records, name)
            "a phase point of the method"
        else
            continue
        end
        throw(ArgumentError("the $(_extension_kind(state)) `$(state.name)` assigns `$name`, which is $what; $own"))
    end
end

# Before the equations of the state `i` are set up: the scope they are built
# in. An extension is checked here, and reads only what it takes.
function _extension_scope(s, readers::IdDict, @nospecialize(states::Tuple), i::Int)
    reader = get(readers, getfield(states, i), nothing)
    isnothing(reader) && return s
    _check_header(s, reader)
    _check_assigned(s, reader, states, i)
    _kernel_reading(s, reader)
end
_extension_scope(s, ::Nothing, @nospecialize(states::Tuple), i::Int) = s

# The quantities that are an extension's own: the fields its text assigns, and
# the arrays and states that those hold. A name in its header is none of them:
# it is an input, which the extension reads and never assigns, also not through
# a state that it holds and whose input the header carries (`_check_slots`).
# Nor is what such a name stands for. An equation `mine = pair`, where `pair` is
# a name of the header that holds a record of the method, gives the field `mine`
# that same record and no copy (`_kernel_declare!`), and so does a name for
# `mine` and for a part of the record. The record's values stay the method's:
# the extension reads through `mine` and writes nothing through it. A copy,
# `mine = copy(pair)`, has values of its own.
function _extension_own(s, state::_KernelState)
    own = Set{Symbol}()
    for name in _julia_names(state.fields)
        push!(own, name)
        if haskey(s.members, name)
            union!(own, _member_own(s.members[name]))
        elseif haskey(s.records, name)
            _kernel_write!(own, s.records[name])
        end
    end
    for name in _julia_names(state.inputs)
        delete!(own, name)
        setdiff!(own, _header_values(s, name))
    end
    own
end
# Of the finished method, the quantities that hold what the texts of the
# builder's caller keep: the values of each extension, and those of a state
# held in place of one of the method's (`_held_binding`).
function _extension_fields!(ctx, s, pieces)
    own = Set{Symbol}()
    isnothing(pieces) || foreach(state -> union!(own, _extension_own(s, state)), pieces.extensions)
    _read_states!(own, s.members)
    ctx.build.extension_fields = Symbol[q.name for q in ctx.quantities if q.name in own]
    nothing
end
# The values of the states among `members` that are read with a reader, and of
# those inside them: a text of the caller's holds such a state, or it stands in
# place of another one.
function _read_states!(own, members)
    for member in values(members)
        scope = member.scope
        if scope.reader isa _KernelReader
            union!(own, member.own)
            for name in _julia_names(member.state.fields)
                haskey(scope.records, name) && _kernel_write!(own, scope.records[name])
            end
        end
        _read_states!(own, scope.members)
    end
end
# Those that a chain carries, though nothing in its method may read them
# (`warmuphmc_carried`): each that is a number or an array of numbers by the
# examples of the method's quantities. The list from which a driver builds a
# chain's state has no other value, and a `UInt64` is the chain's key there
# (`_whmc_spec_value`).
_extension_fields(ctx, prototypes::NamedTuple) =
    Symbol[n for n in ctx.build.extension_fields if _carries_field(getfield(prototypes, n))]
_carries_field(@nospecialize(x)) = x isa Union{Real,AbstractArray{<:Real}} && !(x isa UInt64)
# What a name in a header stands for in the method: its quantity, or the values
# of the record that it holds (`_kernel_named`, which asks no reader).
function _header_values(s, name::Symbol)
    held = Set{Symbol}()
    _kernel_write!(held, _kernel_named(s, name))
    held
end
# The name in the header of `state` that stands for the value `slot`, or `nothing`.
function _header_name(s, state::_KernelState, slot::Symbol)
    for name in _julia_names(state.inputs)
        isnothing(_part_in(s.source, slot, _header_values(s, name))) || return name
    end
    nothing
end

# The state that the extension `state` holds and gave `name` to keep a value
# in, where `name` is no slot of that state: a name of the extension's text.
function _given_to(s, state::_KernelState, name::Symbol)
    for held in _julia_names(state.fields)
        haskey(s.members, held) || continue
        member = s.members[held]
        isnothing(_part_in(s.source, name, _member_own(member))) || continue
        for i in 1:nfields(member.record)
            given = getfield(member.record, i)
            given isa Symbol && _is_part_of(s.source, name, given) && return held
        end
    end
    nothing
end

# At a point an extension must not assign what the method computes with. Its
# text cannot name such a quantity (`_check_assigned`), so what is left is a
# write through a value that the point passes, or through one of its inputs.
# A third case is no reach for the method and gets its own words: a name that
# the extension gave a state it holds and that its own text never assigns. It
# is no field of the extension then, and has no start and no shape.
#
# `writes` are the quantities that the extension writes at this point (`_asked_twice`).
function _check_listener(s, p::_KernelPoint, l::_KernelListener, writes::Set{Symbol})
    state = l.reader.owner
    foreign = _foreign(s.source, writes, _extension_own(s, state))
    isempty(foreign) && return
    name = first(foreign)
    held = _given_to(s, state, name)
    # A value of a record that a name of the header holds, written through that name or through a second
    # name for it (`_extension_own`).
    through = _header_name(s, state, name)
    hint = name in _julia_names(state.inputs) ?
        "`$name` is an input in its header: an extension reads that and never assigns it, also not through a state that it holds. " *
            "A state that it holds keeps its values in fields that the extension's own text assigns: give it those, " *
            "as in `acc = welford(count, centre, scatter; eye)`" :
        !isnothing(through) ?
        "`$name` is a value of `$through`, a name in its header: an extension reads that and never assigns it, also not " *
            "through another name for it" * (_holds_record(_kernel_named(s, through)) ?
                ", as `mine = $through` gives one. A copy, `mine = copy($through)`, has values of the extension's own" : "") :
        !isnothing(held) ?
        "`$name` is what `$held`, a state that `$(state.name)` holds, was given to keep a value in, and no text of " *
            "`$(state.name)` assigns it. A field of an extension is a name that its own text assigns, and that " *
            "assignment is its start and its shape: write `$name = ...` at a point before the first update of `$held`" : ""
    throw(ArgumentError(
        "at the point `$(p.name)` the $(_extension_kind(state)) `$(state.name)` writes `$name`, which is not its own; " *
        "at a point an extension reads what the point passes and assigns only its own fields $(state.fields). " *
        "What the method computes changes through a routine that it opens, which a layer replaces." *
        (isempty(hint) ? "" : " " * hint)))
end

Base.@nospecializeinfer function _kernel_invoke(s, p::_KernelPoint, @nospecialize(args), @nospecialize(kws))
    union!(p.passed, _julia_names(fieldnames(typeof(kws))))
    parts = MethodInstruction[]
    for listener in p.listeners
        actuals = _listener_arguments(p, listener, args, kws)
        scope = _kernel_reading(s, listener.reader)
        build() = _kernel_invoke(scope, listener.routine, actuals...)
        given = listener.routine isa _GivenMethod
        push!(parts, isnothing(listener.reader) && !given ? build() : _asked_twice(
            writes -> given ? _check_holders_listener(scope, p, listener, writes.slots) :
                _check_listener(scope, p, listener, writes.slots),
            build, writes -> _kernel_writes!(writes, scope, listener.routine, actuals...)))
    end
    length(parts) == 1 ? only(parts) : Sequence(parts...)
end
Base.@nospecializeinfer function _kernel_writes!(writes, s, p::_KernelPoint, @nospecialize(args), @nospecialize(kws))
    writes isa _Changes && (writes.any = true)      # also where nothing listens in this build
    for listener in p.listeners
        _kernel_writes!(writes, _kernel_reading(s, listener.reader), listener.routine,
            _listener_arguments(p, listener, args, kws)...)
    end
end

# ---- Layers ----------------------------------------------------------------

# A layer is inlined as its routine is, in the scope its text reads in. While
# that happens the layer is on the list of what is being inlined, which is
# where `next` finds it.
Base.@nospecializeinfer function _layer_active(@nospecialize(body), s, layer::_KernelLayer)
    push!(s.active, layer)
    try
        body()
    finally
        pop!(s.active)
    end
end
Base.@nospecializeinfer _kernel_expand(s, layer::_KernelLayer, @nospecialize(args), @nospecialize(kws)) =
    _asked_twice(writes -> _check_layer(s, layer, writes.slots, args, kws),
        () -> _layer_active(() -> _kernel_expand(_kernel_reading(s, layer.reader), layer.routine, args, kws), s, layer),
        writes -> _kernel_writes!(writes, s, layer, args, kws))
# What a routine writes that replaces another: its own fields, and of the
# method what the routine it replaces writes when it is called with the same
# arguments. For a test of a turn that is nothing. Its own fields are refused
# too where the method calls the routine under `only_saves_work`, which is
# known when the bodies are built (`_check_guarded`). `writes` are the
# quantities that the layer writes (`_asked_twice`). Where the build does not
# know yet what the routine below writes, as with a draw from a value of unknown
# fields, the equations are asked for the fields before the layer is refused.
Base.@nospecializeinfer function _check_layer(s, layer::_KernelLayer, writes::Set{Symbol}, @nospecialize(args),
        @nospecialize(kws))
    reader, below = layer.reader, _no_writes()
    _kernel_writes!(below, s, layer.next, args, kws)
    own = reader.owner isa _KernelState ? _extension_own(s, reader.owner) : Set{Symbol}()
    foreign = _foreign(s.source, writes, union!(own, below.slots))
    if !isempty(foreign) && count(slot -> _ask_fields!(s.source, slot), below.open) > 0
        below = _no_writes()
        _kernel_writes!(below, s, layer.next, args, kws)
        foreign = _foreign(s.source, writes, union!(own, below.slots))
    end
    isempty(foreign) || throw(ArgumentError(
        "$(_reader_said(reader)) writes `$(first(foreign))` in `$(layer.routine.name)`, which is not its own and which " *
        "the routine it replaces does not write. A routine that replaces another writes its own fields and, of its " *
        "arguments, what the routine it replaces writes. Hand a changed value to `next` as an expression in its " *
        "call, as in `$(_next_example(layer.routine))`"))
end
Base.@nospecializeinfer _kernel_invoke(s, layer::_KernelLayer, @nospecialize(args), @nospecialize(kws)) =
    first(_kernel_expand(s, layer, args, kws))
# What the extensions of the method that is being built write as their own: the fields of each state that
# brings a layer or a listener. A method without `!` writes no field of its state
# (`_check_changes_nothing`, kernel_methods.jl). A layer in place of a routine that it calls, and a listener
# at a point that it opens, write there what `_check_layer` and `_check_listener` let them write, and that
# is no change of the method's state. A layer stands in the routine table, or among `bindings` where a
# builder bound a free routine in place of one; a free routine has no fields.
function _extensions_own(s)
    own = Set{Symbol}()
    theirs(reader) = !isnothing(reader) && reader.owner isa _KernelState && union!(own, _extension_own(s, reader.owner))
    for table in (s.methods, s.bindings), i in 1:nfields(table)
        entry = getfield(table, i)
        entry isa _KernelPoint && foreach(listener -> theirs(listener.reader), entry.listeners)
        while entry isa _KernelLayer
            theirs(entry.reader)
            entry = entry.next
        end
    end
    own
end
Base.@nospecializeinfer _kernel_writes!(writes, s, layer::_KernelLayer, @nospecialize(args), @nospecialize(kws)) =
    _layer_writes!(writes, s, layer, args, kws)
Base.@nospecializeinfer function _layer_writes!(writes, s, layer::_KernelLayer, @nospecialize(args), @nospecialize(kws))
    _layer_active(() -> _kernel_writes!(writes, _kernel_reading(s, layer.reader), layer.routine, args, kws), s, layer)
    writes
end
_kernel_routine(layer::_KernelLayer) = layer.routine
# Asks each layer that a call reaches whether it may write what it writes, and collects nothing. For a call that is
# refused in any case (`_check_changes_nothing`).
struct _AsksLayers end
Base.push!(asks::_AsksLayers, ::Symbol) = asks
Base.@nospecializeinfer function _kernel_writes!(asks::_AsksLayers, s, layer::_KernelLayer, @nospecialize(args), @nospecialize(kws))
    _check_layer(s, layer, _layer_writes!(_no_writes(), s, layer, args, kws).slots, args, kws)
    _layer_writes!(asks, s, layer, args, kws)
end

# The layers that a call reaches, each with what the routine under it writes. A layer can leave that out. What else the call
# writes is not collected. A routine that is bound in place of a free one is no such layer: the syntax pass reads no free
# routine's text, so it does not hold a name for what one writes.
struct _UnderLayers
    found::Vector{Pair{_KernelLayer,Set{Symbol}}}
end
_UnderLayers() = _UnderLayers(Pair{_KernelLayer,Set{Symbol}}[])
Base.push!(under::_UnderLayers, ::Symbol) = under
Base.@nospecializeinfer function _kernel_writes!(under::_UnderLayers, s, layer::_KernelLayer, @nospecialize(args), @nospecialize(kws))
    if layer.reader.owner isa _KernelState
        writes = _no_writes()
        _kernel_writes!(writes, _without_layers(s), _under_layers(layer), args, kws)
        push!(under.found, layer => union!(writes.slots, writes.open))
    end
    _layer_writes!(under, s, layer, args, kws)
end
# The method's own routine under a layer. There can be several in one place, and one of them can leave out `next`.
Base.@nospecializeinfer function _under_layers(@nospecialize(entry))
    while entry isa _KernelLayer
        entry = entry.next
    end
    entry
end
# The scope `s` with the method's own routines in place of the layers. A routine that a layer replaces can call another one
# that is replaced too, and what the method's text writes there is what the layer can leave out.
function _without_layers(s)
    table = s.methods
    any(i -> getfield(table, i) isa _KernelLayer, 1:nfields(table)) || return s
    own = NamedTuple{fieldnames(typeof(table))}(Tuple(Any[_under_layers(getfield(table, i)) for i in 1:nfields(table)]))
    _KernelScope(s.source, s.bindings, s.constants, s.groups, own, s.arguments, s.handed, s.records, s.members, s.prologue,
        s.active, s.reader)
end
# The call has the value of `name` from before the step `step`, since that step gives the name another value, and `values`
# are what the name stands for and what holds it (`_note_beside!`). If a layer leaves the assignment out, Julia's call has
# the array or the named tuple that the name goes on to hold, and sees what is written into it. So the statement is refused
# where a layer stands in place of a routine that writes the name. A number is right with and without the assignment, and
# whether the name holds one is known with the layouts. In `w .= v .* step!()` (`:fill_anew`) it is the line that would write
# into the held copy, and `w` would keep what it had.
Base.@nospecializeinfer function _layer_left_out(s, under::_UnderLayers, @nospecialize(name), @nospecialize(values::Tuple),
        held::Symbol, step::String)
    value = getfield(values, 1)
    !isempty(under.found) && value isa Union{Symbol,_Part,Tuple,NamedTuple} && value !== :self || return nothing
    value isa Symbol && _constant_value(s, value) !== _not_built && return nothing
    slots, whole = _slots_of(s, value), _wholes(s.source)
    writes_name(writes) = any(slot -> any(in(writes), _slot_and_holders(whole, slot)), slots)
    # The innermost one is the likeliest to leave it out: a layer above it has called `next`.
    at = findlast(pair -> writes_name(last(pair)), under.found)
    isnothing(at) && return nothing
    layer = first(under.found[at])
    fills = held === :fill_anew
    words = (fills ? "a line writes into the array that `$name` has before the later step `$step` of the line, and " :
            "`$name` is read before the later step `$step` of the same statement, and ") *
        "$(_reader_said(layer.reader)) stands in place of `$(layer.routine.name)`, which gives `$name` another value there. " *
        "A layer can leave that out, and the " * (fills ?
            "line would write into a copy, where Julia's line writes into the array that `$name` still has; " :
            "call would have the value from before the step, where Julia's call has what `$name` holds after it; ") *
        (fills ? _say_fill_after(name) : held === :onto_anew ? _say_copy_after(name) :
            "write `copy($name)` there for the value from before the step, or write the step in a statement before this one")
    # Each value of a tuple is asked for itself.
    parts = value isa Tuple && all(x -> x isa Symbol, value) ? value : (value,)
    for i in 1:nfields(parts)
        part = getfield(parts, i)
        part isa Symbol || throw(ArgumentError(words))
        _layout_rule!(_BesideRule(words, ""), s.source, (), (part,))
    end
    nothing
end

# Under the layers the text is the method's again.
Base.@nospecializeinfer _kernel_expand(s, below::_KernelReplaced, @nospecialize(args), @nospecialize(kws)) =
    _kernel_expand(_kernel_reading(s, nothing), below.routine, args, kws)
Base.@nospecializeinfer _kernel_invoke(s, below::_KernelReplaced, @nospecialize(args), @nospecialize(kws)) =
    first(_kernel_expand(s, below, args, kws))
Base.@nospecializeinfer _kernel_writes!(writes, s, below::_KernelReplaced, @nospecialize(args), @nospecialize(kws)) =
    _kernel_writes!(writes, _kernel_reading(s, nothing), below.routine, args, kws)
_kernel_routine(below::_KernelReplaced) = below.routine
# A point is asked for its routine only where a text takes a value from the call: in an assignment, in an expression, or
# on the last line of a method without `!`, which returns the value of that line.
_kernel_routine(p::_KernelPoint) = throw(ArgumentError("`$(p.name)` is a point, where the method's text only tells what " *
    "listens there, and a call of it has no value. This text takes one from it. A method without `!` returns the value of " *
    "its last line: where the call of `$(p.name)` is that line, write `return` on a line after it"))

# What `next` calls where a layer is being built: the entry that the layer
# replaces whose routine is the one being inlined. The routine that is being
# inlined is the innermost one, so a routine that the layer's text calls is no
# such place, and neither is the routine under the layers. Anywhere else there
# is none, and `next` is looked up as any other name (`_kernel_callee`).
function _kernel_next(s)
    at = findlast(f -> f isa _KernelRoutine, s.active)
    isnothing(at) && return nothing
    routine = s.active[at]
    for f in Iterators.reverse(s.active)
        f isa _KernelLayer && f.routine === routine && return f.next
    end
    nothing
end
# A text that is written as a layer's routine and built where it replaces
# nothing, with no update named `next` in reach. A free routine comes here
# when the macro refused its text with `next` read as any other name.
function _no_next(s)
    at = findlast(f -> f isa _KernelRoutine, s.active)
    other = isnothing(at) ? nothing : s.active[at].layered
    "`next` calls the routine that a layer replaces, and " *
        (isnothing(at) ? "no routine is being built here" : "`$(s.active[at].name)` replaces none here") *
        "; define the routine as `state.routine(...) = ...` and give its state as a layer, or bind it in place of " *
        "a routine that a builder opens. Where nothing is replaced `next` is a name as any other" *
        (other isa _NoReading && !other.layer ? ", and the text is refused when it is read so: $(other.message)" :
            ", and no update of that name is defined here")
end

"""Build a method from pieces: as from the states alone, with every layer in
front of the routine it replaces and every listener at its point.
`stored_outside` names arrays of the method as for the states alone
(`stored_outside.jl`): their indexed writes are stored after the outermost
branch that holds them, when every text of the method and of its extensions
is built."""
kernel_method(ctx, pieces::_KernelPieces, entries::Tuple;
        bindings=(;), constants=(;), groups=(;), phases=(;), kept=(), settings=(), stored_outside=()) =
    _pieces_method(ctx, pieces, entries, bindings; constants, groups, phases, kept, settings, stored_outside)
# `bindings` holds the type of the user's function and stands before the `;`
# (`_standard_transition`). A builder that has the bindings of a target calls
# this, so that Julia compiles it once and not for each target.
Base.@nospecializeinfer function _pieces_method(ctx, pieces::_KernelPieces, entries::Tuple, @nospecialize(bindings);
        constants=(;), groups=(;), phases=(;), kept=(), settings=(), stored_outside=())
    # Before a text is read: what the builder's caller added is no name of a state or of what is bound.
    _check_added_names(pieces, bindings, constants, groups)
    _check_kept(pieces, kept, groups, settings)
    # What a builder bound in place of a part of the method learns what belongs to the method.
    _note_bound!(bindings, pieces.states)
    bodies, _ = _kernel_bodies(ctx, pieces.states, entries, bindings, constants, groups; phases, pieces, stored_outside)
    graph = method_graph(ctx, bodies...)
    NamedTuple{entries}(Tuple(MethodSpec[MethodSpec(graph,body) for body in bodies]))
end
kernel_method(ctx, pieces::_KernelPieces, name::Symbol; kwargs...) =
    only(kernel_method(ctx, pieces, (name,); kwargs...))
