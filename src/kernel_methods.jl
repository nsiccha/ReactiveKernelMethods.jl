# Stateful @kernel definitions belong to RKM. Numerical recipes, including
# those inside a state definition, go through ReactiveKernels' own @kernel.
struct _KernelRoutine{F,W}
    name::Symbol
    positional::Tuple
    keywords::Tuple
    locals::Tuple
    returns::Tuple
    build::F
    writes!::W
    defaults::NamedTuple      # arguments a caller can omit => their assignment
    unpacked::Tuple           # arguments whose fields the update can write
    read_first::Tuple         # arguments that only the first statement reads, as in `z.momentum = momentum`
    # For a free routine whose text calls `next`, the other reading of that text (`_kernel_readings`):
    # a `_KernelRoutine`, or the `_NoReading` with which the macro refused it. Otherwise `nothing`.
    layered::Any
    # For a method of a state whose name has no `!` (`_kr_owns`), the names that its text assigns, and
    # `nothing` for every other routine. They are the method's own, one set for each call: `locals` holds
    # them, as for a free routine, beside those that the lowering added. Its call changes nothing but
    # the streams that it draws from (`_check_changes_nothing`).
    own::Union{Nothing,Tuple}
    # Names with a read that an assignment may not have reached, including explicit locals in either kind of method
    # (`_kr_check_own`). The scheduler decides, and refuses in these words (`_unassigned_own`).
    open::Vector{Pair{Symbol,String}}
    # The names of its arguments that its text assigns, as in `x = 2x`: checked against a method without `!`
    # (`_check_own_argument`), and used so a literal `true` or `false` handed to a method with `!` starts as a
    # quantity of that call (`_kernel_expanded`).
    assigned::Tuple
    # For such a method, the names of its arguments into which its text writes, as in `x.a = 1` and `copy!(x, y)`
    # (`_check_given_argument`). Empty for every other routine.
    written::Tuple
    # The names that the lowering added to the text, each with the expression whose value it holds as the author
    # wrote it, or `nothing` where there is none to show (`_made_text`). No name of them stands in the text, so a
    # refusal says such a value by these words (`_said_local`). For an explicit local the original Symbol stands here.
    made::Tuple
    # What its values are made of, by its text (`_ReturnedValues`), or `nothing` for a routine that returns none.
    values::Any
    # What of its arguments and of its state its value can be or hold, as `v` for `same(v) = v` (`_returned_arguments`).
    gives::_Gives
    # The arguments that its text reads after a line that can give a name of the caller's another value: the assignment to
    # another name, or the call of an update (`_hold_renewed!`). One that it reads only after an assignment to a field, as
    # `s.a`, or a write into `s.a[1]`, stands there with the path of the field, `r => (:s, :a)`.
    read_late::Tuple
end
_KernelRoutine(name, positional, keywords, locals, returns, build, writes!, defaults, unpacked, read_first, layered, own, open,
        assigned, written) =
    _KernelRoutine(name, positional, keywords, locals, returns, build, writes!, defaults, unpacked, read_first, layered, own, open,
        assigned, written, (), nothing, _gives_all((:__self__, positional..., keywords...)), (positional..., keywords...))
_KernelRoutine(name, positional, keywords, locals, returns, build, writes!, defaults, unpacked, read_first, layered) =
    _KernelRoutine(name, positional, keywords, locals, returns, build, writes!, defaults, unpacked, read_first, layered, nothing,
        Pair{Symbol,String}[], (), ())
_KernelRoutine(name, positional, keywords, locals, returns, build, writes!, defaults, unpacked, read_first) =
    _KernelRoutine(name, positional, keywords, locals, returns, build, writes!, defaults, unpacked, read_first, nothing)
_routine_with(r::_KernelRoutine, other) = _KernelRoutine(r.name, r.positional, r.keywords, r.locals, r.returns,
    r.build, r.writes!, r.defaults, r.unpacked, r.read_first, other, r.own, r.open, r.assigned, r.written, r.made, r.values, r.gives,
    r.read_late)
# A routine's type holds the types of its two closures, so every routine is of a type of its own, and a method
# has a routine for every update. The builder reads a routine's fields wherever it inlines one, mostly of a
# value it has taken unspecialized, and Julia would compile `getproperty` once for each routine it meets.
# This is the one method for all of them (the rule at the head of bindings.jl). It answers what the method
# of Base answers.
Base.@nospecializeinfer Base.getproperty(@nospecialize(f::_KernelRoutine), name::Symbol) = getfield(f, name)

# A reading of a free routine's text that the macro refused, with the words of the refusal. `layer` says
# which: the reading in which `next` is the routine that this one replaces, or the one in which `next` is a
# name as any other.
struct _NoReading
    layer::Bool
    message::String
end
# A free routine whose text calls `next`, read both ways (`@kernel`). The routine is the reading in which
# `next` is a name as any other, and it keeps the other one for a builder that binds it in place of a routine
# (`_bound_layer`, kernel_extensions.jl). Where the macro refused one reading the routine is the other, and
# it keeps the words of the refusal for whoever asks for the reading that is not there.
_kernel_readings(plain::_KernelRoutine, layered::_KernelRoutine) = _routine_with(plain, layered)
_kernel_readings(plain::_KernelRoutine, layered::String) = _routine_with(plain, _NoReading(true, layered))
_kernel_readings(plain::String, layered::_KernelRoutine) = _routine_with(layered, _NoReading(false, plain))

struct _KernelState{F,M}
    inputs::Tuple
    equations::F
    methods::M
    defaults::NamedTuple
    unpacked::Tuple
    fields::Tuple             # the names its equations and methods assign, besides the inputs
    carried::Tuple            # the inputs that its methods assign
    name::Symbol              # the name it was defined under, for messages
    replaces::Tuple           # routine => state, for every `state.routine(...) = ...` in its text
    nexts::Tuple              # those of the routines it replaces whose text calls `next`
end

# Under this package's `@kernel` a definition with methods is a state, also
# when none of its methods changes it, and a definition without methods is a
# kernel of ReactiveKernels. A state is no kernel object:
# `compile_state_transition` builds one of its methods. Each place of this
# package that takes a kernel says so with this one sentence, and a
# `MethodError` of another package's function that is given a state carries it
# too (`_state_error_hint`).
_state_sentence(s::_KernelState) = "`$(s.name)` is a state of ReactiveKernelMethods because its `@kernel` definition " *
    "has methods, and a kernel object of ReactiveKernels is written with `ReactiveKernels.@kernel`. " *
    "`compile_state_transition($(s.name), :$(first(keys(getfield(s,:methods)))), inputs)` builds a method of the state"
_state_as_kernel(s::_KernelState, use::String) = throw(ArgumentError("$use: $(_state_sentence(s))"))
(s::_KernelState)(args...; kwargs...) = _state_as_kernel(s, "`$(s.name)(...)` calls a state as a function")
invoke_kernel(s::_KernelState, args...) = _state_as_kernel(s, "`invoke_kernel` takes a kernel that is bound")
# A function of another package has no method for a state. This package adds
# none to it: one more method of `ReactiveKernels.prepare` would be more than
# Julia follows at a call whose argument it does not know, in code that is
# compiled already. The error that Julia raises says what the state is.
function _state_error_hint(io, exc, argtypes, kwargs)
    exc.args isa Tuple || return
    for a in exc.args
        a isa _KernelState || continue
        print(io, "\n", _state_sentence(a))
        return
    end
end

# Several states that are one text, as one state: the inputs, the equations,
# the fields and the updates of all of them. They call each other's updates by
# name and share every field, as they do when they are compiled together, and
# the result is held and compiled like any state. An update that one of them
# takes as an input and another defines is that update. Its name is the call
# that made it, `_joined_state(counter, driver)`: no definition has it.
function _joined_state(states::_KernelState...)
    isempty(states) && throw(ArgumentError("no state to join"))
    methods = (;)
    for state in states
        added = getfield(state, :methods)
        both = intersect(_julia_names(fieldnames(typeof(methods))), _julia_names(fieldnames(typeof(added))))
        isempty(both) || throw(ArgumentError(
            "two of the joined states have an update `$(first(both))`; give one of the two another name"))
        methods = merge(methods, added)
    end
    inputs = Symbol[]
    for state in states, n in _julia_names(state.inputs)
        n in inputs || isdefined(methods, n) || push!(inputs, n)
    end
    defaults = (;)
    for state in states
        defaults = merge(defaults, state.defaults)
    end
    defaults = Base.structdiff(defaults, methods)
    unpacked, fields = Symbol[], Symbol[]
    for state in states
        union!(unpacked, _julia_names(state.unpacked))
        union!(fields, _julia_names(state.fields), _julia_names(state.carried))
    end
    equations = scope -> begin
        result = Sequence()
        for state in states
            result = getfield(state, :equations)(scope)
        end
        result
    end
    name = Symbol("_joined_state(", join((state.name for state in states), ", "), ")")
    # What one of them replaces of a method as a layer, the joined state replaces (kernel_extensions.jl).
    replaces, nexts = Pair{Symbol,Symbol}[], Symbol[]
    for state in states
        append!(replaces, state.replaces)
        append!(nexts, state.nexts)
    end
    _KernelState(Tuple(inputs), equations, methods, defaults, Tuple(unpacked), Tuple(setdiff(fields, inputs)),
        Tuple(intersect(inputs, fields)), name, Tuple(replaces), Tuple(nexts))
end

# A state that comes with what its text needs, as `nuts_tree` returns one. An
# author gives it in `bindings` and holds it under the name that it has there,
# as `nuts` in `tree = nuts(z; step_size, max_depth, key)`. A plain state is
# held with the functions and the constants of its holder. This one has its
# own, and its holder writes none of them. They belong to the state that is
# held, so two that a text holds do not mix (`_hold_state!`).
struct _ConfiguredState
    state::_KernelState       # the text
    maker::String             # the call that made it, for messages
    updates::NamedTuple       # the updates that a holder calls => their names in the text
    bindings::NamedTuple      # the functions that the text calls
    fixed::NamedTuple         # what the text takes as fixed when the method is built
    points::Tuple             # the points at which a holder may listen
    observed::Symbol          # the fixed name that says whether the holder listens at one of them
    phase::NamedTuple         # what the text's phase point is made of (`_held_phase!`)
    same::Tuple               # what the makers of two states that move one phase point were given alike, the target first.
                              # `phase` holds no function of a caller, so its type is the same for every target
    reads::NamedTuple         # what a holder reads with a dot => where the text has it, as `(:left, :position)`
    layouts::Vector{Any}      # `name => (where, rule)`: a value whose layout no equation gives has the one that the
                              # rule makes of that of another value of the text
    ranges::NamedTuple        # the range of integers in which an input has to be at entry
end

# A state inside another one (`da = dual_averaging(...)` in the state's
# equations). `record` names the slot or record behind each of its inputs and
# fields; `scope` resolves them while its equations and updates are built.
struct _KernelMember{S}
    scope::S
    state::_KernelState
    record::NamedTuple
    own::Vector{Symbol}     # the slots that no input given by name stands for
    held::Union{Nothing,_ConfiguredState}   # what the state came with, where a builder made it
end
# Quantities under one name, as `leaf = (; position = z.position, error)` in a
# state's equations. It is a way to read them, not a value of the state: a
# method returns the quantities, and no named tuple is made of them.
struct _NamedQuantities
    fields::NamedTuple
end
# An update of a member, called on it: `fit!(da, x)`.
struct _MemberMethod{S,F}
    scope::S
    routine::F
end
# An update that a holder gives to a state it holds, as in
# `path = walk(x; observe! = see!)`. It runs in the holder's scope, on the
# arguments the held state calls it with.
struct _GivenMethod{S,F}
    scope::S
    routine::F
end
# An update among a state's inputs that was given nothing and is `nothing` by
# default: a call of it does nothing. `held` says where it was left out: where
# another state holds the state, or where the state itself is compiled. A state
# that hands on what it was given itself hands this on as it is.
struct _NoUpdate
    name::Symbol
    held::Bool
end
# A name that ends in `!`, as a state's equations give it to a phase point or to
# another state, with what the module of the text has under it. The input that
# takes it says what it is: an update where that input's own name ends in `!`
# (`_given_update`), and a function or a quantity, as every other name, where it
# does not (`_given_value`), as in `z = point(oracle!, position)`.
struct _GivenName
    name::Symbol
    outer::Any
end
# Where a text stands: its module, and what the block around it binds, as `same` in `let same = k; @kernel ... end` or an
# argument of the function that holds the text. Such a name goes before one of the module, as in Julia. `held` has the
# value of each, `_unknown_layout` where the block has given it none yet.
struct _TextPlace
    author::Module
    held::Dict{Symbol,Any}
end
_TextPlace(author::Module) = _TextPlace(author, Dict{Symbol,Any}())
# The place of a text of a method. `_src_place` writes the call, with `_not_built` for a name that no block binds.
Base.@nospecializeinfer function _text_place(author::Module, @nospecialize(names::Tuple), @nospecialize(values::Tuple))
    place = _TextPlace(author)
    for i in 1:nfields(names)
        value = getfield(values, i)
        value === _not_built || (place.held[getfield(names, i)] = value)
    end
    place
end
# A state handed whole to a state that it holds: to an update of it, as in `absorb!(inner, __self__)`, or as
# an input where it is held, as in `inner = part(__self__)` (`_kernel_instance!`). `:self` stands for the
# state whose text is being built, and the text of a held state is built in the held state's own scope,
# where `:self` is the held state. So the holder crosses that line as the scope in which `__self__` was
# written (`_kernel_handed`). `whole.field` in the held state's text is then the holder's value of the name,
# as it is in a free update that was given the state whole, and a write through it is asked what the build
# knows in the holder's scope (`_kernel_field`, `_kernel_known_field`, `_kernel_whole`). It has fields and is
# no value by itself (`_kernel_slots`).
struct _KernelWhole
    scope::Any
end
Base.show(io::IO, ::_KernelWhole) = print(io, "a state that was handed whole")
# A state that another holds, as the argument of a call: the record that the text which names the state reads for it,
# and the state itself (`_kernel_handing`). The call binds the argument to the record, as it binds any record, and
# keeps the state beside it (`_kernel_formals`), so that the call of an update on the argument is that state's
# (`_kernel_member`). It lives from where the call is written to where its arguments are bound.
struct _HandedState
    record::NamedTuple
    member::_KernelMember
end

# What the text of an extension may name while it is built: its arguments, its
# own fields and the inputs in its header (kernel_extensions.jl). `theirs` are
# the fields and inputs of every other state, by the state they belong to.
# `held` says that the text is not an extension's but stands in place of a part
# of the method: the name of the state it is held in place of, or of the
# routine it is bound in place of (then `owner` is that routine). `offered` are
# the fields of the method that its author offers to the header of an extension.
# `named` are the names in the text that nothing of the method answered to when
# the text was read, each with the words of its refusal: the method may come to
# have a value of such a name before it is built (`_check_named`). A state that
# such a text holds shares the list of its holder. `read` are the inputs in the
# owner's header that a text of it named: an input that the builder's caller
# added and no text reads is refused (`_check_added`). `holder` is the reader
# of the text that holds the state, where that text is itself read with a
# reader: an extension's, or that of a state which is held (`_held_reader`). A
# state held in place of a state of the method has none. `keeps` are the slots
# in which a held state keeps values, noted where it is held: a state that it
# holds in turn may be given one of them to write (`_note_keeps!`). `lent` are
# the slots that the text gave a state it holds to write and that an update of
# that state writes, each with the name under which the text holds the state:
# no two states of one text write the same one (`_check_shared`).
struct _KernelReader
    owner::Union{_KernelState,_KernelRoutine}
    theirs::Dict{Symbol,Symbol}
    held::Union{Nothing,Symbol}
    offered::Tuple{Vararg{Symbol}}
    named::Vector{Any}
    read::Set{Symbol}
    holder::Union{Nothing,_KernelReader}
    keeps::Set{Symbol}
    lent::Dict{Symbol,Symbol}
end
_KernelReader(owner, theirs, held, offered, named, read, holder) =
    _KernelReader(owner, theirs, held, offered, named, read, holder, Set{Symbol}(), Dict{Symbol,Symbol}())
_KernelReader(owner, theirs, held, offered, named, read) = _KernelReader(owner, theirs, held, offered, named, read, nothing)
_KernelReader(owner, theirs, held, offered, named) = _KernelReader(owner, theirs, held, offered, named, Set{Symbol}())
_KernelReader(owner, theirs, held, offered) = _KernelReader(owner, theirs, held, offered, Any[])
_KernelReader(owner, theirs, held=nothing) = _KernelReader(owner, theirs, held, ())


# A value that is fixed when the method is built (kernel_static.jl): a field
# given in `constants`, or `nothing`. It stands where the name of a quantity
# would stand, as what a name means or as a field of a record. No quantity
# holds it, unless an equation reads it as a number. `literal` marks a `true` or
# `false` that the text hands to a call (`_kernel_noted`): it decides a branch
# under the name of the argument, and a field that takes it holds a value of the run.
struct _Built
    value::Any
    literal::Bool
    _Built(@nospecialize(value), literal::Bool=false) = new(value, literal)
end
# What the build does not know: a value of the run.
struct _NotBuilt end
const _not_built = _NotBuilt()
# Every update in whose text the syntax pass holds a value before a later step, as its text is read by the macro: the
# module of the text, the name of the update, the names held (`_hold!`), and those among them that hold a name where
# the text keeps a name (`_hold_name!`). The test of the order of evaluation asks that no text of the package has one
# of the latter, so that every such text is lowered to the statements it had before 0.1.97.
const _HELD_BESIDE = @NamedTuple{mod::Module,update::Symbol,held::Int,kept::Int}[]
# What a name stands for after ways of the run of which some gave it a value of the build (kernel_known.jl). `words` refuse
# a read of it.
struct _Unlike
    words::String
end
# What stood for a name before a line gave it a value of the build, or `nothing` where its table did not have it, the
# conditions and loops of the run that were open at that line, and the author's line where the name is one that the syntax
# pass gave (`_said_taker`).
struct _BoundName
    home::Any
    depth::Int
    line::String
end
_BoundName(@nospecialize(home), depth::Int) = _BoundName(home, depth, "")
# One change of a table: what stood there before it. `_KnownArm` is what an arm made of a name since its first `change`.
struct _KnownChange
    table::Dict{Symbol,Any}
    homes::Dict{Symbol,_BoundName}
    name::Symbol
    value::Any
    bound::Union{Nothing,_BoundName}
end
struct _KnownArm
    change::_KnownChange
    value::Any
    bound::Union{Nothing,_BoundName}
end
# What the build knows while it builds one update, from its call to its end. Nothing writes `values`: the
# build takes no knowledge of a quantity from an assignment, so it holds no value of one.
mutable struct _BuildFrame
    values::Dict{Symbol,Any}         # a quantity => the value the build knows it to have, with the sizes that gave it
    set::Set{Symbol}                 # the names that took a value of the run in this update
    homes::Dict{Symbol,_BoundName}   # a name of the update's own that holds a value of the build => what it was before
    floor::Int                       # the branches and loops of the run that were open where the update began
    own::Dict{Symbol,Symbol}         # a name that the update assigns and owns, and that is no argument => its quantity (`_kernel_owns`)
    early::Set{Symbol}               # the names in which the syntax pass holds what a call reads before a step (`_hold!`)
    told::Dict{Symbol,Bool}          # the arguments that hold what the caller has, and not what the call itself made => whether the call gave it, and not the default (`_told_name`)
    kept::Set{Symbol}                # those of `early` that hold a name where the text keeps a name (`_hold_name!`, `_kernel_keeps`)
    copies::Dict{Symbol,Symbol}      # the quantities of those among `kept` that hold a copy => what each is a copy of (`_check_held_copy`)
    written::Dict{Symbol,Any}        # a name that the lowering of a text with `===` made => what the author wrote there (`_with_texts`)
    made::Vector{Any}                # the names in which the syntax pass holds what an argument of a call made itself, with the scope's names (`_kernel_made!`)
    callers::Dict{Symbol,Symbol}     # an argument of an update => the caller's quantity that the call gave for it as one value, or that its default names (`_check_told_unknown`, `_check_handed_whole`, `_check_given_beside`)
    states::Dict{Symbol,_KernelMember}   # those of `kept` that hold a state => that state (`_kernel_holds`)
    ofcall::Dict{Symbol,Any}         # an argument whose value the call itself made => `nothing`, or the refusal that waits where nothing reads the name after (`_made_anew`)
    anew::Set{Symbol}                # the names that get a quantity of their own from each assignment, in a part of a loop over `zip` (`_kernel_zip`)
    before::Dict{Symbol,Any}         # a quantity that a line is giving its first value => what the name held, which the line still reads
    incoming::Set{Symbol}            # the fields of the state that this call read while they had a value of the build from another one
    call::String                     # the call as the text has it, for the words of a refusal
    arrays::Set{Symbol}              # the arguments of an update that are the caller's array itself (`_shares_array`)
    mine::Dict{Symbol,Bool}          # those that hold a copy of a named tuple or stream, since a line gives the name another value => whether a caller has the value (`_hold_given!`)
end
_BuildFrame(floor::Int=0) = _BuildFrame(Dict{Symbol,Any}(), Set{Symbol}(), Dict{Symbol,_BoundName}(), floor, Dict{Symbol,Symbol}(),
    Set{Symbol}(), Dict{Symbol,Bool}(), Set{Symbol}(), Dict{Symbol,Symbol}(), Dict{Symbol,Any}(), Any[], Dict{Symbol,Symbol}(),
    Dict{Symbol,_KernelMember}(), Dict{Symbol,Any}(), Set{Symbol}(), Dict{Symbol,Any}(), Set{Symbol}(), "", Set{Symbol}(), Dict{Symbol,Bool}())
# The calls that gave a field of the state a value of the run, and those that gave it one of the build.
struct _GivenBy
    run::Vector{_BuildFrame}
    build::Vector{_BuildFrame}
end
_GivenBy() = _GivenBy(_BuildFrame[], _BuildFrame[])
# A name that a text assigns, and the names that this text has: those of its states, or of the update.
struct _TextName
    name::Symbol
    beside::Tuple{Vararg{Symbol}}
end
# What the build of one method has decided so far.
mutable struct _BuildFacts
    frame::_BuildFrame               # of the update being built
    literals::Dict{Any,Symbol}       # a number fixed at build => the quantity that holds it for the run
    reading::Vector{Any}             # the comparisons of sizes made for the condition now being decided
    sizes::Vector{Any}               # the comparisons of sizes that decided a branch, each as it held (`_SizeTest`)
    size_comparisons::Symbol         # when to compare two sizes (`_static_compare`)
    depth::Int                       # the branches and loops of the run that are open
    rebound::Set{Symbol}             # the quantities of names that held `nothing` and then took a value
    renamed::Any                     # a quantity => the one that stands for it after copies were merged
    assigned::Set{Symbol}            # the names that the texts of the method's states assign (`_kernel_is_function`)
    extension_fields::Vector{Symbol} # the quantities that hold what the texts of the builder's caller keep (`_extension_fields!`)
    scratch::Dict{Symbol,Vector{Symbol}} # a name that the lowering of an equation made => its slots so far, the last one its own now (`_kernel_scratch!`)
    lengths::Vector{_BankLength}     # the banks declared by a name (`_check_bank_lengths`)
    held_states::Vector{Any}         # the states that a state of the method holds, each as its name there => the state as it is held (`_kernel_held`)
    texts::IdDict{Any,Any}           # the table of records of a held state's scope => the state, from before its equations are built (`_state_has`)
    constants::Dict{Symbol,Any}      # the names of `constants` that give one value => the value (`_known_name`)
    fixed::Dict{Symbol,Any}          # a name in a held state's record whose field an equation of that state fixed => the `_Built`
    kept::Dict{Symbol,Any}           # a name that a copy made for a field which the build knew => what the build knew (`_known_origin`)
    returned::Vector{Any}            # each copy that gives a field which the build knows its own value again (`_KnownAgain`)
    left_out::Vector{Pair{Symbol,Symbol}} # each field that a copy left out => the name that its source has for it (`_LeftOut`)
    given::Dict{Symbol,Int}          # a quantity to which a line of the method being built gave a value => the `depth` of that line, `_READ` where the method had read it before, or `_LEFT` (`_note_first_given!`)
    holders::Vector{Any}             # the record of a copy of a holder => the scope that stands for the copy (`_copied_holders`)
    states::Tuple                    # the states that the method is built from, for the words of a refusal (`_kernel_owner`)
    default::Any                     # the update whose argument's default is being built, with the updates open then (`_kernel_update`)
    called_later::Dict{Symbol,Any}   # an argument declared after the default that only calls it => where (`_kernel_hide_later!`)
    tuples::Set{Any}                 # the records that an update made with `(; ...)`, and the copies made of one: records of values (`_holds_state`)
    dropped::Dict{Any,Any}           # a record that a name of the update's own came to stand for => the name, the line and the fields it had before (`_own_anew`)
    unassigned::Dict{Symbol,String}  # the quantity of a method's own name that a read may find unassigned => the refusal of that read (`_unassigned_own`)
    said::Dict{Symbol,Union{Symbol,String}} # a quantity that the build named => the name that the text has for it, or the words for a value without one (`_said_name`)
    placed::Set{Symbol}              # the quantities that an equation of the states makes or reads, or a held state was given (`_note_places!`)
    shared::Set{Symbol}              # the quantities that the methods built so far have, for those that the same build adds (`_note_shared!`)
    second::Vector{Any}              # a second name that an equation gives a record: the table of records it is in => the name (`_member_own`)
    results::Dict{Symbol,Pair{Symbol,Symbol}} # a quantity that an update made for one result of `r = f(x)` => what the build calls `r`, and the result's name (`_listed`)
    own_banks::Vector{Any}           # the banks under names of a call's own, of each call (`_kernel_storage`)
    starts::Vector{Pair{String,Symbol}} # how the names begin that the build gave the quantities of one call of an update, as `#update_12_` => that update (`_said_update`)
    asked::Vector{Any}               # the questions that wait for the types of the method's names (`_ask!`)
    # Each name that an equation gives to quantities, their record, and their names in the text (`_check_only_read`).
    only_read::Vector{Any}
    name_lines::Vector{Any}          # the lines that bind a name, give a value a second name or write into one (`_NameLineFacts`)
    walks::Vector{Any}               # the walks through the lines of the finished methods, which wait for the types (`_refuse_missed`)
    given_back::Union{Nothing,Vector{Symbol}} # the names that the caller selected as outputs, or `nothing` where it can read every one (`_NameUses`)
    computed::IdDict{Any,Vector{Any}} # the kernel of a line or an equation that computes => the rules of its text, one for each time that it was built (`_shown_by`)
    rounds::Set{Symbol}              # the numbers of the rounds of the loops so far (`_enter_round!`)
    given_twice::Vector{Any}         # the copies of a state that was given one quantity for two inputs (`_GivenTwice`)
    states_of::Vector{Any}           # the phase points, the copies of states, and the states that an expression takes whole (`_StateRecord`)
    given_states::Vector{Any}        # what held a named tuple or a state of another kind and is given a state (`_note_given_state!`)
    followed::Vector{Any}            # the arguments that stand for what follows a later line (`_Followed`)
    stored_outside::Tuple            # a branch of the method can defer the replacement of one of these arrays
    # A quantity, the range in which a held state needs it, and what that state calls it (`_entry_conditions`).
    ranges::Vector{Tuple{Symbol,UnitRange{Int},Symbol}}
    tables::Vector{Pair{Symbol,Any}} # an input of which a table of `constants` fixes some fields => that table (`_entry_conditions`)
    # The names that hold a value of the build (kernel_known.jl).
    bound::IdDict{Dict{Symbol,Any},Dict{Symbol,_BoundName}} # the records of a state => its fields that hold one, as `homes` of a frame
    given_by::IdDict{Dict{Symbol,Any},Dict{Symbol,_GivenBy}} # the records of a state => its fields, and the calls that gave them a value
    changes::Vector{_KnownChange}    # the changes of these names so far, the last one last
    loops::Vector{Int}               # the number of changes where each open loop of the run began
    ended::Dict{Symbol,Any}          # the fields that a finished method left with such a value => the value
    handed_as::Dict{Symbol,Tuple{Symbol,Symbol}} # a value without a name in the text => the argument that it is, and of which method
    collecting::Int                  # above 0 while the writes of a call are collected, before it is built
    call::String                     # the text of the call that is built next
    text_names::Dict{Symbol,_TextName} # the quantity of each name that a text assigns => the name (`_field_slot`)
    beside_input::Dict{Symbol,Symbol} # an input of the method with the name of such a field of `fixed` => the name that the field has (`_held_named`)
    kept_read::Set{Symbol}           # the names of `kept` that were read as what the build knows (`_kept_built`)
    kept_given::Set{Symbol}          # once the methods are built: the names of `kept` that they give a value of the run in every run (`_is_kept_left`)
end
_BuildFacts() = _BuildFacts(_BuildFrame(), Dict{Any,Symbol}(), Any[], Any[], :static, 0, Set{Symbol}(), identity, Set{Symbol}(), Symbol[],
    Dict{Symbol,Vector{Symbol}}(), _BankLength[], Any[], IdDict{Any,Any}(), Dict{Symbol,Any}(), Dict{Symbol,Any}(), Dict{Symbol,Any}(), Any[],
    Pair{Symbol,Symbol}[], Dict{Symbol,Int}(),
    Any[], (), nothing, Dict{Symbol,Any}(), Set{Any}(), Dict{Any,Any}(), Dict{Symbol,String}(), Dict{Symbol,Union{Symbol,String}}(),
    Set{Symbol}(), Set{Symbol}(), Any[], Dict{Symbol,Pair{Symbol,Symbol}}(), Any[], Pair{String,Symbol}[], Any[], Any[], Any[], Any[], nothing,
    IdDict{Any,Vector{Any}}(), Set{Symbol}(), Any[], Any[], Any[], Any[], (), Tuple{Symbol,UnitRange{Int},Symbol}[], Pair{Symbol,Any}[],
    IdDict{Dict{Symbol,Any},Dict{Symbol,_BoundName}}(), IdDict{Dict{Symbol,Any},Dict{Symbol,_GivenBy}}(), _KnownChange[], Int[],
    Dict{Symbol,Any}(), Dict{Symbol,Tuple{Symbol,Symbol}}(), 0, "", Dict{Symbol,_TextName}(), Dict{Symbol,Symbol}(), Set{Symbol}(), Set{Symbol}())

# The arguments are a dictionary, since each call and each lifted operand adds
# names: a `NamedTuple` of them would be a new type, and new code, every time.
# For the same reason these functions read a record with the `isdefined` and
# `getfield` builtins.
struct _KernelScope{S}
    source::S
    bindings::NamedTuple
    constants::NamedTuple
    groups::NamedTuple
    methods::NamedTuple
    arguments::Dict{Symbol,Any}
    handed::Union{Nothing,Dict{Symbol,Any}}   # an argument that its call handed a held state => that state (`_kernel_formals`)
    records::Dict{Symbol,Any}      # the state's records by name
    members::Dict{Symbol,Any}      # the states inside it by name
    prologue::Vector{Any}          # copies that begin a step
    active::Vector{Any}            # the updates being inlined
    reader::Union{Nothing,_KernelReader}   # the extension whose text is being built
    # The four records are taken as they are given. `bindings` holds the type of
    # the user's function, and Julia compiled the constructor it writes itself
    # once for each target (`src/bindings.jl`).
    Base.@nospecializeinfer function _KernelScope(source::S, @nospecialize(bindings::NamedTuple),
            @nospecialize(constants::NamedTuple), @nospecialize(groups::NamedTuple), @nospecialize(methods::NamedTuple),
            arguments::Dict{Symbol,Any}, handed::Union{Nothing,Dict{Symbol,Any}}, records::Dict{Symbol,Any},
            members::Dict{Symbol,Any}, prologue::Vector{Any}, active::Vector{Any},
            reader::Union{Nothing,_KernelReader}) where {S}
        new{S}(source, bindings, constants, groups, methods, arguments, handed, records, members, prologue, active, reader)
    end
end
Base.@nospecializeinfer _KernelScope(source, @nospecialize(bindings), @nospecialize(constants), @nospecialize(groups),
        @nospecialize(methods), arguments) =
    _KernelScope(source, bindings, constants, groups, methods, arguments, nothing, Dict{Symbol,Any}(),
        Dict{Symbol,Any}(), Any[], Any[], nothing)

Base.@nospecializeinfer function _kernel_arguments(@nospecialize(names), @nospecialize(values))
    out = Dict{Symbol,Any}()
    for (n,v) in zip(Symbol[names...], Any[values...])
        out[n] = v
    end
    out
end
_record_get(@nospecialize(x::NamedTuple), n::Symbol, @nospecialize(default)) =
    isdefined(x, n) ? getfield(x, n) : default

# The scope of the same state with other arguments, and beside them the held states that they were handed: those of an
# update that is called (`_kernel_formals`), or this scope's own, where the arguments are this scope's with names of
# the build's making added (`_kernel_temps`).
_kernel_subscope(s, args::Dict{Symbol,Any}, handed::Union{Nothing,Dict{Symbol,Any}}) =
    _KernelScope(s.source, s.bindings, s.constants, s.groups, s.methods, args, handed, s.records, s.members, s.prologue,
        s.active, s.reader)
function _kernel_ref(s, n::Symbol)
    x = _kernel_refers(s, n)
    x isa _Built && !haskey(s.arguments, n) && _is_bound(s, n) && push!(s.source.build.frame.incoming, n)
    _note_read!(s.source.build.given, x)
end
# The same for the target of an assignment, which reads nothing.
function _kernel_refers(s, n::Symbol)
    if haskey(s.arguments, n)
        # An argument that is a held state is read as that state is by its name (`_member_record`): the state that the
        # call handed it (`_handed_state`), or else a state held here whose record it is.
        actual = _until_given(s, s.arguments[n])
        actual isa _Unlike && return _unlike_read(s, actual)
        member = _handed_state(s, n, actual)
        isnothing(member) && (member = _member_of(s, actual))
        return isnothing(member) ? actual : _member_record(member)
    end
    # A name that the lowering of an equation made (`_kernel_scratch!`) is no name of the text, so the reader is not asked.
    if !isnothing(s.reader) && !_kernel_is_scratch(s, n)
        _kernel_reads(s, n)
        _is_bound(s, n) && _check_bound_unread(s, n)
    end
    _kernel_named(s, n)
end
# The scope `s` in which what some statements of the update being built write is collected, and the set that takes it. The
# update's own names stand for no quantity there, as where the writes of the whole update are (`_formal_writes!`).
_kernel_outside(s) = _kernel_subscope(s,
    merge(s.arguments, Dict{Symbol,Any}(n => () for n in _julia_names(_kernel_update(s).locals))), s.handed)
_no_writes() = _Writes()
# What a name of the state stands for, past the arguments of the update that is being built: a record of
# the state, which is also where an equation fixed the name (`_kernel_bind!`), a state that it holds, or
# the quantity that `groups` gives the name. In a state that another holds, `groups` is that state's
# record, so the quantity is the held state's own. The name alone comes here after the arguments
# (`_kernel_ref`), and a field named through the receiver comes here at once (`_kernel_own`).
# Quantities that an equation put under one name are read as their record (`_kernel_names!`), and a
# state that is held with the records it has made so far (`_member_record`).
function _kernel_named(s, n::Symbol)
    if haskey(s.records, n)
        record = s.records[n]
        record isa _Unlike && return _unlike_read(s, record)
        # The call whose writes are collected can give the name another value before it asks for it.
        record isa _Built && s.source.build.collecting > 0 && _is_bound(s, n) && return ()
        return record isa _NamedQuantities ? record.fields : record
    end
    haskey(s.members, n) && return _member_record(s.members[n])
    held = _until_given(s, _record_get(s.groups, n, n === :__self__ ? :self : _scratch_slot(s, n)))
    held isa _Unlike ? _unlike_read(s, held) : _held_named(s, n, held)
end
# What a holder reads of a state inside it: its inputs and fields, and the
# records that its equations and its updates have made so far, as in
# `path.right.position` after an update of `path` assigned `right`.
function _member_record(m::_KernelMember)
    isnothing(m.held) || return _told_record(m)
    record = m.record
    for n in keys(m.scope.records)
        made = _made_record(m, n)
        isnothing(made) || !isdefined(record, n) || (record = merge(record, NamedTuple{(n,)}((made,))))
    end
    # The states that it holds in turn, each with its own.
    for (n, inner) in m.scope.members
        isdefined(record, n) && getfield(record, n) isa NamedTuple || continue
        record = merge(record, NamedTuple{(n,)}((_member_record(inner),)))
    end
    record
end
# What a holder reads of a state that came with what it needs: the values that its maker names, and no other. A value of a
# record that the state's updates make has its slot from the first of them on, and a name for it before.
function _told_record(m::_KernelMember)
    names = _julia_names(fieldnames(typeof(m.held.reads)))
    NamedTuple{Tuple(names)}(Tuple(Any[_told_value(m, getfield(m.held.reads, n)) for n in names]))
end
function _told_value(m::_KernelMember, path::Tuple)
    x = _kernel_named(m.scope, first(path))
    for n in Base.tail(path)
        x = x isa NamedTuple ? getfield(x, n) : Symbol(x, :_, n)
    end
    x
end
_told_name(m::_KernelMember, path::Tuple) =
    foldl((x, n) -> x isa NamedTuple ? getfield(x, n) : Symbol(x, :_, n), Base.tail(path);
        init=getfield(m.scope.groups, first(path)))
# The refusal of a field that such a state does not name for its holder.
Base.@nospecializeinfer function _check_told_field(s, @nospecialize(x::NamedTuple), field::Symbol)
    for (name, member) in s.source.build.held_states
        isnothing(member.held) && continue
        _reads_member(member, x) || continue
        throw(ArgumentError("`$name.$field` is no value that `$(member.held.maker)` gives to the state that holds it. " *
            "Of `$name` a text reads $(join(("`$n`" for n in keys(member.held.reads)), ", "))"))
    end
end

# Nor does a holder assign one that it names: they are read.
function _check_told_write(name::Symbol, m::_KernelMember, field::Symbol)
    isnothing(m.held) && return
    throw(ArgumentError("`$name.$field` is a value that `$(m.held.maker)` gives to read. The state that holds `$name` " *
        "assigns none of them. It changes what `$name` works on, as in `$(m.held.phase.input).$(m.held.phase.metric) = ...`"))
end

# The record that the state has made under its name `n` so far, or `nothing`.
function _made_record(m::_KernelMember, n::Symbol)
    made = get(m.scope.records, n, nothing)
    made isa _NamedQuantities && (made = made.fields)
    made isa NamedTuple ? made : nothing
end
# The quantities that the state has to itself, with those of the named tuples that a line of it has made so far under its
# own names: a name that takes one stands for its fields from there on. What a name stands for without a copy adds
# nothing. `b = a` in the state's equations is a second name for a record (`_kernel_declare!`), and `pack = (; d=x)` one
# for the quantities in it (`_NamedQuantities`). What they name is the state's own under the name that made it, or it is
# the holder's, as with `x` read of a holder that gave itself whole.
function _member_own(m::_KernelMember)
    own, records, second = Set{Symbol}(m.own), m.scope.records, m.scope.source.build.second
    for n in _julia_names(m.state.fields)
        made = get(records, n, nothing)
        made isa NamedTuple && !any(x -> first(x) === records && last(x) === n, second) && _kernel_write!(own, made)
    end
    foreach(inner -> union!(own, _member_own(inner)), values(m.scope.members))
    own
end
# The state inside this one that `actual` was read from.
Base.@nospecializeinfer function _member_of(s, @nospecialize(actual))
    actual isa NamedTuple && !isempty(s.members) || return nothing
    for member in values(s.members)
        _reads_member(member, actual) && return member
    end
    nothing
end
# The state that the argument `name`, which holds `actual`, was handed by its call (`_kernel_formals`), or `nothing`.
# A name can come to stand for another record while its update is built, as where the update gives it a record with
# other fields fixed (`_kernel_store!`). So it is that state for as long as it holds that state's record
# (`_reads_member`). The same for a name in which the syntax pass holds a state before a later step of the line, as
# `twice` in `step!(twice, free!())` (`_kernel_holds`).
Base.@nospecializeinfer function _handed_state(s, name::Symbol, @nospecialize(actual))
    handed = s.handed
    member = isnothing(handed) ? nothing : get(handed, name, nothing)
    isnothing(member) && (member = get(s.source.build.frame.states, name, nothing))
    isnothing(member) || !(actual isa NamedTuple) || !_reads_member(member, actual) ? nothing : member
end
# The state that `name` is in this text, where the text says which: one that the text's own state holds under the
# name, or the one that the argument of that name was handed. `nothing` for every other name, also for an argument
# that holds the values of a state and was handed none (`_kernel_member`).
function _state_by_name(s, name::Symbol)
    actual = get(s.arguments, name, name)
    actual === name ? get(s.members, name, nothing) : _handed_state(s, name, actual)
end
# The state that a text names as `root` with the names `path` after its dots: a state by its name (`_state_by_name`),
# or one that is reached from it through the states that hold one another, as `runner.mine` is the state that
# `runner` holds as `mine`. The state of the text itself and a state that was handed whole (`_KernelWhole`) name the
# states that they hold in the same way, as in `t.inner` in a free update that was given the state whole. `nothing`
# where the names lead to no state.
Base.@nospecializeinfer function _kernel_state_named(s, root::Symbol, @nospecialize(path::Tuple))
    member = _state_by_name(s, root)
    isempty(path) && return member
    # The states among which the name after the next dot is looked up.
    held = if !isnothing(member)
        member.scope.members
    else
        whole = haskey(s.arguments, root) ? s.arguments[root] : root === :__self__ ? :self : nothing
        whole === :self ? s.members : whole isa _KernelWhole ? whole.scope.members : nothing
    end
    for name in path
        isnothing(held) && return nothing
        member = get(held, name, nothing)
        held = isnothing(member) ? nothing : member.scope.members
    end
    member
end
# What a call hands on for the argument that its text writes as `root` with the names `path` after its dots, and that
# stands for `value` there (`_kr_handing`). A state that another holds is handed on as itself, with its record
# (`_HandedState`). By the record alone the update that takes it cannot tell it from a second state that was given the
# same values under the same input names and keeps nothing of its own: up to 0.1.95 a call of an update on the
# argument ran the update of whichever of the two the build met first, and 0.1.96 refused that call. Every other value
# is handed on as it is, a record of a state that the names do not lead to among them (`_check_one_held`).
Base.@nospecializeinfer function _kernel_handing(s, @nospecialize(value), root::Symbol, @nospecialize(path::Tuple))
    value isa NamedTuple || return value
    member = _kernel_state_named(s, root, path)
    isnothing(member) || !_reads_member(member, value) ? value : _HandedState(value, member)
end
# Whether `actual` is what `_member_record(member)` gives, or gave before. A name
# of the state stands for its quantity until the state makes a record under it,
# and for that record from then on: an assignment after the first one writes the
# record's fields (`_kernel_store!`). So `actual`, which may have been read before
# the state made a record, has the one or the other for each name. A second state
# of the same text has quantities of its own, and so do the records it makes.
Base.@nospecializeinfer function _reads_member(member::_KernelMember, @nospecialize(actual::NamedTuple))
    held = member.held
    if !isnothing(held)
        fieldnames(typeof(held.reads)) === fieldnames(typeof(actual)) || return false
        return all(i -> getfield(actual, i) === _told_value(member, getfield(held.reads, i)) ||
            getfield(actual, i) === _told_name(member, getfield(held.reads, i)), 1:nfields(actual))
    end
    record = member.record
    fieldnames(typeof(record)) === fieldnames(typeof(actual)) || return false
    for i in 1:nfields(record)
        read, n = getfield(actual, i), fieldname(typeof(record), i)
        read === getfield(record, i) && continue
        read isa NamedTuple || return false
        read === _made_record(member, n) && continue
        inner = get(member.scope.members, n, nothing)
        !isnothing(inner) && _reads_member(inner, read) || return false
    end
    true
end
Base.@nospecializeinfer function _kernel_field(s, @nospecialize(x::NamedTuple), field::Symbol, reads::Bool=true)
    isdefined(x,field) || _check_told_field(s, x, field)
    isdefined(x,field) || _check_dropped_field(s, x, field)
    isdefined(x,field) || isnothing(s.reader) || _kernel_no_field(s, x, field)
    isdefined(x,field) || throw(ArgumentError(
        "no reactive field $field declared by the state kernel; available fields: $(keys(x)). " *
        "Declare a state field, or use a local and export it with a terminal return; adding an input alone does not declare a field."))
    _record_field(s, x, field, reads)
end
# What the field `field`, which the record `x` has, stands for where a text reads it or asks a condition about it. The
# record of a held state names a quantity for each field, and what the build knows of a field stays with that state: what
# an update of it gave the field (kernel_known.jl), and what an equation of it fixed (`_held_fixed`). A copy has names of
# its own, and a line can give one a value of the run. Without `reads` the field is none that is read here: a line writes
# it, or the writes of lines are collected that are not built yet. Then the copy's name stands for itself (`_kept_built`).
Base.@nospecializeinfer function _record_field(s, @nospecialize(x::NamedTuple), field::Symbol, reads::Bool=true)
    member = _bound_member(s, x)
    isnothing(member) || !_is_bound(member.scope, field) || return _kernel_ref(member.scope, field)
    held = _held_fixed(s.source, getfield(x, field))
    reads && held isa Symbol ? _copied_field(s, held) : held
end
# The value that an equation of a held state fixed for the field with the name `slot`, as `nothing` for `centering` of
# `inner` under `inner_centering`. No quantity has that name, so a text that reads it, with the dot or as the name alone,
# reads the value, and a condition that asks for it is decided as in the held state's own text. Any other name is itself.
_held_fixed(ctx, slot::Symbol) = get(ctx.build.fixed, slot, slot)
Base.@nospecializeinfer _held_fixed(ctx, @nospecialize(x)) = x
# The same for the name `n` of a text, whose quantity would be `slot`. Where the call gives an input under the name of the
# field, the field has another name (`_hold_state!`). A name of the text's own header is no name of the field.
_held_named(s, n::Symbol, slot::Symbol) = _held_fixed(s.source,
    haskey(s.source.build.beside_input, slot) && !_in_header(s, n) ? s.source.build.beside_input[slot] : slot)
Base.@nospecializeinfer _held_named(s, n::Symbol, @nospecialize(x)) = x
# The `Symbol` or `nothing` that a copy took over for its field with the name `slot`, as `snap_centering` after
# `snap = inner`, or `nothing` where the name has a quantity or the build knows nothing of it. The text is built line by
# line, and a line further down can give the field a value of the run, which a loop or another update brings here. So the
# read is noted, and the finished method is asked whether the field has a quantity (`_check_kept_read`).
function _kept_built(ctx, slot::Symbol)
    _is_kept(ctx, slot) && !_declared(ctx, slot) || return nothing
    push!(ctx.build.kept_read, slot)
    _Built(_known_value(ctx, ctx.build.kept[slot]))
end
# What the field of a copy with the name `slot` stands for where it is read. A line that gives it a value of the run is noted
# as one that gives a name its first value is (`_note_kept_given!`). Where that line stands in an arm or a loop that has
# ended, the run can have left it out, and then the field still has what the build knew.
function _copied_field(s, slot::Symbol)
    ctx = s.source
    known = _kept_built(ctx, slot)
    isnothing(known) || return known
    _check_kept_given(ctx, slot)
    slot
end
# Whether only an arm or a loop that has ended gave the field `slot` of a copy a value of the run. What takes the copy whole
# reads the field too: a function or an output (`_pack!`), and another copy (`_kernel_copied`).
_is_kept_left(ctx, slot::Symbol) = _is_kept(ctx, slot) && _declared(ctx, slot) &&
    get(ctx.build.given, slot, _LEFT) < 0 && slot ∉ ctx.build.kept_given
# The fields of copies that every method gives a value in every run, for the outputs, which are made when what the build
# noted of its lines is gone (`_note_shared!`). The `first` method names them, and each later one leaves those it writes too.
function _note_kept_sure!(sure::Set{Symbol}, ctx, first::Bool)
    written(slot) = _is_kept(ctx, slot) && get(ctx.build.given, slot, _LEFT) >= 0
    first ? union!(sure, filter(written, keys(ctx.build.given))) : filter!(written, sure)
end
function _check_kept_given(ctx, slot::Symbol)
    _is_kept_left(ctx, slot) || return
    name, value = _said_name(ctx, slot), repr(_known_value(ctx, ctx.build.kept[slot]))
    throw(ArgumentError("$name is read here, and a line gives it a value of the run under a condition or in a loop. Where " *
        "the run leaves that line out, $name is $value, which the build knew when the copy was made, and the run cannot " *
        "tell the two apart. Give the value of the run a name of its own, and read the field of the state that was " *
        "copied, as in `inner.field`"))
end
_is_kept(ctx, slot::Symbol) = haskey(ctx.build.kept, slot) && _known_value(ctx, ctx.build.kept[slot]) isa Union{Symbol,Nothing}
# A line gives the field `slot` of a copy a value of the run, and the name has a quantity from here on.
function _note_kept_given!(s, slot::Symbol)
    _is_kept(s.source, slot) || return
    _note_first_given!(s, slot)
    _source_slot(s.source, slot)
    nothing
end
function _check_kept_read(ctx)
    for slot in ctx.build.kept_read
        _declared(ctx, slot) || continue
        name = _said_name(ctx, slot)
        throw(ArgumentError("$name is read as $(repr(_known_value(ctx, ctx.build.kept[slot]))), which the build knew when the " *
            "copy was made, and another line gives $name a value of the run. The build decides by the one value, so " *
            "the field cannot hold both. Read the field of the state that was copied, as in `inner.field`, or give the " *
            "value of the run a name of its own"))
    end
end
_kernel_field(s, x::Symbol, field::Symbol) = x === :self ? _kernel_own(s, field) : _project!(s.source, x, field)
# A field of the state that handed itself to an update of a state it holds: what the name is in that
# state's text, whatever the text that reads it has under the same name. The pass that collects what an
# update can write comes here too (`_kernel_peek`).
_kernel_field(s, x::_KernelWhole, field::Symbol) = _kernel_own(x.scope, field)
# A private local, while collecting what an update can write.
_kernel_field(s, ::Tuple{}, field::Symbol) = ()
Base.@nospecializeinfer function _kernel_field(s, @nospecialize(x::Tuple), field::Symbol)
    name = something(_record_name(s, x), :pair)
    throw(ArgumentError("the tuple `$name` has no field `$field`. To read a field of an entry, give the entry a name " *
        "first, as in `entry = $name[1]`, then read `entry.$field`"))
end
_kernel_field(s, x::_Built, field::Symbol) = throw(ArgumentError(isnothing(x.value) ?
    "`.$field` is read of a part that is `nothing` here; read it under `if !isnothing(...)`, which the build decides" :
    "`.$field` is read of $(repr(x.value)), a value fixed when the method is built, which has no fields"))
# A field of the named tuple in the quantity `of`, or a field of such a field, that has no quantity so far. It stands
# for the field while what an update can write is collected: that pass declares nothing. A write to it is noted as one
# to `of`. With a name for `of` that no quantity has, it is a mark of what was told under one name (`_writes_told`).
# `way` are the fields and the entries that were read of the mark to come to it.
struct _Part
    of::Symbol
    type::Any
    way::Tuple
end
_Part(of::Symbol, @nospecialize(type)) = _Part(of, type, ())
# The type of the mark for the whole of a value of which the build knows nothing and that an update is told, by the call
# or by the default of an argument that the call leaves out. The update can hold a copy of it under the argument's name,
# so a write to the whole is its own. A write to a field is one to the value, which has fields then (`_writes_unknown`).
abstract type _Unheld end
# The same where it is asked how the update writes such a value: a copy onto the whole of it is noted too.
abstract type _Asked end
# The same for a value with fields that is no named tuple, as a Cholesky factor (`_other_fields`). The build knows that a
# write to the whole is one to the copy, so there is nothing to note.
abstract type _Fielded end
_part_type(@nospecialize(T), field::Symbol) =
    T <: NamedTuple && isconcretetype(T) && field in fieldnames(T) ? fieldtype(T, field) : Any
_part_type(@nospecialize(T), i::Int) = T <: Tuple && isconcretetype(T) && 1 <= i <= fieldcount(T) ? fieldtype(T, i) : Any
# The same field while collecting what an update can write. That pass declares
# nothing: a name that will hold a record later has no fields yet. A field of a
# value of which the build knows nothing is a part of that value: an update that
# is told it and writes a field of it writes the value. So is a field of a value
# with fields that is no named tuple (`_other_fields`).
function _kernel_peek(s, x::Symbol, field::Symbol)
    x === :self && return _kernel_own(s, field)
    slot = get(s.source.projections, x => field, nothing)
    isnothing(slot) || return slot
    T = _whole_type(s.source, x; spare=true)
    isnothing(T) || return _Part(x, _part_type(T, field))
    _declared(s.source, x) && (_unknown_value(s.source, x) || _other_fields(s.source, x)) ? _Part(x, _Unheld) : ()
end
_kernel_peek(s, ::_Built, field::Symbol) = ()
_kernel_field(s, x::_Part, field::Symbol) = _Part(x.of, _part_type(x.type, field), (x.way..., field))
Base.@nospecializeinfer _kernel_peek(s, @nospecialize(x), field::Symbol) = _kernel_field(s, x, field)
Base.@nospecializeinfer _kernel_peek(s, @nospecialize(x::NamedTuple), field::Symbol) = _kernel_field(s, x, field, false)
# The field that a statement writes, in the same pass. A name that no line has given a value so far has no field yet, and
# nothing has read one. A quantity for it would stay without a shape where the update makes a named tuple under the name,
# as in `fresh = (; a=1.0)` and `fresh.a = 2.0`.
_kernel_aim(s, x::Symbol, field::Symbol) = x === :self || _declared(s.source, x) || x in s.source.entries ?
    _kernel_field(s, x, field) : ()
Base.@nospecializeinfer _kernel_aim(s, @nospecialize(x), field::Symbol) = _kernel_field(s, x, field)
Base.@nospecializeinfer _kernel_aim(s, @nospecialize(x::NamedTuple), field::Symbol) = _kernel_field(s, x, field, false)
Base.@nospecializeinfer function _kernel_item(s, @nospecialize(x), i::Int)
    x === () && return ()
    x isa _Part && return x.type === _Fielded ? () : _Part(x.of, _part_type(x.type, i), (x.way..., i))
    x isa _KernelBank && _kernel_slots(x)
    x isa _Built && throw(ArgumentError("`[$i]` is read of $(repr(x.value)), a value fixed when the method is built, which has no entries"))
    x isa Union{Tuple,NamedTuple} || throw(ArgumentError("$(_entry_said(s.source, x, i)) is one entry of an array, and only " *
        "a whole quantity can be named here; assign the entry to a name first"))
    1 <= i <= nfields(x) || throw(ArgumentError("a record of $(nfields(x)) has no entry $i"))
    getfield(x, i)
end
function _entry_said(ctx, @nospecialize(x), i::Int)
    whole = x isa Symbol ? _said_bare(ctx, x) : "a value"
    occursin(' ', whole) ? "entry $i of $whole" : "$whole[$i]"
end
_kernel_slots(x::Symbol) = x
_kernel_slots(::_KernelWhole) = throw(ArgumentError(
    "a state that was handed whole to a state it holds stands where one value is read or written; " *
    "it has fields, as in `whole.field`, and is no value by itself. Name the field, or hand the value over"))
Base.@nospecializeinfer _kernel_slots(@nospecialize(x::Union{Tuple,NamedTuple})) =
    Tuple(Any[_kernel_slots(getfield(x,i)) for i in 1:nfields(x)])
# Where an equation reads the field. A number fixed at build is then a quantity of the run (kernel_static.jl).
_kernel_slots(s, x::Symbol) = _read_quantity(s, x)
_kernel_slots(s, x::_Built) = _built_quantity(s, x.value)
Base.@nospecializeinfer _kernel_slots(s, @nospecialize(x)) = x isa Union{Tuple,NamedTuple} ?
    Tuple(Any[_kernel_slots(s, getfield(x,i)) for i in 1:nfields(x)]) : _kernel_slots(x)

# `ctx` is the build, for the words of a refusal. Between two states, a field can be a named tuple in one and a name
# without a value in the other, where only one of them has had the update that makes it. Then `apart` takes the pairs of
# such a field, which the copy leaves out as it does a field that is one value (`_record_lanes`).
Base.@nospecializeinfer function _kernel_copy_fields!(ctx, outputs, inputs, @nospecialize(dest), @nospecialize(src),
        apart::Union{Nothing,Vector{Pair{Symbol,Symbol}}}=nothing)
    if dest isa _KernelWhole && src isa _KernelWhole
        # Each of the two was given its holder whole in this field (`_KernelWhole`). That is no value of the run, so a
        # copy of the values leaves each with the holder it has.
    elseif dest isa _Built || src isa _Built
        # A field fixed at build is no value of the run: both records hold it already.
        dest === src || throw(ArgumentError("a record with $(_built_text(dest)) cannot take $(_built_text(src)) in the same field: " *
            "what a field is when the method is built does not change while it runs"))
    elseif dest isa NamedTuple && src isa NamedTuple
        fields = Symbol[]
        for k in _julia_names(fieldnames(typeof(dest)))
            isdefined(src, k) && push!(fields, k)
        end
        length(fields) == min(nfields(dest), nfields(src)) ||
            throw(ArgumentError("incompatible reactive fields $(keys(dest)) and $(keys(src))"))
        for k in fields
            _kernel_copy_fields!(ctx,outputs,inputs,getfield(dest,k),getfield(src,k),apart)
        end
    elseif dest isa Union{Tuple,NamedTuple} && src isa Union{Tuple,NamedTuple} && nfields(dest) == nfields(src)
        for i in 1:nfields(dest)
            _kernel_copy_fields!(ctx,outputs,inputs,getfield(dest,i),getfield(src,i),apart)
        end
    elseif dest isa Symbol && src isa Symbol
        push!(outputs,dest)
        push!(inputs,src)
    elseif !isnothing(apart) && _one_unmade(ctx, dest, src)
        for d in _record_slots(dest), n in _record_slots(src)
            push!(apart, d => n)
        end
    else
        throw(ArgumentError("incompatible reactive copy fields: $(_side_said(ctx, dest)) and $(_side_said(ctx, src))"))
    end
end
# Whether one of the two is a name without a value so far and the other a named tuple of quantities.
Base.@nospecializeinfer function _one_unmade(ctx, @nospecialize(a), @nospecialize(b))
    name, record = a isa Symbol ? (a, b) : (b, a)
    name isa Symbol && name !== :self && !_declared(ctx, name) && record isa NamedTuple && !isempty(_record_slots(record))
end
# One side of a copy, by what the text has for it, and a value of several fields by these.
Base.@nospecializeinfer function _side_said(ctx, @nospecialize(x))
    x isa Symbol && return _said_bare(ctx, x)
    x isa NamedTuple && return "a named tuple with the fields $(fieldnames(typeof(x)))"
    x isa Tuple && return "a tuple with $(nfields(x)) $(nfields(x) == 1 ? "entry" : "entries")"
    x isa _KernelWhole ? "a state that was handed whole" : "a value that is no quantity"
end

Base.@nospecializeinfer function _kernel_copy(s, @nospecialize(dest), @nospecialize(src), said::Tuple=())
    dest isa Symbol && _kernel_unfixed(s, dest, dest)
    # A state that another state holds is copied as `copy!` copies it: its fields are asked what the build
    # knows of them, and take what it knows of the other's (`_kernel_copy_record`). The same for a record with a
    # field that the build knows, as a copy of such a state under a new name has.
    for x in (dest, src)
        _holds_record(x) || continue
        known = any(n -> !isnothing(_known_origin(s.source, n)), _record_slots(x))
        (known || x isa NamedTuple && !isnothing(_kernel_held(s, x))) && return _kernel_copy_record(s, dest, src, said)
    end
    dest isa Symbol && src isa Symbol && (src = _known_quantity(s, src))
    _check_only_read(s, dest)
    _ask_copied!(s, dest, src)
    to, from = _kernel_paired(s,dest,src), _kernel_paired(s,src,dest)
    _check_copied_whole(s, to, from, said)
    # Two named tuples of values are copied with the same fields, and with no others.
    _check_copied_fields(s, dest, src, said)
    outputs, inputs = Symbol[], Symbol[]
    _kernel_copy_fields!(s.source,outputs,inputs,to,from)
    _leave_computed!(s,outputs,inputs,dest,src)
    _source_copy(s.source,Tuple(outputs),Tuple(inputs))
end

# Whether a caller can omit every one of `names`. A closure over the routine would be of a type of its own
# for each routine, and `all` would be compiled for each.
Base.@nospecializeinfer function _kernel_optional(@nospecialize(defaults::NamedTuple), names::Vector{Symbol})
    for n in names
        isdefined(defaults, n) || return false
    end
    true
end
# A routine's formals and their actual slots, the formals in call order, and the held states that the call handed on,
# each by the formal that took it, or `nothing` where it handed on none. Such a formal is bound to the state's record,
# as it is to any record, and the state is kept beside it for the scope in which the routine is built
# (`_HandedState`, `_kernel_subscope`).
Base.@nospecializeinfer function _kernel_formals(@nospecialize(f), @nospecialize(args), @nospecialize(kws))
    positional, keywords = _julia_names(f.positional), _julia_names(fieldnames(typeof(kws)))
    nfields(args) <= length(positional) && _kernel_optional(f.defaults, positional[nfields(args)+1:end]) ||
        throw(ArgumentError("$(f.name) expects arguments $(f.positional)"))
    resize!(positional, nfields(args))
    expected = _julia_names(f.keywords)
    issubset(keywords, expected) && _kernel_optional(f.defaults, setdiff(expected, keywords)) ||
        throw(ArgumentError("$(f.name) expects keywords $(f.keywords)"))
    formals = merge!(_kernel_arguments(Tuple(positional),args), _kernel_arguments(fieldnames(typeof(kws)),kws))
    order = append!(positional,keywords)
    handed = nothing
    for n in order
        given = formals[n]
        given isa _HandedState || continue
        isnothing(handed) && (handed = Dict{Symbol,Any}())
        formals[n], handed[n] = given.record, given.member
    end
    formals, order, handed
end

_kernel_write!(writes, slot::Symbol) = push!(writes, slot)
_kernel_write!(writes, ::_Built) = nothing
# A write is through a field of it (`_kernel_field`); whole, it is refused where the statement is built.
_kernel_write!(writes, ::_KernelWhole) = nothing
_kernel_write!(writes, x::_Part) =
    x.type in (_Asked, _Fielded) ? writes : x.type === _Unheld ? _may_write!(writes, x.of) : push!(_way!(writes, x), x.of)
Base.@nospecializeinfer function _kernel_write!(writes, @nospecialize(record))
    for i in 1:nfields(record)
        _kernel_write!(writes, getfield(record,i))
    end
end
# `r = ...` for a name: a write like the others, but for `_GivenAnew`, which asks about these alone.
Base.@nospecializeinfer _kernel_assign!(writes, @nospecialize(x)) = _kernel_write!(writes, x)
# `k.a = ...`, `x += 1` and `k.n += 1`: a write like the others, but for `_WrittenHow`.
Base.@nospecializeinfer _kernel_renew!(writes, @nospecialize(x)) = _kernel_write!(writes, x)
# Either of them for the plain name `name`, which stands for `x` in the scope `s`: `r = ...` with `anew`, and else `r += 1`.
# Where `r` is an argument that was told a named tuple or a stream, the line writes nothing of the caller's: the argument has
# a copy then (`_hold_given!`).
Base.@nospecializeinfer _kernel_name!(writes, s, name::Symbol, @nospecialize(x), anew::Bool) =
    !(x isa Symbol) && _names_argument(s, name) ? writes : anew ? _kernel_assign!(writes, x) : _kernel_renew!(writes, x)
function _names_argument(s, name::Symbol)
    update = _kernel_update(s)
    !isnothing(update) && (name in update.positional || name in update.keywords)
end
# `copy!(x, ...)` writes the whole of `x`, and gives it the fields of the other side where the two are named tuples. An
# argument that a call leaves out, and whose default names a value of which the build knows nothing, is that value where
# the equations say that it is a named tuple (`_hands_unknown!`), and the write is one to it then.
Base.@nospecializeinfer function _kernel_copied!(writes, s, @nospecialize(x))
    x isa _Part && _way!(writes, x, :)
    x isa _Part && x.type === _Asked && return push!(writes, _COPIED_ONTO)
    x isa _Part && x.type === _Unheld && _ask_fields!(s.source, x.of) && return push!(writes, x.of)
    x isa Symbol ? _kernel_fill!(writes, x) : _kernel_write!(writes, x)
end
const _COPIED_ONTO = Symbol("#copied")
# What an update can write, collected before a call of it is built (`_kernel_expand`). `open` are the values that it may
# write besides: the default of an argument names one, a line writes the whole of the argument, and the build knows
# nothing of the value yet. As long as it does not, the line writes a copy. Where a line of the update before that call
# finds that the value is a named tuple, it writes the value. So whoever was told one of these holds it in a copy.
# `anew` are those of `slots` that a line can give another value, and the lines only write into the arrays of the others.
# `reach` are all of `slots` but those that a line writes only by giving the name of an argument another value, as in
# `p = 2 .* p`: of a number and of an array the update has a copy then.
struct _Writes
    slots::Set{Symbol}
    open::Set{Symbol}
    anew::Set{Symbol}
    reach::Set{Symbol}
end
_Writes() = _Writes(Set{Symbol}(), Set{Symbol}(), Set{Symbol}(), Set{Symbol}())
Base.push!(writes::_Writes, slot::Symbol) =
    (push!(writes.slots, slot); push!(writes.anew, slot); push!(writes.reach, slot); writes)
Base.@nospecializeinfer function _kernel_name!(writes::_Writes, s, name::Symbol, @nospecialize(x), anew::Bool)
    _names_argument(s, name) || return _kernel_assign!(writes, x)
    x isa Symbol && _kernel_assign!(_Writes(writes.slots, writes.open, writes.anew, Set{Symbol}()), x)
    writes
end
# `x .= ...`, `x[i] = ...` and `copy!(x, ...)`: `x` keeps the array that it has.
Base.@nospecializeinfer _kernel_fill!(writes, @nospecialize(x)) = _kernel_write!(writes, x)
Base.@nospecializeinfer _kernel_fill!(writes::_Writes, @nospecialize(x)) =
    (_kernel_write!(_Writes(writes.slots, writes.open, Set{Symbol}(), writes.reach), x); writes)
_may_write!(writes, ::Symbol) = writes
_may_write!(writes::_Writes, slot::Symbol) = (push!(writes.open, slot); writes)
# The same for a draw from `slot`, of which the build does not know that it is a stream. It moves the stream on if it is
# one, and an arm that the build leaves out can be among the lines collected. Of an argument it is noted that the
# routine draws from it (`_writes_unknown`).
_may_draw!(writes, slot::Symbol) = slot === _TOLD ? push!(writes, _DRAWN_FROM) : _may_write!(writes, slot)
_may_draw!(writes, x::_Part) = _may_draw!(_way!(writes, x, :), x.of)
const _DRAWN_FROM = Symbol("#drawn")
# Builds a text by `build()`, and asks `check` about the quantities that the text writes, which `collect!` puts into the set
# that it is handed (`_Writes`). They are asked before the text is built. Whether the text writes one of `open` is known only once it is
# built: a line of it can have found that the value is a named tuple, and the text writes the value then, as it does with
# `hints`. So where there is one, what the text writes is collected and asked once more, as for a method without `!`
# (`_kernel_expand`).
Base.@nospecializeinfer function _asked_twice(@nospecialize(check), @nospecialize(build), @nospecialize(collect!))
    writes = _no_writes()
    collect!(writes)
    check(writes)
    isempty(writes.open) && return build()
    built = build()
    writes = _no_writes()
    collect!(writes)
    check(writes)
    built
end
# What a routine can write besides the streams that it draws from, which `_kernel_writes!` leaves out of it.
struct _BesideDraws
    slots::Set{Symbol}
end
Base.push!(writes::_BesideDraws, slot::Symbol) = (push!(writes.slots, slot); writes)
# What a call can write, and the way to each place that it writes of the value under `_TOLD`: `(:inner, :first)` for
# `r.inner.first = 0.0`. A copy onto a part, and a draw from it, write the fields of the part: `(:inner, :)`.
struct _ToldWrites
    slots::Set{Symbol}
    ways::Set{Tuple}
end
_ToldWrites() = _ToldWrites(Set{Symbol}(), Set{Tuple}())
Base.push!(writes::_ToldWrites, slot::Symbol) = (push!(writes.slots, slot); writes)
_way!(writes, ::_Part, fields...) = writes
_way!(writes::_ToldWrites, x::_Part, fields...) = (x.of === _TOLD && push!(writes.ways, (x.way..., fields...)); writes)
# Whether a routine gives a name that stands for the value under `_TOLD` another value, as `r = (; mu=5.0)` does. A field
# that it writes, a copy onto the value and a draw from it are none of these (`_assigns_left_out`).
mutable struct _GivenAnew
    any::Bool
end
Base.push!(writes::_GivenAnew, ::Symbol) = writes
_kernel_assign!(writes::_GivenAnew, x::_Part) = (x.of === _TOLD && (writes.any = true); writes)
Base.@nospecializeinfer _kernel_name!(writes::_GivenAnew, s, ::Symbol, @nospecialize(x), anew::Bool) =
    anew ? _kernel_assign!(writes, x) : writes
# Whether a routine gives a name of the state `given` another state, as `inner = other` does. A write to a field and a copy onto
# it change the state that the name has.
mutable struct _GivenState
    given::NamedTuple
    any::Bool
end
Base.push!(writes::_GivenState, ::Symbol) = writes
Base.@nospecializeinfer _kernel_assign!(writes::_GivenState, @nospecialize(x)) = (x === writes.given && (writes.any = true); writes)
_kernel_assign!(writes::_GivenState, ::_Part) = writes
Base.@nospecializeinfer _kernel_renew!(writes::_GivenState, @nospecialize(x)) = _kernel_assign!(writes, x)
# What a routine can write, by the way it does: `anew` are the quantities of a name that a line gives another value, as in
# `d = (; low=1.0, high=2.0)`, and `into` those that it writes by any other line, as in `d.low = 1.0` (`_hold_renewed!`).
# Where a field is given another value, as in `k.a = (; b=1.0)`, that depends on what is asked for, `given`: the line gives
# `k.a` and `k.a.c` another value, and writes into `k`.
struct _WrittenHow
    anew::Set{Symbol}
    into::Set{Symbol}
    given::Any
end
Base.push!(writes::_WrittenHow, slot::Symbol) = (push!(writes.into, slot); writes)
Base.@nospecializeinfer _kernel_assign!(writes::_WrittenHow, @nospecialize(x)) =
    (_kernel_write!(_BesideDraws(writes.anew), x); writes)
_kernel_assign!(writes::_WrittenHow, x::_Part) = (_kernel_write!(_BesideDraws(writes.anew), x); writes)
Base.@nospecializeinfer _kernel_renew!(writes::_WrittenHow, @nospecialize(x)) =
    _has_value(x, writes.given) ? _kernel_assign!(writes, x) : (_kernel_write!(writes, x); writes)
# What the routine `of` does with one value that it is told as the argument `name`, here `_TOLD`, and that the caller has in a
# quantity: `into` has those of the two under whose name a line writes into the value, as `p[1] = 9.0`, `p .= q` and
# `copy!(p, q)` do, and `anew` those that any other write gives another value: `p = 2 .* p`, `s.a = s.a .+ 1` and
# `copy!(z, q)` for a field of `z`, and a draw, which moves the counter of its stream. A line that gives the name of another
# argument a value, or that of an argument in an update that the routine calls, does nothing to either: that argument gets a
# copy then (`_shares_array`).
struct _OneValue
    of::Any
    name::Symbol
    anew::Set{Symbol}
    into::Set{Symbol}
end
_OneValue(@nospecialize(of), name::Symbol) = _OneValue(of, name, Set{Symbol}(), Set{Symbol}())
Base.push!(writes::_OneValue, slot::Symbol) = (push!(writes.anew, slot); writes)
Base.@nospecializeinfer _kernel_fill!(writes::_OneValue, @nospecialize(x)) = (_kernel_write!(_BesideDraws(writes.into), x); writes)
Base.@nospecializeinfer _kernel_copied!(writes::_OneValue, s, @nospecialize(x)) =
    x isa Union{Symbol,_Part} ? _kernel_fill!(writes, x) : (_kernel_write!(writes, x); writes)
Base.@nospecializeinfer function _kernel_name!(writes::_OneValue, s, name::Symbol, @nospecialize(x), ::Bool)
    if _names_argument(s, name)
        _kernel_update(s) === writes.of && name === writes.name && push!(writes.anew, _TOLD)
    else
        _kernel_write!(writes, x)
    end
    writes
end
# Whether `x` is the value `given` or has it as a field, however deep.
Base.@nospecializeinfer _has_value(@nospecialize(x), @nospecialize(given)) = x === given ||
    x isa Union{Tuple,NamedTuple} && any(i -> _has_value(getfield(x, i), given), 1:nfields(x))
# Whether a routine can change anything, for a call that stands alone (`_kernel_alone`). A draw is a change, since it moves
# its stream. A text that changes something in one build is not to be refused in another, so these count too, whatever
# they come to in this build:
# - a point, where nothing may listen, and a routine that a builder opens to a layer;
# - a draw or the call of a routine in an arm that this build leaves out, as that of `if noise ... end` with `noise=false`
#   in `constants` (`_kernel_may_change!`). What such a call would change is not asked: the arm may name what this build
#   does not have. Where the build does not know the test, both arms are collected, and each call in them is asked;
# - a call of an update among the state's inputs that this build was given as `nothing` (`_NoUpdate`);
# - a call of a function given in `bindings` (`_kernel_calls!`).
mutable struct _Changes
    any::Bool
end
Base.push!(changes::_Changes, ::Symbol) = (changes.any = true; changes)
_may_draw!(changes::_Changes, ::Symbol) = push!(changes, _DRAWN_FROM)
_kernel_may_change!(writes) = (writes isa _Changes && (writes.any = true); nothing)
# `called` are the names that the text of a routine calls, and `handed` the plain names that it hands to a call. A function
# given in `bindings` runs each time the line runs. What it does besides its result the build does not see: it may print,
# or keep something. A kernel is pure, and so is any other function that an equation names. The text of an extension
# names nothing of `bindings`.
#
# A name that the routine assigns stands for no field while this is collected (`_formal_writes!`). No call can call its
# value, so a call of that name calls what the name is outside the routine, as in `double = double(a)`
# (`_kernel_called`). Handed to a call, the name is the routine's value.
Base.@nospecializeinfer function _kernel_calls!(writes, s, @nospecialize(called::Tuple), @nospecialize(handed::Tuple))
    writes isa _Changes && isnothing(s.reader) || return
    for name in _julia_names(called)
        actual = _kernel_ref(s,name)
        _is_outside_call(s,actual === () ? _kernel_named(s,name) : actual) && (writes.any = true)
    end
    for name in _julia_names(handed)
        _is_outside_call(s,_kernel_ref(s,name)) && (writes.any = true)
    end
end
_is_outside_call(s, @nospecialize(actual)) = actual isa Symbol && isdefined(s.bindings,actual) &&
    !(getfield(s.bindings,actual) isa Union{PureKernel,ReactiveKernels.KernelSpec,_KernelRoutine})
# The routines that a builder of this package opens to a layer. A state does not say that a builder opens one of its
# methods, so the name is asked.
const _OPEN_ROUTINES = (:turns,)
Base.@nospecializeinfer function _kernel_writes!(writes, s, @nospecialize(f), @nospecialize(args), @nospecialize(kws))
    writes isa _BesideDraws && _is_draw(f) && return
    writes isa _Changes && f.name in _OPEN_ROUTINES && return (writes.any = true; nothing)
    formals, _, handed = _kernel_formals(f, args, kws)
    _formal_writes!(writes, s, f, formals, handed)
end
# The same from the arguments by name, which it takes over, with the held states that the call handed on: the update
# of a state that is handed on writes what that state's update writes.
Base.@nospecializeinfer function _formal_writes!(writes, s, @nospecialize(f), formals::Dict{Symbol,Any},
        handed::Union{Nothing,Dict{Symbol,Any}})
    _stand_formals!(s, f, formals)
    _kernel_enter!(s, f)
    s.source.build.collecting += 1
    try
        f.writes!(_kernel_subscope(s, formals, handed), writes)
    finally
        s.source.build.collecting -= 1
        pop!(s.active)
    end
end
# What the names of the routine stand for while its writes are collected, beside the arguments that `formals` has.
Base.@nospecializeinfer function _stand_formals!(s, @nospecialize(f), formals::Dict{Symbol,Any})
    # These locals cannot designate any caller-visible field, even if the
    # caller owns a field with the same name.
    for n in _julia_names(f.locals)
        formals[n] = ()
    end
    # An argument left out stands for no field, unless its default names a named tuple (`_named_default`), a value of which
    # the build knows nothing (`_unknown_default`), or another value with fields (`_fielded_default`).
    for n in _julia_names(fieldnames(typeof(f.defaults)))
        haskey(formals, n) && continue
        # It is `nothing`, which decides what the text asks about it.
        getfield(f.defaults, n) isa _NothingDefault && (formals[n] = _Built(nothing); continue)
        named = _named_default(s, f, formals, n, true)
        isnothing(named) && (named = _unknown_default(s, f, formals, n, true))
        isnothing(named) && (named = _fielded_default(s, f, formals, n, true))
        formals[n] = isnothing(named) ? () : named
    end
    formals
end
# `f` is among the updates being inlined from here until its caller takes it off `s.active`, which it does in
# a `finally` around the part of the routine it runs. The caller runs that part itself: handed over as a
# closure, it would hold the routine, and a closure is of a type of its own for each type it holds.
Base.@nospecializeinfer function _kernel_enter!(s, @nospecialize(f))
    for g in s.active
        g === f && throw(ArgumentError(
            "$(f.name) calls itself; an update cannot recurse, so write it as a loop over an explicit stack"))
    end
    push!(s.active, f)
    nothing
end

# Julia computes the default of an argument with the arguments declared before it: the positional ones from left to
# right, then those after the `;`. An argument declared after it is what its name means outside the call, whether
# the call gives it or leaves it out. These are the arguments of `f` that are declared after `name`.
Base.@nospecializeinfer function _declared_after(@nospecialize(f), name::Symbol)
    order = Symbol[_julia_names(f.positional); _julia_names(f.keywords)]
    at = findfirst(==(name), order)
    isnothing(at) ? Symbol[] : order[at+1:end]
end
# Whether the name `k` means something where no argument of an update has it: a record or a field of the state, a
# state that it holds, one of its methods, a name of `constants` or of `bindings`, an input or a quantity of the
# method, or a name that one of its texts assigns.
function _kernel_known_outside(s, k::Symbol)
    ctx = s.source
    haskey(s.records, k) || haskey(s.members, k) || isdefined(s.groups, k) || isdefined(s.methods, k) ||
        isdefined(s.constants, k) || isdefined(s.bindings, k) || k in ctx.entries || _declared(ctx, k) ||
        haskey(ctx.types, k) || k in ctx.build.assigned || (!isnothing(ctx.layouts) && haskey(ctx.layouts.values, k))
end
# The text of the default of `n`, an argument of the update `routine`, names `later`, arguments declared after `n`
# (`_kr_later`). They are taken out of the scope `s` while that default is built (`_kr_before`), so that each is what
# its name means outside the call, also where the call gives it. What they stood for is returned, for
# `_kernel_show_later!`. A name that means nothing outside the call is refused: Julia stops at it with `UndefVarError`.
# `called` are the later arguments that the text only calls, as `length` in `n = length(x)`. They are taken out of the
# scope too, so that a call finds the update or the function of `bindings` that the name is outside the call. None is
# refused here: a name that is neither is Julia's function of that name, which the scope does not know, and a name
# that is nothing at all is refused where the call is built, or by Julia. For that refusal the build notes each of
# them with the update, the argument and the arguments of this scope (`_called_later_said`), and what was noted
# for the name before is returned with what the names stood for.
function _kernel_hide_later!(s, routine::Symbol, n::Symbol, later::Tuple, called::Tuple)
    hidden, noted = Dict{Symbol,Any}(), s.source.build.called_later
    before = Dict{Symbol,Any}(k => get(noted, k, nothing) for k in _julia_names(called))
    for k in _julia_names(called)
        haskey(s.arguments, k) && (hidden[k] = pop!(s.arguments, k))
        noted[k] = (routine, n, s.arguments)
    end
    for k in _julia_names(later)
        haskey(s.arguments, k) && (hidden[k] = pop!(s.arguments, k))
        _kernel_known_outside(s, k) && continue
        _kernel_show_later!(s, (hidden, before))
        throw(ArgumentError("the default of `$n` in `$routine` names `$k`, an argument declared after `$n`. A default sees " *
            "only the arguments declared before it, as in Julia, and `$k` is nothing outside the call: no field of the " *
            "state, and no name of `constants` or of `bindings`. Declare `$k` before `$n`, or compute the value in the body"))
    end
    hidden, before
end
function _kernel_show_later!(s, taken::Tuple{Dict{Symbol,Any},Dict{Symbol,Any}})
    hidden, before = taken
    merge!(s.arguments, hidden)
    noted = s.source.build.called_later
    for (k, was) in before
        isnothing(was) ? delete!(noted, k) : (noted[k] = was)
    end
    nothing
end
# What a refusal says of a call of `name` that finds no update, where `name` is an argument of the update whose
# default makes the call, declared after that default (`_kernel_hide_later!`). The call may hand an update over under
# the name, and the default does not see it: Julia stops there with `UndefVarError`. `nothing` for a call in any other
# text, also in that of an update which the default calls.
function _called_later_said(s, name::Symbol)
    noted = get(s.source.build.called_later, name, nothing)
    isnothing(noted) && return nothing
    routine, n, arguments = noted
    arguments === s.arguments || return nothing
    "the default of `$n` in `$routine` calls `$name`, an argument declared after `$n`. A default sees only the arguments " *
        "declared before it, as in Julia, and no update `$name` is defined outside the call: none of the state, and none " *
        "with `@kernel` before this kernel. Declare `$name` before `$n`, or make the call in the body"
end

# The default of an argument that is a name, as in `noisy(; r=rng) = randn(r)`: `root` and the fields `path` read of
# it. `build` is the assignment that gives the argument a copy, as every default is (`_kr_routine`).
struct _NothingDefault <: Function     # the default is `nothing`
    build::Function
end
(d::_NothingDefault)(scope) = d.build(scope)
struct _NamedDefault <: Function
    root::Symbol
    path::Tuple{Vararg{Symbol}}
    build::Function
end
(d::_NamedDefault)(scope) = d.build(scope)
function _default_path(x)
    path = Symbol[]
    while x isa Expr
        pushfirst!(path, x.args[2].value)
        x = first(x.args)
    end
    x, Tuple(path)
end
# What such a default names, where the call leaves the argument `name` out, or `nothing`. `formals` are the arguments that
# have a value by then.
Base.@nospecializeinfer function _default_names(s, @nospecialize(f), formals::Dict{Symbol,Any}, name::Symbol, peek::Bool)
    default = getfield(f.defaults, name)
    default isa _NamedDefault || return nothing
    root = default.root
    # An argument declared after `name` is no argument for this default (`_declared_after`): the root is then what the
    # name means outside the call, also where the call gives the later argument. Where it means nothing there, the
    # default is none of these, and its assignment is refused where it is built (`_kernel_hide_later!`).
    later = root in _declared_after(f, name)
    later && !_kernel_known_outside(s, root) && return nothing
    later || haskey(formals, root) || root ∉ _julia_names(f.positional) && root ∉ _julia_names(f.keywords) || return nothing
    # A state that another holds is none (below), and what is read of an argument here is the same whichever state it
    # is taken for, so the states that the call handed on are not asked.
    scope = _kernel_subscope(s, later ? Dict{Symbol,Any}(k => v for (k, v) in formals if k !== root) : formals, nothing)
    x = _kernel_ref(scope, root)
    for field in default.path
        of, x = x, peek ? _kernel_peek(scope, x, field) : _kernel_field(scope, x, field)
        # A field of a quantity of which the build knows nothing, and that no line has read yet: what is written there is
        # written to the quantity.
        x === () && of isa Symbol && (x = _Part(of, Any))
    end
    x
end
# The named tuple among these. A state that another one holds is none: its copy is a state of its own.
Base.@nospecializeinfer function _named_default(s, @nospecialize(f), formals::Dict{Symbol,Any}, name::Symbol, peek::Bool)
    x = _default_names(s, f, formals, name, peek)
    x isa NamedTuple && return isnothing(_kernel_held(s, x)) ? x : nothing
    x isa Union{Symbol,_Part} && x !== :self && !isnothing(_whole_type(s.source, x; spare=true)) ? x : nothing
end
# The quantity among these of which the build knows nothing, or `nothing`. Where the routine writes a field of it under the
# argument's name, the argument is that quantity, as where the call gives it, and a method without `!` is refused
# (`_check_changes_nothing`). Where it writes none, the argument has a copy (`_hands_unknown!`), and a line of an update
# that gives it a named tuple is refused (`_check_told_unknown`): with `hints` for the quantity the same line is built
# (`_hold_given!`). A method of a state without `!` has the names that it assigns to itself, and changes nothing by that.
# With `peek`, while what an update can write is collected, it is the mark of such a value (`_Unheld`, `_Asked`).
Base.@nospecializeinfer function _unknown_default(s, @nospecialize(f), formals::Dict{Symbol,Any}, name::Symbol, peek::Bool)
    name ∉ something(f.own, ()) || return nothing
    x = _default_names(s, f, formals, name, peek)
    x isa _Part && return isconcretetype(x.type) || x.type === _Fielded ? nothing :
        _Part(x.of, x.of === _TOLD ? _Asked : _Unheld, x.way)
    x isa Symbol && x !== :self && _declared(s.source, x) && _unknown_value(s.source, x) || return nothing
    peek ? _Part(x, _Unheld) : x
end
# The quantity among these that holds a value with fields which is no named tuple (`_other_fields`), or `nothing`. Where the
# routine writes a field of it under the argument's name, the argument is that quantity, and else it has a copy. With `peek`
# it is the mark of such a value (`_Fielded`).
Base.@nospecializeinfer function _fielded_default(s, @nospecialize(f), formals::Dict{Symbol,Any}, name::Symbol, peek::Bool)
    x = _default_names(s, f, formals, name, peek)
    x isa _Part && return x.type === _Fielded || _other_fields(x.type) ? _Part(x.of, _Fielded, x.way) : nothing
    x isa Symbol && x !== :self && _other_fields(s.source, x) || return nothing
    peek ? _Part(x, _Fielded) : x
end
# Whether the update writes the named tuple `value`, which it is told as `name`, under that name: a field of it, the
# whole of it, or by a draw from it, itself or in a call that it hands the name to. What it writes is collected once
# more, with parts of a name in the place of `value` that nothing else has. Where it draws from a field of which the
# build knows nothing, the equations are asked whether that is a stream, and what it writes is collected again.
Base.@nospecializeinfer function _writes_told(s, @nospecialize(f), formals::Dict{Symbol,Any},
        handed::Union{Nothing,Dict{Symbol,Any}}, name::Symbol, @nospecialize(value))
    stand(@nospecialize(x)) = _Part(_TOLD, something(_whole_type(s.source, x; spare=true), Any))
    for asked in (false, true)
        told, writes = copy(formals), Set{Symbol}()
        # A field that no line has read yet is a part itself (`_kernel_peek`), and no record of parts.
        told[name] = value isa _Part ? stand(value) : _map_record(stand, value)
        _formal_writes!(writes, s, f, told, handed)
        _TOLD in writes && return true
        !asked && _DRAWN_FROM in writes && value isa NamedTuple || return false
        found = false
        for slot in _record_slots(value)
            found |= _unknown_value(s.source, slot) && _ask_fields!(s.source, slot)
        end
        found || return false
    end
    false
end
# Whether the update gives another value to a name that the call left out and whose default names the argument `name`, as
# `r = (; mu=5.0)` in `u!(q; r=q)`. `formals` are the arguments of the call. Such a line changes what `r` is, and not `q`.
Base.@nospecializeinfer function _assigns_left_out(s, @nospecialize(f), formals::Dict{Symbol,Any},
        handed::Union{Nothing,Dict{Symbol,Any}}, name::Symbol, slot::Symbol)
    _kernel_left_out(f, formals) || return false
    told, writes = copy(formals), _GivenAnew(false)
    told[name] = _Part(_TOLD, something(_whole_type(s.source, slot; spare=true), _Asked))
    _stand_formals!(s, f, told)
    # Only the names that the call left out stand for it here. A line that gives `name` itself another value is asked about
    # with the other writes.
    told[name] = slot
    _formal_writes!(writes, s, f, told, handed)
    writes.any
end
Base.@nospecializeinfer function _kernel_left_out(@nospecialize(f), formals::Dict{Symbol,Any})
    for n in _julia_names(fieldnames(typeof(f.defaults)))
        haskey(formals, n) || return true
    end
    false
end
# What nothing else has the name of: a value that is asked for by the name under which a routine is told it.
const _TOLD = Symbol("#told")
# Whether the argument `name` of the update `f` is the caller's array `slot` itself. In Julia it always is, and a line that
# writes into the array, as `p[1] = 9.0`, `p .= q` or `copy!(p, q)`, writes the one array under both names. So the
# argument stands for the quantity where a line of the update, or of one that it calls, writes into the array under
# either name, or under that of another argument with the same array.
# It does not where a line gives one of the two names another value: from there on they are two arrays, and the argument
# has a copy. The walk over the finished method refuses a line that reads the one and has missed a write into the other
# (`_writes_under_two_names`). Nor does it stand for what an equation gives, which follows its inputs: in Julia the
# argument is the array from before, and a write into it is lost where the equation runs again.
# Only an array has lines that write into it, so a number always has its copy, as `rng.counter` has before a draw. What a
# `copy!` writes may be a named tuple of which the build knows nothing yet: the write is the caller's for that too.
Base.@nospecializeinfer function _shares_array(s, @nospecialize(f), formals::Dict{Symbol,Any},
        handed::Union{Nothing,Dict{Symbol,Any}}, name::Symbol, slot::Symbol)
    _declared(s.source, slot) && !_is_root(s.source, slot) && return false
    told, writes = copy(formals), _OneValue(f, name)
    told[name] = _Part(_TOLD, Any)
    _formal_writes!(writes, s, f, told, handed)
    (_TOLD in writes.into || slot in writes.into) && _TOLD ∉ writes.anew && slot ∉ writes.anew
end
# How the routine writes a value of which the build knows nothing, which it is told as `name`, under that name, itself or
# in a call that it hands the name to: `:field` where it writes a field, `:copied` where it writes none and copies onto the
# whole of it, `:drawn` where it does neither and draws from it, and else `nothing`. `r = 2 * r` and `r[1] = 0.0` are for a
# number and an array, of which an update has a copy.
Base.@nospecializeinfer function _writes_unknown(s, @nospecialize(f), formals::Dict{Symbol,Any},
        handed::Union{Nothing,Dict{Symbol,Any}}, name::Symbol)
    told, writes = copy(formals), Set{Symbol}()
    told[name] = _Part(_TOLD, _Asked)
    _formal_writes!(writes, s, f, told, handed)
    _TOLD in writes ? :field : _COPIED_ONTO in writes ? :copied : _DRAWN_FROM in writes ? :drawn : nothing
end
# Whether the argument `name` is the value in `slot` itself, of which the build knows nothing, and no copy: a write under
# the name can be one to a named tuple, and that is the caller's. A line that writes a field shows that the value has
# fields. For `copy!(name, ...)` and for a draw from it the equations are asked once more (`_ask_fields!`). Where they do
# not say what the value is, the update has a copy, as it has of an array. For `copy!` the end of the build knows whether
# that was right (`_check_copied_onto`). A draw from the copy is refused where it is built (`_check_unsure_draw`), and the
# build can leave out the arm that it stands in.
Base.@nospecializeinfer function _hands_unknown!(s, @nospecialize(f), formals::Dict{Symbol,Any},
        handed::Union{Nothing,Dict{Symbol,Any}}, name::Symbol, slot::Symbol)
    how = _writes_unknown(s, f, formals, handed, name)
    how in (:copied, :drawn) || return how === :field
    # A copy onto a part of it can be one onto an array, so it is asked again with the fields.
    _ask_fields!(s.source, slot) && return _writes_told(s, f, formals, handed, name, slot)
    # Nobody else holds what the call itself made, but for a default that names the argument which was given it.
    how === :drawn || isnothing(s.source.layouts) || haskey(formals, name) && _made_by_call(s.source.build.frame, slot) ||
        push!(s.source.layouts.copied, (slot, f.name, name, :copied))
    false
end

# Whether a write to one of `writes` changes the value of `name`. `whole` says which quantities are a field of a named
# tuple held as one value (`_wholes`). A write to such a field changes the named tuple and what is computed from the
# whole of it, and not its other fields.
_kernel_affected(ctx, name, writes, whole=nothing) = !isnothing(_changed_by(ctx, name, writes, whole))
# The quantity whose write that is: `name` itself, or one from which it follows. `nothing` where no write changes it.
function _changed_by(ctx, name, writes, whole=nothing)
    partly = isnothing(whole) ? Set{Symbol}() : _partly_written(whole, writes)
    name in partly && return name
    pending, seen = [name], Set{Symbol}()
    while !isempty(pending)
        slot = pop!(pending)
        slot in writes && return slot
        slot in seen && continue
        push!(seen,slot)
        haskey(ctx.index,slot) || continue
        for n in ctx.quantities[ctx.index[slot]].dependencies
            n in partly && get(whole, slot, nothing) !== n && return n
            push!(pending, n)
        end
    end
    nothing
end

# A member's update runs in the member's scope, on the arguments after the member.
Base.@nospecializeinfer function _kernel_expand(s, @nospecialize(f::_MemberMethod), @nospecialize(args), @nospecialize(kws))
    given, named = _kernel_handed(s, Base.tail(args)), _kernel_handed(s, kws)
    # Said without a closure: Julia compiles one that holds the routine again for each routine.
    isnothing(f.scope.reader) && return _kernel_expand(f.scope, f.routine, given, named)
    # A state whose text is read as an extension's writes its own in an update (kernel_extensions.jl).
    _asked_twice(writes -> _check_update(s, f, writes.slots), () -> _kernel_expand(f.scope, f.routine, given, named),
        writes -> _kernel_writes!(writes, f.scope, f.routine, given, named))
end
Base.@nospecializeinfer _kernel_writes!(writes, s, @nospecialize(f::_MemberMethod), @nospecialize(args), @nospecialize(kws)) =
    _kernel_writes!(writes, f.scope, f.routine, _kernel_handed(s, Base.tail(args)), _kernel_handed(s, kws))
# A given update runs in its holder's scope, on all the arguments. The state that calls it and hands itself
# whole, as in `observe!(__self__)`, is that state in the update's text: in the holder's scope `:self` would
# be the holder (`_kernel_handed`).
Base.@nospecializeinfer _kernel_expand(s, @nospecialize(f::_GivenMethod), @nospecialize(args), @nospecialize(kws)) =
    _kernel_expand(f.scope, f.routine, _kernel_handed(s, args), _kernel_handed(s, kws))
Base.@nospecializeinfer _kernel_writes!(writes, s, @nospecialize(f::_GivenMethod), @nospecialize(args), @nospecialize(kws)) =
    _kernel_writes!(writes, f.scope, f.routine, _kernel_handed(s, args), _kernel_handed(s, kws))
Base.@nospecializeinfer _kernel_writes!(writes, s, f::_NoUpdate, @nospecialize(args), @nospecialize(kws)) =
    _kernel_may_change!(writes)
# The arguments of a call of a held state's update, as that state's text takes them, the inputs that a
# state is given where it is held, and the arguments of a call of an update that a holder gave to the state
# that makes the call. `s` is the scope of the text that makes the call or holds the state.
# The state of that text, handed whole, is `:self` there, and in the held state's scope `:self` would be the
# held state, and `whole.n` in the update the held state's own `n`. It is the caller's `n` (`_KernelWhole`).
# The record is walked by its fields, as everywhere in this file.
Base.@nospecializeinfer function _kernel_handed(s, @nospecialize(given::Union{Tuple,NamedTuple}))
    whole = false
    for i in 1:nfields(given)
        whole |= getfield(given, i) === :self
    end
    whole || return given
    values = Tuple(Any[getfield(given, i) === :self ? _KernelWhole(s) : getfield(given, i) for i in 1:nfields(given)])
    given isa NamedTuple ? NamedTuple{fieldnames(typeof(given))}(values) : values
end
_kernel_routine(@nospecialize(f::_KernelRoutine)) = f
_kernel_routine(@nospecialize(f::_MemberMethod)) = f.routine
_kernel_routine(@nospecialize(f::_GivenMethod)) = f.routine
_kernel_routine(f::_NoUpdate) = throw(ArgumentError("the state was given no update `$(f.name)` here, so the call returns " *
    "no value; " * (f.held ? "give it one where the state is held" :
    "bind one where the state is compiled, as in `bindings=(; $(f.name) = ...)`")))

# What a refusal says for the quantity of the name `name` of the routine `update`, whose names from the lowering
# are `made` (`_KernelRoutine.made`, `_said_name`).
# - A name that the author wrote is that name.
# - A result that the text drops has the name `dropped` from the lowering, and `_` in the text.
# - Any other name is the lowering's, for a value that has no name in the text. It is said by its expression, and
#   where that has no text of one line (`_made_text`), as a value that the routine computes.
# `made` has another type for each routine, and nothing here is worth compiling once for each.
function _said_local(update::Symbol, @nospecialize(made::Tuple), name::Symbol)
    at = findfirst(m -> first(m) === name, made)
    isnothing(at) && return name
    occursin(r"^dropped(_[0-9]+)?$", String(name)) && return :_
    text = last(made[at])
    text isa Symbol && return text    # a name declared by `local`
    isnothing(text) ? "a value that `$update` computes" : "the value of `$text` in `$update`"
end
# The value of an argument that the build holds across the call, or that a default gave where the call left the
# argument out: the text has the argument's name alone, and no name for the copy.
_said_argument(update::Symbol, name::Symbol) = "the argument `$name` of `$update`"

# An argument that is given a name of `constants` holding a `Symbol` or `nothing` is told that value, as it is told one of a
# table (`_bind_tables!`). No quantity of the run can hold it. A number stays the name of the quantity that holds it.
function _tell_fixed!(s, formals::Dict{Symbol,Any})
    for name in collect(keys(formals))
        given = formals[name]
        given isa Symbol && given !== :self || continue
        value = _constant_value(s, given)
        value isa Union{Symbol,Nothing} && (formals[name] = _Built(value))
    end
end
# The copy that holds the value argument `name` of `f`, bound to `slot`, across a call.
function _kernel_hold(s, @nospecialize(f::_KernelRoutine), prefix, name, slot)
    saved = Symbol(prefix, :arg_, name)
    s.source.build.said[saved] = _said_argument(f.name, name)
    _same_type!(s.source,saved,slot)
    known = s.source.build.frame.values
    haskey(known,slot) && (known[saved] = known[slot])
    _kernel_told!(s, f, name, slot, _source_copy(s.source,saved,slot)::Assign)
end

Base.@nospecializeinfer function _kernel_expand(s, @nospecialize(f::_KernelRoutine), @nospecialize(args), @nospecialize(kws))
    formals, order, handed = _kernel_formals(f, args, kws)
    _tell_fixed!(s, formals)
    # `noisy(; r=rng) = randn(r)`: where the update writes the named tuple that the default names, leaving the argument
    # out is giving it that name. Otherwise it gets a copy, as from every default (`_kernel_expanded`).
    # A method without `!` that assigns the name is given it too, and is refused as with the argument written out
    # (`_check_own_argument`): the name is the method's own, which stands for nothing where its writes are collected
    # (`_formal_writes!`), so `_writes_told` does not see a draw from it.
    # The same where the build knows nothing of what the default names, and the routine writes a field of it or copies
    # onto it (`_hands_unknown!`). That is not asked where the example of an input that shares its name has it handed
    # over here. Else an update is told it as with the argument written out (`_check_told_unknown`), also in that case.
    unknown = Dict{Symbol,Symbol}()
    # What each argument is at the call. For one that the call leaves out and that gets a copy, it is what its default
    # names: a later default can name that argument, as in `kick!(; q=made, r=q)`, and `r` is told `made` too. Whether an
    # argument is handed over does not follow from this. The first one was asked with what is written under the second. A
    # state is not among them: the copy of one that another state holds is a state of its own.
    # `unknown_in` has what the build knows nothing of in each that gets a copy. It is taken here, where that is decided: a
    # default that is built before the copy can say more (`_keep_unsure_default!`).
    told, unknown_in = copy(formals), Dict{Symbol,Any}()
    # `called` has the arguments of the call alone. Whether the update writes one of them is asked with these (`itself`
    # below), so that an argument left out whose default names it, as `r` of `kick!(q; r=q)`, is that argument there, and a
    # write under `r` is one to `q`. Once `r` stands for the caller's value, the build does not see that any more. Where the
    # update has a line `r = ...`, it is asked with `formals`: that line writes the caller's value, and `q` has the value of
    # the call, as in Julia.
    called = copy(formals)
    # The arguments that are the caller's array itself (`_shares_array`).
    arrays = Set{Symbol}()
    for name in _julia_names(fieldnames(typeof(f.defaults)))
        haskey(formals, name) && continue
        value = _unknown_default(s, f, formals, name, false)
        # For a name that a line gives another value, the default can also name an argument that the call leaves out as well, as
        # `r` of `u!(; q=z, r=q)`: a write to `r` before that line is one to `z` (`_hold_given!`).
        asked = name in f.assigned ? told : formals
        named = _named_default(s, f, asked, name, true)
        hands = isnothing(named) && !isnothing(value) && _hands_unknown!(s, f, formals, handed, name, value)
        # Another value with fields, as a Cholesky factor, is handed over where the routine writes a field of it.
        other = isnothing(named) && isnothing(value) ? _fielded_default(s, f, formals, name, false) : nothing
        isnothing(value) || (unknown[name] = value)
        # A line that gives the name another value leaves what the default names as it is (`_hold_given!`).
        isnothing(named) || !(name in f.assigned || _writes_told(s, f, formals, handed, name, named)) ||
            (formals[name] = _named_default(s, f, asked, name, false))
        haskey(formals, name) || !hands || (formals[name] = value)
        haskey(formals, name) || isnothing(other) || _writes_unknown(s, f, formals, handed, name) !== :field ||
            (formals[name] = unknown[name] = other)
        haskey(formals, name) && (told[name] = formals[name]; continue)
        given = _default_names(s, f, told, name, false)
        # `use!(; p=w)` and `use!(w; p=w)`, where the default of `p` names an array and the update writes into it.
        if isnothing(named) && isnothing(value) && isnothing(other) && given isa Symbol && given !== :self &&
                !isdefined(s.constants, given) && !_kernel_is_function(s, given) && name ∉ f.locals &&
                _shares_array(s, f, formals, handed, name, given)
            formals[name] = told[name] = given
            push!(arrays, name)
            continue
        end
        isnothing(given) || given === () || given === :self || given isa NamedTuple && !isnothing(_kernel_held(s, given)) ||
            (told[name] = given)
        # A method without `!` that assigns the name has the whole of it to itself (`_keep_owned!`).
        parts = name in something(f.own, ()) ? nothing : _unknown_parts(s, given)
        isnothing(parts) && continue
        unknown_in[name] = parts
        parts isa Symbol && (unknown[name] = parts)
    end
    prefix = Symbol("#", f.name, "_", length(s.source.index) + 1, "_")
    # What stands behind the prefix is a name of the update's text, for the words of a refusal (`_text_name`).
    push!(s.source.build.starts, String(prefix) => f.name)
    prelude = MethodInstruction[]
    mine = _hold_given!(prelude, s, f, formals, handed, prefix)
    # Passing a structured receiver preserves its reactive fields. For every
    # ordinary value argument, evaluate it now and hold it across the call
    # if the method can overwrite the field or invalidate any of its inputs.
    # An argument that only the first statement reads is read before the body
    # writes anything, so it needs no hold unless a default writes first.
    # A function of `bindings` has no value to hold. A value of the method that
    # has the name of one is held like any other (`_kernel_is_function`).
    # A named tuple that stands as one value is handed over as a record is if the
    # method writes it under the name of the argument: the write is the caller's,
    # however the build holds the value, and also where it knows no fields of it
    # and the method writes one or copies onto it (`_hands_unknown!`). One that the
    # method changes by another way only is held, and stays the value of the call.
    byvalue = [n for n in order if formals[n] isa Symbol && formals[n] !== :self]
    read_first = Tuple{Symbol,Symbol,Int}[]
    # What the caller holds under each of them, before the value is held in a copy across the call.
    callers = Dict{Symbol,Symbol}()
    owns, again, writes = !isnothing(f.own), nothing, nothing
    if owns || !isempty(byvalue)
        writes = _Writes()
        _formal_writes!(writes,s,f,copy(formals),handed)
        owns && _check_changes_nothing(s, f, writes.slots, formals, args, kws)
        # What it may write is known once its body is built.
        owns && !isempty(writes.open) && (again = copy(formals))
        whole, changed = _wholes(s.source), union(writes.slots, writes.open)
        for name in byvalue
            slot = formals[name]::Symbol
            _kernel_is_function(s,slot) && continue
            if isdefined(s.constants,slot)
                value = getfield(s.constants,slot)
                # A number of `constants` is not set here: the call can stand in a branch that the run does not take.
                if value isa Union{Bool,Integer} && !isnothing(s.source.layouts)
                    _read_quantity(s,slot)
                else
                    push!(prelude,_source_literal(s.source,slot,value))
                end
                continue
            end
            callers[name] = slot
            if name in f.locals     # its private binding is initialized below
                # It starts with a copy. Every write of a field into the copy is refused and every draw from it, also of a
                # value that the build knows (`_keep_owned!`): a Cholesky factor has fields and is no named tuple. A free
                # update refuses a line that gives the copy a named tuple as well (`_check_unsure`).
                _made_by_call(s.source.build.frame,slot) && continue
                _keep_owned!(s, f, name, Symbol(prefix,name), slot, isnothing(f.own) ? :told : :own)
                isnothing(f.own) && _unknown_value(s.source,slot) && _keep_unsure!(s, Symbol(prefix,name), slot)
                continue
            end
            # `use!(w, step!())` holds `w` before the step, and an array in a copy (`_kernel_keeps`). The step leaves the array
            # alone, or the build has refused it (`_kernel_beside`). So where the update writes into the array, it is given
            # the one that was held, and not the copy.
            held = get(s.source.build.frame.copies, slot, slot)
            if held !== slot && isnothing(_whole_type(s.source, held; spare=true)) &&
                    _shares_array(s, f, formals, handed, name, held)
                slot = formals[name] = callers[name] = held
                push!(changed, slot)
            end
            # What the value is, is asked only where the method changes it: an answer by the example of an input has to
            # be true at the end of the build (`_check_told`).
            affected = _kernel_affected(s.source,slot,changed,whole)
            known = affected && !isnothing(_whole_type(s.source,slot; spare=true))
            unsure = affected && !known && _unknown_value(s.source,slot)
            # A value with fields that is no named tuple, as a Cholesky factor, is handed over where the update writes a
            # field of it under the argument's name, also one that no line has read before: that write is the caller's too.
            parted = affected && !known && !unsure &&
                (_other_fields(s.source,slot) || slot in _partly_written(whole,changed))
            shared = affected && !known && !parted && _shares_array(s,f,formals,handed,name,slot)
            shared && push!(arrays, name)
            asked = affected && _assigns_left_out(s,f,called,handed,name,slot) ? formals : called
            itself = shared || affected && (known ? _writes_told(s,f,asked,handed,name,slot) :
                unsure ? _hands_unknown!(s,f,asked,handed,name,slot) :
                parted && _writes_unknown(s,f,asked,handed,name) === :field)
            itself && _check_held_copy(s, f, name, slot)
            if !affected || itself
                # The number of a round has its value already (`_enter_round!`).
                slot in s.source.build.rounds || push!(prelude, Materialize(slot))
            elseif name in f.read_first
                push!(prelude, Materialize(slot))
                push!(read_first, (name, slot, length(prelude)))
            else
                push!(prelude, _kernel_hold(s, f, prefix, name, slot))
                formals[name] = _told_copy(last(prelude))
                unsure && !_made_by_call(s.source.build.frame,slot) && _keep_unsure!(s, formals[name], slot)
            end
        end
    end
    _hold_renewed!(prelude, s, f, formals, handed, prefix, writes)

    # What the build knows of an argument it knows in the update too. A
    # condition or a loop of the run around this call is not one inside it.
    facts = s.source.build
    outer = facts.frame
    frame = _BuildFrame(facts.depth)
    union!(frame.arrays, arrays)
    merge!(frame.mine, mine)
    frame.call = occursin(String(f.name), facts.call) ? facts.call : String(f.name)
    facts.call = ""
    # What the call itself made is no value of the caller's: the syntax pass holds it under a name of its own, which
    # the caller's frame knows (`_kernel_made!`), and nobody else has it. Its name in the routine is not told, so it
    # takes any named tuple (`_made_anew`). An update is told which of its other arguments are a caller's quantity. Where
    # two arguments stand for it, as `p` and `a` of `act!(p; a=p)`, each is told: a line that gives one of them another
    # value would write what the other one reads.
    for name in keys(formals)
        # That copy is the update's own, and a line gives the name any value.
        haskey(mine, name) && continue
        # What the caller holds, where the value is held in a copy across the call.
        given = get(callers, name, formals[name])
        given isa Symbol && haskey(facts.said, given) && get!(facts.handed_as, given, (name, f.name))
        if given isa Union{Symbol,NamedTuple} && _made_by_call(outer, given) && !_shared_argument(s, formals, name)
            frame.ofcall[name] = nothing
        else
            frame.told[name] = haskey(called, name)
            given isa Symbol && haskey(callers, name) && endswith(String(f.name), '!') && (frame.callers[name] = given)
        end
    end
    endswith(String(f.name), '!') && merge!(frame.callers, unknown)
    for x in values(formals)
        _kernel_known!(frame, outer, x)
    end
    facts.frame = frame
    built = try
        _kernel_expanded(s, f, formals, told, unknown_in, handed, prefix, prelude, read_first, order)
    finally
        facts.frame = outer
    end
    # A line of a method without `!` can have found the fields of a value that an update writes after it, and then the
    # method changes the value, as it does with `hints`.
    if !isnothing(again)
        writes = _Writes()
        _formal_writes!(writes, s, f, copy(again), handed)
        _check_changes_nothing(s, f, writes.slots, again, args, kws)
    end
    built
end
# An argument that holds a named tuple or a stream stands for the caller's quantities themselves, since a write to a field
# under the argument's name is the caller's too. Where a line gives the name another value, as `a = (; low=1.0)`, `a` is the
# new value from there on, in Julia, and the caller's stays as it is. So such an argument gets a copy of what the call gave,
# which is the update's own. Until that line, a write to a field and a draw are still the caller's, and the copy would take
# them: they are refused wherever the run can come to them without the line (`_keep_owned!`, `_own_given!`).
# A state that another state holds has equations, and is no value to copy: there the line is refused (`_check_state_argument`).
# Nobody else holds what the call itself made.
Base.@nospecializeinfer function _hold_given!(prelude, s, @nospecialize(f), formals::Dict{Symbol,Any},
        handed::Union{Nothing,Dict{Symbol,Any}}, prefix::Symbol)
    mine = Dict{Symbol,Bool}()
    for name in _julia_names(f.assigned)
        given = get(formals, name, nothing)
        if given isa Symbol
            (given === :self || isdefined(s.constants, given) || _kernel_is_function(s, given)) && continue
            # The example of an input that has only the name in common can have fewer fields than the value, and the copy would
            # lose the others. Without the fields, the line is refused (`_check_told_unknown`), and the words advise `hints`. For
            # the name of an input they cannot say the fields of another value, so the equations of the value are asked below.
            isnothing(_whole_type(s.source, given)) && !_named_as_input(s.source, given) && continue
        else
            given isa NamedTuple && isnothing(_kernel_held(s, given)) && !_holds_state(s, given) || continue
        end
        made = _made_by_call(s.source.build.frame, given)
        made && !_shared_argument(s, formals, name) && continue
        # A line in an arm that the build leaves out gives the name nothing. A name that the update has to itself has a copy
        # in any case.
        name in f.locals || _gives_anew(s, f, formals, handed, name) || continue
        given isa Symbol && isnothing(_whole_type(s.source, given)) && !_ask_fields!(s.source, given) && continue
        given isa Symbol && (given = _parts!(s.source, given))
        saved = Symbol(prefix, :arg_, name)
        s.source.build.said[saved] = _said_argument(f.name, name)
        held = _clone_record!(s, saved, given, true)
        line, slots = _kernel_copy_record(s, held, given), _record_slots(held)
        # Until a line gives the name its new value, the two are one value in Julia, and an array of the old one can be a field
        # of the new one, as in `a = (; a..., s=0.0)`. So the copy has the mark of a line that gives a second name.
        push!(prelude, isnothing(s.source.layouts) ? line :
            _name_line!(s, line, Any[given], [String(name)], [""], [slots], slots, ""; told=f.name))
        foreach(slot -> _keep_owned!(s, f, name, slot, slot, :anew), slots)
        formals[name] = held
        mine[name] = !made
    end
    mine
end
# Whether an input has the name of the value in the quantity `x`, which is another one.
_named_as_input(ctx, x::Symbol) = !isnothing(ctx.layouts) && haskey(ctx.layouts.spares, x) && first(ctx.layouts.spares[x]) in ctx.entries
# Whether a line of `f` gives the name of its argument `name` another value in this build.
Base.@nospecializeinfer function _gives_anew(s, @nospecialize(f), formals::Dict{Symbol,Any},
        handed::Union{Nothing,Dict{Symbol,Any}}, name::Symbol)
    writes = _OneValue(f, name)
    _formal_writes!(writes, s, f, copy(formals), handed)
    _TOLD in writes.anew
end
# An argument that holds a named tuple stands for the caller's quantities themselves, since a write under the argument's name
# is the caller's too. In Julia a line of the update that gives the caller's name another value, as `d = (; low=1.0)` in
# `u!(d)`, leaves the argument what it was. So the update gets a copy where it reads the argument after such a line. The copy
# does not see what is written into the named tuple under either name. Where the update does that too, it is refused.
# `writes` are those of the update where the call has collected them.
Base.@nospecializeinfer function _hold_renewed!(prelude, s, @nospecialize(f), formals::Dict{Symbol,Any},
        handed::Union{Nothing,Dict{Symbol,Any}}, prefix::Symbol, writes::Union{Nothing,_Writes})
    isnothing(s.source.layouts) && return
    for late in f.read_late
        # `r => (:s, :a)`: `r` is read after a line that gives `s.a` another value or writes into it.
        name = late isa Pair ? first(late) : late::Symbol
        given = get(formals, name, nothing)
        given isa Union{Tuple,NamedTuple} && (!(late isa Pair) || _renews_part(s, formals, last(late), given)) || continue
        # Collect the writes once, on the first possible read. A local function
        # capturing `f` here would compile separately for every routine.
        if isnothing(writes)
            writes = _Writes()
            _formal_writes!(writes, s, f, copy(formals), handed)
        end
        all, whole = union(writes.slots, writes.open), _wholes(s.source)
        any(n -> _kernel_affected(s.source, n, all, whole), _record_slots(given)) || continue
        if given isa NamedTuple
            formals[name] = _held_renewed!(prelude, s, f, formals, handed, name, given, Symbol(prefix, :arg_, name), String(name))
        elseif given isa Tuple && !isempty(given)
            # `act!((w, z))`: the tuple holds what the names stand for at the call.
            formals[name] = Tuple(Any[_held_renewed!(prelude, s, f, formals, handed, name, getfield(given, i),
                Symbol(prefix, :arg_, name, :_, i), "$name[$i]") for i in 1:nfields(given)])
        end
    end
end
# Whether a line that writes at `path`, a name or a field, can give `given` or an entry of it another value.
Base.@nospecializeinfer function _renews_part(s, formals::Dict{Symbol,Any}, path::Tuple, @nospecialize(given))
    # What an equation gives follows what it is computed from, which is asked with the writes of the update: an entry, or a field of
    # a named tuple that an equation writes out. A state keeps its equations under the argument's name.
    follows(x::Symbol) = _declared(s.source, x) && !_is_root(s.source, x)
    follows(@nospecialize(x)) = !isnothing(_only_read(s.source, x)) && any(follows, _record_slots(x))
    (given isa Tuple ? any(follows, given) : follows(given)) && return true
    x = haskey(formals, first(path)) ? formals[first(path)] : _kernel_named(s, first(path))
    for field in Base.tail(path)
        # `s.z = ...` in an update that is told the state itself, and a field of a named tuple that is held as one value.
        x = x isa _KernelWhole ? _kernel_named(x.scope, field) : x isa Symbol ? _kernel_peek(s, x, field) :
            x isa NamedTuple && hasfield(typeof(x), field) ? getfield(x, field) : return false
    end
    _has_value(x, given) || given isa Tuple && any(entry -> _has_value(x, entry), given)
end
# The arguments in `told` stand for the values at the call. Find which writes
# still reach the caller's names when those arguments hold their own copies.
Base.@nospecializeinfer function _writes_with_held(s, @nospecialize(f), formals::Dict{Symbol,Any},
        handed::Union{Nothing,Dict{Symbol,Any}}, @nospecialize(given), slots::Vector{Symbol}, told,
        writes::Union{_WrittenHow,_GivenState}=_WrittenHow(Set{Symbol}(), Set{Symbol}(), given))
    all = copy(formals)
    for n in told
        all[n] = _map_record(x -> x in slots ? _Part(_TOLD, something(_whole_type(s.source, x; spare=true), Any)) : x, formals[n])
    end
    _formal_writes!(writes, s, f, all, handed)
    writes
end
# What stands for `given` in the update `f`: the argument `name`, or an entry of a tuple that it was told. The words say it as
# `said`. It is `given` itself or a copy of it, which has the name `saved`.
Base.@nospecializeinfer function _held_renewed!(prelude, s, @nospecialize(f), formals::Dict{Symbol,Any},
        handed::Union{Nothing,Dict{Symbol,Any}}, name::Symbol, @nospecialize(given), saved::Symbol, said::String)
    given isa NamedTuple && (!isnothing(_kernel_held(s, given)) || _holds_state(s, given)) &&
        return _held_followed!(prelude, s, f, formals, handed, name, given, saved, said)
    given isa Symbol && given !== :self && !isdefined(s.constants, given) && !_kernel_is_function(s, given) ||
        given isa NamedTuple || return given
    slots = _record_slots(given)
    isempty(slots) && return given
    writes = _writes_with_held(s, f, formals, handed, given, slots, (name,))
    if given isa Symbol
        # An entry of a tuple: a number or an array of the caller's, or what an equation gives, which follows its inputs.
        given in writes.anew || !_is_root(s.source, given) &&
            _kernel_affected(s.source, given, union(writes.anew, writes.into), _wholes(s.source)) || return given
        s.source.build.said[saved] = "the entry `$said` of the argument `$name` of `$(f.name)`"
        _same_type!(s.source, saved, given)
        push!(prelude, _kernel_told!(s, f, Symbol(said), given, _source_copy(s.source, saved, given)::Assign))
        return _told_copy(last(prelude))
    end
    isdisjoint(writes.anew, slots) && return given
    if !isdisjoint(writes.into, (slots..., _TOLD, _DRAWN_FROM, _COPIED_ONTO)) || _TOLD in writes.anew
        # Where a line gives another argument with that value a new one, and none the caller's name, the refusal speaks
        # at that line (`_check_state_argument`): without a copy the two arguments share the value.
        shares = Symbol[n for (n, x) in formals if x isa Union{Tuple,NamedTuple} && !isdisjoint(slots, _record_slots(x))]
        if length(shares) > 1
            shared = _writes_with_held(s, f, formals, handed, given, slots, shares)
            isdisjoint(shared.anew, slots) && return given
        end
        throw(ArgumentError(_renewed_said(s, f, said, given, writes)))
    end
    s.source.build.said[saved] = said == String(name) ? _said_argument(f.name, name) : "the entry `$said` of the argument `$name` of `$(f.name)`"
    held = _clone_record!(s, saved, given, true)
    push!(prelude, _kernel_copy_record(s, held, given))
    held
end
# The argument `name` was told `given`: a state or a phase point, or a named tuple that an equation writes out (`_only_read`). In
# Julia the argument is that value until the call ends. Here its fields are the caller's quantities, and two lines change them
# under it:
#
# - one that gives the caller's name another state, as `inner = other`, and
# - one that changes what a field of the named tuple is or is computed from, as `w[1] = 9.0` for `a` of `(; a=total, k=x)` with
#   `total = sum(w)`.
#
# So the update holds each field that such a line can change, and a read of one after that line is refused (`_Followed`). Before it
# the two are one value. What follows the state itself stays as it is, as in Julia: `q.total` after `inner.u = 5.0`, and
# `z.velocity` after `z.momentum = p`. A write into an array of the named tuple reaches it under both names, as `r.p[1] = 9.0` with
# `p=w` does, and changes `total` in the same way.
Base.@nospecializeinfer function _held_followed!(prelude, s, @nospecialize(f), formals::Dict{Symbol,Any},
        handed::Union{Nothing,Dict{Symbol,Any}}, name::Symbol, given::NamedTuple, saved::Symbol, said::String)
    ctx = s.source
    slots = Symbol[n for n in _record_slots(given) if _declared(ctx, n)]
    isempty(slots) && return given
    values = !isnothing(_only_read(ctx, given))
    values || _writes_with_held(s, f, formals, handed, given, slots, (name,), _GivenState(given, false)).any || return given
    writes = _writes_with_held(s, f, formals, handed, given, slots, (name,))
    by, whole = union(writes.anew, writes.into), _wholes(ctx)
    values && _TOLD in by && union!(by, filter(n -> _is_root(ctx, n), slots))
    changed = filter(n -> n in writes.anew || !_is_root(ctx, n) && _kernel_affected(ctx, n, by, whole), slots)
    isempty(changed) && return given
    # A write under one of the two names would miss the other.
    own = filter(n -> _is_root(ctx, n), changed)
    isempty(own) || isdisjoint(writes.into, (own..., _TOLD, _DRAWN_FROM, _COPIED_ONTO)) && _TOLD ∉ writes.anew ||
        throw(ArgumentError(_renewed_said(s, f, said, given, writes, !values)))
    held, paths, known = Dict{Symbol,Symbol}(), Dict{Symbol,String}(), ctx.build.frame.values
    for (i, n) in enumerate(changed)
        copied = _free_slot(ctx, Symbol(saved, :_, i))
        paths[copied] = _path_of(given, n, said)
        ctx.build.said[copied] = "`$(paths[copied])` of the argument `$name` of `$(f.name)`"
        _same_type!(ctx, copied, n)
        haskey(known, n) && (known[copied] = known[n])
        push!(prelude, _source_copy(ctx, copied, n))
        held[n] = copied
    end
    push!(ctx.build.followed, _Followed(said, f.name, _said_told(s, given), !values,
        Dict{Symbol,Symbol}(c => n for (n, c) in held), paths))
    _with_held(ctx, given, held)
end
# The record `x` with the quantities of `held` in place of the caller's. A named tuple that an equation makes stays one that an
# update reads alone (`_check_only_read`).
Base.@nospecializeinfer function _with_held(ctx, @nospecialize(x), held::Dict{Symbol,Symbol})
    x isa Symbol && return get(held, x, x)
    x isa Union{_Built,_KernelWhole} && return x
    values = Tuple(Any[_with_held(ctx, getfield(x, i), held) for i in 1:nfields(x)])
    x isa NamedTuple || return values
    made, named = NamedTuple{fieldnames(typeof(x))}(values), _only_read(ctx, x)
    isnothing(named) ? made : _note_only_read!(ctx, named[1], made, named[3])
end
# The caller's name for `given`. A state that stands in another one is named with it, `outer.part`.
Base.@nospecializeinfer function _said_told(s, @nospecialize(given))::String
    state = _state_behind(s, given)
    isnothing(state) && return _said_whole(s, given)
    for (name, member) in s.source.build.held_states
        path = _path_to(member.record, given, String(name))
        path == String(name) || return path
    end
    state.name
end
# The name of the field of `x` that is `given`, as `k.a`, where `x` has the name `name`, or that name where none is.
Base.@nospecializeinfer function _path_to(@nospecialize(x), @nospecialize(given), name::String)::String
    x === given || !(x isa NamedTuple) || for field in fieldnames(typeof(x))
        _has_value(getfield(x, field), given) && return _path_to(getfield(x, field), given, "$name.$field")
    end
    name
end
function _renewed_said(s, @nospecialize(f), name::String, @nospecialize(given), writes::_WrittenHow,
        state::Bool=false)
    caller = state ? _said_told(s, given) : _said_whole(s, given)
    haskey(s.records, Symbol(caller)) && (caller = _path_to(s.records[Symbol(caller)], given, caller))
    into = _TOLD in writes.into || _TOLD in writes.anew ? name : caller
    "`$(f.name)` gives `$caller` another value, and reads its argument `$name` after that, which the call gave the value of " *
        "`$caller`. In Julia `$name` is still the $(state ? "state" : "named tuple") from before. Here it would be the new one: the " *
        "update keeps no copy of it, since it also writes into `$into`. Read what you need of `$name` before that line, as in " *
        "`before = $name.$(fieldname(typeof(given), 1))`"
end
# The update `f` can write a field of its argument `name`, so the call hands it the value `slot` itself. Julia reads that value
# before a later step of the same statement, and the build may hold it in a copy for that (`_kernel_keeps`): of a value of
# which it does not know what it is, it cannot tell that it has fields. The write is the caller's, and the copy would take
# it away without a word.
function _check_held_copy(s, f::_KernelRoutine, name::Symbol, slot::Symbol)
    value = get(s.source.build.frame.copies, slot, nothing)
    isnothing(value) && return
    throw(ArgumentError("the update `$(f.name)` can write a field of its argument `$name`, and the call gives it a value " *
        "that is read before a later step of the same statement. The build does not know what this value is and holds it " *
        "in a copy, which the write would change instead of yours. $(_name_or_hint_said(value))"))
end
# Notes that `held` is the copy that an update has of the caller's `slot`, of which the build knows nothing at the call
# (`_check_unsure`, `_check_unsure_draw`). Nobody else holds what the call itself made, so for an argument that is given such
# a value this is not asked, nor is what `_keep_owned!` notes. A default that names that argument gives the value a second
# name, and is asked.
function _keep_unsure!(s, held::Symbol, slot::Symbol)
    layouts = s.source.layouts
    isnothing(layouts) || (layouts.unsure[held] = get(layouts.unsure, slot, slot))
    nothing
end
# Notes that `held` is the copy of `slot` under `name`, an argument that the routine `f` assigns and has to itself: a method
# without `!`, or a free update (`_check_owned_write`). The build can know the value. `how` is as in `_OwnedCopy`.
Base.@nospecializeinfer function _keep_owned!(s, @nospecialize(f), name::Symbol, held::Symbol, slot::Symbol, how::Symbol)
    layouts = s.source.layouts
    isnothing(layouts) || (layouts.owned[held] = _OwnedCopy(f.name, name, slot, how, typemax(Int)))
    nothing
end
# A line gives `name`, which stands for the quantity `slot`, another value. Under a name of its own the method has a value of
# its own from there on. An update that was handed `slot` itself writes the whole of what the method holds, and that is the
# copy (`_check_owned_write`). It is handed a copy of an array and of a number, so there it has another quantity.
function _own_assigned!(s, name::Symbol, slot::Symbol)
    _own_name(s, name) && return _own_given!(s, slot)
    _check_owned_write(s.source, slot)
    _check_handed_whole(s, name, slot)
end
# The name of an argument stands for the caller's quantity `slot` itself where the update writes a field under that name
# (`_kernel_expand`). A line that gives the name another value writes a named tuple whole, and that is the caller's. A value
# with other fields, as a Cholesky factor, is not written by such a line: in Julia the name has another value from there on
# and the caller's stays. One name cannot be both, so the line is refused. Where the build does not know yet what the caller
# holds, its end does (`parted` in `_SourceLayouts`).
function _check_handed_whole(s, name::Symbol, slot::Symbol)
    ctx = s.source
    !isnothing(ctx.layouts) && get(ctx.build.frame.callers, name, nothing) === slot || return
    update = _kernel_update(s).name
    _other_fields(ctx, slot) && throw(ArgumentError(_handed_whole_said(update, name)))
    _unknown_value(ctx, slot) && push!(ctx.layouts.parted, slot => _handed_whole_said(update, name))
    nothing
end
_handed_whole_said(update::Symbol, name::Symbol) = "`$name = ...` in `$update` gives another value to `$name`, an argument " *
    "of which the update writes a field. `$name` stands for the caller's value in the whole update, so the caller would " *
    "have the new one too. Give the new value a name of its own"
# The name in the quantity `slot` has a value of the method's own from here on: to the end of the branch or loop of the run
# that the line stands in.
function _own_given!(s, slot::Symbol)
    layouts, depth = s.source.layouts, s.source.build.depth
    own = isnothing(layouts) ? nothing : get(layouts.owned, slot, nothing)
    isnothing(own) || own.since <= depth || (layouts.owned[slot] = _OwnedCopy(own, depth))
    nothing
end
# The names that were given one in the branch or loop that ends here, which may not have run.
function _own_left!(s)
    layouts, depth, left = s.source.layouts, s.source.build.depth, Symbol[]
    isnothing(layouts) && return left
    for (slot, own) in layouts.owned
        depth <= own.since < typemax(Int) && push!(left, slot)
    end
    for slot in left
        layouts.owned[slot] = _OwnedCopy(layouts.owned[slot], typemax(Int))
    end
    left
end
# A line writes a field of the value in `slot`, or a part of that field. Where `slot` is the copy that a method without `!`
# or a free update has under the name of an argument that it assigns, or a part of it, the caller's value would stay as it is
# without a word. So the write is refused, also where an update makes it that the name is handed to. The words for the copy
# of an update that gives the name another value are `_written_before_said`, and it has no such refusal once that line has
# given the name its value (`_own_given!`). The other copies have the words of the line that assigns the name, which the build
# refuses once it knows the fields (`_check_own_argument`, `_check_free_argument`). A value with fields that is no named tuple
# is not refused by that line, and has words of its own: `(; r..., field=value)` does not make it anew.
function _check_owned_write(ctx, slot::Symbol)
    isnothing(ctx.layouts) && return
    for (held, own) in ctx.layouts.owned
        own.since == typemax(Int) && _is_part_of(ctx, slot, held) || continue
        own.how === :anew && throw(ArgumentError(_owned_said(own, true)))
        found = _layout_found(ctx, own.given; again=true, spare=false)
        throw(ArgumentError(_owned_said(own, isnothing(found) || something(found) isa NamedTuple)))
    end
end
# The same for every quantity of a record, where a line writes the whole of it or draws from it.
Base.@nospecializeinfer function _check_owned_record(ctx, @nospecialize(record))
    isnothing(ctx.layouts) || isempty(ctx.layouts.owned) || foreach(slot -> _check_owned_write(ctx, slot), _record_slots(record))
    nothing
end
# What is said of the copy `own`. `named` is false where the build knows that the value there is no named tuple.
function _owned_said(own, named::Bool)
    own.how === :anew && return _written_before_said(own.method, own.name)
    own.how === :own && return named ? _own_argument_said(own.method, own.name) : _own_fields_said(own.method, own.name)
    given = own.how === :told
    stays = given ? "the caller's value" : "the value that the default names"
    named && return _free_argument_said(own.method, own.name, _whose_argument(given, false)...)
    "$(_free_assigned_said(own.method, own.name, "of which the update writes a field", stays)). Give the new value a name " *
        "of its own"
end
_written_before_said(method::Symbol, name::Symbol) = "`$method` gives its argument `$name` another value in one line, and in " *
    "another one it writes a field of `$name`, copies onto it or draws from it where `$name` can still be what the call gave. " *
    "In Julia that changes the caller's value. Here an update that gives `$name` another value has a copy of the caller's, " *
    "and the change would be lost. Give the new value a name of its own, as in `mine = (; $name..., field=value)`"
_own_fields_said(method::Symbol, name::Symbol) = "`$name = ...` in `$method` gives another value to the name of an " *
    "argument of which the method writes a field. The method has a copy under that name, so the caller's value would stay " *
    "as it is. Give the new value a name of its own, and name the method `$(method)!` if it is to change what it is given"
# `copy!(r, other)` and `r .= other` write the whole of `dest`. For an array that is the method's own copy, and for a named
# tuple it is a write of its fields. Where the build does not know which of the two it is, its end does (`_check_copied_onto`).
Base.@nospecializeinfer function _kernel_onto!(s, @nospecialize(dest))
    ctx = s.source
    _check_only_read(s, dest)
    dest isa NamedTuple && _check_owned_record(ctx, dest)
    dest isa Symbol && !isnothing(ctx.layouts) || return dest
    own = get(ctx.layouts.owned, dest, nothing)
    if isnothing(own) || !isnothing(_whole_type(ctx, dest))
        _check_owned_write(ctx, dest)
    elseif own.since == typemax(Int)
        push!(ctx.layouts.copied, (dest, own.method, own.name, :copied))
    end
    dest
end
# The quantities in `x`, what a default names, of which the build knows nothing: `x` itself, or the record `x` with these
# in their places and `()` in all others. `nothing` where there is none. A state that another state holds has none, since
# its copy is a state of its own.
Base.@nospecializeinfer function _unknown_parts(s, @nospecialize(x))
    open(slot) = _declared(s.source, slot) && _unknown_value(s.source, slot)
    x isa Symbol && return x !== :self && open(x) ? x : nothing
    x isa NamedTuple && isnothing(_kernel_held(s, x)) && any(open, _record_slots(x)) || return nothing
    _map_record(slot -> open(slot) ? slot : (), x)
end
# The same for an argument that the call leaves out, once its default is built: `held` is the copy that the update has, and
# `parts` what the build knew nothing of where that was decided (`_unknown_parts`). A named tuple that the build holds
# field by field is copied field by field.
Base.@nospecializeinfer function _keep_unsure_default!(s, @nospecialize(held), @nospecialize(parts))
    if parts isa Symbol
        foreach(slot -> _keep_unsure!(s, slot, parts), _record_slots(held))
    elseif held isa Union{NamedTuple,Tuple} && parts isa Union{NamedTuple,Tuple}
        for i in 1:min(nfields(held), nfields(parts))
            _keep_unsure_default!(s, getfield(held, i), getfield(parts, i))
        end
    end
    nothing
end
# The arguments of `f` that hold such a copy, each with its quantity, before the body is built.
Base.@nospecializeinfer function _unsure_copies(s, @nospecialize(f::_KernelRoutine), arguments)
    held, layouts = Pair{Symbol,Symbol}[], s.source.layouts
    isnothing(layouts) && return held
    for names in (_julia_names(f.positional), _julia_names(f.keywords)), name in names
        slot = get(arguments, name, nothing)
        slot isa Symbol && haskey(layouts.unsure, slot) && push!(held, name => slot)
    end
    held
end
# Notes each of them to which a line of `body` gives another value, as `r = step(r)` does. A number and an array are a copy
# of the update's own there. Whether the caller holds a named tuple, the end of the build knows (`_check_copied_onto`). The
# body is read as it was built, so a line in an arm that the build left out is not among them.
Base.@nospecializeinfer function _note_given!(s, @nospecialize(f::_KernelRoutine), held::Vector{Pair{Symbol,Symbol}}, body)
    layouts, given = s.source.layouts, Set{Symbol}()
    _each_write(n -> push!(given, n), body)
    _each_copy((n, _) -> push!(given, n), body)
    for (name, slot) in held
        slot in given && push!(layouts.copied, (layouts.unsure[slot], f.name, name, :given))
    end
end
# An argument of which `f` writes a field stands for the caller's quantity itself (`_kernel_expand`). In Julia it is the
# value of the call, with what was written into it, whatever happens to that quantity. The two are the same as long as `f`
# changes nothing else that the quantity comes from. So `f` may not give it a whole value, under the state's own name, by the
# state or in an update that it calls, nor change a quantity from which it follows. A named tuple has no such second
# meaning, since a line that gives it a whole value writes its fields. A value with other fields is refused, here or at the
# end of the build (`parted` in `_SourceLayouts`). `steps(name)` is what runs once the value of the argument `name` is
# there: the defaults after it, and the body. `once` are the arguments that only the first statement reads: no line writes
# a field of them, and they are read before anything changes. A line that gives the argument's own name another value has
# words of its own (`_check_handed_whole`).
Base.@nospecializeinfer function _check_given_beside(@nospecialize(steps), s, @nospecialize(f::_KernelRoutine), arguments,
        once::Vector{Symbol})
    ctx = s.source
    isnothing(ctx.layouts) && return
    held = Pair{Symbol,Symbol}[]
    for names in (_julia_names(f.positional), _julia_names(f.keywords)), name in names
        slot = get(ctx.build.frame.callers, name, nothing)
        slot isa Symbol && get(arguments, name, nothing) === slot && name ∉ once || continue
        any(noted -> first(noted) === slot, ctx.layouts.parted) && continue
        (_other_fields(ctx, slot) || _unknown_value(ctx, slot)) && push!(held, name => slot)
    end
    isempty(held) && return
    whole = _wholes(ctx)
    within(n, slot) = n === slot || haskey(whole, n) && within(whole[n], slot)
    for (name, slot) in held
        given, body = Set{Symbol}(), steps(name)
        _each_write(n -> push!(given, n), body)
        _each_copy((n, _) -> push!(given, n), body)
        # The writes to its own fields are those that the argument is handed over for.
        by = _changed_by(ctx, slot, filter!(n -> n === slot || !within(n, slot), given), whole)
        isnothing(by) && continue
        # The quantity itself, or a named tuple that has it as a field.
        said = within(slot, by) ? _given_beside_said(f.name, name, _said_name(ctx, slot)) :
            _changed_beside_said(f.name, name, _said_name(ctx, slot), _said_name(ctx, by))
        _other_fields(ctx, slot) && throw(ArgumentError(said))
        push!(ctx.layouts.parted, slot => said)
    end
end
_given_beside_said(update::Symbol, name::Symbol, of::String) = "`$update` writes a field of its argument `$name` and gives " *
    "$of another value. `$name` stands for $of in the whole update, so it would be the new one too, and what was written " *
    "would be lost. Give $of its new value after the call of `$update`"
_changed_beside_said(update::Symbol, name::Symbol, of::String, by::String) = "`$update` writes a field of its argument " *
    "`$name` and changes $by, from which $of follows. `$name` stands for $of in the whole update, so it would follow $by " *
    "too, and what was written would be lost. Change $by after the call of `$update`"
# A method of a state without `!` changes nothing but the streams that it draws from, and that is checked by
# what its call can write and not by the name. A draw is no change that the name has to tell: `rand(rng)` of
# Julia has no `!` either. `writes` is what a routine can write, collected as before every call
# (`_kernel_writes!`). There a name that the routine assigns stands for nothing, so the method's own names
# and the records it made are not among them, also where it hands one to a routine with `!`. What is left is
# a value of the state, a part of one, or an argument. An extension writes fields of its own in a layer that
# stands in place of a routine which the method calls, and in a listener at a point which it opens
# (`_extensions_own`, kernel_extensions.jl). Those are no value of the state.
Base.@nospecializeinfer function _check_changes_nothing(s, @nospecialize(f::_KernelRoutine), writes::Set{Symbol},
        formals::Dict{Symbol,Any}, @nospecialize(args), @nospecialize(kws))
    isempty(writes) && return
    extensions = _extensions_own(s)
    isempty(_foreign(s.source, writes, extensions)) && return
    others = _BesideDraws(Set{Symbol}())
    _kernel_writes!(others, s, f, args, kws)
    foreign = _foreign(s.source, others.slots, extensions)
    isempty(foreign) && return
    # What a layer writes and may not write is said in the words of the layer (`_check_layer`), which name it.
    _kernel_writes!(_AsksLayers(), s, f, args, kws)
    # Where the text itself writes into an argument that holds a named tuple or a stream, that rule's words say it.
    for name in _julia_names(f.written)
        haskey(formals, name) && _check_given_argument(s, f, name, formals[name])
    end
    written = first(foreign)
    said = "`$written`"
    change = "Name it `$(f.name)!` if it is to change `$written`, or return the new value and let its caller assign it"
    for name in sort!(collect(keys(formals)))
        given = Set{Symbol}()
        formals[name] isa Union{Symbol,Tuple,NamedTuple} && _kernel_write!(given, formals[name])
        any(x -> _is_part_of(s.source, written, x), given) || continue
        # An argument that the call leaves out is among these where its default names what the method writes.
        given_here = !isdefined(f.defaults, name) || haskey(first(_kernel_formals(f, args, kws)), name)
        said *= given_here ? ", which this call gives it as `$name`" : ", which its argument `$name` names by default"
        # An update holds a plain value that it is told in a copy, so a name with `!` alone would change the copy.
        given_here && formals[name] === written && (change = "Return the new value and let its caller assign it; or name the method " *
            "`$(f.name)!`, hand it the state that holds the value, and write through a dot, as in `s.$name[i] = ...`")
        break
    end
    throw(ArgumentError("the method `$(f.name)` writes $said. A method without `!` assigns names of its own, one set " *
        "for each call, may draw from a stream, and returns values. It changes nothing else: it writes no field of the " *
        "state, no part of one and no argument, also not through a routine that it calls. $change"))
end
# Whether the quantity `slot` is `x`, or a field at any depth of the named tuple that `x` holds as one value.
function _is_part_of(ctx, slot::Symbol, x::Symbol)
    slot === x && return true
    for (field, name) in ctx.projections        # (whole => field) => its name
        name === slot && return _is_part_of(ctx, first(field), x)
    end
    false
end
# The one of `among` that the quantity `slot` is or is such a field of, or `nothing`. A text that has a named tuple to
# itself has its fields too, and the build can hold the named tuple as one value.
function _part_in(ctx, slot::Symbol, among)
    slot in among && return slot
    for (field, name) in ctx.projections
        name === slot && return _part_in(ctx, first(field), among)
    end
    nothing
end
# The fields that lead from the named tuple `x` to its part `slot`, as `.rng.counter`, for the words of a refusal.
function _part_path(ctx, slot::Symbol, x::Symbol)
    for ((of, field), name) in ctx.projections
        name === slot && slot !== x && return "$(_part_path(ctx, of, x)).$field"
    end
    ""
end
# Those of `writes` that are neither in `own` nor a field of one that is.
_foreign(ctx, writes, own) = sort!(Symbol[slot for slot in writes if isnothing(_part_in(ctx, slot, own))])
# The refusal of a read of `name`, which the method `method` without `!` owns, on a path that has not assigned it. The
# scheduler finds the path (`_unassigned_said`, resolve_method.jl): it follows the branches that the build has decided
# and the Booleans of a loop that is left early, so it takes texts of which the text alone does not say that they are
# right. `places` says the lines of the reads that it can be.
_unassigned_own(method::Symbol, name::Symbol, places::String) =
    "the method `$method` reads `$name`$places, and a path to that read does not assign it. A method without `!` owns " *
    "every name that it assigns, for its whole body and one set for each call, also where the state has a value of that " *
    "name. Assign `$name` on every path before the read. Or give what the method assigns another name, and start that one " *
    "from the state's value, as in `own = $name`. Or name the method `$(method)!` if it is to change the state's `$name`"
# A method of a state without `!` assigns `name`, the name of an argument that is `told` in this call. For a number
# or an array the name is the method's own for the whole body and starts with the caller's value (`_kr_owns`). For a
# stream that would be wrong without a word: a draw before `r = ...` moves the caller's stream and one after it the
# new one, and under a condition the run decides which of them it is. Such a name is refused for every named tuple,
# whether the build holds it as a record or as one value: a text means the same in both.
Base.@nospecializeinfer function _check_own_argument(s, f::_KernelRoutine, name::Symbol, @nospecialize(told))
    _holds_named_tuple(s, told) && throw(ArgumentError(_own_argument_said(f.name, name)))
end
_own_argument_said(method::Symbol, name::Symbol) = "`$name = ...` in `$method` gives another value to the name of an " *
    "argument that holds a named tuple or a stream. Give the new value a name of its own, as in " *
    "`mine = (; $name..., field=value)`, and use that from there on"
# The same method writes into that argument. The write would be the caller's, whether the build holds the named tuple as a
# record or as one value (`_writes_told`). A write into an array that it is given is refused with every other write
# (`_check_changes_nothing`).
Base.@nospecializeinfer function _check_given_argument(s, f::_KernelRoutine, name::Symbol, @nospecialize(told))
    _holds_named_tuple(s, told) || return
    throw(ArgumentError("the method `$(f.name)` writes into its argument `$name`, which holds a named tuple or a stream. " *
        "A method without `!` changes nothing that it is given. Give the new value a name of its own, as in " *
        "`mine = (; $name..., field=value)`, and use that from there on; or name the method `$(f.name)!` if it is to " *
        "change what it is given"))
end
# A line of an update of a state, with `!`, gives `name` another value. If that is the name of an argument, it stands for
# `held`. For a named tuple or a stream that is the update's own copy (`_hold_given!`), which has the new value from here on
# (`_own_given!`), and the caller's stays as it is, as in Julia. A state that another state holds is the caller's own under
# the argument's name and has no copy, so the line would write the caller's, and it is refused. What the call itself made has
# no caller whose value the line could write (`_told_name`). Not asked in an arm that the build leaves out.
# Where the build did not know the fields at the call, there is no such copy, and the words name `hints`, with which there is
# one. `value` is the named tuple that the line gives, or `nothing`. The end of the build asks the other lines that give a
# copy of such a value another one (`_check_copied_onto`).
Base.@nospecializeinfer function _check_state_argument(s, name::Symbol, @nospecialize(held), @nospecialize(value=nothing))
    # The copy of a caller's named tuple is the update's own from this line on.
    haskey(s.source.build.frame.mine, name) && held isa NamedTuple && return foreach(slot -> _own_given!(s, slot), _record_slots(held))
    _told_name(s, name) && _holds_named_tuple(s, held) || return
    if held isa Symbol
        _check_told_unknown(s, name, value)
        _check_unsure(s, name, held, value)
        layouts = s.source.layouts
        isnothing(layouts) || !haskey(layouts.unsure, held) || return
    end
    state = held isa NamedTuple && !isnothing(_kernel_held(s, held))
    throw(ArgumentError(_state_argument_said(_kernel_update(s).name, name,
        _whose_argument(s.source.build.frame.told[name], state)...)))
end
# What the argument is that a line gives another value, and what is the caller's: for the words of the two refusals.
_whose_argument(given::Bool, held::Bool) =
    held ? ("that was told a state that another state holds", "the caller's state") :
    given ? ("that was told a named tuple or a stream", "the caller's value") :
    ("whose default names a named tuple or a stream", "the value that the default names")
_state_argument_said(update::Symbol, name::Symbol, whose::String, stays::String) =
    "`$name = ...` in `$update` gives another value to `$name`, an argument $whose. In Julia the name stands for the new " *
    "value from there on, and $stays stays as it is. Here the line would write into $stays. $(_write_told_said(name))"
_write_told_said(name::Symbol) = "Write `copy!($name, ...)` to give it the fields of another value, assign the fields " *
    "that change, as in `$name.field = value`, or give the new value a name of its own, as in " *
    "`mine = (; $name..., field=value)`"
# A free update assigns `name`, and has every name that it assigns to itself (`f.locals`): the name gets a quantity of
# its own, which starts as a copy of what the argument was told. For a named tuple or a stream that is the copy of
# `_hold_given!`, for which a write that would be the caller's is refused, and the line is built. What has no such copy is
# refused here: a state that another state holds, whether the call gave it or the default of the argument names it
# (`_named_default`, with `told` for a default that names another argument). A write to a field would go into the copy, and the
# caller's would stay as it is without a word. A method of a state with `!` has only the temporaries of the syntax pass in
# `f.locals`, and none of them is an argument: those are asked by `_check_state_argument`. One without `!` has the names that it assigns
# there too (`f.own`): of these an argument that holds a named tuple or a stream is refused before this, in words of its own
# (`_check_own_argument`).
Base.@nospecializeinfer function _check_free_argument(s, @nospecialize(f::_KernelRoutine), formals::Dict{Symbol,Any},
        told::Dict{Symbol,Any}, name::Symbol)
    haskey(s.source.build.frame.mine, name) && return
    given = haskey(formals, name)
    if given
        _holds_named_tuple(s, formals[name]) || return
        # What the call itself made has no caller whose value would stay as it is (`_kernel_expand`).
        _free_takes_made(s, name, formals[name]) && return
    else
        isdefined(f.defaults, name) && !isnothing(_named_default(s, f, told, name, true)) || return
    end
    # A state that another state holds is a record too, and is called what it is.
    held = given && formals[name] isa NamedTuple && !isnothing(_kernel_held(s, formals[name]))
    # `copy!` first: for `to = from` it is what the text means, and it writes the caller's in a free update
    # (`_kernel_expand`).
    throw(ArgumentError(_free_argument_said(f.name, name, _whose_argument(given, held)...)))
end
_free_assigned_said(update::Symbol, name::Symbol, whose::String, stays::String) = "`$name = ...` in `$update` gives " *
    "another value to `$name`, an argument $whose. A free update has every name that it assigns to itself, so $stays " *
    "would stay as it is"
_free_argument_said(update::Symbol, name::Symbol, whose::String, stays::String) =
    "$(_free_assigned_said(update, name, whose, stays)). $(_write_told_said(name))"
# Whether the argument `name` of a free update is a named tuple that the call itself made, as a record or as one value.
# The name then stands for it, or for a copy of it. A state that another state holds is none.
Base.@nospecializeinfer function _free_takes_made(s, name::Symbol, @nospecialize(given))
    haskey(s.source.build.frame.ofcall, name) || return false
    given isa Symbol || (given isa NamedTuple && isnothing(_kernel_held(s, given)))
end
# Whether the argument `name` holds a named tuple of which another argument has a quantity too, as `a` of `act!(p; a=p)` or
# of `act!(p; a=p.low)`. An argument that the call hands a copy has quantities of its own.
function _shared_argument(s, formals::Dict{Symbol,Any}, name::Symbol)
    _holds_named_tuple(s, formals[name]) || return false
    slots = _record_slots(formals[name])
    any(((other, given),) -> other !== name && given isa Union{Symbol,NamedTuple} && given !== :self &&
        !isdisjoint(slots, _record_slots(given)), pairs(formals))
end
# Whether an argument that is `told` in a call holds a named tuple, as a record or as one value.
Base.@nospecializeinfer function _holds_named_tuple(s, @nospecialize(told))
    told isa Symbol || return _holds_record(told)
    !isnothing(_whole_type(s.source, told; spare=true))
end
# What `outer` knows of the names in the argument `x`, for `frame`. A record is walked by its fields: `foreach`
# over it would be compiled for each tuple of names.
Base.@nospecializeinfer function _kernel_known!(frame::_BuildFrame, outer::_BuildFrame, @nospecialize(x))
    if x isa Symbol
        haskey(outer.values, x) && (frame.values[x] = outer.values[x])
    elseif x isa Union{NamedTuple,Tuple}
        for i in 1:nfields(x)
            _kernel_known!(frame, outer, getfield(x, i))
        end
    end
    nothing
end
# Whether an update is told a state here: its own, the holder of its own (`_KernelWhole`), or one that a state holds.
Base.@nospecializeinfer _is_state(s, @nospecialize(x)) =
    x === :self || x isa _KernelWhole || x isa NamedTuple && !isnothing(_kernel_held(s, x))
Base.@nospecializeinfer function _kernel_expanded(s, @nospecialize(f::_KernelRoutine), formals::Dict{Symbol,Any},
        told::Dict{Symbol,Any}, unknown_in::Dict{Symbol,Any}, handed::Union{Nothing,Dict{Symbol,Any}}, prefix::Symbol,
        prelude::Vector, read_first::Vector{Tuple{Symbol,Symbol,Int}}, called)
    frame, marks = s.source.build.frame, length(s.source.build.name_lines)
    # Free Julia methods own their temporaries. Inlining two independent
    # invocations must never let a saved local clobber an enclosing method.
    scope = _kernel_subscope(s, copy(formals), handed)
    if !isnothing(f.own)
        for name in _julia_names(f.assigned)
            haskey(formals, name) && !haskey(frame.mine, name) && _check_own_argument(s, f, name, formals[name])
        end
    end
    for name in _julia_names(f.written)
        haskey(formals, name) && !haskey(frame.mine, name) && _check_given_argument(s, f, name, formals[name])
    end
    for name in _julia_names(f.locals)
        _check_free_argument(s, f, formals, told, name)
        # The state that handed itself to an update of a state it holds has no value to start the name from.
        haskey(formals, name) && formals[name] isa _KernelWhole && throw(ArgumentError(
            "`$name = ...` in $(f.name) would give the name a value of its own and leave the state that was handed " *
            "whole as it is; assign a field of it, as in `$name.field = value`"))
        # Only a record that the call itself made comes here (`_check_free_argument`). Nobody else holds it, so the
        # name stands for it and needs no copy.
        haskey(formals, name) && formals[name] isa NamedTuple && continue
        slot = scope.arguments[name] = Symbol(prefix, name)
        said = s.source.build.said[slot] = _said_local(f.name, f.made, name)
        said === name && (s.source.build.text_names[slot] = _TextName(name, (f.locals..., f.positional..., f.keywords...)))
        # An explicit local takes a hint under its written name. A field it hides supplies no example,
        # even as a spare. A dropped result or another temporary keeps the name the lowering gave it.
        hint = said isa Symbol && said !== :_ ? said : name
        # An example that the caller gave under the name is the example of the routine's name too (`hints`),
        # unless the state has a value of that name. The two have nothing to do with each other then: the
        # routine's name is one that the lowering gave, as `result` or `value`, or the author's for a value of
        # the routine alone. The example is kept as a spare one, for a value that no equation gives a layout.
        # A name that a method of a state without `!` assigns does not take that of an input (`_kr_owns`).
        layouts = s.source.layouts
        if !isnothing(layouts) && haskey(layouts.values, hint)
            if !(hint in s.source.entries || hint in s.source.build.assigned || _declared(s.source, hint))
                _hand_example!(s.source,slot,x -> _given_example(x,hint))
            elseif hint === name && (name ∉ something(f.own, ()) || name ∉ s.source.entries)
                # As it was given, so with Julia's own row. The equations may give the input's name another one later.
                layouts.spares[slot] = name => _given_example(layouts, name)
            end
        end
        if haskey(formals,name)
            given = formals[name]
            if !(given isa _Built)
                line = _source_copy(s.source,slot,given)
                push!(prelude,given isa Symbol && line isa Assign ? _kernel_told!(s,f,name,given,line) : line)
                push!(frame.set,name)
            elseif given.value isa Union{Bool,Integer}
                # A number fixed at build that the update assigns again starts as that number.
                push!(prelude,_source_literal(s.source,slot,given.value))
                push!(frame.set,name)
            else
                # `nothing` is what the name means until the update assigns it (`_kernel_target`).
                scope.arguments[name] = given
                frame.homes[name] = _BoundName(slot, frame.floor)
            end
        end
        name in f.positional || name in f.keywords || (frame.own[name] = slot)
    end
    # A literal `true` or `false` handed to a parameter of a method with `!` that its body assigns
    # starts as a quantity of this call, as in Julia, and is not fixed when the method is built.
    for name in _julia_names(f.assigned)
        given = get(scope.arguments, name, nothing)
        given isa _Built && given.literal || continue
        slot = scope.arguments[name] = Symbol(prefix, :arg_, name)
        s.source.build.said[slot] = _said_argument(f.name, name)
        push!(prelude, _source_literal(s.source, slot, given.value))
        push!(frame.set, name)
    end
    for (name, places) in f.open
        original = _said_local(f.name, f.made, name)
        s.source.build.unassigned[Symbol(prefix, name)] = original === name ? _unassigned_own(f.name, name, places) :
            "the method `$(f.name)` reads `$original`$places, and a path to that read does not assign it. " *
            "`local $original` hides the outer value throughout this scope. Assign `$original` on every path before the read"
    end
    drawn = length(prelude)
    facts = s.source.build
    around, facts.default = facts.default, (f, length(s.active))
    # An argument that the call leaves out, not one of `called`, has its value from its place among them on. Where its
    # default names another argument, it is the value which that one has, and from there on. A field of a state is read
    # where the default runs.
    starts = Dict{Symbol,Int}()
    try
        for name in _julia_names(fieldnames(typeof(f.defaults)))
            name in called && continue
            default = getfield(f.defaults, name)
            root = default isa _NamedDefault && !_is_state(s, get(formals, default.root, nothing)) ? default.root : name
            starts[name] = root in called ? drawn : get(starts, root, length(prelude))
            haskey(formals, name) && continue
            scope.arguments[name] = Symbol(prefix, name)
            s.source.build.said[Symbol(prefix, name)] = _said_argument(f.name, name)
            push!(prelude, getfield(f.defaults, name)(scope))
            copied = _kernel_ref(scope, name)
            # A name that the routine assigns starts with a copy of what the default names.
            given = name in f.locals ? get(told, name, nothing) : nothing
            given isa Symbol && foreach(slot -> _keep_owned!(s, f, name, slot, given, isnothing(f.own) ? :default : :own),
                _record_slots(copied))
            haskey(unknown_in, name) && _keep_unsure_default!(s, copied, unknown_in[name])
        end
    finally
        facts.default = around
    end
    if !isempty(read_first) && length(prelude) > drawn
        # The defaults run before the first statement. No default reads these
        # arguments, so one whose field a default writes is held after all.
        early = Set{Symbol}()
        for step in @view prelude[drawn + 1:end]
            _each_write(n -> push!(early, n), step)
            _each_copy((n, _) -> push!(early, n), step)
        end
        for (name, slot, at) in read_first
            _kernel_affected(s.source, slot, early, _wholes(s.source)) || continue
            prelude[at] = _kernel_hold(s, f, prefix, name, slot)
            scope.arguments[name] = _told_copy(prelude[at])
        end
    end
    held = _unsure_copies(s, f, scope.arguments)
    _kernel_enter!(s, f)
    body = try
        f.build(scope)
    finally
        pop!(s.active)
    end
    isempty(held) || _note_given!(s, f, held, body)
    _check_given_beside(s, f, scope.arguments, [first(read) for read in read_first]) do name
        Sequence(prelude[get(starts, name, drawn)+1:end]..., body)
    end
    for (name, slot, _) in read_first
        scope.arguments[name] === slot && (body = _kernel_own_value(body, slot))
    end
    results = Dict{Symbol,Any}(n => _kernel_ref(scope,n) for n in _julia_names(f.returns))
    all(x -> x !== :self && !(x isa _KernelWhole), values(results)) ||
        throw(ArgumentError("$(f.name) must return named local values or value arguments, not a state receiver"))
    _names_until!(s, isempty(prelude) ? body : Sequence(prelude...,body), marks), results
end

# Assign the values an update returns to the caller's names.
Base.@nospecializeinfer function _kernel_call_values(s, @nospecialize(targets::Tuple), @nospecialize(f), @nospecialize(args), @nospecialize(kws))
    routine = _kernel_routine(f)
    returned = length(routine.returns)
    returned == 0 && throw(ArgumentError("$(routine.name) returns no value; end it with `return value`"))
    returned == nfields(targets) || throw(ArgumentError(
        "$(routine.name) returns $returned values, but the call assigns $(nfields(targets)). Write one name on the left for each " *
        "value, as in `$(join(("x$i" for i in 1:returned), ", ")) = $(routine.name)(...)`"))
    body, results = _kernel_expand(s, f, args, kws)
    values = Any[results[n] for n in routine.returns]
    # What the update returns can be a value that has a name already, as `r` of `return r` (kernel_names.jl).
    names = String[t isa _Name ? _name_of_text(s, t.name) : _said_target(s, t) for t in targets]
    stored = _kernel_store!(s, targets, Tuple(values))
    Sequence(body, _kernel_second!(s, targets, values, names, fill("", length(names)), stored))
end

"""The state inside this one that `name` stands for here, if it is one."""
_kernel_member(s, ::Nothing) = nothing
function _kernel_member(s, name::Symbol)
    # A state that this one holds under the name, or the one that the argument of the name was handed. The second in
    # every text, an extension's too: a listener at a point and the routine of a layer bind their arguments as every
    # update does (`_kernel_formals`), so a state that the method handed them runs its own update there
    # (`marks_at_the_point`, test/extensions.jl). What such a text writes through that update is asked where the text
    # is taken in (`_check_listener`, `_check_layer`).
    member = _state_by_name(s, name)
    # An argument that holds the values of a state and was handed none is known by its record (`_check_one_held`).
    isnothing(member) && haskey(s.arguments, name) ? _member_of(s, s.arguments[name]) : member
end
# A state named through the state that holds it, as in `add!(m.inner)`: the call knows it by those names
# (`_kernel_handing`). A text that is read as an extension's calls the updates of the states it holds by
# their names, as before: what such a text writes through an update is checked by the name under which it
# holds the state (`_check_update`).
_kernel_member(s, x::_HandedState) = isnothing(s.reader) ? x.member : nothing
# The same where the names with the dots lead to no state and the receiver is the record of one all the same
# (`_kernel_receiver`): the build keeps every held state of the method by its record (`_kernel_held`). A
# record of another kind is no state.
Base.@nospecializeinfer function _kernel_member(s, @nospecialize(record::NamedTuple))
    isnothing(s.reader) || return nothing
    held = _kernel_held(s, record)
    isnothing(held) ? nothing : last(held)
end
# A call hands a state on as itself where its text names the state: by the name under which the text's state holds
# it, by an argument that was handed it, or through the dots of the states that hold one another (`_kernel_handing`).
# Such a state runs its own update, whatever else has its record.
#
# The values of a held state can reach a call by another way, with no name of a state: a state that was given
# another state as an input hands that input on, as `other` in `run_it!(other)`. Then the state is known by its record
# alone, and the call runs the update of the first state that has it (`_kernel_member`). Two states have one record
# where they were given the same values under the same input names and keep nothing of their own, as two states
# without an input or a field do. Two of one text do the same, and either may answer. Where the texts differ and one of
# them has an update `name`, the call could run the update of the wrong state, and it is refused. Every held state of
# the method is asked, in the order in which they are held: the record can come from another state's text than the
# one that makes the call. A state whose fields are read, written or copied is not in doubt: both records name the
# same quantities.
#
# Each state is asked as it is where the record is looked up (`_kernel_held`, `_member_of`): by the record that the
# call gave, in which a name can stand for the record that the state has made under it since it was set up
# (`_reads_member`). So a state that made such a record is the only one that answers to it, and the call is built.
Base.@nospecializeinfer function _check_one_held(s, name::Symbol, @nospecialize(receiver))
    # What the call gave with no name of a state: the record that the argument holds, or the one that the text named
    # with a dot. A state that is called by its own name gives none, and neither does one that the call knows by the
    # names with the dots (`_HandedState`).
    record = receiver isa Symbol ? get(s.arguments, receiver, receiver) : receiver
    record isa NamedTuple || return
    # An argument that was handed a state is that state.
    receiver isa Symbol && !isnothing(_handed_state(s, receiver, record)) && return
    found = Pair{Symbol,Any}[]
    for held in s.source.build.held_states
        _reads_member(last(held), record) || continue
        any(f -> last(f).state === last(held).state, found) || push!(found, held)
    end
    length(found) > 1 || return
    # The words say a call for each state that has the update: the text can mean any of them.
    calls = ["`$name($n)`" for (n, m) in found if isdefined(getfield(m.state, :methods), name)]
    isempty(calls) && return
    f = _kernel_update(s)
    update = isnothing(f) ? "an equation" : "`$(f.name)`"
    handed = receiver isa Symbol ? "`$receiver`, a state that it was handed" : "a state that it names with a dot"
    states = join(("`$n`, a state `$(getfield(m.state, :name))`" for (n, m) in found), "; ")
    throw(ArgumentError("$update calls `$name` on $handed, and the build cannot tell which of these it is: $states. " *
        "They were given the same values under the same input names and keep nothing of their own. Call the update in the " *
        "text that holds the state, by the state's name there, as in $(join(calls, " or ")); or give one of " *
        "the definitions another input name or a field of its own."))
end
# What a receiver that is written with a dot stands for in a call: the state that the names lead to
# (`_kernel_handing`), or the record, where it is one. A field that holds one value is an argument like any
# other, and names no state.
Base.@nospecializeinfer _kernel_receiver(@nospecialize(x)) = x isa Union{NamedTuple,_HandedState} ? x : nothing
# The name under which the state that a call names with a dot is held, for the words of a refusal: that of the state
# itself where the call knows it (`_HandedState`), and else that of the first state which has the record
# (`_kernel_held`). `nothing` for a receiver of another kind.
Base.@nospecializeinfer function _dotted_state(s, @nospecialize(receiver))
    if receiver isa _HandedState
        for held in s.source.build.held_states
            last(held) === receiver.member && return first(held)
        end
        receiver = receiver.record
    end
    held = receiver isa NamedTuple ? _kernel_held(s, receiver) : nothing
    isnothing(held) ? nothing : first(held)
end

"""The update that `name(receiver, ...)` calls. A state inside this one comes with its own updates."""
Base.@nospecializeinfer function _kernel_callee(s, name::Symbol, @nospecialize(outer), @nospecialize(receiver))
    # In the routine that a layer puts in place of another, `next` is the routine it replaces, whatever else
    # has the name. In every other text `next` is looked up as any other name (kernel_extensions.jl).
    if name === :next && !haskey(s.arguments, name)
        below = _kernel_next(s)
        isnothing(below) || return below
    end
    member = _kernel_member(s, receiver)
    isnothing(member) && return _callee_by_name(s, name, outer, _dotted_call(s, name, receiver))
    _check_one_held(s, name, receiver)
    methods = getfield(member.state, :methods)
    isdefined(methods, name) && return _MemberMethod(member.scope, getfield(methods, name))
    # An update of the enclosing state, or a free one, takes the state as an argument.
    (isdefined(s.methods, name) || haskey(s.arguments, name) || outer isa _KernelRoutine ||
        (isdefined(s.bindings, name) && getfield(s.bindings, name) isa _KernelRoutine)) &&
        return _callee_by_name(s, name, outer, nothing)
    later = _called_later_said(s, name)
    isnothing(later) || throw(ArgumentError(later))
    # A state named through its holder is said by the name under which that holder holds it.
    said = receiver isa Symbol ? receiver : _dotted_state(s, receiver)
    throw(ArgumentError("the state `$said` has no update `$name`; its updates are $(keys(methods))"))
end

# What a refusal says of a call with a dot, `add!(m.inner, x)`, that finds no update: only the text of a plain
# state looks for one of the state that is named so (`_kernel_member`). `nothing` for any other receiver.
Base.@nospecializeinfer function _dotted_call(s, name::Symbol, @nospecialize(receiver))
    state = _dotted_state(s, receiver)
    isnothing(state) && return nothing
    "no update `$name` is found here: the call names the state `$state` with a dot, and such a call is built in the text " *
        "of a plain state only. This text is read as an extension's, and calls an update on a state by the name under " *
        "which it holds that state. Where another state holds `$state`, give that one an update that makes the call, " *
        "as in `step!(x) = $name($state, x)`, and call `step!` by that state's name"
end

"""
The update that `name(...)` calls: a method of the state, one passed as an argument, or one in scope. Where
there is none the refusal says how to define one, or `missed`.
"""
Base.@nospecializeinfer function _callee_by_name(s, name::Symbol, @nospecialize(outer), missed::Union{Nothing,String})
    isnothing(s.reader) || haskey(s.arguments, name) || _kernel_reads(s, name)
    found = _routine_by_name(s, name, outer)
    isnothing(found) || return found
    # A text written as the routine that a layer puts in place of another, built where it replaces none.
    name === :next && !haskey(s.arguments, name) && throw(ArgumentError(_no_next(s)))
    # The variable of a loop goes by the name that its author wrote.
    said = _name_of_text(s, name)
    isempty(said) && (said = String(name))
    isnothing(outer) && throw(ArgumentError(something(_called_later_said(s, name), missed,
        "no update `$said` is defined here; define it with `@kernel $said(...) = begin ... end` before this kernel, " *
        "as a method of the state, or pass it as an argument")))
    throw(ArgumentError(_ordinary_function_text(name)))
end
# What to write in place of the statement `name(x)` of an ordinary Julia function. A function whose name ends
# in `!` writes its argument: `x = name(x)` would write the array that the method was given, and so would
# `x = name(copy(x))` in ReactiveKernels' reading, which takes the copy as a value of its own. The name
# without `!` is no advice by itself: `sort` does the work of `sort!` on a copy, `fill` and `rand` do not do
# that of `fill!` and `rand!`.
function _ordinary_function_text(name::Symbol)
    text = "`$name` is an ordinary Julia function, which cannot write a field. Assign the value of a function " *
        "that returns a new value and leaves its argument as it is"
    endswith(String(name), "!") || return text
    text * ": a function of your own that calls `$name` on a copy, as in `g(x) = $name(copy(x))` with " *
        "`x = g(x)`, or a function of Julia that does the same work on a copy, as `sort` does for `sort!`. " *
        "The name without `!` is not always that function: `fill(x)` and `rand(x)` do other work than " *
        "`fill!` and `rand!`. `x = $name(x)` is no such form: it writes the array that the method was given"
end
# The same, or `nothing` where there is none. `outer` is what the module of the text has under the name.
Base.@nospecializeinfer function _routine_by_name(s, name::Symbol, @nospecialize(outer))
    isdefined(s.methods, name) && !haskey(s.arguments, name) && return getfield(s.methods, name)
    actual = _kernel_ref(s, name)
    actual isa Symbol && isdefined(s.bindings, actual) && (actual = getfield(s.bindings, actual))
    # A builder binds a routine in place of one of the method's as a layer (kernel_extensions.jl). A state
    # that is held calls the update its holder gave it, or nothing where it was given none.
    actual isa Union{_KernelRoutine,_KernelLayer,_GivenMethod,_NoUpdate} && return actual
    outer isa _KernelRoutine ? outer : nothing
end
Base.@nospecializeinfer function _kernel_argument(s, name::Symbol, @nospecialize(outer))
    actual = _kernel_ref(s, name)
    actual === name || return actual
    isdefined(s.methods, name) ? getfield(s.methods, name) : outer isa _KernelRoutine ? outer : actual
end
# The update that a state gives to one it holds: one of its own, one it was
# given itself, or a free one. It runs in this scope wherever it is called.
Base.@nospecializeinfer function _kernel_given(s, name::Symbol, @nospecialize(outer))
    actual = _kernel_argument(s, name, outer)
    actual isa Symbol && isdefined(s.bindings, actual) && (actual = getfield(s.bindings, actual))
    actual isa Union{_GivenMethod,_NoUpdate} && return actual
    actual isa _KernelRoutine && return _GivenMethod(s, actual)
    throw(ArgumentError("no update `$name` is defined here to give to a state; define it as an update of this state, " *
        "or with `@kernel $name(...) = begin ... end` before it"))
end
# What an input takes from `x` (`_GivenName`): an update's input, and any other input `input` of `holder`.
_given_update(s, x::_GivenName) = _kernel_given(s, x.name, x.outer)
Base.@nospecializeinfer _given_update(s, @nospecialize(x)) = x
Base.@nospecializeinfer _given_value(s, holder::Symbol, input::Symbol, @nospecialize(x)) = x
function _given_value(s, holder::Symbol, input::Symbol, x::_GivenName)
    value = _kernel_ref(s, x.name)
    value isa Symbol || return value
    # A function of `bindings`, a quantity and a function of the module come before an update of the state.
    found = isdefined(s.bindings, value) ? getfield(s.bindings, value) : _declared(s.source, value) ? value :
        isnothing(x.outer) && isdefined(s.methods, x.name) ? getfield(s.methods, x.name) : x.outer
    found isa Union{_KernelRoutine,_GivenMethod,_NoUpdate} && throw(ArgumentError(
        "the input $input of $holder is a value, and an update was given for it"))
    value
end
Base.@nospecializeinfer _kernel_invoke(s, @nospecialize(f::Union{_KernelRoutine,_MemberMethod,_GivenMethod}), @nospecialize(args), @nospecialize(kws)) =
    first(_kernel_expand(s,f,args,kws))
Base.@nospecializeinfer _kernel_invoke(s, f::_NoUpdate, @nospecialize(args), @nospecialize(kws)) = Sequence()

# The call of `name`, which has no `!`, that stands alone as a statement; `place` is its line. A method without `!` owns
# every name that it assigns. Up to 0.1.96 such a name was the state's where the state has one, and the call set it. So a
# call is refused that can change nothing (`_Changes`), and one whose method assigns a name of the state, whatever else
# it does: the text would go on with another value and say nothing.
#
# An update that calls its argument, as `go!(t, f) = f(t.x)`, does not know what it is handed, and is built.
Base.@nospecializeinfer function _kernel_alone(s, name::Symbol, place::String, @nospecialize(f), @nospecialize(args), @nospecialize(kws))
    f isa Union{_KernelRoutine,_MemberMethod} && !isnothing(_kernel_routine(f).own) && !haskey(s.arguments,name) ||
        return _kernel_invoke(s,f,args,kws)
    changes = _Changes(false)
    _kernel_writes!(changes,s,f,args,kws)
    said = "`$name(...)` stands alone as a statement$(isempty(place) ? "" : " (at $place)")"
    changes.any || throw(ArgumentError("$said and changes nothing: a method without `!` owns every name that it assigns, " *
        "and what this call computes is lost. Name the method `$(name)!` if it is to change the state. Or let it return " *
        "what it computes, and give that a name, as in `value = $name(...)`"))
    shared = _own_of_state(f isa _MemberMethod ? f.scope : s,_kernel_routine(f))
    isnothing(shared) || throw(ArgumentError("$said, and `$name` assigns `$shared`, which is also the name of a value of the " *
        "state. A method without `!` owns every name that it assigns, so the state's `$shared` stays as it is. Name the " *
        "method `$(name)!` if it is to set that one. Or give the method's own value another name"))
    _kernel_invoke(s,f,args,kws)
end
# The first name that the method `f` assigns and that its state has too, or `nothing`. An argument is no such name.
function _own_of_state(s, @nospecialize(f::_KernelRoutine))
    for name in _julia_names(something(f.own))
        name in f.positional || name in f.keywords || _state_has(s,name) && return name
    end
    nothing
end
# Whether the state whose text the scope reads has a value `name`. Of a state that another holds, and of an extension, the
# text says it. The method's own states are not kept apart: what one of them has, the other can read.
function _state_has(s, name::Symbol)
    state = _state_read(s)
    state isa _KernelState && return name in state.inputs || name in state.fields
    name in s.source.entries || name in s.source.build.assigned || _declared(s.source,name)
end
# The state that another holds, or the extension, whose text the scope reads, and `nothing` for the method's own states.
_state_read(s) = get(s.source.build.texts,s.records,isnothing(s.reader) ? nothing : s.reader.owner)
# Whether the header of the text that the scope reads has the input `name`.
function _in_header(s, name::Symbol)
    state = _state_read(s)
    any(x -> x isa _KernelState && name in x.inputs, isnothing(state) ? s.source.build.states : (state,))
end

# The local names of the fields, the requested ports and the original inputs.
# A phase record needs those inputs even when a group renames one. An input
# that `groups` gives another name reads that quantity. It may depend on the
# original one, so it is not asked for under its original name: publishing it
# back there would introduce a cycle.
function _renamed_ports(env, spec)
    names = _phase_names(spec)
    requested = copy(getfield(spec, :port_order))
    have = getfield(spec, :have_names)
    for port in have
        slot = _kernel_ref(env, port)
        if slot isa Symbol && slot !== port
            names[_field_id(spec, getfield(spec, :ports)[port])] = slot
            filter!(!=(port), requested)
        end
    end
    names, requested, have
end

"""Build a method from reactive equations and the named update in a stateful
`@kernel`. Functions shared among backends are supplied in `bindings`.
Boolean `constants` choose construction-time branches. Optional `groups`
map structured fields or individual inputs onto existing quantities.
Optional `phases` name the phase points that the states take as records, as
in `phases=(; z=euclidean_phasepoint)`.
`stored_outside` names arrays whose indexed writes are stored after the
outermost branch that holds them (`stored_outside.jl`).
The same input names apply to imported equations and state updates."""
function kernel_method(ctx, states::Tuple, entries::Tuple;
        bindings=(;), constants=(;), groups=(;), phases=(;), stored_outside=())
    bodies, _ = _kernel_bodies(ctx, states, entries, bindings, constants, groups; phases, stored_outside)
    graph = method_graph(ctx, bodies...)
    NamedTuple{entries}(Tuple(MethodSpec[MethodSpec(graph,body) for body in bodies]))
end
Base.@nospecializeinfer function _kernel_bodies(ctx, @nospecialize(states::Tuple), @nospecialize(entries::Tuple),
        @nospecialize(bindings::NamedTuple), @nospecialize(constants::NamedTuple), @nospecialize(groups::NamedTuple);
        @nospecialize(phases::NamedTuple=(;)), pieces=nothing, @nospecialize(stored_outside::Tuple=()))
    ctx.build.stored_outside = stored_outside
    members = (;)
    # The states are one scope: a text of one of them can assign a name beside what another one holds.
    beside = _text_names(states)
    for i in 1:nfields(states)
        spec = getfield(states, i)
        spec isa _KernelState || continue
        # A name that a state's text assigns is a value in each of its calls, in whatever order they are built.
        union!(ctx.build.assigned, _julia_names(spec.fields))
        _note_text_names!(ctx, _assigned_names(spec), groups, beside)
        added = getfield(spec, :methods)
        overlap = intersect(_julia_names(fieldnames(typeof(members))), _julia_names(fieldnames(typeof(added))))
        isempty(overlap) || throw(ArgumentError("duplicate reactive methods $(Tuple(overlap))"))
        members = merge(members::NamedTuple, added)
    end
    # The listeners at the method's points, and the states that bring them (kernel_extensions.jl).
    readers = nothing
    isnothing(pieces) || ((members, states, readers) = _extend_table(members, states, pieces))
    # What the text of an extension assigns is a value in each of its calls too.
    isnothing(pieces) || foreach(pieces.extensions) do state
        union!(ctx.build.assigned, _julia_names(state.fields))
        _note_text_names!(ctx, _assigned_names(state), groups, _text_names((state,)))
    end
    ctx.build.states = states
    # An update among a state's inputs is an update of the states compiled
    # here, a bound one, or nothing where the state says `= nothing`. The table
    # has the method's points and layers by now: a point of the input's name is
    # that update, and the header of an extension is asked as a state's is.
    for i in 1:nfields(states)
        spec = getfield(states, i)
        spec isa _KernelState || continue
        for n in _julia_names(spec.inputs)
            _names_update(n) && !isdefined(members, n) && !isdefined(bindings, n) || continue
            isdefined(spec.defaults, n) || throw(ArgumentError(
                "the state has no update for its input `$n`; bind one, as in `bindings=(; $n = ...)`"))
            members = merge(members::NamedTuple, NamedTuple{(n,)}((_NoUpdate(n, false),)))
        end
    end
    env = _KernelScope(ctx, bindings, constants, groups, members, Dict{Symbol,Any}())
    _bind_tables!(env)
    for (name, spec) in pairs(phases)
        names, requested, have = _renamed_ports(env, spec)
        _attach_kernel!(ctx, spec, bindings; names, requested)
        bound = _julia_names(fieldnames(typeof(bindings)))
        env.records[name] = _phase_record(spec, names, bound)
        _note_state!(ctx, name, env.records[name], (spec, Any[]), Symbol[n for n in have if n ∉ bound])
    end
    for i in 1:nfields(states)
        spec = getfield(states, i)
        if spec isa _KernelState
            # An extension is checked first, and its text reads only what it takes.
            scope = _extension_scope(env, readers, states, i)
            for name in _julia_names(fieldnames(typeof(spec.defaults)))
                # An update among the inputs has no equation for its default (`_kr_update_input`).
                _names_update(name) || _declared(ctx, name) || isdefined(bindings, name) ||
                    isdefined(constants, name) || isdefined(groups, name) || getfield(spec.defaults, name)(scope)
            end
            _unpack_arguments!(scope, spec.unpacked)
            getfield(spec, :equations)(scope)
        else
            names, requested, _ = _renamed_ports(env, spec)
            _attach_kernel!(ctx, spec, bindings; names, requested)
        end
    end
    # Every equation of the states stands here, and nothing of a method yet.
    _note_places!(env)
    bodies = Any[]
    # What an entry without `!` returns of the names that its text assigns. They are the method's own
    # (`_kr_owns`), so none of them is a quantity of the state that a caller could select.
    returned = Dict{Symbol,Any}()
    sure = Set{Symbol}()
    for name in _julia_names(entries)
        isdefined(members,name) && getfield(members,name) isa _KernelRoutine ||
            throw(ArgumentError("unknown reactive method $name"))
        method = getfield(members,name)
        names, kws = _entry_arguments(env, method)
        positional = Any[_kernel_ref(env,n) for n in names]
        keywords = Any[_kernel_ref(env,n) for n in kws]
        actuals = (Tuple(positional), NamedTuple{Tuple(kws)}(Tuple(keywords)))
        if method isa _KernelRoutine && !isnothing(method.own)
            body, results = _kernel_expand(env, method, actuals...)
            for n in _julia_names(method.own)
                haskey(results, n) && (returned[n] = results[n])
            end
            push!(bodies, body)
        else
            push!(bodies, _kernel_invoke(env, method, actuals...))
        end
        _note_kept_sure!(sure, ctx, length(bodies) == 1)
        _note_shared!(env)
        _end_known!(ctx.build)
    end
    union!(ctx.build.kept_given, sure)
    # No text that was read as an extension's named a value that the method came to have (kernel_extensions.jl).
    _check_named(env, readers)
    # Nor is an input that the builder's caller added for an extension such a value. A text of an extension reads it.
    isnothing(pieces) || _check_added(env, pieces, bodies, readers)
    # Nor does an extension assign a field of its own where the method only saves work.
    isnothing(pieces) || _check_guarded(env, pieces, bodies)
    isempty(env.prologue) || map!(body -> Sequence(env.prologue..., body), bodies, bodies)
    _check_kept_read(ctx)
    bodies = _check_returned(ctx, bodies)
    # Only compile_state_transition takes the record outputs. kernel_method
    # returns the graph with its individual fields. Packing every record here
    # would add an anonymous equation even for a helper that reads only fields.
    outputs = Dict{Symbol,Any}()
    selected = ctx.build.given_back
    if !isnothing(selected)
        # An entry's return takes precedence over a record of the same name.
        for n in selected
            haskey(returned, n) || _check_known_output(env, n)
            if haskey(returned, n)
                value = returned[n]
            elseif haskey(env.records, n) && !(env.records[n] isa Union{_KernelBank,_NamedQuantities})
                value = env.records[n]
            else
                continue
            end
            outputs[n] = _runs(value) ? _pack!(ctx, _output_fields(ctx, value)) : value
        end
        _member_outputs!(outputs, ctx, env)
    end
    bodies = _join_parts!(ctx, _ask_names!(ctx, _check_left_out!(ctx, bodies, outputs), outputs), outputs)
    # The checks above read the bodies as the texts wrote them, and a named tuple that is written in parts
    # is read as its parts by now. The stores move out of their branches last, in the texts of the
    # extensions as in those of the method (`stored_outside.jl`): the pass asks what reads an array after
    # its write, and it is asked of the reads that the method makes.
    _store_outside!(ctx, bodies, stored_outside)
    bodies, rename = _merge_copies!(ctx, bodies)
    ctx.build.renamed = rename
    _extension_fields!(ctx, env, pieces)
    bodies, Dict{Symbol,Any}(n => slot isa Symbol ? rename(slot) : slot for (n, slot) in outputs), _kernel_storage(env, rename)
end
# The arguments of the method `f` that the build has something for. One with a default that it has nothing for is left out, as
# a call in a text leaves it out, and has its default: the loop behind `isnothing(mapped) ||` is then not built where
# `mapped` is `nothing`. Without examples of the inputs the build does not know which of them there are, and takes each.
Base.@nospecializeinfer function _entry_arguments(s, @nospecialize(f))
    names, kws = _julia_names(f.positional), _julia_names(f.keywords)
    isnothing(s.source.layouts) && return names, kws
    given = Symbol[n for n in Symbol[names; kws] if !isdefined(f.defaults, n) || _entry_has(s, n)]
    # Julia leaves out positional arguments from the last one on.
    names[1:something(findlast(in(given), names), 0)], filter(in(given), kws)
end
# A name that some text assigns is no value yet, so it does not count here (`_kernel_known_outside` counts it).
function _entry_has(s, k::Symbol)
    ctx = s.source
    haskey(s.records, k) || haskey(s.members, k) || isdefined(s.groups, k) || isdefined(s.methods, k) ||
        isdefined(s.constants, k) || isdefined(s.bindings, k) || k in ctx.entries || _declared(ctx, k) ||
        haskey(ctx.types, k) || haskey(ctx.layouts.values, k)
end
function _member_outputs!(outputs, ctx, s)
    for member in values(s.members)
        for (n, record) in member.scope.records
            # The name under which the record is carried is in the state's own scope, which keeps the record that
            # the state was set up with. The one that its holder reads has the record itself in that place, where
            # an equation of the state made it (`_kernel_outward`).
            slot = _record_get(member.scope.groups, n, nothing)
            slot isa Symbol && slot in ctx.build.given_back && record isa NamedTuple && !haskey(outputs, slot) || continue
            # A text can assign the name itself, `outer_p` beside a point `p` of the state `outer`: that is what it gives.
            own = get(ctx.build.text_names, slot, nothing)
            !isnothing(own) && own.name === slot && _declared(ctx, slot) && continue
            outputs[slot] = _pack!(ctx, _output_fields(ctx, record))
        end
        _member_outputs!(outputs, ctx, member.scope)
    end
end
# The method `name` of `states` where its name has no `!`, and `nothing` otherwise.
function _own_entry(@nospecialize(states::Tuple), name::Symbol)
    for i in 1:nfields(states)
        spec = getfield(states, i)
        spec isa _KernelState || continue
        table = getfield(spec, :methods)
        isdefined(table, name) || continue
        f = getfield(table, name)
        return f isa _KernelRoutine && !isnothing(f.own) ? f : nothing
    end
    nothing
end
# A transition that is a method without `!` gives what that method returns. A name that its text assigns and
# does not return is the method's own and no output, also where the state has a value of that name.
function _check_own_outputs(@nospecialize(states::Tuple), update::Symbol, selected)
    f = _own_entry(states, update)
    isnothing(f) && return
    for name in selected
        name in f.own && name ∉ f.returns || continue
        throw(ArgumentError("output `$name` is a name that the method `$(f.name)` assigns and does not return. A method " *
            "without `!` owns the names that it assigns, and a transition that is such a method gives what it returns: " *
            "add `$name` to its `return`, or name the method `$(f.name)!` if it is to change the state's `$name`"))
    end
end
# A named tuple whose fields an update can write is held as a record.
function _unpack_arguments!(s, @nospecialize(names::Tuple))
    for name in _julia_names(names)
        held = _kernel_ref(s, name)
        if held isa NamedTuple && haskey(s.records, name) && name in s.source.entries
            # An input with fields that `constants` fixes: the others can be written.
            union!(s.source.roots, _record_slots(held))
            continue
        end
        held === name && name in s.source.entries || continue
        record = _unpack!(s.source, name)
        record isa Symbol || (s.records[name] = record)
    end
end
kernel_method(ctx, states::Tuple, name::Symbol; kwargs...) =
    only(kernel_method(ctx, states, (name,); kwargs...))
kernel_method(ctx, s::_KernelState, entries; kwargs...) = kernel_method(ctx, (s,), entries; kwargs...)

# `bindings` holds the type of the user's function and stands before the `;`
# (`_standard_transition`).
Base.@nospecializeinfer function _kernel_entry(ctx, f::_KernelRoutine, @nospecialize(bindings::NamedTuple);
        constants=(;), groups=(;), check=Returns(nothing), supplied=nothing)
    env = _KernelScope(ctx, bindings, constants, groups, (;), Dict{Symbol,Any}())
    _bind_tables!(env)
    _unpack_arguments!(env, f.unpacked)
    # An argument with a default is omitted when its caller gives it no value. A
    # field of the state with the same name does not supply it: `supplied` names
    # the entry's values.
    has_value(n) = isnothing(supplied) ? _declared(ctx, n) : n in supplied
    # `given` asks the names of `bindings` and does not hold `bindings`: a
    # closure's type holds the types of what it captures, and Julia would
    # compile `findlast` and `filter` for this one once for every target.
    bound = _julia_names(fieldnames(typeof(bindings)))
    given(n) = !isdefined(f.defaults, n) || has_value(n) || n in bound || isdefined(groups, n)
    names = f.positional::Tuple{Vararg{Symbol}}
    positional = names[1:something(findlast(given, names), 0)]
    keywords = filter(given, f.keywords)
    args = map(positional) do n
        n === first(f.positional) ? get(groups, n, :self) : _kernel_ref(env, n)
    end
    body, results = _kernel_expand(env, f, args, NamedTuple{keywords}(map(n -> _kernel_ref(env,n), keywords)))
    _check_named(env, nothing)   # for a routine bound in place of another (kernel_extensions.jl)
    # A number fixed at build that an equation reads is set before the first step.
    isempty(env.prologue) || (body = Sequence(env.prologue..., body))
    body = only(_check_returned(ctx, Any[body]))
    for (n, record) in env.records
        record isa Union{_KernelBank,_NamedQuantities} || get!(results, n, record)
    end
    results = Dict{Symbol,Any}(n => _runs(x) ? _pack!(ctx, _output_fields(ctx, x)) : x for (n, x) in results)
    bodies = _join_parts!(ctx, _ask_names!(ctx, _check_left_out!(ctx, MethodInstruction[body], results), results), results)
    (body,), rename = _merge_copies!(ctx, bodies)
    ctx.build.renamed = rename
    check(body)
    MethodSpec(method_graph(ctx, body), body), Dict{Symbol,Any}(n => slot isa Symbol ? rename(slot) : slot for (n, slot) in results),
        _kernel_storage(env, rename)
end
kernel_method(ctx, f::_KernelRoutine; @nospecialize(bindings::NamedTuple=(;)), kwargs...) =
    first(_kernel_entry(ctx, f, bindings; kwargs...))

_kr_call(n, args...) = Expr(:call, GlobalRef(@__MODULE__, n), args...)
_kr_code(x) = Expr(:$, x)
_kr_scope_field(env, field) = Expr(:., env, QuoteNode(field))

# The field that an assignment writes, as in `t.field = value`: none that the build fixed of a state which
# the update was given whole (`_kernel_whole`). The call ends in the field's name, as that of a read does
# (`_src_port_hint`).
_kr_written(x, env) = Meta.isexpr(x, :., 2) && x.args[2] isa QuoteNode ?
    _kr_call(:_kernel_field, env, _kr_call(:_kernel_whole, env, _kr_member(x.args[1],env), x.args[2]), x.args[2]) :
    _kr_member(x, env)
# A name that the author spliced into a text, `$(:name)`, where a name of the text stands (`_kr_member`).
# An update's writes are collected before its text is built (`_kr_effects`), so a spliced name on the left
# side of an assignment in an update is refused here, alone or before `.field`, and reaches neither
# `_kernel_target`, which asks what the build knows of a name that is written, nor `_kernel_spliced`.
function _spliced_place(x)
    inner = only(x.args)
    name = inner isa QuoteNode && inner.value isa Symbol ? inner.value : nothing
    said = isnothing(name) ? "`$x`" : "`\$(:$name)`"
    "$said is spliced into the text where a name of the text stands, as on the left side of an assignment in an " *
        "update: a name there is looked up, and a spliced one is not. Write the name itself" *
        (isnothing(name) ? "" : ", `$name`")
end
function _kr_member(x, env; peek=false, field=peek ? :_kernel_peek : :_kernel_field, instance=nothing)
    x isa Symbol && return _kr_call(:_kernel_ref, env, QuoteNode(x))
    Meta.isexpr(x, :$, 1) && throw(ArgumentError(_spliced_place(x)))
    if Meta.isexpr(x, :., 2) && x.args[2] isa QuoteNode
        return _kr_call(field, env, _kr_member(x.args[1],env; field, instance), x.args[2])
    end
    if Meta.isexpr(x, :ref, 2) && x.args[2] isa Int
        return _kr_call(:_kernel_item, env, _kr_member(x.args[1],env; field, instance), x.args[2])
    end
    if Meta.isexpr(x, :kr_at, 2)
        # `values[family.scale]`, where the build knows the name `family.scale` (`_kr_chosen`).
        return _kr_call(field, env, _kr_member(x.args[1],env; field, instance),
            _kr_call(:_kernel_symbol, env, _kr_known(x.args[2],env)))
    end
    if Meta.isexpr(x, :tuple)
        return Expr(:tuple, (_kr_member(a,env; field, instance) for a in x.args)...)
    end
    if !isnothing(instance)
        lhs, rhs, caller = instance
        f = first(rhs.args)
        maker = isdefined(caller,f) ? getglobal(caller,f) : nothing
        kind = maker isa _KernelState ? "a held state" : maker isa ReactiveKernels.KernelSpec ? "a phase point" :
            "a held state or a phase point"
        line = _said_where(_kr_written(Expr(:(=),lhs,rhs)))
        throw(ArgumentError("$line makes $kind. Give `$(_statement_said(x))` a name first and pass that name as the input"))
    end
    throw(ArgumentError("expected a reactive field or method argument, got $x"))
end
_kr_isfield(x) = x isa Symbol || (Meta.isexpr(x, :., 2) && x.args[2] isa QuoteNode && _kr_isfield(x.args[1])) ||
    (Meta.isexpr(x, :kr_at, 2) && _kr_isfield(x.args[1]))

# In a bank of structured records, bank[i].field selects a slice of the
# corresponding field array along its leading axis. _ReadSlice also handles
# scalar fields in an ordinary vector.
function _kr_bank(x)
    Meta.isexpr(x, :., 2) && x.args[2] isa QuoteNode && Meta.isexpr(x.args[1], :ref) || return x
    bank, indices... = x.args[1].args
    Expr(:ref, Expr(:., bank, x.args[2]), indices...)
end

# `f(x; a, b.c, :d => v)` is `f(x; a=a, c=b.c, d=v)`. Written out, a keyword keeps its name
# when its value is replaced by a quantity. The left side of a `let` or of a loop, as `(; a, b) = r`, and the header of a
# function, as `f(x; a) = ...`, stay as they are written: they say what they bind.
function _kr_name_keywords(x)
    x isa Expr || return x
    args = Any[i == 1 && x.head in (:(=),:function) ? a : _kr_name_keywords(a) for (i,a) in enumerate(x.args)]
    x.head === :parameters || return Expr(x.head,args...)
    given = Any[]
    for a in args
        pair = Meta.isexpr(a,:call,3) && first(a.args) === :(=>) && a.args[2] isa QuoteNode && a.args[2].value isa Symbol
        if pair || a isa Symbol || Meta.isexpr(a,:.,2) && a.args[2] isa QuoteNode
            name = a isa Symbol ? a : a.args[2].value
            a = Expr(:kw,name,pair ? last(a.args) : a)
        end
        _give_keyword!(given,Meta.isexpr(a,:kw,2) ? first(a.args) : nothing,a,pair)
    end
    Expr(:parameters,(a for (_,a,_) in given)...)
end
# Adds the keyword `a` of the name `name` to those that a call has `given` before it. Where a pair or a splat gives one
# of two values for a name (`of_run`), Julia takes the later value. It refuses a name that is written twice, so both stay.
function _give_keyword!(given::Vector{Any}, name, a, of_run::Bool)
    at = isnothing(name) ? nothing : findfirst(g -> first(g) === name && (of_run || last(g)),given)
    isnothing(at) || deleteat!(given,at)
    push!(given,(name,a,of_run))
end

# The arguments of an anonymous function: names of its own, not quantities.
function _kr_own_names(header)
    header isa Symbol && return Symbol[header]
    Meta.isexpr(header,:tuple) && all(a -> a isa Symbol,header.args) && return Symbol[header.args...]
    throw(ArgumentError("write the arguments of the function `$header -> ...` as plain names"))
end
_kr_root(x) = Meta.isexpr(x,(:.,:ref,:kr_at)) ? _kr_root(first(x.args)) : x
_kernel_nested_entry(what) = throw(ArgumentError(
    "$what stands inside a larger expression; give the entry a name first, as in `entry = rows[i]`"))
_kernel_inner_entry(what) = throw(ArgumentError(
    "$what reads the field of an entry inside a function, a generator, a loop or a `let`; read the entries in a loop of a method, as in " *
    "`entry = rows[i]` there"))

# A field that a right side reads of a name which it gives a value itself by an assignment, as `r.b` in
# `v -> (r = (; b=v); sum(r.b))`, or nothing. An equation has the fields of quantities alone (`_kr_expr`), so this one would
# be the field of the state's `r`. `own` are the names that the functions, generators, loops and `let`s around `x` bind, whose
# fields stay as they are written, and `bound` the other names that the text around `x` gives a value.
function _kr_field_of_own(x, bound=_kr_assigned!(Set{Symbol}(),x), own=())
    x isa Expr && x.head ∉ (:quote,:inert,:$) || return nothing
    head, args = x.head, x.args
    look(part; own=own) = _kr_field_of_own(part,_kr_assigned!(copy(bound),part),own)
    if head === :call || (head === :. && Meta.isexpr(last(args),:tuple))
        # The function that a call calls stays as it is written.
        return _first_found(look,args[2:end])
    elseif head in (:.,:kr_at) && _kr_root(x) in bound && _kr_root(x) ∉ own
        return x
    elseif head === :->
        return look(last(args); own=(own...,_arrow_names(x)...))
    elseif head === :generator || _binds_names(x)
        found = Any[]
        (head === :generator ? _walk_generator : _walk_names)((part,names) -> (push!(found,look(part; own=(own...,names...))); part),x)
        return _first_found(identity,found)
    end
    _first_found(look,args)
end
function _first_found(look, parts)
    for part in parts
        found = look(part)
        isnothing(found) || return found
    end
    nothing
end
# The names that `x` gives a value, without those of a part of it that has names of its own (`_binds_names`).
function _kr_assigned!(names, x)
    x isa Expr && x.head ∉ (:quote,:inert,:$,:->,:generator) && !_binds_names(x) || return names
    if x.head in (:tuple,:parameters)
        # `=` names a field here.
        foreach(a -> _kr_assigned!(names,Meta.isexpr(a,(:(=),:kw)) ? last(a.args) : a),x.args)
        return names
    end
    (x.head === :(=) || haskey(_kr_updates,x.head)) && _kr_names_given!(names,first(x.args))
    foreach(a -> _kr_assigned!(names,a),x.args)
    names
end
function _kr_names_given!(names, x)
    x isa Symbol && push!(names,x)
    Meta.isexpr(x,(:tuple,:parameters,:...)) && foreach(a -> _kr_names_given!(names,a),x.args)
    Meta.isexpr(x,:(::)) && _kr_names_given!(names,first(x.args))
    names
end

# An equation that reads `rows[i].moment` in a larger expression, or at a
# computed index, becomes several: the entry and its index get names of their
# own, as `_entry_field!` gives them in an update. A read under a condition stays,
# because taking the entry first would read it on every path. One that reads a
# name of a `let` around it, which `own` lists, has no value in front of the line,
# and neither has one at a name of a loop or a function around it, as in `each`.
function _kr_name_entries!(eqs, x; whole=false, own=(), each=())
    x isa Expr && x.head ∉ (:->, :generator, :quote, :if, :&&, :||) || return x
    _binds_names(x) && return _walk_names(x) do part, names
        x.head === :let ? _kr_name_entries!(eqs, part; own=(own..., names...), each) :
            _kr_name_entries!(eqs, part; own, each=(each..., names...))
    end
    name(value, stem) = (push!(eqs, Expr(:(=), gensym(stem), value)); first(last(eqs).args))
    if _is_entry_field(x)
        (_kr_root(x) in own || _kr_root(x) in each) && return x
        _reads_any(x, each) && throw(ArgumentError("`$(_said_text(x))` reads the field of an entry at a name that a loop or a " *
            "function around it binds; read the entries in a loop of a method, as in `entry = rows[i]` there"))
        _reads_any(x, own) && throw(ArgumentError(
            "`$(_said_text(x))` reads the field of an entry at a name that a `let` around it binds; write what the `let` " *
            "binds as lines before this one, under names that the state does not have"))
        bank, i = x.args[1].args
        _kr_is_open_index(i) && return x
        i = _kr_name_entries!(eqs, i)
        _is_entry_index(i) || (i = name(i, :index))
        x = Expr(:., Expr(:ref, bank, i), x.args[2])
        return whole ? x : name(x, :entry)
    end
    Expr(x.head, (_can_be_skipped(x, i) ? a :
        _kr_name_entries!(eqs, a; own, each, whole=whole && x.head in (:tuple, :parameters, :kw, :(=))) for (i, a) in enumerate(x.args))...)
end

# How the name begins that such an equation makes for the whole value; the names on the left follow (`_said_holder`).
const _WHOLE_VALUE = "#record#"
# `(; a, b) = pair` among a state's equations is an equation for each name, `a = pair.a` and `b = pair.b`. A value that
# has no name, as in `(; a, b) = f(x)`, is taken once, under a name that the build makes of the names on the left: the
# same in every session, and one for each such line of a state, since a state gives a name its value in one equation.
# With these equations comes that name, in a tuple, or none (`_kernel_scratch!`). `nothing` for every other line. A named
# tuple that stands on the right as it is written has words of its own (`_kr_assign_leaf`).
function _kr_field_equations(lhs, rhs)
    Meta.isexpr(lhs,:tuple,1) && Meta.isexpr(only(lhs.args),:parameters) && !_is_record(rhs) || return nothing
    names = only(lhs.args).args
    !isempty(names) && all(n -> n isa Symbol,names) || throw(ArgumentError(
        "`$lhs = $(_kr_written(rhs))` stands among the equations of a state, where such a line gives names their values: " *
        "write plain names between the `;` and the `)`, as in `(; low, high) = ends`"))
    whole = _is_dotted_name(rhs) ? rhs : Symbol(_WHOLE_VALUE,join(names,'#'))
    made = whole === rhs ? () : (whole,)
    # A refusal of the equation that takes the value shows the author's line (`_kr_written`).
    table = get(task_local_storage(),_AS_WRITTEN,nothing)
    isnothing(table) || foreach(n -> table[Expr(:(=),n,rhs)] = Expr(:(=),lhs,_kr_written(rhs)),made)
    made, Expr(:block,(Expr(:(=),n,rhs) for n in made)...,
        (Expr(:(=),n,Expr(:.,whole,QuoteNode(n))) for n in names)...)
end

# How a refusal shows the name `n` of a state or of a phase point: `(; a, b)` where such a line made it.
function _said_holder(n::Symbol)
    text = String(n)
    startswith(text,_WHOLE_VALUE) ? "(; $(replace(chopprefix(text,_WHOLE_VALUE),'#' => ", ")))" : text
end

# `own` are the names that belong to the anonymous functions and the generators
# around `x`. With `target`, `x` is the left side of an assignment: the
# quantities it writes, and with `part` one entry or slice of the quantity is written. `whole` says that `x` is no part of
# a larger value.
function _kr_expr(x, env, caller, own=(); target=false, part=false, whole=true, single=false)
    x isa Union{Symbol,Expr} && _kr_isfield(x) && _kr_root(x) in own && return x
    # Such a field has a name by now (`_entry_field!`, `_kr_name_entries!`),
    # which it cannot get inside a function, a generator or a loop, or in an arm.
    _is_entry_field(x) && _kr_root(x) ∉ own && (isempty(own) ? _kernel_nested_entry("`$x`") : _kernel_inner_entry("`$x`"))
    _kr_root(x) in own || (x = _kr_bank(x))
    x isa QuoteNode && return x
    # The author's own `$name`: a quantity by its name, which no lookup sees (`_kernel_spliced`).
    Meta.isexpr(x, :$, 1) && return Expr(:$, _kr_call(:_kernel_spliced, env, only(x.args)))
    x isa Symbol && _kernel_literal(x) && return x
    if _kr_isfield(x)
        # A name that held a value of the build takes a quantity when it is
        # assigned. A number fixed at build is a quantity where an equation reads it.
        target && x isa Symbol && return _kr_code(_kr_call(part ? :_kernel_part_target : :_kernel_target, env, QuoteNode(x)))
        read = single ? :_kernel_single_slot : :_kernel_slots
        return _kr_code(target ? _kr_call(:_kernel_written_slots, string(x), _kr_written(x,env)) : _kr_call(read, env, _kr_member(x,env)))
    end
    x isa Expr || return x
    if target && x.head === :tuple
        return Expr(:tuple,(_kr_expr(a,env,caller,own; target) for a in x.args)...)
    elseif target && x.head === :ref
        return Expr(:ref,_kr_expr(first(x.args),env,caller,own; target,part=true),
            (_kr_expr(a,env,caller,own) for a in x.args[2:end])...)
    end
    # A function, or an index into a tuple, takes the whole argument as one value.
    operand(a, own=own) = _kr_isfield(a) && !_kernel_literal(a) && _kr_root(a) ∉ own ?
        _kr_code(_kr_call(:_kernel_expression_value, env, _kr_member(a,env))) : _kr_expr(a,env,caller,own; whole=false)
    x.head === :kw && return Expr(:kw,first(x.args),operand(last(x.args)))
    x.head === :... && return Expr(:...,operand(only(x.args)))
    if x.head === :->
        header, body = x.args
        return Expr(:->,header,operand(body,(own...,_arrow_names(x)...)))
    end
    x.head === :generator && return _walk_generator((part,names) -> operand(part,(own...,names...)),x)
    _binds_names(x) && return _walk_names((part,names) -> operand(part,(own...,names...)),x)
    if x.head === :call || (x.head === :. && Meta.isexpr(last(x.args), :tuple))
        f, args... = x.args
        # A literal conversion type is part of the call, including in the suggested copy(convert(T, x)).
        if length(args) == 2 && Meta.isexpr(first(args), :curly) && _julias_name(f, caller) === :convert
            T = _conversion_type(first(args), caller)
            isnothing(T) || return Expr(:call, f, QuoteNode(T), operand(last(args)))
        end
        ys = Any[operand(a) for a in args]
        # A module function stays in its equation, even inside another call.
        # When its first argument is a state, check for a method of the same name.
        if x.head === :call && f isa Symbol && Base.isidentifier(f) && isdefined(caller, f) && f ∉ own
            i = _first_positional(args)
            if !isnothing(i) && _is_dotted_name(args[i]) && !_kernel_literal(args[i]) && _kr_root(args[i]) ∉ own
                receiver = args[i]
                root, path = _default_path(receiver)
                ys[i] = _kr_code(_kr_call(:_kernel_operand, env, caller, QuoteNode(f), QuoteNode(root), QuoteNode(path),
                    _kr_member(receiver, env)))
            end
        end
        at = _reduced_function(f,args,caller)
        isnothing(at) || (ys[at] = args[at])
        return Expr(x.head,f,ys...)
    end
    # `a < b < c` has its operators at the even places. They are Julia's functions, as the head of a call is.
    x.head === :comparison && return Expr(:comparison,(iseven(i) ? a : operand(a) for (i,a) in enumerate(x.args))...)
    # Those of Julia's that say an expression in another way are written out already (`_forms_written_out`).
    x.head === :macrocall && _refuse("`$(_kr_macro_name(first(x.args)))` in an expression", "write out what the macro makes of " *
        "its text, or call a function of your own that uses it")
    # So does a part of any larger value, as `p` in `x > 0 ? p : q` and in `f((p, q))`. A tuple that is the whole right side
    # stands for the quantities of its names, which go to those of the left side one by one.
    several = whole && x.head === :tuple
    Expr(x.head,(several ? _kr_expr(a,env,caller,own; whole=false) : operand(a) for a in x.args)...)
end

# Julia wraps the condition of an elseif in a single-expression source block.
function _kr_condition(x)
    Meta.isexpr(x,:block) || return x
    parts = filter(y -> !(y isa LineNumberNode), x.args)
    length(parts) == 1 || throw(ArgumentError("expected one kernel condition"))
    only(parts)
end

# `code`, which builds the call `x`, after the build is told the call as the text has it: a refusal that names two calls
# says both so (`_refuse_two_calls`).
_kr_says_call(x, env, code) = Meta.isexpr(x,:call) && first(x.args) isa Symbol && endswith(String(first(x.args)),"!") ?
    Expr(:block,_kr_call(:_kernel_says_call!,env,_statement_said(_call_written(x))),code) : code

# `only_saves_work(c)` as the condition of an `if` (kernel_syntax.jl refuses it elsewhere).
_kr_guarded(x) = Meta.isexpr(x,:call,2) && _guard_name(x.args[1])

# A guard (`only_saves_work`) always gets a predicate of its own, also where
# its condition is a field: the predicate's name is what marks the branch.
function _kr_test(x, env, line, caller, guard=false, of=nothing)
    x = _kr_condition(x)
    ctx = _kr_scope_field(env,:source)
    !guard && _kr_isfield(x) && return _kr_call(:_source_slot,ctx,_kr_call(:_kernel_slots,env,_kr_member(x,env)))
    name,scope = gensym(:predicate),gensym(:scope)
    equation = _kr_assign(name,x,scope,line,caller,true,_kr_said(Expr(:(=),name,x),of))
    _kr_call(:_kernel_predicate,Expr(:->,scope,equation),env,QuoteNode(name),guard)
end

Base.@nospecializeinfer function _kernel_predicate(@nospecialize(build),s,tag::Symbol,guard::Bool=false)
    name = _source_predicate(s.source,guard)
    build(_kernel_subscope(s,merge(s.arguments,Dict{Symbol,Any}(tag => name)),s.handed))
    name
end

# Whether `name` is a value that the update being built assigns and owns, and no argument of it. The scope
# may be that of a kernel's equations, where the same name stands for what the kernel was given.
function _kernel_owns(s,name::Symbol)
    slot = get(s.source.build.frame.own,name,nothing)
    isnothing(slot) && return false
    held = _kernel_ref(s,name)
    !(held isa Symbol) || held === slot
end
# The name in `bindings` of the function that a call of `name` calls, or nothing. An argument stands for what
# the call of the update gave it. A name that the update owns holds its value, which no call can call, so the
# call calls what the name is outside the update. The text of an extension names nothing of `bindings`.
function _kernel_called(s,name::Symbol)
    actual = if !_kernel_owns(s,name)
        _kernel_ref(s,name)
    elseif isnothing(s.reader)
        _kernel_named(s,name)
    end
    actual isa Symbol && isdefined(s.bindings,actual) ? actual : nothing
end
_kernel_has_binding(s,name::Symbol) = !isnothing(_kernel_called(s,name))
Base.@nospecializeinfer _kernel_uses_binding(s,@nospecialize(names::Tuple)) = any(n -> _kernel_has_binding(s,n),_julia_names(names))

# Whether a plain name among the arguments of a call hands the call a function
# of `bindings`. `_kernel_has_binding` is the question for the name that a call
# calls, which is looked up in `bindings` first. An argument is another matter:
# a value of the method wins. The method has a value of a name where a state's
# text assigns the name, in an equation or in any method, and where the build
# has a quantity of the name already, as for every name given in `inputs`. So
# `energy = energy(q, p)` calls the function, and `energy - before` after it
# reads the value. A name that `bindings` alone knows is the function.
# The names that the texts assign are one set for the build
# (`_BuildFacts.assigned`): a name that one state of the method assigns is the
# value in the text of every state of it.
# `slot` is the name as the scope resolves it (`_kernel_ref`).
_kernel_is_function(s,slot::Symbol) = isdefined(s.bindings,slot) && !_declared(s.source,slot) &&
    slot ∉ s.source.build.assigned
function _kernel_gives_function(s,name::Symbol)
    actual = _kernel_ref(s,name)
    actual isa Symbol && _kernel_is_function(s,actual)
end
Base.@nospecializeinfer _kernel_given_function(s,@nospecialize(names::Tuple)) = any(n -> _kernel_gives_function(s,n),_julia_names(names))
# The names that the calls inside an expression call, and the plain names among their arguments.
Base.@nospecializeinfer _kernel_uses_binding(s,@nospecialize(callees::Tuple),@nospecialize(given::Tuple)) =
    _kernel_uses_binding(s,callees) || _kernel_given_function(s,given)

# The scalar layout of a supplied callable's result. Scalar type inference
# inspects code. It never evaluates the callable, and opaque array axes still
# need a hint.
struct _CallableLayout <: Function
    callable::Any
end
function (c::_CallableLayout)(args)
    T = Base.promote_op(c.callable,Any[typeof(a) for a in args]...)
    isconcretetype(T) && isbitstype(T) && T <: Number ? zero(T) : _unknown_layout
end

# A kernel in `bindings` that names its results, as `want=(; value=:value, slope=:slope)` does.
Base.@nospecializeinfer _names_results(@nospecialize(kernel)) = kernel isa PureKernel &&
    getfield(kernel,:want) isa NamedTuple && all(n -> n isa Symbol,Any[getfield(kernel,:want)...])

# The same kernel with its results by position, in the order it names them. A call of it gives several as a tuple, and
# one as it is.
Base.@nospecializeinfer _by_position(@nospecialize(kernel::PureKernel)) = PureKernel(getfield(kernel,:spec);
    have=getfield(kernel,:have),want=Tuple(getfield(kernel,:want)),types=getfield(kernel,:types))
Base.@nospecializeinfer function _by_position(@nospecialize(bindings::NamedTuple), name::Symbol)
    kernel = _sampler_binding(name,getfield(bindings,name))
    _names_results(kernel) ? merge(bindings,NamedTuple{(name,)}((_by_position(kernel),))) : bindings
end

# `hints=(; f=(; value=x, slope=y))` is an example of what the function f returns. Whether there is one for f, by the
# names of its results.
function _results_hinted(ctx, name, actual, fields)
    !isnothing(ctx.layouts) && haskey(ctx.layouts.values,actual) || return false
    example = _given_example(ctx.layouts,actual)
    example isa NamedTuple && issetequal(_julia_names(fieldnames(typeof(example))),fields) || throw(ArgumentError(
        "the hint for $name describes $(example isa NamedTuple ? keys(example) : typeof(example)), " *
        "but it returns (; $(join(fields, ", ")))"))
    true
end
_hint_results!(ctx, name, actual, slots, fields) = _results_hinted(ctx,name,actual,fields) &&
    foreach((slot,n) -> _hand_example!(ctx,slot,x -> getfield(_given_example(x,actual),n)),slots,fields)
# The same for the quantity `joint` of all results together.
_hint_joint!(ctx, name, actual, joint, fields) = _results_hinted(ctx,name,actual,fields) &&
    _hand_example!(ctx,joint,x -> Tuple(Any[getfield(_given_example(x,actual),n) for n in fields]))

# `r = f(x)` as an equation, of a state or of a pure kernel that is given `f`.
# Every result is a quantity, and `r` is the named tuple of them, which other
# equations read as one value. The quantity of all results together takes its
# shape from the call, or from the results where `hints` gives an example of
# each, as that of `a, b = f(x)` does from `a` and `b` (`_kr_assign`).
# `a, b = f(x)` itself takes the results by their place, in the order `f` names
# them, as in an update. There `dest` is the quantity of all results together,
# and its equations read it as a tuple.
Base.@nospecializeinfer function _kernel_bound_equation(s, dest::Symbol, name, actual, @nospecialize(kernel::PureKernel),
        @nospecialize(args::Tuple))
    ctx = s.source
    fields = _julia_names(fieldnames(typeof(getfield(kernel,:want))))
    flat, named = _by_position(kernel), _NamedResults(dest,fields,actual,true)
    # `a, b = f(x)` comes here with a rule from `a` and `b` to `dest`.
    parted = isnothing(ctx.layouts) ? nothing :
        findfirst(rule -> rule.infer === _layout_tuple && rule.outputs == (dest,),ctx.layouts.rules)
    if !isnothing(parted)
        length(ctx.layouts.rules[parted].inputs) == length(fields) || _refuse_places(name,fields)
        _bound_layout!(ctx,name,dest,args,flat,named)
        _hint_joint!(ctx,name,actual,dest,fields)
        return _source_recipe(ctx,true,dest,flat,args)
    end
    # A call with one result gives it as it is, so the quantity of the result takes the call itself.
    joint = length(fields) == 1 ? nothing : _free_slot(ctx,Symbol("#joint",length(ctx.quantities)+1))
    if !isnothing(joint)
        _bound_layout!(ctx,name,joint,args,flat,named)
        _source_recipe(ctx,true,joint,flat,args)
    end
    slots = Symbol[_field_slot(ctx,Symbol(dest,:_,n),n) for n in fields]
    foreach((slot,n) -> ctx.projections[dest => n] = slot,slots,fields)
    if isnothing(joint)
        _bound_layout!(ctx,name,only(slots),args,flat,named)
        _source_recipe(ctx,true,only(slots),flat,args)
    else
        for (i,slot) in enumerate(slots)
            _source_recipe(ctx,true,slot,_tuple_part(i),(joint,))
            _layout_rule!(xs -> only(xs)[i],ctx,(slot,),(joint,))
        end
        _layout_rule!(_layout_tuple,ctx,(joint,),Tuple(slots))
    end
    _hint_results!(ctx,name,actual,slots,fields)
    record = _pack!(ctx,NamedTuple{Tuple(fields)}(Tuple(slots)))
    _source_recipe(ctx,true,dest,PureKernel(_phase_identity; have=(:x,),want=:value),(record,))
    _layout_rule!(only,ctx,(dest,),(record,))
    Sequence()
end

# The quantities that take the named results `fields` of the call of `name` in
# an update. `r = f(x)` makes `r` the record of them, or uses the record `r`
# names already, and `a, b = f(x)` takes them by position, in the order `f`
# names them. `home` is the scope of the statement: a record made here is known
# there too, where a later line reads `r.a`, also when an argument of the call
# was computed first in a scope of its own.
Base.@nospecializeinfer function _kernel_result_slots(s, home, @nospecialize(dest), @nospecialize(target), name, fields)
    ctx = s.source
    described = "(; $(join(fields, ", ")))"
    held = target isa _Name ? _leave_known!(s,target.name,_kernel_there(s,target.name)) : target
    if held isa NamedTuple
        issetequal(_julia_names(fieldnames(typeof(held))),fields) && all(n -> getfield(held,n) isa Symbol,fields) ||
            throw(ArgumentError("$name returns the record $described, which a record with the fields $(keys(held)) cannot take"))
        return _result_slots!(s,target,held,fields)
    elseif target isa _Name && held isa Symbol && held !== :self && !_declared(ctx,held)
        record = NamedTuple{Tuple(fields)}(Tuple(Symbol[_field_slot(ctx,Symbol(held,:_,n),n) for n in fields]))
        for scope in (home,s)
            (haskey(scope.arguments,target.name) ? scope.arguments : scope.records)[target.name] = record
        end
        # `hints=(; r=(; slope=x))` gives examples for the fields of `r`.
        example = isnothing(ctx.layouts) || !haskey(ctx.layouts.values,held) ? nothing : _given_example(ctx.layouts,held)
        example isa NamedTuple && foreach(n -> isdefined(record,n) &&
                _hand_example!(ctx,getfield(record,n),x -> getfield(_given_example(x,held),n)),
            _julia_names(fieldnames(typeof(example))))
        return _result_slots!(s,target,record,fields)
    elseif isnothing(target) && dest isa Tuple && nfields(dest) == length(fields)
        return Symbol[_source_names(ctx,dest)...]
    end
    _refuse_places(name,fields)
end
# The left side of a call of `name` is none that its results `fields` can go to: it has more names or fewer, or it is
# one that holds another value.
function _refuse_places(name, fields)
    described = "(; $(join(fields, ", ")))"
    throw(ArgumentError("$name returns the record $described; give it a name of its own, as in `r = $name(...)`, " *
        "or name its results, as in `$described = $name(...)`"))
end

# The quantities of the results `fields` in the record of `target`. The build writes down which result of which name each
# of them is, for the words of a refusal. A field that is written with the dot, as `s.r = f(x)`, has no name here.
Base.@nospecializeinfer function _result_slots!(s, @nospecialize(target), @nospecialize(record::NamedTuple), fields)
    slots = Symbol[getfield(record,n) for n in fields]
    target isa _Name && foreach((slot,n) -> s.source.build.results[slot] = _called_here(s,target.name) => n,slots,fields)
    slots
end
# What the build calls `name`, a name that the update assigns: the update's own, or the state's.
_called_here(s, name::Symbol) = get(s.source.build.frame.own,name,name)

# `r = f(x)` in an update, for an `f` that names its results. Every result is a
# quantity of its own, as every field of a record is, and `r` names the record:
# `r.value` reads one result, and `(; value, slope) = f(x)` names them. The
# method holds no named tuple when it runs.
Base.@nospecializeinfer function _kernel_bound_record(s, home, @nospecialize(dest), @nospecialize(target), name, actual,
        @nospecialize(kernel::PureKernel), @nospecialize(args::Tuple))
    ctx = s.source
    fields = _julia_names(fieldnames(typeof(getfield(kernel,:want))))
    slots = _kernel_result_slots(s,home,dest,target,name,fields)
    foreach(n -> _source_slot(ctx,n),slots)
    results = Tuple(slots)
    _hint_results!(ctx,name,actual,slots,fields)
    flat = _by_position(kernel)
    # `a, b = f(x)` and `s.r = f(x)` have no `r` here.
    named = target isa _Name ? _NamedResults(_called_here(s,target.name),fields,actual,false) : nothing
    # A call with one result gives it as it is, where several are taken apart.
    _bound_layout!(ctx,name,length(results) == 1 ? only(results) : results,args,flat,named)
    _source_recipe(ctx,false,results,flat,args)
end

Base.@nospecializeinfer function _kernel_bound_call(s, derived, @nospecialize(dest), name, @nospecialize(args::Tuple),
        @nospecialize(target=nothing), home=s, @nospecialize(line=nothing))
    actual = _kernel_called(s,name)::Symbol
    getfield(s.bindings,actual) isa Union{_KernelRoutine,_KernelLayer} && throw(ArgumentError(
        "$name is an update passed as an argument; name the argument with a final `!`, as in `$(name)!(...)`, to use the value it returns"))
    _kernel_bound_kernel(s,home,derived,dest,name,actual,_sampler_binding(actual,getfield(s.bindings,actual)),args,target,
        line)
end

# `r = pair(x; s=2.0)` in an update, for a kernel `pair` of the module with the results `fields`, where the call has a
# keyword or a splat, or leaves out an argument. ReactiveKernels has bound the call in `kernel`, an equation of its own
# whose `ports` stand for the quantities `names`. The results go where those of a call by position go
# (`_kernel_bound_record`), in the order in which `pair` names them.
Base.@nospecializeinfer function _kernel_results_call(s, @nospecialize(dest), @nospecialize(target), @nospecialize(f),
        @nospecialize(fields::Tuple), @nospecialize(kernel), @nospecialize(ports::Tuple), @nospecialize(names::Tuple),
        @nospecialize(results::Tuple), call::Expr, place::_TextPlace, @nospecialize(later::Tuple=()))
    _check_kernels_there(place)
    ctx, fields = s.source, _julia_names(fields)
    slots = _kernel_result_slots(s,s,dest,target,f,fields)
    foreach(n -> _source_slot(ctx,n),slots)
    outputs = Tuple(slots)
    f isa Symbol && _hint_results!(ctx,f,f,slots,fields)
    if !isnothing(ctx.layouts)
        named = target isa _Name && f isa Symbol ? _NamedResults(_called_here(s,target.name),fields,f,false) : nothing
        shapes = _ResultsLayout(_MathLayout(_julia_names(ports),Any[call],place,later))
        _layout_rule!(_CallLayout(f isa Symbol ? f : nothing,shapes,named),ctx,outputs,names)
    end
    _source_recipe(ctx,false,outputs,_pure_kernel(kernel,ports,results,nothing),names)
end

# `a, b = pair(x)` among the equations of a state, for a kernel `pair` of the module. `dest` is the quantity of all results
# together, a tuple in the order in which `pair` names them, from which the `count` names of the line take theirs
# (`_kr_assign`). A function of `bindings` has the same quantity (`_kernel_bound_equation`), and `f` can be `M.pair` here,
# which no name in `hints` stands for.
Base.@nospecializeinfer function _kernel_joint_call(s, dest::Symbol, count::Int, @nospecialize(f), @nospecialize(fields::Tuple),
        @nospecialize(kernel), @nospecialize(ports::Tuple), @nospecialize(names::Tuple), @nospecialize(results::Tuple),
        call::Expr, place::_TextPlace, @nospecialize(later::Tuple=()))
    _check_kernels_there(place)
    ctx, fields = s.source, _julia_names(fields)
    # Under one name, as in `r = pair(x)`, this line would make a phase point there.
    count == length(fields) || throw(ArgumentError("$f returns the $(length(fields)) results $(join(fields, ", ")), and " *
        "the line has $count names; give each result a name, as in `$(join(fields, ", ")) = $f(...)`"))
    if !isnothing(ctx.layouts)
        named = f isa Symbol ? _NamedResults(dest,fields,f,true) : nothing
        shapes = _ResultsLayout(_MathLayout(_julia_names(ports),Any[call],place,later))
        _layout_rule!(_CallLayout(f isa Symbol ? f : nothing,shapes,named),ctx,(dest,),names)
    end
    f isa Symbol && _hint_joint!(ctx,f,f,dest,fields)
    _source_recipe(ctx,true,dest,_pure_kernel(kernel,ports,results,nothing),names)
end

# What an argument of a call stands for that the build makes itself: a quantity, or `nothing`. No value of the run is
# `nothing`, so it stays what the build knows. The text writes it out, or reads it by a name that is known to be it or
# that `constants` gives. A tuple of parts, as `map` makes one, is one argument and becomes one quantity.
Base.@nospecializeinfer function _kernel_argument(s, @nospecialize(x))
    absent = x isa Symbol ? x === :nothing ||
        isdefined(s.constants,x) && x ∉ s.source.entries && isnothing(getfield(s.constants,x)) :
        x isa _Built && isnothing(x.value)
    absent ? _Built(nothing) : _kernel_expression_value(s,x)
end

# The kernel and the arguments of a call that hands `kernel` a `nothing` among `args`: a kernel of one equation that
# calls `kernel` with each `nothing` written out, as an equation that calls a kernel of the module has it, and takes the
# other arguments. Its results have the names that those of `kernel` have.
Base.@nospecializeinfer function _kernel_with_nothing(s, @nospecialize(dest), name, @nospecialize(kernel),
        @nospecialize(args::Tuple))
    data, inputs, call, kept = Any[], Symbol[], Any[:called], Int[]
    for a in args
        a isa _Built && (push!(call,:nothing); continue)
        push!(data,a)
        for _ in _source_names(s.source,a)
            push!(inputs,Symbol(:given_,length(inputs) + 1))
            push!(call,last(inputs))
            push!(kept,length(call) - 1)
        end
    end
    inner = kernel isa MappedKernel ? getfield(kernel,:kernel) : kernel
    if inner isa PureKernel
        have, want = getfield(inner,:have), getfield(inner,:want)
        length(call) - 1 == length(have) || throw(ArgumentError(
            "$name takes the arguments $(Tuple(have)); the call gives $(length(call) - 1)"))
        wanted = want isa Symbol ? (want,) : Tuple(want)
        spec = getfield(inner,:spec)
        # A kernel whose inputs and results are those of its definition is called as the module's is.
        whole = spec isa ReactiveKernels.KernelSpec && Tuple(getfield(spec,:have_names)) == have &&
            Tuple(getfield(spec,:want_names)) == wanted
        called = whole ? spec : getfield(want isa NamedTuple ? _by_position(inner) : inner,:prepared)
        results = ntuple(i -> Symbol(:result_,i),length(wanted))
        want = want isa Symbol ? only(results) : want isa NamedTuple ? NamedTuple{keys(want)}(results) : results
    elseif inner isa BlackBoxKernel && isnothing(getfield(inner,:jax)) && isnothing(getfield(getfield(inner,:native),:into!))
        called = getfield(getfield(inner,:native),:callable)
        results = ntuple(i -> Symbol(:result_,i),length(_source_names(s.source,dest)))
        want = length(results) == 1 ? only(results) : results
    else
        # An implementation of its own takes values of the run alone.
        _kernel_slots(s,_Built(nothing))
    end
    taken = length(results) == 1 ? only(results) : Expr(:tuple,results...)
    definition = Expr(:(=),Expr(:call,name,inputs...),Expr(:block,Expr(:(=),taken,Expr(:call,call...))))
    one = PureKernel(ReactiveKernels.KernelSpec(definition; mod=@__MODULE__, bindings=(; called)); have=Tuple(inputs),want)
    # What a function returns can be the same array at every call (`_kernel_filled_call`).
    inner isa BlackBoxKernel && (one = _filled_kernel(one))
    kernel isa MappedKernel && (one = MappedKernel(one; mapped=getfield(kernel,:mapped)[kept]))
    one, Tuple(data)
end

# The call of the bound `kernel` that `name` stands for, whose hint is that of `actual`. `line` is the author's line for
# one target of an update (`_check_one_value`), which takes the results of a function that names them and no one value.
Base.@nospecializeinfer function _kernel_bound_kernel(s, home, derived, @nospecialize(dest), name, actual::Symbol,
        @nospecialize(kernel), @nospecialize(args::Tuple), @nospecialize(target), @nospecialize(line=nothing))
    _whole_identities!(s.source,name,kernel,Tuple(Any[a isa _Built ? QuoteNode(a.value) : a for a in args]))
    any(a -> a isa _Built,args) && ((kernel,args) = _kernel_with_nothing(s,dest,name,kernel,args))
    if _names_results(kernel)
        derived || return _kernel_bound_record(s,home,dest,target,name,actual,kernel,args)
        dest isa Symbol && return _kernel_bound_equation(s,dest,name,actual,kernel,args)
    end
    isnothing(line) || _check_one_value(s,(target,),line)
    called = kernel
    if !isnothing(s.source.layouts) && haskey(s.source.layouts.values,actual)
        # `hints=(; f=result)` is an example of what the function f returns.
        example = _given_example(s.source.layouts,actual)
        outputs = _source_names(s.source,dest)
        examples = dest isa Symbol ? (example,) : Tuple(example)
        length(outputs) == length(examples) || throw(ArgumentError(
            "the hint for $name has $(length(examples)) values, but its call assigns $(length(outputs))"))
        for (i,n) in enumerate(outputs)
            _hand_example!(s.source,n,dest isa Symbol ? x -> _given_example(x,actual) : x -> Tuple(_given_example(x,actual))[i])
        end
        # The check names the function as `hints` does. The text can call it by another name, as by that of an
        # argument that was given it.
        called = _checked_result(actual,kernel,examples)
    end
    _bound_layout!(s.source,name,dest,args,kernel)
    _source_recipe(s.source,derived,dest,called,args)
end

# `(values, slopes) = Expr(:kr_map, cell, (A, b), (2, 0), (:value, :slope), (true, false))`:
# the kernel `cell` at every slice of the last axis of the arguments with a
# rank, and each of its named results over all slices as one array.
function _kr_map(lhs, rhs, env, caller)
    cell, arguments, ranks, results, numbers = rhs.args
    operands = (_kr_call(:_kernel_operand,env,_kr_member(a,env)) for a in arguments.args)
    _kr_call(:_kernel_map,env,_src_name(_kr_expr(lhs,env,caller; target=true)),QuoteNode(cell),_kr_outer(cell,caller),
        Expr(:tuple,operands...),ranks,QuoteNode(results),numbers)
end
Base.@nospecializeinfer function _kernel_map(s, @nospecialize(dest), name::Symbol, @nospecialize(outer),
        @nospecialize(args::Tuple), ranks::Tuple, results::Tuple, numbers::Tuple)
    cell = _kernel_has_binding(s,name) ? getfield(s.bindings,_kernel_called(s,name)::Symbol) : outer
    # A kernel given where the method is built arrives with its inputs chosen.
    have = cell isa PureKernel ? getfield(cell,:have) : nothing
    cell isa PureKernel && (cell = getfield(cell,:spec))
    cell isa _KernelState && _state_as_kernel(cell, "the cell of a comprehension calls a kernel")
    cell isa ReactiveKernels.KernelSpec || throw(ArgumentError(
        "the cell of a comprehension calls a kernel, and $name is " *
        (isnothing(cell) ? "not defined" : cell isa Function ? "a Julia function; write the cell as a kernel of its own" :
            "a $(nameof(typeof(cell)))")))
    have = something(have,Tuple(getfield(cell,:have_names)))
    nfields(args) == length(have) || throw(ArgumentError(
        "$name takes $(join(have,", ")), and the comprehension gives it $(nfields(args)) values"))
    for r in results
        haskey(getfield(cell,:ports),r) && r ∉ have || throw(ArgumentError(
            "$name has no result $r to read; it computes $(join(filter(∉(have),getfield(cell,:port_order)),", "))"))
    end
    ctx = s.source
    deps = _source_names(ctx,args)
    length(deps) == length(have) || throw(ArgumentError(
        "the comprehension over $name gives its cell a group of values; give it one value for each of $(join(have,", "))"))
    mapped = map(>(0),ranks)
    kernel = _pure_kernel(cell,have,length(results) == 1 ? only(results) : results,
        _slice_ports(_source_ports(ctx,have,deps),mapped))
    if !isnothing(ctx.layouts)
        plan = ReactiveKernels.plan(cell; have, want=results)
        one = _CutLayout(getfield(cell,:graph),getfield(cell,:ports),plan,_julia_names(results),false)
        _layout_rule!(_MappedLayout(one,name,ranks,results,numbers),ctx,_source_names(ctx,dest),deps)
        _whole_identities!(ctx,name,kernel,args; ranks)
    end
    _source_recipe(ctx,false,dest,MappedKernel(kernel; mapped),args)
end

# A result of a counted comprehension has the shape of one cell followed
# by the length of the range. Allocate the slot from layouts, so that no
# iteration has to run to discover the shape, even for an empty range.
function _kernel_collect(s, target, value, index, source, axis, number)
    ctx = s.source
    value isa Symbol || throw(ArgumentError("read a field of the result of the cell by name"))
    slot = _source_slot(ctx, target)
    T = _type_so_far(ctx, value; spare=false)
    if !number && T === Any && !isnothing(ctx.layouts)
        # _source_index records this rule after building the loop. At
        # the end of the body we already need the rank of the slice.
        _layout_rule!(ctx, (index,), ()) do _
            1
        end
        # Only the rank and the type of the entries are asked, so a loop around this one can give the number of its round.
        example = _layout_found(ctx, value; again=true, rounds=true)
        isnothing(example) || (T = typeof(something(example)))
    end
    rank = number || T <: Number ? 1 : T <: AbstractArray && isconcretetype(T) ? ndims(T) + 1 :
        throw(ArgumentError("a comprehension collects $(_said_name(ctx, value)), and the shape of the result to stack must be " *
            "known when the method is built"))
    if isnothing(ctx.layouts)
        isconcretetype(T) && (ctx.types[slot] = Array{T <: AbstractArray ? eltype(T) : T,rank})
    else
        _layout_rule!(ctx, (slot,), (value, source)) do args
            x, range = args
            axis < 0 && !(range isa AbstractVector) && throw(ArgumentError(
                "a method in a comprehension takes a vector or an axis. Use `eachindex` to count all entries"))
            n = axis <= 0 ? length(range) : size(range, axis)
            x isa Number && return zeros(typeof(x), n)
            x isa AbstractArray && !number || throw(ArgumentError(
                "a comprehension collects one number per cell. Use `stack` for arrays"))
            zeros(eltype(x), size(x)..., n)
        end
    end
    push!(ctx.build.own_banks, _KernelBank(slot, value, source))
    _source_recipe(ctx, false, slot, _ReplaceSlice{rank}(1), (slot, index, value))
end

# The lowering of an equation of a state gives some quantities of its own a
# scratch name: the joint result of `(a, b) = f(x)`, and an entry and its index
# that are read inside a larger expression (`_kr_name_entries!`). They are
# quantities of the state like those that its text names, and a record can
# stand under such a name, so they are arguments of no scope, unlike the names
# of a block (`_kernel_temps`). The build keeps the names: a scope that asks of
# every name a text reads whose it is can tell them from the names of another text.
#
# The text has such a name once, and a method can have the text more than once: two held states of one text, or two
# texts with one left side `(; a, b) = ...` (`_kr_field_equations`). So the name gets a slot of its own each time its
# equations are built, and stands for that one until it is made again. Nothing but those equations reads it. The slot
# is kept also where it becomes no quantity, as the stem of the slots of a held state.
Base.@nospecializeinfer function _kernel_scratch!(s,@nospecialize(names::Tuple))
    for n in _julia_names(names)
        slots = get!(() -> Symbol[],s.source.build.scratch,n)
        push!(slots,_free_slot(s.source,isempty(slots) ? n : Symbol(n,'#',length(slots)+1)))
    end
end
_kernel_is_scratch(s,name::Symbol) = haskey(s.source.build.scratch,name)
_scratch_slot(s,name::Symbol) = _kernel_is_scratch(s,name) ? last(s.source.build.scratch[name]) : name

Base.@nospecializeinfer function _kernel_temps(@nospecialize(f),s,@nospecialize(names::Tuple),@nospecialize(callees::Tuple))
    prefix = Symbol("#call_",length(s.source.index)+1,"_")
    slots = Symbol[Symbol(prefix,i) for i in 1:nfields(names)]
    foreach(n -> _source_slot(s.source,n),slots)
    if !isnothing(s.source.layouts)
        for (n,callee) in zip(slots,Any[callees...])
            callee isa Symbol && _kernel_has_binding(s,callee) || continue
            actual = _kernel_called(s,callee)::Symbol
            haskey(s.source.layouts.values,actual) && _hand_example!(s.source,n,x -> _given_example(x,actual))
        end
    end
    own = _julia_names(names)
    inner = merge(s.arguments,_kernel_arguments(names,slots))
    step = f(_kernel_subscope(s,inner,s.handed))
    _keep_names!(s,inner,own)
    step
end
# `inner` has the names of `s` and those of `own`, for a part of the text that was built with it. A name that came to
# stand for something else there, as one that took or lost a value of the build (kernel_static.jl) or took a named tuple
# with other fields (`_own_anew`), stands for that after the part too. The names of `own` end with it.
function _keep_names!(s, inner::Dict{Symbol,Any}, own)
    facts = s.source.build
    for (n,v) in inner
        n in own || (haskey(s.arguments,n) && s.arguments[n] === v) && continue
        was = get(s.arguments,n,_not_built)
        # A condition or a loop of the run around the part undoes what a line made of such a name (kernel_known.jl). Its
        # home was noted with the line.
        v isa Union{_Built,_Unlike} || was isa Union{_Built,_Unlike} ?
            _keep_known!(facts,s.arguments,n,v,was) : (s.arguments[n] = v)
    end
    for n in collect(keys(s.arguments))
        n in own || haskey(inner,n) || delete!(s.arguments,n)
    end
    nothing
end

# A binding inside a larger arithmetic expression must not resolve to a
# same-named Julia global. Lift nested calls, in operand order, only when
# that expression actually uses a binding. Keep ordinary RK recipes intact.
# A call that reads a name which a `let`, a loop or a function around it binds
# stays where it is: `own` are these names, and nothing has them in front of the
# line.
function _kr_lift_calls!(eqs, callees, x; top=false, own=())
    x isa Expr || return x
    x.head in (:if,:&&,:||,:->,:generator) && return x
    _binds_names(x) &&
        return _walk_names((part,names) -> _kr_lift_calls!(eqs,callees,part; own=(own...,names...)),x)
    # The call in front of a `do` stays there, and what it is given can take names.
    x.head === :do && return Expr(:do,_kr_lift_calls!(eqs,callees,first(x.args);top=true,own),last(x.args))
    # What `f(x)[1] = b` writes is the call's value, and a name for it would be an input of the equation, which writes none.
    _writes_left(x) && return Expr(x.head,first(x.args),_kr_lift_calls!(eqs,callees,last(x.args); own))
    if x.head === :call
        f, args... = x.args
        call = Expr(:call,f,(_kr_lift_calls!(eqs,callees,a; own) for a in args)...)
        if !top && f isa Symbol && !_reads_any(call,own)
            name = gensym(:call)
            push!(eqs, name=>call)
            push!(callees,f)
            return name
        end
        return call
    end
    # A range stays the index that it is, as in `x[1:d]`, so that the build sees which part of `x` it takes. Its ends are
    # lifted like any other operand.
    ends(a) = Expr(:call,:(:),(_kr_lift_calls!(eqs,callees,end_; own) for end_ in a.args[2:end])...)
    x.head === :ref && any(_is_range,x.args[2:end]) &&
        return Expr(:ref,(i > 1 && _is_range(a) ? ends(a) : _kr_lift_calls!(eqs,callees,a; own) for (i,a) in enumerate(x.args))...)
    # A later operand of `a < b < c` stays, as the right side of `&&` does: Julia may not compute it.
    Expr(x.head,(_can_be_skipped(x,i) ? a : _kr_lift_calls!(eqs,callees,a; own) for (i,a) in enumerate(x.args))...)
end

_is_range(x) = Meta.isexpr(x,:call,3) && first(x.args) === :(:)
# Whether `x` is an assignment inside a larger expression, as `x[1] = b`, `x .+= b` or `a, b = c`.
_writes_left(x) = x isa Expr && (x.head in (:(=),:.=) || haskey(_kr_updates,x.head))

# Lifting a short-circuited operand would make the callback eager. A dotted
# call and a higher-order reduction need a mapped callable on both backends.
# Reject these uses explicitly until they have corresponding instructions.
# The same for a call that reads one of the names `own`, as above.
function _kr_unsupported_bindings!(names,x,lazy=false,own=())
    x isa Expr || return
    _binds_names(x) &&
        return foreach(((part,bound),) -> _kr_unsupported_bindings!(names,part,lazy,(own...,bound...)),_named_parts(x))
    lazy |= x.head in (:if,:&&,:||,:->,:generator)
    if x.head === :call
        f = first(x.args)
        (lazy || _reads_any(x,own)) && f isa Symbol && push!(names,f)
        at = _reduced_by(f,@view x.args[2:end])
        isnothing(at) || push!(names,x.args[at+1])
    elseif x.head === :do && first(first(x.args).args) isa Symbol
        push!(names,first(first(x.args).args))
    elseif x.head === :. && first(x.args) isa Symbol && Meta.isexpr(last(x.args),:tuple)
        push!(names,first(x.args))
    end
    # A call on the left side of an assignment inside of `x` is not lifted either.
    foreach(((i,a),) -> _kr_unsupported_bindings!(names,a,lazy || (i == 1 && _writes_left(x)) || _can_be_skipped(x,i),own),
        enumerate(x.args))
    nothing
end

Base.@nospecializeinfer function _kernel_check_calls(s,@nospecialize(names::Tuple))
    for name in _julia_names(names)
        _kernel_has_binding(s,name) && throw(ArgumentError(
            "write the bound call to $name as a direct field equation or inside an if statement"))
    end
end
_kernel_no_keywords(name, splat::Bool=false) = throw(ArgumentError(
    "$name is a function given in `bindings`, which takes its arguments by position; $(_by_place(splat))"))
_by_place(splat::Bool) = splat ? "write each of them out, without `...`" : "write them without keywords"

function _kr_temp_block(eqs, callees, lhs, rhs, env, line, caller, derived, said; joint::Int=0)
    scope = gensym(:operands)
    instructions = Any[_kr_assign_leaf(n,v,scope,line,caller,derived,said) for (n,v) in eqs]
    push!(instructions,_kr_assign_leaf(lhs,rhs,scope,line,caller,derived,said; joint))
    temps = _kr_call(:_kernel_temps,Expr(:->,scope,_kr_call(:Sequence,instructions...)),env,
        QuoteNode(Tuple(first.(eqs))),QuoteNode(Tuple(callees)))
    _holds_identity(rhs) || any(eq -> _holds_identity(last(eq)),eqs) ? _kr_told_written(eqs,env,temps) : temps
end

# Whether the equation `a, b = x, y` of a state stands for `a = x` and `b = y`. Julia computes the whole right side first, so
# no value reads a name of the left side.
_one_by_one(lhs, rhs) = Meta.isexpr(lhs,:tuple) && Meta.isexpr(rhs,:tuple) && length(lhs.args) == length(rhs.args) > 1 &&
    all(n -> n isa Symbol && n !== :_, lhs.args) && allunique(lhs.args) &&
    !any(v -> Meta.isexpr(v, (:..., :parameters, :kw, :(=))) || any(n -> _mentions(v, n), lhs.args), rhs.args)
# `said` is the statement as a refusal says it (`_kernel_undefined`, `_kr_ask_kernels`).
# `joint` is the number of names that take their values from `lhs`, the results of a kernel together (`_kr_results_call`).
function _kr_assign(lhs, rhs, env, line, caller, derived, said=Expr(:(=),lhs,rhs); joint::Int=0)
    ctx = _kr_scope_field(env,:source)
    # `a, = f(x)` as an equation, and `(b,)` as a part of its left side. In an update the lowering has asked
    # (`_lower_assignment!`).
    derived && _takes_first_entry(lhs,rhs) && _refuse_first_entry(lhs)
    part = derived ? _first_entry_part(lhs) : nothing
    isnothing(part) || _refuse_first_entry(part,lhs)
    part = derived ? _fields_part(lhs) : nothing
    isnothing(part) || _refuse_fields_part(part,lhs,rhs)
    lhs, rhs = _kr_bank(lhs), _kr_bank(_kr_name_keywords(rhs))
    derived && _one_by_one(lhs,rhs) &&
        return _kr_block(Expr(:block,(Expr(:(=),n,v) for (n,v) in zip(lhs.args,rhs.args))...),env,line,caller,true)
    l = _kr_expr(lhs,env,caller; target=true)
    field = _kr_field_of_own(rhs)
    isnothing(field) || return _kr_call(:_kernel_field_of_own,env,QuoteNode(field),QuoteNode(_kr_written(_without_own_values(said))),QuoteNode(line))
    if Meta.isexpr(lhs,:tuple) && derived && Meta.isexpr(rhs,:call)
        # Project callback results by literal index to give RK a static tuple cut.
        t = gensym(:joint)
        parts = Any[Expr(:(=),a,Expr(:ref,t,i)) for (i,a) in enumerate(lhs.args)]
        equations = isnothing(_kr_several(first(rhs.args),caller)) ?
            _kr_block(Expr(:block,Expr(:(=),t,rhs),parts...),env,line,caller,true) :
            _kr_call(:Sequence,_kr_assign(t,rhs,env,line,caller,true,said; joint=length(parts)),
                _kr_block(Expr(:block,parts...),env,line,caller,true))
        return quote
            $(_kr_call(:_kernel_scratch!,env,QuoteNode((t,))))
            $(_kr_call(:_layout_rule!,_src_ref(:_layout_tuple),ctx,
                Expr(:tuple,_kr_call(:_kernel_ref,env,QuoteNode(t))),_src_name(l)))
            $equations
        end
    end
    _kr_ask_kernels(_without_own_values(rhs),_without_own_values(said),caller)
    below = _kr_calls_below(_without_own_values(rhs),_without_own_values(said),caller)
    heads = unique!(Symbol[first(c.args) for c in below if first(c.args) isa Symbol])
    asked(code) = isempty(below) ? code :
        Expr(:block,_kr_call(:_kernel_asked,env,_src_place_of(heads,caller),QuoteNode(below)),code)
    fallback = _kr_assign_leaf(lhs,rhs,env,line,caller,derived,said; joint)
    eqs,callees = Pair{Symbol,Any}[],Symbol[]
    result = _kr_lift_calls!(eqs,callees,rhs;top=true)
    lowered = if isempty(eqs)
        fallback
    else
        # What a function `f!` is given of them is a value of its own (`_own_writes`).
        taken, value = first.(eqs), derived ? _OWN_QUANTITY : _OWN_VALUE
        own = Pair{Symbol,Any}[n => _own_writes(call,taken,caller,value) for (n,call) in eqs]
        lifted = _kr_temp_block(own,callees,lhs,_own_writes(result,taken,caller,value),env,line,caller,derived,said; joint)
        # A call inside the expression can also be given a bound function, as in `2 * g(x, f)`.
        # The names that the lift gave the inner calls are no names of the text:
        # they are arguments of the block's scope (`_kernel_temps`), and of none before it.
        made = first.(eqs)
        given = derived ? Symbol[] : Symbol[a for (_,call) in eqs for a in call.args[2:end] if a isa Symbol && a ∉ made]
        test = _kr_call(:_kernel_uses_binding,env,QuoteNode(Tuple(unique(callees))),QuoteNode(Tuple(unique(given))))
        :($test ? $lifted : $fallback)
    end
    unsupported = Symbol[]
    _kr_unsupported_bindings!(unsupported,rhs)
    # The cells of a comprehension call them (`_kernel_cells`).
    (isempty(unsupported) || _is_cells(rhs)) && return asked(lowered)
    asked(Expr(:block,_kr_call(:_kernel_check_calls,env,QuoteNode(Tuple(unique(unsupported)))),lowered))
end

# One colon selects a vector even for a matrix. Dropping it preserves the shape only for a vector.
# Use the author's right side, before a step there acquired a temporary name.
function _refuse_full_fill(lhs, said)
    written = Meta.isexpr(said, :kr_arm) ? said.args[2] : said
    line = Meta.isexpr(written, :.=, 2) ? written : _said_built(said)
    whole = _statement_said(Expr(:.=, first(lhs.args), last(line.args)))
    advice = length(lhs.args) == 2 ? "For a vector, write `$whole`. A single colon selects a matrix in column order. " *
        "For a matrix `M` and a vector `v` of length `length(M)`, write `M .= reshape(v, size(M))`" :
        "With one colon for each dimension, write `$whole`"
    throw(ArgumentError("`$(_statement_said(line))` writes every entry at once. $advice"))
end

# A single index and a value already at hand, as in `visits[i] += 1` or
# `a[:, i] .+= delta`. Keep the full expression where a call can change the
# place, or where the build cannot prove this is a single, matching slice.
function _kr_add_slice(lhs, rhs, env, fallback)
    selection = _src_selection(lhs)
    isnothing(selection) && return fallback
    d, origin, array, index = selection
    array isa Symbol && index isa Symbol || return fallback
    other = Meta.isexpr(lhs, :ref, 2) && Meta.isexpr(rhs, :ref, 2) &&
        first(rhs.args) === array && last(rhs.args) isa Symbol
    other || rhs isa Union{Symbol,Int,Float64} || return fallback
    step = gensym(:step)
    add = _kr_call(:_kernel_add_slice, env, QuoteNode(array), QuoteNode(index), QuoteNode(rhs),
        d, origin, length(lhs.args) - 1)
    :(let $step = $add
        $step === nothing ? $fallback : $step
    end)
end
function _one_slice_index(ctx, n)
    n isa Symbol || return false
    # A local can share its spelling with an unrelated scalar input. Until
    # the equations or a hint establish its layout, keep the ordinary write
    # and its check of any example it uses. This applies to both indices.
    at = _layout_found(ctx, n; again=true, spare=false, rounds=true)
    !isnothing(at) && something(at) isa Integer && !(something(at) isa Bool)
end
function _kernel_add_slice(s, name, i, rhs, d, origin, rank)
    ctx = s.source
    isnothing(ctx.layouts) && return nothing
    array, index = _kernel_refers(s, name), _kernel_refers(s, i)
    array isa Symbol && index isa Symbol || return nothing
    # A deferred write can replace the original slice with itself on the
    # path without a write. Adding it there would double its value.
    array in ctx.build.stored_outside && return nothing
    # A vector of indices reads all the old entries first. Repeated indices
    # then keep the last replacement, even for an updating assignment.
    _one_slice_index(ctx, index) || return nothing
    a = _layout_so_far(ctx, array)
    a isa AbstractArray && ndims(a) == rank || return nothing
    T = eltype(typeof(a))
    T in (Int, Float32, Float64) || return nothing
    if rhs isa Expr
        # x[i] += x[j] reads the *current* x[j], even when i == j.
        j = _kernel_refers(s, last(rhs.args))
        _one_slice_index(ctx, j) || return nothing
    else
        value = rhs isa Symbol ? _kernel_refers(s, rhs) : rhs
        v = value isa Symbol ? _layout_so_far(ctx, value) : value
        # The portable store converts before adding. Julia usually converts
        # afterwards. Keep mixed arithmetic and broadcasting in the expression.
        if rank == 1
            typeof(v) === T || (rhs isa Int && T <: AbstractFloat) || return nothing
        else
            v isa AbstractArray && eltype(typeof(v)) === T &&
                axes(v) == Tuple(axes(a, k) for k in 1:rank if k != d) || return nothing
        end
    end
    _kernel_ref(s, name)
    _kernel_ref(s, i)
    if rhs isa Symbol
        slot = _kernel_ref(s, rhs)
        before = nothing
    else
        slot = _free_slot(ctx, Symbol("#increment", length(ctx.index) + 1))
        before = rhs isa Expr ?
            _source_recipe(ctx, false, slot, _ReadSlice{1}(1), (array, _kernel_ref(s, last(rhs.args)))) :
            _source_literal(ctx, slot, rhs)
    end
    target = _kernel_part_target(s, name)
    write = _source_recipe(ctx, false, target, _ReplaceSlice{d}(origin, true), (array, index, slot))
    isnothing(before) ? write : Sequence(before, write)
end

# `v[a:b]` as one entry of a loop over the range, which stands at the place `at`: `v[k]`.
_loop_entry(x::Expr, at::Int) = Expr(:ref, Any[i == at ? :k : x.args[i] for i in eachindex(x.args)]...)
# The storage behind `v[i] = x` takes the index and the value from quantities.
# Name those that are not one yet, as in `v[1] = x + y`.
function _kr_entry_write(lhs,rhs,env,line,caller,said)
    axes = [k for k in 2:length(lhs.args) if lhs.args[k] !== :(:)]
    isempty(axes) && length(lhs.args) > 1 && Meta.isexpr(_said_built(said), :.=, 2) && _refuse_full_fill(lhs, said)
    isempty(axes) && throw(ArgumentError(
        "`$lhs = ...` writes every entry at once; write one entry (`v[i] = x`), or assign the whole array (`v = x`)"))
    length(axes) == 1 || throw(ArgumentError(
        "`$lhs = ...` writes one entry of a matrix; write a whole row or column (`A[:, j] = x`), or the whole array"))
    k = only(axes)
    i = lhs.args[k]
    _from_to(i) && throw(ArgumentError("`$lhs = ...` writes a range of entries at once, and an update writes one at a time. Write " *
        "a loop over the range, as in `for k in $i; $(_loop_entry(lhs, k)) = ...; end`"))
    zero_based = Meta.isexpr(i,:call,3) && i.args[1] === :+ && i.args[3] === 1 && _kr_isfield(i.args[2])
    entry, eqs = copy(lhs), Pair{Symbol,Any}[]
    named(x, what) = (push!(eqs,gensym(what) => x); first(last(eqs)))
    _kr_isfield(i) || zero_based || (entry.args[k] = named(i,:index))
    _kr_isfield(rhs) || (rhs = named(rhs,:value))
    isempty(eqs) && return nothing
    scope = gensym(:entry)
    # The steps are pushed one by one: `Any[eqs; entry => rhs]` and a comprehension over it are calls
    # on values of unknown type, which another package's `similar` takes out of the package image.
    steps = Any[]
    # The left side is asked for functions of `bindings` here. The right side was asked with the statement.
    for (n,v) in eqs
        push!(steps,(n === entry.args[k] ? _kr_assign : _kr_assign_leaf)(n,v,scope,line,caller,false,said))
    end
    push!(steps,_kr_assign_leaf(entry,rhs,scope,line,caller,false,said))
    _kr_call(:_kernel_temps,Expr(:->,scope,_kr_call(:Sequence,steps...)),env,
        QuoteNode(Tuple(first.(eqs))),QuoteNode(ntuple(_ -> nothing,length(eqs))))
end

# ---- A kernel that an update calls by name ---------------------------------
#
# A kernel that the module defines and a text calls by name is the same thing
# as that kernel given in `bindings`: the build looks the name up in `bindings`
# first and in the module second. In an update its several results are a
# record, read by field (`r = f(x)` and `r.a`), by name (`(; a, b) = f(x)`) or
# by position (`a, b = f(x)`). Each argument can be a path, a slice or an
# expression. An argument that is the plain name of a function of `bindings`
# gives the kernel that function, unless the method has a value of that name
# (`_kernel_is_function`).

# The kernel that `f` names in an update, where `outer` is what the name stands for around the text (`_kernel_outer`).
# A value of the method with that name is no kernel.
Base.@nospecializeinfer _kernel_of_module(s, @nospecialize(outer), f::Symbol) =
    outer isa ReactiveKernels.KernelSpec && (_kernel_owns(s,f) || _kernel_ref(s,f) === f) ? outer : nothing

# Whether the build makes the call of `f` in an update itself, and does not
# leave it to the equation that the statement would otherwise be: `f` is given
# in `bindings`, or one of the plain names `given` among its arguments hands it
# a function of `bindings` (`_kernel_is_function`), or `f` is a kernel of the
# module with several results. A kernel of the module with one result and no
# function among its arguments stays the equation it was. Asked is a call that
# gives every argument by position: ReactiveKernels binds any other call of a
# kernel, and its results are those of an equation (`_kr_results_call`). In an equation
# ReactiveKernels puts the kernel that the module has under `f`, so where
# `hides` says that the block around the text gives that name another value,
# the build makes the call of a kernel of the block too.
Base.@nospecializeinfer function _kernel_calls_named(s, @nospecialize(outer), hides::Bool, f::Symbol, @nospecialize(given::Tuple))
    (_kernel_has_binding(s,f) || _kernel_given_function(s,given)) && return true
    spec = _kernel_of_module(s,outer,f)
    !isnothing(spec) && (hides || length(getfield(spec,:want_names)) > 1)
end
# The same question where the module did not bind every called name when the text was read: a call that is
# left to the equation is refused if nothing defines one of them (`_kernel_defined`).
Base.@nospecializeinfer function _kernel_calls_named(s, @nospecialize(outer), hides::Bool, f::Symbol, @nospecialize(given::Tuple),
        caller::Module, @nospecialize(names::Tuple), @nospecialize(flags::Tuple), @nospecialize(said), line::LineNumberNode)
    _kernel_calls_named(s,outer,hides,f,given) && return true
    _kernel_defined(s,caller,names,flags,said,line)
    false
end
_kernel_passed_keywords(f, splat::Bool=false) = throw(ArgumentError(
    "$f is given a function of `bindings`, and such a call takes its arguments by position; $(_by_place(splat))"))

# `dest = f(args...)` in an update, for an `f` of `_kernel_calls_named`. `home`
# is the scope of the statement and `s` the scope its arguments were computed in. `line` is that of
# `_kernel_bound_kernel`.
Base.@nospecializeinfer function _kernel_named_call(s, home, caller::Module, @nospecialize(outer), @nospecialize(dest),
        f::Symbol, @nospecialize(args::Tuple), @nospecialize(target), @nospecialize(line))
    operands = Any[args...]
    passed = Bool[a isa Symbol && _kernel_is_function(s,a) for a in operands]
    bound = _kernel_has_binding(s,f)
    bound && !any(passed) && return _kernel_bound_call(s,false,dest,f,args,target,home,line)
    # Beside a function, every other argument is a value of the run.
    any(passed) && foreach(a -> a isa _Built && _kernel_slots(s,a),operands)
    actual = bound ? _kernel_called(s,f)::Symbol : f
    given = bound ? getfield(s.bindings,actual) : _kernel_of_module(s,outer,f)
    # A kernel given in `bindings` arrives with its inputs and results chosen.
    # A kernel of the module has those of its definition, the results by name.
    spec, have, want = given isa PureKernel ? (getfield(given,:spec), getfield(given,:have), getfield(given,:want)) :
        (given, nothing, nothing)
    if spec isa ReactiveKernels.KernelSpec
        have = Symbol[something(have,getfield(spec,:have_names))...]
        results = Tuple(getfield(spec,:want_names))
        want = something(want,length(results) == 1 ? only(results) : NamedTuple{results}(results))
        any(passed) && return _kernel_passed_call(s,home,dest,target,f,spec,have,want,operands,line)
        # ReactiveKernels has bound the call of a kernel that the module had when the text was read (`_kr_results_call`).
        given isa PureKernel || length(args) >= length(have) || !all(a -> a isa Symbol,operands) || throw(ArgumentError(
            "$f takes the arguments $(Tuple(have)); the call gives $(length(args)). An argument with a default can be left " *
            "out where `$f` is defined above the text that calls it"))
        return _kernel_bound_kernel(s,home,false,dest,f,actual,PureKernel(spec; have=Tuple(have),want),args,target,line)
    end
    # Any other function of `bindings` arrives as it was given.
    given isa BlackBoxKernel && return _kernel_filled_call(s,home,dest,target,f,actual,
        getfield(getfield(given,:native),:callable),operands,passed,line)
    throw(ArgumentError("$f is given a function of `bindings`, which a kernel defined with `@kernel` can take, " *
        "and a derivative kernel of ReactiveKernels given in `bindings`; $f is " *
        (isnothing(given) ? "neither in `bindings` nor a kernel of $caller" : "a $(nameof(typeof(given)))")))
end

# `y = g(x, f)` in an update: the kernel `g` is given `f`, a function of
# `bindings`. The equations of `g` become equations of the method, in which the
# call of `f` is the bound call, and `y` takes the value they have now. Several
# results are a record, as those of any kernel that an update calls by name.
Base.@nospecializeinfer function _kernel_passed_call(s, home, @nospecialize(dest), @nospecialize(target), f::Symbol,
        spec::ReactiveKernels.KernelSpec, have::Vector{Symbol}, @nospecialize(want), operands::Vector{Any},
        @nospecialize(line))
    ctx = s.source
    # The names the update reads the results by, and the kernel's own for them.
    ports = want isa Symbol ? Any[want] : Any[want...]
    all(p -> p isa Symbol && haskey(getfield(spec,:ports),p),ports) || throw(ArgumentError(
        "$f is given a function of `bindings`; its results must be values the kernel names, and `bindings` selects $want"))
    fields = want isa NamedTuple ? Symbol[keys(want)...] : Symbol[ports...]
    want = Symbol[ports...]
    length(operands) == length(have) || throw(ArgumentError(
        "$f takes the arguments $(Tuple(have)); the call gives $(length(operands))"))
    all(a -> a isa Symbol,operands) || throw(ArgumentError(
        "$f is given a function of `bindings`, and one of its other arguments is a group of values; give it one value for each of $(Tuple(have))"))
    names = Dict{ReactiveKernels.ValueId,Symbol}()
    functions = Pair{Symbol,Any}[]
    for (port,a) in zip(have,operands)
        names[_field_id(spec,getfield(spec,:ports)[port])] = a
        _kernel_is_function(s,a) ? push!(functions,a => getfield(s.bindings,a)) : _source_slot(ctx,a)
    end
    stem = _free_slot(ctx,Symbol("#passed",length(ctx.index)+1))
    results = Symbol[get!(names,_field_id(spec,getfield(spec,:ports)[w]),Symbol(stem,:_,w)) for w in want]
    if length(want) == 1
        isnothing(line) || _check_one_value(s,(target,),line)
        length(_source_names(ctx,dest)) == 1 || throw(ArgumentError(
            "$f returns $(only(want)), but the call assigns $(length(_source_names(ctx,dest))) names"))
        _attach_kernel!(ctx,spec,(; functions...); requested=want,names,prefix=stem)
        return _source_copy(ctx,dest,Tuple(results))
    end
    slots = _kernel_result_slots(s,home,dest,target,f,fields)
    foreach(n -> _source_slot(ctx,n),slots)
    _attach_kernel!(ctx,spec,(; functions...); requested=want,names,prefix=stem)
    _source_copy(ctx,Tuple(slots),Tuple(results))
end

# What a kernel of ReactiveKernels takes for a function of `bindings`: the
# prepared kernel, whose results have the names the binding gives them, or the
# function as it was given.
_kernel_function(@nospecialize(x)) = x isa PureKernel ? getfield(x,:prepared) :
    x isa BlackBoxKernel ? getfield(getfield(x,:native),:callable) : x

# `f` is a function of `bindings` that has no equations of its own, and the
# call gives it functions of `bindings`: a derivative kernel of ReactiveKernels
# with the kernels that its kernel calls. ReactiveKernels takes a kernel as an
# argument where the calling kernel names it, and so each target can translate
# it. The call therefore becomes a kernel of one equation, which names `f` and
# the functions and has the other arguments as its inputs. Its results are
# read by position, and `hints` for `f` describe them as for any bound function.
Base.@nospecializeinfer function _kernel_filled_call(s, home, @nospecialize(dest), @nospecialize(target), f::Symbol,
        actual::Symbol, @nospecialize(callable), operands::Vector{Any}, passed::Vector{Bool}, @nospecialize(line))
    ctx = s.source
    isnothing(line) || _check_one_value(s,(target,),line)
    all(a -> a isa Symbol,operands) || throw(ArgumentError(
        "$f is given a function of `bindings`, and one of its other arguments is a group of values; give it one value for each"))
    named = Pair{Symbol,Any}[:called => callable]
    inputs, data, call = Symbol[], Symbol[], Any[:called]
    for (i,a) in enumerate(operands)
        if passed[i]
            given = _kernel_function(getfield(s.bindings,a))
            isnothing(_value_compares(given)) || isnothing(ctx.layouts) ||
                throw(ArgumentError(_handed_refused(a,Expr(:call,f,operands...))))
            push!(named,Symbol(:function_,i) => given)
            push!(call,Symbol(:function_,i))
        else
            push!(inputs,Symbol(:given_,i))
            push!(data,a)
            push!(call,Symbol(:given_,i))
        end
    end
    results = Symbol[Symbol(:result_,i) for i in eachindex(_source_names(ctx,dest))]
    taken = length(results) == 1 ? only(results) : Expr(:tuple,results...)
    definition = Expr(:(=),Expr(:call,f,inputs...),Expr(:block,Expr(:(=),taken,Expr(:call,call...))))
    spec = ReactiveKernels.KernelSpec(definition; mod=@__MODULE__, bindings=(; named...))
    # The kernel hands back what `f` returns, and `f` may return the same array at every call.
    filled = _filled_kernel(PureKernel(spec; have=Tuple(inputs),want=length(results) == 1 ? only(results) : Tuple(results)))
    _whole_identities!(ctx,f,callable,Tuple(Any[passed[i] ? QuoteNode(_kernel_function(getfield(s.bindings,a))) : a
        for (i,a) in enumerate(operands)]))
    _kernel_bound_kernel(s,home,false,dest,f,actual,filled,Tuple(data),target)
end

# `out = [f(v[j]) for j in eachindex(v)]` in an update, for a function `f` of `bindings`: the cell stays in its equation,
# which ReactiveKernels maps over the ranges for every target. An equation finds the functions that it calls in the module
# of the text, so this one is a kernel made by the build, with the functions of `bindings` beside those of the module.
_is_cells(x) = Meta.isexpr(x,:comprehension,1) && Meta.isexpr(only(x.args),:generator)
# The code `equation` of the comprehension `rhs` (`_src_math`), as the call of `_kernel_cells`. What makes the equation
# without functions of `bindings` is handed as a function, since the module may not have these names.
function _kr_cells(equation, rhs, env)
    called = Symbol[]
    _kr_unsupported_bindings!(called,rhs)
    isempty(called) && return equation
    names = QuoteNode(Tuple(unique(called)))
    Meta.isexpr(equation,:call) && first(equation.args) == _src_ref(:_source_math) ||
        return Expr(:block,_kr_call(:_kernel_check_calls,env,names),equation)
    ctx, derived, dest, spec, rest... = equation.args[2:end]
    _kr_call(:_kernel_cells,env,names,ctx,derived,dest,Expr(:->,Expr(:tuple),spec),rest...)
end
Base.@nospecializeinfer function _kernel_cells(s, @nospecialize(called::Tuple), ctx, derived, @nospecialize(dest),
        @nospecialize(equation), @nospecialize(ports::Tuple), @nospecialize(names::Tuple), want::Symbol,
        @nospecialize(expressions::Tuple), @nospecialize(spelling::Tuple), place::_TextPlace, @nospecialize(later::Tuple=()))
    functions, held = Dict{Symbol,Any}(), copy(place.held)
    for f in _julia_names(called)
        actual = _kernel_called(s,f)
        isnothing(actual) && continue
        given = getfield(s.bindings,actual)
        given isa Union{_KernelRoutine,_KernelLayer} && throw(ArgumentError(
            "$f is an update passed as an argument, and the cell of a comprehension calls it; call it in a loop"))
        kernel = _sampler_binding(actual,given)
        functions[f] = _cell_function(kernel)
        # The shape of a kernel's results comes from its equations.
        held[f] = kernel isa PureKernel ? kernel : functions[f]
    end
    isempty(functions) && return _source_math(ctx,derived,dest,equation(),ports,names,want,expressions,spelling,place,later)
    cells = only(expressions)
    _holds_generator(cells) && throw(ArgumentError(
        "the cell of a comprehension calls $(first(sort!(collect(keys(functions))))), a function given in `bindings`, and holds a " *
        "generator; write the generator as a comprehension, as `sum([f(x) for x in v])` for `sum(f(x) for x in v)`"))
    _check_kernels_there(place)
    definition = Expr(:(=),Expr(:call,:cells,ports...),Expr(:block,Expr(:(=),want,cells)))
    spec = ReactiveKernels.KernelSpec(definition; mod=place.author, bindings=(; functions...))
    # A function of `bindings` goes before one of the module and of the block, here as in any call.
    _source_equation(ctx,derived,dest,spec,ports,names,want,expressions,spelling,
        _TextPlace(place.author,held),later)
end
# What the equation of a cell calls for a kernel of `bindings`. Of a specification ReactiveKernels writes the equations into
# the loop over the cells, which then allocates nothing. So a kernel is handed as its specification where the binding takes
# its inputs and its results as the kernel declares them, and as it was prepared otherwise.
function _cell_function(@nospecialize(kernel))
    kernel isa PureKernel || return _kernel_function(kernel)
    spec, want = getfield(kernel,:spec), getfield(kernel,:want)
    spec isa ReactiveKernels.KernelSpec && (want isa Symbol || _names_results(kernel)) || return _kernel_function(kernel)
    named = want isa Symbol ? (want,) : fieldnames(typeof(want))
    declared = named == (want isa Symbol ? named : Tuple(want)) == Tuple(getfield(spec,:want_names)) &&
        Tuple(getfield(kernel,:have)) == Tuple(getfield(spec,:have_names))
    declared ? spec : _kernel_function(kernel)
end
# Whether `x` has a generator that is no comprehension. ReactiveKernels takes none in a kernel that is made at the build.
_holds_generator(@nospecialize(x)) = x isa Expr && x.head ∉ (:quote,:inert) && (x.head === :generator ||
    any(_holds_generator,_is_cells(x) ? only(x.args).args : x.args))

# ---- A called name that nothing defines ------------------------------------
#
# A call that the build does not make itself is left to an equation of
# ReactiveKernels, with the name as the text writes it. Julia would look such a
# name up in the module when the method runs. So the build asks for it there,
# and refuses the statement if nothing defines the name.
#
# It is asked when the statement is built, and not when the text is read. A
# function may be defined below the text that calls it, `bindings` may give it,
# and a text may call a name that nothing defines in an arm that the build cuts
# (`station_coupling_step` binds the functions of one arm alone). A name that
# the module binds when the text is read is not asked for again.

# The function that `a .+ b` calls is `+`.
_kr_undotted(f::Symbol) = f !== :.. && Base.isoperator(f) && ncodeunits(String(f)) > 1 && startswith(String(f),'.') ?
    Symbol(SubString(String(f),2)) : f
# The module that `x` names, as in `M.f(a)` or `M.N.f(a)`.
function _kr_module(x, caller::Module)
    x isa Symbol && isdefined(caller,x) && (x = getglobal(caller,x))
    if Meta.isexpr(x,:.,2) && x.args[2] isa QuoteNode && x.args[2].value isa Symbol
        within = _kr_module(first(x.args),caller)
        isnothing(within) || !isdefined(within,x.args[2].value) || (x = getglobal(within,x.args[2].value))
    end
    x isa Module ? x : nothing
end
# The names that the calls in `x` call and that `caller` does not bind now: `f` as a symbol, and `M.f` as it is
# written. `own` are the names that the functions, generators, loops and `let`s around `x` bind (`_kr_expr`). The
# function that a reduction is given, as in `sum(f, x)`, is no called name: a text whose module has no `f` reads a
# quantity there.
function _kr_unbound!(names::Vector{Any}, x, caller::Module, own=())
    x isa Expr && x.head !== :quote && !_src_splice(x) || return names
    if x.head === :macrocall
        # The one macro that an equation keeps (`_src_assignment`).
        return first(x.args) === Symbol("@__dot__") ? _kr_unbound!(names,macroexpand(caller,x),caller,own) : names
    elseif x.head === :->
        return _kr_unbound!(names,last(x.args),caller,(own...,_kr_own_names(first(x.args))...))
    elseif x.head === :generator
        _walk_generator((part,bound) -> (_kr_unbound!(names,part,caller,(own...,bound...)); part),x)
        return names
    elseif _binds_names(x)
        foreach(((part,bound),) -> _kr_unbound!(names,part,caller,(own...,bound...)),_named_parts(x))
        return names
    elseif x.head === :block
        # A function that one of its lines defines, as `pick` in `begin pick(i) = r; pick(1) end`, is called in the others.
        around = (own...,_declared_names!(Symbol[],x)...)
        foreach(a -> _kr_unbound!(names,a,caller,around),x.args)
        return names
    end
    if x.head === :call || (x.head === :. && Meta.isexpr(last(x.args),:tuple))
        f = first(x.args)
        if f isa Symbol
            f = _kr_undotted(f)
            f in own || isdefined(caller,f) || f in names || push!(names,f)
        elseif Meta.isexpr(f,:.,2) && f.args[2] isa QuoteNode && _kr_root(f) ∉ own
            within = _kr_module(first(f.args),caller)
            isnothing(within) || isdefined(within,f.args[2].value) || f in names || push!(names,f)
        end
    end
    foreach(a -> _kr_unbound!(names,a,caller,own),x.args)
    names
end
# What the build is given to ask for them: the names, whether each is defined by then, the statement and its line.
# `Expr(:isdefined, f)` is `@isdefined f` in the text's own scope, which sees a function of the block around the
# text too. Nothing is asked where the module binds every name already.
function _kr_asked(x, said, line, caller)
    names = _kr_unbound!(Any[],x,caller)
    isempty(names) && return ()
    flags = (f isa Symbol ? Expr(:isdefined,f) : Expr(:call,GlobalRef(Core,:isdefined),f.args...) for f in names)
    (QuoteNode(Tuple(names)),Expr(:tuple,flags...),QuoteNode(_kr_written(said)),QuoteNode(line))
end
_kr_when_defined(code, asked, env, caller) = isempty(asked) ? code :
    Expr(:block,_kr_call(:_kernel_defined,env,caller,asked...),code)

Base.@nospecializeinfer function _kernel_defined(s, caller::Module, @nospecialize(names::Tuple), @nospecialize(flags::Tuple),
        @nospecialize(said), line::LineNumberNode)
    for i in 1:nfields(names)
        getfield(flags,i)::Bool && continue
        name = getfield(names,i)
        name isa Symbol && _kernel_has_binding(s,name) && continue
        _kernel_undefined(s,caller,name,said,line)
    end
end

# How a refusal says a statement, on one line, and the place of it, on a line of its own. A choice is said as it is
# written, `c ? a : b`: Julia prints one as an `if` over several lines, which is no text of the author's.
# A name that the text declares `local` has another one in the build, and is said as the text has it.
function _statement_said(@nospecialize(x))
    choices = String[]
    text = _one_line(_said_choices!(choices,_local_spelled(_short_names(Base.remove_linenums!(deepcopy(x)))),true))
    # A choice in a part of another was noted before that one, so the last is put back first.
    for i in reverse(eachindex(choices))
        text = replace(text,_one_line(_choice_mark(i)) => choices[i])
    end
    text
end
# `view(w, 1:2)` and `half(x)` where the build has put the function of the module itself (`_forms_written_out`).
_short_names(@nospecialize(x)) = x isa GlobalRef && x.mod ∉ (@__MODULE__,ReactiveKernels) ? x.name : x isa Expr && x.head ∉ (:quote,:inert) ?
    Expr(x.head,Any[_short_names(a) for a in x.args]...) : x
# The text of `x` in one line that Julia reads as `x`: `let v = w; v end`.
function _one_line(@nospecialize(x))
    text = string(x)
    x isa Expr && '\n' in text &&
        (text = replace(replace(text,r"\n\s*(?=(?:end|else|elseif|catch|finally)\b)" => " "),r"\n\s*" => "; "))
    replace(text,r"\s+" => " ")
end
# What stands in the place of the `i`-th choice until its text is put back: a call that no text holds.
_choice_mark(i::Int) = Expr(:call,Symbol("#choice#"),i)
# `x` with each `c ? a : b` replaced by its mark, and the text of each in `choices`. `bare` says that a choice in this
# place is written without parentheses: the right side of an assignment, an argument, an entry, an arm of a choice.
# So is one in a place where Julia prints a call in parentheses of its own, the mark being a call: what is called,
# indexed, read a field of, given type parameters or followed by `'`, and the one argument of an operator.
function _said_choices!(choices::Vector{String}, @nospecialize(x), bare::Bool)
    x isa Expr || return x
    x.head in (:quote,:inert) && return x
    # `values[family.scale]`, where the build knows which field that is (`_kr_chosen`).
    x.head === :kr_at && (x = Expr(:ref,x.args...))
    if x.head === :if && length(x.args) == 3 && !Meta.isexpr(x.args[2],:block) && !Meta.isexpr(x.args[3],:block)
        # An assignment in a part of a choice is written in parentheses.
        part(a, open) = (said = _one_line(_said_choices!(choices,a,open));
            Meta.isexpr(a,(:(=),:(.=))) || (a isa Expr && haskey(_kr_updates,a.head)) ? "($said)" : said)
        text = string(part(x.args[1],false)," ? ",part(x.args[2],true)," : ",part(x.args[3],true))
        push!(choices,bare ? text : "($text)")
        return _choice_mark(length(choices))
    end
    # An operator has its arguments in parentheses, and Julia prints those of its one argument itself.
    from = x.head in (:tuple,:vect,:parameters,:block,:ref,:.,:curly,:return,Symbol("'")) ? 1 :
        x.head in (:(=),:(.=),:kw) || haskey(_kr_updates,x.head) ? 2 :
        x.head === :call && (length(x.args) == 2 || !(first(x.args) isa Symbol && Base.isoperator(first(x.args)))) ? 1 :
        typemax(Int)
    Expr(x.head,Any[_said_choices!(choices,a,i >= from) for (i,a) in enumerate(x.args)]...)
end
_place_said(line::LineNumberNode) = isnothing(line.file) ? "" : "\n  at $(line.file):$(line.line)"

# The statement that a refusal says (`said`) is the assignment as it is built, in Julia's printing of it (`2 * x` is
# printed `2x`), where the author wrote that assignment. Where they did not, `said` is
# `Expr(:kr_arm, built, written, arm, made...)`: the assignment, the author's statement, the arm of a choice in it that
# is built, or nothing, and `name = expression` for each name in the assignment that the syntax pass made. A refusal
# then says the statement and the arm, and what the author wrote for such a name (`_said_written`).
#
# Two places make such an assignment, and the words are the same for both. In an update the syntax pass comes first and
# hands the statement on in front of the assignment (`_Authored`). It takes a step out of a statement, and takes two
# kinds of choice apart: one on a condition made of `isnothing(x)`, `x isa T`, a size compared with an integer or a size,
# and `!`, `&&` and `||` of these alone (`_lower_choices!`), and one that holds a step, whatever its condition
# (`_lift!`). `_kr_chosen` takes apart what is left there, and every choice among the equations of a state: a choice on
# a name, on a comparison with a name in it, as `length(x) > n`, on `!` of these, on `&&` and `||` with one of these or a
# computed side, and one inside an arm of such a choice, whatever its condition.
_kr_said(built::Expr, of) = isnothing(of) ? built : Expr(:kr_arm,built,(of::Expr).args...)
_said_built(@nospecialize(said)) = Meta.isexpr(said,:kr_arm) ? first(said.args) : said
# `x`, a part of the assignment that is built, as the author wrote it.
function _said_written(@nospecialize(x), @nospecialize(said))
    Meta.isexpr(said,:kr_arm) && length(said.args) > 3 || return x
    made = Dict{Symbol,Any}()
    for a in said.args[4:end]
        name, wrote = (a::Expr).args
        made[name::Symbol] = wrote
    end
    _said_replaced(x,made)
end
# The name of a field or of a keyword, as `p` in `(; p=w)`, is none of these.
_said_replaced(@nospecialize(x), made::Dict{Symbol,Any}) = x isa Symbol ? get(made,x,x) :
    Meta.isexpr(x,:kw,2) ? Expr(:kw,first(x.args),_said_replaced(last(x.args),made)) :
    x isa Expr ? Expr(x.head,Any[_said_replaced(a,made) for a in x.args]...) : x
# A condition has a name of the build's making, which is none of the text.
_said_text(@nospecialize(x)) = _statement_said(Meta.isexpr(x,:(=),2) && first(x.args) isa Symbol &&
    startswith(String(first(x.args)),'#') ? last(x.args) : x)
function _said_where(@nospecialize(said))
    Meta.isexpr(said,:kr_arm) || return string("`",_said_text(said),"`")
    written, arm = said.args[2:3]
    isnothing(arm) ? _said_where(written) : string("the arm `",_statement_said(arm),"` of `",_said_text(written),"`")
end
# The same for a fault that the arm has or has not: one that stands beside the arm is of the author's statement.
# Only a fault that is asked when a method is built can stand beside the arm (`_kernel_undefined`): that asks the one
# arm's statement that the method takes. What is refused where the text is read is refused of the statement as it is
# written before an arm of it is built (`_kr_chosen`), so in an arm's statement it is a fault of the arm.
_said_where(@nospecialize(said), in_arm::Bool) = _said_where(Meta.isexpr(said,:kr_arm) && !in_arm ? said.args[2] : said)
_said_arm(@nospecialize(said)) = Meta.isexpr(said,:kr_arm) ? said.args[3] : nothing
# Whether `x` holds a call of `f`, by what the text says: the build has made the right side anew by the time it asks,
# so no part of it is the object that the author's statement holds.
_said_holds_call(@nospecialize(x), @nospecialize(f)) = x isa Expr && (((x.head === :call ||
    (x.head === :. && Meta.isexpr(last(x.args),:tuple))) && first(x.args) == f) || any(a -> _said_holds_call(a,f),x.args))

# The update whose text is being built, for the words of a refusal, and nothing among the equations of a state. The
# default of an argument is of its update's text, and is built before that update is on `s.active`.
function _kernel_update(s)
    default = s.source.build.default
    isnothing(default) || default[2] != length(s.active) || return first(default)
    at = findlast(f -> f isa _KernelRoutine,s.active)
    isnothing(at) ? nothing : s.active[at]
end

# The refusal. Its first line has the update, the name and the statement, and
# nothing that moves with the file: `test/extensions.jl` compares two of them.
@noinline function _kernel_undefined(s, caller::Module, @nospecialize(name), @nospecialize(said), line::LineNumberNode)
    update = _kernel_update(s)
    shown = name isa Symbol ? _name_of_text(s,name) : ""
    if !(shown in ("",string(name)))
        # `said` has the name as the text does.
        throw(ArgumentError(string("`$(update.name)` calls `$shown` in ",
            _said_where(said,_said_holds_call(_said_arm(said),Symbol(shown))), ", and `$shown` is ",
            _names_loop(name) ? "the variable of a loop" : "a `local`", " of `$(update.name)`", _place_said(line),
            _names_loop(name) ? "\nThe build calls no value that a loop gives. Call a function by its own name and give the variable " *
                "another one, or write an index as `$shown[1]`." :
                "\nA local holds a value here, and no function. Call a function by its own name, or write an index as `$shown[1]`.")))
    end
    throw(ArgumentError(string(isnothing(update) ? "an equation" : "`$(update.name)`",
        " calls `$name` in ", _said_where(said,_said_holds_call(_said_arm(said),name)), ", and nothing in its reach defines `$name`",
        _place_said(line), "\n",
        _undefined_advice(s,caller,name,update))))
end
function _undefined_advice(s, caller::Module, @nospecialize(name), @nospecialize(update))
    if !(name isa Symbol)
        within, f = _kr_module(first(name.args),caller), name.args[2].value
        return string("Define `$f` in `$within` before the method is built, or correct the name.",
            _nearest_said(f,_function_names(within)))
    end
    passed = isnothing(update) ? Symbol[] : Symbol[update.positional...,update.keywords...]
    name in passed && return "`$name` is an argument of `$(update.name)`, and what the call gave it is no function of " *
        "`bindings`. Give the update a function that `bindings` names, or call a function by its own name."
    owner = _kernel_owner(s,name)
    if !isnothing(owner)
        # The updates of a state call its functions, each call a statement of its own (`_lift!`).
        inside = isnothing(update) || any(f -> f === update,values(getfield(owner,:methods)))
        # The text calls it on an argument, and was read before there was such a state (`_method_of_a_state`).
        !inside && !isnothing(s.handed) && any(m -> m.state === owner,values(s.handed)) &&
            return "`$name` is a function of the state `$(owner.name)`, which `$(update.name)` was handed here. A call of it is " *
                "read as one where the state is defined above the text. Define `$(owner.name)` before the text of `$(update.name)`."
        # A state that this text holds has its functions called on it, where the text has it by a name of its own.
        held = !inside && any(m -> m.state === owner,values(s.members))
        return "`$name` is a function of the state `$(owner.name)`. " * (inside ?
            "The statements of that state's updates call it, and an equation or an anonymous function does not. " :
            "A function without `!` that a state's text defines is a name of that text alone. ") * (held ?
            "To call it on a state that is held here, give the state first, by the name that an equation gives it, as " *
            "`parts[1]` with the number written out if it is in a list, by its name in a loop over `zip(parts)` or in the " *
            "function of a `map`, or by an argument that was handed it. Another name for it, a field of a record and an " *
            "index that the run computes do not stand for it. Otherwise make" : "Make") *
            " it a function of the module, marked `@traceable` for JAX and C++, and call that from both."
    end
    # The text of an extension names no function of `bindings` (`_kernel_reads`).
    open = isnothing(s.reader)
    known = open ? Symbol[_julia_names(fieldnames(typeof(s.methods)));_julia_names(fieldnames(typeof(s.bindings)))] : Symbol[]
    string("Define a function or a kernel `$name` in `$caller` before the method is built, ",
        open ? "give one as `bindings=(; $name=...)`, " : "", "or correct the name.",
        _nearest_said(name,Symbol[known;passed;_function_names(caller);_function_names(Base)]))
end
# A field of a name that the right side gives a value itself (`_kr_field_of_own`).
@noinline function _kernel_field_of_own(s, @nospecialize(field), @nospecialize(said), line::LineNumberNode)
    update, name = _kernel_update(s), _kr_root(field)
    throw(ArgumentError(string(isnothing(update) ? "an equation" : "`$(update.name)`", " reads `$field` in ",
        _said_where(said), ", which gives `$name` a value itself", _place_said(line), "\n",
        "The build knows the fields of the state's quantities alone, so this would be the field of a `$name` of the state. ",
        isnothing(update) ? "Write" : "Give the value a name that the state does not have, in a line of its own before, or write",
        " the work as a function of the module, and call that.")))
end
# The state whose text defines the function `name`: one that the method is built from, or one that such a state holds.
function _kernel_owner(s, name::Symbol)
    for state in s.source.build.states
        state isa _KernelState && isdefined(getfield(state,:methods),name) && return state
    end
    for (_, member) in s.source.build.held_states
        isdefined(getfield(member.state,:methods),name) && return member.state
    end
    nothing
end
# What a text could call in `M` by its name alone: Base gives a module the names that it exports, and from Julia 1.11 on
# `names` lists the public ones beside them.
_function_names(M::Module) = Symbol[n for n in names(M; all=M !== Base,imported=M !== Base)
    if Base.isidentifier(n) && isdefined(M,n) && !Base.isdeprecated(M,n) && (M !== Base || Base.isexported(M,n)) &&
        getglobal(M,n) isa Union{Function,Type,ReactiveKernels.KernelSpec,_KernelRoutine}]
# The nearest of `known` by the letters that differ. Of two as near the first is said, and one that shares too little
# with the name is none.
function _nearest_said(name::Symbol, known::Vector{Symbol})
    letters = length(String(name))
    limit = min(clamp((letters + 1) ÷ 3,1,3),letters - 1)
    nearest, best = nothing, limit + 1
    for n in known
        distance = _letters_apart(String(name),String(n))
        distance < best && ((nearest, best) = (n, distance))
    end
    isnothing(nearest) ? "" : " The nearest name in reach is `$nearest`."
end
# How many letters to add, to drop or to change make `b` of `a` (Levenshtein's distance).
function _letters_apart(a::String, b::String)
    x, y = collect(a), collect(b)
    row = collect(0:length(y))
    for i in eachindex(x)
        corner, row[1] = row[1], i
        for j in eachindex(y)
            corner, row[j+1] = row[j+1], min(row[j+1] + 1,row[j] + 1,corner + (x[i] != y[j]))
        end
    end
    last(row)
end

# ---- A call of a kernel ------------------------------------------------------
#
# ReactiveKernels takes a call of a kernel as Julia takes one of a function: by position, with the kernel's own keywords,
# with an argument left out that has a default, and with a splat. It binds the arguments where the text is read, and it
# refuses there a call that the kernel cannot take, in words that name the argument and say what to write.

# The kernel that the callee `f` names where the text is read: `f` in the module, or `M.f` for a module `M` of it.
function _kr_kernel_called(f, caller::Module)
    within, name = caller, f
    if Meta.isexpr(f,:.,2) && f.args[2] isa QuoteNode
        within, name = _kr_module(first(f.args),caller), f.args[2].value
    end
    within isa Module && name isa Symbol && isdefined(within,name) || return nothing
    spec = getglobal(within,name)
    spec isa ReactiveKernels.KernelSpec ? spec : nothing
end
# Whether an argument of a call is no single value by position: a keyword, the keywords behind a `;`, a splat.
_kr_spread(a) = Meta.isexpr(a,(:parameters,:kw,:...))
# That refusal, for the calls in `x`, a part of the statement `said`. The equation that the build hands over has names of
# the build's making in the place of a step, of a call that it takes out and of a field `a.b`. So ReactiveKernels is asked
# first for each call as its author wrote it. A call in front of a `do` has an argument that is not among those in its
# parentheses, and is refused where the equation is read.
_kr_ask_kernels(x, said, caller::Module) = _kr_each_call(x) do call
    kernel = _kr_kernel_called(first(call.args),caller)
    isnothing(kernel) || _ask_kernel(kernel,_said_written(call,said))
end
_ask_kernel(kernel, call::Expr) = (ReactiveKernels._kernel_bind_call(call,kernel,call,false); nothing)
# Each call `f(...)` in `x`, the outer one first. `own` are the names of the functions and generators around it, which
# are no functions of the module.
function _kr_each_call(visit, x, own=())
    x isa Expr && x.head ∉ (:quote,:inert,:$,:macrocall) || return
    function each(parts, own)
        for a in parts
            _kr_each_call(visit,a,own)
        end
    end
    if x.head === :->
        return each(x.args[2:end],(own...,_kr_own_names(first(x.args))...))
    elseif x.head === :generator
        _walk_generator((part,bound) -> (each((part,),(own...,bound...)); part),x)
        return
    elseif x.head === :do
        return each(Any[first(x.args).args[2:end]...,last(x.args)],own)
    end
    x.head === :call && _kr_root(first(x.args)) ∉ own && visit(x)
    each(x.args,own)
end

# Whether the module does not have the function `f` or `M.f` of a call when the text is read: the function is defined
# below the text, or the module `M` is.
function _kr_below(f, caller::Module)
    f isa Symbol && return !isdefined(caller,_kr_undotted(f))
    Meta.isexpr(f,:.,2) && f.args[2] isa QuoteNode && f.args[2].value isa Symbol && _kr_root(f) isa Symbol || return false
    within = _kr_module(first(f.args),caller)
    isnothing(within) ? !isdefined(caller,_kr_root(f)) : !isdefined(within,f.args[2].value)
end
# The calls of such functions in `x`, as their author wrote them. A kernel that is defined below the text is asked for
# them where a method is built (`_kernel_asked`), and refuses there what it cannot take, in the same words.
function _kr_calls_below(x, said, caller::Module)
    below = Any[]
    _kr_each_call(call -> _kr_below(first(call.args),caller) && push!(below,_said_written(call,said)),x)
    Tuple(below)
end
# A name that stands for a function of `bindings` calls that one.
Base.@nospecializeinfer function _kernel_asked(s, place::_TextPlace, @nospecialize(calls::Tuple))
    for i in 1:nfields(calls)
        call = getfield(calls,i)::Expr
        f = first(call.args)
        f isa Symbol && _kernel_has_binding(s,f) && continue
        kernel = f isa Symbol ? _kernel_of_module(s,_kernel_outer(place.author,f,get(place.held,f,_not_built)),f) :
            _kr_kernel_called(f,place.author)
        isnothing(kernel) || _ask_kernel(kernel,call)
    end
end

# The names of the results of the kernel that `f` names where the text is read, if it has several.
function _kr_several(f, caller::Module)
    kernel = _kr_kernel_called(f,caller)
    isnothing(kernel) && return nothing
    fields = Tuple(getfield(kernel,:want_names))
    length(fields) > 1 ? fields : nothing
end
# The code of `r = pair(x; s=2.0)` in an update, for a kernel `pair` of the module with several results
# (`_kernel_results_call`). Nothing for another right side, and none for a call `pair(x, y)` that gives every input its
# value by position, which the build makes itself (`_kernel_named_call`). With `joint` it is the code of `a, b = pair(x)`
# among the equations of a state, for any such call: `lhs` takes the results together, and `joint` names take theirs from
# it (`_kernel_joint_call`).
function _kr_results_call(lhs, rhs, env, line, caller, joint::Int=0)
    f, args = first(rhs.args), rhs.args[2:end]
    fields = _kr_several(f,caller)
    isnothing(fields) && return nothing
    joint > 0 || !(f isa Symbol) || any(_kr_spread,args) ||
        length(args) != length(getfield(_kr_kernel_called(f,caller),:have_names)) || return nothing
    dest = _src_name(_kr_expr(lhs,env,caller; target=true))
    call = (QuoteNode(f),QuoteNode(fields),
        _src_results(_kr_expr(rhs,env,caller),length(fields),line,caller)...,_src_place(rhs,caller),_src_later(rhs,caller)...)
    joint > 0 && return _kr_call(:_kernel_joint_call,env,dest,joint,call...)
    target = lhs isa Symbol ? _Name(lhs) : _kr_isfield(lhs) ? _kr_member(lhs,env) : nothing
    _kr_call(:_kernel_results_call,env,dest,target,call...)
end

# What `_check_one_value` asks of a line of an update, as code: the targets that can hold a named tuple, and the line in
# the author's words, with its right side and the targets. `nothing` where no target can: an entry of an array, and a
# name of the build's making for a part of the line.
function _kr_one_value(lhs, said, env)
    targets = _kr_whole_targets!(Any[],lhs)
    isempty(targets) && return nothing
    # What `r += s` gives to `r` is `r + s`, and not `s`.
    built = _said_built(said)
    value = haskey(_kr_updates,built.head) ? Expr(:call,_kr_updates[built.head],built.args...) : last(built.args)
    line = Expr(:tuple,_said_where(_kr_written(said)),_statement_said(_said_written(_kr_written(value),said)),
        Expr(:tuple,string.(targets)...))
    (_kr_targets(targets,env),line)
end
function _kr_whole_targets!(targets, lhs)
    if Meta.isexpr(lhs,:tuple)
        foreach(a -> _kr_whole_targets!(targets,a),lhs.args)
    elseif _is_dotted_name(lhs) && !(lhs isa Symbol && startswith(String(lhs),'#'))
        push!(targets,lhs)
    end
    targets
end

# The calls in `x` whose function is no plain name, as `a.f(y)`, `fs[1](y)`, `maker(2.0)(y)` and `(u -> u * n)(y)`: the
# names that the head reads, what the author wrote for each of them, the names of the functions that the head calls, and
# the call as its author wrote it. An equation keeps a head as it is written (`_src_operands`), so such a name is the
# module's there. `own` are the names of the functions and generators around the call.
function _kr_heads!(found, x, said, own=())
    x isa Expr && x.head ∉ (:quote,:inert,:$,:macrocall) || return found
    if x.head === :->
        return _kr_heads!(found,last(x.args),said,(own...,_kr_own_names(first(x.args))...))
    elseif x.head === :generator
        _walk_generator((part,bound) -> (_kr_heads!(found,part,said,(own...,bound...)); part),x)
        return found
    end
    if (x.head === :call || (x.head === :. && Meta.isexpr(last(x.args),:tuple))) && first(x.args) isa Expr
        names, called = Symbol[], Symbol[]
        _kr_head_names!(names,called,first(x.args),own)
        isempty(names) && isempty(called) || push!(found,(Tuple(names),
            Tuple(Any[_one_line(_said_written(n,said)) for n in names]),Tuple(called),_said_written(x,said)))
    end
    foreach(a -> _kr_heads!(found,a,said,own),x.args)
    found
end
# The names that the head `x` of a call reads as values, and in `called` those of the functions that it calls.
function _kr_head_names!(names, called, x, own)
    if x isa Symbol
        x in own || x in _KERNEL_CONSTANTS || x in names || push!(names,x)
    elseif x isa Expr && x.head ∉ (:quote,:inert,:$,:macrocall)
        if x.head === :->
            _kr_head_names!(names,called,last(x.args),(own...,_kr_own_names(first(x.args))...))
        elseif x.head === :generator
            _walk_generator((part,bound) -> (_kr_head_names!(names,called,part,(own...,bound...)); part),x)
        elseif !isempty(x.args)
            f = first(x.args)
            calls = f isa Symbol && (x.head === :call || (x.head === :. && Meta.isexpr(last(x.args),:tuple)))
            calls && f ∉ own && f ∉ called && push!(called,f)
            foreach(a -> _kr_head_names!(names,called,a,own),calls || x.head === :kw ? x.args[2:end] : x.args)
        end
    end
    nothing
end
# Refuses such a call where one of these names is a name of the method: the equation would take what the module has under
# that name, and pass over the value that the text means.
Base.@nospecializeinfer function _kernel_heads(s, @nospecialize(heads::Tuple))
    for i in 1:nfields(heads)
        names, wrote, called, call = getfield(heads,i)
        for (name,shown) in zip(_julia_names(names),wrote)
            _is_named_here(s,name) || continue
            f, said = first(call.args), _statement_said(call)
            throw(ArgumentError(_is_dotted_name(f) ?
                "`$said` calls a function that `$shown` holds, and `$shown` is a value of the method here. The build calls " *
                "no function out of a value. Give the function itself, as in `bindings=(; $(last(f.args).value)=...)`, and " *
                "call it by that name, or call a function of the module" :
                "the function that `$said` calls is computed from `$shown`, a value of the method here. The build computes " *
                "no function from a value. Write the function's text in the place of the call, or call a function of the " *
                "module that takes `$shown` as an argument"))
        end
        for name in _julia_names(called)
            _kernel_has_binding(s,name) || isdefined(s.methods,name) || continue
            throw(ArgumentError("the function that `$(_statement_said(call))` calls is computed with `$name`, a function " *
                "of the method here. A method computes no function while it runs. Put the function that the call needs " *
                "into `bindings`, as in `bindings=(; f=...)`, and call it by that name"))
        end
    end
end
# Whether `name` stands for something of the method in the text that is being built: an argument or a name of the update,
# a record or a state, a value of the state (`_state_has`), or what `bindings` or `constants` give. It is asked for a name
# that can be the module's, so the reader of an extension's text, which `_kernel_ref` tells of each name, is not told of
# this one.
_is_named_here(s, name::Symbol) = haskey(s.arguments,name) || _own_name(s,name) || haskey(s.records,name) ||
    haskey(s.members,name) || isdefined(s.groups,name) || isdefined(s.bindings,name) || isdefined(s.constants,name) ||
    _state_has(s,name)

# `said` is the author's statement that `lhs = rhs` is a part of, for the words of a refusal. `joint` is that of
# `_kr_assign`.
function _kr_assign_leaf(lhs,rhs,env,line,caller,derived,said=Expr(:(=),lhs,rhs); joint::Int=0)
    code = _kr_leaf(lhs,rhs,env,line,caller,derived,said,joint)
    heads = _kr_heads!(Any[],_without_own_values(rhs),_without_own_values(said))
    isempty(heads) ? code : Expr(:block,_kr_call(:_kernel_heads,env,QuoteNode(Tuple(heads))),code)
end
function _kr_leaf(lhs,rhs,env,line,caller,derived,said,joint::Int)
    if derived && _is_record(rhs)
        # A condition has a name of the build's making, which is none of the text (`_kr_test`).
        lhs isa Symbol && startswith(String(lhs),'#') && throw(ArgumentError(
            "`$(_kr_written(rhs))` is a named tuple, and a condition is `true` or `false`"))
        # A named tuple of names under one name is an equation of a state, and `_kr_names_assignment` is asked for it
        # first. What comes here has another left side, as in `a.b = (; x, y)` or `a, b = (; x, y)`. The statement is
        # said as its author wrote it, with the `;` or without (`_kr_written`).
        throw(ArgumentError(uppercasefirst(_said_where(_kr_written(said))) * ": among a state's equations a " *
            "named tuple of names is given to one name, as in `ends = (; low, high)`, and not to " *
            "`$(first(_said_built(said).args))`. Give it a name of its own, or write the named tuple where it is used, as in " *
            "`f((; a, b))`"))
    end
    rhs = _kr_bank(rhs)
    if !derived && Meta.isexpr(lhs,:ref)
        write = _kr_entry_write(lhs,rhs,env,line,caller,said)
        isnothing(write) || return write
    end
    # `a === b` is asked of the build in front of the equation that holds it (kernel_static.jl).
    same = _holds_identity(rhs) ? _kr_identities(rhs,env,caller) : Any[]
    asking(code) = isempty(same) ? code : Expr(:block,same...,code)
    ctx = _kr_scope_field(env,:source)
    l = _kr_expr(lhs,env,caller; target=true)
    # In `made = p` a tuple handed to the update as `p` is one value. In `a, b = p` its entries go to separate names.
    r = _kr_expr(rhs,env,caller; single=!Meta.isexpr(lhs, :tuple))
    said = _without_own_values(said)
    # A swap of fixed entries between names is handled by `_kr_names_assignment`. An indexed target still
    # here would reach `_src_name` as a reference to a slot of the build, with the author's names lost.
    if !derived && Meta.isexpr(l,:tuple) && !_src_isname(l) && any(t -> Meta.isexpr(t,:ref), _left_places(l))
        throw(ArgumentError("The method cannot assign the entries together in $(_said_where(_kr_written(said))). " *
            "Write each entry on its own line. If a later value needs an earlier entry, save the values first"))
    end
    asked = _kr_asked(rhs,said,line,caller)
    equation = joint > 0 ? _kr_results_call(lhs,rhs,env,line,caller,joint) : _src_assignment(ctx,l,r,derived,line,caller)
    _is_cells(rhs) && (equation = _kr_cells(equation,rhs,env))
    # The value of the line is one, however many fields a target has. A call by a name can give several: that of a
    # function which names its results, for which the build asks where it knows the function (`_kernel_named_call`).
    one = derived ? nothing : _kr_one_value(lhs,said,env)
    checked(code) = isnothing(one) ? code : Expr(:block,_kr_call(:_check_one_value,env,one...),code)
    equation = checked(equation)
    fallback = _kr_when_defined(equation,asked,env,caller)
    if !derived && Meta.isexpr(lhs,:tuple) && Meta.isexpr(rhs,:call) && !(first(rhs.args) isa Symbol)
        # `a, b = M.pair(x)`: a result for each name. The equation has the named tuple of them, which one name can hold.
        several = _kr_results_call(lhs,rhs,env,line,caller)
        isnothing(several) || return _kr_when_defined(checked(several),asked,env,caller)
    end
    if Meta.isexpr(rhs,:call) && first(rhs.args) isa Symbol
        f = first(rhs.args)
        args = Any[_given_argument(a,caller) for a in rhs.args[2:end]]
        bound_here = _kr_call(:_kernel_has_binding,env,QuoteNode(f))
        given = QuoteNode(Tuple(filter(a -> a isa Symbol,args)))
        several = derived ? nothing : _kr_results_call(lhs,rhs,env,line,caller)
        if !isnothing(several)
            # Several names on the left take the results by their place, one each.
            Meta.isexpr(lhs,:tuple) && (several = checked(several))
            several = _kr_when_defined(several,asked,env,caller)
        end
        if any(_kr_spread,args)
            isnothing(several) || (fallback = several)
            splat = any(a -> Meta.isexpr(a,:...) || Meta.isexpr(a,:parameters) && any(b -> Meta.isexpr(b,:...),a.args),args)
            derived || (fallback = :($(_kr_call(:_kernel_given_function,env,given)) ?
                $(_kr_call(:_kernel_passed_keywords,QuoteNode(f),splat)) : $fallback))
            return asking(:($bound_here ? $(_kr_call(:_kernel_no_keywords,QuoteNode(f),splat)) : $fallback))
        end
        # An equation calls a function of `bindings`. An update also calls a
        # kernel of the module that is given one, or that has several results,
        # and that lookup asks for the names too.
        # A call that leaves out an argument of a kernel with several results is `several`.
        hides = _named_there(caller,f) isa ReactiveKernels.KernelSpec ? Expr(:islocal,f) : false
        named_here = derived ? bound_here :
            isnothing(several) ? _kr_call(:_kernel_calls_named,env,_kr_outer(f,caller),hides,QuoteNode(f),given,
                (isempty(asked) ? () : (caller,asked...))...) :
            :($bound_here || $(_kr_call(:_kernel_given_function,env,given)))
        derived || (fallback = something(several,equation))
        scope = gensym(:callargs)
        temps = Symbol[]
        prelude = Any[]
        operands = Any[]
        for a in args
            if _kr_isfield(a)
                push!(operands,_kr_call(:_kernel_argument,scope,_kr_member(a,scope)))
                continue
            end
            n = gensym(:operand)
            push!(temps,n)
            operand = _src_assignment(_kr_scope_field(scope,:source),_kr_expr(n,scope,caller; target=true),
                _kr_expr(a,scope,caller; whole=false),derived,line,caller)
            push!(prelude,_kr_when_defined(operand,_kr_asked(a,said,line,caller),scope,caller))
            push!(operands,_kr_member(n,scope))
        end
        dest = _src_name(_kr_expr(lhs,scope,caller; target=true))
        target = lhs isa Symbol ? _Name(lhs) : _kr_isfield(lhs) ? _kr_member(lhs,scope) : nothing
        bound = derived ? _kr_call(:_kernel_bound_call,scope,true,dest,QuoteNode(f),Expr(:tuple,operands...),target) :
            _kr_call(:_kernel_named_call,scope,env,caller,_kr_outer(f,caller),dest,QuoteNode(f),
                Expr(:tuple,operands...),target,
                isnothing(target) || isnothing(one) ? nothing : last(one))
        call = if isempty(temps)
            :(let $scope=$env; $bound; end)
        else
            _kr_call(:_kernel_temps,Expr(:->,scope,_kr_call(:Sequence,prelude...,bound)),env,
                QuoteNode(Tuple(temps)),QuoteNode(ntuple(_ -> nothing,length(temps))))
        end
        # Several targets take the results by position, one each.
        isnothing(target) && (call = checked(call))
        return asking(:($named_here ? $call : $fallback))
    end
    asking(fallback)
end

# What the name stands for around the text, or `nothing`: what the block around it gives the name, `held`, and else what
# the module does. Looked up when the method is built, so updates can be defined in any order.
Base.@nospecializeinfer _kernel_outer(caller::Module, name::Symbol, @nospecialize(held)) =
    held === _unknown_layout ? nothing : held !== _not_built ? held : isdefined(caller,name) ? getglobal(caller,name) : nothing
_kr_outer(name,caller) = _kr_call(:_kernel_outer,caller,QuoteNode(name),_src_held(name))
# An argument can be an update by its name. The names of quantities are arguments too, and a block can have a variable of
# such a name. Only a name with a final `!` is read in the block: a variable that is read here is one that the text's
# functions capture, and Julia then keeps one that is assigned again in a box. Of any other name that the block binds, what
# the module has under it is not meant.
function _kr_argument(x,env,caller; peek=false)
    x isa Symbol || return _kr_member(x,env; peek)
    outer = endswith(String(x),"!") ? _kr_outer(x,caller) :
        Expr(:if,Expr(:islocal,x),nothing,_kr_call(:_kernel_outer,caller,QuoteNode(x),_src_ref(:_not_built)))
    _kr_call(:_kernel_argument,env,QuoteNode(x),outer)
end
# The question of a text whether each name that is read as one of Julia's functions is that here (`_READ_BY_NAME`), or
# nothing where the text calls none. `text` names it for the refusal, `parts` is what it is made of, and `own` are the names
# of its arguments and methods.
# `map(copy, (a, b))` calls `copy` too.
function _kr_reads_julia(text::String, parts, own, env, caller, fields=())
    called = Set{Symbol}()
    foreach(x -> (_src_called!(called,x); _src_called!(called,_expand_maps(x))),parts)
    names = Symbol[f for f in called if f ∉ own && _is_read_by_name(caller,f)]
    # A local type could turn a conversion that makes a new array into one that hands on its argument.
    for x in parts
        _kr_each_call(x) do call
            length(call.args) == 3 || return
            f, to = call.args
            Meta.isexpr(to,:curly) || f in _HANDS_ON_LAST || return
            name = _julias_name(f,caller)
            name in _HANDS_ON_LAST || return
            typed = name === :convert && !isnothing(_conversion_type(to,caller))
            typed || _has_write(x) || return
            bound = _names_bound_in!(Set{Symbol}(),x)
            if f isa Symbol && (f in own || f in fields || f in bound)
                throw(ArgumentError("$text uses `$f` for a conversion and gives it another meaning. Give that one another name"))
            end
            typed || return
            for n in to.args[1:2]
                if n in own || n in fields || n in bound
                    throw(ArgumentError("$text uses `$n` in the type `$to` and gives it a value. Give the value another name"))
                end
                push!(names,n)
            end
        end
    end
    sort!(unique!(names))
    isempty(names) && return nothing
    theirs = (isdefined(caller,f) ? GlobalRef(caller,f) : isdefined(Base,f) ? GlobalRef(Base,f) : nothing for f in names)
    _kr_call(:_kernel_reads_julia,env,text,QuoteNode(Tuple(names)),Expr(:tuple,theirs...),_src_place_of(names,caller))
end
# What an update hands on (`_Gives`), as the update keeps it. The functions that the build looks up for it can be those of
# the block around the text, and the block can give them their values below the text.
function _kr_gives(gives::_Gives)
    names = unique!(Symbol[first(c) for c in gives.calls if c isa Tuple && c[2] in (true,false,:bound)])
    isempty(names) && return QuoteNode(gives)
    Expr(:if,foldr((f,rest) -> Expr(:||,Expr(:islocal,f),rest),names; init=false),
        _kr_call(:_gives_at,QuoteNode(gives),Expr(:->,Expr(:tuple),_src_place_of(names,gives.caller))),QuoteNode(gives))
end
_gives_at(gives::_Gives, @nospecialize(place)) = _Gives(gives.caller,gives.names,gives.table,gives.calls,place)
function _outer_of(gives::_Gives, f::Symbol, update)
    held = isnothing(gives.place) ? _not_built : get((gives.place()::_TextPlace).held,f,_not_built)
    update === :bound ? held : _kernel_outer(gives.caller,f,held)
end
# The same for the call of an update. A name, alone or with dots, can be a state that another holds, and the call
# hands such a state on as itself (`_kernel_handing`).
function _kr_handing(x,env,caller; peek=false)
    value = _kr_argument(x,env,caller; peek)
    _is_dotted_name(x) || return value
    root, path = _default_path(x)
    _kr_call(:_kernel_handing,env,value,QuoteNode(root),QuoteNode(path))
end
# The same choice for the build and for the pass that asks what a call can write.
# Looking up the path by name does not materialize a field of an ordinary value.
function _kr_member_call(call, env, caller)
    root, path = _default_path(_call_receiver(call))
    _kr_call(:_kernel_member_call, env, caller, QuoteNode(first(call.args)), QuoteNode(root), QuoteNode(path))
end
Base.@nospecializeinfer function _kernel_member_call(s, caller::Module, name::Symbol, root::Symbol, @nospecialize(path::Tuple))
    member = _kernel_state_named(s, root, path)
    isnothing(member) && return false
    isdefined(getfield(member.state, :methods), name) || return false
    isdefined(caller, name) && throw(ArgumentError(
        "`$name` is also a function of the module `$caller`. Give the method of `$(join((root, path...), "."))` " *
        "another name to call it from outside its state"))
    true
end
Base.@nospecializeinfer function _kernel_operand(s, caller::Module, name::Symbol, root::Symbol, @nospecialize(path::Tuple),
        @nospecialize(value))
    value isa NamedTuple && _kernel_member_call(s, caller, name, root, path)
    _kernel_expression_value(s, value)
end
function _kernel_cell_values(s, targets, f, args, kws)
    _asked_twice(() -> _kernel_call_values(s, targets, f, args, kws),
            writes -> _kernel_writes!(writes, s, f, args, kws)) do writes
        isempty(writes.slots) || throw(ArgumentError(
            "a comprehension must not change the state or draw from a stream. Call `$(_kernel_routine(f).name)` in a loop"))
    end
end
# `line` is that of the statement, for a call that stands alone.
function _kr_invoke(x,env,caller; writes=nothing, targets=nothing, line=nothing, cell=false)
    name = first(x.args)
    if name in _COPIES && length(x.args) == 3
        isnothing(writes) || return _kr_call(:_kernel_copied!,writes,env,_kr_member(x.args[2],env))
        # The call and its two sides as the text has them, for the words of a refusal.
        return _kr_call(:_kernel_into!,env,_kr_call(name === :copy!! ? :_kernel_copy : :_kernel_copy_record,env,
            _kr_call(:_kernel_onto!,env,_kr_member(x.args[2],env)),_kr_member(x.args[3],env),
            Expr(:tuple,string(name),string(x.args[2]),string(x.args[3]))),_kr_place(line),_kr_member(x.args[2],env))
    end
    name isa Symbol || throw(ArgumentError("expected a named stateful method, got $name"))
    args, kws = Any[], Any[]
    peek = !isnothing(writes)       # collecting what the call can write declares nothing
    # A draw is the update its generator has for it (random_draws.jl), and what it takes is a stream. Every other
    # call hands a held state that its text names on as itself (`_kr_handing`).
    draws = name in values(_DRAW_METHODS)
    argument(a) = draws ? _kr_argument(a,env,caller; peek) : _kr_handing(a,env,caller; peek)
    for a in x.args[2:end]
        if Meta.isexpr(a,:parameters)
            for kw in a.args
                k,v = kw isa Symbol ? (kw,kw) : kw.args
                push!(kws,Expr(:kw,k,argument(v)))
            end
        else
            push!(args,argument(a))
        end
    end
    receiver = _call_receiver(x)
    # The state that the call is made on: a name, or a state named through the one that holds it, as in
    # `add!(m.inner)`, which is what the first argument stands for (`_kernel_receiver`).
    on = receiver isa Symbol ? QuoteNode(receiver) :
        receiver isa Expr && _kr_isfield(receiver) ? _kr_call(:_kernel_receiver,_kr_handing(receiver,env,caller; peek)) : nothing
    draws && !isnothing(writes) && return _kr_call(:_kernel_draw_writes!,writes,env,QuoteNode(name),Expr(:tuple,args...))
    callee = draws ? _kr_call(:_kernel_draw,env,QuoteNode(name),args...) :
        _kr_call(:_kernel_callee,env,QuoteNode(name),_kr_outer(name,caller),on)
    actuals = (callee, Expr(:tuple,args...), Expr(:tuple,Expr(:parameters,kws...)))
    isnothing(writes) || return _kr_call(:_kernel_writes!,writes,env,actuals...)
    isnothing(targets) || return _kr_call(cell ? :_kernel_cell_values : :_kernel_call_values,env,_kr_targets(targets,env),actuals...)
    endswith(String(name),"!") ? _kr_call(:_kernel_invoke,env,actuals...) :
        _kr_call(:_kernel_alone,env,QuoteNode(name),_kr_place(line),actuals...)
end
_kr_place(::Nothing) = ""
_kr_place(line::LineNumberNode) = isnothing(line.file) ? "" : "$(line.file):$(line.line)"
# `code` gives the places of `lhs` new values. Where a place is a field, its record is asked first (`_check_only_read`).
function _kr_only_read(lhs,env,code)
    asked = [_kr_call(:_check_only_read,env,_kr_member(first(p.args),env),last(p.args))
        for p in _left_places(lhs) if p isa Expr && _is_dotted_name(p)]
    isempty(asked) ? code : Expr(:block,asked...,code)
end
_kr_targets(targets,env) = Expr(:tuple,(t isa Symbol ? _Name(t) : _kr_written(t,env) for t in targets)...)

# The new value of the array `lhs` after `lhs .= rhs`: Julia fills it with `rhs`, also where that is one number or a smaller
# array, and converts each entry to the type of those in `lhs`.
_kr_filled(lhs, rhs) = Expr(:.,GlobalRef(Base,:oftype),Expr(:tuple,lhs,rhs))
# `lhs` and `rhs` of such a value.
_filled(@nospecialize(x)) = Meta.isexpr(x,:.,2) && first(x.args) == GlobalRef(Base,:oftype) ? Tuple(last(x.args).args) : (nothing,nothing)
# An assignment between names moves whole records where they stand for one.
# Every value is copied, so `x0 = x` and `x0 = copy(x)` mean the same. `said` is that of `_kr_assign`. With `fills` the line is
# `lhs .= rhs`.
function _kr_names_assignment(lhs, rhs, env, line, caller, derived, said=Expr(:(=),lhs,rhs); fills::Bool=false)
    # `leaf = (; position = z.position, error)` in a state's equations puts
    # quantities under one name. Nothing is copied.
    if derived && lhs isa Symbol && _is_record(rhs)
        entries = Meta.isexpr(first(rhs.args),:parameters) ? first(rhs.args).args : rhs.args
        length(rhs.args) == 1 || entries === rhs.args || throw(ArgumentError("write the record `$lhs` as `(; a, b = x)`"))
        fields = map(entries) do e
            k, v = _entry_pair(e)
            # The value of `(; a, b) = c ? (; a=x, b=y) : z` has a name of the build's making (`_kr_field_equations`).
            k isa Symbol && _is_dotted_name(v) || throw(ArgumentError(
                (startswith(String(lhs),'#') ? "the record `$(_kr_written(rhs))`" : "the record `$lhs`") *
                " in a state's equations names quantities, as in `(; position = z.position, error)`; " *
                "give `$v` a name of its own first"))
            Expr(:kw,k,_kr_member(v,env))
        end
        return _kr_call(:_kernel_names!,env,QuoteNode(lhs),Expr(:tuple,Expr(:parameters,fields...)),
            Expr(:tuple,(string(last(_entry_pair(e))) for e in entries)...))
    end
    if Meta.isexpr(rhs,:kr_record)
        entries = (_kr_call(:Pair,isnothing(k) ? nothing : QuoteNode(k),_kr_member(v,env)) for (k,v) in rhs.args)
        # The left side as the text has it, for the words of a refusal: a dotted target reaches the store as what it names.
        words = Meta.isexpr(said,:kr_arm) ? _said_where(_kr_written(said)) : ""
        # The text of each value that the field has under a second name, and `nothing` for a copy (kernel_names.jl).
        given = (e isa _CopiedField ? nothing : _statement_said(_said_written(last(e),said)) for e in rhs.args)
        return _kr_call(:_kernel_literal!,env,first(_kr_targets((lhs,),env).args),Expr(:tuple,entries...),string(_local_spelled(lhs)),words,
            Expr(:tuple,given...),_kr_place(line))
    end
    targets = Meta.isexpr(lhs,:tuple) ? (lhs::Expr).args : Any[lhs]
    given = Meta.isexpr(rhs,:tuple) && !_is_record(rhs) ? (rhs::Expr).args : Any[rhs]
    length(targets) == length(given) || return nothing
    values = Any[_is_copy(caller,v) ? last(v.args) : v for v in given]
    named(v) = _is_dotted_name(v) || (Meta.isexpr(v,:ref,2) && last(v.args) isa Int && _is_dotted_name(first(v.args)))
    all(named,targets) && all(named,values) || return nothing
    if derived
        lhs isa Symbol && Meta.isexpr(rhs,:tuple) == false || return nothing
        value, plain = only(values), _kr_assign(lhs,rhs,env,line,caller,true)
        declared = _kr_call(:_kernel_declare!,Expr(:->,Expr(:tuple),plain),
            env,QuoteNode(lhs),_is_copy(caller,rhs),_kr_member(value,env))
        # `x[1]` can be an entry of an array or of a tuple of records.
        return Meta.isexpr(value,:ref) ? :($(_kr_call(:_kernel_is_tuple,_kr_member(first(value.args),env))) ? $declared : $plain) : declared
    end
    plain = if length(targets) > 1 && any(t -> Meta.isexpr(t,:ref),targets)
        # Entries of an array are written one by one, after every value is read.
        scope = gensym(:entries)
        held = Symbol[gensym(:entry) for _ in targets]
        steps = Any[_kr_assign_leaf(held[i],values[i],scope,line,caller,false,said) for i in eachindex(targets)]
        for i in eachindex(targets)
            push!(steps,_kr_assign_leaf(targets[i],held[i],scope,line,caller,false,said))
        end
        _kr_call(:_kernel_temps,Expr(:->,scope,_kr_call(:Sequence,steps...)),env,
            QuoteNode(Tuple(held)),QuoteNode(ntuple(_ -> nothing,length(held))))
    else
        value = Meta.isexpr(rhs,:tuple) ? Expr(:tuple,values...) : only(values)
        _kr_assign(lhs,fills ? _kr_filled(lhs,value) : value,env,line,caller,false,said)
    end
    items = filter(v -> Meta.isexpr(v,:ref),[targets; values])
    # `x[1]` can be an entry of an array or of a tuple of records.
    records = isempty(items) ?
        _kr_call(:_kernel_holds,env,Expr(:tuple,(_kr_member(v,env) for v in values)...),_kr_targets(targets,env),
            QuoteNode(Tuple(Any[_is_dotted_name(v) ? _default_path(v) : nothing for v in given]))) :
        Expr(:&&,(_kr_call(:_kernel_is_tuple,_kr_member(first(v.args),env)) for v in items)...)
    built = :($records ? $(_kr_call(:_kernel_store!,env,_kr_targets(targets,env),
        Expr(:tuple,(_kr_member(v,env) for v in values)...),"",_kr_line_words(lhs,rhs,said)...)) : $plain)
    # What the line gives its names is what the right side names, or a copy (kernel_names.jl). It is read before the line gives
    # its names theirs.
    # `x[1]` is a value with a name where `x` is a tuple of records, and `x[1] = y` writes an entry.
    shown(x) = _statement_said(_said_written(x,said))
    held(value) = !Meta.isexpr(value,:ref) ? _kr_member(value,env) :
        :($(_kr_call(:_kernel_is_tuple,_kr_member(first(value.args),env))) ? $(_kr_member(value,env)) : nothing)
    named_value(v,value) = _is_copy(caller,v) ? _kr_call(:_CopyOf,held(value)) : held(value)
    # An entry on the left, as in `t, v[1] = w, a`, is written, and gets no name.
    names = findall(t -> !Meta.isexpr(t,:ref),targets)
    isempty(names) || (built = _kr_call(:_kernel_second!,env,
        _kr_targets(targets[names],env),
        Expr(:tuple,(named_value(given[i],values[i]) for i in names)...),
        Expr(:tuple,(shown(targets[i]) for i in names)...),Expr(:tuple,(shown(values[i]) for i in names)...),built,_kr_place(line)))
    all(v -> _is_copy(caller,v),given) || return built
    deep = all(v -> _julias_name(first(v.args),caller) === :deepcopy,given)
    _kr_call(:_kernel_copies!,env,_kr_call(:_kernel_lines,env),built,deep)
end
# The line `x` between names was built after the first `before` rules, and each value of its right side is a `copy`, or each
# a `deepcopy` (`deep`).
_kernel_lines(s) = isnothing(s.source.layouts) ? 0 : length(s.source.layouts.rules)
function _kernel_copies!(s, before::Int, x, deep::Bool)
    isnothing(s.source.layouts) && return x
    rules = s.source.layouts.rules
    for i in before+1:length(rules)
        rules[i].infer === only && (rules[i] = _LayoutRule(rules[i].inputs, rules[i].outputs, deep ? _copied_deep : _copied))
    end
    x
end
# The words of a refusal for a line between names: its two sides as the text has them, and the whole line where these
# two do not say it, since the build made the line of a part of the author's statement (`_kr_said`): an arm of a choice,
# the names of `(; a, b) = r`, an entry that takes one of several results.
function _kr_line_words(lhs, rhs, said)
    one(x) = Meta.isexpr(x,:tuple,1) && !_is_record(x) ? only(x.args) : x
    said = _kr_written(said)
    line = _said_where(said)
    left, right = string(one(lhs)), _statement_said(_said_written(one(rhs),said))
    line == "`$left = $right`" ? (left,right) : (left,right,line)
end
# `r, c = pair` and `a, (r, c) = p, (s, q)`, where the left side has no value for each of its names beside it. What `pair`
# is, the build knows: where a named tuple is among the names or the values, each name takes the value that Julia gives
# it, and a named tuple goes by the names of its fields (`_kernel_apart`). Elsewhere the line is `plain`, the assignment
# of plain values as it is written, which takes all values of both sides in a row and knows no fields.
function _kr_apart(plain, lhs, rhs, env, caller, said=Expr(:(=),lhs,rhs))
    items = Any[]
    several(x) = Meta.isexpr(x,:tuple) && !_is_record(x)
    function places(t)
        several(t) || return _is_dotted_name(t) ? only(_kr_targets((t,),env).args) : nothing
        parts = Any[places(a) for a in t.args]
        any(isnothing,parts) ? nothing : _kr_call(:_Places,Expr(:tuple,parts...))
    end
    function value(v)
        _is_copy(caller,v) && (v = last(v.args))
        if several(v)
            parts = Any[value(a) for a in v.args]
            return any(isnothing,parts) ? nothing : Expr(:tuple,parts...)
        end
        # `x[1]` can be an entry of an array or of a tuple of records.
        item = Meta.isexpr(v,:ref,2) && last(v.args) isa Int && _is_dotted_name(first(v.args))
        item && push!(items,v)
        item || _is_dotted_name(v) ? _kr_member(v,env) : nothing
    end
    several(lhs) || return plain
    left, right = places(lhs), value(rhs)
    (isnothing(left) || isnothing(right)) && return plain
    found = gensym(:apart)
    words = _kr_line_words(lhs,rhs,said)
    apart = _kr_call(:_kernel_apart,env,left,right,words...)
    for v in items
        apart = :($(_kr_call(:_kernel_is_tuple,_kr_member(first(v.args),env))) ? $apart : nothing)
    end
    store = _kr_call(:_kernel_store!,env,_kr_call(:first,found),_kr_call(:last,found),"",words...)
    :(let $found = $apart
        $(_kr_call(:isnothing,found)) ? $plain : $store
    end)
end
# Whether the build stores what a line between names gives (`_kernel_store!`), in the place of a rule of the run. `names`
# has the name of each value as the text writes it, with the names after its dots apart, and `nothing` for a copy.
Base.@nospecializeinfer function _kernel_holds(s, @nospecialize(values::Tuple), @nospecialize(targets::Tuple),
        @nospecialize(names::Tuple))
    kept = s.source.build.frame.kept
    # A state that the syntax pass holds under a name of its own before a later step is that state there too. By its
    # record alone it could be another one (`_check_one_held`).
    if !isempty(kept)
        for i in 1:nfields(values)
            held, named = getfield(targets, i), getfield(names, i)
            held isa _Name && held.name in kept && !isnothing(named) || continue
            value = _kernel_handing(s, getfield(values, i), first(named), last(named))
            value isa _HandedState && (s.source.build.frame.states[held.name] = value.member)
        end
    end
    _holds_record(values) && return true
    for i in 1:nfields(values)
        value = getfield(values, i)
        value isa Union{_Built,Tuple} && return true
        getfield(targets, i) isa _Name && _is_fixed_name(s, value) && return true
        # A name that is held before a later step stands for what `value` is, if that is no number or array of the
        # run (`_kernel_keeps`): `_kernel_store!` gives it that.
        if !isempty(kept)
            held = getfield(targets, i)
            if held isa _Name && held.name in kept
                _kernel_keeps(s, value) && return true
                copy = _kernel_ref(s, held.name)
                copy isa Symbol && (s.source.build.frame.copies[copy] = value isa Symbol ? value : copy)
            end
        end
        # `r = p`, where `r` is a record and the quantity `p` holds a named tuple as one value.
        value isa Symbol && value !== :self || continue
        target = getfield(targets, i)
        (target isa _Name ? _kernel_there(s, target.name) : target) isa NamedTuple && !isnothing(_whole_type(s.source, value)) &&
            return true
    end
    false
end
Base.@nospecializeinfer _kernel_is_tuple(@nospecialize(x)) = x isa Tuple

# `init = phase(target, position, momentum)` in a state's equations, or a
# state with its own updates: `da = dual_averaging(; target)`.
#
# `otherwise` makes the equation that the line is for any other function. Which of the two it is, is known here for a name
# of the module, and where the method is built for one that the block around the text binds.
function _kr_instance(otherwise, lhs, rhs, env, line, caller)
    lhs isa Symbol && Meta.isexpr(rhs,:call) && first(rhs.args) isa Symbol || return otherwise()
    f = first(rhs.args)
    # `parts = map(member, xs)`, where the module has the state `member`.
    if _makes_states(caller,rhs)
        g, lists = rhs.args[2], rhs.args[3:end]
        return _kr_call(:_kernel_instances!,env,QuoteNode(lhs),
            _kr_call(:_kernel_maker,QuoteNode(g),_src_held(g),GlobalRef(caller,g)),_src_place_of(Symbol[],caller),
            Expr(:tuple,(_kr_member(a,env) for a in lists)...))
    end
    if isdefined(caller,f) && _makes_state(getglobal(caller,f))
        return _kr_make_instance(lhs,rhs,env,caller,_kr_call(:_kernel_maker,QuoteNode(f),_src_held(f),GlobalRef(caller,f)))
    end
    # No block gives a state the name of one of Julia's functions, as `+`.
    isnothing(_julias_name(f, caller)) || return otherwise()
    # What the block binds under the name, or `nothing`.
    here = Expr(:if,Expr(:&&,Expr(:islocal,f),Expr(:isdefined,f)),f,nothing)
    made = try
        _kr_make_instance(lhs,rhs,env,caller,_kr_call(:_state_named,env,QuoteNode(f),here))
    catch err
        err isa ArgumentError || rethrow()
        _kr_call(:throw,err)
    end
    Expr(:if,_kr_call(:_names_state,env,QuoteNode(f),here),made,otherwise())
end
_makes_state(@nospecialize(x)) = x isa Union{ReactiveKernels.KernelSpec,_KernelState}

# `c = counter(x, 0.0)` in an update, where the module has the state `counter`: a state of the update's own, which starts
# anew each time the line runs. The build holds it from this line on, as it holds the state of an equation, and each input
# is a value of its own that the line assigns.
function _kr_state_here(x, env, line, caller)
    name, inputs = first(x.args), _kr_inputs_here(x,caller)
    # `nothing` is no value of the run, and is given to the state as it is (`_kernel_make_here!`).
    filter!(((_,value),) -> value !== :nothing && !isnothing(value),inputs)
    Expr(:block,_kr_makes_here(x,env,caller),_kr_call(:Sequence,(Expr(:if,
        _kr_call(:_takes_own,env,QuoteNode(name),QuoteNode(n)),
        _kr_block(Expr(:(=),Expr(:.,name,QuoteNode(n)),value),env,line,caller,false),_kr_call(:Sequence)) for (n,value) in inputs)...))
end
# The inputs of such a line, each with its text.
function _kr_inputs_here(x, caller)
    name, call = x.args
    state = getglobal(caller,first(call.args))
    inputs, given = _julia_names(state.inputs), Pair{Symbol,Any}[]
    for a in call.args[2:end], kw in (Meta.isexpr(a,:parameters) ? a.args : (a,))
        kw = kw isa Symbol && Meta.isexpr(a,:parameters) ? Expr(:kw,kw,kw) : kw
        if Meta.isexpr(kw,:kw,2)
            push!(given,first(kw.args) => last(kw.args))
        else
            Meta.isexpr(kw,:...) || length(given) == length(inputs) ||
                (push!(given,inputs[length(given)+1] => kw); continue)
            throw(ArgumentError("`$(_kr_written(x))` in an update gives the state `$(state.name)` its inputs $(Tuple(inputs)) " *
                "one by one"))
        end
    end
    names = first.(given)
    any(_names_update,inputs) && throw(ArgumentError("`$(_kr_written(x))`: the state `$(state.name)` takes an update, and a " *
        "state that an update makes is given values alone. Hold it with an equation of the state"))
    allunique(names) && issetequal(names,inputs) || throw(ArgumentError("`$(_kr_written(x))` in an update gives each input of " *
        "`$(state.name)` a value, also one with a default: $(join(inputs,", "))"))
    for (n,value) in given
        _mentions(value,name) && throw(ArgumentError("`$(_kr_written(x))` reads `$name`, which this line makes. Give the " *
            "value of `$n` a name of its own in a line before it"))
    end
    given
end
function _kr_makes_here(x, env, caller)
    name, call = x.args
    f, inputs = first(call.args), _kr_inputs_here(x,caller)
    # What the build can know of an input: a name, with dots or without, and a value that the text writes out.
    told(v) = v isa Union{Bool,Integer} ? _kr_call(:_Built,v) : v === :nothing || v === nothing ? _kr_call(:_Built,nothing) :
        v isa Symbol || _is_dotted_name(v) ? _kr_member(v,env; peek=true) : GlobalRef(@__MODULE__,:_not_built)
    _kr_call(:_kernel_make_here!,env,QuoteNode(name),_kr_call(:_kernel_maker,QuoteNode(f),_src_held(f),GlobalRef(caller,f)),
        QuoteNode(Tuple(first.(inputs))),Expr(:tuple,(told(v) for (_,v) in inputs)...))
end
# The names under which the text `x` makes such states.
_kr_made_names(x, caller) = QuoteNode(Tuple(unique!(_made_here!(Symbol[],x,caller))))
# The state that a line `name = f(...)` makes for a name `f` that is none of the module: the one that the block around the
# text binds, or else one that `bindings` gives with all that it needs. A state given there alone is refused
# (`_sampler_binding`), and the text of an extension has nothing of `bindings`.
Base.@nospecializeinfer _state_named(s, f::Symbol, @nospecialize(here)) = _makes_state(here) ? here : _bound_state(s, f)
Base.@nospecializeinfer _names_state(s, f::Symbol, @nospecialize(here)) = !isnothing(_state_named(s, f, here))
function _bound_state(s, f::Symbol)
    isnothing(s.reader) && !haskey(s.arguments, f) && isdefined(s.bindings, f) || return nothing
    bound = getfield(s.bindings, f)
    bound isa _ConfiguredState ? bound : nothing
end
# What makes the state or the phase point of an equation that was read so for what the module has under the name `f`.
Base.@nospecializeinfer function _kernel_maker(f::Symbol, @nospecialize(held), @nospecialize(of_module))
    held === _not_built && return of_module
    held === _unknown_layout && throw(UndefVarError(f))
    _makes_state(held) || _refuse_hidden(f)
    held
end
_refuse_hidden(f) = throw(ArgumentError("`$f` is a state or a kernel of the module, and the block around this text " *
    "gives the name another value. The equation that calls `$f` was read for that of the module; give the one of the " *
    "block another name"))
function _kr_make_instance(lhs, rhs, env, caller, maker)
    # `observe! = see!` gives the state an update, and `point(oracle!, q)` gives a phase point a function:
    # the inputs are known where the method is built.
    value(v) = v isa Symbol && _names_update(v) ? _kr_call(:_GivenName,QuoteNode(v),_kr_outer(v,caller)) :
        _kr_member(v,env; instance=(lhs,rhs,caller))
    args, kws = Any[], Any[]
    for a in rhs.args[2:end]
        for kw in (Meta.isexpr(a,:parameters) ? a.args : (a,))
            # Julia reads `observe!=see!` as a comparison, and its parser gives the same expression for both. What
            # stands on the right tells them apart: an update is a name that ends in `!`, and `nothing` is how a
            # state's header says that it needs none. Any other comparison is an expression, as `n != 0` is, and
            # is refused in the words for one (`_kr_member`): after the `;` it would be taken for a keyword.
            if Meta.isexpr(kw,:call,3) && first(kw.args) === :!= && kw.args[2] isa Symbol
                left, right = kw.args[2], kw.args[3]
                # `$(left)!`, since `$left!` would be the value of a name `left!`.
                right isa Symbol && _names_update(right) && throw(ArgumentError(
                    "`$(left)!=$right` reads as `$left != $right`; to give the update `$(left)!`, write " *
                    "`$(left)! = $right` with spaces"))
                right === :nothing && throw(ArgumentError(
                    "`$(left)!=nothing` reads as `$left != nothing`; a state is given no update `$(left)!` by " *
                    "leaving the input out"))
                throw(ArgumentError("expected a reactive field or method argument, got $kw"))
            end
            Meta.isexpr(kw,:...) && throw(ArgumentError("`$kw` in `$rhs`: a state and a phase point are given each input by " *
                "itself, by position or by its name"))
            if Meta.isexpr(kw,:kw)
                push!(kws,Expr(:kw,first(kw.args),value(last(kw.args))))
            elseif Meta.isexpr(a,:parameters)
                # `f(x; w, s.scale)` gives the inputs `w` and `scale`.
                _is_dotted_name(kw) || throw(ArgumentError("`$kw` in `$rhs`: write `name=value` for an input by its name"))
                k,v = kw isa Symbol ? (kw,kw) : (last(kw.args).value,kw)
                push!(kws,Expr(:kw,k,value(v)))
            else
                push!(args,value(a))
            end
        end
    end
    # The names that are given to it, of which one can be that of a function.
    given = Any[Meta.isexpr(a,:kw) ? last(a.args) : a for x in rhs.args[2:end]
        for a in (Meta.isexpr(x,:parameters) ? x.args : (x,))]
    names = unique!(Symbol[a for a in given if a isa Symbol && a ∉ _KERNEL_CONSTANTS && a !== :__self__])
    _kr_call(:_kernel_instance!,env,QuoteNode(lhs),maker,_src_place_of(names,caller),
        Expr(:tuple,args...),Expr(:tuple,Expr(:parameters,kws...)),QuoteNode(Tuple(_kr_fields_of!(Symbol[],rhs,lhs))))
end
# The fields of `name` that `x` reads with a dot, as `a` in `part(name.a.mu)`: what the line that makes `name` a state
# or a phase point reads of that name itself (`_check_read_above`).
function _kr_fields_of!(found, x, name::Symbol)
    x isa Expr && x.head ∉ (:->,:quote) || return found
    if Meta.isexpr(x,:.,2) && x.args[2] isa QuoteNode
        x.args[1] === name && x.args[2].value isa Symbol && push!(found,x.args[2].value)
        return _kr_fields_of!(found,x.args[1],name)
    end
    foreach(a -> _kr_fields_of!(found,a,name),x.args)
    found
end

# `x op= y` is `x = x op y`. `&` and `|` compute both sides, as in Julia.
const _kr_updates = Dict(:(+=)=>:+, :(-=)=>:-, :(*=)=>:*, :(/=)=>:/,
    :(.+=)=>:.+, :(.-=)=>:.-, :(.*=)=>:.*, :(./=)=>:./, :(&=)=>:&, :(|=)=>:|, :(.&=)=>:.&, :(.|=)=>:.|)
# Whether the assignment `x` is `p .= v` or `p .+= v`, which write into what `p` has and give the name no other value.
_is_dotted_write(x::Expr) = startswith(String(x.head),'.')

# An assignment whose right side holds a choice that the build may decide
# (kernel_static.jl): `x = c ? a : b` is `x = a` or `x = b` where the build
# knows `c`, `x = nothing` gives the name a value of the build, and
# `values[family.scale]` reads the field that the name `family.scale` is fixed
# to. `plainly` builds an assignment as it is written, which is what any other
# statement becomes. Where the method leaves such a place to the run, the search
# goes on behind it: `tried` holds the places that are left so. `decided` has what
# each split asked and what was taken: the `:first` arm, the `:second`, or the text
# as it is `:written`. The build knows the same of a condition that stands in the
# line again, so that one is not asked, and four choices by one name cost what one
# costs. Behind a third condition that is left to the run nothing is looked at, and
# what stands there is built as it is written.
#
# The arms are built where the text is read, so what the build of an assignment
# refuses there is refused for each arm, whichever the method takes. An arm is
# an assignment that the author did not write: `of` is `Expr(:kr_arm, written,
# arm)`, the author's statement and the arm of it that `x` takes, and `plainly`
# gets it for the words of a refusal (`_kr_said`). It is `nothing` where `x` is
# the author's own. Where `x` is an assignment of the syntax pass, `of` comes
# from there (`_Authored`).
function _kr_chosen(plainly, x, env, derived, tried=(), of=nothing, decided=())
    lhs, rhs = x.args
    if x.head === :(=) && Meta.isexpr(lhs,:tuple) && Meta.isexpr(rhs,:tuple) && !_is_record(rhs) &&
            length(lhs.args) == length(rhs.args) && any(==(:nothing),rhs.args)
        # `a, b = x, nothing`: every value is read before a name changes what it stands for.
        absent = findall(==(:nothing),rhs.args)
        kept = setdiff(eachindex(rhs.args),absent)
        said = isnothing(of) ? _said_alone(x) : of
        rest = isempty(kept) ? () : (_kr_chosen(plainly,length(kept) == 1 ?
            Expr(:(=),lhs.args[only(kept)],rhs.args[only(kept)]) :
            Expr(:(=),Expr(:tuple,lhs.args[kept]...),Expr(:tuple,rhs.args[kept]...)),env,derived,tried,said,decided),)
        return _kr_call(:Sequence,rest...,(_kr_chosen(plainly,Expr(:(=),lhs.args[i],:nothing),env,derived) for i in absent)...)
    end
    if x.head === :(=) && rhs === :nothing
        # A name takes `nothing`, in the equations of a state as in an update (`_kernel_bind!`).
        lhs isa Symbol || throw(ArgumentError("`$lhs = nothing`: " * (derived ?
            "only a name takes `nothing` among the equations of a state, as in `part = nothing`" :
            "the run holds no `nothing` in a field or in an entry of a value that is there. A name of its own takes " *
            "`nothing`, as in `part = nothing`, and so does a field of a named tuple where a line makes that, as in " *
            "`r = (; part=nothing)`")))
        # The words for a line of the syntax pass, as that of `return nothing`.
        words = derived ? () : _kr_line_words(lhs,rhs,_kr_said(x,of))
        return _kr_call(:_kernel_bind!,env,QuoteNode(lhs),nothing,derived,(length(words) == 3 ? (words[3],) : ())...)
    end
    asks = x.head === :(=) ? _kr_asks_nothing(rhs) : nothing
    if !isnothing(asks)
        # `on = isnothing(prior)` is `on = true` or `on = false` where the build knows which, as with a choice `c ? a : b`.
        question, answer = asks
        whole, names = isnothing(of) ? (x,()) : (first((of::Expr).args),(of::Expr).args[3:end])
        said(value) = Expr(:->,Expr(:tuple),plainly(Expr(:(=),lhs,value),Expr(:kr_arm,whole,value,names...)))
        return _kr_call(:_kernel_presence,env,_kr_begin_static(env,_kr_static(question,env)),said(answer),said(!answer),
            Expr(:->,Expr(:tuple),plainly(x,of)))
    end
    found = count(d -> last(d) === :written,decided) < 3 ? _kr_find_choice(rhs,env,tried) : nothing
    isnothing(found) && return plainly(x,of)
    node, flag = found
    # `values[p.q]` can be a condition too, which is another question than the name of the field.
    asked = node.head === :ref ? (:name,node) : (:condition,first(node.args))
    function with(value, as, taken)
        # The right side is made anew, and the places in `tried` with it.
        made = IdDict{Any,Any}()
        right = _kr_replaced!(made,rhs,node,value)
        _kr_chosen(plainly,Expr(x.head,lhs,right),env,derived,map(t -> made[t],tried),as,(decided...,asked => taken))
    end
    # An arm of an arm is said as an arm of the author's statement, which is the first that was split.
    whole, names = isnothing(of) ? (x,()) : (first((of::Expr).args),(of::Expr).args[3:end])
    # A name fixed at build names a field.
    known(taken) = node.head === :ref ? with(Expr(:kr_at,node.args...),of,taken) :
        (value = _strip_block(node.args[taken === :first ? 2 : 3]); with(value,Expr(:kr_arm,whole,value,names...),taken))
    written(decided) = _kr_chosen(plainly,x,env,derived,(tried...,node),of,decided)
    earlier = findfirst(d -> first(d) == asked,decided)
    if !isnothing(earlier)
        taken = last(decided[earlier])
        return taken === :written ? written(decided) : known(taken)
    end
    left = written((decided...,asked => :written))
    node.head === :ref && return Expr(:if,flag,known(:first),left)
    thunk(body) = Expr(:->,Expr(:tuple),body)
    _kr_call(:_kernel_choice,env,_kr_begin_static(env,flag),thunk(known(:first)),thunk(known(:second)),thunk(left))
end

# `x` with `value` in the place of `node`. `made` gets what each expression of `x`
# has become, and an expression that stands in `x` twice becomes one again.
function _kr_replaced!(made::IdDict{Any,Any}, x, node=nothing, value=nothing)
    x === node && return value
    x isa Expr || return x
    haskey(made,x) && return made[x]
    made[x] = Expr(x.head,Any[_kr_replaced!(made,a,node,value) for a in x.args]...)
end

# The names between which `lhs = rhs` chooses, as `inner` and `other` in `e = c ? inner : other`: none where an arm is
# anything else, or where the left side is no name.
_names_chosen(lhs, rhs) = lhs isa Symbol && _is_choice(_strip_block(rhs)) ? _names_chosen!(Symbol[],rhs) : Symbol[]
_is_choice(x) = Meta.isexpr(x,(:if,:elseif),3)
function _names_chosen!(names, x)
    x = _strip_block(x)
    x isa Symbol && x !== :nothing && return push!(names,x)
    _is_choice(x) || return empty!(names)
    for arm in x.args[2:3]
        n = length(names)
        length(_names_chosen!(names,arm)) > n || return empty!(names)
    end
    names
end
# `lhs = c ? a : b` as a branch with an assignment in each arm, which is said as an arm of the statement (`_kr_chosen`).
function _choice_as_branch(x, of)
    lhs, rhs = first(x.args), _strip_block(last(x.args))
    whole, names = isnothing(of) ? (x,()) : (first((of::Expr).args),(of::Expr).args[3:end])
    arm(value) = Expr(:block,_Authored(Expr(:kr_arm,whole,value,names...)),Expr(:(=),lhs,value))
    Expr(:if,first(rhs.args),arm(_strip_block(rhs.args[2])),arm(_strip_block(rhs.args[3])))
end

# The first place in `x` that the build may decide, with the code of what it
# knows there: a choice `c ? a : b`, or `values[path]` with a path for the name
# of a field. What an anonymous function or a comprehension holds is its own.
# So is a name that a `let`, a loop or a named function in `x` binds, `own`: the
# build knows nothing of it, whatever the state calls so.
function _kr_find_choice(x, env, tried, own=Symbol[])
    x isa Expr && x.head ∉ (:->,:comprehension,:typed_comprehension,:generator,:quote,:kr_map) || return nothing
    if !any(t -> t === x,tried)
        if x.head in (:if,:elseif) && length(x.args) == 3
            flag = _reads_any(first(x.args),own) ? _src_ref(:_not_built) : _kr_static(first(x.args),env)
            _is_not_built(flag) || return x, flag
        elseif !_reads_any(x,own) && _is_choice_of_field(x)
            return x, _kr_call(:_static_is_name,env,_kr_known(x.args[2],env))
        end
    end
    _first_found(((part,names),) -> _kr_find_choice(part,env,tried,names),_parts_with_names(x,own))
end
# The statement `said` writes into `part`, a `values[index]`. That is the field of `values` where the build knows `index` as
# a name, and an array of its own where `index` holds indices.
Base.@nospecializeinfer function _kernel_picks_no_field(s, @nospecialize(index), @nospecialize(part), @nospecialize(said),
        line::LineNumberNode)
    _static_is_name(s,index) || return nothing
    update, field = _kernel_update(s), "$(first(part.args)).$(_kernel_symbol(s,index))"
    _refuse_write(isnothing(update) ? nothing : update.name,[field],said,part,line; is="is")
end
# The statement `x` as built for the case that the build knows `p.q` of a `values[p.q]` as a name (`_kr_chosen`), where it
# writes into that field: the refusal of it, which stands in the place of the statement. Nothing for any other statement.
function _kr_picks_field(x, env, line, caller)
    for field in _kr_picked!(Any[],last(x.args))
        entry = gensym(:entry)
        reads = _spelled_out(_kr_unpicked(_replace_node(last(x.args),field,entry)),caller)
        entry in _written_names(reads,caller,(entry,)) || continue
        return _kr_call(:_kernel_picks_no_field,env,_kr_known(last(field.args),env),QuoteNode(_kr_unpicked(field)),
            QuoteNode(_kr_written(_kr_unpicked(x))),QuoteNode(line))
    end
    nothing
end
# A call of the update `called` is told `part`, as `flag ? p : q`, under `name`, which the pass made for it. `ways` has each
# place of the text that this can be with what it holds, as `p` and `q`, and `nothing` for one that the build has decided
# against. `value` is the text of `part` where that can be what a call returned, as `keep(p)`. A number or an array is told
# in a copy, by the rule for every call. A field of a named tuple is written where the caller has it, and `name` is a value
# of its own, unless the build gave it the quantities of a place. Whether the update writes there is collected with a mark
# in the place of the value, as in `_writes_told`: the build may not know the type of `identity(p)`. `writes_of` notes what
# the call writes.
Base.@nospecializeinfer function _kernel_tells_no_part(@nospecialize(writes_of), s, text::_TextPlace, name::Symbol,
        @nospecialize(ways::Tuple), called::Symbol, @nospecialize(part), @nospecialize(value), line::LineNumberNode)
    given, places, theirs = _kernel_ref(s,name), Any[], Any[]
    for i in 1:nfields(ways)
        way = getfield(ways,i)
        isnothing(way) && continue
        place, of = way
        # A part that is `nothing` here, or a number that is fixed, is not written by anybody.
        of isa _Built && continue
        push!(places,place)
        # The fields that one entry has, for all entries.
        push!(theirs,of isa _KernelBank ? of.slots : of)
    end
    holds(@nospecialize(x)) = x isa _Part ? !isnothing(_whole_type(s.source,x)) :
        x isa Tuple ? any(holds,Any[getfield(x,i) for i in 1:nfields(x)]) : _holds_named_tuple(s,x)
    slots(@nospecialize(x)) = (found = Set{Symbol}(); _kernel_write!(found,x); found)
    isdisjoint(slots(given),slots(Tuple(theirs))) || return nothing
    values = Any[given,theirs...]
    k = isempty(theirs) ? nothing : findfirst(holds,values)
    isnothing(k) && isnothing(value) && return nothing
    told, writes = copy(s.arguments), _ToldWrites()
    stand(@nospecialize(x)) = _Part(_TOLD,something(_whole_type(s.source,x),Any))
    # One of several named tuples, as in `first(rows)`, has fields that nothing here knows, and so has the value of a call.
    told[name] = isnothing(k) || values[k] isa Tuple ? _Part(_TOLD,Any) :
        values[k] isa _Part ? stand(values[k]) : _map_record(stand,values[k])
    writes_of(writes,_kernel_subscope(s,told,s.handed))
    isdisjoint((_TOLD,_DRAWN_FROM),writes.slots) ||
        _kernel_tells_field(s,text,given,unique!(places),called,part,isnothing(k) ? value : nothing,line)
    # The value of a call, or a named tuple that the text writes out, can have a named tuple of the text as a part. Where the
    # update writes a field of a part, it is asked about that as if it were told it alone.
    isnothing(k) || return nothing
    for way in sort!(unique!(Any[way[1:n] for way in writes.ways for n in 1:length(way)-1]);by=way -> (length(way),string(way)))
        _kernel_tells_field(s,text,given,places,called,part,value,line,way)
    end
end
function _kr_picked!(fields, x)
    x isa Expr && x.head ∉ (:quote,:inert) || return fields
    x.head === :kr_at && push!(fields,x)
    foreach(a -> _kr_picked!(fields,a),x.args)
    fields
end
# The place that has the entry `bank[i]`, or the place itself.
_told_place(x) = Meta.isexpr(x,:ref) ? first(x.args) : x
# `x` with each such field as the text writes it, `values[p.q]`.
_kr_unpicked(x) = x isa Expr && x.head ∉ (:quote,:inert) ?
    Expr(x.head === :kr_at ? :ref : x.head,(_kr_unpicked(a) for a in x.args)...) : x

# The body of a loop of the run: what a name stands for at build cannot change there.
_kr_looped(body, env) = _kr_call(:_kernel_looped,env,_kr_call(:_kernel_enter,env),body)

# Among the equations of a state nothing runs. Each equation gives a name its
# value by what it writes into the scope, and what the equations return is
# dropped where a state is set up (`kernel_method`, `_kernel_instance!`). A call
# that no name takes, or a loop, would be built there and never run.
#
# The words advise one form, the step inside an update. An equation that takes
# the call's result is none for the update of a held state: `y = clear!(inner)`
# among the equations calls a function of `bindings` or of the module that has
# the name `clear!`, with the record of `inner`, and not the state's update.
#
# `a += 1` there is no step either. It is `a = a + 1`, which as an equation gives the name its value from
# the name itself. Built so, the method was refused where its graph is made, "method dependencies contain a
# cycle", for an `a` that the method is given, and "cannot infer sampler layout for a" for one that it is
# not: neither names the statement. `would` says what the statement would be in place of a step.
_kr_no_step(what, step, would="this would be built and never run") = throw(ArgumentError(
    "$what among the equations of a state, where nothing runs: " *
    "an equation gives a name its value, and $would. Write the $step inside an update of the state"))

# The slot of `name` in one part of a loop over `zip`, a name that the part gives its first value. No quantity stands for
# it before that: the value can be a named tuple, and a name of a loop inside has one of its own.
function _part_slot(s, name::Symbol)
    slot = _free_slot(s.source, Symbol("#part_", name))
    while any(x -> x === slot, values(s.arguments))
        slot = _free_slot(s.source, Symbol(slot, :_))
    end
    _said_anew!(s, slot, name)
end

# The states that the names `names` of a loop over `zip` are handed in one pass, beside those of the scope: an entry of a
# list of states (`_kernel_instances!`) is that state, as an argument is that was given one.
Base.@nospecializeinfer function _handed_entries(s, @nospecialize(names), @nospecialize(entries))
    isempty(s.source.build.held_states) && return s.handed
    handed = s.handed
    for (name, entry) in zip(names, entries)
        held = entry isa NamedTuple ? _kernel_held(s, entry) : nothing
        isnothing(held) && continue
        handed === s.handed && (handed = isnothing(handed) ? Dict{Symbol,Any}() : copy(handed))
        handed[name] = last(held)
    end
    handed
end
# What the body of such a loop writes (`_kr_effects`). Over a list of states it is collected once for each of them, since
# an update that the body calls on the name of the loop writes the values of that state. The same where the body makes a
# state, one for each pass, under one of the names `made`. Over other lists the names of the loop stand for nothing here,
# and the body is read once.
function _kernel_zip_effects(f, s, names, lists, made=())
    of_states(x) = x isa Tuple && any(e -> e isa NamedTuple && !isnothing(_kernel_held(s, e)), x)
    isempty(made) && !any(of_states, lists) && return f(s)
    parts = map(lists) do x
        x isa Symbol && _type_so_far(s.source, x; spare=false) <: Tuple ? _zip_parts!(s.source, x) : x
    end
    known = filter(i -> parts[i] isa Tuple, eachindex(parts))
    isempty(known) && return f(s)
    for i in 1:minimum(k -> length(parts[k]), known)
        here, entries = Any[names[k] for k in known], Any[parts[k][i] for k in known]
        args = merge(s.arguments, _kernel_arguments(here, entries))
        foreach(name -> args[name] = _part_slot(s, name), made)
        f(_kernel_subscope(s, args, _handed_entries(s, here, entries)))
    end
    nothing
end
# Build each pass with the corresponding part under each name of the loop. What the name `gather` stands for after each of
# them is kept as a tuple under that name, for the line behind the loop (`_kernel_gathered!`).
function _kernel_zip(f, s, names, lists, assigned, gather::Union{Nothing,Symbol}=nothing, made=())
    isnothing(gather) || foreach(x -> _check_mapped_list(s.source, x), lists)
    parts = map(x -> _zip_parts!(s.source, x), lists)
    n = length(first(parts))
    all(xs -> length(xs) == n, parts) || throw(ArgumentError(
        "`zip` needs tuples of the same length, got $(join(length.(parts), ", "))"))
    # Quantities first assigned within a pass can have a different size
    # for the next part. Keep only the surrounding names between passes.
    locals = filter(assigned) do name
        name in names && return false
        name in made && return true
        value = _kernel_there(s, name)
        value isa Symbol && !_declared(s.source, value)
    end
    # A name of the update's own that is `nothing` before the loop can take a value of another size from each part. A field
    # of the state has one quantity.
    absent = filter(name -> name ∉ names && get(s.arguments, name, nothing) === _Built(nothing), assigned)
    frame = s.source.build.frame
    outer = copy(frame.anew)
    steps, cells = MethodInstruction[], Any[]
    for entries in zip(parts...)
        args = merge(s.arguments, _kernel_arguments(names, entries))
        for name in locals
            args[name] = _part_slot(s, name)
        end
        push!(steps, f(_kernel_subscope(s, args, _handed_entries(s, names, entries))))
        isnothing(gather) || push!(cells, args[gather])
        # The next part, and the lines after the loop, go on from what this one made of the names around the loop.
        _keep_names!(s, args, (names..., locals...))
        # A name that a part gives its first value has none in the next (`_had_value`, `_kernel_bind!`).
        for name in locals
            delete!(frame.set, name)
            delete!(frame.homes, name)
        end
        union!(frame.anew, absent)
    end
    frame.anew = outer
    isnothing(gather) || (s.arguments[gather] = Tuple(cells))
    Sequence(steps...)
end
function _check_mapped_list(ctx, x)
    x isa Symbol || return
    T = _type_so_far(ctx, x; spare=false)
    T <: Tuple && isconcretetype(T) || throw(ArgumentError("`map` calls a method for each entry of $(_said_bare(ctx, x)), " *
        "and the build writes a call for each entry of a tuple of known length only. Over an array write a comprehension, as " *
        "in `[method(v) for v in x]`"))
end
# An entry can be a value that has a name already, as `x` of an entry in `map(part -> part.x, parts)` (kernel_names.jl).
function _kernel_gathered!(s, name::Symbol, gather::Symbol)
    targets, cells = (_Name(name),), pop!(s.arguments, gather)
    _kernel_second!(s, targets, Any[cells], [_name_of_text(s, name)], [""], _kernel_store!(s, targets, (cells,)))
end

# `of` says what the author wrote, where `x` is a statement of the syntax pass (`_Authored`).
function _kr_block(x, env, line, caller, derived, of=nothing)
    ctx = _kr_scope_field(env,:source)
    if _kr_isfield(x)
        return _kr_call(:Materialize,_kr_call(:_source_slot,ctx,_kr_member(x,env)))
    end
    x isa Expr || throw(ArgumentError("unsupported reactive method statement $x"))
    if x.head === :block
        items, told, round = Any[], nothing, nothing
        # The front end writes questions in front of a statement, and then `of` is that of the statement.
        final = findlast(a -> !(a isa _BESIDE_LINES),x.args)
        for (i,a) in enumerate(x.args)
            if a isa LineNumberNode
                line = a
            elseif a isa _Authored
                told = a.said
            elseif a isa _RoundLine
                round = a
            else
                built = _kr_block(a,env,line,caller,derived,isnothing(told) && i == final ? of : told)
                isnothing(round) || (built = _kr_call(:_kernel_round!,env,built,_kr_member(round.of,env),QuoteNode(round.kind),
                    round.name isa Symbol ? QuoteNode(round.name) : nothing,_statement_said(round.said),round.back,_kr_place(line)))
                push!(items,built)
                told = round = nothing
            end
        end
        return length(items) == 1 ? only(items) : _kr_call(:Sequence,items...)
    elseif x.head === :(=) || x.head === :(.=)
        Meta.isexpr(last(x.args),:kr_map) && return _kr_map(x.args...,env,caller)
        Meta.isexpr(last(x.args),:kr_gathered) &&
            return _kr_call(:_kernel_gathered!,env,QuoteNode(first(x.args)),only(last(x.args).args))
        !derived && x.head === :(=) && _makes_one_state(caller,last(x.args)) && return _kr_state_here(x,env,line,caller)
        if Meta.isexpr(last(x.args),:kr_collect)
            field, index, source, axis, number = last(x.args).args
            return _kr_call(:_kernel_collect, env, _kr_member(first(x.args),env),
                _kr_member(field,env), _kr_member(index,env), _kr_member(source,env), axis, number)
        end
        fields = derived && x.head === :(=) ? _kr_field_equations(x.args...) : nothing
        isnothing(fields) || return Expr(:block,_kr_call(:_kernel_scratch!,env,QuoteNode(first(fields))),
            _kr_block(last(fields),env,line,caller,true))
        code = _kr_chosen(x,env,derived,(),of) do x, of
            refused = _kr_picks_field(x,env,line,caller)
            isnothing(refused) || return refused
            if derived
                eqs = Any[]
                rhs = _kr_name_entries!(eqs, x.args[2]; whole=true)
                if !isempty(eqs)
                    # One by one: a comprehension over `eqs` is a call on values of unknown type.
                    made, texts = Symbol[], Pair{Symbol,Any}[]
                    for eq in eqs
                        push!(made, first((eq::Expr).args)::Symbol)
                        push!(texts, last(made) => last((eq::Expr).args))
                    end
                    equations = Expr(:block, _kr_call(:_kernel_scratch!, env, QuoteNode(Tuple(made))),
                        _kr_block(Expr(:block, eqs..., Expr(x.head, x.args[1], rhs)), env, line, caller, true))
                    return _holds_identity(rhs) ? _kr_told_written(texts, env, equations) : equations
                end
            end
            function plain()
                said = _kr_said(x,of)
                fills = !derived && x.head === :.=
                whole = _kr_names_assignment(x.args...,env,line,caller,derived,said; fills)
                isnothing(whole) || return whole
                function assigned()
                    lhs, value = x.args
                    # `w .= rows[i].at`: the field of an entry is read by a line of its own.
                    if fills && _is_entry_field(value)
                        scope, entry = gensym(:entry), gensym(:value)
                        steps = (_kr_assign(entry,value,scope,line,caller,false,said),
                            _kr_assign(lhs,_kr_filled(lhs,entry),scope,line,caller,false,said))
                        code = _kr_call(:_kernel_temps,Expr(:->,scope,_kr_call(:Sequence,steps...)),env,
                            QuoteNode((entry,)),QuoteNode((nothing,)))
                        return _kr_apart(code,lhs,value,env,caller,said)
                    end
                    fills && (value = _kr_filled(lhs,value))
                    code = _kr_assign(lhs,value,env,line,caller,derived,said)
                    derived ? code : _kr_apart(code,first(x.args),value,env,caller,said)
                end
                derived ? _kr_instance(assigned,x.args...,env,line,caller) : assigned()
            end
            x.head === :(=) && !derived ? _kr_bank_assignment(x.args...,env,plain,
                (name,value,scope) -> _kr_assign(name,value,scope,line,caller,false,_kr_said(x,of))) : plain()
        end
        !derived && x.head === :.= && (code = _kr_call(:_kernel_into!,env,code,_kr_place(line)))
        # `r .= other` writes into what the name holds, as `copy!` does.
        onto = !derived && x.head === :.= && first(x.args) isa Symbol
        onto && return Expr(:block,_kr_call(:_kernel_onto!,env,_kr_member(first(x.args),env)),code)
        derived || x.head === :.= || (code = _kr_only_read(first(x.args),env,code))
        # `e = c ? inner : other` between states of one kind gives `e` a state, as
        # `if c; e = inner; else; e = other; end` does.
        states = derived || x.head === :.= ? Symbol[] : _names_chosen(x.args...)
        isempty(states) && return code
        return Expr(:if,_kr_call(:_states_of_one_kind,env,QuoteNode(states)),
            _kr_block(_choice_as_branch(x,of),env,line,caller,derived,isnothing(of) ? _said_alone(x) : of),code)
    elseif x.head === :kr_static
        # A literal `true` or `false` that the syntax pass named for a call (`_kr_mark_known`).
        name, assignment = x.args
        known = _kr_begin_static(env,_kr_static(last(assignment.args),env))
        return _kr_call(:_kernel_noted,env,QuoteNode(name),known,
            Expr(:->,Expr(:tuple),_kr_block(assignment,env,line,caller,derived)))
    elseif x.head === :kr_picks
        index, part, said = x.args
        return Expr(:block,_kr_call(:_kernel_picks_no_field,env,_kr_known(index,env),part,_kr_quoted(said),QuoteNode(line)),
            _kr_call(:Sequence))
    elseif x.head === :kr_given
        value, part, said = x.args
        return Expr(:block,_kr_call(:_kernel_asks_given,env,_kr_place(value,caller),value,_kr_quoted(part),_kr_quoted(said),QuoteNode(line)),
            _kr_call(:Sequence))
    elseif x.head === :kr_told
        call, name, part, ways, value = (a.value for a in x.args)
        scope, writes = gensym.((:scope,:writes))
        # The branches that the build can still take, as in `_kr_effects`.
        function way(conditions, place)
            isempty(conditions) && return Expr(:tuple,QuoteNode(place),_kr_member(_told_place(place),env; peek=true))
            c, holds = first(conditions)
            Expr(:if,Expr(:call,GlobalRef(Core,:(===)),_kr_static(c,env),!holds),nothing,way(Base.tail(conditions),place))
        end
        theirs = (way(conditions,place) for (conditions, places) in ways for place in places if _kr_isfield(_told_place(place)))
        return Expr(:block,_kr_call(:_kernel_tells_no_part,
            Expr(:->,Expr(:tuple,writes,scope),_kr_invoke(call,scope,caller; writes)),env,_kr_place(value,caller),QuoteNode(name),
            Expr(:tuple,theirs...),QuoteNode(first(call.args)),QuoteNode(_kr_written(part)),QuoteNode(value),QuoteNode(line)),
            _kr_call(:Sequence))
    elseif x.head === :kr_early
        # Statements, after the build is told the names of `_hold!` among them, which of these hold a name where the text
        # keeps a name, and the names that hold what an argument of a call made itself (`_BuildFrame`).
        names, statements, kept, of_calls = x.args
        code = _kr_block(statements,env,line,caller,derived)
        notes = Any[]
        isempty(names) || push!(notes,_kr_call(:_kernel_early!,env,QuoteNode(names),QuoteNode(kept)))
        isempty(of_calls) || push!(notes,_kr_call(:_kernel_made!,env,QuoteNode(of_calls)))
        return isempty(notes) ? code : Expr(:block,notes...,code)
    elseif x.head === :kr_unheld
        # What the steps can write is collected before they are built, as it is for an update, and by the names that
        # the text has there.
        steps, names, heads = x.args
        writes, outside = gensym(:writes), gensym(:outside)
        return :(let $outside = $(_kr_call(:_kernel_outside,env))
            $(_kr_call(:_kernel_unheld,Expr(:->,Expr(:tuple),_kr_block(steps,env,line,caller,derived)),
                Expr(:->,writes,_kr_effects(steps,outside,writes,caller)),env,QuoteNode(names),QuoteNode(heads)))
        end)
    elseif x.head === :kr_call
        targets, call, cell, lookup = x.args
        invoked = _kr_only_read(Expr(:tuple,targets...),env,_kr_invoke(call,env,caller; targets, cell))
        invoked = _kr_says_call(call,env,invoked)
        lookup || return invoked
        lhs = length(targets) == 1 ? only(targets) : Expr(:tuple, targets...)
        plain = _kr_block(Expr(:(=), lhs, call), env, line, caller, false, of)
        return Expr(:if, _kr_member_call(call, env, caller), invoked, plain)
    elseif x.head === :kr_beside
        statement, asked, said = x.args
        return _kr_beside(statement,asked,said,_kr_block(statement,env,line,caller,derived),env,caller)
    elseif x.head === :kr_while
        test, flag, body = x.args
        return _kr_call(:While,_kr_call(:_source_slot,ctx,_kr_member(flag,env)),
            _kr_looped(_kr_block(body,env,line,caller,derived),env),_kr_looped(_kr_block(test,env,line,caller,derived),env))
    elseif haskey(_kr_updates,x.head)
        derived && _kr_no_step("`$x` stands", "statement",
            "this would give `$(first(x.args))` its value from `$(first(x.args))` itself")
        return _kr_chosen(x,env,derived,(),of) do x, of
            refused = _kr_picks_field(x,env,line,caller)
            isnothing(refused) || return refused
            lhs, rhs = x.args
            code = _kr_assign(lhs,Expr(:call,_kr_updates[x.head],lhs,rhs),env,line,caller,derived,_kr_said(x,of))
            if x.head in (:(+=), :(.+=)) && isdefined(caller, :+) && getglobal(caller, :+) === (+)
                code = _kr_add_slice(lhs, rhs, env, code)
            end
            startswith(String(x.head),'.') ? _kr_call(:_kernel_into!,env,code,_kr_place(line)) : _kr_only_read(lhs,env,code)
        end
    elseif x.head === :macrocall && first(x.args) === Symbol("@__dot__")
        return _kr_block(macroexpand(caller,x),env,line,caller,derived)
    elseif x.head === :if || x.head === :elseif
        c, y = x.args[1:2]
        yes = _kr_block(y,env,line,caller,derived)
        no = length(x.args)==3 ? _kr_block(x.args[3],env,line,caller,derived) : _kr_call(:Sequence)
        # The statements of a guard are always the first arm, so that a
        # target which does not test the guard runs that arm: its test is
        # never turned round, and every test made of it carries its mark.
        guard = _kr_guarded(_kr_condition(c))
        guard && (c = _kr_condition(c).args[2])
        thunk(body) = Expr(:->,Expr(:tuple),body)
        negated(c) = !guard && Meta.isexpr(c,:call,2) && c.args[1] === :!
        tested(c) = thunk(_kr_test(negated(c) ? c.args[2] : c, env, line, caller, guard, of))
        # The build decides the branch where it knows the condition (kernel_static.jl).
        flag = _kr_static(c,env)
        arguments = Any[env, _is_not_built(flag) ? flag : _kr_begin_static(env,flag), derived, negated(c), tested(c), thunk(yes), thunk(no)]
        leaves = _is_not_built(flag) ? nothing : _kr_leaves(c)
        # The parts of `a && b`: what the build knows of each, and the test of each alone.
        isnothing(leaves) || push!(arguments,
            Expr(:tuple,(Expr(:tuple,_kr_static(leaf,env),negated(leaf),tested(leaf)) for leaf in leaves)...))
        return _kr_call(:_kernel_decide,arguments...)
    elseif x.head === :while
        derived && _kr_no_step("a `while` loop stands", "loop")
        asked = _kr_asked_names!(Symbol[],x.args[1])
        if !isempty(asked)
            assigned = Symbol[]
            _kernel_locals!(assigned, x.args[2])
            written = _kr_calls_update(x.args[2]) ? Tuple(asked) : Tuple(n for n in asked if n in assigned)
            return Expr(:block,
                _kr_call(:_kernel_asks_rounds,env,QuoteNode(Tuple(asked)),QuoteNode(written),_statement_said(_kr_written(x.args[1]))),
                _kr_call(:While,_kr_test(x.args[1],env,line,caller),_kr_looped(_kr_block(x.args[2],env,line,caller,derived),env)))
        end
        return _kr_call(:While,_kr_test(x.args[1],env,line,caller),_kr_looped(_kr_block(x.args[2],env,line,caller,derived),env))
    elseif x.head === :for
        derived && _kr_no_step("a `for` loop stands", "loop")
        (i, range), body = x.args[1].args,x.args[2]
        if Meta.isexpr(range,:call) && first(range.args) === :zip
            gathers = Meta.isexpr(range.args[2],:parameters)
            lists = Expr(:tuple, (_kr_member(a, env) for a in range.args[2+gathers:end])...)
            scope = gensym(:part)
            assigned = Symbol[]
            _kernel_locals!(assigned, body)
            return _kr_call(:_kernel_zip, Expr(:->, scope, _kr_block(body,scope,line,caller,false)), env,
                QuoteNode(Tuple(i.args)), lists, QuoteNode(Tuple(unique(assigned))),
                gathers ? last(only(range.args[2].args).args) : nothing, _kr_made_names(body,caller))
        end
        Meta.isexpr(range,:call,3) && range.args[1] === :(:) && range.args[2] === 1 ||
            throw(ArgumentError("expected a counted 1:n kernel loop"))
        # A count fixed at build is a quantity where the loop reads it.
        count = _kr_call(:_kernel_slots,env,_kr_member(range.args[3],env))
        # The index is written in each round: no name that the build knows (`_kernel_unfixed`).
        named = i isa Symbol ? _kr_call(:_kernel_unfixed,env,QuoteNode(i),_kr_member(i,env)) : _kr_member(i,env)
        index = i === :_ ? nothing : _kr_call(:_source_index,ctx,named,count)
        loop = _kr_call(:Repeat,_kr_call(:_source_slot,ctx,count),_kr_looped(_kr_block(body,env,line,caller,derived),env),index)
        # Before the body is built, so that no line of it is read by the example of an input.
        return i === :_ ? loop : Expr(:block,_kr_call(:_enter_round!,ctx,_kr_member(i,env)),loop)
    elseif x.head === :call
        derived && _kr_no_step("`$x` stands by itself", "call")
        return _kr_says_call(x,env,_kr_invoke(x,env,caller; line))
    end
    throw(ArgumentError("unsupported reactive method statement $x"))
end

# The statement `step`, made by the code `made`, after the build was asked of each name in `asked` whether the value that
# its place has is Julia's (`_kernel_beside`). The names stand before the step in one expression, and the syntax pass
# could not say it from the texts (`_asked_beside`). What the step can write is collected as for the update that makes it,
# and what a name stands for is taken before the step is built, which can give it another value (`_asked_twice`).
function _kr_beside(step, asked, said, made, env, caller)
    writes, collected, called = gensym.((:writes,:collected,:called))
    # What the call itself writes, without the names that take its results, for the questions on one that is taken for a
    # call that changes nothing (`_late_beside`).
    is_late(a) = a.held in (:late,:moved)
    effects(w) = _kr_effects(step,env,w,caller; call_only=true)
    apart = any(is_late,asked) ? :($called = $(_kr_call(:_no_writes)); $(effects(called))) : nothing
    # The layers that the call reaches, for the questions on a name that the step gives another value (`_layer_left_out`).
    is_anew(a) = _is_held_anew(a.held)
    under = gensym(:under)
    layers = any(is_anew,asked) ? :($under = $(_kr_call(:_UnderLayers)); $(effects(under))) : nothing
    before, questions = Any[], Any[]
    named(x) = _kr_call(:_kernel_other,env,QuoteNode.(_name_parts(x))...)
    for a in asked
        # The value of the name, and those of what holds it. One that a call can return is a name of that method's text,
        # and can be one that this build does not have. So can a name that an operand reads (`:late`).
        value(x) = isnothing(a.result) && !is_late(a) ? _kr_member(x,env) : named(x)
        values, x = Any[value(a.name)], a.name
        while x isa Expr
            x = first(x.args)
            push!(values,value(x))
        end
        standing = Expr(:tuple,Expr(:tuple,values...),Expr(:tuple,(named(o) for o in a.others)...),
            isnothing(a.result) ? nothing : _kr_member(a.result,env))
        # No question is left where a call returns a new value, and where the build does not take the arm.
        in_arm((condition,taken)) = :($(_kr_static(condition,env)) !== $(!taken))
        function holds(call)
            call isa Pair && return in_arm(call)
            f,update,on,at = call
            isnothing(update) && return _kr_call(:_kernel_has_entries,env,first(values))
            on = on isa Symbol ? QuoteNode(on) : on isa Expr ? _kr_call(:_kernel_receiver,named(on)) : nothing
            outer = update === :bound ? _src_held(f) : _kr_outer(f,caller)
            _kr_call(:_kernel_hands_on,env,QuoteNode(f),QuoteNode(update),outer,on,QuoteNode(at))
        end
        if !isempty(a.calls)
            which = gensym(:which)
            answer = foldr((i,rest) -> :($which === $i ? $(holds(a.calls[i])) : $rest),eachindex(a.calls); init=false)
            standing = :($(_kr_call(:_comes_back,QuoteNode(a.table),1,Expr(:->,which,answer))) ? $standing : nothing)
        end
        for arm in reverse(a.within)
            standing = :($(in_arm(arm)) ? $standing : nothing)
        end
        given = gensym(:given)
        push!(before,Expr(:(=),given,standing))
        part(i) = :(getfield($given,$i))
        if is_anew(a)
            push!(questions,:(isnothing($given) || $(_kr_call(:_layer_left_out,env,under,QuoteNode(a.name),part(1),
                QuoteNode(a.held),said))))
            continue
        end
        changed = is_late(a) ? called : writes
        push!(questions,:(isnothing($given) || $(_kr_call(:_kernel_beside,env,changed,QuoteNode(a.name),part(1),QuoteNode(a.held),
            a.unread,a.as_own,a.handed,a.through,a.assigned,part(2),said,part(3),a.call))))
    end
    Expr(:let,Expr(:block,before...),Expr(:block,_kr_call(:_asked_twice,Expr(:->,writes,Expr(:block,apart,layers,questions...)),
        Expr(:->,Expr(:tuple),made),Expr(:->,collected,_kr_effects(step,env,collected,caller)))))
end

# Whether the code that `_kr_effects` gave for a part of a text asks what a draw or the call of a routine writes
# (`_kr_invoke`).
_kr_asks_call(x) = x isa Expr &&
    (Meta.isexpr(x,:call) && first(x.args) in (_src_ref(:_kernel_writes!),_src_ref(:_kernel_draw_writes!)) ||
        any(_kr_asks_call,x.args))
# The names that a text calls, also as `f.(x)`, into `called`, and into `handed` the plain names that it hands to a call.
# Each can stand for a function of `bindings`.
function _kr_called_names!(called, handed, x)
    x isa Expr || return
    if x.head in (:call,:.,:tuple,:parameters,:kw)
        calls = x.head === :call || (x.head === :. && Meta.isexpr(last(x.args),:tuple))
        for (i,a) in enumerate(x.args)
            a isa Symbol && !Base.isoperator(a) && a !== :(:) || continue
            names = calls && i == 1 ? called : handed
            a in names || push!(names,a)
        end
    end
    foreach(a -> _kr_called_names!(called,handed,a),x.args)
end
# The code for the place of the text (`_TextPlace`) with what the block around it has under the names of the functions in
# `x`, for the questions about the value of a call (kernel_given.jl). A name that is only handed to a call can be that of a
# quantity. Of such a name it says that the block binds it, and does not read what it is there (`_kr_argument`).
function _kr_place(x, caller)
    called, handed = _kr_function_names(x)
    bound(n) = Expr(:if,Expr(:islocal,n),_src_ref(:_unknown_layout),_src_ref(:_not_built))
    _src_call(:_text_place,caller,QuoteNode((called...,handed...)),
        Expr(:tuple,(_src_held(f) for f in called)...,(bound(n) for n in handed)...))
end
function _kr_function_names(x)
    called, handed = Symbol[], Symbol[]
    _kr_called_names!(called,handed,x isa QuoteNode ? x.value : x)
    called, setdiff(handed,called)
end
# The same for what an update returns, which another text asks when its method is built: the block can give a name its value
# below the text of the update. `nothing` where no block binds one of the names.
function _kr_place_then(x, caller)
    names = reduce(vcat,_kr_function_names(x))
    isempty(names) ? nothing : Expr(:if,foldr((f,rest) -> Expr(:||,Expr(:islocal,f),rest),names; init=false),
        Expr(:->,Expr(:tuple),_kr_place(x,caller)),nothing)
end

# Capture the fields an update may write. Looking through helper calls and
# construction-time policy branches keeps an invariant argument a direct
# read. A run-time branch conservatively includes both arms.
function _kr_effects(x, env, writes, caller; call_only=false)
    x isa Expr || return nothing
    if x.head === :block
        return Expr(:block, (_kr_effects(a,env,writes,caller) for a in x.args if a isa Expr)...)
    elseif x.head === :macrocall && first(x.args) === Symbol("@__dot__")
        return _kr_effects(macroexpand(caller,x),env,writes,caller)
    elseif x.head === :(=) && _makes_one_state(caller,last(x.args))
        return Expr(:block,_kr_makes_here(x,env,caller),_kr_call(:_kernel_made_writes!,writes,env,QuoteNode(first(x.args))))
    elseif x.head === :(=) || x.head === :(.=) || haskey(_kr_updates,x.head)
        fields = first(x.args)
        names = Meta.isexpr(fields,:tuple) ? fields.args : (fields,)
        # `_` is no name: `for _ in 1:n` counts its rounds in it, and that writes nothing.
        calls = map(filter(name -> name !== :_,names)) do field
            field = _kr_bank(field)
            root = Meta.isexpr(field,:ref) ? first(field.args) : field
            into = Meta.isexpr(field,:ref) || startswith(String(x.head),".")
            anew = x.head === :(=) && field isa Symbol
            aim = _kr_member(root,env; field=:_kernel_aim)
            into ? _kr_call(:_kernel_fill!,writes,aim) : field isa Symbol ? _kr_call(:_kernel_name!,writes,env,QuoteNode(field),aim,anew) :
                _kr_call(:_kernel_renew!,writes,aim)
        end
        return Expr(:block,calls...)
    elseif x.head in (:if,:elseif)
        flag = gensym(:constant)
        a = _kr_effects(x.args[2],env,writes,caller)
        b = length(x.args)==3 ? _kr_effects(x.args[3],env,writes,caller) : nothing
        known = _kr_early(_kr_static(first(x.args),env))
        # The arm that the build leaves out is not collected. Where it draws or calls a routine, a build that takes it
        # may change something (`_kernel_may_change!`).
        left_out(arm) = _kr_asks_call(arm) ? _kr_call(:_kernel_may_change!,writes) : nothing
        return :(let $flag = $known
            $flag === false ? $(left_out(a)) : $a
            $flag === true ? $(left_out(b)) : $b
        end)
    elseif x.head === :while
        return _kr_effects(last(x.args),env,writes,caller)
    elseif x.head === :kr_while
        return Expr(:block,_kr_effects(first(x.args),env,writes,caller),_kr_effects(last(x.args),env,writes,caller))
    elseif x.head === :kr_unheld
        return _kr_effects(first(x.args),env,writes,caller)
    elseif x.head === :kr_call
        targets, call, _, lookup = x.args
        effects = _kr_effects(call,env,writes,caller)
        lookup && (effects = Expr(:if, _kr_member_call(call, env, caller), effects))
        call_only && return effects
        return Expr(:block,effects,
            (t isa Symbol ? _kr_call(:_kernel_name!,writes,env,QuoteNode(t),_kr_member(t,env; field=:_kernel_aim),true) :
                _kr_call(Meta.isexpr(t,:.) ? :_kernel_renew! : :_kernel_write!,writes,_kr_member(t,env; field=:_kernel_aim))
                for t in targets)...)
    elseif x.head === :kr_beside
        return _kr_effects(first(x.args),env,writes,caller)
    elseif x.head === :for
        (target, range), body = first(x.args).args,last(x.args)
        if Meta.isexpr(range,:call) && first(range.args) === :zip
            scope, lists = gensym(:part), filter(a -> !Meta.isexpr(a,:parameters),range.args[2:end])
            return _kr_call(:_kernel_zip_effects,Expr(:->,scope,_kr_effects(body,scope,writes,caller)),env,
                QuoteNode(Tuple(target.args)),Expr(:tuple,(_kr_member(a,env) for a in lists)...),_kr_made_names(body,caller))
        end
        return Expr(:block,_kr_effects(first(x.args),env,writes,caller),_kr_effects(body,env,writes,caller))
    elseif x.head === :call
        return _kr_invoke(x,env,caller; writes)
    end
    nothing
end

# The call in a method's signature, under a declared return type or a `where`.
function _kr_signature_call(sig)
    while Meta.isexpr(sig,:where) || Meta.isexpr(sig,:(::),2)
        sig = first(sig.args)
    end
    sig
end
# `name(args) = ...` or `function name(args) ... end` in the body of a
# definition. A method with a return type or a `where` is a method too, as it
# is for ReactiveKernels' `@kernel`: what a definition is does not depend on
# how its methods are annotated.
_kr_method(x) = x isa Expr && x.head in (:(=),:function) && Meta.isexpr(_kr_signature_call(first(x.args)),:call)
_kr_method_name(def) = first(_kr_signature_call(first(def.args)).args)
_kr_macro_name(m) = m isa Symbol ? m : m isa GlobalRef ? m.name :
    Meta.isexpr(m,:.,2) && last(m.args) isa QuoteNode ? last(m.args).value : nothing
# A string in the line before a method makes the two one statement for Julia's parser, `Core.@doc "text" method`.
# The method is read as if the string were not there, and the text is dropped: a method of a state is no name of a
# module, so nothing would show it. `@doc text method` is the same statement as an author writes it, and the text
# there is whatever gives one: a string, one with `$`, a string macro as `raw"..."`, or a name. It is not read.
#
# `@doc f() = 1 g() = 2` is one statement for the parser too, and the first definition stands where the text does.
# Read as a docstring it would be dropped without a word, so it is refused, and so is an assignment there.
function _kr_documents(x)
    Meta.isexpr(x,:macrocall,4) && _kr_macro_name(first(x.args)) === Symbol("@doc") || return false
    text, documented = x.args[3], x.args[4]
    Meta.isexpr(text,(:(=),:function)) || return true
    said(d) = _kr_method(d) ? "the definition of `$(_kr_method_name(d))`" : "`$(Base.remove_linenums!(deepcopy(d)))`"
    throw(ArgumentError("`@doc` stands before $(said(text)) and $(said(documented)) in one statement. Julia reads the " *
        "first as the text of a docstring for the second, so it would be dropped without a word. Write each in a " *
        "line of its own. A docstring is a string in the line before its method"))
end
_kr_undocumented(x) = _kr_documents(x) && _kr_method(x.args[4]) ? x.args[4] : x
# The macros of ReactiveKernels that stand in the body of a kernel and read what they hold themselves: a function's
# definition there is refused by ReactiveKernels, or is the cell's own. `@node` is none of them: ReactiveKernels lifts
# whatever stands behind it out under a name of its own, a function's definition too, and says nothing.
const _KR_KERNEL_MACROS = (Symbol("@plate"), Symbol("@scan"), Symbol("@recipe"))
# The methods that stand inside the statement `x` and are no statements of the body: under an `if`, in a `let`, in a
# loop or behind a macro, at any depth, each with the outermost of these places in the words of a refusal. The
# methods of a definition are looked for among the statements of its body alone (`@kernel`), so none of these is
# found. The right side of an assignment is not asked: an equation may define a function for its own use.
function _kr_hidden_methods!(found, x, place=nothing)
    x isa Expr || return found
    if _kr_method(x)
        isnothing(place) || push!(found,(x,place))
        return found
    end
    here, inside = if x.head in (:if,:elseif)
        "under an `if`", x.args[2:end]
    elseif x.head === :let
        "in a `let`", x.args
    elseif x.head in (:for,:while)
        "in a `$(x.head)` loop", x.args[2:end]
    elseif x.head === :macrocall
        name = _kr_macro_name(first(x.args))
        name in _KR_KERNEL_MACROS && return found
        # A docstring is no place: what it documents is asked as if the text were not there.
        (_kr_documents(x) ? place : "behind `$(something(name,first(x.args)))`"), x.args[end:end]
    elseif x.head === :block
        place, x.args
    else
        return found
    end
    foreach(a -> _kr_hidden_methods!(found,a,something(place,here,Some(nothing))),inside)
    found
end
# Whether the name `f` is read in `x` outside the definitions of `f` itself.
function _kr_reads_name(x, f)
    x === f && return true
    x isa Expr && !(_kr_method(x) && _kr_method_name(x) == f) || return false
    any(a -> _kr_reads_name(a,f),x.args)
end
# `parts` are the statements of the body of `kernel`, and `state` says whether a method stands among them.
# - In a state, and in a body of several statements, such a statement is no equation and nothing that
#   ReactiveKernels takes, so the text was refused before, in words that name no method.
# - A body of one statement without a method among its statements is a kernel of ReactiveKernels whose value is
#   that statement, and the statement may define a function for its own use, as a helper that an arm of an `if`
#   calls. Where nothing in the statement reads the function's name, the function is all that the text defines
#   there: a method that was meant for a state, which would be handed on without a word.
# - The last statement of a body of several statements, where it is `@node(...)`, is the one such statement that
#   ReactiveKernels takes: it lifts the node out under a name and gives that name as the kernel's value. So it has
#   the rule of the one statement. A function in it whose name the statement reads is the node's own, and one
#   that nothing reads there is a method that would be dropped.
function _kr_refuse_hidden(kernel::Symbol, parts, state::Bool)
    statements = filter(x -> !(x isa LineNumberNode),parts)
    for (i,x) in enumerate(statements)
        trailing_node = !state && i == length(statements) > 1 && Meta.isexpr(x,:macrocall) &&
            _kr_macro_name(first(x.args)) === Symbol("@node")
        for (def,place) in _kr_hidden_methods!(Any[],x)
            f = _kr_method_name(def)
            trailing_node && _kr_reads_name(x,f) && continue
            if state || length(statements) > 1
                throw(ArgumentError("the method `$f` in `@kernel $kernel` stands $place, where a method is not " *
                    "looked for. Write it among the statements of the body of `$kernel`"))
            elseif !_kr_reads_name(x,f)
                throw(ArgumentError("the function `$f` in `@kernel $kernel` stands $place, and nothing there reads " *
                    "its name. For a method of a state, write it among the statements of the body of `$kernel`. " *
                    "For a helper of the statement, call it there, as in `$f(...)`"))
            end
        end
    end
end
# A method is written without either. Its results have the types that its
# equations give them for the example the method is built from, so a declared
# return type would state that a second time, and nothing would compare the
# two. Its arguments are names without types, so `where` has nothing to bind.
function _kr_plain_signature(def)
    sig = first(def.args)
    Meta.isexpr(sig,:call) && return def
    name = first(_kr_signature_call(sig).args)
    Meta.isexpr(sig,:where) && _refuse("`where` in the signature of the method $name",
        "name its arguments without types: a method is built for the example values it is given")
    _refuse("the return type `$(last(sig.args))` that the method $name declares",
        "write `$name(...) = ...` without it: a result has the type that the method's equations give it " *
        "for the example it is built from")
end
# The places on the left of an assignment, each alone: `a`, `b` and `c` of `a, (b, c)`, and `a` and `b` of `(; a, b)`,
# which the pass over the syntax writes as `a, b` later on. An entry `x[i]` and a field `z.x` stand as written. Whoever
# collects what a text assigns asks here, in the author's text and in the lowered one: a name that is missed is taken
# for one of whoever holds or calls the text, and written there.
_left_places(lhs) = Meta.isexpr(lhs,(:tuple,:parameters)) ? Any[p for t in lhs.args for p in _left_places(t)] : Any[lhs]
# The names that `x` gives a value go to `names`. `p .+= v` writes into the array that `p` has: it counts as well where a
# caller asks which names `x` changes, and not with `fills=false`, for the names that an update has to itself.
function _kernel_locals!(names, x, inside=false; fills=true)
    x isa Expr && x.head !== :generator || return
    # The variable of a loop among the statements is a name of the method, and that of a loop inside an expression is not.
    if x.head === :let || Meta.isexpr(x,:function,2) || _kr_method(x) || inside && _binds_names(x)
        for (part,own) in _named_parts(x)
            inner = Symbol[]
            _kernel_locals!(inner,part,true; fills)
            append!(names,filter!(!in(own),inner))
        end
        return
    elseif x.head === :->
        # What the function declares by a `local` is its own, and so are its arguments.
        inner, own = Symbol[], _declared_names!(collect(_syntax_names!(Set{Symbol}(),first(x.args))),last(x.args))
        _kernel_locals!(inner,last(x.args),inside; fills)
        append!(names,filter!(!in(own),inner))
        return
    end
    if x.head === :(=) || haskey(_kr_updates,x.head) && (fills || !_is_dotted_write(x))
        for place in _left_places(first(x.args))
            place isa Symbol && place !== :_ && push!(names,place)
        end
    elseif x.head === :kr_call
        append!(names,(t for t in first(x.args) if t isa Symbol))
    end
    foreach(((i,a),) -> _kernel_locals!(names,a,inside || _is_value_part(x,i); fills), enumerate(x.args))
    nothing
end
# Whether the part `i` of the statement `x` is read as a value: what is assigned, a condition, and what a call is given.
_is_value_part(x::Expr, i) = x.head in (:call,:.,:ref,:tuple,:comparison,:return,:kr_call) ||
    i == 1 && x.head in (:if,:elseif,:while) || i == 2 && (x.head in (:(=),:.=) || haskey(_kr_updates,x.head))

# The names of `arguments` into which the lowered text `x` writes itself: it assigns a field or an entry of one, or
# copies into it, also with `r .= q`. What an update that it calls writes is not among them.
function _kr_written_arguments!(names, x, arguments)
    x isa Expr && x.head ∉ (:generator,:->) || return names
    note(t) = (root = _kr_root(t); root isa Symbol && root in arguments && root ∉ names && push!(names,root))
    part(t) = t isa Expr && note(t)
    if x.head in (:(=),:.=) || haskey(_kr_updates,x.head)
        foreach(_is_dotted_write(x) ? note : part, _left_places(first(x.args)))
    elseif x.head === :kr_call
        foreach(part, first(x.args))
    elseif x.head === :call && length(x.args) == 3 && first(x.args) in _COPIES
        note(x.args[2])
    end
    foreach(a -> _kr_written_arguments!(names,a,arguments), x.args)
    names
end

# ---- An argument that is assigned and not read again -----------------------
#
# What an update is told is held in a copy where its text gives the name another
# value (`_kernel_expand`, `_kernel_expanded`), so that reaches no caller, as in
# Julia. An update that reads the name afterwards uses the copy as a value of its
# own, and one that returns it hands it back. One that does neither expected a
# write to arrive, or says nothing: it is refused where the method is built.
#
# Whether the name is read is decided by the text alone, in every build alike:
# a read counts wherever the text can come to it after the assignment, in the
# next round of a loop and in an arm that a build cuts. A read that only gives
# the name its next value is none, as in `total += xs[i]` in a loop: the sum is
# lost all the same. `x[i] = v`, `x .= v` and `copy!(x, v)` write into the array
# that the name has. That is the caller's, or a copy of it where a line gives one
# of the two names another value (`_shares_array`).
#
# What the call gives decides the rest (`_kernel_unread`, `_kernel_lost`). A
# record that is handed whole is not copied, so a method of a state that
# assigns its name, or copies onto it, writes the caller's fields. The refusals
# are for a plain value, and pass over a record, a named tuple and a random
# stream (`_kernel_told_record`).

# The names among `names` that `x` reads. The name of a keyword or of a field
# that `x` makes is no read, and neither is the variable of a generator.
function _kr_reads!(reads::Set{Symbol}, x, names)
    x isa Symbol && x in names && push!(reads,x)
    x isa Expr && x.head !== :quote || return reads
    foreach(a -> _kr_reads!(reads,a,names),x.head in (:kw,:(=)) ? x.args[2:end] : x.args)
    reads
end
# Whether `x` calls an update or draws. In a routine that stands in place of another (`layered`) a call of `next` is one
# of an update, since the routine it replaces may be. In every other text `next` is a name as any other.
_kr_calls_update(x, layered::Bool) = x isa Expr && ((x.head === :call && first(x.args) isa Symbol &&
    (_names_update(first(x.args)) || first(x.args) in _DRAW_FUNCTIONS || layered && first(x.args) === :next)) ||
    any(a -> _kr_calls_update(a,layered),x.args))
# The names that are read from `x` on, where `live` are those read after it.
# Each assignment to a name that is not among those goes to `found`, as `:name`
# or, for a write into an entry, a dotted one and a copy, `:part`, with the name, the
# statement and its line: the last one in the text comes first. `loop` holds what is read
# where the loop around `x` ends and where its next round begins.
function _kr_live!(found::Vector{Any}, x, live::Set{Symbol}, names, caller::Module, line, layered::Bool, loop=nothing)
    before(y, after, at=line) = _kr_live!(found,y,after,names,caller,at,layered,loop)
    # The same for the part `y` of the line that assigns nothing. Julia reads the arguments of a call before the call. Beside
    # another part of the line they can be read after it.
    function reading(y, after)
        reads = _kr_reads!(copy(after),y,names)
        alone = Meta.isexpr(y,:call) && !any(a -> _kr_calls_update(a,layered),y.args[2:end])
        _kr_calls_update(y,layered) && _kr_late!(found,alone ? after : reads,x,line)
        reads
    end
    # A line that writes into `y`, as `w[1] = 9.0`, or gives a field another value. An argument can stand for that field, or
    # have an entry that an equation computes from it. `after` are the names that are read after the line.
    function late_at(y, after::Set{Symbol})
        while Meta.isexpr(y,:ref)
            y = first(y.args)
        end
        (y isa Symbol || _is_dotted_name(y)) && foreach(n -> push!(found,(:late_at,n,_kr_path(y),line)),after)
    end
    x isa Expr || return _kr_reads!(copy(live),x,names)
    if x.head === :block
        at, lines = line, Any[]
        for a in x.args
            a isa LineNumberNode && (at = a)
            push!(lines,at)
        end
        for i in reverse(eachindex(x.args))
            live = before(x.args[i],live,lines[i])
        end
        return live
    elseif x.head in (:if,:elseif)
        no = length(x.args) == 3 ? before(x.args[3],live) : live
        return before(x.args[1],union(before(x.args[2],live),no))
    elseif x.head in (:&&,:||)
        return before(x.args[1],union(before(x.args[2],live),live))
    elseif x.head in (:for,:while)
        # What is read where a round begins grows until a pass over the loop adds nothing, and that pass counts.
        head, body = x.args
        again = live
        while true
            trial = Any[]
            pass(y, after) = _kr_live!(trial,y,after,names,caller,line,layered,(; leave=live,again))
            entered = union(pass(body,again),live)
            x.head === :while && (entered = pass(head,entered))
            if issubset(entered,again)
                append!(found,trial)
                return x.head === :for ? reading(Meta.isexpr(head,:(=)) ? last(head.args) : head,again) : again
            end
            again = union(again,entered)
        end
    elseif x.head === :return
        return isempty(x.args) ? Set{Symbol}() : reading(first(x.args),Set{Symbol}())
    elseif x.head in (:break,:continue) && !isnothing(loop)
        return x.head === :break ? loop.leave : loop.again
    elseif x.head === :local
        return foldr(before,x.args; init=live)
    elseif x.head === :macrocall && first(x.args) === Symbol("@__dot__")
        return before(macroexpand(caller,x),live)
    elseif x.head in (:(=),:.=) || haskey(_kr_updates,x.head)
        lhs, rhs = x.args
        assigned, entered, after, renews = Set{Symbol}(), Set{Symbol}(), copy(live), false
        for name in _left_places(lhs)
            if name isa Symbol
                name in names && push!(assigned,name)
                renews = true
                continue
            elseif Meta.isexpr(name,:ref) && first(name.args) in names
                push!(entered,first(name.args))
                foreach(i -> _kr_reads!(after,i,names),name.args[2:end])
            else
                _kr_reads!(after,name,names)       # `s.field = x` uses what the name holds
            end
            late_at(name,live)
        end
        # An argument can share what it stands for with another one, as `a` in `act!(p; a=p)`.
        renews && _kr_late!(found,setdiff(live,assigned),x,line)
        unread, lost = setdiff(assigned,after), setdiff(entered,after)
        isempty(lost) || push!(found,(:part,first(sort!(collect(lost))),x,line))
        # `x .= v` and `x .+= v` write into the array that `x` has, and give the name no other.
        isempty(unread) || push!(found,(_is_dotted_write(x) ? :part : :name,first(sort!(collect(unread))),x,line))
        setdiff!(after,assigned)
        # The value of a name that nothing reads: what it is computed from is not read for that name's own sake.
        # An update that computes it may keep what it is told, so there each read counts.
        own = (lhs isa Symbol || Meta.isexpr(lhs,:ref)) && !_kr_calls_update(rhs,layered) ? union(unread,lost) : Set{Symbol}()
        haskey(_kr_updates,x.head) && union!(after,setdiff(assigned,own))
        # `a = b = x` gives `a` what `b` holds.
        Meta.isexpr(rhs,:(=)) && _kr_reads!(after,first(rhs.args),names)
        return setdiff(before(rhs,after),own)
    elseif x.head === :call && length(x.args) == 3 && first(x.args) in _COPIES && x.args[2] in names
        name, from = x.args[2:3]
        late_at(name,live)
        after = reading(from,live)
        name in live && return after
        push!(found,(:part,name,x,line))
        return _kr_calls_update(from,layered) ? after : setdiff(after,(name,))
    end
    reading(x,live)
end
# `s`, `field` for `s.field`.
_kr_path(x) = x isa Symbol ? (x,) : (_kr_path(first(x.args))...,last(x.args).value::Symbol)
# The names `live` are read after `x`, which can give another name of their value another one: `:late` in `found`. A line that
# gives a field another value or writes into an array is there as `:late_at`, with the path of the field.
function _kr_late!(found::Vector{Any},live::Set{Symbol},@nospecialize(x),@nospecialize(line))
    for n in live
        push!(found,(:late,n,x,line))
    end
end
# What an update assigns and nothing reads: the first assignment to the name of an argument, or nothing, and for each
# argument the first write into an entry of it or copy onto it. Each is the name, the statement and its line. The third is
# `read_late` of the routine. `layered`
# says that the text is read as a routine in place of another. Such a routine is asked like an update, whatever its name:
# one of a layer owns no name that it assigns (`_kr_owns`). What the method's call gives it is not its to assign, and
# `_check_layer` refuses that (kernel_extensions.jl), so what is left for this are the arguments that its own signature
# adds with a default.
function _kr_unread(name::Symbol, arguments, body, caller::Module, line, layered::Bool=false)
    found = Any[]
    (layered || endswith(String(name),'!')) && _kr_live!(found,body,Set{Symbol}(),arguments,caller,line,layered)
    of(kind) = Any[f[2:4] for f in Iterators.reverse(found) if first(f) === kind]
    names = of(:name)
    late = unique!(Any[first(f) for f in of(:late)])
    append!(late,unique!(Any[f[1] => f[2] for f in of(:late_at) if f[1] ∉ late]))
    isempty(names) ? nothing : first(names), unique(first,of(:part)), Tuple(late)
end
# Whether this call gives the argument `name` as a record, or as a named tuple or a random stream that stands as one
# value. Such a value is written field by field, and what becomes of the write is not for the two refusals to say. It
# is never so for a name that is private to the update (`private`), as each is that a free update assigns: there the
# value is a copy, and a record that a caller holds is refused before the body is built (`_kernel_expanded`). A record
# that the call itself made is not refused there, and the name stands for it (`_free_takes_made`).
# Nor for the copy of a caller's named tuple that the update has because the line gives the name another value (`_hold_given!`).
function _kernel_told_record(s, name::Symbol, private::Bool)
    (private || get(s.source.build.frame.mine, name, false)) && return false
    given = get(s.arguments,name,nothing)
    given isa Symbol || return given isa Union{NamedTuple,Tuple,_KernelBank}
    !isnothing(_whole_type(s.source,given; spare=true))
end
function _kernel_unread(s, private::Bool, update::Symbol, name::Symbol, @nospecialize(statement), line::LineNumberNode)
    said() = "`$update` assigns `$name`, the name of one of its arguments, in `$(_statement_said(statement))`, and nothing else in it " *
        "reads `$name` after that$(_place_said(line))\nAn assignment to the name of an argument changes the update's copy of " *
        "what it was told, and not the caller's value. " * something(_replacing_ways(s,name,statement), "Return the value and let the " *
        "caller take it, as in `$name = $update(...)`; assign a field of the state's own, under another name than the " *
        "argument's; or have the update handed the state that holds the value, and write through a dot, as in `s.$name = ...`.")
    if _kernel_told_record(s,name,private)
        # A named tuple that the call itself made has no caller to whom a write would arrive. With the fields that it
        # has, the line writes it as before. Where the line gives the name other fields, or a named tuple that differs
        # in what is fixed when the method is built, the name comes to stand for a named tuple of the update's own,
        # and the refusal speaks there (`_made_anew`, `_kernel_store!`).
        ofcall = s.source.build.frame.ofcall
        haskey(ofcall,name) && (ofcall[name] = said())
        return
    end
    throw(ArgumentError(said()))
end
# The same for a write into an entry of an argument, for a dotted one into the whole of it and for a copy onto it.
function _kernel_lost(s, private::Bool, update::Symbol, name::Symbol, @nospecialize(statement), line::LineNumberNode)
    slot = get(s.arguments,name,nothing)
    slot isa Symbol && slot !== :self && !_kernel_told_record(s,name,private) || return
    # The caller's array has the write.
    name in s.source.build.frame.arrays && return
    instead = Meta.isexpr(statement,:call) ? "$(first(statement.args))(s.$name, ...)" :
        "s.$name$(_is_dotted_write(statement) ? "" : "[...]") $(statement.head) ..."
    # A value that no equation gives an example of can be a named tuple, as the result of a function of `bindings`. With
    # `hints` that say its fields the call would write them.
    unsure = !isnothing(s.source.layouts) && Meta.isexpr(statement,:call) && _nothing_says(s.source,slot)
    throw(ArgumentError("`$update` writes into `$name`, an argument " *
        (unsure ? "of which the build does not know what it holds in this call" : "that is a plain value in this call") * ", in " *
        "`$(_statement_said(statement))`, and nothing else in it reads `$name` after that$(_place_said(line))\n" *
        (unsure ? "If it is a named tuple, the write is one to its fields. $(_name_or_hint_said(slot)). Else such" : "Such") *
        " a write changes the update's copy of what it was told, and not the caller's value. " *
        something(_replacing_ways(s,name,statement), "Return the value and let the caller take it, as in `$name = $update(...)`; or have " *
        "the update handed the state that holds the value, and write through a dot, as in `$instead`.")))
end
# What to write in a routine that stands in place of another, for the words of the two refusals above, or `nothing` in
# any other. Its caller is the method's text, which its author does not write. The words say to leave the assignment out
# where nothing else goes with it: a call of an update stays, and they do not say it of a line that gives several names
# their values, nor of one whose right side is more than such a call.
function _replacing_ways(s, name::Symbol, @nospecialize(statement))
    isnothing(_kernel_next(s)) && return nothing
    copied, from = Meta.isexpr(statement,:call), last(statement.args)
    what = copied ? "the copy" : "the assignment"
    called = Meta.isexpr(from,:call) && first(from.args) isa Symbol && (first(from.args) === :next || _names_update(first(from.args)))
    # The method acts on the result of the routine replaced, as on the flag of a step that did not converge. So the call
    # of `next` alone would lose it.
    returned = called && first(from.args) === :next && !isempty(_kernel_routine(_kernel_next(s)).returns)
    out = !copied && Meta.isexpr(first(statement.args),:tuple) ? "" :
        returned ? ", or leave $what out and return what the call gives, as in `return $(_statement_said(from))`" :
        called ? ", or leave $what out and keep the call `$(_statement_said(from))`" :
        _kr_calls_update(from,true) ? "" : ", or leave $what out"
    "The method takes the result of a routine that stands in place of another, and no argument back. Read `$name` after " *
        "that line, in the call of `next` or in what the routine returns$out."
end

# Arguments with a default are a name and the assignment that gives it. The
# defaults stand in the order in which Julia computes them (`_in_order`).
function _kr_signature(args, what)
    positional, keywords, defaults = Symbol[], Symbol[], Pair{Symbol,Any}[]
    function name!(names, a)
        if Meta.isexpr(a,:kw,2) && first(a.args) isa Symbol
            push!(defaults,first(a.args) => last(a.args))
            a = first(a.args)
        end
        a isa Symbol || throw(ArgumentError("expected a named $what, got `$a`"))
        push!(names,a)
    end
    for a in args[_in_order(args)]
        Meta.isexpr(a,:parameters) ? foreach(k -> name!(keywords,k),a.args) : name!(positional,a)
    end
    positional, keywords, defaults
end
# The names that the text `x` of a default reads as names: not the field in `z.k`, not the name of a keyword in
# `f(a; k=1)` or of a field in `(; k=1)`, not what `:k` quotes, and not the variables of an anonymous function or
# of a generator in it. The name that a call calls goes to `called` and not to `names`, as `length` in `length(x)`
# and in `length.(x)`: the build asks the scope for it only to find an update or a function of `bindings`
# (`_callee_by_name`, `_kernel_called`), and any other is Julia's function of that name, whatever an argument is
# called (`_kr_expr`). So does a function of `caller` that a reduction is handed first, as `abs` in `sum(abs, x)`,
# which `_kr_expr` keeps as written.
function _kr_default_reads!(names::Set{Symbol}, called::Set{Symbol}, x, caller::Module)
    x isa Symbol && return push!(names, x)
    x isa Expr || return names
    inside(part, own) = begin
        inner, calls = Set{Symbol}(), Set{Symbol}()
        foreach(a -> _kr_default_reads!(inner, calls, a, caller), part)
        union!(names, setdiff!(inner, own))
        union!(called, setdiff!(calls, own))
    end
    if x.head === :. && length(x.args) == 2 && x.args[2] isa QuoteNode
        _kr_default_reads!(names, called, x.args[1], caller)
    elseif x.head in (:kw, :(=)) && length(x.args) == 2 && x.args[1] isa Symbol
        _kr_default_reads!(names, called, x.args[2], caller)
    elseif x.head === :-> && length(x.args) == 2
        inside(Any[x.args[2]], _syntax_names!(Set{Symbol}(), x.args[1]))
    elseif x.head === :generator
        own = Set{Symbol}()
        clauses = length(x.args) == 2 && Meta.isexpr(x.args[2], :filter) ? x.args[2].args[2:end] : x.args[2:end]
        foreach(c -> Meta.isexpr(c, :(=), 2) && _syntax_names!(own, c.args[1]), clauses)
        inside(x.args, own)
    elseif x.head === :call || (x.head === :. && length(x.args) == 2 && Meta.isexpr(x.args[2], :tuple))
        f, args... = x.args
        f isa Symbol ? push!(called, f) : _kr_default_reads!(names, called, f, caller)
        at = _reduced_function(f, args, caller)
        isnothing(at) || push!(called, args[at])
        foreach(((i,a),) -> i === at || _kr_default_reads!(names, called, a, caller), enumerate(args))
    elseif x.head ∉ (:quote, :inert)
        foreach(a -> _kr_default_reads!(names, called, a, caller), x.args)
    end
    names
end
# The arguments declared after `n` that the text `x` of its default names, in the order `arguments` in which Julia
# computes defaults: first those that it reads, then those that it only calls. As in Julia, the default sees neither
# (`_kernel_hide_later!`).
function _kr_later(arguments, n, x, caller::Module)
    names, called = Set{Symbol}(), Set{Symbol}()
    _kr_default_reads!(names, called, x, caller)
    after = arguments[findfirst(==(n), arguments)+1:end]
    Tuple(k for k in after if k in names), Tuple(k for k in after if k in called && k ∉ names)
end
# `built`, which builds a default or collects what it writes in the scope `env`, with the arguments `later` out of
# that scope meanwhile: those that the default reads and those that it only calls (`_kr_later`). A default that
# names no later argument is built as it was.
function _kr_before(later, env, built, name, n)
    read, called = later
    isempty(read) && isempty(called) && return built
    hidden = gensym(:hidden)
    Expr(:block, Expr(:(=), hidden, _kr_call(:_kernel_hide_later!, env, QuoteNode(name), QuoteNode(n), QuoteNode(read),
            QuoteNode(called))),
        Expr(:try, Expr(:block, built), false, false, Expr(:block, _kr_call(:_kernel_show_later!, env, hidden))))
end
function _kr_defaults(asking, defaults, env, line, caller, derived)
    for (n,x) in defaults
        # The default of a state's input is no equation of the state. A named tuple of names is one there, and puts
        # quantities under one name (`_kr_names_assignment`). As a default, a named tuple is refused, also one of names.
        derived && _is_record(x) && throw(ArgumentError("`$n = $(_kr_written(x))` in the signature of a state: the " *
            "default of an input cannot be a named tuple. Leave the default out and give `$n` its value where the " *
            "method is built, or declare the fields as inputs with defaults of their own"))
    end
    Expr(:tuple,Expr(:parameters,(Expr(:kw,n,_kr_update_input(n,x) ? nothing : Expr(:->,env,
        _kr_block(asking(Expr(:(=),n,x)),env,line,caller,derived))) for (n,x) in defaults)...))
end
# An update among a state's inputs, as in `walk(x; observe! = nothing)`: its
# holder gives it, and `nothing` is the only default.
function _kr_update_input(n, x)
    _names_update(n) || return false
    x === :nothing || throw(ArgumentError("the input `$n` is an update, which can only default to `nothing`, " *
        "as in `$n = nothing`: a state that is given none then calls nothing"))
    true
end

# The arguments with an assigned field, or handed on to another update.
function _written_records!(names, x, candidates)
    x isa Expr || return names
    note(a) = (while Meta.isexpr(a,:.,2); a = first(a.args); end; a isa Symbol && a in candidates && push!(names,a))
    if x.head in (:(=),:.=) || haskey(_kr_updates,x.head)
        foreach(t -> Meta.isexpr(t,:.,2) && note(t),_left_places(first(x.args)))
    elseif x.head === :kr_call
        foreach(t -> Meta.isexpr(t,:.,2) && note(t),first(x.args))
    elseif x.head === :call && length(x.args) >= 2 && (first(x.args) in values(_DRAW_METHODS) || first(x.args) in _DRAW_FUNCTIONS)
        note(x.args[2])              # a draw advances its generator
    elseif x.head === :call && first(x.args) isa Symbol && (first(x.args) in _COPIES || _names_update(first(x.args)))
        for a in x.args[2:end], v in (Meta.isexpr(a,:parameters) ? a.args : (a,))
            note(Meta.isexpr(v,:kw) ? last(v.args) : v)
        end
    end
    foreach(a -> _written_records!(names,a,candidates),x.args)
    names
end

# The names a state's equations and methods assign, besides its inputs. An
# instance of the state inside another one holds them under its own name.
# What a method without `!` assigns is that method's own and no field of the
# state (`_kr_owns`); `layered` names the routines that the text puts in place
# of another state's.
function _state_fields(equations, defs, inputs, layered=(), private=())
    function assigned!(names, x, bound=private)
        x isa Expr && x.head ∉ (:->,:generator,:quote) || return names
        # A `let` binds its names only where they are in scope. Another method can still assign a field
        # of the same name. An index of a statement loop remains a field, as in the loop's lowering.
        if x.head === :let
            for (part, own) in _named_parts(x)
                assigned!(names, part, union(bound, own))
            end
            return names
        end
        if x.head in (:(=),:.=) || haskey(_kr_updates,x.head)
            for name in _left_places(first(x.args))
                Meta.isexpr(name,:ref) && (name = first(name.args))
                name isa Symbol && name !== :_ && name ∉ bound && push!(names,name)
            end
        end
        foreach(a -> assigned!(names,a,bound),x.args)
        names
    end
    names = assigned!(Symbol[],equations)
    for d in defs
        _kr_owns(d, layered) && continue
        sig, body = d.args
        pos, kw, _ = _kr_signature(sig.args[2:end],"kernel argument")
        append!(names,setdiff(assigned!(Symbol[],body),pos,kw))
    end
    Tuple(setdiff(unique(names),inputs))
end

# The inputs of a state to hold as records: a method writes a field of theirs,
# or assigns them a named tuple, directly or through other names.
function _state_records(caller, bodies, inputs)
    names, links = Set{Symbol}(), Pair{Symbol,Symbol}[]
    # `a, (b, c) = p, (q, r)` ties `b` to `q` as `b = q` does.
    function link(t, v)
        if Meta.isexpr(t,:tuple)
            values = Meta.isexpr(v,:tuple) && !_is_record(v) ? v.args : Any[v]
            return length(t.args) == length(values) && foreach(link,t.args,values)
        end
        # `_` drops a value and is no name that two lines share.
        t isa Symbol && t !== :_ || return
        _is_copy(caller,v) && (v = last(v.args))
        _is_record(v) && push!(names,t)
        v isa Symbol && push!(links,t => v)
    end
    function visit(x)
        x isa Expr && x.head !== :generator || return
        x.head === :(=) && link(x.args...)
        foreach(visit,x.args)
    end
    foreach(visit,bodies)
    foreach(b -> _written_records!(names,b,inputs),bodies)
    while true
        count = length(names)
        for (a,b) in links
            a in names && push!(names,b)
            b in names && push!(names,a)
        end
        length(names) == count && return Tuple(n for n in inputs if n in names)
    end
end

# The names that `x` assigns, each as often as it is assigned: also the name
# whose field or entry is assigned, and every name of `(a, b)` and `(; a, b)`.
function _assignments!(counts::Dict{Symbol,Int}, x)
    x isa Expr && x.head ∉ (:->,:generator,:quote) || return counts
    targets = x.head in (:(=),:.=) || haskey(_kr_updates,x.head) ? (first(x.args),) :
        x.head === :kr_call ? first(x.args) : ()
    function name!(t)
        t isa Symbol && (counts[t] = get(counts,t,0) + 1)
        t isa Expr && foreach(name!,t.args)
    end
    foreach(name!,targets)
    foreach(a -> _assignments!(counts,a),x.args)
    counts
end

# `name = true` or `name = false` for a name of `names` that the syntax pass
# made, which is how the literal of `f(x, true)` reaches `f` (`_kernel_noted`).
# No other assignment is marked: the build takes no knowledge of a number from one
# (kernel_static.jl). A name that the author assigns is a value of the run,
# also where its value is a size or a condition that the build could decide.
function _kr_mark_known(x, names, added, env)
    x isa Expr && x.head ∉ (:->,:generator,:quote) || return x
    x.head === :for && return Expr(:for,x.args[1],_kr_mark_known(x.args[2],names,added,env))
    if x.head === :(=) && first(x.args) isa Symbol
        name, rhs = x.args
        return rhs isa Bool && name in names && name in added ? Expr(:kr_static,name,x) : x
    end
    Expr(x.head,(_kr_mark_known(a,names,added,env) for a in x.args)...)
end

# The names that lines of `x` give `nothing`.
function _kr_given_nothing!(names::Vector{Symbol}, x)
    x isa Expr && x.head ∉ (:->,:generator,:quote) || return names
    x.head === :(=) && length(x.args) == 2 && first(x.args) isa Symbol && last(x.args) in (:nothing,nothing,QuoteNode(nothing)) &&
        push!(names,first(x.args))
    foreach(a -> _kr_given_nothing!(names,a),x.args)
    names
end
function _kernel_holds_nothing!(s, names::Tuple)
    foreach(n -> s.arguments[n] = _Built(nothing), names)
end

# Whether the method `def` of a state owns the names it assigns: its name has no `!`, and it is no routine
# that the state's text puts in place of another state's (`state.routine(...) = ...`, kernel_extensions.jl).
# Such a routine stands in a method that is not its own and assigns the fields of the state it is written in,
# whatever the name of the routine it replaces.
_kr_owns(def, layered) = (name = first(first(def.args).args); !endswith(String(name),"!") && name ∉ layered)

# Either kind of state method owns its explicit locals. One without `!` owns every other name it assigns too. A read
# of such a name where no assignment of it can have run has nothing to read, also where the state has a value
# of that name, and the definition is refused. `body` is the lowered text, whose statements stand in the
# order in which they run. `arguments` have a value from the call. A name that the lowering added is none of
# the author's. The answer is the names with a read that some path may come to without an assignment, each with the
# lines of these reads: whether there is such a path the build says (`_unassigned_own`).
function _kr_check_own(name, body, arguments, added, returns, line, own, declared)
    reached, found = _OwnReached(Set{Symbol}(arguments), Set{Symbol}(arguments), false), _OwnReads(Symbol[], Pair{Symbol,String}[], Ref(line))
    _kr_own_reads!(found, reached, body)
    # A method that returns one name leaves no statement for its `return`: the name is read where the text ends.
    foreach(n -> _kr_own_reads!(found, reached, n), returns)
    for n in found.early
        if haskey(declared, n)
            text = declared[n]
            throw(ArgumentError("the method `$name` reads `$text` before it assigns it. " *
                "`local $text` hides the outer value throughout this scope, even above the declaration"))
        end
        own && n in reached.some && n ∉ added || continue
        throw(ArgumentError("the method `$name` reads `$n` before it assigns it. A method without `!` owns every name " *
            "that it assigns, for its whole body and one set for each call, also where the state has a value of that " *
            "name. Give what it assigns another name, or name the method `$(name)!` if it is to change the state's `$n`"))
    end
    open = Pair{Symbol,String}[]
    for n in unique(first.(found.open))
        (own && n in reached.some && n ∉ added) || haskey(declared, n) || continue
        places = unique!(String[last(p) for p in found.open if first(p) === n && !isempty(last(p))])
        push!(open, n => (isempty(places) ? "" : " (at $(join(places, " or ")))"))
    end
    open
end
# Explicit locals already have separate names. An ordinary assignment to a name which the state carries would leave the
# state's value as it is and go on with its own, which is what a forgotten `!` looks like, so the definition is
# refused. `carried` has the inputs of the state and the names that its equations give, each with what it is. A name
# that only methods with `!` give is not among them: two methods may use one working name, and the changelog says what
# to look for. `text` is the author's, `owned` are the names that the method owns, and `arguments` are its own already.
function _kr_check_carried(name, text, carried, owned, arguments, line)
    isempty(carried) && return
    found = _kr_carried_assignment(Ref(line), text, n -> haskey(carried,n) && n in owned && n ∉ arguments)
    isnothing(found) && return
    n, place = first(found), _kr_place(last(found))
    throw(ArgumentError("the method `$name` assigns `$n`$(isempty(place) ? "" : " (at $place)"), which is $(carried[n]). " *
        "A method without `!` owns every name that it assigns, so the state's `$n` would stay as it is. Name the method " *
        "`$(name)!` if it is to set that one. Or give the method's own value another name"))
end
# The first assignment in the author's text `x` of a name that `counts` takes, as the name => its line, or `nothing`. A
# name is assigned by `=` and by an update as `+=`, also as a part of a tuple on the left. `v .= w` and an entry or a
# field on the left write, and assign no name. The variable of a `for` is the loop's, a name that a `let` binds is the
# `let`'s, and what a closure or a generator assigns is its own.
function _kr_carried_assignment(line::Base.RefValue{LineNumberNode}, x, counts)
    x isa LineNumberNode && (line[] = x)
    x isa Expr && x.head ∉ (:->,:generator,:quote,:function) || return nothing
    x.head === :macrocall && first(x.args) === Symbol("@__dot__") && return nothing
    if x.head === :(=) || haskey(_kr_updates,x.head)
        _kr_method(x) && return nothing
        name = _kr_target_name(first(x.args),counts)
        isnothing(name) || return name => line[]
    end
    if x.head === :let
        for (part,own) in _named_parts(x)
            found = _kr_carried_assignment(line,part,n -> n ∉ own && counts(n))
            isnothing(found) || return found
        end
        return nothing
    end
    for a in (x.head === :for ? x.args[2:end] : x.args)
        found = _kr_carried_assignment(line,a,counts)
        isnothing(found) || return found
    end
    nothing
end
function _kr_target_name(t, counts)
    t isa Symbol && return counts(t) ? t : nothing
    Meta.isexpr(t,(:tuple,:parameters)) || return nothing
    for part in t.args
        name = _kr_target_name(part,counts)
        isnothing(name) || return name
    end
    nothing
end
# Where a read stands: the names that an assignment may have reached, and those that one has reached on every path.
struct _OwnReached
    some::Set{Symbol}
    every::Set{Symbol}
    within::Bool    # inside an expression, where the variable of a loop is none of the method's
end
Base.copy(r::_OwnReached, within=r.within) = _OwnReached(copy(r.some), copy(r.every), within)
# The same sets, for a part that is read as a value (`_is_value_part`).
_inside_value(r::_OwnReached) = _OwnReached(r.some, r.every, true)
_reach!(r::_OwnReached, name::Symbol) = (push!(r.some, name); push!(r.every, name); nothing)
# What the walk finds, in the order of the text: the names read where no assignment has reached them, and every name
# read where one may not have, with the line of the read.
struct _OwnReads
    early::Vector{Symbol}
    open::Vector{Pair{Symbol,String}}
    line::Base.RefValue{LineNumberNode}
end
# Walks `x`, which stands where `reached` says, and adds to `reached` what `x` assigns: after a branch the names
# of either arm, and on every path those of both; after a loop those of its body, and on every path none of them,
# since it may run no pass. Each arm starts from what stood before the branch, and a loop's body is read as its first
# pass. A read in a closure or a generator is no early one, since it can stand for a name of the closure's own. A `let`
# runs where it stands, so a read in it counts, but for the names that it binds, which are its own. So it is with a loop
# and a `try` inside an expression. A form that this does not know is read as a sequence of its parts, so it can add no
# name but by an assignment inside it.
function _kr_own_reads!(found::_OwnReads, reached::_OwnReached, x)
    if x isa Symbol
        x in reached.some || push!(found.early, x)
        line = found.line[]
        x in reached.every || push!(found.open, x => _kr_place(line))
    elseif x isa LineNumberNode
        found.line[] = x
    elseif x isa Union{Pair,_CopiedField}       # a field of `kr_record`: its name => its value
        _kr_own_reads!(found, _inside_value(reached), last(x))
    elseif x isa Union{Tuple,AbstractVector}    # the targets of `kr_call` are not read here (see there)
        foreach(a -> _kr_own_reads!(found, reached, a), x)
    elseif x isa Expr
        _kr_own_expr!(found, reached, x)
    end
    nothing
end
function _kr_own_expr!(found::_OwnReads, reached::_OwnReached, x::Expr)
    reads(a) = _kr_own_reads!(found, reached, a)
    part(i) = _kr_own_reads!(found, _is_value_part(x, i) ? _inside_value(reached) : reached, x.args[i])
    # A target: a name is assigned. Of a field or an entry the name that holds it is read.
    assigns(t) = t isa Symbol ? _reach!(reached, t) : Meta.isexpr(t, (:tuple, :parameters)) ? foreach(assigns, t.args) : reads(t)
    # An arm or a body, on its own copy of what was assigned before it.
    function apart(part)
        inner = copy(reached)
        _kr_own_reads!(found, inner, part)
        inner
    end
    # A part of a closure or a generator, which has `names` of its own.
    function inside(names, parts...)
        inner = copy(reached)
        foreach(n -> _reach!(inner, n), names)
        foreach(p -> _kr_own_reads!(_OwnReads(Symbol[], found.open, found.line), inner, p), parts)
    end
    head, args = x.head, x.args
    if head === :quote
    elseif head === :->
        inside(_syntax_names!(Set{Symbol}(), args[1]), args[2])
    elseif head === :generator
        clauses = Meta.isexpr(args[2], :filter) ? args[2].args[2:end] : args[2:end]
        ranged = filter(c -> Meta.isexpr(c, :(=), 2), clauses)
        names = Set{Symbol}()
        foreach(c -> _syntax_names!(names, c.args[1]), ranged)
        inside((), (c.args[2] for c in ranged)...)
        inside(names, args[1], (Meta.isexpr(args[2], :filter) ? args[2].args[1:1] : ())...)
    elseif _kr_method(x) || Meta.isexpr(x,:function,2)
        foreach(((part,names),) -> inside(names,part), _named_parts(x))
    elseif head === :let
        inner, own = copy(reached, true), Symbol[]
        for (part, names) in _named_parts(x)
            foreach(n -> _reach!(inner, n), names)
            _kr_own_reads!(found, inner, part)
            append!(own, names)
        end
        union!(reached.some, setdiff(inner.some, own))
        union!(reached.every, setdiff(inner.every, own))
    elseif head === :try                        # each part on its own copy, since any of them may stop half way
        arms = Set{Symbol}[]
        for (part, names) in _named_parts(x)
            inner = copy(reached)
            foreach(n -> _reach!(inner, n), names)
            _kr_own_reads!(found, inner, part)
            union!(reached.some, setdiff(inner.some, names))
            push!(arms, setdiff(inner.every, names))
        end
        length(arms) == 2 && union!(reached.every, intersect(arms...))
    elseif head === :kr_map                     # its arguments are names; the cell and its results are none
        reads(args[2])
    elseif head === :(=)
        part(2)
        assigns(args[1])
    elseif haskey(_kr_updates, head)            # `a += b` reads `a`
        reads(args[1])
        part(2)
        assigns(args[1])
    elseif head === :kr_call
        part(2)
        foreach(assigns, args[1])
    elseif head in (:if, :elseif)
        part(1)
        arms = _OwnReached[apart(arm) for arm in args[2:end]]
        foreach(arm -> union!(reached.some, arm.some), arms)
        length(arms) == 2 && union!(reached.every, intersect(arms[1].every, arms[2].every))
    elseif head === :while
        part(1)
        union!(reached.some, apart(args[2]).some)
    elseif head === :kr_while                   # the test runs before each check of the flag
        reads(args[1])
        reads(args[2])
        union!(reached.some, apart(args[3]).some)
    elseif head === :for
        inner = copy(reached)
        for h in (Meta.isexpr(args[1], :block) ? args[1].args : (args[1],))
            Meta.isexpr(h, :(=), 2) || continue
            _kr_own_reads!(found, _inside_value(inner), h.args[2])
            for name in _left_places(h.args[1])
                name isa Symbol ? _reach!(inner, name) : _kr_own_reads!(found, inner, name)
            end
        end
        _kr_own_reads!(found, inner, args[2])
        union!(reached.some, reached.within ? setdiff(inner.some, last(last(_named_parts(x)))) : inner.some)
    elseif head === :call || (head === :. && length(args) == 2 && !(args[2] isa QuoteNode))
        # The function's name is no value that the method reads; `r.f(x)` reads `r`.
        foreach(i -> i == 1 && args[1] isa Symbol || part(i), eachindex(args))
    elseif head === :.                          # `a.b` reads `a`
        reads(args[1])
    elseif head === :kw                         # `f(; a=b)` reads `b`
        reads(args[2])
    else
        foreach(part, eachindex(args))
    end
    nothing
end

# `state` has the methods and the equations of the state as they are written (`_StateTexts`), none for a free update.
function _kr_routine(def, line, caller; free=false, own=false, methods=Set{Symbol}(), pure=Set{Symbol}(), single=Set{Symbol}(),
        carried=Dict{Symbol,String}(), layered=false, fields=(), state=_StateTexts(), declared=(;))
    sig, body = def.args
    name = first(sig.args)
    # A text is read by name, so a routine of that name would turn the mark into its call.
    name === :only_saves_work && _refuse("`only_saves_work` as the name of a routine",
        "the name marks statements that only save work (`if only_saves_work(c) ... end`); give the routine another name")
    pos, kw, defaults = _kr_signature(sig.args[2:end],"kernel argument")
    reserved = collect(_syntax_names!(Set{Symbol}(),body))
    authored = body
    body, returns, added, early, texts, made, kept, wrote, values = _lower_method(caller,name,[pos;kw],body; methods,pure,fields,
        changes=!own && !free,state,declared)
    isempty(declared) || (texts = (texts..., declared...))
    unread, lost, read_late = _kr_unread(name,[pos;kw],authored,caller,line,layered)
    read_first = _kr_read_first(body,[pos;kw],returns,defaults)
    env, writes = gensym.((:scope,:writes))
    locals = Symbol[]
    _kernel_locals!(locals, body; fills=false)
    # A method with `!` keeps its explicit locals and the temporaries of the lowering private. A method
    # without `!` owns every name it assigns, as a free routine does (`_kr_owns`).
    open = (own || !isempty(declared)) ? _kr_check_own(name, body, [pos;kw], added, returns, line, own, declared) :
        Pair{Symbol,String}[]
    owned = own ? Tuple(setdiff(locals, added)) : nothing
    # A read before the assignment has its own words, so it is asked first.
    own && _kr_check_carried(name, authored, carried, owned, [pos;kw], line)
    # The names of its arguments that its text assigns: checked for methods without `!` (`_check_own_argument`)
    # and used so a literal `true` or `false` handed to a method with `!` starts as a quantity (`_kernel_expanded`).
    own_arguments = Tuple(n for n in unique(locals) if n in pos || n in kw)
    # What a text writes through a name that it holds is a write into what the name holds.
    named_again = _named_again(body,kept)
    written = own ? Tuple(_kr_written_arguments!(Symbol[],named_again,[pos;kw])) : ()
    gives = _returned_arguments(caller,name,pos,kw,authored,defaults; methods,pure,state,free,fields,
        own=something(owned,keys(declared)))
    free || own || filter!(n -> n in added || haskey(declared,n), locals)
    # A default is an assignment the update makes when its caller omits the
    # argument. It can call updates and draw, as in `uniform = rand(rng)`.
    append!(reserved,added)
    stated, defaults, held, held_names = defaults, Pair{Symbol,Any}[], Dict{Symbol,Any}(), Dict{Symbol,Any}()
    stated_texts = Dict{Symbol,Any}()
    made_in = Dict{Symbol,Any}()    # for the text of each default, as `made` for the body
    for (n,x) in stated
        # `rng = nothing`: the caller may leave the argument out, and it then has no value.
        if x === :nothing
            push!(defaults,n => nothing)
            continue
        end
        block, _, fresh, held[n], more, made_in[n], held_names[n], stated_texts[n] = _lower_method(caller,name,[pos;kw],
            Expr(:block,Expr(:(=),n,x)); methods,pure,reserved,fields,state)
        texts = (texts..., more...)
        append!(reserved,fresh)
        append!(locals,fresh)
        push!(defaults,n => block)
    end
    named = Dict{Symbol,Any}(n => _default_path(x) for (n,x) in stated if x !== :nothing && _is_dotted_name(x))
    # As in Julia, a default sees the arguments declared before it. One declared after it that its text names is what
    # the name means outside the call, where the default is built and where its writes are collected (`_kr_before`).
    later = Dict{Symbol,Any}(n => _kr_later([pos;kw],n,x,caller) for (n,x) in stated if x !== :nothing)
    assigned = Pair{Symbol,Any}[n => _named_again(block,held_names[n]) for (n,block) in defaults if !isnothing(block)]
    called, handed = Symbol[], Symbol[]
    foreach(x -> _kr_called_names!(called,handed,x),Any[named_again;last.(assigned)])
    effects = Any[_kr_effects(named_again,env,writes,caller)]
    isempty(called) && isempty(handed) ||
        pushfirst!(effects,_kr_call(:_kernel_calls!,writes,env,QuoteNode(Tuple(called)),QuoteNode(Tuple(handed))))
    for (n,block) in assigned      # an omitted argument stands for no field: `()`
        push!(effects,:($(_kr_call(:_kernel_ref,env,QuoteNode(n))) === () &&
            $(_kr_before(later[n],env,_kr_effects(block,env,writes,caller),name,n))))
    end
    if free
        for n in returns
            n in locals || n in pos || n in kw ||
                throw(ArgumentError("$name returns $n, which is not one of its local values or arguments"))
        end
    end
    unpacked = Set{Symbol}()
    foreach(x -> _written_records!(unpacked,x,free ? [pos[2:end];kw] : Symbol[]),Any[named_again;last.(assigned)])
    unpacked = Tuple(unpacked)
    # The names with one assignment. Of these a literal that the syntax pass
    # named is marked (`_kr_mark_known`); `single` decides nothing by now.
    once = Set{Symbol}(n for (n,count) in _assignments!(Dict{Symbol,Int}(),body)
        if count == 1 && n ∉ pos && n ∉ kw && (free || own || n in added || n in single))
    built = _kr_mark_known(body,once,added,env)
    # Such a name of the routine's own that is given `nothing` holds nothing else wherever the text reads it, as the name
    # that the syntax pass makes for `f(x; part=nothing)`. What the build leaves out by that is not collected either.
    nothings = Tuple(n for n in _kr_given_nothing!(Symbol[],named_again) if n in once && n in locals)
    isempty(nothings) || pushfirst!(effects,_kr_call(:_kernel_holds_nothing!,env,QuoteNode(nothings)))
    # The text is read whole before an argument that nothing reads is refused, by whoever builds a method with it.
    built = _kr_told_written(wrote,env,_kr_block(Expr(:kr_early,early,built,kept,made),env,line,caller,false))
    # The names that hold a value in the text of a default, as in the body.
    map!(((n,block),) -> n => isnothing(block) ? block : Expr(:kr_early,held[n],block,held_names[n],made_in[n]),defaults,defaults)
    # The updates whose text holds a value before a later step, for the test that counts them (`_HELD_BESIDE`).
    holds = length(early) + sum(length ∘ last,held; init=0)
    holds > 0 && push!(_HELD_BESIDE,(; mod=caller, update=name, held=holds,
        kept=length(kept) + sum(length ∘ last,held_names; init=0)))
    refuses(f,found) = _kr_call(f,env,first(found) in locals,QuoteNode(name),QuoteNode.(found)...)
    isempty(lost) || (built = Expr(:block,(refuses(:_kernel_lost,l) for l in lost)...,built))
    isnothing(unread) || (built = Expr(:block,refuses(:_kernel_unread,unread),built))
    # The defaults for a text that asks what the update returns.
    followed = isempty(values) ? Pair{Symbol,Any}[] :
        Pair{Symbol,Any}[n => _as_followed(_value_in!(_TextValues(caller,_ -> true,_choices(x)),x)) for (n,x) in stated]
    built = Expr(:block,_kr_reads_julia("`$name`",Any[authored;last.(stated)],(pos...,kw...,methods...),env,caller,fields),built)
    with_name(n,build) = haskey(named,n) ? _kr_call(:_NamedDefault,QuoteNode.(named[n])...,build) :
        any(d -> first(d) === n && isnothing(last(d)),defaults) ? _kr_call(:_NothingDefault,build) : build
    _kr_call(:_KernelRoutine,QuoteNode(name),QuoteNode(Tuple(pos)),QuoteNode(Tuple(kw)),QuoteNode(Tuple(unique(locals))),
        QuoteNode(returns),
        Expr(:->,env,built),
        Expr(:->,Expr(:tuple,env,writes),Expr(:block,effects...)),
        # An argument left out with the default `nothing` is `nothing`, which the build knows.
        Expr(:tuple,Expr(:parameters,(Expr(:kw,n,with_name(n,Expr(:->,env,
                isnothing(block) ? _kr_call(:_kernel_absent!,env,QuoteNode(n)) :
                    _kr_before(later[n],env,_kr_told_written(stated_texts[n],env,_kr_block(block,env,line,caller,false)),name,n))))
            for (n,block) in defaults)...)),QuoteNode(unpacked),QuoteNode(read_first),nothing,QuoteNode(owned),
        QuoteNode(open),QuoteNode(own_arguments),QuoteNode(written),QuoteNode(texts),
        isempty(values) ? nothing : _kr_call(:_ReturnedValues,caller,QuoteNode(values),QuoteNode(Pair{Symbol,Any}[
            n => x for (n,x) in followed]),_kr_place_then(Expr(:tuple,values...,last.(followed)...),caller)),
        _kr_gives(gives),QuoteNode(read_late))
end

# The argument that the body's first statement stores, as in `z.momentum = momentum`,
# when nothing else mentions it: no later statement, no default and no return.
# A caller then need not hold its value across the call (`_kernel_expand`). What the author wrote for a statement
# (`_Authored`) is none, and neither is the mark of a round (`_RoundLine`).
function _kr_read_first(body, arguments, returns, defaults)
    statements = filter(x -> !(x isa _BESIDE_LINES), Meta.isexpr(body,:block) ? body.args : Any[body])
    isempty(statements) && return ()
    store = first(statements)
    Meta.isexpr(store,:(=),2) || return ()
    lhs, name = store.args
    name isa Symbol && name in arguments && _kr_isfield(lhs) || return ()
    mentions(x) = x === name || (x isa Expr && any(mentions,x.args))
    name in returns || mentions(lhs) || any(mentions,statements[2:end]) || any(d -> mentions(last(d)),defaults) ?
        () : (name,)
end

"""
    @kernel name(inputs...) = begin ... end

Capture a state and its methods, a free update, or a kernel of ReactiveKernels.

- **A definition with methods is a state of this package**, also when none of
  its methods changes it. `compile_state_transition(name, :method, inputs)`
  builds one of its methods. A method is written `method(args) = ...` or
  `function method(args) ... end`, without a return type and without `where`.
  - A method named with a final `!` changes the state. A name it assigns
    is a field of the state unless it is an argument or a declared local.
  - In either kind of method, `local a = v` or `local a` gives each call a
    private `a` throughout the enclosing scope, even above the declaration.
    A loop body has its own scope. An `if` or a `begin` shares the surrounding
    scope. Every path to a read must assign `a` first. Other methods and an
    output named `a` still see the state's value.
  - What a name holds has names of its own in the method: `inner_total` is
    `total` of the state held as `inner`, and `z_position` is `position` of
    the phase point or named tuple `z`. `outputs` can ask for such a name. A
    text that assigns it as a value of its own is refused, because the two
    would be one.
  - A method without `!` returns its value and changes nothing but a stream
    that it draws from, as `rand(rng)` does. The names it assigns are its own
    for the whole body, one set for each call. Assigning the name of an input
    or equation of the state requires an explicit `local` declaration. A name that only
    methods with `!` give may be the method's own too. It cannot read one of
    its names before it assigns it. One that writes a field of the state, an
    entry of an argument or a field of a stream is refused, also where a
    routine that it calls does it, and so is one that assigns the name of an
    argument that holds a stream or another named tuple. A call of it that
    stands alone as a statement is refused where it changes nothing, and
    where the method assigns a name that the state has: the state's value of
    that name stays as it is.
- **A definition named with a final `!` and without methods is a free
  update**, which a method or `compile_state_transition` calls.
- **Any other definition is a kernel of ReactiveKernels**, as under
  `ReactiveKernels.@kernel`.

A state is no kernel object of ReactiveKernels. Write a kernel object whose
inner methods are its endpoints with `ReactiveKernels.@kernel`. Where a state
is called as a function, or given to `PureKernel`, `invoke_kernel` or
`bindings`, the error says so.

A `begin ... end` among the statements of a body is read as its statements,
as in Julia, where a block opens no scope. A method or an equation in one
stands in the body, and a method whose body ends in one has the value of the
block's last expression. A body that is filled with a quoted block of
methods, as in `@eval @kernel name(x) = \$BLOCK`, defines a state.

A method stands among the statements of the body. One under an `if`, in a
`let`, in a loop or behind a macro is not looked for, and the definition is
refused with the method and the place. A docstring before a method is
allowed, also one written with `@doc`: the method is read without it, and
its text is dropped. A body of one statement may define a function for that
statement's own use, as a helper that an arm of an `if` calls; a function
there that nothing in the statement reads is refused. A `@node(...)` that is
the last statement of a body of several statements has the same rule where
no method stands among those statements. In a state a function behind
`@node` is refused, read or not.
"""
macro kernel(given)
    def = _kr_semicolons(given)
    # While the definition is read, a refusal can ask how its author wrote a part that the rewrite changed.
    task_local_storage(_AS_WRITTEN,_kr_written!(Dict{Any,Any}(),given,def)) do
        task_local_storage(_LOCAL_SPELLING,Dict{Symbol,Any}()) do
            forms = Pair{Symbol,Any}[]
            result = _kr_kernel(given,def,__source__,__module__,forms)
            _check_kernel_forms(forms,__source__)
            result
        end
    end
end
# The text of a method with names of their own for its explicit locals and for the variables of its loops, where such a name
# means something outside of the loop: among `outside`, the names of the state, as an argument, or because the method reads
# or assigns it there. Beside it these names, each with the one that its author wrote, and the variable of every other loop.
# A method with `!` owns all of them: what it calls can count with the same name.
function _kr_scoped(text, arguments, outside, used; locals=true)
    bindings = Dict{Symbol,Symbol}()
    taken = _unbound_names!(union(outside,arguments),text)
    scoped = _local_scope(text,Dict{Symbol,Symbol}(),used,bindings,arguments,taken; locals)
    all(((n,written),) -> n === written,bindings) && return text, bindings
    merge!(task_local_storage(_LOCAL_SPELLING),bindings)
    _kr_written!(task_local_storage(_AS_WRITTEN),_kr_written(text),scoped)
    scoped, bindings
end
# The method or equation `def` with some forms written out. A refusal shows them as the author wrote them.
function _kr_forms_out(def, caller)
    out = _forms_written_out(def,caller)
    _kr_written!(task_local_storage(_AS_WRITTEN),def,out)
    out
end
function _kr_kernel(given, def, __source__, __module__, forms)
    pure() = esc(Expr(:macrocall,GlobalRef(ReactiveKernels,Symbol("@kernel")),__source__,given))
    _kr_method(def) || return pure()
    sig,body = def.args
    # The definition itself is `name(inputs) = ...`. A signature with a return
    # type or a `where` is ReactiveKernels' to take or refuse.
    Meta.isexpr(sig,:call) || return pure()
    name = first(sig.args)
    name isa Symbol || return pure()
    if endswith(String(name),"!")
        push!(forms, :method => def)
        def = _kr_forms_out(def,__module__)
        sig,body = def.args
        # An update that belongs to no state owns the names it assigns, and its loops still have variables of their own.
        given, options, _ = _kr_signature(sig.args[2:end],"kernel argument")
        body, declared = _kr_scoped(body,[given; options],Set{Symbol}(),_syntax_names!(Set{Symbol}(),def); locals=false)
        filter!(((n,written),) -> n !== written,declared)
        def = Expr(def.head,sig,body)
        _kr_calls_next(body) || return esc(Expr(:(=), name, _kr_routine(def,__source__,__module__; free=true, declared)))
        # A free routine that a builder binds in place of another calls that one as `next`
        # (kernel_extensions.jl). Whether a routine is bound so is known when a method is built, and in every
        # other place `next` is a name as any other. So a text that calls `next` is read both ways, and the
        # build takes the reading for where the routine stands (`_kernel_readings`). A refusal of one reading
        # is no refusal of the text: its words are kept for whoever asks for that reading.
        # The code of a routine holds calls of ReactiveKernels' own macro, which Julia would expand after this
        # macro has returned. They are expanded here, so that a refusal of that macro is one of its reading too.
        plain, layered = map((Set{Symbol}(), Set{Symbol}((:next,)))) do methods
            try
                macroexpand(__module__, _kr_routine(deepcopy(def),__source__,__module__; free=true, methods, declared,
                    layered=:next in methods))
            catch err
                err isa InterruptException && rethrow()
                # Julia wraps what a macro throws while it is expanded.
                err isa LoadError ? err.error : err
            end
        end
        plain isa Exception && layered isa Exception && throw(plain)
        said(x) = x isa ArgumentError ? x.msg : x isa Exception ? sprint(showerror,x) : x
        return esc(Expr(:(=), name, _kr_call(:_kernel_readings,said(plain),said(layered))))
    end
    # A method or an equation in a `begin ... end` of the body stands in the body (`_statements`), and a method
    # under a docstring is read without it (`_kr_undocumented`).
    parts = Any[_kr_undocumented(x) for x in _statements(body)]
    # `state.routine(...) = ...` replaces that routine of the method the state is
    # given to as a layer (kernel_extensions.jl).
    replaces = Pair{Symbol,Symbol}[]
    parts = Any[_kr_replacing!(replaces,x) for x in parts]
    defs = filter(_kr_method,parts)
    # A method under an `if`, in a `let`, in a loop or behind a macro is not among them.
    _kr_refuse_hidden(name,parts,!isempty(defs))
    # A kernel with methods is a state, also when none of them changes it.
    isempty(defs) && return pure()
    push!(forms, :signature => sig)
    for part in parts
        push!(forms, (_kr_method(part) ? :method : :equation) => part)
    end
    parts = Any[_kr_forms_out(x,__module__) for x in parts]
    defs = filter(_kr_method,parts)
    foreach(_kr_plain_signature,defs)
    nexts = Tuple(first(first(x.args).args) for x in defs
        if first(first(x.args).args) in first.(replaces) && _kr_calls_next(last(x.args)))
    equations = Expr(:block,filter(x -> !_kr_method(x),parts)...)
    pos, keywords, defaults = _kr_signature(sig.args[2:end],"kernel input")
    # A method without `!` owns the names it assigns and changes nothing. One that a text puts in place of another
    # state's writes what that one may (`_kr_owns`).
    layered = first.(replaces)
    # The state has its inputs and the names that an equation or a method gives a value. Leave out arguments,
    # the names a method without `!` owns and those that a `let`, a loop or a function binds for itself.
    arguments(d) = (r = _kr_signature(first(d.args).args[2:end],"kernel argument"); [r[1]; r[2]])
    function names_of_state(defs)
        names = _assigned_outside!(Set{Symbol}((pos...,keywords...)),equations)
        foreach(d -> _kr_owns(d,layered) || union!(names,setdiff!(_assigned_outside!(Set{Symbol}(),last(d.args)),arguments(d))),defs)
        names
    end
    # Separate explicit locals and the variables of loops before any method contributes names to the state. Reserve every
    # spelling in the definition, including the names used by another method and by a default.
    private = Set{Symbol}()
    declared = Dict{Symbol,Dict{Symbol,Symbol}}()
    used, outside = _syntax_names!(Set{Symbol}(),def), names_of_state(defs)
    scoped = Any[]
    for d in defs
        header, written = d.args
        own_text, bindings = _kr_scoped(written,arguments(d),outside,used)
        # A method without `!` owns the names that it assigns, those of its loops among them.
        _kr_owns(d,layered) && filter!(((n,written),) -> n !== written,bindings)
        push!(scoped,isempty(bindings) ? d : Expr(d.head,header,own_text))
        isempty(bindings) && continue
        declared[first(header.args)] = bindings
        union!(private,keys(bindings))
    end
    # `parts[2]`, an entry of a list of states, is the state that the build holds as `parts_2`.
    lists = Set{Symbol}(first(x.args) for x in equations.args if Meta.isexpr(x,:(=),2) && _makes_states(__module__,last(x.args)))
    for list in lists, n in used
        entry = match(r"^(.+)_([0-9]+)$",string(n))
        isnothing(entry) || entry[1] != string(list) || throw(ArgumentError("`$n` is the name of entry " *
            "$(entry[2]) of the list of states `$list`; give the other value another name"))
    end
    entries = Set{Symbol}()
    defs = isempty(lists) ? scoped :
        Any[Expr(d.head,first(d.args),_name_entries(last(d.args),setdiff(lists,arguments(d)),entries)) for d in scoped]
    methods, pure_methods = _pure_methods(defs,layered)
    texts = Expr(:block,equations,(Expr(:(=),n,x) for (n,x) in defaults)...)
    given = _assigned_outside!(Set{Symbol}((pos...,keywords...)),equations)
    outside = _global_in(texts)
    isnothing(outside) || throw(ArgumentError("an equation of a state cannot use " * _global_said(outside)))
    caught = _caught_name(texts,given)
    isnothing(caught) || throw(ArgumentError("an equation of a state cannot use " * _caught_said(caught,given)))
    inner = _assignment_within(texts)
    isnothing(inner) || throw(ArgumentError("an equation of a state cannot use the assignment `$(_text_said(inner))` " *
        "inside an expression; $_ASSIGN_BEFORE, as an equation of its own"))
    env = gensym(:scope)
    known = union!(Set{Symbol}((pos...,keywords...)),keys(_assignments!(Dict{Symbol,Int}(),equations)))
    foreach(x -> _check_writes(in(methods),__module__,nothing,known,x,__source__),
        Any[equations;Any[Expr(:(=),n,x) for (n,x) in defaults]])
    asking(x) = _ask_given(in(methods),__module__,Set{Symbol}(),x)
    setup = Expr(:->,env,Expr(:block,
        _kr_reads_julia("the state `$name`",Any[equations;last.(defaults)],(pos...,keywords...,methods...),env,__module__),
        _kr_block(asking(equations),env,__source__,__module__,true)))
    # The fields that one assignment of one method gives their value.
    counts = _assignments!(Dict{Symbol,Int}(),equations)
    foreach(d -> _assignments!(counts,last(d.args)),defs)
    # A state that an update makes has its name to itself: once in an update, and no value under it anywhere else.
    made = [_made_here!(Symbol[],last(d.args),__module__,methods) for d in defs]
    given_names = foldl((names,d) -> _names_given!(names,last(d.args)),defs; init=Symbol[])
    for (d,names) in zip(defs,made), n in names
        method = first(first(d.args).args)
        _names_update(method) || throw(ArgumentError("`$method` makes the state `$n`, and a method without `!` makes none. Name " *
            "it `$(method)!`"))
        allunique(names) && n ∉ known && count(==(n),given_names) == count(==(n),Iterators.flatten(made)) || throw(ArgumentError(
            "`$n` is the name of a state that an update makes, in `$method`, and another line of the text gives the name a value " *
            "too, or it is an input. Give one of the two another name"))
    end
    single = Set{Symbol}(n for (n,count) in counts if count == 1 && n ∉ pos && n ∉ keywords)
    state_names = setdiff!(names_of_state(defs),private)
    state = _state_texts(__module__,defs,layered,equations.args,defaults,state_names,known,entries)
    # In the routine that a layer puts in place of another, `next` is the routine it replaces, also where the
    # state has a method of that name. In every other method `next` is a name as any other.
    named(x) = first(first(x.args).args) in first.(replaces) ?
        (; methods=union(methods,(:next,)), pure=setdiff(pure_methods,(:next,))) : (; methods, pure=pure_methods)
    inputs = (pos...,keywords...)
    # Before the text of a method is read: what that refuses names the method, and the name would be an input's too.
    both = intersect(inputs,Any[first(first(x.args).args) for x in defs])
    isempty(both) || throw(ArgumentError("`$(first(both))` is an input of `$name` and one of its updates; " *
        "give one of the two another name"))
    # What the state carries whoever is called: such a method assigns none of these names (`_kr_check_carried`).
    carried = Dict{Symbol,String}(n => "an input of the state" for n in inputs)
    foreach(n -> carried[n] = "given by an equation of the state",_state_fields(equations,(),inputs))
    table = Expr(:tuple,Expr(:parameters,(Expr(:kw,first(first(x.args).args),
        _kr_routine(x,__source__,__module__; named(x)...,single,carried,own=_kr_owns(x,layered),
            declared=get(declared,first(first(x.args).args),(;)),
            layered=first(first(x.args).args) in layered,fields=state_names,state)) for x in defs)...))
    # A method without `!` writes no input, and a name it assigns is no input, also where it has the name of one.
    unpacked = _state_records(__module__,[last(d.args) for d in defs if !_kr_owns(d,layered)],inputs)
    fields = _state_fields(equations,defs,inputs,layered,private)
    carried = Tuple(intersect(inputs,_state_fields(equations,defs,(),layered,private)))
    esc(Expr(:(=),name,_kr_call(:_KernelState,QuoteNode(inputs),setup,table,
        _kr_defaults(asking,defaults,env,__source__,__module__,true),QuoteNode(unpacked),QuoteNode(fields),QuoteNode(carried),
        QuoteNode(name),QuoteNode(Tuple(replaces)),QuoteNode(nexts))))
end

# `(r=1, b=2)` as `(; r=1, b=2)`, which is the same named tuple in Julia. Without the `;` its parts have the form of
# assignments, and whoever collects the names that a text assigns would take `r` and `b` for two of them
# (`_kernel_locals!`, `_state_fields`, `_assignments!`). In `(a=1, b=2) -> ...` they are arguments.
function _kr_semicolons(x)
    x isa Expr && x.head !== :quote || return x
    anonymous = x.head in (:->,:function) && Meta.isexpr(first(x.args),:tuple)
    args = Any[anonymous && i == 1 ? a : _kr_semicolons(a) for (i,a) in enumerate(x.args)]
    x.head === :tuple && !isempty(args) && all(a -> Meta.isexpr(a,:(=),2),args) || return Expr(x.head,args...)
    Expr(:tuple,Expr(:parameters,(Expr(:kw,a.args...) for a in args)...))
end

# What the rewrite changed, for the words of a refusal: each part of the definition that holds a rewritten named
# tuple, as it is after the rewrite, with the same part as its author wrote it. Two parts that are the same after the
# rewrite share one entry, so a refusal of one can show the spelling of the other.
const _AS_WRITTEN = :ReactiveKernelMethods_as_written
function _kr_written!(table, given, def)
    given isa Expr && def isa Expr && given != def || return table
    table[def] = given
    rewritten = Meta.isexpr(def,:tuple) && !isempty(def.args) && Meta.isexpr(first(def.args),:parameters) &&
        !(Meta.isexpr(given,:tuple) && !isempty(given.args) && Meta.isexpr(first(given.args),:parameters))
    rewritten || length(given.args) != length(def.args) ||
        foreach((a,b) -> _kr_written!(table,a,b),given.args,def.args)
    table
end
# `x` as its author wrote it, where the definition that is being read has it. A statement that the build put together
# of two parts of the text is asked part by part, and so is what a refusal says of an arm (`_kr_said`).
# A call of the lowered text as its author wrote it, for which the syntax pass has names for the arguments that it
# computes before (`_step_statement`). The names are those of one method, and its text is read as soon as it is lowered.
struct _CallsWritten end
function _note_call_written!(call, x)
    table = get(task_local_storage(),_AS_WRITTEN,nothing)
    isnothing(table) || (get!(() -> Dict{Any,Any}(),table,_CallsWritten())[call] = x)
    nothing
end
function _call_written(call)
    table = get(task_local_storage(),_AS_WRITTEN,nothing)
    _kr_written(isnothing(table) || !haskey(table,_CallsWritten()) ? call : get(table[_CallsWritten()],call,call))
end
function _kr_written(x)
    table = get(task_local_storage(),_AS_WRITTEN,nothing)
    isnothing(table) && return x
    Meta.isexpr(x,:kr_arm) && return Expr(:kr_arm,(_kr_written(a) for a in x.args)...)
    haskey(table,x) && return table[x]
    Meta.isexpr(x,:(=),2) ? Expr(:(=),get(table,x.args[1],x.args[1]),get(table,x.args[2],x.args[2])) : x
end
_kr_quoted(x::QuoteNode) = QuoteNode(_kr_written(x.value))
# The name that `_local_scope` gave each explicit `local` and each variable of a loop of the definition that is being read
# => its name in the text. No other part of the definition has the first one, but where the two are the same.
const _LOCAL_SPELLING = :ReactiveKernelMethods_local_spelling
function _local_spelled(@nospecialize(x))
    names = get(task_local_storage(),_LOCAL_SPELLING,nothing)
    isnothing(names) || isempty(names) ? x : _said_replaced(x,names::Dict{Symbol,Any})
end
# The same for the words of a refusal, in which parts of the text stand already.
function _local_words(words::String)
    names = get(task_local_storage(),_LOCAL_SPELLING,nothing)
    isnothing(names) && return words
    for (private,name) in names::Dict{Symbol,Any}
        words = replace(words,Regex("(?<![\\w!])\\Q$private\\E(?![\\w!])") => String(name))
    end
    words
end

# `state.routine(...) = body` as `routine(...) = body`, noting `routine => state`.
function _kr_replacing!(replaces, x)
    _kr_method(x) || return x
    sig = first(x.args)
    name = first(sig.args)
    Meta.isexpr(name,:.,2) && name.args[1] isa Symbol && name.args[2] isa QuoteNode && name.args[2].value isa Symbol || return x
    push!(replaces, name.args[2].value => name.args[1])
    Expr(x.head, Expr(:call,name.args[2].value,sig.args[2:end]...), x.args[2:end]...)
end
_kr_calls_next(x) = x isa Expr && x.head !== :-> &&
    ((x.head === :call && first(x.args) === :next) || any(_kr_calls_next,x.args))
# Whether a loop body calls an update that can assign fields of the state (`!` or `next`).
_kr_calls_update(x) = x isa Expr && x.head ∉ (:->, :generator, :quote) &&
    ((x.head === :call && first(x.args) isa Symbol &&
        (first(x.args) === :next || (first(x.args) !== :! && endswith(String(first(x.args)), "!")))) ||
        any(_kr_calls_update, x.args))
