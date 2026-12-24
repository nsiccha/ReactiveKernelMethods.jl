# A bank: a fixed number of values of one shape, addressed by an index that
# the update computes.
#
#     pending = Vector{typeof(b)}(undef, max_depth)    # one entry per level
#     pending[level + 1] = b
#     a = pending[level + 1]
#
# The index is an expression for one entry, counted from one.
# `b` can be a number, an array or a named tuple of those. Every field of the
# entries is one array with the entry index as its first axis, so an entry of
# vectors is a row of a matrix. The number of entries is fixed when the method
# is built: it is the value of `max_depth` in the example inputs. It can also
# be an integer, or a power of an entry value, as in `2^max_depth`.
struct _KernelBank
    slots::Any      # the array of each field, in the shape of an entry
    like::Any       # the fields of the entry it was declared with
    capacity::Any   # the number of entries: a quantity, an integer or a `_BankPower`
end
# `base^exponent` entries, for an entry value `exponent`.
struct _BankPower
    base::Int
    exponent::Symbol
end
# An entry in an expression, `2 .* rows[i]`: the bank has no array of its own.
_kernel_slots(::_KernelBank) = _kernel_nested_entry("an entry of a bank")

_kernel_is_bank(s, name::Symbol) = _kernel_ref(s, name) isa _KernelBank

function _bind_name!(s, name::Symbol, @nospecialize(value))
    (haskey(s.arguments, name) ? s.arguments : s.records)[name] = value
end

# The storage for entries like `like`. `capacity` is a quantity or an integer.
Base.@nospecializeinfer function _kernel_bank!(s, name::Symbol, @nospecialize(like), capacity)
    ctx = s.source
    stem = _kernel_ref(s, name)
    if stem isa _KernelBank
        # A method that is called at two places declares its bank at both.
        stem.like == like || throw(ArgumentError("the bank $name is declared twice, with different entries"))
        stem.capacity == capacity || throw(ArgumentError(
            "the bank $name is declared twice, with $(stem.capacity) and with $capacity entries"))
        return stem
    end
    stem isa Symbol && stem !== :self ||
        throw(ArgumentError("$name already names a record, so it cannot also be a bank"))
    function declare(field::Symbol, slot::Symbol)
        # A field that the build knows, as one that stands for a name of `constants`: its number is stored.
        known = _known_origin(ctx, field)
        field = _known_quantity(s, field)
        isnothing(known) || (_declared(ctx, field) && isnothing(_known_name(ctx, field))) || throw(ArgumentError(
            "an entry of the bank $name holds numbers and arrays; $(_local_name(field)) is $(repr(_known_value(ctx, known))), " *
            "fixed when the method is built, so store a named tuple of the values to keep, such as `(; z.position, z.momentum)`"))
        _declared(ctx, field) && _is_root(ctx, field) || throw(ArgumentError(
            "an entry of the bank $name must hold values; $field is computed from other fields, " *
            "so store a named tuple of the values to keep, such as `(; z.position, z.momentum)`"))
        slot = _source_slot(ctx, _free_slot(ctx, slot))
        if isnothing(ctx.layouts)
            T = get(ctx.types, field, Any)
            T isa Type && isconcretetype(T) && (ctx.types[slot] = T <: AbstractArray ? Array{eltype(T),ndims(T) + 1} : Vector{T})
        else
            sized = capacity isa Symbol ? (field, capacity) : capacity isa _BankPower ? (field, capacity.exponent) : (field,)
            _layout_rule!(ctx, (slot,), sized) do args
                n = capacity isa Symbol ? args[2] : capacity isa _BankPower ? capacity.base^args[2] : capacity
                n isa Integer || throw(ArgumentError("the number of entries of the bank $name must be an integer"))
                x, n = args[1], max(Int(n), 1)
                x isa AbstractArray && return zeros(eltype(typeof(x)), n, size(x)...)
                x isa Number && isbits(x) || throw(ArgumentError(
                    "an entry of the bank $name must hold numbers and arrays; $field is a $(typeof(x))"))
                zeros(typeof(x), n)
            end
        end
        isnothing(known) || (ctx.build.kept[slot] = known)
        slot
    end
    function slots(@nospecialize(x), path::Symbol)
        x isa Symbol && return declare(x, path)
        # A value fixed when the method is built is the same in every entry (`_kernel_bank_transfers!`).
        x isa _Built && return x
        for i in 1:nfields(x)
            getfield(x, i) isa _KernelWhole && throw(ArgumentError(
                "the bank $name is declared like a state that was given its holder whole, in `$(fieldname(typeof(x), i))`, " *
                "and an entry of a bank holds numbers and arrays; declare it like a named tuple of the values to keep, such " *
                "as `(; z.position, z.momentum)`"))
        end
        values = Tuple(Any[slots(getfield(x, i), Symbol(path, :_, x isa NamedTuple ? fieldname(typeof(x), i) : i))
            for i in 1:nfields(x)])
        x isa NamedTuple ? NamedTuple{fieldnames(typeof(x))}(values) : values
    end
    _bind_name!(s, name, _KernelBank(slots(like, stem), like, capacity))
end

# `name = Vector{typeof(like)}(undef, capacity)`.
Base.@nospecializeinfer function _kernel_bank_declare!(s, name::Symbol, @nospecialize(like), capacity)
    capacity isa Union{Symbol,Integer,_BankPower} || throw(ArgumentError(
        "the number of entries of the bank $name must be a name, an integer or a power of a name such as `2^n`"))
    _kernel_bank!(s, name, like, capacity)
    Sequence()
end

Base.@nospecializeinfer function _kernel_bank_transfers!(@nospecialize(f), out, name, @nospecialize(bank), @nospecialize(value))
    if bank isa Symbol && value isa Symbol
        step = f(bank, value)
        isnothing(step) || push!(out, step)
    elseif bank isa _Built && bank === value
        # The value fixed when the method is built that every entry has.
    elseif bank isa Union{Symbol,_Built,_KernelWhole} || value isa Union{Symbol,_Built,_KernelWhole} || nfields(bank) != nfields(value) ||
            (bank isa NamedTuple) != (value isa NamedTuple) ||
            (bank isa NamedTuple && fieldnames(typeof(bank)) != fieldnames(typeof(value)))
        throw(ArgumentError("every entry of the bank $name must have the fields it was declared with"))
    else
        for i in 1:nfields(bank)
            _kernel_bank_transfers!(f, out, name, getfield(bank, i), getfield(value, i))
        end
    end
    out
end

function _kernel_bank_of(s, name::Symbol)
    bank = _kernel_ref(s, name)
    bank isa _KernelBank || throw(ArgumentError(
        "$name is not a bank here; declare it first, as in `$name = Vector{typeof(x)}(undef, n)`"))
    bank
end

# `target = name[level]`, or `name[level + 1]` with `origin = 0`.
Base.@nospecializeinfer function _kernel_bank_load!(s, target::Symbol, name::Symbol, level::Symbol, origin::Int)
    ctx = s.source
    bank = _kernel_bank_of(s, name)
    dest = _kernel_ref(s, target)
    if dest isa Symbol && _holds_record(bank.like)
        dest === :self && throw(ArgumentError("cannot assign an entry of $name to the state"))
        dest in ctx.entries && throw(ArgumentError("cannot assign an entry of $name to the input $dest"))
        dest = _bind_name!(s, target, _clone_record!(s, dest, bank.like))
    end
    # An entry is copied into a record as `copy!` copies one, so its fields are asked what the build knows of them.
    asked = length(ctx.build.returned)
    _kernel_copy_asked(s, dest, bank.slots)
    steps = _kernel_bank_transfers!(MethodInstruction[], name, bank.slots, dest) do from, to
        isnothing(_kernel_copied(s, to, from)) && return nothing
        _declared(ctx, to) && !_is_root(ctx, to) && throw(ArgumentError(
            "cannot assign an entry of $name to $target: its field $to is computed from other fields"))
        _source_recipe(ctx, false, _source_slot(ctx, to), _ReadSlice{1}(origin), (from, level))
    end
    _kernel_returned(ctx, asked, Sequence(steps...))
end

# `name[level] = value`.
Base.@nospecializeinfer function _kernel_bank_store!(s, name::Symbol, level::Symbol, origin::Int, @nospecialize(value))
    ctx = s.source
    bank = _kernel_bank_of(s, name)
    Sequence(_kernel_bank_transfers!(MethodInstruction[], name, bank.slots, value) do to, from
        from = _kernel_copied(s, to, from)::Symbol
        _source_recipe(ctx, false, to, _ReplaceSlice{1}(origin), (to, level, from))
    end...)
end

# ---- The three statements, where `_kr_block` meets them ------------------

function _kr_bank_declaration(x)
    Meta.isexpr(x, :call, 3) && x.args[2] === :undef || return nothing
    T = x.args[1]
    Meta.isexpr(T, :curly, 2) && T.args[1] === :Vector || return nothing
    like = T.args[2]
    Meta.isexpr(like, :call, 2) && like.args[1] === :typeof && _is_dotted_name(like.args[2]) || return nothing
    like.args[2], x.args[3]
end

# `bank[i]` or `bank[i + 1]`: the bank, the index and where it counts from. Any
# other index has no quantity yet, and `nothing` stands for where it counts from.
function _kr_bank_entry(x)
    Meta.isexpr(x, :ref, 2) && x.args[1] isa Symbol || return nothing
    i = x.args[2]
    i isa Symbol && !_kr_is_open_index(i) && return x.args[1], i, 1
    Meta.isexpr(i, :call, 3) && i.args[1] === :+ && i.args[2] isa Symbol && i.args[3] === 1 &&
        !_kr_is_open_index(i) || return x.args[1], i, nothing
    x.args[1], i.args[2], 0
end
# Does the index need the length of what it indexes, as `end` and `:` do?
# (`rows[order[end]]` asks for the length of `order`.)
_kr_is_open_index(i) = i in (:end, :begin, :(:)) ||
    i isa Expr && (i.head === :ref ? _kr_is_open_index(i.args[1]) : any(_kr_is_open_index, i.args))
_kernel_open_index(bank::Symbol, @nospecialize(index)) = throw(ArgumentError(
    "$bank[$index]: a bank has no `end`, `begin` or `:`; index it with an expression for one entry, " *
    "such as `$bank[i]`, `$bank[i + 1]` or `$bank[n - i]`"))

# `f(scope, level, origin)` for an index: an index that is no quantity yet is
# computed first and named, as in `rows[n - i] = v`.
function _kr_bank_level(f, bank, index, origin, env, assign)
    isnothing(origin) || return f(env, index, origin)
    _kr_is_open_index(index) && return _kr_call(:_kernel_open_index, QuoteNode(bank), QuoteNode(index))
    scope, level = gensym(:entry), gensym(:index)
    _kr_call(:_kernel_temps, Expr(:->, scope, _kr_call(:Sequence, assign(level, index, scope), f(scope, level, 1))),
        env, QuoteNode((level,)), QuoteNode((nothing,)))
end

# `plain` builds the assignment as it is without a bank, and `assign(name,
# value, scope)` the assignment of an expression to a temporary.
function _kr_bank_assignment(lhs, rhs, env, plain, assign)
    declared = lhs isa Symbol ? _kr_bank_declaration(rhs) : nothing
    if !isnothing(declared)
        like, n = declared
        power = Meta.isexpr(n, :call, 3) && n.args[1] === :^ && n.args[2] isa Integer && _is_dotted_name(n.args[3])
        capacity = n isa Integer ? n : power ? _kr_call(:_BankPower, n.args[2], _kr_call(:_kernel_slots, _kr_member(n.args[3], env))) :
            _kr_call(:_kernel_slots, _kr_member(n, env))
        return _kr_call(:_kernel_bank_declare!, env, QuoteNode(lhs), _kr_member(like, env), capacity)
    end
    entry = _kr_bank_entry(lhs)
    if !isnothing(entry)
        bank, index, origin = entry
        stored = _kr_bank_level(bank, index, origin, env, assign) do outer, level, origin
            store(scope, value) = _kr_call(:_kernel_bank_store!, scope, QuoteNode(bank),
                _kr_call(:_kernel_slots, _kr_member(level, scope)), origin, _kr_member(value, scope))
            # An entry takes its value from a quantity. Name a value that is not one
            # yet, as in `rows[i] = i .* v`.
            _is_dotted_name(rhs) && return store(outer, rhs)
            scope, value = gensym(:entry), gensym(:value)
            _kr_call(:_kernel_temps, Expr(:->, scope, _kr_call(:Sequence, assign(value, rhs, scope), store(scope, value))),
                outer, QuoteNode((value,)), QuoteNode((nothing,)))
        end
        return :($(_kr_call(:_kernel_is_bank, env, QuoteNode(bank))) ? $stored : $(plain()))
    end
    entry = lhs isa Symbol ? _kr_bank_entry(rhs) : nothing
    if !isnothing(entry)
        bank, index, origin = entry
        load = _kr_bank_level(bank, index, origin, env, assign) do scope, level, origin
            _kr_call(:_kernel_bank_load!, scope, QuoteNode(lhs), QuoteNode(bank),
                _kr_call(:_kernel_slots, _kr_member(level, scope)), origin)
        end
        return :($(_kr_call(:_kernel_is_bank, env, QuoteNode(bank))) ? $load : $(plain()))
    end
    plain()
end

# A write of an entry writes the bank's arrays.
_kernel_write!(writes, bank::_KernelBank) = _kernel_write!(writes, bank.slots)

# The arrays of the banks that a scope declared, by the banks' names. The
# declaration allocates nothing: these arrays are values of the method like
# any other, and a caller gives them at entry.
function _kernel_storage(s, rename=identity)
    slots = Symbol[]
    add!(x::Symbol) = push!(slots, rename(x))
    add!(::_Built) = nothing
    add!(@nospecialize(x)) = foreach(add!, x)
    for name in sort!(Symbol[n for (n, x) in s.records if x isa _KernelBank])
        add!(s.records[name].slots)
    end
    slots
end
# The entry of a compiled transition: its inputs, then the storage it declares.
_entry_with_storage(inputs, storage) = (inputs..., (n for n in storage if n ∉ inputs)...)

# `bank[i].field` is entry i of that field's array (`_kr_bank`).
_kernel_field(s, bank::_KernelBank, field::Symbol) = _kernel_field(s, bank.slots, field)
