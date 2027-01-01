# The printed form of a method and of a scheduled program: the quantities with
# their equations, then the instructions as an indented tree.
#
# The text is the same in every session, and no instruction is left out. An
# instruction or a kernel of a type this file does not know is an error.

const _TEXT_WIDTH = 100

# --- names -----------------------------------------------------------------------

# The name each quantity is printed under, where that is not its name in the
# graph. The compiler names a local of an update method itself: `z0.energy` of
# `hmc!` is `#hmc!_13_z0_energy` in the graph. The text has the name the
# emitters write for it, `z0_energy` (`_local_name`). Where two quantities
# would then read alike, each keeps its name in the graph, and with
# `graph_names` every quantity does.
function _printed_names(graphs...; graph_names::Bool=false)
    names = Dict{Symbol,Symbol}()
    graph_names && return names
    quantities = unique!(reduce(vcat, map(_graph_names, graphs); init=Symbol[]))
    shared = Dict{Symbol,Int}()
    for name in quantities
        short = _local_name(name)
        shared[short] = get(shared, short, 0) + 1
    end
    for name in quantities
        short = _local_name(name)
        short !== name && shared[short] == 1 && (names[name] = short)
    end
    names
end
_printed(names::Dict{Symbol,Symbol}, name::Symbol) = get(names, name, name)
_printed(names::Dict{Symbol,Symbol}, list::Vector{Symbol}) = Symbol[get(names, n, n) for n in list]
_printed(names::Dict{Symbol,Symbol}, call::_StepCall) =
    _StepCall(_printed(names, call.outputs), call.kernel, _printed(names, call.inputs))
# The names of a scheduled program: those of the graph it runs on, which has the
# cache flags, and of the graph its method declares.
_program_names(program; graph_names::Bool=false) =
    _printed_names(_program_graph(program), _program_method_graph(program); graph_names)

_names_text(names) = length(names) == 1 ? String(only(names)) : "(" * join(names, ", ") * ")"

# `label a, b, c`, continued on further lines when it is long.
function _list_lines!(lines, pad, label, names)
    line = pad * label
    for (k, name) in enumerate(names)
        item = String(name) * (k < length(names) ? "," : "")
        if length(line) + 1 + length(item) > _TEXT_WIDTH && length(line) > length(pad) + 4
            push!(lines, line)
            line = pad * "    " * item
        else
            line *= " " * item
        end
    end
    isempty(names) && (line *= " (none)")
    push!(lines, line)
    lines
end

# --- authored expressions ------------------------------------------------------

# A copy of an authored expression for printing: no line nodes, a function, a
# type or a module by its name, a name its module exports (or Base does) by
# that name alone, and any other embedded object by its type in angle brackets.
# A closure or a generated module has a name with a counter in it, which is
# not printed.
_text_expr(x::Union{Symbol,Number,AbstractString,AbstractChar,Nothing,Missing,LineNumberNode}) = x
_text_expr(x::QuoteNode) = x.value isa Symbol ? x : _text_object(x.value)
function _text_expr(x::GlobalRef)
    name = x.name
    Base.isexported(x.mod, name) && return name
    Base.isexported(Base, name) && isdefined(Base, name) && isdefined(x.mod, name) &&
        getglobal(x.mod, name) === getglobal(Base, name) && return name
    owner = String(nameof(x.mod))
    occursin('#', owner) ? name : Expr(:., Symbol(owner), QuoteNode(name))
end
function _text_expr(ex::Expr)
    ex.head in (:quote, :inert) && return ex
    args = Any[]
    for (i, a) in enumerate(ex.args)
        if a isa LineNumberNode
            # A macro call keeps the slot of its line node.
            ex.head === :macrocall && i == 2 && push!(args, nothing)
            continue
        end
        push!(args, _text_expr(a))
    end
    ex.head === :block && length(args) == 1 && return only(args)
    Expr(ex.head, args...)
end
_text_expr(@nospecialize(x)) = _text_object(x)

Base.@nospecializeinfer function _text_object(@nospecialize(x))
    x isa Union{Number,AbstractString,AbstractChar,Nothing,Missing} && return x
    x isa Symbol && return QuoteNode(x)
    kind = x isa Function ? "function" : x isa Type ? "type" : x isa Module ? "module" : "value"
    name = if x isa Function || x isa Module || x isa DataType || x isa UnionAll
        String(nameof(x))
    elseif x isa Type
        string(x)
    else
        String(nameof(typeof(x)))
    end
    occursin('#', name) && return Symbol("<unnamed ", kind, ">")
    kind == "value" ? Symbol("<", name, ">") : Symbol(name)
end

# One line of text for an expression. Julia quotes a name that is not an
# identifier as `var"#name"`; here it is printed as it is stored.
function _expr_text(@nospecialize(ex))
    text = sprint(print, ex; context=:limit => false)
    text = join((strip(line) for line in split(text, '\n') if !isempty(strip(line))), "; ")
    replace(text, r"var\"([^\"\\]*)\"" => s"\1", "@__dot__ " => "@. ")
end

_text_symbols!(seen, @nospecialize(x)) = seen
_text_symbols!(seen, x::Symbol) = (push!(seen, x); seen)
function _text_symbols!(seen, ex::Expr)
    ex.head in (:quote, :inert) && return seen
    foreach(a -> _text_symbols!(seen, a), ex.args)
    seen
end

# An expression that binds a name of its own can shadow an argument, and then
# writing the caller's names in place of the kernel's would change its meaning.
const _BINDING_HEADS = (:(=), :->, :let, :for, :while, :generator, :comprehension, :typed_comprehension,
    :flatten, :filter, :do, :function, :local, :global, :try, :macrocall, :where)
_text_binds(@nospecialize(x)) = false
_text_binds(ex::Expr) = !(ex.head in (:quote, :inert)) && (ex.head in _BINDING_HEADS || any(_text_binds, ex.args))

# Write each argument by the name the caller passes for it. A keyword keeps its
# own name: `f(x; step_size)` becomes `f(x; step_size = h)`.
_text_rename(@nospecialize(x), names) = x
_text_rename(x::Symbol, names) = get(names, x, x)
function _text_rename(ex::Expr, names)
    ex.head in (:quote, :inert) && return ex
    if ex.head === :kw && length(ex.args) == 2
        return Expr(:kw, ex.args[1], _text_rename(ex.args[2], names))
    elseif ex.head === :parameters
        return Expr(:parameters, Any[a isa Symbol && get(names, a, a) !== a ? Expr(:kw, a, names[a]) :
            _text_rename(a, names) for a in ex.args]...)
    end
    Expr(ex.head, Any[_text_rename(a, names) for a in ex.args]...)
end

# --- kernels ---------------------------------------------------------------------

# One equation of a pure kernel, as ReactiveKernels' public inventory lists it.
struct _TextRecipe
    depth::Int
    kind::Symbol
    outputs::Vector{Symbol}
    inputs::Vector{Symbol}
    source::Any
    operation::Any
    _TextRecipe(depth::Int, kind::Symbol, outputs::Vector{Symbol}, inputs::Vector{Symbol},
            @nospecialize(source), @nospecialize(operation)) = new(depth, kind, outputs, inputs, source, operation)
end

# The equations a pure kernel runs, in the order it runs them, with each plate
# or scan followed by its body. `nothing` when ReactiveKernels cannot list them.
Base.@nospecializeinfer function _pure_recipes(@nospecialize(kernel))
    prepared = getfield(kernel, :prepared)
    applicable(ReactiveKernels.recipe_inventory, prepared) || return nothing
    recipes = _TextRecipe[]
    for entry in ReactiveKernels.recipe_inventory(prepared)
        recipe = entry.recipe
        push!(recipes, _TextRecipe(entry.depth, entry.kind, Symbol[v.name for v in recipe.outputs],
            Symbol[v.name for v in recipe.inputs], recipe.source, recipe.op))
    end
    recipes
end

_symbol_vector(@nospecialize(names)) =
    names isa Symbol ? Symbol[names] :
    names isa Tuple && all(n -> n isa Symbol, Any[names...]) ? _julia_names(names) : nothing

# An equation in the kernel's own names.
function _recipe_text(r::_TextRecipe)
    lhs = _names_text(r.outputs)
    note = r.kind === :ordinary ? "" : "  # a $(r.kind); its body is the lines below"
    source = r.source
    if source isa Union{Expr,Symbol,Number,QuoteNode}
        spelled = _text_symbols!(Set{Symbol}(), source)
        reads = all(in(spelled), r.inputs) ? "" : "  # reads " * _names_text(r.inputs)
        return string(lhs, " = ", _expr_text(_text_expr(source)), reads, note)
    end
    string(lhs, " = ", _expr_text(_text_object(r.operation)), "(", join(r.inputs, ", "), ")", note)
end

# A kernel of one equation is that equation in the caller's names, when every
# argument the equation reads is spelled in it and it binds no name of its own.
function _single_equation(lhs, recipes, formals, wants, inputs)
    length(recipes) == 1 || return nothing
    r = only(recipes)
    r.kind === :ordinary && r.outputs == wants || return nothing
    source = r.source
    source isa Union{Expr,Symbol,Number} || return nothing
    all(in(formals), r.inputs) || return nothing
    spelled = _text_symbols!(Set{Symbol}(), source)
    all(in(spelled), r.inputs) && !_text_binds(source) || return nothing
    names = Dict{Symbol,Symbol}(zip(formals, inputs))
    string(lhs, " = ", _expr_text(_text_rename(_text_expr(source), names)))
end

# A kernel in its own names: its arguments, its results, and its equations.
Base.@nospecializeinfer function _kernel_definition(@nospecialize(kernel), recipes)
    have, want = getfield(kernel, :have), getfield(kernel, :want)
    results = want isa Tuple ? "(" * join(want, ", ") * ")" : string(want)
    lines = String[string("where kernel(", join(have, ", "), ") returns ", results, ":")]
    isempty(recipes) && push!(lines, "  (no equation: each result is one of the arguments)")
    for r in recipes
        push!(lines, "  "^(r.depth + 1) * _recipe_text(r))
    end
    lines
end

Base.@nospecializeinfer function _pure_lines(lhs, @nospecialize(kernel), inputs, n_outputs)
    call = string(lhs, " = kernel(", join(inputs, ", "), ")")
    recipes = _pure_recipes(kernel)
    isnothing(recipes) &&
        return String[call * "  # a pure kernel whose equations ReactiveKernels cannot list"]
    formals, wants = _symbol_vector(getfield(kernel, :have)), _symbol_vector(getfield(kernel, :want))
    if !isnothing(formals) && !isnothing(wants) && length(formals) == length(inputs) && length(wants) == n_outputs
        equation = _single_equation(lhs, recipes, formals, wants, inputs)
        isnothing(equation) || return String[equation]
    end
    append!(String[call], _kernel_definition(kernel, recipes))
end

_slice_dimension(::_IndexedStorage{D}) where {D} = D
# The index is the one Julia uses: `origin` is the value that selects the first slice.
function _slice_text(kernel, inputs)
    read = kernel isa _ReadSlice
    name = read ? "read_slice" : "replace_slice"
    dimension, origin = _slice_dimension(kernel), kernel.origin
    length(inputs) == (read ? 2 : 3) ||
        return string(name, "(", join(inputs, ", "), "; dim = ", dimension, ", origin = ", origin, ")")
    index = origin == 1 ? String(inputs[2]) :
        origin < 1 ? string(inputs[2], " + ", 1 - origin) : string(inputs[2], " - ", origin - 1)
    read ? string(name, "(", inputs[1], "; dim = ", dimension, ", index = ", index, ")") :
        string(name, "(", inputs[1], "; dim = ", dimension, ", index = ", index, ", with = ", inputs[3],
            kernel.add ? ", add = true)" : ")")
end

# The lines of `outputs = kernel(inputs)`. The first is the statement. Any
# further ones define a kernel that does not fit on it.
Base.@nospecializeinfer function _call_lines(outputs::Vector{Symbol}, @nospecialize(kernel), inputs::Vector{Symbol})
    lhs = _names_text(outputs)
    if isnothing(kernel)
        return String[lhs * "  # no equation: nothing computes a stored quantity"]
    elseif kernel isa BlackBoxKernel
        return String[string(lhs, " = ", getfield(kernel, :name), "(", join(inputs, ", "), ")")]
    elseif kernel isa _IndexedStorage
        return String[lhs * " = " * _slice_text(kernel, inputs)]
    elseif kernel isa PureKernel
        return _pure_lines(lhs, kernel, inputs, length(outputs))
    elseif kernel isa MappedKernel
        inner, flags = getfield(kernel, :kernel), getfield(kernel, :mapped)
        sliced = Symbol[inputs[i] for i in eachindex(inputs) if i <= length(flags) && flags[i]]
        lines = String[string(lhs, " = map_last_axis(kernel, ", join(inputs, ", "), ")  # one call of kernel for each slice of ",
            _names_text(sliced), " along its last axis, the results stacked along a new last axis")]
        recipes = _pure_recipes(inner)
        return append!(lines, isnothing(recipes) ?
            String["where kernel is a pure kernel whose equations ReactiveKernels cannot list"] :
            _kernel_definition(inner, recipes))
    end
    throw(ArgumentError("the printed form does not know a kernel of type $(typeof(kernel))"))
end

function _statement_lines!(lines, pad, verb, text)
    push!(lines, string(pad, verb, " ", first(text)))
    for more in Iterators.drop(text, 1)
        push!(lines, string(pad, "    ", more))
    end
    lines
end

# A copy on one line when that line is short, else one pair on each line. Both
# forms read every source before they write a destination.
function _copy_lines!(lines, pad, verb, destinations, sources, note="")
    line = string(pad, verb, " ", _names_text(destinations), " = ", _names_text(sources))
    if length(destinations) == 1 || length(line) <= _TEXT_WIDTH
        return push!(lines, line * note)
    end
    push!(lines, string(pad, verb, " in parallel:", note))
    for (destination, source) in zip(destinations, sources)
        push!(lines, string(pad, "    ", destination, " = ", source))
    end
    lines
end

# --- quantities ------------------------------------------------------------------

# A literal as Julia writes it, and any other value by its type.
_value_text(@nospecialize(value)) = value isa Union{Number,AbstractString,AbstractChar,Symbol,Nothing} ?
    repr(value) : _expr_text(_text_object(value))

_entry_text(::Nothing) = "unresolved"
_entry_text(x::_AxisCalculation) = x.op in (:^, :*, :+, :-) ?
    string("(", _entry_text(x.left), " ", x.op, " ", _entry_text(x.right), ")") :
    string(x.op, "(", _entry_text(x.left), ", ", _entry_text(x.right), ")")
function _layout_text(@nospecialize(x))
    x isa _AxesLayout && return string(Array{typeof(x).parameters...}, "[", join(map(_entry_text, x.axes), ", "), "]")
    x isa _CholeskyLayout && return string("Cholesky(", _layout_text(x.factors), ", ", x.uplo, ")")
    x isa NamedTuple && return "(; " * join(("$n = $(_layout_text(v))" for (n,v) in pairs(x)), ", ") * ")"
    x isa Tuple && return "(" * join(map(_layout_text, x), ", ") * (length(x) == 1 ? ",)" : ")")
    isnothing(x) ? "undeclared" : string(x)
end
function _layout_lines!(lines, graph, names)
    push!(lines, "", "layouts")
    for n in _graph_names(graph)
        push!(lines, string("  ", _printed(names,n), " :: ", _layout_text(get(graph.declared, n, nothing))))
    end
end

# The stored quantities by name, then every other quantity with its equation.
function _quantity_lines!(lines, graph, names)
    quantities = _graph_names(graph)
    push!(lines, "quantities")
    _list_lines!(lines, "  ", "stored:",
        _printed(names, Symbol[n for n in quantities if isnothing(_graph_equation(graph, n))]))
    for name in quantities
        equation = _graph_equation(graph, name)
        isnothing(equation) && continue
        equation = _printed(names, equation)
        text = _call_lines(equation.outputs, equation.kernel, equation.inputs)
        push!(lines, "  " * first(text))
        for more in Iterators.drop(text, 1)
            push!(lines, "      " * more)
        end
    end
    for (field, second) in _graph_seconds(graph)
        push!(lines, string("  second producer of ", _printed(names, field), ": ", _printed(names, second)))
    end
    examples = _graph_examples(graph)
    isempty(examples) || _list_lines!(lines, "  ", "example values the method supplies:",
        String[string(_printed(names, name), " = ", _value_text(value)) for (name, value) in examples])
    lines
end

# --- scheduled programs -------------------------------------------------------------

# The mark of an `only_saves_work` on the line of its branch.
_guard_note(condition, tested::Bool=false) = !(condition isa Symbol && _is_guard(condition)) ? "" :
    tested ? "  # only_saves_work: `then` costs a call of a kernel that no target sees into, so every target tests it" :
    "  # only_saves_work: a target that does not test it runs `then` always"
function _control_header(names, @nospecialize(step), kind, tested::Bool=false)
    guard, index = _printed(names, _step_guard(step)), kind in (:repeat, :peel_repeat) ? _step_index(step) : nothing
    counted = isnothing(index) ? "" : string(", ", _printed(names, index), " = 1, 2, ...")
    kind === :if ? string("if ", guard, _guard_note(_step_guard(step), tested)) :
    kind === :while ? string("while ", guard) :
    kind === :peel_repeat && _step_first_apart(step) ?
        string("repeat ", guard, " times, the first one apart", counted) :
        string("repeat ", guard, " times", counted)
end

# The word printed for a region. The accessors keep the scheduler's names; a
# reader sees the words of pseudocode.
function _region_label(region::Symbol)
    region === :if_true ? "then" : region === :if_false ? "else" :
    region === :while_test ? "test" : region in (:while_body, :repeat, :body) ? "body" :
    region in (:first, :finish, :empty) ? String(region) :
        throw(ArgumentError("the printed form has no word for a region named $region"))
end

function _region_note(region, guard)
    region === :while_test ? string("  # runs before every test of ", guard, ", the last one too") :
    region === :first ? string("  # trip 1, when ", guard, " > 0") :
    region === :body ? string("  # trips 2 to ", guard) :
    region === :finish ? string("  # after the last trip, when ", guard, " > 0") :
    region === :empty ? string("  # when ", guard, " == 0") : ""
end

# The first line of a step: all of a step without regions, the header of one with.
Base.@nospecializeinfer function _step_label(graph, names, @nospecialize(step), layouts=false)
    kind = _step_kind(step)
    if kind === :sequence
        return string("sequence of ", length(_step_steps(step)), " steps")
    elseif kind === :compute || kind === :call
        call = _printed(names, _step_call(graph, step))
        return string(kind === :compute ? "compute " : "update ", first(_call_lines(call.outputs, call.kernel, call.inputs)))
    elseif kind === :copy
        moved = _step_copy(step)
        return string("copy ", _names_text(_printed(names, moved.destinations)), " = ",
            _names_text(_printed(names, moved.sources)))
    elseif kind === :set
        set = _step_set(step)
        return string("set ", _printed(names, set.destination), " = ", _value_text(set.value))
    elseif kind === :reserve
        reserve = _step_reserve(step)
        destination = _printed(names, reserve.destination)
        if layouts && isnothing(reserve.like)
            isnothing(reserve.layout) || return string("reserve ", destination, " :: ", _layout_text(reserve.layout))
            layout = get(graph.declared, reserve.destination, nothing)
            if layout isa Union{_AxesLayout,_CholeskyLayout,Tuple,NamedTuple}
                return string("reserve ", destination, "  # JAX uses the example shape")
            end
        end
        return isnothing(reserve.like) ?
            string("reserve ", destination, "  # the layout of its example value, and no value") :
            string("reserve ", destination, " like ", _printed(names, reserve.like), "  # the layout, and no value")
    elseif kind in (:if, :repeat, :peel_repeat, :while)
        return _control_header(names, step, kind)
    end
    throw(ArgumentError("the printed form has no rule for a step of kind $kind"))
end

Base.@nospecializeinfer function _step_lines!(lines, graph, names, @nospecialize(step), depth, layouts)
    kind = _step_kind(step)
    pad = "  "^depth
    if kind === :sequence
        foreach(s -> _step_lines!(lines, graph, names, s, depth, layouts), _step_steps(step))
    elseif kind === :compute || kind === :call
        call = _printed(names, _step_call(graph, step))
        _statement_lines!(lines, pad, kind === :compute ? "compute" : "update",
            _call_lines(call.outputs, call.kernel, call.inputs))
    elseif kind in (:if, :repeat, :peel_repeat, :while)
        tested = step isa ResolvedIf && _guards(step) && _stays_tested(graph, step)
        push!(lines, pad * _control_header(names, step, kind, tested))
        carried, merged = _step_carried(step), _step_merged(step)
        isempty(carried) || _list_lines!(lines, pad * "  ", "carried:", _printed(names, carried))
        isempty(merged) || _list_lines!(lines, pad * "  ", "merged:", _printed(names, merged))
        for (region, body) in _step_regions(step)
            head = string(pad, "  ", _region_label(region), ":")
            note = _region_note(region, _printed(names, _step_guard(step)))
            if isempty(_step_steps(body))
                push!(lines, head * " (nothing)" * note)
            else
                push!(lines, head * note)
                _step_lines!(lines, graph, names, body, depth + 2, layouts)
            end
        end
    elseif kind === :copy
        moved = _step_copy(step)
        _copy_lines!(lines, pad, "copy", _printed(names, moved.destinations), _printed(names, moved.sources))
    else
        push!(lines, pad * _step_label(graph, names, step, layouts))
    end
    lines
end

# --- size ------------------------------------------------------------------------

_count_text(n, word) = string(n, " ", word, n == 1 ? "" : "s")

# The name a call is counted under: a kernel with a name of its own under that
# name, written as a call, and any other kernel under what the call computes.
function _site_label(call::_StepCall)
    kernel = call.kernel
    kernel isa BlackBoxKernel ? string(getfield(kernel, :name), "()") : _names_text(call.outputs)
end

# The number of instructions a step holds, itself included. A branch or a loop
# is one instruction, each instruction in its regions is one, and a sequence is
# none. Every call is also counted under its kernel in `sites`, and a kernel is
# added to `order` where the program first calls it.
Base.@nospecializeinfer function _count_steps!(sites, order, graph, names, @nospecialize(step))
    kind = _step_kind(step)
    if kind === :sequence
        return sum(s -> _count_steps!(sites, order, graph, names, s), _step_steps(step); init=0)
    elseif kind === :compute || kind === :call
        label = _site_label(_printed(names, _step_call(graph, step)))
        haskey(sites, label) || push!(order, label)
        sites[label] = get(sites, label, 0) + 1
        return 1
    elseif kind in (:copy, :set, :reserve)
        return 1
    elseif kind in (:if, :repeat, :peel_repeat, :while)
        return 1 + sum(region -> _count_steps!(sites, order, graph, names, last(region)), _step_regions(step); init=0)
    end
    throw(ArgumentError("the printed form has no rule for counting a step of kind $kind"))
end

# How large a scheduled program is: the number of its instructions, and each
# kernel it calls with the number of places that call it, in the order of the
# first call of each.
function _program_size(program, names=_program_names(program))
    sites, order = Dict{String,Int}(), String[]
    instructions = _count_steps!(sites, order, _program_graph(program), names, _program_body(program))
    (; instructions, sites=Pair{String,Int}[label => sites[label] for label in order])
end

# The number of instructions of a method, counted as those of a scheduled program are.
Base.@nospecializeinfer function _method_size(@nospecialize(x))
    x isa Sequence && return sum(_method_size, x.instructions; init=0)
    x isa Union{Materialize,Assign,Transition,Publish,CopyFields,Supply,SetValue} && return 1
    x isa Repeat && return 1 + _method_size(x.body)
    x isa While && return 1 + (isnothing(x.test) ? 0 : _method_size(x.test)) + _method_size(x.body)
    x isa Choose && return 1 + _method_size(x.yes) + _method_size(x.no)
    throw(ArgumentError("a method holds an instruction of type $(typeof(x)), which the printed form does not know"))
end

function _program_lines(program; quantities=true, graph_names=false, layouts=false)
    graph = _program_graph(program)
    names = _program_names(program; graph_names)
    flags = _program_flags(program)
    counted = _program_size(program, names)
    lines = String["scheduled program: " * _count_text(counted.instructions, "instruction")]
    _list_lines!(lines, "  ", "inputs:", _printed(names, _program_inputs(program)))
    _list_lines!(lines, "  ", "outputs:", _printed(names, _program_outputs(program)))
    foreach(c -> push!(lines, "  holds at entry: " * _entry_text(c)),
        _conditions_at_entry(_program_method_graph(program), _program_inputs(program)))
    isempty(flags) || _list_lines!(lines, "  ", "cache flags:",
        String[string(_printed(names, flag), " (true while ", _printed(names, guarded), " is current)") for (flag, guarded) in flags])
    _list_lines!(lines, "  ", "call sites:", String[string(label, " ", n) for (label, n) in counted.sites])
    if quantities
        push!(lines, "")
        _quantity_lines!(lines, _program_method_graph(program), names)
    end
    layouts && _layout_lines!(lines, graph, names)
    push!(lines, "", "program")
    body = _program_body(program)
    isempty(_step_steps(body)) ? push!(lines, "  (nothing)") : _step_lines!(lines, graph, names, body, 1, layouts)
    lines
end

# --- methods -----------------------------------------------------------------------

function _method_region!(lines, names, pad, region, @nospecialize(body), depth, note="")
    head = string(pad, "  ", _region_label(region), ":")
    if body isa Sequence && isempty(body.instructions)
        push!(lines, head * " (nothing)" * note)
    else
        push!(lines, head * note)
        _method_lines!(lines, names, body, depth + 2)
    end
    lines
end

Base.@nospecializeinfer function _method_lines!(lines, names, @nospecialize(x), depth)
    pad = "  "^depth
    shown(name) = _printed(names, name)
    listed(list) = _printed(names, _julia_names(list))
    if x isa Sequence
        foreach(i -> _method_lines!(lines, names, i, depth), x.instructions)
    elseif x isa Materialize
        push!(lines, string(pad, "materialize ", shown(x.quantity), "  # compute it unless it is current"))
    elseif x isa Assign
        push!(lines, string(pad, "copy ", shown(x.destination), " = ", shown(x.source)))
    elseif x isa Transition
        _statement_lines!(lines, pad, "update", _call_lines(listed(x.outputs), x.kernel, listed(x.inputs)))
    elseif x isa Publish
        _copy_lines!(lines, pad, "copy", listed(x.destinations), listed(x.sources))
    elseif x isa CopyFields
        _copy_lines!(lines, pad, "copy fields", listed(x.destinations), listed(x.sources),
            "  # a field with an equation is copied only if it is current")
    elseif x isa Supply
        push!(lines, string(pad, "supply ", shown(x.quantity), " = ", shown(x.second), " unless ", shown(x.quantity),
            " or ", shown(x.joint), " is current"))
    elseif x isa SetValue
        push!(lines, string(pad, "set ", shown(x.destination), " = ", _value_text(x.value)))
    elseif x isa Repeat
        push!(lines, string(pad, "repeat ", shown(x.count), " times",
            isnothing(x.index) ? "" : string(", ", shown(x.index), " = 1, 2, ...")))
        _method_region!(lines, names, pad, :repeat, x.body, depth)
    elseif x isa While
        push!(lines, string(pad, "while ", shown(x.condition)))
        isnothing(x.test) ||
            _method_region!(lines, names, pad, :while_test, x.test, depth, _region_note(:while_test, shown(x.condition)))
        _method_region!(lines, names, pad, :while_body, x.body, depth)
    elseif x isa Choose
        # What a target does with a guard is decided on the scheduled program, so a method says the claim only.
        push!(lines, string(pad, "if ", shown(x.condition),
            _is_guard(x.condition) ? "  # only_saves_work: skipping `then` only saves work" : ""))
        _method_region!(lines, names, pad, :if_true, x.yes, depth)
        _method_region!(lines, names, pad, :if_false, x.no, depth)
    else
        throw(ArgumentError("a method holds an instruction of type $(typeof(x)), which the printed form does not know"))
    end
    lines
end

function _method_lines(method::MethodSpec; graph_names=false, layouts=false)
    names = _printed_names(method.graph; graph_names)
    lines = String["method: " * _count_text(_method_size(method.body), "instruction"), ""]
    _quantity_lines!(lines, method.graph, names)
    layouts && _layout_lines!(lines, method.graph, names)
    push!(lines, "", "body")
    before = length(lines)
    _method_lines!(lines, names, method.body, 1)
    length(lines) == before && push!(lines, "  (nothing)")
    lines
end

# --- public ------------------------------------------------------------------------

"""
    method_text(method::MethodSpec; graph_names=false, layouts=false) -> String
    method_text(transition::SamplerTransition; graph_names=false, layouts=false) -> String

With `layouts=true`, include the types and axis origins of the quantities.

The method as text: its quantities with their equations, then its body. The
first line gives the number of instructions of the body, counted as
[`program_text`](@ref) counts those of a scheduled program. A
stored quantity has no equation and holds the value last given to it. Every
other quantity is computed from its equation when it is read and is not current.
`update` and `copy` give quantities new values, after which every quantity that
depends on them is no longer current. `materialize x` computes `x` unless it is
current. The text is the same in every session, and nothing is left out.
Quantities are named as [`program_text`](@ref) names them.

`show(io, MIME"text/plain"(), method)` prints the same text.
"""
method_text(method::MethodSpec; graph_names::Bool=false, layouts::Bool=false) =
    join(_method_lines(method; graph_names, layouts), '\n')

"""
    program_text(program::ResolvedMethod; quantities=true, graph_names=false, layouts=false) -> String
    program_text(transition::SamplerTransition; quantities=true, graph_names=false, layouts=false) -> String

With `layouts=true`, include the types and axis origins, including cache flags.
A literal axis stays fixed. An unresolved axis has only an example size.

The scheduled program as text: what it is given and what it returns, the
quantities with their equations, then every instruction in the order it runs.

The first line gives the number of instructions. A branch or a loop counts as
one, and so does every instruction in its regions. `holds at entry` gives
what decided a branch when the method was built: a comparison of sizes, or
`isnothing` or `isa` of an input. It also gives the range of a number that the
method takes in no other, as the depth limit of NUTS. The program is right for
the inputs that satisfy it, and every way of running it refuses the others,
except that JAX asks a number only where it knows it while it traces.
`call sites` lists every kernel the program calls with the number of places
that call it, in the order of the first call of each: a kernel with a name of
its own as `name()`, and any other kernel under the quantities its call
computes. A program that computes one quantity at many places shows it there.

- `compute x = ...` evaluates the equation of `x` from its dependencies.
- `update x = ...` gives `x` a new value from a kernel. Its arguments are all read first.
- `copy (a, b) = (c, d)` copies in parallel: `c` and `d` are both read first.
  A copy too long for one line is headed `copy in parallel:` and has one
  `a = c` on each line below it.
- `set x = v` gives `x` a literal value.
- `reserve x like y` only says which layout `x` has, for code that carries it
  through a branch or loop before it has a value. It gives `x` no value.
- `if c` has the regions `then` and `else`. `while c` has `test`, which runs
  before every test of `c`, and `body`. `repeat n times` has `body`. Where what
  follows a counted loop depends on whether a trip ran, the loop also has
  `finish` (after the last trip) and `empty` (when n is 0). Where the first trip
  runs other code than the later ones, the loop is headed `the first one apart`
  and has `first` (trip 1) and `body` (trips 2 to n).
  `carried` lists what a loop writes and a later trip or the code after it
  reads. `merged` lists what some region writes and the code after it reads.

A value that no instruction recomputes is reused as it is. The text is the same
in every session, and nothing is left out. `quantities=false` leaves out the
list of equations, each of which also stands where it is computed.

A local of an update method is printed under its name in the source of that
method, with `_` for the `.` of a field: `z0.energy` of `hmc!` is
`#hmc!_13_z0_energy` in the graph, and the text has `z0_energy`, as emitted
code does. Where two quantities would then read alike, as the locals of a
method that is called twice do, each keeps its name in the graph.
`graph_names=true` prints every quantity under its name in the graph, which
is the name [`resolve_method`](@ref) takes and a [`ProgramCheckError`](@ref)
holds. A name that starts with `#` was made by the compiler.

`show(io, MIME"text/plain"(), program)` prints the same text.
"""
program_text(program::ResolvedMethod; quantities=true, graph_names::Bool=false, layouts::Bool=false) =
    join(_program_lines(program; quantities, graph_names, layouts), '\n')

method_text(transition::SamplerTransition; graph_names::Bool=false, layouts::Bool=false) =
    method_text(getfield(transition, :method); graph_names, layouts)
program_text(transition::SamplerTransition; quantities=true, graph_names::Bool=false, layouts::Bool=false) =
    program_text(getfield(transition, :program); quantities, graph_names, layouts)

Base.show(io::IO, ::MIME"text/plain", method::MethodSpec) = print(io, method_text(method))
Base.show(io::IO, ::MIME"text/plain", program::ResolvedMethod) = print(io, program_text(program))
