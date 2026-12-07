function _author_argument(arg)
    arg isa Symbol && return arg
    if Meta.isexpr(arg, :(::)) || Meta.isexpr(arg,:kw)
        return _author_argument(first(arg.args))
    end
    throw(ArgumentError("@sampler requires named arguments, got $arg"))
end

# A callback supplied in the function signature stays outside the numeric
# state, on both targets. Constructor keyword defaults and type parameters
# remain ordinary Julia and are evaluated in the caller's scope.
function _capture_callbacks(x, arguments, callbacks)
    x isa Expr || return x
    if x.head === :call && first(x.args) in arguments
        name = first(x.args)
        push!(callbacks,name)
        binding = Expr(:$, _src_call(:_sampler_binding,QuoteNode(name),name))
        return Expr(:call,binding,(_capture_callbacks(a,arguments,callbacks) for a in x.args[2:end])...)
    end
    x.head in (:$,:quote) && return x
    Expr(x.head,(_capture_callbacks(a,arguments,callbacks) for a in x.args)...)
end

"""
    @sampler function step(position, momentum, step_size)
        position = position .+ step_size .* momentum
        return position, momentum
    end

Define a constructor for a single transition in mathematical Julia. Its
arguments supply example physical inputs. A function argument called in the
body supplies a numerical binding. The final `return` selects named outputs.
`@derived` registers an equation whose cache follows the operands through
assignments and control flow. Use an optional named tuple before `function`
for shape examples of opaque results, e.g. `(gradient=position,)`.
Construction and emission never evaluate the model.
"""
macro sampler(args...)
    length(args) in (1,2) || throw(ArgumentError("use @sampler [result_examples] function ... end"))
    def = last(args)
    is_short_fn = Meta.isexpr(def, :(=), 2) && begin
        c = first(def.args)
        while Meta.isexpr(c, :where) || Meta.isexpr(c, :(::))
            c = first(c.args)
        end
        Meta.isexpr(c, :call)
    end
    (Meta.isexpr(def,:function,2) || is_short_fn) || throw(ArgumentError("@sampler expects a function definition"))
    signature, raw_body = def.args
    body = Meta.isexpr(raw_body, :block) ? raw_body : Expr(:block, raw_body)
    call = signature
    while Meta.isexpr(call,:where) || Meta.isexpr(call,:(::))
        call = first(call.args)
    end
    Meta.isexpr(call,:call) || throw(ArgumentError("invalid @sampler signature"))
    parameters = call.args[2:end]
    arguments = Symbol[_author_argument(arg) for arg in parameters if !Meta.isexpr(arg,:parameters)]
    for arg in parameters
        Meta.isexpr(arg,:parameters) && append!(arguments,_author_argument.(arg.args))
    end
    statements = [s for s in body.args if !(s isa LineNumberNode)]
    isempty(statements) && throw(ArgumentError("end the sampler with return and its named outputs"))
    ret = pop!(statements)
    Meta.isexpr(ret,:return,1) || throw(ArgumentError("end the sampler with return and its named outputs"))
    result = only(ret.args)
    names = result isa Symbol ? (result,) : Meta.isexpr(result,:tuple) ? Tuple(result.args) : ()
    !isempty(names) && all(n->n isa Symbol,names) && allunique(names) ||
        throw(ArgumentError("return one or more distinct named outputs"))
    callbacks = Set{Symbol}()
    captured = _capture_callbacks(Expr(:block,statements...),arguments,callbacks)
    inputs = Tuple(n for n in arguments if n ∉ callbacks)
    entries, ctx, instructions = gensym.((:entries,:source,:instructions))
    hints = length(args)==2 ? first(args) : :(NamedTuple())
    ctor = quote
        $entries = NamedTuple{$(QuoteNode(inputs))}($(Expr(:tuple,inputs...)))
        $ctx = $(_src_ref(:MethodSource))(; inputs=$entries, hints=$hints)
        $instructions = $(_src_steps(ctx,captured,__source__,__module__))
        $(_src_ref(:_sampler_transition))(
            $(_src_ref(:MethodSpec))($(_src_ref(:method_graph))($ctx), $instructions),
            $(_src_ref(:method_prototypes))($ctx), $(QuoteNode(inputs)), $(QuoteNode(names)))
    end
    esc(Expr(:function,signature,ctor))
end
