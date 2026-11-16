# Internal construction-only endpoint over canonical native storage.
# Copies isolate owned fields and preserve the fixed shared authorities.
struct NativePoint{Key,P,O,S}
    pf::P
    owned::O
    shared::S
end
function NativePoint(ep)
    Key=RKM.kernel_plan_key(RKM.kernel_prepared_plan(ep.pf))
    NativePoint{Key,typeof(ep.pf),typeof(ep.owned),typeof(ep.shared)}(ep.pf,ep.owned,ep.shared)
end
@generated function point_read(p::NativePoint{Key},::Val{Name}) where {Key,Name}
    matches=filter(slot->last(slot[1])===Name,Key[2])
    isempty(matches) && return :(throw(ArgumentError("unknown endpoint property")))
    _,_,role,slot=first(matches)
    object=role===:owned ? :owned : :shared
    :(RKM._canon_slot(getfield(p,$(QuoteNode(object))),Val($slot)))
end
Base.getproperty(p::NativePoint,name::Symbol)=point_read(p,Val(name))
function Base.deepcopy_internal(p::NativePoint,dict::IdDict)
    NativePoint((pf=getfield(p,:pf),
        owned=Base.deepcopy_internal(getfield(p,:owned),dict),shared=getfield(p,:shared)))
end
RKM._recipe_dom_raw_deepcopy(::Type{<:NativePoint})=true
RKM._recipe_dom_deepcopy(::Type{<:NativePoint})=true
RKM._sm_structural_copy(p::NativePoint)=deepcopy(p)

function fast_native_factory(skeleton,args...;kwargs...)
    signature=getfield(getfield(skeleton,:spec_snapshot),:call_signature)
    P,K=typeof(signature).parameters[1:2]
    values=RKM._kernel_signature_invoke(RKM._KernelSignatureCallable(tuple,signature),
        args,NamedTuple(kwargs))
    sources=NamedTuple{(P...,K...)}(values)
    calls=Dict{Symbol,Vector{Any}}()
    for ir in RKM.method_irs(skeleton), statement in ir.body
        RKM._kmir_walk_calls_and_assigns(statement) do node
            if node isa RKM._FieldCall
                length(node.path)==1 || error("native slots: nested callable field")
                push!(get!(calls,only(node.path),Any[]),node)
            end
        end
    end
    descriptors=Pair{Symbol,Any}[];effects=Pair{Symbol,Any}[]
    for name in sort!(collect(keys(calls)))
        source=getproperty(sources,name)
        if source === nothing
            push!(descriptors,name=>nothing)
        else
            callable=nothing
            # Validate each call separately: a keyword at one site cannot
            # supply a required argument missing at another site.
            for call in calls[name]
                names=Tuple(first.(call.kw))
                RKM._KMIR_KWSPLAT in names && error("native slots: callable keyword splat")
                length(unique(names))==length(names) || error("native slots: duplicate callable keyword")
                callable=RKM._prepare_callable(name,source;runtime_keywords=names)
                bound=RKM.prepared_callable_kwargs(callable)
                if bound !== nothing
                    isempty(intersect(keys(bound),names)) ||
                        error("native slots: a transition control cannot be both bound and runtime")
                end
            end
            push!(descriptors,name=>RKM.prepared_callable_registration(callable))
            controls=RKM.prepared_callable_kwargs(callable)
            push!(effects,name=>(source=RKM.prepared_callable_source(callable),
                                controls=controls===nothing ? NamedTuple() : controls))
        end
    end
    bindings=RKM.stateful_compiler_bindings(;descriptors...)
    pf=RKM._prepare_stateful(skeleton;field_regs=Dict(descriptors))
    owned,shared=RKM._construct_bound_stateful(skeleton,pf,bindings,args...;kwargs...)
    children=Pair{Symbol,Any}[]
    for slot in RKM.kernel_plan_slots(RKM.kernel_prepared_plan(pf))
        role,i=RKM.kernel_plan_field(RKM.kernel_prepared_plan(pf),slot.canon)
        object=role===:owned ? owned : shared
        value=RKM._canon_slot(object,Val(i))
        if value isa NativePoint
            push!(children,last(slot.path)=>(pf=getfield(value,:pf),
                owned=getfield(value,:owned),shared=getfield(value,:shared)))
        end
    end
    (; kernel=(skeleton=skeleton,prepared=pf,bindings),state=(;owned,shared),
       endpoints=NamedTuple(children),effects=NamedTuple(effects))
end
