module TestBuilderSpecializations

# `compile_state_transition` and `prepare_julia` build a driver from as many
# kernel types as its method has kernels. Julia compiled their code once per
# type, which took a fresh process a hundred times as long as the build itself
# (snag prepare-julia-re-708d9545). One compiled copy now serves every kernel,
# so the package image holds it.
using Test, ReactiveKernelMethods, LinearAlgebra
using ReactiveKernelMethods: @kernel
import ReactiveKernels
import ReactiveKernelMethods as R

const KernelTypes = Union{R.PureKernel,ReactiveKernels.KernelSpec,ReactiveKernels.PreparedKernel,
    ReactiveKernels.NonAllocatingKernel}

# Whether a signature holds the type of one particular kernel. `PureKernel`
# itself, which an unspecialized signature names, is not one.
function kernel_types!(found, T::DataType)
    isconcretetype(T) && T <: KernelTypes ? push!(found, T) : foreach(P -> kernel_types!(found, P), T.parameters)
    found
end
kernel_types!(found, T::UnionAll) = kernel_types!(found, Base.unwrap_unionall(T))
kernel_types!(found, T::Union) = kernel_types!(kernel_types!(found, T.a), T.b)
kernel_types!(found, T::Core.TypeofVararg) = isdefined(T, :T) ? kernel_types!(found, T.T) : found
kernel_types!(found, _) = found
kernel_types(T) = kernel_types!(Set{Any}(), T)
names_kernel(T) = !isempty(kernel_types(T))

# The constructors that a build hands a kernel.
const KERNEL_HOLDERS = (R.Quantity, R.ResolvedCall, R.Transition)

# The signature of each method instance of the package's functions and closures, of the
# constructors that a build hands a kernel, and of the package's methods that sort the
# keywords of a call. A constructor is no function, and a method that sorts keywords is a
# method of `Core.kwcall`: up to 0.1.95 neither was read here, so the constructor of
# `Quantity`, which was compiled for each kernel before 0.1.95, passed the set below.
function builder_signatures()
    found = Set{Any}()
    others = Method[]
    foreach(T -> append!(others, methods(T)), KERNEL_HOLDERS)
    append!(others, methods(Core.kwcall))
    for method in others
        method.module === R || continue
        for instance in Base.specializations(method)
            isnothing(instance) || push!(found, instance.specTypes)
        end
    end
    for name in names(R; all=true)
        isdefined(R, name) || continue
        f = getglobal(R, name)
        F = f isa Function ? typeof(f) : f isa Type && f <: Function ? Base.unwrap_unionall(f) : continue
        for m in something(Base._methods_by_ftype(Tuple{F,Vararg{Any}}, -1, Base.get_world_counter()), ())
            method = m.method
            method.module === R || continue
            for instance in Base.specializations(method)
                isnothing(instance) || push!(found, instance.specTypes)
            end
        end
    end
    found
end

@kernel state(x, M, slot, n) = begin
    scaled = 2 .* M
    energy = dot(x, x) / 2
    product = M * x
end
@kernel step!(s, size; limit) = begin
    a = s.x .* size .+ s.product
    b = exp.(a) .- s.x
    c = sum(b) + s.energy
    if c > limit
        s.x = a .* c
        s.M = s.scaled .* size
    else
        s.x = b .- a ./ (1.0 + s.n)
    end
    s.M[:, s.slot] = s.x
    while s.n < 3
        s.n = s.n + 1
        s.x = s.x .+ s.n .* s.product
    end
    return c
end

@testset "the builder has one compiled copy for every kernel" begin
    before = builder_signatures()
    sampler = compile_state_transition(state, step!,
        (; x=[1.0, 2.0], M=[1.0 0.5; 0.5 2.0], slot=1, n=1, size=0.1, limit=10.0); outputs=(:x, :M, :n, :c))
    prepared = prepare_julia(sampler)
    @test prepared isa R._PreparedSampler
    # The method has many kernels, each of its own type.
    kernels = unique(typeof(q.kernel) for q in sampler.program.graph.quantities if q.kernel isa R.PureKernel)
    @test length(kernels) >= 5
    @test names_kernel(Tuple{typeof(R._julia_call!),first(kernels)})
    @test any(s -> s <: Tuple{typeof(R._julia_call!),Vararg{Any}}, builder_signatures())
    # The build made a `Quantity` for each equation and sorted the keywords of a call, and the
    # probe reads both: a constructor or a sorter compiled for each kernel is in `added` below.
    @test any(s -> s <: Tuple{Type{R.Quantity},Vararg{Any}}, builder_signatures())
    @test any(s -> s <: Tuple{typeof(Core.kwcall),Vararg{Any}}, builder_signatures())
    # The state kernel is an argument of the call, as the target and the inputs are.
    added = setdiff(builder_signatures(), before)
    @test filter(s -> names_kernel(s) && typeof(state) ∉ kernel_types(s), collect(added)) == []
end

# The JAX writer hands each kernel of the method to ReactiveKernels and reads what stands around
# its call. Up to 0.1.97 its functions, closures and pairs were compiled for each kernel's type.
@testset "the JAX writer has one compiled copy for every kernel" begin
    sampler = compile_state_transition(state, step!,
        (; x=[1.0, 2.0], M=[1.0 0.5; 0.5 2.0], slot=1, n=1, size=0.1, limit=10.0); outputs=(:x, :M, :n, :c))
    before = builder_signatures()
    @test occursin("def transition(", jax_source(sampler))
    written = builder_signatures()
    # The probe reads what the writer ran: a call with keywords stands under the method that sorts them.
    for f in (R._jax_callee!, R._factor_operation, R._jax_written)
        @test (nameof(f), any(s -> s <: Tuple{typeof(f),Vararg{Any}}, written)) == (nameof(f), true)
    end
    for f in (R._method_jax_source, R._pure_jax_source)
        @test (nameof(f), any(s -> s <: Tuple{typeof(Core.kwcall),Any,typeof(f),Vararg{Any}}, written)) == (nameof(f), true)
    end
    @test filter(names_kernel, collect(setdiff(written, before))) == []
end

end
