# What a slice is where a method hands it to a bound kernel. `a[:, k]` is a
# copy in Julia: a value of the array's own type. A kernel can declare that
# type, and `resolved_kernel` declares the types of all its inputs, so the
# derivative of a method takes that type and no view. The interpreter and
# compiled Julia give the kernel the same: alone, in a field of a record, in a
# tuple in a record, and in a loop.
module SlicesForBoundKernelsTest

using Test
using ReactiveKernelMethods
import ReactiveKernelMethods: @kernel
import ReactiveKernels, Enzyme
import ReactiveKernels: ad_value_and_gradient_kernel
import DifferentiationInterface: AutoEnzyme

ReactiveKernels.@kernel alone(x::Vector{Float64}) = begin
    result = sum(x .* x)
end
ReactiveKernels.@kernel in_record(x::@NamedTuple{a::Vector{Float64}, m::Matrix{Float64}, n::Nothing}) = begin
    result = sum(x.a) + 10 * sum(x.m)
end
ReactiveKernels.@kernel in_tuple(x::@NamedTuple{pair::Tuple{Vector{Float64},Matrix{Float64}}}) = begin
    result = sum(x.pair[1]) + 10 * sum(x.pair[2])
end

@kernel reads(table) = begin
    alone(k) = begin
        out = f(table.a[:, k])
        return out
    end
    in_record(k) = begin
        part = (; a=table.a[:, k], m=table.m[:, :, k], n=nothing)
        out = f(part)
        return out
    end
    in_tuple(k) = begin
        part = (; pair=(table.a[:, k], table.m[:, :, k]))
        out = f(part)
        return out
    end
    in_a_loop(k) = begin
        out = 0.0
        for j in axes(table.a, 2)
            out += f(table.a[:, j])
        end
        return out
    end
    given_back(k) = begin
        part = (; a=table.a[:, k], m=table.m[:, :, k])
        return part
    end
    # The method whose derivative `of_method` takes.
    scaled(x, part) = begin
        out = sum(x .* part.a)
        return out
    end
    of_method(k) = begin
        part = (; a=table.a[:, k])
        value, slope = f(table.b[:, k], part)
        out = value + slope.x[1]
        return out
    end
end

const TABLE = (; a=[1.0 2.0; 3.0 4.0], b=[5.0 6.0; 7.0 8.0], m=reshape(collect(1.0:8.0), 2, 2, 2))
const A, B, M = TABLE.a[:, 2], TABLE.b[:, 2], TABLE.m[:, :, 2]

built(method, f; hint=0.0) = compile_state_transition(reads, method, (; table=TABLE, k=2);
    bindings=(; f), hints=(; f=hint), outputs=(:out,))
both(s) = (run!(s).out, transition!(prepare_julia(s)).out)
kernel(spec, x) = PureKernel(spec; have=(:x,), want=:result, types=(; x=typeof(x)))

@testset "a slice given to a kernel that declares its types" begin
    @test both(built(:alone, kernel(alone, A))) == (20.0, 20.0)
    @test both(built(:in_record, kernel(in_record, (; a=A, m=M, n=nothing)))) == (266.0, 266.0)
    @test both(built(:in_tuple, kernel(in_tuple, (; pair=(A, M))))) == (266.0, 266.0)
    @test both(built(:in_a_loop, kernel(alone, A))) == (30.0, 30.0)
end

@testset "a slice given to the derivative of a method" begin
    method = compile_state_transition(reads, :scaled, (; table=TABLE, x=B, part=(; a=A)); outputs=(:out,))
    slope = ad_value_and_gradient_kernel(resolved_kernel(method), AutoEnzyme(); active=(:x,), want=:result)
    given(x, part) = (; table=TABLE, x, part)
    names = Tuple(getfield(resolved_kernel(method), :have_names))
    bound = BlackBoxKernel(:f; native=NativeBinding((x, part) -> slope(given(x, part)[names]...)))
    s = built(:of_method, bound; hint=(0.0, (; x=B)))
    wanted = sum(B .* A) + A[1]
    @test all(≈(wanted), both(s))
end

@testset "a slice that the interpreter reads is a value of its own" begin
    table = deepcopy(TABLE)
    s = compile_state_transition(reads, :given_back, (; table, k=2); outputs=(:part,))
    part = run!(s).part
    @test part.a isa Vector{Float64} && part.m isa Matrix{Float64}
    table.a[1, 2] = 100.0
    @test part.a == A
end

end
