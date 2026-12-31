module FactorizationTests
using Test, LinearAlgebra, ReactiveKernelMethods
import ReactiveKernelsJAX
using ReactiveKernelMethods: @kernel

@kernel metric_point(mass, momentum, directions) = begin
    factor = LinearAlgebra.cholesky(mass)
    velocity = factor \ momentum
    solutions = factor \ directions
    volume = logdet(factor)
end

@kernel set_momentum!(point, replacement) = begin
    point.momentum = replacement
end

@testset "Dense SPD factor as a retained or published field" begin
    mktempdir() do dir
        for T in (Float32,Float64)
            mass = T[2 0.375; 0.375 1.25]
            momentum = T[1,1]
            directions = T[1 2 -3; 3 0 1]
            replacement = T[0.25,-0.5]
            inputs = (; mass,momentum,directions,replacement)
            before = deepcopy(inputs)
            step = compile_state_transition(metric_point, set_momentum!, inputs;
                outputs=(:factor,:velocity,:solutions,:volume))
            native = prepare_julia(step)
            for result in (run!(step), transition!(native))
                @test result.factor isa Cholesky{T,Matrix{T}}
                @test !Base.mightalias(mass, result.factor.factors)
                @test Matrix(result.factor) ≈ mass
                @test result.velocity ≈ mass \ replacement
                @test result.solutions ≈ mass \ directions
                @test result.volume ≈ log(det(mass))
                @test eltype(result.velocity) === eltype(result.solutions) === typeof(result.volume) === T
            end
            @test inputs == before
            # Changing the metric between calls must refresh the owned factor.
            other = T[4 -0.5; -0.5 3]
            first_factor = transition!(native).factor
            result = transition!(native; mass=other)
            @test Matrix(first_factor) ≈ mass
            @test Matrix(result.factor) ≈ other
            @test result.velocity ≈ other \ replacement

            # A non-SPD example can provide shapes. Only execution factors it.
            singular = compile_state_transition(metric_point, set_momentum!, merge(inputs,(mass=zeros(T,2,2),));
                outputs=:factor)
            singular_prepared = prepare_julia(singular)
            @test_throws PosDefException transition!(singular_prepared)
            # A factor destination cannot be allowed to overwrite a borrowed input.
            @test_throws ArgumentError transition!(native.workspace,
                (Cholesky(mass, 'U', 0), similar(momentum), similar(directions), nothing),
                nothing; inputs=values(inputs))
            @test inputs == before
            write(joinpath(dir,"factor_$T.py"),jax_source(step;float_type=T))
        end
        python = get(ENV, "RK_JAX_PYTHON", "")
        if isempty(python)
            @test_skip "set RK_JAX_PYTHON to check the JIT factorization boundary"
        else
            @test success(`$python $(joinpath(@__DIR__,"factorizations.py")) $dir`)
        end
    end
end
end
