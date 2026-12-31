using Test

# Other tests load the printer. Use a fresh process for each import order and
# exercise a sampler built before registration as well as one built afterwards.
const JAX_PROBE = raw"""
using Test
const printer_first = only(ARGS) == "printer-first"
if printer_first
    import ReactiveKernelsJAX
end
using ReactiveKernelMethods
const RKM = ReactiveKernelMethods
const Emission = RKM.ReactiveKernels.Emission
extension() = Base.get_extension(RKM, :ReactiveKernelMethodsJAXExt)
@test Emission.has_target(:jax) == printer_first
@test (extension() !== nothing) == printer_first

RKM.@kernel point(x) = begin
    energy = x * x
end
RKM.@kernel halve!(s) = begin
    s.x = s.x / 2
end
sampler = compile_state_transition(point, halve!, (; x=1.0); outputs=(:x,))
if !printer_first
    @test all(id -> id.name != "ReactiveKernelsJAX", keys(Base.loaded_modules))
    mktempdir() do root
        dir = joinpath(root, "export")
        # Give writers invalid inputs to check that the printer is requested
        # before validation or any filesystem work.
        for (request, call) in (
                :jax_source => () -> jax_source(sampler),
                :jax_source => () -> jax_source(sampler.method),
                :jax_source => () -> jax_source(sampler.program),
                :jax_kernels => () -> jax_kernels((;); float_type=Float64),
                :jax_nuts_source => () -> jax_nuts_source(sampler.method; outputs=()),
                :write_pathfinder_starts => () -> write_pathfinder_starts(dir, (;)),
                :write_replica_exchange => () -> write_replica_exchange(dir))
            err = try
                call()
            catch e
                e
            end
            @test err isa Emission.MissingTargetError
            @test err.name === :jax
            @test err.request === request
            @test occursin("using ReactiveKernelsJAX", sprint(showerror, err))
        end
        @test !ispath(dir)
    end
    import ReactiveKernelsJAX
end
@test Emission.has_target(:jax)
@test extension() !== nothing
@test extension()._NUTS_JAX_WORKLOAD[] == (RKM._NUTS_WORKLOAD[] && RKM._nuts_preference() === true)
@test occursin("def transition(", jax_source(sampler))
"""

@testset "JAX exports with explicit loading in either order" begin
    for order in ("package-first", "printer-first")
        cmd = `$(Base.julia_cmd()) --startup-file=no --project=$(Base.active_project()) -e $JAX_PROBE $order`
        @test success(pipeline(cmd; stdout, stderr))
    end
end
