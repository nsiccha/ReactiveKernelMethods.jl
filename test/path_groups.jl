module PathGroupTests

# A routine that solves several implicit equations in a row leaves each solve
# early in two ways, and each way out sets a Boolean. Where branches meet, the
# scheduler keeps the paths apart by those Booleans, up to 16 groups. Past
# that it used to forget the Booleans in which paths with the same fields
# differ, so later branches could no longer be told apart, what followed them
# was copied into both arms, and blocks were taken back and scheduled again:
# the work doubled with each solve. Now it first puts together the paths that
# no branch or loop can tell apart any more.
#
# The steps here replace the implicit step of the Riemannian sampler, through a
# binding of the step's name. The work is counted in blocks scheduled, which
# is the same on every machine.
using Test, LinearAlgebra, ReactiveKernelMethods
using ReactiveKernelMethods: @kernel
const R = ReactiveKernelMethods
include("riemannian_fixture.jl")

@kernel solve_momentum!(z; half_step, max_iterations, tolerance) = begin
    p0 = z.momentum
    converged = false
    for _ in 0:max_iterations
        p = p0 .- half_step .* z.dH_dq
        residual = maximum(abs.(p .- z.momentum))
        isnan(residual) && return false
        converged = residual <= tolerance
        converged && break
        z.momentum = p
    end
    return converged
end
@kernel one_solve!(z; step_size, max_iterations, tolerance) = begin
    half_step = step_size / 2
    return solve_momentum!(z; half_step, max_iterations, tolerance)
end
@kernel two_solves!(z; step_size, max_iterations, tolerance) = begin
    half_step = step_size / 2
    solve_momentum!(z; half_step, max_iterations, tolerance) || return false
    return solve_momentum!(z; half_step, max_iterations, tolerance)
end
@kernel three_solves!(z; step_size, max_iterations, tolerance) = begin
    half_step = step_size / 2
    solve_momentum!(z; half_step, max_iterations, tolerance) || return false
    solve_momentum!(z; half_step, max_iterations, tolerance) || return false
    return solve_momentum!(z; half_step, max_iterations, tolerance)
end
@kernel four_solves!(z; step_size, max_iterations, tolerance) = begin
    half_step = step_size / 2
    solve_momentum!(z; half_step, max_iterations, tolerance) || return false
    solve_momentum!(z; half_step, max_iterations, tolerance) || return false
    solve_momentum!(z; half_step, max_iterations, tolerance) || return false
    return solve_momentum!(z; half_step, max_iterations, tolerance)
end
const standard_step! = R.generalized_leapfrog!
@kernel standard_twice!(z; step_size, max_iterations, tolerance) = begin
    half = step_size / 2
    standard_step!(z; step_size=half, max_iterations, tolerance) || return false
    return standard_step!(z; step_size=half, max_iterations, tolerance)
end

density(q, control) = (-dot(q, q) / 2, -q)
function metric(q, control)
    d = length(q)
    Matrix{eltype(q)}(I, d, d) + q * q', [(i == k) * q[j] + (j == k) * q[i] for i in 1:d, j in 1:d, k in 1:d]
end

# The method that `riemannian_hmc` hands to the scheduler for a target whose
# value and gradient at the start are given, with `step` bound as its implicit
# step unless it is `nothing`.
function riemannian_method(step)
    T, q, d = Float64, [0.25, -0.5], 2
    tolerance = 32eps(T)
    entry = (; position=q, control=(), noise=[0.5, 0.375], uniform=0.2, step_size=0.125, n_steps=3,
        max_iterations=50, tolerance, reverse_tolerance=16 * tolerance, logdensity=-dot(q, q) / 2, gradient=-q)
    v, matrix = zero(q), zeros(T, d, d)
    hints = (; logdensity=zero(T), gradient=v, metric=matrix, metric_jacobian=zeros(T, d, d, d),
        factor=matrix, precision=matrix, log_volume=zero(T), dH_dq=v)
    bindings = (; value_and_gradient=density, metric_and_jacobian=metric,
        factorize=PureKernel(R._riemannian_metric_terms; have=(:metric,),
            want=(:factor, :precision, :log_volume), types=(metric=Matrix{T},)),
        position_derivative=PureKernel(R._riemannian_position_derivative;
            have=(:gradient, :precision, :velocity, :metric_jacobian), want=:derivative,
            types=(gradient=Vector{T}, precision=Matrix{T}, velocity=Vector{T}, metric_jacobian=Array{T,3})))
    isnothing(step) || (bindings = (; bindings..., generalized_leapfrog! = step))
    outputs = (:position, :logdensity, :gradient, :momentum, :accepted, :log_acceptance,
        :forward_converged, :reverse_converged, :reverse_error, :reversible)
    method, prototypes, slots = R._update_method(R.riemannian_phasepoint, R.riemannian_hmc!, entry, outputs, bindings; hints)
    inputs = keys(entry)
    method = R._choose_producers(R._before_copies(method, inputs, slots), inputs, slots)
    arrays = Set{Symbol}(n for (n, x) in pairs(prototypes) if x isa AbstractArray)
    (; method, inputs, slots, arrays)
end

# The scheduled program as text and the blocks the scheduler scheduled for it,
# keeping at most `path_groups` groups of paths apart where branches meet.
function scheduled(m; path_groups=16)
    how = R._Scheduling(; path_groups)
    program = R._resolve_program(m.method, m.inputs, m.slots, :static, m.arrays, how)
    (; text=program_text(program), instructions=R._program_size(program).instructions, blocks=how.blocks[])
end

# The standard method, one to four solves in a row, and the standard implicit
# step, which holds two solves, called twice in a row.
const STEPS = ("the standard step" => nothing, "one solve" => one_solve!, "two solves" => two_solves!,
    "three solves" => three_solves!, "four solves" => four_solves!, "the standard step twice" => standard_twice!)
const METHODS = Dict(name => riemannian_method(step) for (name, step) in STEPS)
const SCHEDULED = Dict(name => scheduled(m) for (name, m) in METHODS)

@testset "sharing the loop adds no scheduling work" begin
    before = scheduled(riemannian_method(separate_solves!))
    after = SCHEDULED["the standard step"]
    counts(s) = (; s.instructions, s.blocks)
    old, new = counts(before), counts(after)
    @info "generalized leapfrog" old new
    @test new.instructions <= old.instructions
    @test new.blocks <= old.blocks
    @test !occursin("isnothing", after.text)
end

@testset "a row of implicit solves does not double the scheduler's work" begin
    blocks = [SCHEDULED[name].blocks for name in ("one solve", "two solves", "three solves", "four solves")]
    # Measured 3,062, 5,838, 8,418 and 10,998 blocks. With the paths past 16
    # groups only forgotten, four solves took 57,916, and six took 263,497.
    @test blocks[4] <= 20_000
    # Each solve adds about what the one before it added.
    @test blocks[4] - blocks[3] <= 2 * (blocks[2] - blocks[1])
    # Measured 14,007 blocks, and 71,844 before.
    @test SCHEDULED["the standard step twice"].blocks <= 25_000
end

# Putting together the paths that no branch or loop can tell apart loses
# nothing that a later branch could use. So where a method is small enough to
# schedule with every group of paths kept apart, both ways give one program.
@testset "past 16 groups of paths the program is the one that no limit gives" begin
    @testset "$name" for (name, _) in STEPS
        @test SCHEDULED[name].text == scheduled(METHODS[name]; path_groups=typemax(Int)).text
    end
end

end
