module WrappedDualAveraging
using Test

# Load the plain file in its own module before loading the package.
include("dual_averaging_standalone.jl")
import ReactiveKernelMethods as RKM
using ReactiveKernelMethods: @kernel, dual_averaging, dual_averaging_averaged_step_size,
    compile_state_transition, run!

# Exercise the held rule through the same updates as the two warm-ups.
@kernel carrier(actual_step, acceptance, target, gamma, t0, kappa) = begin
    da = dual_averaging(; target, gamma, t0, kappa)
    start!() = begin
        restart!(da, actual_step)
    end
    propose!() = begin
        fit!(da, acceptance)
    end
    take_used!() = begin
        fit_used!(da, acceptance)
    end
    freeze!() = begin
        reported = da.average
        kept = dual_averaging_averaged_step_size(
            (; mu=da.mu, m=da.m, hbar=da.hbar, log_step=da.log_step, log_step_bar=da.log_step_bar),
            actual_step)
    end
end

@testset "wrapped dual averaging, $T" for T in (Float32, Float64)
    fields = (:mu, :m, :hbar, :log_step, :log_step_bar)
    slots = map(name -> Symbol(:da_, name), fields)
    held(record) = NamedTuple{slots}(values(record))
    unpack(result) = NamedTuple{fields}(values(result))
    inputs = (; actual_step=one(T), acceptance=T(0.5), target=T(0.8), gamma=T(0.05),
        t0=10, kappa=T(0.75), held(RKM.dual_averaging_restart(one(T)))...)
    build(name, outputs=slots) = compile_state_transition(carrier, name, inputs; outputs)
    start, propose, take_used = build(:start!), build(:propose!), build(:take_used!)
    freeze = build(:freeze!, (:kept,))
    restart(step) = unpack(run!(start; actual_step=step, da_m=7, da_log_step_bar=one(T)))
    function apply(method)
        (state, acceptance, target, gamma, t0, kappa) ->
            unpack(run!(method; held(state)..., acceptance, target, gamma, t0, kappa))
    end
    settled(state, actual_step) = run!(freeze; held(state)..., actual_step).kept
    DualAveragingText.check(T, restart, apply(propose), apply(take_used), settled)

    # A previous fit must not leak its iteration into a restart. Read the
    # sixth held field as well as the five fields in the shared rule.
    with_counter = merge(inputs, (; da_m=7, da_t=T(7)))
    counted(name) = compile_state_transition(carrier, name, with_counter; outputs=(slots..., :da_t))
    step = T(0.001)
    reset = run!(counted(:start!); actual_step=step, da_m=7, da_t=T(7))
    @test (reset.da_m, reset.da_t) === (0, zero(T))
    inspect = build(:freeze!, (:reported, :kept))
    before_fit = run!(inspect; NamedTuple{slots}(reset)..., actual_step=step / 2)
    @test before_fit.reported ≈ step
    @test before_fit.kept === step / 2
    for name in (:take_used!, :propose!)
        fitted = run!(counted(name); reset..., acceptance=inputs.target)
        @test (fitted.da_m, fitted.da_t) === (1, one(T))
        full = run!(inspect; NamedTuple{slots}(fitted)..., actual_step=step / 2)
        @test full.reported === full.kept === exp(fitted.da_log_step_bar)
    end
end
end
