# Included by warmuphmc_reflections.jl. Fixed dense and WarmupHMC share
# state validation. An observer can add an input or keep its own counter.
import ReactiveKernelsJAX
@RKM.kernel dense_limit(pf_active) = begin
    observe_initial!() = begin
        exceeded = 0
    end
    observe_leaf!(; energy_error) = begin
        if abs(energy_error) > pf_active
            exceeded += 1
        end
    end
end
@RKM.kernel dense_counter() = begin
    observe_initial!() = begin
        pf_active = 0
    end
    observe_leaf!(; energy_error) = begin
        if abs(energy_error) > 0.5
            pf_active += 1
        end
    end
end

@testset "a dense observer can own pf_active" begin
    p = fixed_dense_prototype(Float64, 2)
    unit = gaussian_target(ScaledGaussian(ones(2)))
    for (observer, inputs, expected) in ((dense_limit, (; pf_active=0.5f0), 0.5), (dense_counter, (;), 0))
        q = fixed_dense_method(; prototype=p, value_and_gradient=unit, observers=(observer,), inputs)
        function check(prototype, value)
            s = fixed_dense_state(q, prototype; key=UInt64(5), sampling_key=UInt64(6), position=[0.25, -0.5])
            spec = warmuphmc_state_spec(q, prototype)
            @test read!(s, :pf_active) === value
            @test only(x for x in spec if x.name == "pf_active").value === value
        end
        check(p, expected)
        observer === dense_limit && check((; p..., pf_active=0.25f0), 0.25)
        @test occursin("\"pf_active\"", jax_source(q, warmuphmc_carried(q); runtime_checks=:checkify))
    end
end

@RKM.kernel writes_frame() = begin
    observe_leaf!(; energy_error) = begin
        frame = (; proposal=energy_error)
        last_error = energy_error
    end
end

@testset "a record field can share the proposal's name" begin
    for metric in (:diagonal, :pathfinder), max_reflections in (0, 2)
        p = warmuphmc_prototype(Float64, 3; settings..., metric, halo=:ring, max_reflections)
        q = warmuphmc_method(; prototype=p, value_and_gradient=target, observers=(writes_frame,))
        start = (; initial.position, initial.inverse_mass, usable=true)
        if metric === :pathfinder
            start = (; start..., RKM._pf_initial(Float64, 3, 6)...)
        end
        s = warmuphmc_state(q, p; initial.key, start)
        @test read!(s, :frame_proposal) === 0.0
        @test :frame_proposal in q.extension_fields
        names = warmuphmc_carried(q)
        @test :frame_proposal in names
        spec = warmuphmc_state_spec(q, p)
        entry = only(x for x in spec if x.name == "frame_proposal")
        @test entry.kind == "float" && entry.value === 0.0
        @test occursin("\"frame_proposal\"", jax_source(q, names; runtime_checks=:checkify))
        @test get(RKM._warmuphmc_settings(p), :max_reflections, 0) == max_reflections
        run!(s, q.method)
        @test !iszero(read!(s, :last_error))
        @test read!(s, :frame_proposal) === read!(s, :last_error)
    end
end

@RKM.kernel scalar_limits(reflections, reflection_variance, reflection_count, reflection_active, window_pending) = begin
    observe_initial!() = begin
        exceeded = 0
    end
    observe_leaf!(; energy_error) = begin
        if abs(energy_error) > reflections[1, 1] + reflection_variance + reflection_count +
                reflection_active + window_pending
            exceeded += 1
        end
    end
end
@RKM.kernel frame_limits(reflections, reflection_variance, reflection_count, reflection_active,
        window_pending, frame_proposal, max_reflections) = begin
    observe_initial!() = begin
        exceeded = 0
    end
    observe_leaf!(; energy_error) = begin
        if (abs(energy_error) > reflections[1, 1] + reflection_variance[1] + reflection_count +
                frame_proposal + max_reflections) |
                reflection_active | window_pending
            exceeded += 1
        end
    end
end

@testset "only the chain can declare a reflection frame" begin
    scalar = (; reflections=fill(0.25, 1, 1), reflection_variance=0.25, reflection_count=0.25,
        reflection_active=0.25, window_pending=0.25)
    # Match the entire numerical frame, even the ring and the default values.
    frame = (; reflections=zeros(3, 2), reflection_variance=ones(3), reflection_count=0,
        reflection_active=false, window_pending=false, frame_proposal=0.25, max_reflections=2)
    for metric in (:diagonal, :pathfinder)
        proto(m, cap) = warmuphmc_prototype(Float64, 3; settings..., metric=m, halo=:ring, max_reflections=cap)
        p, enabled = proto(metric, 0), proto(metric, 2)
        other = metric === :diagonal ? :pathfinder : :diagonal
        build(prototype; kwargs...) = warmuphmc_method(; prototype, value_and_gradient=target, kwargs...)
        function state(q, prototype)
            start = (; initial.position, initial.inverse_mass, usable=true)
            if haskey(prototype, :pf_active)
                start = (; start..., RKM._pf_initial(Float64, 3, 6)...)
            end
            warmuphmc_state(q, prototype; initial.key, start)
        end
        r = build(enabled)
        @test r.between_when === :window_pending
        @test RKM._warmuphmc_settings(enabled).max_reflections == 2
        @test size(read!(state(r, enabled), :reflections)) == (3, 2)
        @test only(x for x in warmuphmc_state_spec(r, enabled) if x.name == "reflections").shape == [3, 2]
        @test !(:frame_proposal in warmuphmc_carried(r))
        @test occursin("\"reflections\"", jax_source(r, warmuphmc_carried(r); runtime_checks=:checkify))
        @test_throws "same metric" state(r, proto(metric, 1))
        @test_throws "same metric" warmuphmc_state_spec(r, proto(metric, 1))
        @test_throws "same metric" state(r, proto(other, 2))
        @test_throws "same metric" warmuphmc_state_spec(r, proto(other, 2))
        malformed = (; enabled..., reflection_variance=0.25)
        @test_throws "reflection frame" build(malformed)
        @test_throws "reflection frame" state(r, malformed)
        @test_throws "reflection frame" warmuphmc_state_spec(r, malformed)
        @test_throws "reflection frame" RKM._warmuphmc_settings(malformed)
        for (observer, inputs) in ((scalar_limits, scalar), (frame_limits, frame))
            q = build(p; observers=(observer,), inputs)
            # A scalar with this name belongs to the observer at cap zero.
            # Give it a value different from the one used to build the method.
            values = observer === frame_limits ? (; inputs..., frame_proposal=0.75) : inputs
            overrides = merge(p, values)
            @test isnothing(q.between_when)
            @test !haskey(RKM._warmuphmc_settings(overrides), :max_reflections)
            s = state(q, overrides)
            spec = Dict(Symbol(x.name) => x for x in warmuphmc_state_spec(q, overrides))
            for name in keys(inputs)
                @test read!(s, name) == values[name]
                if values[name] isa AbstractArray
                    @test spec[name].shape == collect(size(values[name]))
                    @test spec[name].fill == first(values[name])
                else
                    @test spec[name].value === values[name]
                end
            end
            source = jax_source(q, warmuphmc_carried(q); runtime_checks=:checkify)
            @test all(n -> occursin(repr(String(n)), source), keys(inputs))
            for (method, prototype) in ((q, enabled), (r, overrides))
                @test_throws "same metric" state(method, prototype)
                @test_throws "same metric" warmuphmc_state_spec(method, prototype)
            end
            @test_throws "same metric" warmuphmc_state_spec(q, proto(other, 0))
            @test_throws "same metric" state(q, proto(other, 0))
        end
    end
end
