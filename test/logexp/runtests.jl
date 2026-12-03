using Test, TOML, Enzyme, ReactiveKernelMethods
using ReactiveKernelMethods: @kernel
const RKM = ReactiveKernelMethods
const LEF = RKM.LogExpFunctions

@kernel softplus_spec(x) = begin
    y = LEF.log1pexp(x)
end

destination(x::AbstractArray) = similar(x)
destination(x::Tuple) = map(destination, x)
destination(x) = nothing
serializable(x::AbstractMatrix) = collect.(eachrow(x))
serializable(x) = x
close(x, y, T) = isapprox(x, y; rtol=32eps(T), atol=8eps(T), nans=true)

# Three independent cells exercise unit and stick-breaking scales, the CAR
# complement and the HSGP smooth floor without importing a model package.
function synthetic_plan()
    location = (; coefficient=8, terms=[], containers=Int[], walks=[])
    scale = (; constant=0.0, linear=[], bounded=[],
        unit=[(; coordinate=4, log_weight=0.5, log1m_weight=0.25)],
        simplex=[(; coordinates=[5, 6], entry=2, weight=0.3, transform=:stick_breaking)])
    known(x) = (; coordinate=0, lower=x, upper=x)
    blocks = [(; target=1.0, log_scales=[scale], correlation=(; free=Int[], cpc=Float64[]), mixing=Int[]),
        (; target=1.0), (; target=1.0, kind=:basis)]
    cells = [(; cell=1, block=1, effect=1, family=:ranef, term=1, level_index=1,
                 conditioning=Int[], location),
        (; cell=2, block=2, effect=2, family=:car,
            scale=(; sigma=known(1.0), rho=(; coordinate=4, lower=0.0, upper=1.0),
                share=true, log_scale_shift=0.0),
            location=(; phi=0, log_inv_scale=0.0, intercept=0)),
        (; cell=3, block=3, effect=3, family=:hsgp,
            scale=(; spectrum=:exp_quad, sigma=(; kind=:log_predictor, intercept=7, z=0, sd=known(0.0)),
                length_scales=[known(1.0)], omega2=[1.0]))]
    (; blocks, cells)
end

function check_scalars(T, directory)
    softplus = PureKernel(softplus_spec; have=(:x,), want=:y, types=(; x=T))
    add = PureKernel(RKM._nuts_logaddexp; have=(:a, :b), want=:total, types=(; a=T, b=T))
    points = T[-Inf, -1000, -150, -100, -40, -20, -1, -eps(T), -0.0,
               0, eps(T), 1, 16, 18, 33, 37, 100, 1000, Inf, NaN]
    for x in points
        expected = T(log1p(exp(BigFloat(x))))
        for value in (LEF.log1pexp(x), invoke_kernel(softplus, x))
            @test value isa T
            @test close(value, expected, T)
        end
    end
    for a in points, b in points
        expected = T(log(exp(BigFloat(a)) + exp(BigFloat(b))))
        for value in (LEF.logaddexp(a, b), invoke_kernel(add, a, b))
            @test value isa T
            @test close(value, expected, T)
        end
    end
    for x in T[-100, -20, -1, -eps(T), 0, eps(T), 1, 20, 100]
        expected = T(inv(1 + exp(-BigFloat(x))))
        for f in (LEF.log1pexp, softplus.prepared)
            gradient = only(only(Enzyme.autodiff(Reverse, f, Active, Active(x))))
            @test gradient isa T
            @test close(gradient, expected, T)
        end
        for (a, b) in ((x, x), (x, T(0)), (T(0), x))
            expected_a = T(inv(1 + exp(BigFloat(b) - BigFloat(a))))
            for f in (LEF.logaddexp, add.prepared)
                da, db = only(Enzyme.autodiff(Reverse, f, Active, Active(a), Active(b)))
                @test da isa T && db isa T
                @test close(da, expected_a, T)
                @test close(db, one(T) - expected_a, T)
            end
        end
    end
    # Infinity ties have no unique mathematical derivative. Both targets use
    # the first-operand convention; finite ties above must retain (1/2, 1/2).
    for x in T[-Inf, Inf]
        @test only(Enzyme.autodiff(Reverse, add.prepared, Active, Active(x), Active(x))) == (one(T), zero(T))
    end
    write(joinpath(directory, "scalar_$(T).py"), jax_kernels((; softplus, logaddexp=add)))
end

function check_centering(T, directory)
    kernels = centering_kernels(synthetic_plan(); float_type=T)
    write(joinpath(directory, "centering_$(T).py"),
        jax_kernels((; kernels.map, kernels.from_model, kernels.geometry, kernels.log_jacobian)))
    rows = Any[]
    for unit in (-20, 0, 20), sigma in (-100, -150, -200)
        q = T[0.3, -0.2, 0.1, unit, -0.4, 0.7, sigma, 0.2]
        control = T[0.3, 0.5, 0.8]
        model, jac = invoke_kernel(kernels.map, q, control)
        @test eltype(model) == T && jac isa T
        @test invoke_kernel(kernels.from_model, model, control) ≈ q rtol=32eps(T)
        locations, scales = invoke_kernel(kernels.geometry, model)
        @test eltype(locations) == eltype(scales) == T
        @test locations ≈ T[0.2, 0, 0]
        # Independent high-precision equations for the three synthetic scales.
        u, z1, z2, s = BigFloat.(q[[4, 5, 6, 7]])
        logistic(x) = inv(1 + exp(-x))
        stick = (1 - logistic(z1 + log(BigFloat(2)))) * logistic(z2)
        raw = s + log(sqrt(2big(pi))) / 2 - BigFloat(1)/4
        expected = T[log(logistic(u))/2 + log(1-logistic(u))/4 + 0.3big(1)*log(stick),
                     log(1-logistic(u))/2, raw > -110 ? raw : -150 + log1p(exp(raw+150))]
        @test close(scales, expected, T)
        @test close(jac, sum((1 .- control) .* expected), T)
        gradient = zeros(T, length(q))
        Enzyme.autodiff(Reverse, kernels.log_jacobian.prepared, Active,
            Duplicated(q, gradient), Const(control))
        @test all(isfinite, gradient)
        # Check the active coordinates against central differences of the
        # actual prepared map, with a precision-appropriate perturbation.
        for i in (4, 5, 6, 7)
            h = cbrt(eps(T)) * max(one(T), abs(q[i]))
            plus, minus = copy(q), copy(q)
            plus[i] += h; minus[i] -= h
            finite_difference = (invoke_kernel(kernels.log_jacobian, plus, control) -
                                 invoke_kernel(kernels.log_jacobian, minus, control)) / (2h)
            @test isapprox(gradient[i], finite_difference; rtol=T(0.03), atol=T(0.0003))
        end
        push!(rows, Dict("position"=>q, "control"=>control, "model"=>model, "jacobian"=>jac,
            "locations"=>locations, "scales"=>scales, "gradient"=>gradient))
    end
    rows
end

function check_nuts(T, rule, directory)
    rows = Any[]
    for scenario in (:gaussian, :flat, :zero_density)
        oracle(q, _) = scenario === :gaussian ? (-sum(abs2, q)/2, -q) :
            (scenario === :flat ? zero(T) : T(-Inf), zeros(T, length(q)))
        target = BlackBoxKernel(:eval; native=NativeBinding(oracle),
            jax=JAXBinding("rkm_nuts", "value_gradient"))
        method = reactive_nuts_method(; value_and_gradient=target, rule, float_type=T,
            randomness=nuts_randomness(:injected), record_leaves=true)
        q, momentum = zeros(T, 2), T[1, 0.5]
        key = (momentum, Bool[true, false, true], fill(T(0.37), 7), fill(T(0.61), 3))
        entry = (; key, position=q, control=(), step_size=T(0.125), inverse_mass=ones(T, 2),
            max_depth=3, divergence_threshold=T(Inf), logdensity=zero(T), gradient=-q)
        state = reactive_nuts_state(method; entry...)
        names = nuts_outputs(method)
        program = resolve_method(method, state; outputs=names)
        inputs = resolved_inputs(program, state)
        prototypes = reactive_nuts_prototypes(method; entry...)
        workspace = prepare_julia(program, prototypes; gradient=:eval)
        dest = map(n -> destination(prototypes[n]), names)
        oracle!(g, q, c) = begin
            value, grad = oracle(q, c); g .= grad; value
        end
        native = transition!(workspace, dest, oracle!; inputs)
        run!(state, method)
        expected = map(n -> read!(state, n), names)
        @test all(close(x, y, T) for (x,y) in zip(native, expected))
        n = read!(state, :n_states)
        weights = read!(state, :leaf_weights)
        errors = read!(state, :energy_errors)[2:n+1]
        @test n == 7
        @test sum(weights) ≈ one(T)
        @test all(w -> isfinite(w) && w >= 0, weights)
        @test close(read!(state, :acceptance_rate), sum(exp.(min.(zero(T), errors)))/n, T)
        if scenario === :flat
            # exp(log(7))/7 rounds off one even with seven exact accepts.
            @test isapprox(read!(state, :acceptance_rate), one(T); rtol=eps(T))
        elseif scenario === :zero_density
            @test weights == T[1, 0, 0, 0, 0, 0, 0, 0]
            @test read!(state, :position) == q
        end
        push!(rows, Dict("scenario"=>String(scenario), "rule"=>String(rule),
            "outputs"=>Dict(String(k)=>serializable(v) for (k,v) in zip(names, expected))))
        if scenario === :gaussian
            write(joinpath(directory, "nuts_$(rule)_$(T).py"), jax_nuts_source(method))
        end
    end
    rows
end

if abspath(PROGRAM_FILE) == @__FILE__
    directory = only(ARGS)
    mkpath(directory)
    @info "Numerical provenance" julia=VERSION julia_commit=Base.GIT_VERSION_INFO.commit_short RKM=pkgdir(RKM) RK=pkgdir(RKM.ReactiveKernels) LogExpFunctions=pkgdir(LEF) Enzyme=pkgdir(Enzyme) libEnzyme=Enzyme.dogfood_libenzyme()
    @test Enzyme.dogfood_libenzyme().matches
    for T in (Float32, Float64)
        @testset "log-exp adoption $T" begin
            @info "Checking scalar values and gradients" precision=T
            @testset "scalar values, types and gradients" begin
                check_scalars(T, directory)
            end
            centering, nuts = Any[], Any[]
            @info "Checking synthetic centering" precision=T
            @testset "synthetic centering" append!(centering, check_centering(T, directory))
            @info "Checking deterministic NUTS" precision=T
            @testset "deterministic NUTS" begin
                for rule in (:blackjax, :dynamichmc)
                    append!(nuts, check_nuts(T, rule, directory))
                end
            end
            open(joinpath(directory, "reference_$(T).toml"), "w") do io
                TOML.print(io, Dict("centering"=>centering, "nuts"=>nuts))
            end
        end
    end
end
