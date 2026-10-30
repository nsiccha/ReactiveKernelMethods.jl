using ReactiveKernelsHMCExamples.ReactiveHMCExamples:
    euclidean_examples, riemannian_examples,
    softabs_examples
using ReactiveKernelsHMCExamples.ReactiveHMCArtifacts

@testset "docs-ready ReactiveHMC artifacts" begin
    artifacts = reactivehmc_artifacts()
    @test length(artifacts) == 10
    @test length(unique(artifact.name for artifact in artifacts)) == 10
    @test all(artifact -> !isempty(artifact.source), artifacts)
    @test all(artifact -> occursin(r"@kernel \w+\(", artifact.source), artifacts)
    @test all(artifact -> artifact.generated == code_expr(artifact.kernel), artifacts)
    @test all(artifact -> artifact.dag === artifact.kernel.plan, artifacts)
    @test all(artifact -> isequal(
        artifact.output, artifact.kernel(Tuple(artifact.inputs)...),
    ), artifacts)
end

@testset "ReactiveHMC artifacts use the public DAG renderer" begin
    for artifact in reactivehmc_artifacts()
        @testset "$(artifact.name)" begin
            view = visualize(artifact.dag)
            html = sprint(show, MIME"text/html"(), view)
            svg = sprint(show, MIME"image/svg+xml"(), view)
            dot = dot_source(view)

            @test view isa DAGVisualization
            @test view.subject === artifact.dag
            @test showable(MIME"text/html"(), view)
            @test startswith(html, "<div class=\"rk-dag\"")
            @test startswith(svg, "<svg")
            @test startswith(dot, "digraph ReactiveKernels")
            @test occursin("HAVE", html)
            @test occursin("WANT", html)
        end
    end
end

@testset "preexisting ReactiveHMC.jl examples" begin
    euclidean = euclidean_examples()
    @test euclidean.gaussian_calls ==
        (pot = 1, grad = 2, metric = 0, metric_grad = 0)
    @test euclidean.relativistic_calls ==
        (pot = 1, grad = 4, metric = 0, metric_grad = 0)
    @test all(isfinite, euclidean.euclidean_phasepoint.pos)
    @test all(isfinite, euclidean.euclidean_phasepoint.mom)
    @test isfinite(euclidean.euclidean_phasepoint.ham)
    @test isfinite(euclidean.relativistic_euclidean_phasepoint.ham)

    pos = [0.25, -0.5]
    mom = [0.4, 0.1]
    geometry_euclidean = @inferred euclidean.gaussian.geometry(pos)
    @test @inferred(euclidean.gaussian.dham_dpos(geometry_euclidean, mom)) == pos
    @test @inferred(euclidean.gaussian.dham_dmom(geometry_euclidean, mom)) == mom

    riemannian = riemannian_examples()
    phasepoint = riemannian.riemannian_phasepoint
    metric_diag = 1 .+ abs2.(pos)
    expected_dmom = mom ./ metric_diag
    expected_dpos = pos .+ pos ./ metric_diag .- pos .* expected_dmom .^ 2
    expected_ham = 0.5 * sum(abs2, pos) +
        0.5 * (sum(log, metric_diag) + dot(mom, expected_dmom))

    @test phasepoint.dham_dmom ≈ expected_dmom
    @test phasepoint.dham_dpos ≈ expected_dpos
    @test phasepoint.ham ≈ expected_ham
    @test riemannian.generalized_leapfrog_calls ==
        (pot = 0, grad = 0, metric = 0, metric_grad = 5)
    @test riemannian.implicit_midpoint_calls ==
        (pot = 0, grad = 0, metric = 0, metric_grad = 6)
    @test riemannian.relativistic_calls ==
        (pot = 0, grad = 0, metric = 0, metric_grad = 1)

    geometry = @inferred riemannian.gaussian.geometry(pos)
    @test @inferred(riemannian.gaussian.dham_dmom(geometry, mom)) ≈ expected_dmom
    @test @inferred(riemannian.gaussian.dham_dpos(geometry, mom)) ≈ expected_dpos
    @test @inferred(riemannian.gaussian.hamiltonian(geometry, mom)) ≈ expected_ham

    softabs = softabs_examples()
    @test softabs.generalized_multistep_calls ==
        (pot = 0, grad = 0, metric = 0, metric_grad = 9)
    @test softabs.relativistic_calls ==
        (pot = 0, grad = 0, metric = 0, metric_grad = 1)
    @test isapprox(
        softabs.riemannian_softabs_phasepoint.ham, phasepoint.ham; rtol = 1e-12,
    )
    @test isapprox(
        softabs.relativistic_riemannian_softabs_phasepoint.ham,
        riemannian.relativistic_riemannian_phasepoint.ham;
        rtol = 1e-12,
    )

    softabs_geometry = @inferred softabs.gaussian.geometry(pos)
    @test all(isfinite, @inferred(
        softabs.gaussian.dham_dpos(softabs_geometry, mom),
    ))
    @test all(isfinite, @inferred(
        softabs.gaussian.dham_dmom(softabs_geometry, mom),
    ))
    @test isfinite(@inferred(
        softabs.gaussian.hamiltonian(softabs_geometry, mom),
    ))
    @test all(isfinite, softabs.generalized_multistep.pos)
    @test all(isfinite, softabs.generalized_multistep.mom)
    @test isfinite(softabs.generalized_multistep.ham)

    direct_pos, direct_mom = copy(pos), copy(mom)
    direct = nothing
    for _ in 1:3
        direct = ReactiveHMCExamples.generalized_leapfrog!(
            direct_pos, direct_mom, riemannian.gaussian;
            stepsize = 0.02, n_fi_steps = 2,
        )
    end
    wrapped = ReactiveHMCExamples.multistep!(
        ReactiveHMCExamples.generalized_leapfrog!,
        copy(pos), copy(mom), riemannian.gaussian;
        stepsize = 0.06, n_fi_steps = 2, n_steps = 3,
    )
    @test wrapped.pos == direct.pos
    @test wrapped.mom == direct.mom
    @test wrapped.ham == direct.ham
end

@testset "ReactiveKernels planning through the Riemannian geometry" begin
    @testset "partially supplied Riemannian geometry is authoritative" begin
        riemannian = riemannian_examples().gaussian
        spec = riemannian.spec
        sources = riemannian.sources
        pos = [0.25, -0.5]
        supplied_metric = Diagonal([3.0, 4.0])

        kernel = prepare(
            spec;
            have = (
                spec.grad_f, spec.metric_f, spec.metric_grad_f,
                spec.pos, spec.metric,
            ),
            want = (spec.metric, spec.dpot, spec.metric_grad),
        )
        metric, dpot, metric_grad = kernel(
            sources.grad_f, sources.metric_f, sources.metric_grad_f,
            pos, supplied_metric,
        )
        @test metric === supplied_metric
        @test dpot == pos
        @test size(metric_grad) == (2, 2, 2)

        state = ReactiveState(spec)
        set!(state, spec.grad_f, sources.grad_f)
        set!(state, spec.metric_f, sources.metric_f)
        set!(state, spec.metric_grad_f, sources.metric_grad_f)
        set!(state, spec.pos, pos)
        set!(state, spec.metric, supplied_metric)
        metric, dpot, metric_grad = get!(
            state, (spec.metric, spec.dpot, spec.metric_grad),
        )
        @test metric === supplied_metric
        @test dpot == pos
        @test size(metric_grad) == (2, 2, 2)
    end

    @testset "duplicate HAVE ports of the Riemannian geometry collapse" begin
        riemannian = riemannian_examples().gaussian
        spec = riemannian.spec
        sources = riemannian.sources
        duplicate_have = prepare(
            spec;
            have = (
                spec.grad_f, spec.metric_f, spec.metric_grad_f,
                spec.pos, spec.pos, spec.metric,
            ),
            want = (spec.metric, spec.dpot),
        )
        @test inputs(duplicate_have) == (
            spec.grad_f, spec.metric_f, spec.metric_grad_f,
            spec.pos, spec.metric,
        )
        supplied_metric = Diagonal([3.0, 4.0])
        @test duplicate_have(
            sources.grad_f, sources.metric_f, sources.metric_grad_f,
            [0.25, -0.5], supplied_metric,
        )[1] === supplied_metric
    end
end
