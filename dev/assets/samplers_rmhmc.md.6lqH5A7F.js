import{at as e,it as t,n,ot as r,tt as i,yt as a}from"./chunks/framework.Dv6LW42v.js";var o=JSON.parse(`{"title":"Riemannian Hamiltonian Monte Carlo","description":"","frontmatter":{},"headers":[],"relativePath":"samplers/rmhmc.md","filePath":"samplers/rmhmc.md","lastUpdated":0}`),s={name:`samplers/rmhmc.md`},c={class:`mjx-scroll-wrapper`},l={class:`MathJax`,jax:`SVG`,overflow:`linebreak`,display:`true`},u={style:{"vertical-align":`-2.656ex`},xmlns:`http://www.w3.org/2000/svg`,width:`44.412ex`,height:`6.442ex`,role:`img`,focusable:`false`,viewBox:`0 -1673.8 19630.3 2847.5`},d={class:`MathJax`,jax:`SVG`,overflow:`linebreak`},f={style:{"vertical-align":`-0.566ex`},xmlns:`http://www.w3.org/2000/svg`,width:`4.561ex`,height:`2.262ex`,role:`img`,focusable:`false`,viewBox:`0 -750 2016 1000`},p={style:{"vertical-align":`-0.566ex`},xmlns:`http://www.w3.org/2000/svg`,width:`3.513ex`,height:`2.262ex`,role:`img`,focusable:`false`,viewBox:`0 -750 1552.8 1000`},m={style:{"vertical-align":`-0.566ex`},xmlns:`http://www.w3.org/2000/svg`,width:`5.699ex`,height:`2.488ex`,role:`img`,focusable:`false`,viewBox:`0 -849.5 2519.1 1099.5`},h={class:`MathJax`,jax:`SVG`,overflow:`linebreak`},g={style:{"vertical-align":`-0.566ex`},xmlns:`http://www.w3.org/2000/svg`,width:`3.726ex`,height:`2.262ex`,role:`img`,focusable:`false`,viewBox:`0 -750 1647 1000`},_={style:{"vertical-align":`-0.566ex`},xmlns:`http://www.w3.org/2000/svg`,width:`1.76ex`,height:`2.262ex`,role:`img`,focusable:`false`,viewBox:`0 -750 778 1000`},v={style:{"vertical-align":`-0.566ex`},xmlns:`http://www.w3.org/2000/svg`,width:`7.459ex`,height:`2.488ex`,role:`img`,focusable:`false`,viewBox:`0 -849.5 3296.8 1099.5`},y={class:`MathJax`,jax:`SVG`,overflow:`linebreak`},b={style:{"vertical-align":`-0.561ex`},xmlns:`http://www.w3.org/2000/svg`,width:`5.333ex`,height:`2.253ex`,role:`img`,focusable:`false`,viewBox:`0 -748 2357 996`},x=n(s,[[`render`,function(n,o,s,x,S,C){return a(),t(`div`,null,[o[26]||=e(`<h1 id="Riemannian-Hamiltonian-Monte-Carlo" tabindex="-1">Riemannian Hamiltonian Monte Carlo <a class="header-anchor" href="#Riemannian-Hamiltonian-Monte-Carlo" aria-label="Permalink to “Riemannian Hamiltonian Monte Carlo”">​</a></h1><p>A position-dependent metric couples the position and momentum updates. The generalized leapfrog step solves both updates to the supplied tolerance.</p><h2 id="The-reversal-check" tabindex="-1">The reversal check <a class="header-anchor" href="#The-reversal-check" aria-label="Permalink to “The reversal check”">​</a></h2><p>Run the implicit integrator backward from the proposal with negated momentum. The maximum absolute error combines the return-position error and the return-momentum error relative to the negated initial momentum. When that error is at most the reverse tolerance, use the change in Hamiltonian to decide whether to accept, by the rule that <a href="./hmc">Hamiltonian Monte Carlo</a> has.</p><p>A trajectory stops at the first position whose log density is not finite, and its proposal is refused. A start at NaN or <code>Inf</code>, or with a gradient that is not finite, is refused with an <code>ArgumentError</code>. From a start at <code>-Inf</code> a trajectory goes on, and its proposal is taken without the reversal check: the way back stops at the start, and a place of probability 0 has no balance to keep.</p><div class="backend-comparison" data-backend-comparison data-comparison-title="Reverse the trajectory and test acceptance"><div data-backend-pane="source" data-label="Authored method"><div class="language-julia" dir="ltr"><button title="Copy code" data-copied="Copied" class="copy"></button><span class="lang">julia</span><pre class="shiki shiki-themes github-light github-dark" style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;--shiki-light-bg:#fff;--shiki-dark-bg:#24292e;" tabindex="0" dir="ltr"><code><span class="line"><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF;">@kernel</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0;"> riemannian_hmc!</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">(z; noise, uniform, step_size, n_steps, max_iterations, tolerance, reverse_tolerance) </span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">=</span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;"> begin</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">    z</span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">.</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">momentum </span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">=</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;"> z</span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">.</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">factor </span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">*</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;"> noise</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">    z0 </span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">=</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF;"> copy</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">(z)</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">    accepted, reversible, reverse_converged </span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">=</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF;"> false</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">, </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF;">false</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">, </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF;">false</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">    log_acceptance, reverse_error </span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">=</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF;"> oftype</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">(step_size, </span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">-</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF;">Inf</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">), </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF;">oftype</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">(step_size, </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF;">Inf</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">)</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">    finite_gradient </span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">=</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF;"> all</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">(</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF;">isfinite</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">.(z0</span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">.</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">gradient))</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">    forward_converged </span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">=</span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;"> !</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF;">isnan</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">(</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF;">_from_usable_point</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">(z0</span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">.</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">energy, z0</span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">.</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">logdensity, finite_gradient)) </span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">&amp;&amp;</span></span>
<span class="line"><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF;">        integrate!</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">(z; step_size, n_steps, max_iterations, tolerance)</span></span>
<span class="line"><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">    if</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;"> forward_converged</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">        proposal </span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">=</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF;"> copy</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">(z)</span></span>
<span class="line"><span style="--shiki-light:#62687b;--shiki-dark:#818e99;">        # The exact map is an involution up to the sign of the momentum. Check</span></span>
<span class="line"><span style="--shiki-light:#62687b;--shiki-dark:#818e99;">        # that integrating back from the proposal recovers the start.</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">        z</span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">.</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">momentum </span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">=</span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;"> .-</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">z</span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">.</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">momentum</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">        reverse_converged </span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">=</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF;"> integrate!</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">(z; step_size, n_steps, max_iterations, tolerance)</span></span>
<span class="line"><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">        if</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;"> reverse_converged</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">            reverse_error </span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">=</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF;"> max</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">(</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF;">maximum</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">(</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF;">abs</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">.(z</span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">.</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">position </span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">.-</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;"> z0</span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">.</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">position)), </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF;">maximum</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">(</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF;">abs</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">.(z</span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">.</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">momentum </span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">.+</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;"> z0</span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">.</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">momentum)))</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">            reversible </span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">=</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;"> reverse_error </span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">&lt;=</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;"> reverse_tolerance</span></span>
<span class="line"><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">        end</span></span>
<span class="line"><span style="--shiki-light:#62687b;--shiki-dark:#818e99;">        # The check keeps the balance between two positions. A start at -Inf has no probability to balance, and the way</span></span>
<span class="line"><span style="--shiki-light:#62687b;--shiki-dark:#818e99;">        # back stops there, so a chain leaves it without the check.</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">        comparable </span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">=</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;"> reversible </span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">|</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;"> (z0</span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">.</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">logdensity </span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">==</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF;"> oftype</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">(z0</span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">.</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">logdensity, </span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">-</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF;">Inf</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">))</span></span>
<span class="line"><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">        if</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;"> comparable</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">            energy_change </span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">=</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;"> z0</span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">.</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">energy </span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">-</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;"> proposal</span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">.</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">energy</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">            log_acceptance </span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">=</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF;"> _proposal_log_acceptance</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">(energy_change, proposal</span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">.</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">logdensity)</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">            accepted </span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">=</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF;"> log</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">(uniform) </span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">&lt;</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;"> log_acceptance</span></span>
<span class="line"><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">        end</span></span>
<span class="line"><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">    end</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">    accepted </span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">?</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF;"> copy!</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">(z, proposal) </span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">:</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF;"> copy!</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">(z, z0)</span></span>
<span class="line"><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">    return</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;"> accepted, log_acceptance, forward_converged, reverse_converged, reverse_error, reversible</span></span>
<span class="line"><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">end</span></span></code></pre></div><details class="kernel-full-source"><summary>Complete geometry, implicit integrator and transition</summary><a href="/ReactiveKernelMethods.jl/dev/files/src/riemannian.jl" download="riemannian.jl">Download riemannian.jl</a><pre tabindex="0" aria-label="riemannian.jl"><code>using LinearAlgebra: diag, diagm
using ReactiveKernels: rk_cholesky_lower

# G = L*L&#39;, hence G⁻¹ = L⁻ᵀ*L⁻¹. These quantities change only with position.
@kernel _riemannian_metric_terms(metric) = begin
    lower = rk_cholesky_lower(metric)
    inverse_factor = lower \\ diagm(one.(diag(metric)))
    # Keep the sampler&#39;s scalar precision at the boundary of the factorization.
    factor = oftype.(metric, lower)
    precision = oftype.(metric, transpose(inverse_factor) * inverse_factor)
    log_volume = oftype(metric[1,1], sum(log.(diag(lower))))
end

# For v = G⁻¹p, the kth kinetic derivative is
# tr[(G⁻¹ - vv&#39;) ∂G/∂qₖ]/2. Each column of derivatives is vec(∂G/∂qₖ).
@kernel _riemannian_position_derivative(gradient, precision, velocity, metric_jacobian) = begin
    derivatives = reshape(metric_jacobian, length(velocity)^2, length(velocity))
    vvT = velocity * transpose(velocity)
    derivative = (transpose(derivatives) * vec(precision .- vvT)) ./ 2 .- gradient
end

# A point of H(q, p) = -logdensity(q) + log det G(q) / 2 + p&#39; G(q)⁻¹ p / 2.
@kernel riemannian_phasepoint(position, momentum, control, value_and_gradient, metric_and_jacobian,
        metric_only, factorize, position_derivative) = begin
    logdensity, gradient = value_and_gradient(position, control)
    metric, metric_jacobian = metric_and_jacobian(position, control)
    @recipe metric = metric_only(position, control)
    factor, precision, log_volume = factorize(metric)
    velocity = precision * momentum
    energy = -logdensity + log_volume + dot(momentum, velocity) / 2
    dH_dq = position_derivative(gradient, precision, velocity, metric_jacobian)
end

# Girolami &amp; Calderhead (2011), equations (16)-(18). Each implicit equation is
# solved by fixed-point iteration on z. Returns whether both solves converged.
@kernel generalized_leapfrog!(z; step_size, max_iterations, tolerance) = begin
    half_step = step_size / 2
    q0, p0 = z.position, z.momentum
    # p = p0 - ε/2 ∂H/∂q(q0, p)
    converged = false
    for _ in 0:max_iterations
        p = p0 .- half_step .* z.dH_dq
        residual = maximum(abs.(p .- z.momentum))
        isnan(residual) &amp;&amp; return false
        converged = residual &lt;= tolerance
        converged &amp;&amp; break
        z.momentum = p
    end
    converged || return false
    # q = q0 + ε/2 (∂H/∂p(q0, p) + ∂H/∂p(q, p))
    v0 = z.velocity
    converged = false
    for _ in 0:max_iterations
        q = q0 .+ half_step .* (v0 .+ z.velocity)
        residual = maximum(abs.(q .- z.position))
        isnan(residual) &amp;&amp; return false
        converged = residual &lt;= tolerance
        converged &amp;&amp; break
        z.position = q
    end
    converged || return false
    z.momentum = z.momentum .- half_step .* z.dH_dq
    return isfinite(z.logdensity) &amp; all(isfinite.(z.momentum))
end

@kernel integrate!(z; step_size, n_steps, max_iterations, tolerance) = begin
    for _ in 1:n_steps
        generalized_leapfrog!(z; step_size, max_iterations, tolerance) || return false
    end
    return true
end

@kernel riemannian_hmc!(z; noise, uniform, step_size, n_steps, max_iterations, tolerance, reverse_tolerance) = begin
    z.momentum = z.factor * noise
    z0 = copy(z)
    accepted, reversible, reverse_converged = false, false, false
    log_acceptance, reverse_error = oftype(step_size, -Inf), oftype(step_size, Inf)
    finite_gradient = all(isfinite.(z0.gradient))
    forward_converged = !isnan(_from_usable_point(z0.energy, z0.logdensity, finite_gradient)) &amp;&amp;
        integrate!(z; step_size, n_steps, max_iterations, tolerance)
    if forward_converged
        proposal = copy(z)
        # The exact map is an involution up to the sign of the momentum. Check
        # that integrating back from the proposal recovers the start.
        z.momentum = .-z.momentum
        reverse_converged = integrate!(z; step_size, n_steps, max_iterations, tolerance)
        if reverse_converged
            reverse_error = max(maximum(abs.(z.position .- z0.position)), maximum(abs.(z.momentum .+ z0.momentum)))
            reversible = reverse_error &lt;= reverse_tolerance
        end
        # The check keeps the balance between two positions. A start at -Inf has no probability to balance, and the way
        # back stops there, so a chain leaves it without the check.
        comparable = reversible | (z0.logdensity == oftype(z0.logdensity, -Inf))
        if comparable
            energy_change = z0.energy - proposal.energy
            log_acceptance = _proposal_log_acceptance(energy_change, proposal.logdensity)
            accepted = log(uniform) &lt; log_acceptance
        end
    end
    accepted ? copy!(z, proposal) : copy!(z, z0)
    return accepted, log_acceptance, forward_converged, reverse_converged, reverse_error, reversible
end

# The routines of this method that a binding may replace, each under the name
# by which the method&#39;s text calls it (\`bindings\`, kernel_extensions.jl).
# \`generalized_leapfrog!(z; step_size, max_iterations, tolerance)\` takes one
# step on the phase point \`z\` and returns whether its solves converged. The
# routine bound in its place reads \`z\` and its arguments, writes of \`z\` what
# the standard step writes, and calls the standard step as \`next\`.
const _RIEMANNIAN_OPEN = (; generalized_leapfrog!)

function _riemannian_replaced(bindings::NamedTuple)
    open = join((&quot;\`$n\`&quot; for n in keys(_RIEMANNIAN_OPEN)), &quot;, &quot;)
    for (name, routine) in pairs(bindings)
        haskey(_RIEMANNIAN_OPEN, name) || throw(ArgumentError(
            &quot;\`riemannian_hmc\` takes no binding \`$name\`: a binding replaces a routine of the method, and those are $open&quot;))
        routine isa _KernelRoutine || throw(ArgumentError(
            &quot;the binding \`$name\` of \`riemannian_hmc\` is a \`$(typeof(routine))\`. It replaces a routine of the method, &quot; *
            &quot;so it is one itself, as in \`@kernel my_step!(z; step_size, max_iterations, tolerance) = begin ... end\`&quot;))
    end
    NamedTuple{keys(bindings)}(map(name -&gt; _bound_layer(name, bindings[name], _RIEMANNIAN_OPEN[name]), keys(bindings)))
end

&quot;&quot;&quot;
    riemannian_hmc(value_and_gradient, metric_and_jacobian; position, noise, uniform,
                   step_size, n_steps, control=(), metric_only=nothing, max_iterations=50,
                   tolerance=32eps(eltype(position)), reverse_tolerance=..., bindings=(;))

One Riemannian HMC transition with a dense position-dependent mass matrix.
The target returns \`(logdensity, gradient)\`. The metric returns \`(G, dG)\`
with \`dG[i,j,k] = ∂G[i,j]/∂position[k]\`. Both callbacks take
\`(position, control)\`; G must be symmetric positive definite throughout the
integrator&#39;s domain. For ordinary Julia callables, bind JAX implementations
under \`value_and_gradient\` and \`metric_and_jacobian\`. Supply an optional
\`metric_only(position, control)\` returning the same G to skip constructing
the Jacobian at trial positions. Bind it under \`metric_only\` in JAX.

Supply fresh standard-normal \`noise\` and an independent \`uniform\` in [0,1)
for each transition, or call \`run!(sampler, rng)\` or \`transition!(prepared, rng)\`.
The emitted method computes the momentum as \`cholesky(G).L * noise\`.
Its two implicit equations use absolute maximum-coordinate residuals.
A solve that exhausts its iteration budget above tolerance rejects the
proposal. A backward trajectory must reconstruct the initial position and
negated momentum to within \`reverse_tolerance\`. Both tolerances are numerical
approximations to the reversible, volume-preserving implicit map.

The returned position, log density, gradient and unflipped momentum describe
the accepted phase point (the starting point after rejection). Diagnostics
include convergence in both directions, reconstruction error, and the log
acceptance probability. See Girolami &amp; Calderhead (2011), generalized leapfrog.

A trajectory stops, and its proposal is refused, at the first position whose
log density is not finite. A start whose log density is NaN or \`Inf\`, or whose
gradient is not finite, is refused with an \`ArgumentError\`, since the chain
would never leave it. A start at \`-Inf\` is left with the first trajectory whose
solves all converge and whose positions all have a finite log density. The
reversal check is not asked there: the way back stops where it meets \`-Inf\`
again, and leaves \`reverse_converged\` and \`reversible\` at \`false\` for a proposal
that is taken.

\`bindings=(; generalized_leapfrog! = my_step!)\` puts a routine in place of the implicit step (manual:
&quot;Adding code to a sampler&quot;). The routine takes \`(z; step_size, max_iterations, tolerance)\` and calls the
step it replaces as \`next\`. It reads its arguments and what they hold, and writes of the phase point
what the standard step writes.
&quot;&quot;&quot;
Base.@nospecializeinfer function riemannian_hmc(@nospecialize(value_and_gradient), @nospecialize(metric_and_jacobian);
        position::AbstractVector{T}, noise=nothing, uniform=nothing, step_size, n_steps::Integer,
        control=(), @nospecialize(metric_only=nothing), max_iterations::Integer=50, tolerance=32eps(eltype(position)),
        reverse_tolerance=16 * tolerance, cached=nothing,
        bindings::NamedTuple=(;)) where {T&lt;:Union{Float32,Float64}}
    # The two functions and \`metric_only\` are of a type of their own for every
    # target, so the builder takes them as \`@nospecialize\` and Julia compiles
    # its text once (the rule at the head of \`src/bindings.jl\`,
    # \`test/builder_new_target.jl\`). \`metric_only\` comes by keyword, so the
    # method that sorts the keywords of a call is still made for its type.
    # \`bindings\` replaces routines of \`_RIEMANNIAN_OPEN\`.
    replaced = _riemannian_replaced(bindings)
    q = Vector{T}(position)
    d = length(q)
    d &gt; 0 || throw(ArgumentError(&quot;Riemannian HMC requires a nonempty position&quot;))
    draws, random_inputs = _initial_variates(q, :noise, noise, uniform)
    h, tol, revtol = T(step_size), T(tolerance), T(reverse_tolerance)
    isfinite(h) &amp;&amp; h &gt; 0 || throw(ArgumentError(&quot;step_size must be positive and finite&quot;))
    n_steps &gt;= 0 &amp;&amp; max_iterations &gt;= 1 || throw(ArgumentError(&quot;invalid step or solver iteration count&quot;))
    _check_solver_tolerance(tol)
    _check_solver_tolerance(revtol)
    cache = _target_cache(q, cached)
    _check_cached(cache)
    entry = (; position=q, control, draws..., step_size=h, n_steps=Int(n_steps),
        max_iterations=Int(max_iterations), tolerance=tol, reverse_tolerance=revtol, cache...)
    v, matrix = isnothing(noise) ? draws.noise : zero(q), zeros(T,d,d)
    hints = (; logdensity=zero(T), gradient=v, metric=matrix, metric_jacobian=zeros(T,d,d,d),
        factor=matrix, precision=matrix, log_volume=zero(T), dH_dq=v)
    V, M = Vector{T}, Matrix{T}
    target = _sampler_binding(:value_and_gradient, value_and_gradient)
    # The kernels under their names, in this order: the four of the method, then
    # \`metric_only\` where it is given, then the routines that replace one of the
    # method&#39;s. They are gathered as two lists and made into one named tuple,
    # since \`(; bindings..., name=kernel)\` is a \`merge\` that Julia compiles for
    # the type of each new target. No name of \`replaced\` is one of the others.
    names = Symbol[:value_and_gradient, :metric_and_jacobian, :factorize, :position_derivative]
    kernels = Any[target,
        _sampler_binding(:metric_and_jacobian, metric_and_jacobian),
        PureKernel(_riemannian_metric_terms; have=(:metric,),
            want=(:factor,:precision,:log_volume), types=(metric=M,)),
        PureKernel(_riemannian_position_derivative;
            have=(:gradient,:precision,:velocity,:metric_jacobian), want=:derivative,
            types=(gradient=V,precision=M,velocity=V,metric_jacobian=Array{T,3}))]
    if !isnothing(metric_only)
        push!(names, :metric_only)
        push!(kernels, _sampler_binding(:metric_only, metric_only))
    end
    for name in keys(replaced)
        push!(names, name)
        push!(kernels, replaced[name])
    end
    bindings = NamedTuple{(names...,)}((kernels...,))
    outputs = (:position,:logdensity,:gradient,:momentum,:accepted,:log_acceptance,
        :forward_converged,:reverse_converged,:reverse_error,:reversible)
    _standard_transition(riemannian_phasepoint, riemannian_hmc!, entry, outputs, bindings, target; hints, random_inputs)
end
</code></pre></details></div><div data-backend-pane="julia" data-label="Generated Julia"><div class="language-julia" dir="ltr"><button title="Copy code" data-copied="Copied" class="copy"></button><span class="lang">julia</span><pre class="shiki shiki-themes github-light github-dark" style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;--shiki-light-bg:#fff;--shiki-dark-bg:#24292e;" tabindex="0" dir="ltr"><code><span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">    reverse_error </span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">=</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF;"> _julia_store!</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">(</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF;">nothing</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">, ws</span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">.</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">kernels</span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">.</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF;">compute_reverse_error</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">(position, z0_position, momentum, z0_momentum))</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">    reversible </span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">=</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;"> reverse_error </span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">&lt;=</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;"> reverse_tolerance</span></span>
<span class="line"><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">end</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">comparable </span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">=</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;"> reversible </span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">|</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;"> (z0_logdensity </span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">==</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF;"> oftype</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">(z0_logdensity, </span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">-</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF;">Inf</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">))</span></span>
<span class="line"><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">if</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;"> comparable</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">    proposal_log_volume </span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">=</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;"> proposal__joint16[</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF;">3</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">]</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">    proposal_velocity </span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">=</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;"> LinearAlgebra</span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">.</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF;">mul!</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">(proposal_velocity_buffer, proposal_precision, proposal_momentum)</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">    proposal_energy </span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">=</span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;"> -</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">proposal_logdensity </span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">+</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;"> proposal_log_volume </span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">+</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF;"> dot</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">(proposal_momentum, proposal_velocity) </span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">/</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF;"> 2</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">    energy_change </span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">=</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;"> energy </span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">-</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;"> proposal_energy</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">    log_acceptance </span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">=</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF;"> ifelse</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">(</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF;">isnan</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">(energy_change) </span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">|</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;"> (proposal_logdensity </span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">==</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF;"> oftype</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">(proposal_logdensity, </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF;">Inf</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">)), </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF;">oftype</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">(energy_change, </span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">-</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF;">Inf</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">), </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF;">min</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">(</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF;">zero</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">(energy_change), energy_change))</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">    accepted </span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">=</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF;"> log</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">(uniform) </span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">&lt;</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;"> log_acceptance</span></span></code></pre></div><details class="kernel-full-source"><summary>Complete generated Julia transition</summary><a href="/ReactiveKernelMethods.jl/dev/files/generated/samplers/julia/riemannian.jl" download="riemannian.jl">Download riemannian.jl</a><pre tabindex="0" aria-label="riemannian.jl"><code>((ws, out, oracle, args)-&gt;begin
        local returned_4, half_step_2, q0_2, p0_2, converged_2, count_4, index_4, more_4, p_2, residual_2, condition3, result_3, v0_2, count_2_3, index_2_3, more_2_3, q_2, condition4
        local joint13_buffer = ws.banks.joint13_buffer
        local metric_buffer = ws.banks.metric_buffer
        local joint16_buffer = ws.banks.joint16_buffer
        local factor_buffer = ws.banks.factor_buffer
        local noise_buffer = ws.banks.noise_buffer
        local momentum_buffer = out[4]
        local precision_buffer = ws.banks.precision_buffer
        local velocity_buffer = ws.banks.velocity_buffer
        local z0_position_buffer = ws.banks.z0_position_buffer
        local z0_momentum_buffer = ws.banks.z0_momentum_buffer
        local z0_gradient_buffer = ws.banks.z0_gradient_buffer
        local gradient_buffer = out[3]
        local q0_buffer = ws.banks.q0_buffer
        local p0_buffer = ws.banks.p0_buffer
        local metric_jacobian_buffer = ws.banks.metric_jacobian_buffer
        local dH_dq_buffer = ws.banks.dH_dq_buffer
        local p_buffer = ws.banks.p_buffer
        local v0_buffer = ws.banks.v0_buffer
        local q_buffer = ws.banks.q_buffer
        local position_buffer = out[1]
        local joint12_buffer = ws.banks.joint12_buffer
        local proposal_position_buffer = ws.banks.proposal_position_buffer
        local proposal_momentum_buffer = ws.banks.proposal_momentum_buffer
        local proposal_gradient_buffer = ws.banks.proposal_gradient_buffer
        local proposal_precision_buffer = ws.banks.proposal_precision_buffer
        local proposal__joint16_buffer = ws.banks.proposal__joint16_buffer
        local q0_2_buffer = ws.banks.q0_2_buffer
        local p0_2_buffer = ws.banks.p0_2_buffer
        local p_2_buffer = ws.banks.p_2_buffer
        local v0_2_buffer = ws.banks.v0_2_buffer
        local q_2_buffer = ws.banks.q_2_buffer
        local proposal_velocity_buffer = ws.banks.proposal_velocity_buffer
        position = _julia_argument!(position_buffer, args[1])
        control = args[2]
        noise = _julia_argument!(noise_buffer, args[3])
        uniform = args[4]
        step_size = args[5]
        n_steps = args[6]
        max_iterations = args[7]
        tolerance = args[8]
        reverse_tolerance = args[9]
        logdensity = args[10]
        gradient = _julia_argument!(gradient_buffer, args[11])
        joint13 = _julia_store!(joint13_buffer, ws.kernels.metric_and_jacobian(position, control))
        metric = _julia_store!(metric_buffer, joint13[1])
        joint16 = _julia_store!(joint16_buffer, ws.kernels.compute_joint16(metric))
        factor = _julia_store!(factor_buffer, joint16[1])
        momentum = LinearAlgebra.mul!(momentum_buffer, factor, noise)
        precision = _julia_store!(precision_buffer, joint16[2])
        log_volume = joint16[3]
        velocity = LinearAlgebra.mul!(velocity_buffer, precision, momentum)
        energy = -logdensity + log_volume + dot(momentum, velocity) / 2
        (z0_position, z0_momentum, z0_logdensity, z0_gradient) = (_julia_store!(z0_position_buffer, position), _julia_store!(z0_momentum_buffer, momentum), logdensity, _julia_store!(z0_gradient_buffer, gradient))
        accepted = false
        reversible = false
        reverse_converged = false
        log_acceptance = oftype(step_size, -Inf)
        reverse_error = oftype(step_size, Inf)
        finite_gradient = _julia_store!(nothing, ws.kernels.compute_finite_gradient(gradient))
        holds = !(isnan(_from_usable_point(energy, logdensity, finite_gradient)))
        if holds
            returned = false
            index = 0
            more = index &lt; n_steps
            if more
                index = index + 1
                more = index &lt; n_steps
                returned_2 = false
                half_step = step_size / 2
                (q0, p0) = (_julia_store!(q0_buffer, position), _julia_store!(p0_buffer, momentum))
                converged = false
                count_2 = max(max_iterations + 1, 0)
                index_2 = 0
                more_2 = index_2 &lt; count_2
                if more_2
                    index_2 = index_2 + 1
                    metric_jacobian = _julia_store!(metric_jacobian_buffer, joint13[2])
                    dH_dq = _julia_store!(dH_dq_buffer, ws.kernels.compute_dH_dq(gradient, precision, velocity, metric_jacobian))
                    p = (p_buffer .= momentum .- half_step .* dH_dq)
                    residual = _julia_store!(nothing, ws.kernels.compute_residual(p, momentum))
                    condition1 = isnan(residual)
                    if condition1
                        result = false
                        returned_2 = true
                        more_2 = false
                    else
                        converged = residual &lt;= tolerance
                        if converged
                            more_2 = false
                        end
                    end
                end
                if more_2
                    momentum = _julia_store!(momentum_buffer, p)
                    while true
                        more_2 = index_2 &lt; count_2
                        if more_2
                            index_2 = index_2 + 1
                            velocity = LinearAlgebra.mul!(velocity_buffer, precision, momentum)
                            metric_jacobian = _julia_store!(metric_jacobian_buffer, joint13[2])
                            dH_dq = _julia_store!(dH_dq_buffer, ws.kernels.compute_dH_dq(gradient, precision, velocity, metric_jacobian))
                            p = (p_buffer .= p0 .- half_step .* dH_dq)
                            residual = _julia_store!(nothing, ws.kernels.compute_residual(p, momentum))
                            condition1 = isnan(residual)
                            if condition1
                                result = false
                                returned_2 = true
                                more_2 = false
                            else
                                converged = residual &lt;= tolerance
                                if converged
                                    more_2 = false
                                end
                            end
                        end
                        more_2 || break
                        momentum = _julia_store!(momentum_buffer, p)
                    end
                end
                if returned_2
                else
                    if converged
                        v0 = _julia_store!(v0_buffer, velocity)
                        converged = false
                        count_2_2 = max(max_iterations + 1, 0)
                        index_2_2 = 0
                        more_2_2 = index_2_2 &lt; count_2_2
                        if more_2_2
                            index_2_2 = index_2_2 + 1
                            q = (q_buffer .= position .+ half_step .* (velocity .+ velocity))
                            residual = _julia_store!(nothing, ws.kernels.compute_residual_2(q, position))
                            condition2 = isnan(residual)
                            if condition2
                                result = false
                                returned_2 = true
                                more_2_2 = false
                            else
                                converged = residual &lt;= tolerance
                                if converged
                                    more_2_2 = false
                                end
                            end
                        end
                        if more_2_2
                            position = _julia_store!(position_buffer, q)
                            while true
                                more_2_2 = index_2_2 &lt; count_2_2
                                if more_2_2
                                    index_2_2 = index_2_2 + 1
                                    joint13 = _julia_store!(joint13_buffer, ws.kernels.metric_and_jacobian(position, control))
                                    metric = _julia_store!(metric_buffer, joint13[1])
                                    joint16 = _julia_store!(joint16_buffer, ws.kernels.compute_joint16(metric))
                                    precision = _julia_store!(precision_buffer, joint16[2])
                                    velocity = LinearAlgebra.mul!(velocity_buffer, precision, momentum)
                                    q = (q_buffer .= q0 .+ half_step .* (v0 .+ velocity))
                                    residual = _julia_store!(nothing, ws.kernels.compute_residual_2(q, position))
                                    condition2 = isnan(residual)
                                    if condition2
                                        result = false
                                        returned_2 = true
                                        more_2_2 = false
                                    else
                                        converged = residual &lt;= tolerance
                                        if converged
                                            more_2_2 = false
                                        end
                                    end
                                end
                                more_2_2 || break
                                position = _julia_store!(position_buffer, q)
                            end
                            if returned_2
                            else
                                if converged
                                    joint12 = _julia_store!(joint12_buffer, ws.kernels.value_and_gradient(position, control))
                                    gradient = _julia_store!(gradient_buffer, joint12[2])
                                    metric_jacobian = _julia_store!(metric_jacobian_buffer, joint13[2])
                                    dH_dq = _julia_store!(dH_dq_buffer, ws.kernels.compute_dH_dq(gradient, precision, velocity, metric_jacobian))
                                    momentum = (momentum_buffer .= momentum .- half_step .* dH_dq)
                                    logdensity = joint12[1]
                                    result = _julia_store!(nothing, ws.kernels.compute_result(logdensity, momentum))
                                else
                                    result = false
                                end
                            end
                        else
                            if returned_2
                            else
                                if converged
                                    metric_jacobian = _julia_store!(metric_jacobian_buffer, joint13[2])
                                    dH_dq = _julia_store!(dH_dq_buffer, ws.kernels.compute_dH_dq(gradient, precision, velocity, metric_jacobian))
                                    momentum = (momentum_buffer .= momentum .- half_step .* dH_dq)
                                    result = _julia_store!(nothing, ws.kernels.compute_result(logdensity, momentum))
                                else
                                    result = false
                                end
                            end
                        end
                    else
                        result = false
                    end
                end
                if result
                else
                    result_2 = false
                    returned = true
                    more = false
                end
                while true
                    more || break
                    index = index + 1
                    more = index &lt; n_steps
                    returned_2 = false
                    half_step = step_size / 2
                    (q0, p0) = (_julia_store!(q0_buffer, position), _julia_store!(p0_buffer, momentum))
                    converged = false
                    count_2 = max(max_iterations + 1, 0)
                    index_2 = 0
                    while true
                        more_2 = index_2 &lt; count_2
                        if more_2
                            index_2 = index_2 + 1
                            velocity = LinearAlgebra.mul!(velocity_buffer, precision, momentum)
                            metric_jacobian = _julia_store!(metric_jacobian_buffer, joint13[2])
                            dH_dq = _julia_store!(dH_dq_buffer, ws.kernels.compute_dH_dq(gradient, precision, velocity, metric_jacobian))
                            p = (p_buffer .= p0 .- half_step .* dH_dq)
                            residual = _julia_store!(nothing, ws.kernels.compute_residual(p, momentum))
                            condition1 = isnan(residual)
                            if condition1
                                result = false
                                returned_2 = true
                                more_2 = false
                            else
                                converged = residual &lt;= tolerance
                                if converged
                                    more_2 = false
                                end
                            end
                        end
                        more_2 || break
                        momentum = _julia_store!(momentum_buffer, p)
                    end
                    if returned_2
                    else
                        if converged
                            v0 = _julia_store!(v0_buffer, velocity)
                            converged = false
                            count_2_2 = max(max_iterations + 1, 0)
                            index_2_2 = 0
                            more_2_2 = index_2_2 &lt; count_2_2
                            if more_2_2
                                index_2_2 = index_2_2 + 1
                                q = (q_buffer .= position .+ half_step .* (velocity .+ velocity))
                                residual = _julia_store!(nothing, ws.kernels.compute_residual_2(q, position))
                                condition2 = isnan(residual)
                                if condition2
                                    result = false
                                    returned_2 = true
                                    more_2_2 = false
                                else
                                    converged = residual &lt;= tolerance
                                    if converged
                                        more_2_2 = false
                                    end
                                end
                            end
                            if more_2_2
                                position = _julia_store!(position_buffer, q)
                                while true
                                    more_2_2 = index_2_2 &lt; count_2_2
                                    if more_2_2
                                        index_2_2 = index_2_2 + 1
                                        joint13 = _julia_store!(joint13_buffer, ws.kernels.metric_and_jacobian(position, control))
                                        metric = _julia_store!(metric_buffer, joint13[1])
                                        joint16 = _julia_store!(joint16_buffer, ws.kernels.compute_joint16(metric))
                                        precision = _julia_store!(precision_buffer, joint16[2])
                                        velocity = LinearAlgebra.mul!(velocity_buffer, precision, momentum)
                                        q = (q_buffer .= q0 .+ half_step .* (v0 .+ velocity))
                                        residual = _julia_store!(nothing, ws.kernels.compute_residual_2(q, position))
                                        condition2 = isnan(residual)
                                        if condition2
                                            result = false
                                            returned_2 = true
                                            more_2_2 = false
                                        else
                                            converged = residual &lt;= tolerance
                                            if converged
                                                more_2_2 = false
                                            end
                                        end
                                    end
                                    more_2_2 || break
                                    position = _julia_store!(position_buffer, q)
                                end
                                if returned_2
                                else
                                    if converged
                                        joint12 = _julia_store!(joint12_buffer, ws.kernels.value_and_gradient(position, control))
                                        gradient = _julia_store!(gradient_buffer, joint12[2])
                                        metric_jacobian = _julia_store!(metric_jacobian_buffer, joint13[2])
                                        dH_dq = _julia_store!(dH_dq_buffer, ws.kernels.compute_dH_dq(gradient, precision, velocity, metric_jacobian))
                                        momentum = (momentum_buffer .= momentum .- half_step .* dH_dq)
                                        logdensity = joint12[1]
                                        result = _julia_store!(nothing, ws.kernels.compute_result(logdensity, momentum))
                                    else
                                        result = false
                                    end
                                end
                            else
                                if returned_2
                                else
                                    if converged
                                        metric_jacobian = _julia_store!(metric_jacobian_buffer, joint13[2])
                                        dH_dq = _julia_store!(dH_dq_buffer, ws.kernels.compute_dH_dq(gradient, precision, velocity, metric_jacobian))
                                        momentum = (momentum_buffer .= momentum .- half_step .* dH_dq)
                                        result = _julia_store!(nothing, ws.kernels.compute_result(logdensity, momentum))
                                    else
                                        result = false
                                    end
                                end
                            end
                        else
                            result = false
                        end
                    end
                    if result
                    else
                        result_2 = false
                        returned = true
                        more = false
                    end
                end
                if returned
                else
                    result_2 = true
                end
                forward_converged = result_2
                if result_2
                    (proposal_position, proposal_momentum, proposal_logdensity, proposal_gradient, proposal_precision, proposal__joint16) = (_julia_store!(proposal_position_buffer, position), _julia_store!(proposal_momentum_buffer, momentum), logdensity, _julia_store!(proposal_gradient_buffer, gradient), _julia_store!(proposal_precision_buffer, precision), _julia_store!(proposal__joint16_buffer, joint16))
                    momentum = (momentum_buffer .= (.-)(momentum))
                    returned_3 = false
                    index_3 = 0
                    more_3 = index_3 &lt; n_steps
                    while true
                        more_3 || break
                        index_3 = index_3 + 1
                        more_3 = index_3 &lt; n_steps
                        returned_4 = false
                        half_step_2 = step_size / 2
                        (q0_2, p0_2) = (_julia_store!(q0_2_buffer, position), _julia_store!(p0_2_buffer, momentum))
                        converged_2 = false
                        count_4 = max(max_iterations + 1, 0)
                        index_4 = 0
                        while true
                            more_4 = index_4 &lt; count_4
                            if more_4
                                index_4 = index_4 + 1
                                velocity = LinearAlgebra.mul!(velocity_buffer, precision, momentum)
                                metric_jacobian = _julia_store!(metric_jacobian_buffer, joint13[2])
                                dH_dq = _julia_store!(dH_dq_buffer, ws.kernels.compute_dH_dq(gradient, precision, velocity, metric_jacobian))
                                p_2 = (p_2_buffer .= p0_2 .- half_step_2 .* dH_dq)
                                residual_2 = _julia_store!(nothing, ws.kernels.compute_residual_2_2(p_2, momentum))
                                condition3 = isnan(residual_2)
                                if condition3
                                    result_3 = false
                                    returned_4 = true
                                    more_4 = false
                                else
                                    converged_2 = residual_2 &lt;= tolerance
                                    if converged_2
                                        more_4 = false
                                    end
                                end
                            end
                            more_4 || break
                            momentum = _julia_store!(momentum_buffer, p_2)
                        end
                        if returned_4
                        else
                            if converged_2
                                v0_2 = _julia_store!(v0_2_buffer, velocity)
                                converged_2 = false
                                count_2_3 = max(max_iterations + 1, 0)
                                index_2_3 = 0
                                more_2_3 = index_2_3 &lt; count_2_3
                                if more_2_3
                                    index_2_3 = index_2_3 + 1
                                    q_2 = (q_2_buffer .= position .+ half_step_2 .* (velocity .+ velocity))
                                    residual_2 = _julia_store!(nothing, ws.kernels.compute_residual_2_3(q_2, position))
                                    condition4 = isnan(residual_2)
                                    if condition4
                                        result_3 = false
                                        returned_4 = true
                                        more_2_3 = false
                                    else
                                        converged_2 = residual_2 &lt;= tolerance
                                        if converged_2
                                            more_2_3 = false
                                        end
                                    end
                                end
                                if more_2_3
                                    position = _julia_store!(position_buffer, q_2)
                                    while true
                                        more_2_3 = index_2_3 &lt; count_2_3
                                        if more_2_3
                                            index_2_3 = index_2_3 + 1
                                            joint13 = _julia_store!(joint13_buffer, ws.kernels.metric_and_jacobian(position, control))
                                            metric = _julia_store!(metric_buffer, joint13[1])
                                            joint16 = _julia_store!(joint16_buffer, ws.kernels.compute_joint16(metric))
                                            precision = _julia_store!(precision_buffer, joint16[2])
                                            velocity = LinearAlgebra.mul!(velocity_buffer, precision, momentum)
                                            q_2 = (q_2_buffer .= q0_2 .+ half_step_2 .* (v0_2 .+ velocity))
                                            residual_2 = _julia_store!(nothing, ws.kernels.compute_residual_2_3(q_2, position))
                                            condition4 = isnan(residual_2)
                                            if condition4
                                                result_3 = false
                                                returned_4 = true
                                                more_2_3 = false
                                            else
                                                converged_2 = residual_2 &lt;= tolerance
                                                if converged_2
                                                    more_2_3 = false
                                                end
                                            end
                                        end
                                        more_2_3 || break
                                        position = _julia_store!(position_buffer, q_2)
                                    end
                                    if returned_4
                                    else
                                        if converged_2
                                            joint12 = _julia_store!(joint12_buffer, ws.kernels.value_and_gradient(position, control))
                                            gradient = _julia_store!(gradient_buffer, joint12[2])
                                            metric_jacobian = _julia_store!(metric_jacobian_buffer, joint13[2])
                                            dH_dq = _julia_store!(dH_dq_buffer, ws.kernels.compute_dH_dq(gradient, precision, velocity, metric_jacobian))
                                            momentum = (momentum_buffer .= momentum .- half_step_2 .* dH_dq)
                                            logdensity = joint12[1]
                                            result_3 = _julia_store!(nothing, ws.kernels.compute_result_3(logdensity, momentum))
                                        else
                                            result_3 = false
                                        end
                                    end
                                else
                                    if returned_4
                                    else
                                        if converged_2
                                            metric_jacobian = _julia_store!(metric_jacobian_buffer, joint13[2])
                                            dH_dq = _julia_store!(dH_dq_buffer, ws.kernels.compute_dH_dq(gradient, precision, velocity, metric_jacobian))
                                            momentum = (momentum_buffer .= momentum .- half_step_2 .* dH_dq)
                                            result_3 = _julia_store!(nothing, ws.kernels.compute_result_3(logdensity, momentum))
                                        else
                                            result_3 = false
                                        end
                                    end
                                end
                            else
                                result_3 = false
                            end
                        end
                        if result_3
                        else
                            result_4 = false
                            returned_3 = true
                            more_3 = false
                        end
                    end
                    if returned_3
                    else
                        result_4 = true
                    end
                    reverse_converged = result_4
                    if result_4
                        reverse_error = _julia_store!(nothing, ws.kernels.compute_reverse_error(position, z0_position, momentum, z0_momentum))
                        reversible = reverse_error &lt;= reverse_tolerance
                    end
                    comparable = reversible | (z0_logdensity == oftype(z0_logdensity, -Inf))
                    if comparable
                        proposal_log_volume = proposal__joint16[3]
                        proposal_velocity = LinearAlgebra.mul!(proposal_velocity_buffer, proposal_precision, proposal_momentum)
                        proposal_energy = -proposal_logdensity + proposal_log_volume + dot(proposal_momentum, proposal_velocity) / 2
                        energy_change = energy - proposal_energy
                        log_acceptance = ifelse(isnan(energy_change) | (proposal_logdensity == oftype(proposal_logdensity, Inf)), oftype(energy_change, -Inf), min(zero(energy_change), energy_change))
                        accepted = log(uniform) &lt; log_acceptance
                    end
                end
            else
                result_2 = true
                forward_converged = result_2
                (proposal_position, proposal_momentum, proposal_logdensity, proposal_gradient) = (_julia_store!(proposal_position_buffer, position), _julia_store!(proposal_momentum_buffer, momentum), logdensity, _julia_store!(proposal_gradient_buffer, gradient))
                momentum = (momentum_buffer .= (.-)(momentum))
                returned_3 = false
                index_3 = 0
                more_3 = index_3 &lt; n_steps
                while true
                    more_3 || break
                    index_3 = index_3 + 1
                    more_3 = index_3 &lt; n_steps
                    returned_4 = false
                    half_step_2 = step_size / 2
                    (q0_2, p0_2) = (_julia_store!(q0_2_buffer, position), _julia_store!(p0_2_buffer, momentum))
                    converged_2 = false
                    count_4 = max(max_iterations + 1, 0)
                    index_4 = 0
                    while true
                        more_4 = index_4 &lt; count_4
                        if more_4
                            index_4 = index_4 + 1
                            velocity = LinearAlgebra.mul!(velocity_buffer, precision, momentum)
                            metric_jacobian = _julia_store!(metric_jacobian_buffer, joint13[2])
                            dH_dq = _julia_store!(dH_dq_buffer, ws.kernels.compute_dH_dq(gradient, precision, velocity, metric_jacobian))
                            p_2 = (p_2_buffer .= p0_2 .- half_step_2 .* dH_dq)
                            residual_2 = _julia_store!(nothing, ws.kernels.compute_residual_2_2(p_2, momentum))
                            condition3 = isnan(residual_2)
                            if condition3
                                result_3 = false
                                returned_4 = true
                                more_4 = false
                            else
                                converged_2 = residual_2 &lt;= tolerance
                                if converged_2
                                    more_4 = false
                                end
                            end
                        end
                        more_4 || break
                        momentum = _julia_store!(momentum_buffer, p_2)
                    end
                    if returned_4
                    else
                        if converged_2
                            v0_2 = _julia_store!(v0_2_buffer, velocity)
                            converged_2 = false
                            count_2_3 = max(max_iterations + 1, 0)
                            index_2_3 = 0
                            more_2_3 = index_2_3 &lt; count_2_3
                            if more_2_3
                                index_2_3 = index_2_3 + 1
                                q_2 = (q_2_buffer .= position .+ half_step_2 .* (velocity .+ velocity))
                                residual_2 = _julia_store!(nothing, ws.kernels.compute_residual_2_3(q_2, position))
                                condition4 = isnan(residual_2)
                                if condition4
                                    result_3 = false
                                    returned_4 = true
                                    more_2_3 = false
                                else
                                    converged_2 = residual_2 &lt;= tolerance
                                    if converged_2
                                        more_2_3 = false
                                    end
                                end
                            end
                            if more_2_3
                                position = _julia_store!(position_buffer, q_2)
                                while true
                                    more_2_3 = index_2_3 &lt; count_2_3
                                    if more_2_3
                                        index_2_3 = index_2_3 + 1
                                        joint13 = _julia_store!(joint13_buffer, ws.kernels.metric_and_jacobian(position, control))
                                        metric = _julia_store!(metric_buffer, joint13[1])
                                        joint16 = _julia_store!(joint16_buffer, ws.kernels.compute_joint16(metric))
                                        precision = _julia_store!(precision_buffer, joint16[2])
                                        velocity = LinearAlgebra.mul!(velocity_buffer, precision, momentum)
                                        q_2 = (q_2_buffer .= q0_2 .+ half_step_2 .* (v0_2 .+ velocity))
                                        residual_2 = _julia_store!(nothing, ws.kernels.compute_residual_2_3(q_2, position))
                                        condition4 = isnan(residual_2)
                                        if condition4
                                            result_3 = false
                                            returned_4 = true
                                            more_2_3 = false
                                        else
                                            converged_2 = residual_2 &lt;= tolerance
                                            if converged_2
                                                more_2_3 = false
                                            end
                                        end
                                    end
                                    more_2_3 || break
                                    position = _julia_store!(position_buffer, q_2)
                                end
                                if returned_4
                                else
                                    if converged_2
                                        joint12 = _julia_store!(joint12_buffer, ws.kernels.value_and_gradient(position, control))
                                        gradient = _julia_store!(gradient_buffer, joint12[2])
                                        metric_jacobian = _julia_store!(metric_jacobian_buffer, joint13[2])
                                        dH_dq = _julia_store!(dH_dq_buffer, ws.kernels.compute_dH_dq(gradient, precision, velocity, metric_jacobian))
                                        momentum = (momentum_buffer .= momentum .- half_step_2 .* dH_dq)
                                        logdensity = joint12[1]
                                        result_3 = _julia_store!(nothing, ws.kernels.compute_result_3(logdensity, momentum))
                                    else
                                        result_3 = false
                                    end
                                end
                            else
                                if returned_4
                                else
                                    if converged_2
                                        metric_jacobian = _julia_store!(metric_jacobian_buffer, joint13[2])
                                        dH_dq = _julia_store!(dH_dq_buffer, ws.kernels.compute_dH_dq(gradient, precision, velocity, metric_jacobian))
                                        momentum = (momentum_buffer .= momentum .- half_step_2 .* dH_dq)
                                        result_3 = _julia_store!(nothing, ws.kernels.compute_result_3(logdensity, momentum))
                                    else
                                        result_3 = false
                                    end
                                end
                            end
                        else
                            result_3 = false
                        end
                    end
                    if result_3
                    else
                        result_4 = false
                        returned_3 = true
                        more_3 = false
                    end
                end
                if returned_3
                else
                    result_4 = true
                end
                reverse_converged = result_4
                if result_4
                    reverse_error = _julia_store!(nothing, ws.kernels.compute_reverse_error(position, z0_position, momentum, z0_momentum))
                    reversible = reverse_error &lt;= reverse_tolerance
                end
                comparable = reversible | (z0_logdensity == oftype(z0_logdensity, -Inf))
                if comparable
                    energy_change = energy - energy
                    log_acceptance = ifelse(isnan(energy_change) | (proposal_logdensity == oftype(proposal_logdensity, Inf)), oftype(energy_change, -Inf), min(zero(energy_change), energy_change))
                    accepted = log(uniform) &lt; log_acceptance
                end
            end
        else
            forward_converged = holds
        end
        if accepted
            (position, momentum, logdensity, gradient) = (_julia_store!(position_buffer, proposal_position), _julia_store!(momentum_buffer, proposal_momentum), proposal_logdensity, _julia_store!(gradient_buffer, proposal_gradient))
        else
            (position, momentum, logdensity, gradient) = (_julia_store!(position_buffer, z0_position), _julia_store!(momentum_buffer, z0_momentum), z0_logdensity, _julia_store!(gradient_buffer, z0_gradient))
        end
        return _julia_outputs!(ws.outputs, out, (position, logdensity, gradient, momentum, accepted, log_acceptance, forward_converged, reverse_converged, reverse_error, reversible))
    end)
</code></pre></details></div><div data-backend-pane="jax" data-label="Generated JAX"><div class="language-python" dir="ltr"><button title="Copy code" data-copied="Copied" class="copy"></button><span class="lang">python</span><pre class="shiki shiki-themes github-light github-dark" style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;--shiki-light-bg:#fff;--shiki-dark-bg:#24292e;" tabindex="0" dir="ltr"><code><span class="line"><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">def</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0;"> when_comparable</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">():</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">    proposal_log_volume </span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">=</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;"> _kernel_log_volume(_record_input(proposal_joint16, ((</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF;">0</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">, </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF;">None</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">), (</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF;">1</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">, </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF;">None</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">), (</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF;">2</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">, </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF;">None</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">))))</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">    proposal_precision_array </span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">=</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;"> jnp.asarray(proposal_precision)</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">    proposal_momentum_2_array </span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">=</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;"> jnp.asarray(proposal_momentum_2)</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">    proposal_velocity </span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">=</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;"> proposal_precision_array </span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">@</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;"> proposal_momentum_2_array</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">    proposal_energy </span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">=</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;"> jnp.asarray(</span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">-</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">proposal_logdensity_2 </span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">+</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;"> proposal_log_volume </span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">+</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;"> jnp.vdot(proposal_momentum_2_array, proposal_velocity) </span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">/</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF;"> 2</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">, </span><span style="--shiki-light:#c13617;--shiki-dark:#FFAB70;">dtype</span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">=</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">jnp.float64)</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">    energy_change </span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">=</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;"> jnp.asarray(z0_energy </span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">-</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;"> proposal_energy, </span><span style="--shiki-light:#c13617;--shiki-dark:#FFAB70;">dtype</span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">=</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">jnp.float64)</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">    log_acceptance_2 </span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">=</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;"> _kernel_log_acceptance(energy_change, proposal_logdensity_2)</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">    accepted_2 </span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">=</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;"> _kernel_accepted(uniform, log_acceptance_2)</span></span></code></pre></div><details class="kernel-full-source"><summary>Complete generated JAX module</summary><a href="/ReactiveKernelMethods.jl/dev/files/generated/samplers/jax/riemannian.py" download="riemannian.py">Download riemannian.py</a><pre tabindex="0" aria-label="riemannian.py"><code># Generated by ReactiveKernelMethods. Do not edit.
from __future__ import annotations
from types import SimpleNamespace
from collections import namedtuple

BINDINGS = (&quot;metric_and_jacobian&quot;, &quot;value_and_gradient&quot;,)

def _check_bindings(names):
    unknown = sorted(set(names).difference(BINDINGS))
    if unknown:
        takes = &quot;, &quot;.join(map(repr, BINDINGS)) if BINDINGS else &quot;nothing: what it calls is inside it&quot;
        raise TypeError(&quot;bind() got &quot; + &quot;, &quot;.join(map(repr, unknown))
                        + &quot;, which this module does not take. It takes &quot; + takes)

def bind(**bindings):
    _check_bindings(bindings)
    import jax
    import jax.numpy as jnp
    from jax.experimental import checkify

    INPUTS = (&quot;position&quot;, &quot;control&quot;, &quot;noise&quot;, &quot;uniform&quot;, &quot;step_size&quot;, &quot;n_steps&quot;, &quot;max_iterations&quot;, &quot;tolerance&quot;, &quot;reverse_tolerance&quot;, &quot;logdensity&quot;, &quot;gradient&quot;,)
    OUTPUTS = (&quot;position&quot;, &quot;logdensity&quot;, &quot;gradient&quot;, &quot;momentum&quot;, &quot;accepted&quot;, &quot;log_acceptance&quot;, &quot;forward_converged&quot;, &quot;reverse_converged&quot;, &quot;reverse_error&quot;, &quot;reversible&quot;,)

    def transition(
        position, control, noise, uniform, step_size, n_steps, max_iterations, tolerance,
        reverse_tolerance, logdensity, gradient,
    ):
        if jnp.ndim(position) != 1 or jnp.shape(noise) != jnp.shape(position):
            raise ValueError(&#39;noise must be a vector matching position&#39;)
        if jnp.ndim(position) != 1 or jnp.shape(gradient) != jnp.shape(position):
            raise ValueError(&#39;gradient must be a vector matching position&#39;)
        result = jnp.zeros((), dtype=jnp.bool_)
        q = jnp.zeros_like(position)
        result_2 = jnp.zeros((), dtype=jnp.bool_)
        proposal_position = jnp.zeros_like(position)
        proposal_logdensity = jnp.zeros((), dtype=jnp.float64)
        proposal_gradient = jnp.zeros_like(gradient)
        result_3 = jnp.zeros((), dtype=jnp.bool_)
        q_2 = jnp.zeros_like(position)
        result_4 = jnp.zeros((), dtype=jnp.bool_)
        joint13 = callbacks.metric_and_jacobian(position, control)
        metric = _kernel_metric(_record_input(joint13, ((0, None), (1, None))))
        joint16 = _kernel__joint16(metric)
        factor = _kernel_factor(_record_input(joint16, ((0, None), (1, None), (2, None))))
        factor_array = jnp.asarray(factor)
        noise_array = jnp.asarray(noise)
        momentum = factor_array @ noise_array
        p = jnp.zeros_like(momentum)
        proposal_momentum = jnp.zeros_like(momentum)
        p_2 = jnp.zeros_like(momentum)
        precision = _kernel_precision(_record_input(joint16, ((0, None), (1, None), (2, None))))
        log_volume = _kernel_log_volume(_record_input(joint16, ((0, None), (1, None), (2, None))))
        precision_array = jnp.asarray(precision)
        velocity = precision_array @ momentum
        energy = jnp.asarray(-logdensity + log_volume + jnp.vdot(momentum, velocity) / 2, dtype=jnp.float64)
        (z0_position, z0_momentum, z0_logdensity, z0_gradient, z0_energy) = (position, momentum, logdensity, gradient, energy)
        accepted = jnp.asarray(False, dtype=jnp.bool_)
        reversible = jnp.asarray(False, dtype=jnp.bool_)
        reverse_converged = jnp.asarray(False, dtype=jnp.bool_)
        log_acceptance = jnp.asarray(-jnp.inf, dtype=jnp.float64)
        reverse_error = jnp.asarray(jnp.inf, dtype=jnp.float64)
        z0_gradient_array = jnp.asarray(z0_gradient)
        finite_gradient = jnp.asarray(jnp.all(jnp.isfinite(z0_gradient_array)), dtype=jnp.bool_)
        holds = _kernel_holds(z0_energy, z0_logdensity, finite_gradient)
        def when_holds():
            returned = _scalar_like(False, None)
            count = n_steps
            index = _scalar_like(0, None)
            more = jnp.asarray(index &lt; count, dtype=jnp.bool_)
            def when_more():
                index_5 = jnp.asarray(index + 1, dtype=jnp.int64)
                more_5 = jnp.asarray(index_5 &lt; count, dtype=jnp.bool_)
                returned_2 = _scalar_like(False, None)
                half_step = jnp.asarray(step_size / 2, dtype=jnp.float64)
                (q0, p0) = (position, momentum)
                converged = _scalar_like(False, None)
                count_2 = jnp.asarray(jnp.maximum(max_iterations + 1, 0), dtype=jnp.int64)
                index_2 = _scalar_like(0, None)
                more_2 = jnp.asarray(index_2 &lt; count_2, dtype=jnp.bool_)
                def when_more_2():
                    index_2_4 = jnp.asarray(index_2 + 1, dtype=jnp.int64)
                    metric_jacobian = _kernel_metric_jacobian(_record_input(joint13, ((0, None), (1, None))))
                    dH_dq = _kernel_dH_dq(gradient, precision, velocity, metric_jacobian)
                    dH_dq_array = jnp.asarray(dH_dq)
                    p_3 = p0 - half_step * dH_dq_array
                    residual = _kernel_residual(p_3, momentum)
                    condition1 = jnp.asarray(jnp.isnan(residual), dtype=jnp.bool_)
                    def when_condition1():
                        result_5 = _scalar_like(False, result)
                        returned_2_2 = _scalar_like(True, returned_2)
                        more_2_4 = _scalar_like(False, more_2)
                        return (returned_2_2, converged, more_2_4, result_5)
                    def unless_condition1():
                        converged_3 = jnp.asarray(residual &lt;= tolerance, dtype=jnp.bool_)
                        def when_converged():
                            more_2_5 = _scalar_like(False, more_2)
                            return (more_2_5,)
                        def unless_converged():
                            return (more_2,)
                        (more_2_6,) = jax.lax.cond(_boolean(converged_3), when_converged, unless_converged)
                        return (returned_2, converged_3, more_2_6, result)
                    (returned_2_3, converged_4, more_2_7, result_6) = jax.lax.cond(_boolean(condition1), when_condition1, unless_condition1)
                    return (returned_2_3, converged_4, index_2_4, more_2_7, p_3, result_6)
                def unless_more_2():
                    return (returned_2, converged, index_2, more_2, p, result)
                (returned_2, converged, index_2, more_2, p_4, result_7) = jax.lax.cond(_boolean(more_2), when_more_2, unless_more_2)
                def when_more_2_2():
                    momentum_2 = p_4
                    def test_more_2(carry):
                        (
                            more_2, velocity, momentum, returned_2, converged, index_2, p,
                            result,
                        ) = carry
                        more_2 = jnp.asarray(index_2 &lt; count_2, dtype=jnp.bool_)
                        def when_more_2_3():
                            index_2_5 = jnp.asarray(index_2 + 1, dtype=jnp.int64)
                            momentum_array = jnp.asarray(momentum)
                            velocity_2 = precision_array @ momentum_array
                            metric_jacobian = _kernel_metric_jacobian(_record_input(joint13, ((0, None), (1, None))))
                            dH_dq = _kernel_dH_dq(gradient, precision, velocity_2, metric_jacobian)
                            dH_dq_array_2 = jnp.asarray(dH_dq)
                            p_5 = p0 - half_step * dH_dq_array_2
                            residual = _kernel_residual(p_5, momentum)
                            condition1 = jnp.asarray(jnp.isnan(residual), dtype=jnp.bool_)
                            def when_condition1_2():
                                result_8 = _scalar_like(False, result)
                                returned_2_4 = _scalar_like(True, returned_2)
                                more_2_8 = _scalar_like(False, more_2)
                                return (returned_2_4, converged, more_2_8, result_8)
                            def unless_condition1_2():
                                converged_5 = jnp.asarray(residual &lt;= tolerance, dtype=jnp.bool_)
                                def when_converged_2():
                                    more_2_9 = _scalar_like(False, more_2)
                                    return (more_2_9,)
                                def unless_converged_2():
                                    return (more_2,)
                                (more_2_10,) = jax.lax.cond(_boolean(converged_5), when_converged_2, unless_converged_2)
                                return (returned_2, converged_5, more_2_10, result)
                            (returned_2_5, converged_6, more_2_11, result_9) = jax.lax.cond(_boolean(condition1), when_condition1_2, unless_condition1_2)
                            return (
                                velocity_2, returned_2_5, converged_6, index_2_5, more_2_11,
                                p_5, result_9,
                            )
                        def unless_more_2_2():
                            return (velocity, returned_2, converged, index_2, more_2, p, result)
                        (velocity, returned_2, converged, index_2, more_2, p, result) = jax.lax.cond(_boolean(more_2), when_more_2_3, unless_more_2_2)
                        return (
                            more_2, velocity, momentum, returned_2, converged, index_2, p,
                            result,
                        )
                    def advance_more_2(carry_2):
                        (
                            more_2, velocity, momentum, returned_2, converged, index_2, p,
                            result,
                        ) = carry_2
                        momentum = p
                        return test_more_2((
                            more_2, velocity, momentum, returned_2, converged, index_2, p,
                            result,
                        ))
                    (
                        more_2_12, velocity_3, momentum_2, returned_2_6, converged_7,
                        index_2_6, p_6, result_10,
                    ) = jax.lax.while_loop(lambda state: _boolean(state[0]), advance_more_2, test_more_2((
                        more_2, velocity, momentum_2, returned_2, converged, index_2, p_4,
                        result_7,
                    )))
                    return (velocity_3, momentum_2, returned_2_6, converged_7, p_6, result_10)
                def unless_more_2_3():
                    return (velocity, momentum, returned_2, converged, p_4, result_7)
                (velocity_4, momentum_3, returned_2, converged, p_4, result_7) = jax.lax.cond(_boolean(more_2), when_more_2_2, unless_more_2_3)
                def when_returned_2():
                    return (
                        position, logdensity, gradient, joint13, joint16, precision,
                        velocity_4, momentum_3, result_7, q,
                    )
                def unless_returned_2():
                    def when_converged_3():
                        v0 = velocity_4
                        converged_8 = _scalar_like(False, converged)
                        count_2_2 = jnp.asarray(jnp.maximum(max_iterations + 1, 0), dtype=jnp.int64)
                        index_2_2 = _scalar_like(0, None)
                        more_2_2 = jnp.asarray(index_2_2 &lt; count_2_2, dtype=jnp.bool_)
                        def when_more_2_2_2():
                            index_2_2_2 = jnp.asarray(index_2_2 + 1, dtype=jnp.int64)
                            q0_array = jnp.asarray(q0)
                            v0_array = jnp.asarray(v0)
                            velocity_4_array = jnp.asarray(velocity_4)
                            q_3 = q0_array + half_step * (v0_array + velocity_4_array)
                            residual = _kernel_residual_2(q_3, position)
                            condition2 = jnp.asarray(jnp.isnan(residual), dtype=jnp.bool_)
                            def when_condition2():
                                result_11 = _scalar_like(False, result_7)
                                returned_2_7 = _scalar_like(True, returned_2)
                                more_2_2_2 = _scalar_like(False, more_2_2)
                                return (returned_2_7, converged_8, result_11, more_2_2_2)
                            def unless_condition2():
                                converged_9 = jnp.asarray(residual &lt;= tolerance, dtype=jnp.bool_)
                                def when_converged_4():
                                    more_2_2_3 = _scalar_like(False, more_2_2)
                                    return (more_2_2_3,)
                                def unless_converged_3():
                                    return (more_2_2,)
                                (more_2_2_4,) = jax.lax.cond(_boolean(converged_9), when_converged_4, unless_converged_3)
                                return (returned_2, converged_9, result_7, more_2_2_4)
                            (returned_2_8, converged_10, result_12, more_2_2_5) = jax.lax.cond(_boolean(condition2), when_condition2, unless_condition2)
                            return (
                                returned_2_8, converged_10, result_12, index_2_2_2,
                                more_2_2_5, q_3,
                            )
                        def unless_more_2_2_2():
                            return (returned_2, converged_8, result_7, index_2_2, more_2_2, q)
                        (returned_2_9, converged_8, result_13, index_2_2, more_2_2, q_4) = jax.lax.cond(_boolean(more_2_2), when_more_2_2_2, unless_more_2_2_2)
                        def when_more_2_2_3():
                            position_2 = q_4
                            def test_more_2_2(carry_3):
                                (
                                    more_2_2, position, joint13, joint16, precision, velocity,
                                    returned_2, converged, result, index_2_2, q,
                                ) = carry_3
                                more_2_2 = jnp.asarray(index_2_2 &lt; count_2_2, dtype=jnp.bool_)
                                def when_more_2_2_4():
                                    index_2_2_3 = jnp.asarray(index_2_2 + 1, dtype=jnp.int64)
                                    joint13_2 = callbacks.metric_and_jacobian(position, control)
                                    metric_2 = _kernel_metric(_record_input(joint13_2, ((0, None), (1, None))))
                                    joint16_2 = _kernel__joint16(metric_2)
                                    precision_2 = _kernel_precision(
                                        _record_input(joint16_2, ((0, None), (1, None), (2, None))),
                                    )
                                    precision_2_array = jnp.asarray(precision_2)
                                    momentum_3_array = jnp.asarray(momentum_3)
                                    velocity_5 = precision_2_array @ momentum_3_array
                                    q0_array_2 = jnp.asarray(q0)
                                    v0_array_2 = jnp.asarray(v0)
                                    q_5 = q0_array_2 + half_step * (v0_array_2 + velocity_5)
                                    residual = _kernel_residual_2(q_5, position)
                                    condition2 = jnp.asarray(jnp.isnan(residual), dtype=jnp.bool_)
                                    def when_condition2_2():
                                        result_14 = _scalar_like(False, result)
                                        returned_2_10 = _scalar_like(True, returned_2)
                                        more_2_2_6 = _scalar_like(False, more_2_2)
                                        return (returned_2_10, converged, result_14, more_2_2_6)
                                    def unless_condition2_2():
                                        converged_11 = jnp.asarray(residual &lt;= tolerance, dtype=jnp.bool_)
                                        def when_converged_5():
                                            more_2_2_7 = _scalar_like(False, more_2_2)
                                            return (more_2_2_7,)
                                        def unless_converged_4():
                                            return (more_2_2,)
                                        (more_2_2_8,) = jax.lax.cond(_boolean(converged_11), when_converged_5, unless_converged_4)
                                        return (returned_2, converged_11, result, more_2_2_8)
                                    (returned_2_11, converged_12, result_15, more_2_2_9) = jax.lax.cond(_boolean(condition2), when_condition2_2, unless_condition2_2)
                                    return (
                                        joint13_2, joint16_2, precision_2, velocity_5,
                                        returned_2_11, converged_12, result_15, index_2_2_3,
                                        more_2_2_9, q_5,
                                    )
                                def unless_more_2_2_3():
                                    return (
                                        joint13, joint16, precision, velocity, returned_2,
                                        converged, result, index_2_2, more_2_2, q,
                                    )
                                (
                                    joint13, joint16, precision, velocity, returned_2,
                                    converged, result, index_2_2, more_2_2, q,
                                ) = jax.lax.cond(_boolean(more_2_2), when_more_2_2_4, unless_more_2_2_3)
                                return (
                                    more_2_2, position, joint13, joint16, precision, velocity,
                                    returned_2, converged, result, index_2_2, q,
                                )
                            def advance_more_2_2(carry_4):
                                (
                                    more_2_2, position, joint13, joint16, precision, velocity,
                                    returned_2, converged, result, index_2_2, q,
                                ) = carry_4
                                position = q
                                return test_more_2_2((
                                    more_2_2, position, joint13, joint16, precision, velocity,
                                    returned_2, converged, result, index_2_2, q,
                                ))
                            (
                                more_2_2_10, position_2, joint13_3, joint16_3, precision_3,
                                velocity_6, returned_2_12, converged_13, result_16,
                                index_2_2_4, q_6,
                            ) = jax.lax.while_loop(lambda state: _boolean(state[0]), advance_more_2_2, test_more_2_2((
                                more_2_2, position_2, joint13, joint16, precision, velocity_4,
                                returned_2_9, converged_8, result_13, index_2_2, q_4,
                            )))
                            def when_returned_2_2():
                                return (logdensity, gradient, momentum_3, result_16)
                            def unless_returned_2_2():
                                def when_converged_6():
                                    joint12 = _returned(callbacks.value_and_gradient(position_2, control), &quot;value_and_gradient&quot;, [(0, (&quot;result[0]&quot;, jnp.float64)), (1, None)])
                                    gradient_2 = _kernel_gradient(_record_input(joint12, ((0, None), (1, None))))
                                    metric_jacobian = _kernel_metric_jacobian(_record_input(joint13_3, ((0, None), (1, None))))
                                    dH_dq = _kernel_dH_dq(gradient_2, precision_3, velocity_6, metric_jacobian)
                                    momentum_3_array_2 = jnp.asarray(momentum_3)
                                    dH_dq_array_3 = jnp.asarray(dH_dq)
                                    momentum_4 = momentum_3_array_2 - half_step * dH_dq_array_3
                                    logdensity_2 = _kernel_logdensity(_record_input(joint12, ((0, None), (1, None))))
                                    result_17 = jnp.asarray(jnp.isfinite(logdensity_2) &amp; jnp.all(jnp.isfinite(momentum_4)), dtype=jnp.bool_)
                                    return (logdensity_2, gradient_2, momentum_4, result_17)
                                def unless_converged_5():
                                    result_18 = _scalar_like(False, result_16)
                                    return (logdensity, gradient, momentum_3, result_18)
                                (logdensity_3, gradient_3, momentum_5, result_19) = jax.lax.cond(_boolean(converged_13), when_converged_6, unless_converged_5)
                                return (logdensity_3, gradient_3, momentum_5, result_19)
                            (logdensity_4, gradient_4, momentum_6, result_16) = jax.lax.cond(_boolean(returned_2_12), when_returned_2_2, unless_returned_2_2)
                            return (
                                position_2, logdensity_4, gradient_4, joint13_3, joint16_3,
                                precision_3, velocity_6, momentum_6, result_16, q_6,
                            )
                        def unless_more_2_2_4():
                            def when_returned_2_3():
                                return (momentum_3, result_13)
                            def unless_returned_2_3():
                                def when_converged_7():
                                    metric_jacobian = _kernel_metric_jacobian(_record_input(joint13, ((0, None), (1, None))))
                                    dH_dq = _kernel_dH_dq(gradient, precision, velocity_4, metric_jacobian)
                                    momentum_3_array_3 = jnp.asarray(momentum_3)
                                    dH_dq_array_4 = jnp.asarray(dH_dq)
                                    momentum_7 = momentum_3_array_3 - half_step * dH_dq_array_4
                                    result_20 = jnp.asarray(jnp.isfinite(logdensity) &amp; jnp.all(jnp.isfinite(momentum_7)), dtype=jnp.bool_)
                                    return (momentum_7, result_20)
                                def unless_converged_6():
                                    result_21 = _scalar_like(False, result_13)
                                    return (momentum_3, result_21)
                                (momentum_8, result_22) = jax.lax.cond(_boolean(converged_8), when_converged_7, unless_converged_6)
                                return (momentum_8, result_22)
                            (momentum_9, result_23) = jax.lax.cond(_boolean(returned_2_9), when_returned_2_3, unless_returned_2_3)
                            return (
                                position, logdensity, gradient, joint13, joint16, precision,
                                velocity_4, momentum_9, result_23, q_4,
                            )
                        (
                            position_3, logdensity_5, gradient_5, joint13_4, joint16_4,
                            precision_4, velocity_7, momentum_10, result_13, q_4,
                        ) = jax.lax.cond(_boolean(more_2_2), when_more_2_2_3, unless_more_2_2_4)
                        return (
                            position_3, logdensity_5, gradient_5, joint13_4, joint16_4,
                            precision_4, velocity_7, momentum_10, result_13, q_4,
                        )
                    def unless_converged_7():
                        result_24 = _scalar_like(False, result_7)
                        return (
                            position, logdensity, gradient, joint13, joint16, precision,
                            velocity_4, momentum_3, result_24, q,
                        )
                    (
                        position_4, logdensity_6, gradient_6, joint13_5, joint16_5,
                        precision_5, velocity_8, momentum_11, result_25, q_7,
                    ) = jax.lax.cond(_boolean(converged), when_converged_3, unless_converged_7)
                    return (
                        position_4, logdensity_6, gradient_6, joint13_5, joint16_5,
                        precision_5, velocity_8, momentum_11, result_25, q_7,
                    )
                (
                    position_5, logdensity_7, gradient_7, joint13_6, joint16_6, precision_6,
                    velocity_4, momentum_3, result_7, q_8,
                ) = jax.lax.cond(_boolean(returned_2), when_returned_2, unless_returned_2)
                value = result_7
                def when_value():
                    return (returned, more_5, result_2)
                def unless_value():
                    result_2_2 = _scalar_like(False, result_2)
                    returned_5 = _scalar_like(True, returned)
                    more_6 = _scalar_like(False, more_5)
                    return (returned_5, more_6, result_2_2)
                (returned_6, more_5, result_2_3) = jax.lax.cond(_boolean(value), when_value, unless_value)
                def test_more(carry_5):
                    (
                        more, position, logdensity, gradient, joint13, joint16, precision,
                        velocity, momentum, returned, index, p, result, q, result_2,
                    ) = carry_5
                    return (
                        more, position, logdensity, gradient, joint13, joint16, precision,
                        velocity, momentum, returned, index, p, result, q, result_2,
                    )
                def advance_more(carry_6):
                    (
                        more, position, logdensity, gradient, joint13, joint16, precision,
                        velocity, momentum, returned, index, p, result, q, result_2,
                    ) = carry_6
                    index = jnp.asarray(index + 1, dtype=jnp.int64)
                    more = jnp.asarray(index &lt; count, dtype=jnp.bool_)
                    returned_2_13 = _scalar_like(False, returned_2)
                    half_step_3 = jnp.asarray(step_size / 2, dtype=jnp.float64)
                    (q0_3, p0_3) = (position, momentum)
                    converged_14 = _scalar_like(False, converged)
                    count_2_4 = jnp.asarray(jnp.maximum(max_iterations + 1, 0), dtype=jnp.int64)
                    index_2_7 = _scalar_like(0, index_2)
                    def test_more_2_3(carry_7):
                        (
                            more_2, velocity, momentum, returned_2, converged, index_2, p,
                            result,
                        ) = carry_7
                        more_2 = jnp.asarray(index_2 &lt; count_2_4, dtype=jnp.bool_)
                        def when_more_2_4():
                            index_2_8 = jnp.asarray(index_2 + 1, dtype=jnp.int64)
                            precision_array_2 = jnp.asarray(precision)
                            momentum_array_2 = jnp.asarray(momentum)
                            velocity_9 = precision_array_2 @ momentum_array_2
                            metric_jacobian = _kernel_metric_jacobian(_record_input(joint13, ((0, None), (1, None))))
                            dH_dq = _kernel_dH_dq(gradient, precision, velocity_9, metric_jacobian)
                            p0_3_array = jnp.asarray(p0_3)
                            dH_dq_array_5 = jnp.asarray(dH_dq)
                            p_7 = p0_3_array - half_step_3 * dH_dq_array_5
                            residual = _kernel_residual(p_7, momentum)
                            condition1 = jnp.asarray(jnp.isnan(residual), dtype=jnp.bool_)
                            def when_condition1_3():
                                result_26 = _scalar_like(False, result)
                                returned_2_14 = _scalar_like(True, returned_2)
                                more_2_13 = _scalar_like(False, more_2)
                                return (returned_2_14, converged, more_2_13, result_26)
                            def unless_condition1_3():
                                converged_15 = jnp.asarray(residual &lt;= tolerance, dtype=jnp.bool_)
                                def when_converged_8():
                                    more_2_14 = _scalar_like(False, more_2)
                                    return (more_2_14,)
                                def unless_converged_8():
                                    return (more_2,)
                                (more_2_15,) = jax.lax.cond(_boolean(converged_15), when_converged_8, unless_converged_8)
                                return (returned_2, converged_15, more_2_15, result)
                            (returned_2_15, converged_16, more_2_16, result_27) = jax.lax.cond(_boolean(condition1), when_condition1_3, unless_condition1_3)
                            return (
                                velocity_9, returned_2_15, converged_16, index_2_8, more_2_16,
                                p_7, result_27,
                            )
                        def unless_more_2_4():
                            return (velocity, returned_2, converged, index_2, more_2, p, result)
                        (velocity, returned_2, converged, index_2, more_2, p, result) = jax.lax.cond(_boolean(more_2), when_more_2_4, unless_more_2_4)
                        return (
                            more_2, velocity, momentum, returned_2, converged, index_2, p,
                            result,
                        )
                    def advance_more_2_3(carry_8):
                        (
                            more_2, velocity, momentum, returned_2, converged, index_2, p,
                            result,
                        ) = carry_8
                        momentum = p
                        return test_more_2_3((
                            more_2, velocity, momentum, returned_2, converged, index_2, p,
                            result,
                        ))
                    (
                        more_2_17, velocity, momentum, returned_2_13, converged_14, index_2_7,
                        p, result,
                    ) = jax.lax.while_loop(lambda state: _boolean(state[0]), advance_more_2_3, test_more_2_3((
                        more_2, velocity, momentum, returned_2_13, converged_14, index_2_7, p,
                        result,
                    )))
                    def when_returned_2_4():
                        return (
                            position, logdensity, gradient, joint13, joint16, precision,
                            velocity, momentum, result, q,
                        )
                    def unless_returned_2_4():
                        def when_converged_9():
                            v0 = velocity
                            converged_17 = _scalar_like(False, converged_14)
                            count_2_2 = jnp.asarray(jnp.maximum(max_iterations + 1, 0), dtype=jnp.int64)
                            index_2_2 = _scalar_like(0, None)
                            more_2_2 = jnp.asarray(index_2_2 &lt; count_2_2, dtype=jnp.bool_)
                            def when_more_2_2_5():
                                index_2_2_5 = jnp.asarray(index_2_2 + 1, dtype=jnp.int64)
                                q0_3_array = jnp.asarray(q0_3)
                                v0_array_3 = jnp.asarray(v0)
                                velocity_array = jnp.asarray(velocity)
                                q_9 = q0_3_array + half_step_3 * (v0_array_3 + velocity_array)
                                residual = _kernel_residual_2(q_9, position)
                                condition2 = jnp.asarray(jnp.isnan(residual), dtype=jnp.bool_)
                                def when_condition2_3():
                                    result_28 = _scalar_like(False, result)
                                    returned_2_16 = _scalar_like(True, returned_2_13)
                                    more_2_2_11 = _scalar_like(False, more_2_2)
                                    return (returned_2_16, converged_17, result_28, more_2_2_11)
                                def unless_condition2_3():
                                    converged_18 = jnp.asarray(residual &lt;= tolerance, dtype=jnp.bool_)
                                    def when_converged_10():
                                        more_2_2_12 = _scalar_like(False, more_2_2)
                                        return (more_2_2_12,)
                                    def unless_converged_9():
                                        return (more_2_2,)
                                    (more_2_2_13,) = jax.lax.cond(_boolean(converged_18), when_converged_10, unless_converged_9)
                                    return (returned_2_13, converged_18, result, more_2_2_13)
                                (returned_2_17, converged_19, result_29, more_2_2_14) = jax.lax.cond(_boolean(condition2), when_condition2_3, unless_condition2_3)
                                return (
                                    returned_2_17, converged_19, result_29, index_2_2_5,
                                    more_2_2_14, q_9,
                                )
                            def unless_more_2_2_5():
                                return (returned_2_13, converged_17, result, index_2_2, more_2_2, q)
                            (
                                returned_2_18, converged_17, result_30, index_2_2, more_2_2,
                                q_10,
                            ) = jax.lax.cond(_boolean(more_2_2), when_more_2_2_5, unless_more_2_2_5)
                            def when_more_2_2_6():
                                position_6 = q_10
                                def test_more_2_2_2(carry_9):
                                    (
                                        more_2_2, position, joint13, joint16, precision,
                                        velocity, returned_2, converged, result, index_2_2, q,
                                    ) = carry_9
                                    more_2_2 = jnp.asarray(index_2_2 &lt; count_2_2, dtype=jnp.bool_)
                                    def when_more_2_2_7():
                                        index_2_2_6 = jnp.asarray(index_2_2 + 1, dtype=jnp.int64)
                                        joint13_7 = callbacks.metric_and_jacobian(position, control)
                                        metric_3 = _kernel_metric(_record_input(joint13_7, ((0, None), (1, None))))
                                        joint16_7 = _kernel__joint16(metric_3)
                                        precision_7 = _kernel_precision(
                                            _record_input(joint16_7, ((0, None), (1, None), (2, None))),
                                        )
                                        precision_7_array = jnp.asarray(precision_7)
                                        momentum_array_3 = jnp.asarray(momentum)
                                        velocity_10 = precision_7_array @ momentum_array_3
                                        q0_3_array_2 = jnp.asarray(q0_3)
                                        v0_array_4 = jnp.asarray(v0)
                                        q_11 = q0_3_array_2 + half_step_3 * (v0_array_4 + velocity_10)
                                        residual = _kernel_residual_2(q_11, position)
                                        condition2 = jnp.asarray(jnp.isnan(residual), dtype=jnp.bool_)
                                        def when_condition2_4():
                                            result_31 = _scalar_like(False, result)
                                            returned_2_19 = _scalar_like(True, returned_2)
                                            more_2_2_15 = _scalar_like(False, more_2_2)
                                            return (returned_2_19, converged, result_31, more_2_2_15)
                                        def unless_condition2_4():
                                            converged_20 = jnp.asarray(residual &lt;= tolerance, dtype=jnp.bool_)
                                            def when_converged_11():
                                                more_2_2_16 = _scalar_like(False, more_2_2)
                                                return (more_2_2_16,)
                                            def unless_converged_10():
                                                return (more_2_2,)
                                            (more_2_2_17,) = jax.lax.cond(_boolean(converged_20), when_converged_11, unless_converged_10)
                                            return (returned_2, converged_20, result, more_2_2_17)
                                        (returned_2_20, converged_21, result_32, more_2_2_18) = jax.lax.cond(_boolean(condition2), when_condition2_4, unless_condition2_4)
                                        return (
                                            joint13_7, joint16_7, precision_7, velocity_10,
                                            returned_2_20, converged_21, result_32,
                                            index_2_2_6, more_2_2_18, q_11,
                                        )
                                    def unless_more_2_2_6():
                                        return (
                                            joint13, joint16, precision, velocity, returned_2,
                                            converged, result, index_2_2, more_2_2, q,
                                        )
                                    (
                                        joint13, joint16, precision, velocity, returned_2,
                                        converged, result, index_2_2, more_2_2, q,
                                    ) = jax.lax.cond(_boolean(more_2_2), when_more_2_2_7, unless_more_2_2_6)
                                    return (
                                        more_2_2, position, joint13, joint16, precision,
                                        velocity, returned_2, converged, result, index_2_2, q,
                                    )
                                def advance_more_2_2_2(carry_10):
                                    (
                                        more_2_2, position, joint13, joint16, precision,
                                        velocity, returned_2, converged, result, index_2_2, q,
                                    ) = carry_10
                                    position = q
                                    return test_more_2_2_2((
                                        more_2_2, position, joint13, joint16, precision,
                                        velocity, returned_2, converged, result, index_2_2, q,
                                    ))
                                (
                                    more_2_2_19, position_6, joint13_8, joint16_8,
                                    precision_8, velocity_11, returned_2_21, converged_22,
                                    result_33, index_2_2_7, q_12,
                                ) = jax.lax.while_loop(lambda state: _boolean(state[0]), advance_more_2_2_2, test_more_2_2_2((
                                    more_2_2, position_6, joint13, joint16, precision,
                                    velocity, returned_2_18, converged_17, result_30,
                                    index_2_2, q_10,
                                )))
                                def when_returned_2_5():
                                    return (logdensity, gradient, momentum, result_33)
                                def unless_returned_2_5():
                                    def when_converged_12():
                                        joint12 = _returned(callbacks.value_and_gradient(position_6, control), &quot;value_and_gradient&quot;, [(0, (&quot;result[0]&quot;, jnp.float64)), (1, None)])
                                        gradient_8 = _kernel_gradient(_record_input(joint12, ((0, None), (1, None))))
                                        metric_jacobian = _kernel_metric_jacobian(_record_input(joint13_8, ((0, None), (1, None))))
                                        dH_dq = _kernel_dH_dq(
                                            gradient_8, precision_8, velocity_11,
                                            metric_jacobian,
                                        )
                                        momentum_array_4 = jnp.asarray(momentum)
                                        dH_dq_array_6 = jnp.asarray(dH_dq)
                                        momentum_12 = momentum_array_4 - half_step_3 * dH_dq_array_6
                                        logdensity_8 = _kernel_logdensity(_record_input(joint12, ((0, None), (1, None))))
                                        result_34 = jnp.asarray(jnp.isfinite(logdensity_8) &amp; jnp.all(jnp.isfinite(momentum_12)), dtype=jnp.bool_)
                                        return (logdensity_8, gradient_8, momentum_12, result_34)
                                    def unless_converged_11():
                                        result_35 = _scalar_like(False, result_33)
                                        return (logdensity, gradient, momentum, result_35)
                                    (logdensity_9, gradient_9, momentum_13, result_36) = jax.lax.cond(_boolean(converged_22), when_converged_12, unless_converged_11)
                                    return (logdensity_9, gradient_9, momentum_13, result_36)
                                (logdensity_10, gradient_10, momentum_14, result_33) = jax.lax.cond(_boolean(returned_2_21), when_returned_2_5, unless_returned_2_5)
                                return (
                                    position_6, logdensity_10, gradient_10, joint13_8,
                                    joint16_8, precision_8, velocity_11, momentum_14,
                                    result_33, q_12,
                                )
                            def unless_more_2_2_7():
                                def when_returned_2_6():
                                    return (momentum, result_30)
                                def unless_returned_2_6():
                                    def when_converged_13():
                                        metric_jacobian = _kernel_metric_jacobian(_record_input(joint13, ((0, None), (1, None))))
                                        dH_dq = _kernel_dH_dq(gradient, precision, velocity, metric_jacobian)
                                        momentum_array_5 = jnp.asarray(momentum)
                                        dH_dq_array_7 = jnp.asarray(dH_dq)
                                        momentum_15 = momentum_array_5 - half_step_3 * dH_dq_array_7
                                        result_37 = jnp.asarray(jnp.isfinite(logdensity) &amp; jnp.all(jnp.isfinite(momentum_15)), dtype=jnp.bool_)
                                        return (momentum_15, result_37)
                                    def unless_converged_12():
                                        result_38 = _scalar_like(False, result_30)
                                        return (momentum, result_38)
                                    (momentum_16, result_39) = jax.lax.cond(_boolean(converged_17), when_converged_13, unless_converged_12)
                                    return (momentum_16, result_39)
                                (momentum_17, result_40) = jax.lax.cond(_boolean(returned_2_18), when_returned_2_6, unless_returned_2_6)
                                return (
                                    position, logdensity, gradient, joint13, joint16,
                                    precision, velocity, momentum_17, result_40, q_10,
                                )
                            (
                                position_7, logdensity_11, gradient_11, joint13_9, joint16_9,
                                precision_9, velocity_12, momentum_18, result_30, q_10,
                            ) = jax.lax.cond(_boolean(more_2_2), when_more_2_2_6, unless_more_2_2_7)
                            return (
                                position_7, logdensity_11, gradient_11, joint13_9, joint16_9,
                                precision_9, velocity_12, momentum_18, result_30, q_10,
                            )
                        def unless_converged_13():
                            result_41 = _scalar_like(False, result)
                            return (
                                position, logdensity, gradient, joint13, joint16, precision,
                                velocity, momentum, result_41, q,
                            )
                        (
                            position_8, logdensity_12, gradient_12, joint13_10, joint16_10,
                            precision_10, velocity_13, momentum_19, result_42, q_13,
                        ) = jax.lax.cond(_boolean(converged_14), when_converged_9, unless_converged_13)
                        return (
                            position_8, logdensity_12, gradient_12, joint13_10, joint16_10,
                            precision_10, velocity_13, momentum_19, result_42, q_13,
                        )
                    (
                        position, logdensity, gradient, joint13, joint16, precision, velocity,
                        momentum, result, q,
                    ) = jax.lax.cond(_boolean(returned_2_13), when_returned_2_4, unless_returned_2_4)
                    value_4 = result
                    def when_value_2():
                        return (returned, more, result_2)
                    def unless_value_2():
                        result_2_4 = _scalar_like(False, result_2)
                        returned_7 = _scalar_like(True, returned)
                        more_7 = _scalar_like(False, more)
                        return (returned_7, more_7, result_2_4)
                    (returned, more, result_2) = jax.lax.cond(_boolean(value_4), when_value_2, unless_value_2)
                    return test_more((
                        more, position, logdensity, gradient, joint13, joint16, precision,
                        velocity, momentum, returned, index, p, result, q, result_2,
                    ))
                (
                    more_5, position_5, logdensity_7, gradient_7, joint13_6, joint16_6,
                    precision_6, velocity_4, momentum_3, returned_6, index_5, p_4, result_7,
                    q_8, result_2_3,
                ) = jax.lax.while_loop(lambda state: _boolean(state[0]), advance_more, test_more((
                    more_5, position_5, logdensity_7, gradient_7, joint13_6, joint16_6,
                    precision_6, velocity_4, momentum_3, returned_6, index_5, p_4, result_7,
                    q_8, result_2_3,
                )))
                def when_returned():
                    return (result_2_3,)
                def unless_returned():
                    result_2_5 = _scalar_like(True, result_2_3)
                    return (result_2_5,)
                (result_2_3,) = jax.lax.cond(_boolean(returned_6), when_returned, unless_returned)
                value_2 = result_2_3
                holds_2 = value_2
                forward_converged = holds_2
                def when_forward_converged():
                    (
                        proposal_position_2, proposal_momentum_2, proposal_logdensity_2,
                        proposal_gradient_2, proposal_precision, proposal_joint16,
                    ) = (position_5, momentum_3, logdensity_7, gradient_7, precision_6, joint16_6)
                    momentum_3_array_4 = jnp.asarray(momentum_3)
                    momentum_20 = -momentum_3_array_4
                    returned_3 = _scalar_like(False, None)
                    count_3 = n_steps
                    index_3 = _scalar_like(0, None)
                    more_3 = jnp.asarray(index_3 &lt; count_3, dtype=jnp.bool_)
                    def test_more_3(carry_11):
                        (
                            more_3, position, logdensity, gradient, joint13, precision,
                            velocity, momentum, returned_3, index_3, p_2, result_3, q_2,
                            result_4,
                        ) = carry_11
                        return (
                            more_3, position, logdensity, gradient, joint13, precision,
                            velocity, momentum, returned_3, index_3, p_2, result_3, q_2,
                            result_4,
                        )
                    def advance_more_3(carry_12):
                        (
                            more_3, position, logdensity, gradient, joint13, precision,
                            velocity, momentum, returned_3, index_3, p_2, result_3, q_2,
                            result_4,
                        ) = carry_12
                        index_3 = jnp.asarray(index_3 + 1, dtype=jnp.int64)
                        more_3 = jnp.asarray(index_3 &lt; count_3, dtype=jnp.bool_)
                        returned_4 = _scalar_like(False, None)
                        half_step_2 = jnp.asarray(step_size / 2, dtype=jnp.float64)
                        (q0_2, p0_2) = (position, momentum)
                        converged_2 = _scalar_like(False, None)
                        count_4 = jnp.asarray(jnp.maximum(max_iterations + 1, 0), dtype=jnp.int64)
                        index_4 = _scalar_like(0, None)
                        def test_more_4(carry_13):
                            (
                                velocity, momentum, returned_4, converged_2, index_4, p_2,
                                result_3,
                            ) = carry_13
                            more_4 = jnp.asarray(index_4 &lt; count_4, dtype=jnp.bool_)
                            def when_more_4():
                                index_4_2 = jnp.asarray(index_4 + 1, dtype=jnp.int64)
                                precision_array_3 = jnp.asarray(precision)
                                momentum_array_6 = jnp.asarray(momentum)
                                velocity_14 = precision_array_3 @ momentum_array_6
                                metric_jacobian = _kernel_metric_jacobian(_record_input(joint13, ((0, None), (1, None))))
                                dH_dq = _kernel_dH_dq(gradient, precision, velocity_14, metric_jacobian)
                                p0_2_array = jnp.asarray(p0_2)
                                dH_dq_array_8 = jnp.asarray(dH_dq)
                                p_2_2 = p0_2_array - half_step_2 * dH_dq_array_8
                                residual_2 = _kernel_residual_3(p_2_2, momentum)
                                condition3 = jnp.asarray(jnp.isnan(residual_2), dtype=jnp.bool_)
                                def when_condition3():
                                    result_3_2 = _scalar_like(False, result_3)
                                    returned_4_2 = _scalar_like(True, returned_4)
                                    more_4_2 = _scalar_like(False, more_4)
                                    return (returned_4_2, converged_2, more_4_2, result_3_2)
                                def unless_condition3():
                                    converged_2_2 = jnp.asarray(residual_2 &lt;= tolerance, dtype=jnp.bool_)
                                    def when_converged_2_2():
                                        more_4_3 = _scalar_like(False, more_4)
                                        return (more_4_3,)
                                    def unless_converged_2_2():
                                        return (more_4,)
                                    (more_4_4,) = jax.lax.cond(_boolean(converged_2_2), when_converged_2_2, unless_converged_2_2)
                                    return (returned_4, converged_2_2, more_4_4, result_3)
                                (returned_4_3, converged_2_3, more_4_5, result_3_3) = jax.lax.cond(_boolean(condition3), when_condition3, unless_condition3)
                                return (
                                    velocity_14, returned_4_3, converged_2_3, index_4_2,
                                    more_4_5, p_2_2, result_3_3,
                                )
                            def unless_more_4():
                                return (
                                    velocity, returned_4, converged_2, index_4, more_4, p_2,
                                    result_3,
                                )
                            (
                                velocity, returned_4, converged_2, index_4, more_4, p_2,
                                result_3,
                            ) = jax.lax.cond(_boolean(more_4), when_more_4, unless_more_4)
                            return (
                                more_4, velocity, momentum, returned_4, converged_2, index_4,
                                p_2, result_3,
                            )
                        def advance_more_4(carry_14):
                            (
                                more_4, velocity, momentum, returned_4, converged_2, index_4,
                                p_2, result_3,
                            ) = carry_14
                            momentum = p_2
                            return test_more_4((
                                velocity, momentum, returned_4, converged_2, index_4, p_2,
                                result_3,
                            ))
                        (
                            more_4, velocity, momentum, returned_4, converged_2, index_4, p_2,
                            result_3,
                        ) = jax.lax.while_loop(lambda state: _boolean(state[0]), advance_more_4, test_more_4((velocity, momentum, returned_4, converged_2, index_4, p_2, result_3)))
                        def when_returned_4():
                            return (
                                position, logdensity, gradient, joint13, precision, velocity,
                                momentum, result_3, q_2,
                            )
                        def unless_returned_4():
                            def when_converged_2_3():
                                v0_2 = velocity
                                converged_2_4 = _scalar_like(False, converged_2)
                                count_2_3 = jnp.asarray(jnp.maximum(max_iterations + 1, 0), dtype=jnp.int64)
                                index_2_3 = _scalar_like(0, None)
                                more_2_3 = jnp.asarray(index_2_3 &lt; count_2_3, dtype=jnp.bool_)
                                def when_more_2_3_2():
                                    index_2_3_2 = jnp.asarray(index_2_3 + 1, dtype=jnp.int64)
                                    q0_2_array = jnp.asarray(q0_2)
                                    v0_2_array = jnp.asarray(v0_2)
                                    velocity_array_2 = jnp.asarray(velocity)
                                    q_2_2 = q0_2_array + half_step_2 * (v0_2_array + velocity_array_2)
                                    residual_2 = _kernel_residual_4(q_2_2, position)
                                    condition4 = jnp.asarray(jnp.isnan(residual_2), dtype=jnp.bool_)
                                    def when_condition4():
                                        result_3_4 = _scalar_like(False, result_3)
                                        returned_4_4 = _scalar_like(True, returned_4)
                                        more_2_3_2 = _scalar_like(False, more_2_3)
                                        return (returned_4_4, converged_2_4, result_3_4, more_2_3_2)
                                    def unless_condition4():
                                        converged_2_5 = jnp.asarray(residual_2 &lt;= tolerance, dtype=jnp.bool_)
                                        def when_converged_2_4():
                                            more_2_3_3 = _scalar_like(False, more_2_3)
                                            return (more_2_3_3,)
                                        def unless_converged_2_3():
                                            return (more_2_3,)
                                        (more_2_3_4,) = jax.lax.cond(_boolean(converged_2_5), when_converged_2_4, unless_converged_2_3)
                                        return (returned_4, converged_2_5, result_3, more_2_3_4)
                                    (returned_4_5, converged_2_6, result_3_5, more_2_3_5) = jax.lax.cond(_boolean(condition4), when_condition4, unless_condition4)
                                    return (
                                        returned_4_5, converged_2_6, result_3_5, index_2_3_2,
                                        more_2_3_5, q_2_2,
                                    )
                                def unless_more_2_3_2():
                                    return (
                                        returned_4, converged_2_4, result_3, index_2_3,
                                        more_2_3, q_2,
                                    )
                                (
                                    returned_4_6, converged_2_4, result_3_6, index_2_3,
                                    more_2_3, q_2_3,
                                ) = jax.lax.cond(_boolean(more_2_3), when_more_2_3_2, unless_more_2_3_2)
                                def when_more_2_3_3():
                                    position_9 = q_2_3
                                    def test_more_2_3_2(carry_15):
                                        (
                                            more_2_3, position, joint13, precision, velocity,
                                            returned_4, converged_2, result_3, index_2_3, q_2,
                                        ) = carry_15
                                        more_2_3 = jnp.asarray(index_2_3 &lt; count_2_3, dtype=jnp.bool_)
                                        def when_more_2_3_4():
                                            index_2_3_3 = jnp.asarray(index_2_3 + 1, dtype=jnp.int64)
                                            joint13_11 = callbacks.metric_and_jacobian(position, control)
                                            metric_4 = _kernel_metric(
                                                _record_input(joint13_11, ((0, None), (1, None))),
                                            )
                                            joint16_11 = _kernel__joint16(metric_4)
                                            precision_11 = _kernel_precision(
                                                _record_input(joint16_11, ((0, None), (1, None), (2, None))),
                                            )
                                            precision_11_array = jnp.asarray(precision_11)
                                            momentum_array_7 = jnp.asarray(momentum)
                                            velocity_15 = precision_11_array @ momentum_array_7
                                            q0_2_array_2 = jnp.asarray(q0_2)
                                            v0_2_array_2 = jnp.asarray(v0_2)
                                            q_2_4 = q0_2_array_2 + half_step_2 * (v0_2_array_2 + velocity_15)
                                            residual_2 = _kernel_residual_4(q_2_4, position)
                                            condition4 = jnp.asarray(jnp.isnan(residual_2), dtype=jnp.bool_)
                                            def when_condition4_2():
                                                result_3_7 = _scalar_like(False, result_3)
                                                returned_4_7 = _scalar_like(True, returned_4)
                                                more_2_3_6 = _scalar_like(False, more_2_3)
                                                return (
                                                    returned_4_7, converged_2, result_3_7,
                                                    more_2_3_6,
                                                )
                                            def unless_condition4_2():
                                                converged_2_7 = jnp.asarray(residual_2 &lt;= tolerance, dtype=jnp.bool_)
                                                def when_converged_2_5():
                                                    more_2_3_7 = _scalar_like(False, more_2_3)
                                                    return (more_2_3_7,)
                                                def unless_converged_2_4():
                                                    return (more_2_3,)
                                                (more_2_3_8,) = jax.lax.cond(_boolean(converged_2_7), when_converged_2_5, unless_converged_2_4)
                                                return (
                                                    returned_4, converged_2_7, result_3,
                                                    more_2_3_8,
                                                )
                                            (
                                                returned_4_8, converged_2_8, result_3_8,
                                                more_2_3_9,
                                            ) = jax.lax.cond(_boolean(condition4), when_condition4_2, unless_condition4_2)
                                            return (
                                                joint13_11, precision_11, velocity_15,
                                                returned_4_8, converged_2_8, result_3_8,
                                                index_2_3_3, more_2_3_9, q_2_4,
                                            )
                                        def unless_more_2_3_3():
                                            return (
                                                joint13, precision, velocity, returned_4,
                                                converged_2, result_3, index_2_3, more_2_3,
                                                q_2,
                                            )
                                        (
                                            joint13, precision, velocity, returned_4,
                                            converged_2, result_3, index_2_3, more_2_3, q_2,
                                        ) = jax.lax.cond(_boolean(more_2_3), when_more_2_3_4, unless_more_2_3_3)
                                        return (
                                            more_2_3, position, joint13, precision, velocity,
                                            returned_4, converged_2, result_3, index_2_3, q_2,
                                        )
                                    def advance_more_2_3_2(carry_16):
                                        (
                                            more_2_3, position, joint13, precision, velocity,
                                            returned_4, converged_2, result_3, index_2_3, q_2,
                                        ) = carry_16
                                        position = q_2
                                        return test_more_2_3_2((
                                            more_2_3, position, joint13, precision, velocity,
                                            returned_4, converged_2, result_3, index_2_3, q_2,
                                        ))
                                    (
                                        more_2_3_10, position_9, joint13_12, precision_12,
                                        velocity_16, returned_4_9, converged_2_9, result_3_9,
                                        index_2_3_4, q_2_5,
                                    ) = jax.lax.while_loop(lambda state: _boolean(state[0]), advance_more_2_3_2, test_more_2_3_2((
                                        more_2_3, position_9, joint13, precision, velocity,
                                        returned_4_6, converged_2_4, result_3_6, index_2_3,
                                        q_2_3,
                                    )))
                                    def when_returned_4_2():
                                        return (logdensity, gradient, momentum, result_3_9)
                                    def unless_returned_4_2():
                                        def when_converged_2_6():
                                            joint12 = _returned(callbacks.value_and_gradient(position_9, control), &quot;value_and_gradient&quot;, [(0, (&quot;result[0]&quot;, jnp.float64)), (1, None)])
                                            gradient_13 = _kernel_gradient(_record_input(joint12, ((0, None), (1, None))))
                                            metric_jacobian = _kernel_metric_jacobian(
                                                _record_input(joint13_12, ((0, None), (1, None))),
                                            )
                                            dH_dq = _kernel_dH_dq(
                                                gradient_13, precision_12, velocity_16,
                                                metric_jacobian,
                                            )
                                            momentum_array_8 = jnp.asarray(momentum)
                                            dH_dq_array_9 = jnp.asarray(dH_dq)
                                            momentum_21 = momentum_array_8 - half_step_2 * dH_dq_array_9
                                            logdensity_13 = _kernel_logdensity(_record_input(joint12, ((0, None), (1, None))))
                                            result_3_10 = jnp.asarray(jnp.isfinite(logdensity_13) &amp; jnp.all(jnp.isfinite(momentum_21)), dtype=jnp.bool_)
                                            return (
                                                logdensity_13, gradient_13, momentum_21,
                                                result_3_10,
                                            )
                                        def unless_converged_2_5():
                                            result_3_11 = _scalar_like(False, result_3_9)
                                            return (logdensity, gradient, momentum, result_3_11)
                                        (logdensity_14, gradient_14, momentum_22, result_3_12) = jax.lax.cond(_boolean(converged_2_9), when_converged_2_6, unless_converged_2_5)
                                        return (logdensity_14, gradient_14, momentum_22, result_3_12)
                                    (logdensity_15, gradient_15, momentum_23, result_3_9) = jax.lax.cond(_boolean(returned_4_9), when_returned_4_2, unless_returned_4_2)
                                    return (
                                        position_9, logdensity_15, gradient_15, joint13_12,
                                        precision_12, velocity_16, momentum_23, result_3_9,
                                        q_2_5,
                                    )
                                def unless_more_2_3_4():
                                    def when_returned_4_3():
                                        return (momentum, result_3_6)
                                    def unless_returned_4_3():
                                        def when_converged_2_7():
                                            metric_jacobian = _kernel_metric_jacobian(_record_input(joint13, ((0, None), (1, None))))
                                            dH_dq = _kernel_dH_dq(gradient, precision, velocity, metric_jacobian)
                                            momentum_array_9 = jnp.asarray(momentum)
                                            dH_dq_array_10 = jnp.asarray(dH_dq)
                                            momentum_24 = momentum_array_9 - half_step_2 * dH_dq_array_10
                                            result_3_13 = jnp.asarray(jnp.isfinite(logdensity) &amp; jnp.all(jnp.isfinite(momentum_24)), dtype=jnp.bool_)
                                            return (momentum_24, result_3_13)
                                        def unless_converged_2_6():
                                            result_3_14 = _scalar_like(False, result_3_6)
                                            return (momentum, result_3_14)
                                        (momentum_25, result_3_15) = jax.lax.cond(_boolean(converged_2_4), when_converged_2_7, unless_converged_2_6)
                                        return (momentum_25, result_3_15)
                                    (momentum_26, result_3_16) = jax.lax.cond(_boolean(returned_4_6), when_returned_4_3, unless_returned_4_3)
                                    return (
                                        position, logdensity, gradient, joint13, precision,
                                        velocity, momentum_26, result_3_16, q_2_3,
                                    )
                                (
                                    position_10, logdensity_16, gradient_16, joint13_13,
                                    precision_13, velocity_17, momentum_27, result_3_6, q_2_3,
                                ) = jax.lax.cond(_boolean(more_2_3), when_more_2_3_3, unless_more_2_3_4)
                                return (
                                    position_10, logdensity_16, gradient_16, joint13_13,
                                    precision_13, velocity_17, momentum_27, result_3_6, q_2_3,
                                )
                            def unless_converged_2_7():
                                result_3_17 = _scalar_like(False, result_3)
                                return (
                                    position, logdensity, gradient, joint13, precision,
                                    velocity, momentum, result_3_17, q_2,
                                )
                            (
                                position_11, logdensity_17, gradient_17, joint13_14,
                                precision_14, velocity_18, momentum_28, result_3_18, q_2_6,
                            ) = jax.lax.cond(_boolean(converged_2), when_converged_2_3, unless_converged_2_7)
                            return (
                                position_11, logdensity_17, gradient_17, joint13_14,
                                precision_14, velocity_18, momentum_28, result_3_18, q_2_6,
                            )
                        (
                            position, logdensity, gradient, joint13, precision, velocity,
                            momentum, result_3, q_2,
                        ) = jax.lax.cond(_boolean(returned_4), when_returned_4, unless_returned_4)
                        value_3 = result_3
                        def when_value_3():
                            return (returned_3, more_3, result_4)
                        def unless_value_3():
                            result_4_2 = _scalar_like(False, result_4)
                            returned_3_2 = _scalar_like(True, returned_3)
                            more_3_2 = _scalar_like(False, more_3)
                            return (returned_3_2, more_3_2, result_4_2)
                        (returned_3, more_3, result_4) = jax.lax.cond(_boolean(value_3), when_value_3, unless_value_3)
                        return test_more_3((
                            more_3, position, logdensity, gradient, joint13, precision,
                            velocity, momentum, returned_3, index_3, p_2, result_3, q_2,
                            result_4,
                        ))
                    (
                        more_3, position_12, logdensity_18, gradient_18, joint13_15,
                        precision_15, velocity_19, momentum_20, returned_3, index_3, p_2_3,
                        result_3_19, q_2_7, result_4_3,
                    ) = jax.lax.while_loop(lambda state: _boolean(state[0]), advance_more_3, test_more_3((
                        more_3, position_5, logdensity_7, gradient_7, joint13_6, precision_6,
                        velocity_4, momentum_20, returned_3, index_3, p_2, result_3, q_2,
                        result_4,
                    )))
                    def when_returned_3():
                        return (result_4_3,)
                    def unless_returned_3():
                        result_4_4 = _scalar_like(True, result_4_3)
                        return (result_4_4,)
                    (result_4_3,) = jax.lax.cond(_boolean(returned_3), when_returned_3, unless_returned_3)
                    reverse_converged_2 = result_4_3
                    def when_reverse_converged():
                        reverse_error_2 = _kernel_reverse_error(position_12, z0_position, momentum_20, z0_momentum)
                        reversible_2 = jnp.asarray(reverse_error_2 &lt;= reverse_tolerance, dtype=jnp.bool_)
                        return (reversible_2, reverse_error_2)
                    def unless_reverse_converged():
                        return (reversible, reverse_error)
                    (reversible_3, reverse_error_3) = jax.lax.cond(_boolean(reverse_converged_2), when_reverse_converged, unless_reverse_converged)
                    comparable = jnp.asarray(reversible_3 | (z0_logdensity == -jnp.inf), dtype=jnp.bool_)
                    def when_comparable():
                        proposal_log_volume = _kernel_log_volume(_record_input(proposal_joint16, ((0, None), (1, None), (2, None))))
                        proposal_precision_array = jnp.asarray(proposal_precision)
                        proposal_momentum_2_array = jnp.asarray(proposal_momentum_2)
                        proposal_velocity = proposal_precision_array @ proposal_momentum_2_array
                        proposal_energy = jnp.asarray(-proposal_logdensity_2 + proposal_log_volume + jnp.vdot(proposal_momentum_2_array, proposal_velocity) / 2, dtype=jnp.float64)
                        energy_change = jnp.asarray(z0_energy - proposal_energy, dtype=jnp.float64)
                        log_acceptance_2 = _kernel_log_acceptance(energy_change, proposal_logdensity_2)
                        accepted_2 = _kernel_accepted(uniform, log_acceptance_2)
                        return (accepted_2, log_acceptance_2)
                    def unless_comparable():
                        return (accepted, log_acceptance)
                    (accepted_3, log_acceptance_3) = jax.lax.cond(_boolean(comparable), when_comparable, unless_comparable)
                    return (
                        accepted_3, reversible_3, reverse_converged_2, log_acceptance_3,
                        reverse_error_3, proposal_position_2, proposal_momentum_2,
                        proposal_logdensity_2, proposal_gradient_2,
                    )
                def unless_forward_converged():
                    return (
                        accepted, reversible, reverse_converged, log_acceptance,
                        reverse_error, proposal_position, proposal_momentum,
                        proposal_logdensity, proposal_gradient,
                    )
                (
                    accepted_4, reversible_4, reverse_converged_3, log_acceptance_4,
                    reverse_error_4, proposal_position_3, proposal_momentum_3,
                    proposal_logdensity_3, proposal_gradient_3,
                ) = jax.lax.cond(_boolean(forward_converged), when_forward_converged, unless_forward_converged)
                return (
                    accepted_4, reversible_4, reverse_converged_3, log_acceptance_4,
                    reverse_error_4, forward_converged, proposal_position_3,
                    proposal_momentum_3, proposal_logdensity_3, proposal_gradient_3,
                )
            def unless_more():
                result_2_6 = _scalar_like(True, result_2)
                value_2 = result_2_6
                holds_3 = value_2
                forward_converged = holds_3
                (
                    proposal_position_4, proposal_momentum_4, proposal_logdensity_4,
                    proposal_gradient_4, proposal_energy,
                ) = (position, momentum, logdensity, gradient, energy)
                momentum_29 = -momentum
                returned_3 = _scalar_like(False, None)
                count_3 = n_steps
                index_3 = _scalar_like(0, None)
                more_3 = jnp.asarray(index_3 &lt; count_3, dtype=jnp.bool_)
                def test_more_3_2(carry_17):
                    (
                        more_3, position, logdensity, gradient, joint13, precision, velocity,
                        momentum, returned_3, index_3, p_2, result_3, q_2, result_4,
                    ) = carry_17
                    return (
                        more_3, position, logdensity, gradient, joint13, precision, velocity,
                        momentum, returned_3, index_3, p_2, result_3, q_2, result_4,
                    )
                def advance_more_3_2(carry_18):
                    (
                        more_3, position, logdensity, gradient, joint13, precision, velocity,
                        momentum, returned_3, index_3, p_2, result_3, q_2, result_4,
                    ) = carry_18
                    index_3 = jnp.asarray(index_3 + 1, dtype=jnp.int64)
                    more_3 = jnp.asarray(index_3 &lt; count_3, dtype=jnp.bool_)
                    returned_4 = _scalar_like(False, None)
                    half_step_2 = jnp.asarray(step_size / 2, dtype=jnp.float64)
                    (q0_2, p0_2) = (position, momentum)
                    converged_2 = _scalar_like(False, None)
                    count_4 = jnp.asarray(jnp.maximum(max_iterations + 1, 0), dtype=jnp.int64)
                    index_4 = _scalar_like(0, None)
                    def test_more_4_2(carry_19):
                        (velocity, momentum, returned_4, converged_2, index_4, p_2, result_3) = carry_19
                        more_4 = jnp.asarray(index_4 &lt; count_4, dtype=jnp.bool_)
                        def when_more_4_2():
                            index_4_3 = jnp.asarray(index_4 + 1, dtype=jnp.int64)
                            precision_array_4 = jnp.asarray(precision)
                            momentum_array_10 = jnp.asarray(momentum)
                            velocity_20 = precision_array_4 @ momentum_array_10
                            metric_jacobian = _kernel_metric_jacobian(_record_input(joint13, ((0, None), (1, None))))
                            dH_dq = _kernel_dH_dq(gradient, precision, velocity_20, metric_jacobian)
                            p0_2_array_2 = jnp.asarray(p0_2)
                            dH_dq_array_11 = jnp.asarray(dH_dq)
                            p_2_4 = p0_2_array_2 - half_step_2 * dH_dq_array_11
                            residual_2 = _kernel_residual_3(p_2_4, momentum)
                            condition3 = jnp.asarray(jnp.isnan(residual_2), dtype=jnp.bool_)
                            def when_condition3_2():
                                result_3_20 = _scalar_like(False, result_3)
                                returned_4_10 = _scalar_like(True, returned_4)
                                more_4_6 = _scalar_like(False, more_4)
                                return (returned_4_10, converged_2, more_4_6, result_3_20)
                            def unless_condition3_2():
                                converged_2_10 = jnp.asarray(residual_2 &lt;= tolerance, dtype=jnp.bool_)
                                def when_converged_2_8():
                                    more_4_7 = _scalar_like(False, more_4)
                                    return (more_4_7,)
                                def unless_converged_2_8():
                                    return (more_4,)
                                (more_4_8,) = jax.lax.cond(_boolean(converged_2_10), when_converged_2_8, unless_converged_2_8)
                                return (returned_4, converged_2_10, more_4_8, result_3)
                            (returned_4_11, converged_2_11, more_4_9, result_3_21) = jax.lax.cond(_boolean(condition3), when_condition3_2, unless_condition3_2)
                            return (
                                velocity_20, returned_4_11, converged_2_11, index_4_3,
                                more_4_9, p_2_4, result_3_21,
                            )
                        def unless_more_4_2():
                            return (
                                velocity, returned_4, converged_2, index_4, more_4, p_2,
                                result_3,
                            )
                        (velocity, returned_4, converged_2, index_4, more_4, p_2, result_3) = jax.lax.cond(_boolean(more_4), when_more_4_2, unless_more_4_2)
                        return (
                            more_4, velocity, momentum, returned_4, converged_2, index_4, p_2,
                            result_3,
                        )
                    def advance_more_4_2(carry_20):
                        (
                            more_4, velocity, momentum, returned_4, converged_2, index_4, p_2,
                            result_3,
                        ) = carry_20
                        momentum = p_2
                        return test_more_4_2((velocity, momentum, returned_4, converged_2, index_4, p_2, result_3))
                    (
                        more_4, velocity, momentum, returned_4, converged_2, index_4, p_2,
                        result_3,
                    ) = jax.lax.while_loop(lambda state: _boolean(state[0]), advance_more_4_2, test_more_4_2((velocity, momentum, returned_4, converged_2, index_4, p_2, result_3)))
                    def when_returned_4_4():
                        return (
                            position, logdensity, gradient, joint13, precision, velocity,
                            momentum, result_3, q_2,
                        )
                    def unless_returned_4_4():
                        def when_converged_2_9():
                            v0_2 = velocity
                            converged_2_12 = _scalar_like(False, converged_2)
                            count_2_3 = jnp.asarray(jnp.maximum(max_iterations + 1, 0), dtype=jnp.int64)
                            index_2_3 = _scalar_like(0, None)
                            more_2_3 = jnp.asarray(index_2_3 &lt; count_2_3, dtype=jnp.bool_)
                            def when_more_2_3_5():
                                index_2_3_5 = jnp.asarray(index_2_3 + 1, dtype=jnp.int64)
                                q0_2_array_3 = jnp.asarray(q0_2)
                                v0_2_array_3 = jnp.asarray(v0_2)
                                velocity_array_3 = jnp.asarray(velocity)
                                q_2_8 = q0_2_array_3 + half_step_2 * (v0_2_array_3 + velocity_array_3)
                                residual_2 = _kernel_residual_4(q_2_8, position)
                                condition4 = jnp.asarray(jnp.isnan(residual_2), dtype=jnp.bool_)
                                def when_condition4_3():
                                    result_3_22 = _scalar_like(False, result_3)
                                    returned_4_12 = _scalar_like(True, returned_4)
                                    more_2_3_11 = _scalar_like(False, more_2_3)
                                    return (returned_4_12, converged_2_12, result_3_22, more_2_3_11)
                                def unless_condition4_3():
                                    converged_2_13 = jnp.asarray(residual_2 &lt;= tolerance, dtype=jnp.bool_)
                                    def when_converged_2_10():
                                        more_2_3_12 = _scalar_like(False, more_2_3)
                                        return (more_2_3_12,)
                                    def unless_converged_2_9():
                                        return (more_2_3,)
                                    (more_2_3_13,) = jax.lax.cond(_boolean(converged_2_13), when_converged_2_10, unless_converged_2_9)
                                    return (returned_4, converged_2_13, result_3, more_2_3_13)
                                (returned_4_13, converged_2_14, result_3_23, more_2_3_14) = jax.lax.cond(_boolean(condition4), when_condition4_3, unless_condition4_3)
                                return (
                                    returned_4_13, converged_2_14, result_3_23, index_2_3_5,
                                    more_2_3_14, q_2_8,
                                )
                            def unless_more_2_3_5():
                                return (
                                    returned_4, converged_2_12, result_3, index_2_3, more_2_3,
                                    q_2,
                                )
                            (
                                returned_4_14, converged_2_12, result_3_24, index_2_3,
                                more_2_3, q_2_9,
                            ) = jax.lax.cond(_boolean(more_2_3), when_more_2_3_5, unless_more_2_3_5)
                            def when_more_2_3_6():
                                position_13 = q_2_9
                                def test_more_2_3_3(carry_21):
                                    (
                                        more_2_3, position, joint13, precision, velocity,
                                        returned_4, converged_2, result_3, index_2_3, q_2,
                                    ) = carry_21
                                    more_2_3 = jnp.asarray(index_2_3 &lt; count_2_3, dtype=jnp.bool_)
                                    def when_more_2_3_7():
                                        index_2_3_6 = jnp.asarray(index_2_3 + 1, dtype=jnp.int64)
                                        joint13_16 = callbacks.metric_and_jacobian(position, control)
                                        metric_5 = _kernel_metric(_record_input(joint13_16, ((0, None), (1, None))))
                                        joint16_12 = _kernel__joint16(metric_5)
                                        precision_16 = _kernel_precision(
                                            _record_input(joint16_12, ((0, None), (1, None), (2, None))),
                                        )
                                        precision_16_array = jnp.asarray(precision_16)
                                        momentum_array_11 = jnp.asarray(momentum)
                                        velocity_21 = precision_16_array @ momentum_array_11
                                        q0_2_array_4 = jnp.asarray(q0_2)
                                        v0_2_array_4 = jnp.asarray(v0_2)
                                        q_2_10 = q0_2_array_4 + half_step_2 * (v0_2_array_4 + velocity_21)
                                        residual_2 = _kernel_residual_4(q_2_10, position)
                                        condition4 = jnp.asarray(jnp.isnan(residual_2), dtype=jnp.bool_)
                                        def when_condition4_4():
                                            result_3_25 = _scalar_like(False, result_3)
                                            returned_4_15 = _scalar_like(True, returned_4)
                                            more_2_3_15 = _scalar_like(False, more_2_3)
                                            return (
                                                returned_4_15, converged_2, result_3_25,
                                                more_2_3_15,
                                            )
                                        def unless_condition4_4():
                                            converged_2_15 = jnp.asarray(residual_2 &lt;= tolerance, dtype=jnp.bool_)
                                            def when_converged_2_11():
                                                more_2_3_16 = _scalar_like(False, more_2_3)
                                                return (more_2_3_16,)
                                            def unless_converged_2_10():
                                                return (more_2_3,)
                                            (more_2_3_17,) = jax.lax.cond(_boolean(converged_2_15), when_converged_2_11, unless_converged_2_10)
                                            return (
                                                returned_4, converged_2_15, result_3,
                                                more_2_3_17,
                                            )
                                        (
                                            returned_4_16, converged_2_16, result_3_26,
                                            more_2_3_18,
                                        ) = jax.lax.cond(_boolean(condition4), when_condition4_4, unless_condition4_4)
                                        return (
                                            joint13_16, precision_16, velocity_21,
                                            returned_4_16, converged_2_16, result_3_26,
                                            index_2_3_6, more_2_3_18, q_2_10,
                                        )
                                    def unless_more_2_3_6():
                                        return (
                                            joint13, precision, velocity, returned_4,
                                            converged_2, result_3, index_2_3, more_2_3, q_2,
                                        )
                                    (
                                        joint13, precision, velocity, returned_4, converged_2,
                                        result_3, index_2_3, more_2_3, q_2,
                                    ) = jax.lax.cond(_boolean(more_2_3), when_more_2_3_7, unless_more_2_3_6)
                                    return (
                                        more_2_3, position, joint13, precision, velocity,
                                        returned_4, converged_2, result_3, index_2_3, q_2,
                                    )
                                def advance_more_2_3_3(carry_22):
                                    (
                                        more_2_3, position, joint13, precision, velocity,
                                        returned_4, converged_2, result_3, index_2_3, q_2,
                                    ) = carry_22
                                    position = q_2
                                    return test_more_2_3_3((
                                        more_2_3, position, joint13, precision, velocity,
                                        returned_4, converged_2, result_3, index_2_3, q_2,
                                    ))
                                (
                                    more_2_3_19, position_13, joint13_17, precision_17,
                                    velocity_22, returned_4_17, converged_2_17, result_3_27,
                                    index_2_3_7, q_2_11,
                                ) = jax.lax.while_loop(lambda state: _boolean(state[0]), advance_more_2_3_3, test_more_2_3_3((
                                    more_2_3, position_13, joint13, precision, velocity,
                                    returned_4_14, converged_2_12, result_3_24, index_2_3,
                                    q_2_9,
                                )))
                                def when_returned_4_5():
                                    return (logdensity, gradient, momentum, result_3_27)
                                def unless_returned_4_5():
                                    def when_converged_2_12():
                                        joint12 = _returned(callbacks.value_and_gradient(position_13, control), &quot;value_and_gradient&quot;, [(0, (&quot;result[0]&quot;, jnp.float64)), (1, None)])
                                        gradient_19 = _kernel_gradient(_record_input(joint12, ((0, None), (1, None))))
                                        metric_jacobian = _kernel_metric_jacobian(_record_input(joint13_17, ((0, None), (1, None))))
                                        dH_dq = _kernel_dH_dq(
                                            gradient_19, precision_17, velocity_22,
                                            metric_jacobian,
                                        )
                                        momentum_array_12 = jnp.asarray(momentum)
                                        dH_dq_array_12 = jnp.asarray(dH_dq)
                                        momentum_30 = momentum_array_12 - half_step_2 * dH_dq_array_12
                                        logdensity_19 = _kernel_logdensity(_record_input(joint12, ((0, None), (1, None))))
                                        result_3_28 = jnp.asarray(jnp.isfinite(logdensity_19) &amp; jnp.all(jnp.isfinite(momentum_30)), dtype=jnp.bool_)
                                        return (logdensity_19, gradient_19, momentum_30, result_3_28)
                                    def unless_converged_2_11():
                                        result_3_29 = _scalar_like(False, result_3_27)
                                        return (logdensity, gradient, momentum, result_3_29)
                                    (logdensity_20, gradient_20, momentum_31, result_3_30) = jax.lax.cond(_boolean(converged_2_17), when_converged_2_12, unless_converged_2_11)
                                    return (logdensity_20, gradient_20, momentum_31, result_3_30)
                                (logdensity_21, gradient_21, momentum_32, result_3_27) = jax.lax.cond(_boolean(returned_4_17), when_returned_4_5, unless_returned_4_5)
                                return (
                                    position_13, logdensity_21, gradient_21, joint13_17,
                                    precision_17, velocity_22, momentum_32, result_3_27,
                                    q_2_11,
                                )
                            def unless_more_2_3_7():
                                def when_returned_4_6():
                                    return (momentum, result_3_24)
                                def unless_returned_4_6():
                                    def when_converged_2_13():
                                        metric_jacobian = _kernel_metric_jacobian(_record_input(joint13, ((0, None), (1, None))))
                                        dH_dq = _kernel_dH_dq(gradient, precision, velocity, metric_jacobian)
                                        momentum_array_13 = jnp.asarray(momentum)
                                        dH_dq_array_13 = jnp.asarray(dH_dq)
                                        momentum_33 = momentum_array_13 - half_step_2 * dH_dq_array_13
                                        result_3_31 = jnp.asarray(jnp.isfinite(logdensity) &amp; jnp.all(jnp.isfinite(momentum_33)), dtype=jnp.bool_)
                                        return (momentum_33, result_3_31)
                                    def unless_converged_2_12():
                                        result_3_32 = _scalar_like(False, result_3_24)
                                        return (momentum, result_3_32)
                                    (momentum_34, result_3_33) = jax.lax.cond(_boolean(converged_2_12), when_converged_2_13, unless_converged_2_12)
                                    return (momentum_34, result_3_33)
                                (momentum_35, result_3_34) = jax.lax.cond(_boolean(returned_4_14), when_returned_4_6, unless_returned_4_6)
                                return (
                                    position, logdensity, gradient, joint13, precision,
                                    velocity, momentum_35, result_3_34, q_2_9,
                                )
                            (
                                position_14, logdensity_22, gradient_22, joint13_18,
                                precision_18, velocity_23, momentum_36, result_3_24, q_2_9,
                            ) = jax.lax.cond(_boolean(more_2_3), when_more_2_3_6, unless_more_2_3_7)
                            return (
                                position_14, logdensity_22, gradient_22, joint13_18,
                                precision_18, velocity_23, momentum_36, result_3_24, q_2_9,
                            )
                        def unless_converged_2_13():
                            result_3_35 = _scalar_like(False, result_3)
                            return (
                                position, logdensity, gradient, joint13, precision, velocity,
                                momentum, result_3_35, q_2,
                            )
                        (
                            position_15, logdensity_23, gradient_23, joint13_19, precision_19,
                            velocity_24, momentum_37, result_3_36, q_2_12,
                        ) = jax.lax.cond(_boolean(converged_2), when_converged_2_9, unless_converged_2_13)
                        return (
                            position_15, logdensity_23, gradient_23, joint13_19, precision_19,
                            velocity_24, momentum_37, result_3_36, q_2_12,
                        )
                    (
                        position, logdensity, gradient, joint13, precision, velocity,
                        momentum, result_3, q_2,
                    ) = jax.lax.cond(_boolean(returned_4), when_returned_4_4, unless_returned_4_4)
                    value_3 = result_3
                    def when_value_3_2():
                        return (returned_3, more_3, result_4)
                    def unless_value_3_2():
                        result_4_5 = _scalar_like(False, result_4)
                        returned_3_3 = _scalar_like(True, returned_3)
                        more_3_3 = _scalar_like(False, more_3)
                        return (returned_3_3, more_3_3, result_4_5)
                    (returned_3, more_3, result_4) = jax.lax.cond(_boolean(value_3), when_value_3_2, unless_value_3_2)
                    return test_more_3_2((
                        more_3, position, logdensity, gradient, joint13, precision, velocity,
                        momentum, returned_3, index_3, p_2, result_3, q_2, result_4,
                    ))
                (
                    more_3, position_16, logdensity_24, gradient_24, joint13_20, precision_20,
                    velocity_25, momentum_29, returned_3, index_3, p_2_5, result_3_37, q_2_13,
                    result_4_6,
                ) = jax.lax.while_loop(lambda state: _boolean(state[0]), advance_more_3_2, test_more_3_2((
                    more_3, position, logdensity, gradient, joint13, precision, velocity,
                    momentum_29, returned_3, index_3, p_2, result_3, q_2, result_4,
                )))
                def when_returned_3_2():
                    return (result_4_6,)
                def unless_returned_3_2():
                    result_4_7 = _scalar_like(True, result_4_6)
                    return (result_4_7,)
                (result_4_6,) = jax.lax.cond(_boolean(returned_3), when_returned_3_2, unless_returned_3_2)
                reverse_converged_4 = result_4_6
                def when_reverse_converged_2():
                    reverse_error_5 = _kernel_reverse_error(position_16, z0_position, momentum_29, z0_momentum)
                    reversible_5 = jnp.asarray(reverse_error_5 &lt;= reverse_tolerance, dtype=jnp.bool_)
                    return (reversible_5, reverse_error_5)
                def unless_reverse_converged_2():
                    return (reversible, reverse_error)
                (reversible_6, reverse_error_6) = jax.lax.cond(_boolean(reverse_converged_4), when_reverse_converged_2, unless_reverse_converged_2)
                comparable = jnp.asarray(reversible_6 | (z0_logdensity == -jnp.inf), dtype=jnp.bool_)
                def when_comparable_2():
                    energy_change = jnp.asarray(z0_energy - proposal_energy, dtype=jnp.float64)
                    log_acceptance_5 = _kernel_log_acceptance(energy_change, proposal_logdensity_4)
                    accepted_5 = _kernel_accepted(uniform, log_acceptance_5)
                    return (accepted_5, log_acceptance_5)
                def unless_comparable_2():
                    return (accepted, log_acceptance)
                (accepted_6, log_acceptance_6) = jax.lax.cond(_boolean(comparable), when_comparable_2, unless_comparable_2)
                return (
                    accepted_6, reversible_6, reverse_converged_4, log_acceptance_6,
                    reverse_error_6, forward_converged, proposal_position_4,
                    proposal_momentum_4, proposal_logdensity_4, proposal_gradient_4,
                )
            (
                accepted_7, reversible_7, reverse_converged_5, log_acceptance_7,
                reverse_error_7, forward_converged, proposal_position_5, proposal_momentum_5,
                proposal_logdensity_5, proposal_gradient_5,
            ) = jax.lax.cond(_boolean(more), when_more, unless_more)
            return (
                accepted_7, reversible_7, reverse_converged_5, log_acceptance_7,
                reverse_error_7, forward_converged, proposal_position_5, proposal_momentum_5,
                proposal_logdensity_5, proposal_gradient_5,
            )
        def unless_holds():
            forward_converged = holds
            return (
                accepted, reversible, reverse_converged, log_acceptance, reverse_error,
                forward_converged, proposal_position, proposal_momentum, proposal_logdensity,
                proposal_gradient,
            )
        (
            accepted, reversible, reverse_converged, log_acceptance, reverse_error,
            forward_converged, proposal_position, proposal_momentum, proposal_logdensity,
            proposal_gradient,
        ) = jax.lax.cond(_boolean(holds), when_holds, unless_holds)
        def when_accepted():
            (position_17, momentum_38, logdensity_25, gradient_25) = (proposal_position, proposal_momentum, proposal_logdensity, proposal_gradient)
            return (position_17, logdensity_25, gradient_25, momentum_38)
        def unless_accepted():
            (position_18, momentum_39, logdensity_26, gradient_26) = (z0_position, z0_momentum, z0_logdensity, z0_gradient)
            return (position_18, logdensity_26, gradient_26, momentum_39)
        (position, logdensity, gradient, momentum) = jax.lax.cond(_boolean(accepted), when_accepted, unless_accepted)
        return (
            position, logdensity, gradient, momentum, accepted, log_acceptance,
            forward_converged, reverse_converged, reverse_error, reversible,
        )

    def _returned(value, function, held):
        # A number that a function returns has the type of its prototype. A plain Python number, and a weakly typed
        # value of the same kind, count as that type. A random key and an array are no numbers.
        if isinstance(held, list):
            if isinstance(value, (tuple, list, dict)) and len(value) == len(held):
                for i, (key, child) in enumerate(held):
                    _returned(value[key] if isinstance(value, dict) else value[i], function, child)
        elif held is not None and value is not None and jnp.ndim(value) == 0:
            place, expected = held
            expected, found = jax.dtypes.canonicalize_dtype(expected), jnp.result_type(value)
            if jnp.issubdtype(found, jax.dtypes.prng_key):
                return value
            kinds = [{&#39;u&#39;: &#39;i&#39;}.get(getattr(d, &#39;kind&#39;, None), getattr(d, &#39;kind&#39;, None)) for d in (expected, found)]
            weak = isinstance(value, (bool, int, float)) or getattr(value, &#39;weak_type&#39;, False)
            if found != expected and not (weak and kinds[0] == kinds[1]):
                raise TypeError(f&#39;\`{function}\` returned a number of type {found} for \`{place}\`, and the prototype of &#39;
                                f&#39;\`{place}\` is of type {expected}. A number that a method makes has the type of its &#39;
                                f&#39;prototype. Convert the result: jnp.asarray(value, dtype=jnp.{expected})&#39;)
        return value

    def _outputs(value, n):
        if not isinstance(value, tuple) or len(value) != n:
            raise ValueError(f&#39;kernel must return a tuple of {n} outputs&#39;)
        return value

    def _record_input(value, fields):
        if fields is None:
            return value
        return tuple(_record_input(value[key] if isinstance(value, dict) else value[i], child)
                     for i, (key, child) in enumerate(fields))

    def _scalar_like(value, previous):
        if jnp.isscalar(previous):
            dtype = jnp.result_type(previous)
            previous_kind = getattr(dtype, &#39;kind&#39;, None)  # extended dtypes include PRNG keys
            kind = jnp.result_type(value).kind
            if previous_kind == kind or previous_kind in (&#39;i&#39;, &#39;u&#39;) and kind in (&#39;i&#39;, &#39;u&#39;):
                return jnp.asarray(value, dtype=dtype)
        return jnp.asarray(value)

    def _boolean(value):
        value = jnp.asarray(value)
        if value.shape != () or value.dtype != jnp.bool_:
            raise ValueError(&#39;condition must be a scalar boolean&#39;)
        return value

    def _repeat_count(value):
        value = jnp.asarray(value)
        message = &#39;repeat count must be a nonnegative scalar integer&#39;
        if value.shape == () and value.dtype == jnp.bool_:
            return value.astype(jnp.int32)  # Julia Bool is an Integer
        if value.shape != () or not jnp.issubdtype(value.dtype, jnp.integer):
            raise ValueError(message)
        if isinstance(value, jax.core.Tracer):
            checkify.debug_check(value &gt;= 0, message)
        elif value &lt; 0:
            raise ValueError(message)
        return value

    jax.config.update(&quot;jax_enable_x64&quot;, True)

    callbacks = SimpleNamespace()
    def default_metric_and_jacobian(*args):
        raise ValueError(&quot;supply the JAX callback \\U00000022metric_and_jacobian\\U00000022 to module.bind(...)&quot;)
    callbacks.metric_and_jacobian = bindings.get(&quot;metric_and_jacobian&quot;, default_metric_and_jacobian)

    def _build_kernel_metric():
        &quot;&quot;&quot;Generated by ReactiveKernels.jax_source; do not edit.&quot;&quot;&quot;
        from typing import Any

        import jax
        import jax.numpy as jnp
        import jax.scipy.linalg
        import jax.scipy.special as jsp
        from jax.typing import ArrayLike

        jax.config.update(&quot;jax_enable_x64&quot;, True)


        def kernel(x: Any) -&gt; jax.Array:
            &quot;&quot;&quot;Compute \`result\` from the inputs.&quot;&quot;&quot;
            x = (jnp.asarray(x[0]), jnp.asarray(x[1]))
            result = x[0]
            return jnp.asarray(result)

        return kernel

    _kernel_metric = _build_kernel_metric()

    def _build_kernel__joint16():
        &quot;&quot;&quot;Generated by ReactiveKernels.jax_source; do not edit.&quot;&quot;&quot;
        import scipy.linalg
        import numpy as np
        import scipy.special as ssp
        from typing import Any

        import jax
        import jax.numpy as jnp
        import jax.scipy.linalg
        import jax.scipy.special as jsp
        from jax.typing import ArrayLike

        jax.config.update(&quot;jax_enable_x64&quot;, True)


        def _rk_check(valid: ArrayLike, message: str) -&gt; None:
            # ReactiveKernels._runtime_check: raises when the program runs on values
            # that fail the check. Tuples hold the checks of one run of code in their
            # order, and the first that fails raises. None is a check that cannot fail.
            several = isinstance(message, tuple)
            if several:
                held = [(jnp.all(v), m) for v, m in zip(valid, message) if v is not None]
                if not held:
                    return
                valid, message = jnp.stack([v for v, _ in held]), tuple(m for _, m in held)
            def check(v):
                import numpy as np
                if not np.all(v):
                    raise ValueError(message[int(np.argmin(v))] if several else message)
            # A plate checks all active lanes together. Re-entering checked
            # batches outer vmap axes too; an empty axis executes no checks.
            @jax.custom_batching.custom_vmap
            def checked(v):
                # Keep a successful check on the device, including inside scans.
                jax.lax.cond(jnp.all(v), lambda: None, lambda: jax.debug.callback(check, v))
                return ()
            @checked.def_vmap
            def checked_batch(axis_size, in_batched, v):
                if axis_size:
                    # The lanes&#39; flags are stored first. Without the barrier the GPU
                    # compiler puts what computes them into the reducing kernel.
                    checked(jnp.all(jax.lax.optimization_barrier(v), axis=0 if several else None))
                return (), ()
            # Indexed reads may batch this call: every lane shares its failure guard.
            checked_batch._rk_checks_all_lanes = True
            checked(valid)


        def _oftype(x1, x2):
            return x2


        def kernel(metric: ArrayLike) -&gt; tuple:
            &quot;&quot;&quot;Compute \`factor\`, \`precision\`, \`log_volume\` from the inputs, as a tuple.&quot;&quot;&quot;
            metric = jnp.asarray(metric)
            if not (metric.shape[0] == metric.shape[1]):
                raise ValueError(&quot;rk_cholesky_lower needs a square matrix&quot;)
            factor = jnp.linalg.cholesky(jnp.asarray(metric, dtype=jnp.float64), symmetrize_input=False)
            _rk_check(jnp.all(jnp.diagonal(factor) &gt; 0), &quot;rk_cholesky_lower: a pivot is not positive definite&quot;)
            lower = factor
            if not (lower.shape[0] == jnp.diag(jnp.ones_like(jnp.diag(metric))).shape[0]):
                raise ValueError(&quot;triangular solve: incompatible dimensions&quot;)
            holds = jnp.all(jnp.diag(lower) != 0)
            inverse_factor = jax.scipy.linalg.solve_triangular(lower, jnp.diag(jnp.ones_like(jnp.diag(metric))), lower=True, check_finite=False)
            factor_2 = jnp.vectorize(_oftype)(metric, lower)
            precision = jnp.vectorize(_oftype)(metric, jnp.transpose(inverse_factor) @ inverse_factor)
            holds_2 = (((1 &gt;= 1) &amp; (1 &lt;= metric.shape[0]))) if not ((1) &gt;= 1 and (1) &lt;= metric.shape[0]) else None
            holds_3 = (((1 &gt;= 1) &amp; (1 &lt;= metric.shape[1]))) if not ((1) &gt;= 1 and (1) &lt;= metric.shape[1]) else None
            holds_4 = jnp.all(jnp.logical_not(jnp.diag(lower) &lt; 0))
            log_volume = jnp.sum(jnp.log(jnp.diag(lower)))
            _rk_check((holds, holds_2, holds_3, holds_4), (&quot;triangular solve: singular matrix&quot;, &quot;BoundsError: index outside array axis 1&quot;, &quot;BoundsError: index outside array axis 2&quot;, &quot;DomainError: log of a negative real value&quot;))
            return (jnp.asarray(factor_2), jnp.asarray(precision), jnp.asarray(log_volume, dtype=jnp.float64))

        return kernel

    _kernel__joint16 = _build_kernel__joint16()

    def _build_kernel_factor():
        &quot;&quot;&quot;Generated by ReactiveKernels.jax_source; do not edit.&quot;&quot;&quot;
        from typing import Any

        import jax
        import jax.numpy as jnp
        import jax.scipy.linalg
        import jax.scipy.special as jsp
        from jax.typing import ArrayLike

        jax.config.update(&quot;jax_enable_x64&quot;, True)


        def kernel(x: Any) -&gt; jax.Array:
            &quot;&quot;&quot;Compute \`result\` from the inputs.&quot;&quot;&quot;
            x = (jnp.asarray(x[0]), jnp.asarray(x[1]), x[2])
            result = x[0]
            return jnp.asarray(result)

        return kernel

    _kernel_factor = _build_kernel_factor()

    def _build_kernel_precision():
        &quot;&quot;&quot;Generated by ReactiveKernels.jax_source; do not edit.&quot;&quot;&quot;
        from typing import Any

        import jax
        import jax.numpy as jnp
        import jax.scipy.linalg
        import jax.scipy.special as jsp
        from jax.typing import ArrayLike

        jax.config.update(&quot;jax_enable_x64&quot;, True)


        def kernel(x: Any) -&gt; jax.Array:
            &quot;&quot;&quot;Compute \`result\` from the inputs.&quot;&quot;&quot;
            x = (jnp.asarray(x[0]), jnp.asarray(x[1]), x[2])
            result = x[1]
            return jnp.asarray(result)

        return kernel

    _kernel_precision = _build_kernel_precision()

    def _build_kernel_log_volume():
        &quot;&quot;&quot;Generated by ReactiveKernels.jax_source; do not edit.&quot;&quot;&quot;
        from typing import Any

        import jax
        import jax.numpy as jnp
        import jax.scipy.linalg
        import jax.scipy.special as jsp
        from jax.typing import ArrayLike

        jax.config.update(&quot;jax_enable_x64&quot;, True)


        def kernel(x: Any) -&gt; jax.Array:
            &quot;&quot;&quot;Compute \`result\` from the inputs.&quot;&quot;&quot;
            x = (jnp.asarray(x[0]), jnp.asarray(x[1]), x[2])
            result = x[2]
            return jnp.asarray(result, dtype=jnp.float64)

        return kernel

    _kernel_log_volume = _build_kernel_log_volume()

    def _build_kernel_holds():
        &quot;&quot;&quot;Generated by ReactiveKernels.jax_source; do not edit.&quot;&quot;&quot;
        import numpy as np
        import scipy.special as ssp
        from typing import Any

        import jax
        import jax.numpy as jnp
        import jax.scipy.linalg
        import jax.scipy.special as jsp
        from jax.typing import ArrayLike

        jax.config.update(&quot;jax_enable_x64&quot;, True)


        def _rk_check(valid: ArrayLike, message: str) -&gt; None:
            # ReactiveKernels._runtime_check: raises when the program runs on values
            # that fail the check.
            def check(v):
                import numpy as np
                if not np.all(v):
                    raise ValueError(message)
            # A plate checks all active lanes together. Re-entering checked
            # batches outer vmap axes too; an empty axis executes no checks.
            @jax.custom_batching.custom_vmap
            def checked(v):
                # Keep a successful check on the device, including inside scans.
                jax.lax.cond(jnp.all(v), lambda: None, lambda: jax.debug.callback(check, v))
                return ()
            @checked.def_vmap
            def checked_batch(axis_size, in_batched, v):
                if axis_size:
                    # The lanes&#39; flags are stored first. Without the barrier the GPU
                    # compiler puts what computes them into the reducing kernel.
                    checked(jnp.all(jax.lax.optimization_barrier(v)))
                return (), ()
            # Indexed reads may batch this call: every lane shares its failure guard.
            checked_batch._rk_checks_all_lanes = True
            checked(valid)


        def _from_usable_start(value: ArrayLike, logdensity: ArrayLike) -&gt; jax.Array:
            &quot;&quot;&quot;Compute \`_from_usable_start\` from its authored source.&quot;&quot;&quot;
            def else_arm():
                _rk_check(logdensity &lt; jnp.inf, &quot;the log density at \`position\` is NaN or Inf, and a chain never leaves such a start; give another \`position\`&quot;)
                return None
            branch = jax.lax.cond(logdensity &lt; jnp.inf, lambda: None, else_arm)
            return value


        def _from_usable_point(value: ArrayLike, logdensity: ArrayLike, finite_gradient: ArrayLike) -&gt; jax.Array:
            &quot;&quot;&quot;Compute \`_from_usable_point\` from its authored source.&quot;&quot;&quot;
            from_usable_start = _from_usable_start(value, logdensity)
            usable = from_usable_start
            def else_arm():
                _rk_check(finite_gradient, &quot;the gradient at \`position\` is not finite, and a chain never leaves such a start; give another \`position\`&quot;)
                return None
            branch = jax.lax.cond(finite_gradient, lambda: None, else_arm)
            return usable


        def kernel(energy: ArrayLike, logdensity: ArrayLike, finite_gradient: ArrayLike) -&gt; jax.Array:
            &quot;&quot;&quot;Compute \`holds\` from the inputs.&quot;&quot;&quot;
            from_usable_point = _from_usable_point(energy, logdensity, finite_gradient)
            holds = jnp.logical_not(jnp.isnan(from_usable_point))
            return jnp.asarray(holds, dtype=jnp.bool_)

        return kernel

    _kernel_holds = _build_kernel_holds()

    def _build_kernel_metric_jacobian():
        &quot;&quot;&quot;Generated by ReactiveKernels.jax_source; do not edit.&quot;&quot;&quot;
        from typing import Any

        import jax
        import jax.numpy as jnp
        import jax.scipy.linalg
        import jax.scipy.special as jsp
        from jax.typing import ArrayLike

        jax.config.update(&quot;jax_enable_x64&quot;, True)


        def kernel(x: Any) -&gt; jax.Array:
            &quot;&quot;&quot;Compute \`result\` from the inputs.&quot;&quot;&quot;
            x = (jnp.asarray(x[0]), jnp.asarray(x[1]))
            result = x[1]
            return jnp.asarray(result)

        return kernel

    _kernel_metric_jacobian = _build_kernel_metric_jacobian()

    def _build_kernel_dH_dq():
        &quot;&quot;&quot;Generated by ReactiveKernels.jax_source; do not edit.&quot;&quot;&quot;
        from typing import Any

        import jax
        import jax.numpy as jnp
        import jax.scipy.linalg
        import jax.scipy.special as jsp
        from jax.typing import ArrayLike

        jax.config.update(&quot;jax_enable_x64&quot;, True)


        def kernel(gradient: ArrayLike, precision: ArrayLike, velocity: ArrayLike, metric_jacobian: ArrayLike) -&gt; jax.Array:
            &quot;&quot;&quot;Compute \`derivative\` from the inputs.&quot;&quot;&quot;
            gradient = jnp.asarray(gradient)
            precision = jnp.asarray(precision)
            velocity = jnp.asarray(velocity)
            metric_jacobian = jnp.asarray(metric_jacobian)
            derivatives = jnp.reshape(metric_jacobian, (velocity.size * velocity.size, velocity.size), order=&quot;F&quot;)
            vvT = jnp.outer(velocity, velocity)
            derivative = jnp.transpose(derivatives) @ jnp.ravel(precision - vvT, order=&quot;F&quot;) / 2 - gradient
            return jnp.asarray(derivative)

        return kernel

    _kernel_dH_dq = _build_kernel_dH_dq()

    def _build_kernel_residual():
        &quot;&quot;&quot;Generated by ReactiveKernels.jax_source; do not edit.&quot;&quot;&quot;
        import numpy as np
        import scipy.special as ssp
        from typing import Any

        import jax
        import jax.numpy as jnp
        import jax.scipy.linalg
        import jax.scipy.special as jsp
        from jax.typing import ArrayLike

        jax.config.update(&quot;jax_enable_x64&quot;, True)


        def _rk_empty_reduction(value: Any, valid: ArrayLike, message: str) -&gt; Any:
            # A reduction of an array without entries, which JAX cannot trace: \`value\`
            # stands in for it, and the module raises \`message\` wherever the
            # reduction runs (\`valid\` is false).
            _rk_check(valid, message)
            return value


        def _rk_check(valid: ArrayLike, message: str) -&gt; None:
            # ReactiveKernels._runtime_check: raises when the program runs on values
            # that fail the check.
            def check(v):
                import numpy as np
                if not np.all(v):
                    raise ValueError(message)
            # A plate checks all active lanes together. Re-entering checked
            # batches outer vmap axes too; an empty axis executes no checks.
            @jax.custom_batching.custom_vmap
            def checked(v):
                # Keep a successful check on the device, including inside scans.
                jax.lax.cond(jnp.all(v), lambda: None, lambda: jax.debug.callback(check, v))
                return ()
            @checked.def_vmap
            def checked_batch(axis_size, in_batched, v):
                if axis_size:
                    # The lanes&#39; flags are stored first. Without the barrier the GPU
                    # compiler puts what computes them into the reducing kernel.
                    checked(jnp.all(jax.lax.optimization_barrier(v)))
                return (), ()
            # Indexed reads may batch this call: every lane shares its failure guard.
            checked_batch._rk_checks_all_lanes = True
            checked(valid)


        def kernel(p: ArrayLike, momentum: ArrayLike) -&gt; jax.Array:
            &quot;&quot;&quot;Compute \`residual\` from the inputs.&quot;&quot;&quot;
            p = jnp.asarray(p)
            momentum = jnp.asarray(momentum)
            residual = (lambda entries: jnp.max(entries) if entries.size != 0 else _rk_empty_reduction(jnp.zeros((), dtype=entries.dtype), False, &quot;reducing over an empty collection is not allowed&quot;))(jnp.abs(p - momentum))
            return jnp.asarray(residual, dtype=jnp.float64)

        return kernel

    _kernel_residual = _build_kernel_residual()

    def _build_kernel_residual_2():
        &quot;&quot;&quot;Generated by ReactiveKernels.jax_source; do not edit.&quot;&quot;&quot;
        import numpy as np
        import scipy.special as ssp
        from typing import Any

        import jax
        import jax.numpy as jnp
        import jax.scipy.linalg
        import jax.scipy.special as jsp
        from jax.typing import ArrayLike

        jax.config.update(&quot;jax_enable_x64&quot;, True)


        def _rk_empty_reduction(value: Any, valid: ArrayLike, message: str) -&gt; Any:
            # A reduction of an array without entries, which JAX cannot trace: \`value\`
            # stands in for it, and the module raises \`message\` wherever the
            # reduction runs (\`valid\` is false).
            _rk_check(valid, message)
            return value


        def _rk_check(valid: ArrayLike, message: str) -&gt; None:
            # ReactiveKernels._runtime_check: raises when the program runs on values
            # that fail the check.
            def check(v):
                import numpy as np
                if not np.all(v):
                    raise ValueError(message)
            # A plate checks all active lanes together. Re-entering checked
            # batches outer vmap axes too; an empty axis executes no checks.
            @jax.custom_batching.custom_vmap
            def checked(v):
                # Keep a successful check on the device, including inside scans.
                jax.lax.cond(jnp.all(v), lambda: None, lambda: jax.debug.callback(check, v))
                return ()
            @checked.def_vmap
            def checked_batch(axis_size, in_batched, v):
                if axis_size:
                    # The lanes&#39; flags are stored first. Without the barrier the GPU
                    # compiler puts what computes them into the reducing kernel.
                    checked(jnp.all(jax.lax.optimization_barrier(v)))
                return (), ()
            # Indexed reads may batch this call: every lane shares its failure guard.
            checked_batch._rk_checks_all_lanes = True
            checked(valid)


        def kernel(q: ArrayLike, position: ArrayLike) -&gt; jax.Array:
            &quot;&quot;&quot;Compute \`residual\` from the inputs.&quot;&quot;&quot;
            q = jnp.asarray(q)
            position = jnp.asarray(position)
            residual = (lambda entries: jnp.max(entries) if entries.size != 0 else _rk_empty_reduction(jnp.zeros((), dtype=entries.dtype), False, &quot;reducing over an empty collection is not allowed&quot;))(jnp.abs(q - position))
            return jnp.asarray(residual, dtype=jnp.float64)

        return kernel

    _kernel_residual_2 = _build_kernel_residual_2()

    def default_value_and_gradient(*args):
        raise ValueError(&quot;supply the JAX callback \\U00000022value_and_gradient\\U00000022 to module.bind(...)&quot;)
    callbacks.value_and_gradient = bindings.get(&quot;value_and_gradient&quot;, default_value_and_gradient)

    def _build_kernel_gradient():
        &quot;&quot;&quot;Generated by ReactiveKernels.jax_source; do not edit.&quot;&quot;&quot;
        from typing import Any

        import jax
        import jax.numpy as jnp
        import jax.scipy.linalg
        import jax.scipy.special as jsp
        from jax.typing import ArrayLike

        jax.config.update(&quot;jax_enable_x64&quot;, True)


        def kernel(x: Any) -&gt; jax.Array:
            &quot;&quot;&quot;Compute \`result\` from the inputs.&quot;&quot;&quot;
            x = (x[0], jnp.asarray(x[1]))
            result = x[1]
            return jnp.asarray(result)

        return kernel

    _kernel_gradient = _build_kernel_gradient()

    def _build_kernel_logdensity():
        &quot;&quot;&quot;Generated by ReactiveKernels.jax_source; do not edit.&quot;&quot;&quot;
        from typing import Any

        import jax
        import jax.numpy as jnp
        import jax.scipy.linalg
        import jax.scipy.special as jsp
        from jax.typing import ArrayLike

        jax.config.update(&quot;jax_enable_x64&quot;, True)


        def kernel(x: Any) -&gt; jax.Array:
            &quot;&quot;&quot;Compute \`result\` from the inputs.&quot;&quot;&quot;
            x = (x[0], jnp.asarray(x[1]))
            result = x[0]
            return jnp.asarray(result, dtype=jnp.float64)

        return kernel

    _kernel_logdensity = _build_kernel_logdensity()

    def _build_kernel_residual_3():
        &quot;&quot;&quot;Generated by ReactiveKernels.jax_source; do not edit.&quot;&quot;&quot;
        import numpy as np
        import scipy.special as ssp
        from typing import Any

        import jax
        import jax.numpy as jnp
        import jax.scipy.linalg
        import jax.scipy.special as jsp
        from jax.typing import ArrayLike

        jax.config.update(&quot;jax_enable_x64&quot;, True)


        def _rk_empty_reduction(value: Any, valid: ArrayLike, message: str) -&gt; Any:
            # A reduction of an array without entries, which JAX cannot trace: \`value\`
            # stands in for it, and the module raises \`message\` wherever the
            # reduction runs (\`valid\` is false).
            _rk_check(valid, message)
            return value


        def _rk_check(valid: ArrayLike, message: str) -&gt; None:
            # ReactiveKernels._runtime_check: raises when the program runs on values
            # that fail the check.
            def check(v):
                import numpy as np
                if not np.all(v):
                    raise ValueError(message)
            # A plate checks all active lanes together. Re-entering checked
            # batches outer vmap axes too; an empty axis executes no checks.
            @jax.custom_batching.custom_vmap
            def checked(v):
                # Keep a successful check on the device, including inside scans.
                jax.lax.cond(jnp.all(v), lambda: None, lambda: jax.debug.callback(check, v))
                return ()
            @checked.def_vmap
            def checked_batch(axis_size, in_batched, v):
                if axis_size:
                    # The lanes&#39; flags are stored first. Without the barrier the GPU
                    # compiler puts what computes them into the reducing kernel.
                    checked(jnp.all(jax.lax.optimization_barrier(v)))
                return (), ()
            # Indexed reads may batch this call: every lane shares its failure guard.
            checked_batch._rk_checks_all_lanes = True
            checked(valid)


        def kernel(p: ArrayLike, momentum: ArrayLike) -&gt; jax.Array:
            &quot;&quot;&quot;Compute \`residual\` from the inputs.&quot;&quot;&quot;
            p = jnp.asarray(p)
            momentum = jnp.asarray(momentum)
            residual = (lambda entries: jnp.max(entries) if entries.size != 0 else _rk_empty_reduction(jnp.zeros((), dtype=entries.dtype), False, &quot;reducing over an empty collection is not allowed&quot;))(jnp.abs(p - momentum))
            return jnp.asarray(residual, dtype=jnp.float64)

        return kernel

    _kernel_residual_3 = _build_kernel_residual_3()

    def _build_kernel_residual_4():
        &quot;&quot;&quot;Generated by ReactiveKernels.jax_source; do not edit.&quot;&quot;&quot;
        import numpy as np
        import scipy.special as ssp
        from typing import Any

        import jax
        import jax.numpy as jnp
        import jax.scipy.linalg
        import jax.scipy.special as jsp
        from jax.typing import ArrayLike

        jax.config.update(&quot;jax_enable_x64&quot;, True)


        def _rk_empty_reduction(value: Any, valid: ArrayLike, message: str) -&gt; Any:
            # A reduction of an array without entries, which JAX cannot trace: \`value\`
            # stands in for it, and the module raises \`message\` wherever the
            # reduction runs (\`valid\` is false).
            _rk_check(valid, message)
            return value


        def _rk_check(valid: ArrayLike, message: str) -&gt; None:
            # ReactiveKernels._runtime_check: raises when the program runs on values
            # that fail the check.
            def check(v):
                import numpy as np
                if not np.all(v):
                    raise ValueError(message)
            # A plate checks all active lanes together. Re-entering checked
            # batches outer vmap axes too; an empty axis executes no checks.
            @jax.custom_batching.custom_vmap
            def checked(v):
                # Keep a successful check on the device, including inside scans.
                jax.lax.cond(jnp.all(v), lambda: None, lambda: jax.debug.callback(check, v))
                return ()
            @checked.def_vmap
            def checked_batch(axis_size, in_batched, v):
                if axis_size:
                    # The lanes&#39; flags are stored first. Without the barrier the GPU
                    # compiler puts what computes them into the reducing kernel.
                    checked(jnp.all(jax.lax.optimization_barrier(v)))
                return (), ()
            # Indexed reads may batch this call: every lane shares its failure guard.
            checked_batch._rk_checks_all_lanes = True
            checked(valid)


        def kernel(q: ArrayLike, position: ArrayLike) -&gt; jax.Array:
            &quot;&quot;&quot;Compute \`residual\` from the inputs.&quot;&quot;&quot;
            q = jnp.asarray(q)
            position = jnp.asarray(position)
            residual = (lambda entries: jnp.max(entries) if entries.size != 0 else _rk_empty_reduction(jnp.zeros((), dtype=entries.dtype), False, &quot;reducing over an empty collection is not allowed&quot;))(jnp.abs(q - position))
            return jnp.asarray(residual, dtype=jnp.float64)

        return kernel

    _kernel_residual_4 = _build_kernel_residual_4()

    def _build_kernel_reverse_error():
        &quot;&quot;&quot;Generated by ReactiveKernels.jax_source; do not edit.&quot;&quot;&quot;
        import numpy as np
        import scipy.special as ssp
        from typing import Any

        import jax
        import jax.numpy as jnp
        import jax.scipy.linalg
        import jax.scipy.special as jsp
        from jax.typing import ArrayLike

        jax.config.update(&quot;jax_enable_x64&quot;, True)


        def _rk_empty_reduction(value: Any, valid: ArrayLike, message: str) -&gt; Any:
            # A reduction of an array without entries, which JAX cannot trace: \`value\`
            # stands in for it, and the module raises \`message\` wherever the
            # reduction runs (\`valid\` is false).
            _rk_check(valid, message)
            return value


        def _rk_check(valid: ArrayLike, message: str) -&gt; None:
            # ReactiveKernels._runtime_check: raises when the program runs on values
            # that fail the check.
            def check(v):
                import numpy as np
                if not np.all(v):
                    raise ValueError(message)
            # A plate checks all active lanes together. Re-entering checked
            # batches outer vmap axes too; an empty axis executes no checks.
            @jax.custom_batching.custom_vmap
            def checked(v):
                # Keep a successful check on the device, including inside scans.
                jax.lax.cond(jnp.all(v), lambda: None, lambda: jax.debug.callback(check, v))
                return ()
            @checked.def_vmap
            def checked_batch(axis_size, in_batched, v):
                if axis_size:
                    # The lanes&#39; flags are stored first. Without the barrier the GPU
                    # compiler puts what computes them into the reducing kernel.
                    checked(jnp.all(jax.lax.optimization_barrier(v)))
                return (), ()
            # Indexed reads may batch this call: every lane shares its failure guard.
            checked_batch._rk_checks_all_lanes = True
            checked(valid)


        def kernel(position: ArrayLike, input_position: ArrayLike, momentum: ArrayLike, input_momentum: ArrayLike) -&gt; jax.Array:
            &quot;&quot;&quot;Compute \`reverse_error\` from the inputs.&quot;&quot;&quot;
            position = jnp.asarray(position)
            input_position = jnp.asarray(input_position)
            momentum = jnp.asarray(momentum)
            input_momentum = jnp.asarray(input_momentum)
            reverse_error = jnp.maximum((lambda entries: jnp.max(entries) if entries.size != 0 else _rk_empty_reduction(jnp.zeros((), dtype=entries.dtype), False, &quot;reducing over an empty collection is not allowed&quot;))(jnp.abs(position - input_position)), (lambda entries_2: jnp.max(entries_2) if entries_2.size != 0 else _rk_empty_reduction(jnp.zeros((), dtype=entries_2.dtype), False, &quot;reducing over an empty collection is not allowed&quot;))(jnp.abs(momentum + input_momentum)))
            return jnp.asarray(reverse_error, dtype=jnp.float64)

        return kernel

    _kernel_reverse_error = _build_kernel_reverse_error()

    def _build_kernel_log_acceptance():
        &quot;&quot;&quot;Generated by ReactiveKernels.jax_source; do not edit.&quot;&quot;&quot;
        from typing import Any

        import jax
        import jax.numpy as jnp
        import jax.scipy.linalg
        import jax.scipy.special as jsp
        from jax.typing import ArrayLike

        jax.config.update(&quot;jax_enable_x64&quot;, True)


        def _proposal_log_acceptance(log_ratio: ArrayLike, logdensity: ArrayLike) -&gt; jax.Array:
            &quot;&quot;&quot;Compute \`_proposal_log_acceptance\` from its authored source.&quot;&quot;&quot;
            return jnp.where(jnp.isnan(log_ratio) | (logdensity == jnp.inf), -jnp.inf, jnp.minimum(jnp.zeros_like(log_ratio), log_ratio))


        def kernel(energy_change: ArrayLike, logdensity: ArrayLike) -&gt; jax.Array:
            &quot;&quot;&quot;Compute \`log_acceptance\` from the inputs.&quot;&quot;&quot;
            proposal_log_acceptance = _proposal_log_acceptance(energy_change, logdensity)
            log_acceptance = proposal_log_acceptance
            return jnp.asarray(log_acceptance, dtype=jnp.float64)

        return kernel

    _kernel_log_acceptance = _build_kernel_log_acceptance()

    def _build_kernel_accepted():
        &quot;&quot;&quot;Generated by ReactiveKernels.jax_source; do not edit.&quot;&quot;&quot;
        import numpy as np
        import scipy.special as ssp
        from typing import Any

        import jax
        import jax.numpy as jnp
        import jax.scipy.linalg
        import jax.scipy.special as jsp
        from jax.typing import ArrayLike

        jax.config.update(&quot;jax_enable_x64&quot;, True)


        def _rk_check(valid: ArrayLike, message: str) -&gt; None:
            # ReactiveKernels._runtime_check: raises when the program runs on values
            # that fail the check.
            def check(v):
                import numpy as np
                if not np.all(v):
                    raise ValueError(message)
            # A plate checks all active lanes together. Re-entering checked
            # batches outer vmap axes too; an empty axis executes no checks.
            @jax.custom_batching.custom_vmap
            def checked(v):
                # Keep a successful check on the device, including inside scans.
                jax.lax.cond(jnp.all(v), lambda: None, lambda: jax.debug.callback(check, v))
                return ()
            @checked.def_vmap
            def checked_batch(axis_size, in_batched, v):
                if axis_size:
                    # The lanes&#39; flags are stored first. Without the barrier the GPU
                    # compiler puts what computes them into the reducing kernel.
                    checked(jnp.all(jax.lax.optimization_barrier(v)))
                return (), ()
            # Indexed reads may batch this call: every lane shares its failure guard.
            checked_batch._rk_checks_all_lanes = True
            checked(valid)


        def kernel(uniform: ArrayLike, log_acceptance: ArrayLike) -&gt; jax.Array:
            &quot;&quot;&quot;Compute \`accepted\` from the inputs.&quot;&quot;&quot;
            _rk_check(jnp.all(jnp.logical_not(uniform &lt; 0)), &quot;DomainError: log of a negative real value&quot;)
            accepted = jnp.log(uniform) &lt; log_acceptance
            return jnp.asarray(accepted, dtype=jnp.bool_)

        return kernel

    _kernel_accepted = _build_kernel_accepted()


    return SimpleNamespace(transition=transition, INPUTS=INPUTS, OUTPUTS=OUTPUTS)

_default = bind()
transition = _default.transition
INPUTS = _default.INPUTS
OUTPUTS = _default.OUTPUTS
</code></pre></details></div></div><h2 id="The-implicit-leapfrog" tabindex="-1">The implicit leapfrog <a class="header-anchor" href="#The-implicit-leapfrog" aria-label="Permalink to “The implicit leapfrog”">​</a></h2><p>The phase point states the Hamiltonian and its derivatives once.</p><div class="language-julia" dir="ltr"><button title="Copy code" data-copied="Copied" class="copy"></button><span class="lang">julia</span><pre class="shiki shiki-themes github-light github-dark" style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;--shiki-light-bg:#fff;--shiki-dark-bg:#24292e;" tabindex="0" dir="ltr"><code><span class="line"><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF;">@kernel</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF;"> riemannian_phasepoint</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">(position, momentum, control, value_and_gradient, metric_and_jacobian,</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">        metric_only, factorize, position_derivative) </span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">=</span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;"> begin</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">    logdensity, gradient </span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">=</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF;"> value_and_gradient</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">(position, control)</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">    metric, metric_jacobian </span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">=</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF;"> metric_and_jacobian</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">(position, control)</span></span>
<span class="line"><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF;">    @recipe</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;"> metric </span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">=</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF;"> metric_only</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">(position, control)</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">    factor, precision, log_volume </span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">=</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF;"> factorize</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">(metric)</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">    velocity </span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">=</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;"> precision </span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">*</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;"> momentum</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">    energy </span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">=</span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;"> -</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">logdensity </span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">+</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;"> log_volume </span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">+</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF;"> dot</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">(momentum, velocity) </span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">/</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF;"> 2</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">    dH_dq </span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">=</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF;"> position_derivative</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">(gradient, precision, velocity, metric_jacobian)</span></span>
<span class="line"><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">end</span></span></code></pre></div><p>At fixed position, solve for the half-step momentum. Holding that momentum fixed, solve the trapezoidal position update. Finally evaluate the force at the new phase point to complete the second half-kick.</p>`,10),i(`div`,c,[i(`mjx-container`,l,[(a(),t(`svg`,u,[...o[0]||=[e(`<g stroke="currentColor" fill="currentColor" stroke-width="0" transform="scale(1,-1)"><g data-mml-node="math" data-latex="\\begin{aligned}
p_{1/2}&amp;=p_0-\\tfrac\\epsilon2\\,\\partial_q H(q_0,p_{1/2}),\\\\
q_1&amp;=q_0+\\tfrac\\epsilon2\\bigl(\\partial_p H(q_0,p_{1/2})+\\partial_p H(q_1,p_{1/2})\\bigr).
\\end{aligned}
"><g data-mml-node="mtable" data-latex="\\begin{aligned}
p_{1/2}&amp;=p_0 -\\tfrac\\epsilon2\\,\\partial_q H(q_0 ,p_{1/2}),\\\\
q_1 &amp;=q_0 +\\tfrac\\epsilon2\\bigl(\\partial_p H(q_0 ,p_{1/2})+\\partial_p H(q_1 ,p_{1/2})\\bigr).
\\end{aligned}"><g data-mml-node="mtr" data-latex="
" transform="translate(0,923.8)"><g data-mml-node="mtd"><g data-mml-node="msub" data-latex="p_{1/2}"><g data-mml-node="mi" data-latex="p"><path data-c="1D45D" d="M355 442C311 442 269 419 228 373C217 419 186 442 137 442C96 442 66 409 45 344C35 311 30 292 30 286C30 277 35 272 46 272C51 272 54 273 57 275C62 284 65 291 66 298C84 374 107 412 134 412C152 412 161 398 161 371C161 356 159 339 154 321L44-118C35-151 34-155-5-155C-23-155-32-163-32-178C-32-189-26-194-15-194C0-194 52-191 67-191C86-191 146-194 165-194C180-194 187-186 187-170C187-160 178-155 159-155C141-155 114-156 114-144C114-131 155 26 159 43C179 6 209-13 249-13C314-13 371 20 421 87C467 148 490 213 490 280C490 367 438 442 355 442M352 412C391 412 411 382 411 323C411 296 405 260 394 215C371 128 342 71 307 42C286 25 267 16 248 16C219 16 199 29 188 56C179 77 174 92 174 100L225 309C230 331 248 354 276 377C304 400 329 412 352 412Z"></path></g><g data-mml-node="TeXAtom" transform="translate(536,-176.7) scale(0.707)" data-latex="{1/2}" data-mjx-texclass="ORD"><g data-mml-node="mn" data-latex="1"><path data-c="31" d="M269 666C228 624 168 603 89 603L89 564C141 564 184 572 217 588L217 82C217 64 213 52 204 47C195 42 170 39 130 39L95 39L95 0C120 2 174 3 257 3C340 3 394 2 419 0L419 39L384 39C343 39 318 42 310 47C302 52 297 64 297 82L297 636C297 660 295 666 269 666Z"></path></g><g data-mml-node="mo" data-latex="/" transform="translate(500,0)"><path data-c="2F" d="M444 718C445 720 445 723 445 726C445 742 437 750 421 750C410 750 403 745 399 734L57-218C56-220 56-223 56-226C56-242 64-250 80-250C91-250 98-245 102-234Z"></path></g><g data-mml-node="mn" data-latex="2" transform="translate(1000,0)"><path data-c="32" d="M237 666C186 666 143 648 106 612C69 576 50 534 50 483C50 449 75 424 106 424C136 424 161 450 161 480C161 513 137 536 105 536C102 536 100 536 98 535C117 584 161 627 224 627C306 627 352 556 352 470C352 403 318 331 250 255L62 43C49 28 50 29 50 0L421 0L450 180L417 180C409 129 402 100 396 91C391 86 361 84 306 84L139 84L236 179C304 243 390 312 419 365C439 400 449 435 449 470C449 588 357 666 237 666Z"></path></g></g></g></g><g data-mml-node="mtd" transform="translate(1646.7,0)"><g data-mml-node="mstyle"><g data-mml-node="mi"></g><g data-mml-node="mo" data-latex="=" transform="translate(277.8,0)"><path data-c="3D" d="M698 367L80 367C64 367 56 359 56 344C56 329 64 321 80 321L698 321C714 321 722 329 722 344C722 356 711 367 698 367M698 179L80 179C64 179 56 171 56 156C56 141 64 133 80 133L698 133C714 133 722 141 722 156C722 169 711 179 698 179Z"></path></g><g data-mml-node="msub" data-latex="p_0" transform="translate(1333.6,0)"><g data-mml-node="mi" data-latex="p"><path data-c="1D45D" d="M355 442C311 442 269 419 228 373C217 419 186 442 137 442C96 442 66 409 45 344C35 311 30 292 30 286C30 277 35 272 46 272C51 272 54 273 57 275C62 284 65 291 66 298C84 374 107 412 134 412C152 412 161 398 161 371C161 356 159 339 154 321L44-118C35-151 34-155-5-155C-23-155-32-163-32-178C-32-189-26-194-15-194C0-194 52-191 67-191C86-191 146-194 165-194C180-194 187-186 187-170C187-160 178-155 159-155C141-155 114-156 114-144C114-131 155 26 159 43C179 6 209-13 249-13C314-13 371 20 421 87C467 148 490 213 490 280C490 367 438 442 355 442M352 412C391 412 411 382 411 323C411 296 405 260 394 215C371 128 342 71 307 42C286 25 267 16 248 16C219 16 199 29 188 56C179 77 174 92 174 100L225 309C230 331 248 354 276 377C304 400 329 412 352 412Z"></path></g><g data-mml-node="mn" transform="translate(536,-150) scale(0.707)" data-latex="0"><path data-c="30" d="M249-22C390-22 460 92 460 320C460 473 428 575 365 625C330 652 291 666 250 666C109 666 39 551 39 320C39 136 88-22 249-22M361 524C368 489 371 425 371 332C371 240 367 172 360 128C347 48 310 8 249 8C226 8 203 17 182 34C155 57 139 104 132 176C129 201 128 253 128 332C128 419 131 480 136 513C145 568 163 603 191 618C213 630 232 636 249 636C314 636 350 583 361 524Z"></path></g></g><g data-mml-node="mo" data-latex="-" transform="translate(2495.3,0)"><path data-c="2212" d="M698 270L80 270C64 270 56 263 56 250C56 237 64 230 80 230L698 230C714 230 722 237 722 250C722 262 710 270 698 270Z"></path></g><g data-mml-node="mstyle" data-latex="\\tfrac\\epsilon2" transform="translate(3495.6,0)"><g data-mml-node="mfrac"><g data-mml-node="mi" transform="translate(253.2,394) scale(0.707)" data-latex="\\epsilon"><path data-c="1D716" d="M228-11C268-11 305 0 339 22C352 31 358 38 358 43C358 55 353 61 344 61L330 54C293 30 260 18 230 18C163 18 128 72 128 142C128 168 131 195 138 222L296 222C321 222 333 229 333 242C333 254 322 260 301 260L148 260C175 349 229 393 310 393L340 393C364 393 376 400 376 413C376 425 365 431 343 431L309 431C238 431 176 407 124 358C72 309 47 250 47 179C47 71 120-11 228-11Z"></path></g><g data-mml-node="mn" transform="translate(220,-345) scale(0.707)" data-latex="2"><path data-c="32" d="M237 666C186 666 143 648 106 612C69 576 50 534 50 483C50 449 75 424 106 424C136 424 161 450 161 480C161 513 137 536 105 536C102 536 100 536 98 535C117 584 161 627 224 627C306 627 352 556 352 470C352 403 318 331 250 255L62 43C49 28 50 29 50 0L421 0L450 180L417 180C409 129 402 100 396 91C391 86 361 84 306 84L139 84L236 179C304 243 390 312 419 365C439 400 449 435 449 470C449 588 357 666 237 666Z"></path></g><rect width="553.6" height="60" x="120" y="220"></rect></g></g><g data-mml-node="mspace" data-latex="\\," transform="translate(4289.1,0)"></g><g data-mml-node="msub" data-latex="\\partial_q" transform="translate(4456.1,0)"><g data-mml-node="mi" data-latex="\\partial"><path data-c="1D715" d="M256 574C256 597 241 610 212 612C243 659 288 683 347 683C439 683 484 606 484 508C484 467 476 417 461 356C444 425 401 460 334 460C257 460 190 428 130 366C70 304 40 235 40 158C40 121 53 83 79 45C110 0 158-22 225-22C315-22 390 20 449 105C505 187 566 329 566 456C566 527 548 587 512 635C473 689 418 716 349 716C282 716 232 693 198 646C171 609 157 579 157 556C157 530 171 517 199 517C229 517 256 544 256 574M439 303C439 240 420 178 381 117C338 48 287 14 228 14C162 14 124 57 124 121C124 149 131 188 145 238C159 288 173 323 188 344C228 401 277 430 334 430C407 430 439 376 439 303Z"></path></g><g data-mml-node="mi" transform="translate(564,-150) scale(0.707)" data-latex="q"><path data-c="1D45E" d="M372 377C352 420 321 442 280 442C215 442 158 409 109 342C63 280 40 216 40 149C40 62 90-13 173-13C209-13 245 4 282 38L241-126C238-141 229-150 215-153C210-154 197-155 174-155C168-156 164-156 162-156C153-157 148-165 148-179L148-183C151-190 157-194 165-194C184-194 244-191 263-191C282-191 345-194 364-194C378-194 385-186 385-170C385-160 375-155 356-155C338-155 313-156 313-144C313-140 314-133 317-123L452 427C452 436 447 441 438 441C420 441 382 391 372 377M340 373C349 352 354 338 354 329C354 328 353 322 351 313L327 216C308 144 299 107 298 105C279 70 224 16 176 16C137 16 117 46 117 105C117 151 148 263 162 300C181 347 225 412 280 412C307 412 327 399 340 373Z"></path></g></g><g data-mml-node="mi" data-latex="H" transform="translate(5389.7,0)"><path data-c="1D43B" d="M881 668C881 678 875 683 863 683L736 680L609 683C593 683 586 674 586 659C586 652 589 647 594 646C604 645 612 644 617 644C648 643 665 641 670 640C675 639 678 636 678 631C677 628 676 622 674 613L615 375L321 375L379 602C384 623 393 636 406 641C413 643 430 644 458 644C485 644 496 644 496 668C496 678 490 683 478 683L351 680L223 683C207 683 200 674 200 659C200 652 203 647 209 646C219 645 227 644 232 644C263 643 281 641 286 640C291 639 293 636 293 631C293 629 292 623 289 613L156 82C151 60 141 47 126 42C119 40 101 39 70 39C48 39 39 37 39 15C39 5 45 0 57 0L183 3L246 2C257 2 299 0 310 0C326 0 334 8 334 24C334 34 323 39 302 39C262 39 242 43 242 52C242 52 243 55 245 68L312 336L605 336L538 68C535 53 523 43 503 40C498 39 481 39 452 39C433 39 424 31 424 15C424 5 430 0 442 0L568 3L631 2C642 2 683 0 696 0C712 0 720 8 720 24C720 34 709 39 688 39C647 39 627 43 627 52C627 52 628 55 630 68L764 602C769 623 778 636 791 641C797 643 814 644 843 644C869 644 881 644 881 668Z"></path></g><g data-mml-node="mo" data-latex="(" transform="translate(6270.7,0)"><path data-c="28" d="M318-248C327-248 332-243 332-234C332-231 330-227 327-223C275-183 233-117 202-26C175 53 161 131 161 208L161 292C161 369 175 447 202 526C233 617 275 683 327 723C330 726 332 730 332 734C332 743 327 748 318 748C317 748 314 747 311 745C251 699 201 631 160 540C121 453 101 371 101 292L101 208C101 129 121 47 160-40C201-131 251-199 311-245C314-247 317-248 318-248Z"></path></g><g data-mml-node="msub" data-latex="q_0" transform="translate(6659.7,0)"><g data-mml-node="mi" data-latex="q"><path data-c="1D45E" d="M372 377C352 420 321 442 280 442C215 442 158 409 109 342C63 280 40 216 40 149C40 62 90-13 173-13C209-13 245 4 282 38L241-126C238-141 229-150 215-153C210-154 197-155 174-155C168-156 164-156 162-156C153-157 148-165 148-179L148-183C151-190 157-194 165-194C184-194 244-191 263-191C282-191 345-194 364-194C378-194 385-186 385-170C385-160 375-155 356-155C338-155 313-156 313-144C313-140 314-133 317-123L452 427C452 436 447 441 438 441C420 441 382 391 372 377M340 373C349 352 354 338 354 329C354 328 353 322 351 313L327 216C308 144 299 107 298 105C279 70 224 16 176 16C137 16 117 46 117 105C117 151 148 263 162 300C181 347 225 412 280 412C307 412 327 399 340 373Z"></path></g><g data-mml-node="mn" transform="translate(479,-150) scale(0.707)" data-latex="0"><path data-c="30" d="M249-22C390-22 460 92 460 320C460 473 428 575 365 625C330 652 291 666 250 666C109 666 39 551 39 320C39 136 88-22 249-22M361 524C368 489 371 425 371 332C371 240 367 172 360 128C347 48 310 8 249 8C226 8 203 17 182 34C155 57 139 104 132 176C129 201 128 253 128 332C128 419 131 480 136 513C145 568 163 603 191 618C213 630 232 636 249 636C314 636 350 583 361 524Z"></path></g></g><g data-mml-node="mo" data-latex="," transform="translate(7542.3,0)"><path data-c="2C" d="M139 106C107 106 86 82 86 50C86 20 109-5 139-5C153-5 165-1 174 8L175 0C175-63 154-117 112-160C105-168 101-174 101-178C101-188 105-193 114-193C123-193 135-181 152-158C186-110 203-57 203 0C203 53 185 106 139 106Z"></path></g><g data-mml-node="msub" data-latex="p_{1/2}" transform="translate(7986.9,0)"><g data-mml-node="mi" data-latex="p"><path data-c="1D45D" d="M355 442C311 442 269 419 228 373C217 419 186 442 137 442C96 442 66 409 45 344C35 311 30 292 30 286C30 277 35 272 46 272C51 272 54 273 57 275C62 284 65 291 66 298C84 374 107 412 134 412C152 412 161 398 161 371C161 356 159 339 154 321L44-118C35-151 34-155-5-155C-23-155-32-163-32-178C-32-189-26-194-15-194C0-194 52-191 67-191C86-191 146-194 165-194C180-194 187-186 187-170C187-160 178-155 159-155C141-155 114-156 114-144C114-131 155 26 159 43C179 6 209-13 249-13C314-13 371 20 421 87C467 148 490 213 490 280C490 367 438 442 355 442M352 412C391 412 411 382 411 323C411 296 405 260 394 215C371 128 342 71 307 42C286 25 267 16 248 16C219 16 199 29 188 56C179 77 174 92 174 100L225 309C230 331 248 354 276 377C304 400 329 412 352 412Z"></path></g><g data-mml-node="TeXAtom" transform="translate(536,-176.7) scale(0.707)" data-latex="{1/2}" data-mjx-texclass="ORD"><g data-mml-node="mn" data-latex="1"><path data-c="31" d="M269 666C228 624 168 603 89 603L89 564C141 564 184 572 217 588L217 82C217 64 213 52 204 47C195 42 170 39 130 39L95 39L95 0C120 2 174 3 257 3C340 3 394 2 419 0L419 39L384 39C343 39 318 42 310 47C302 52 297 64 297 82L297 636C297 660 295 666 269 666Z"></path></g><g data-mml-node="mo" data-latex="/" transform="translate(500,0)"><path data-c="2F" d="M444 718C445 720 445 723 445 726C445 742 437 750 421 750C410 750 403 745 399 734L57-218C56-220 56-223 56-226C56-242 64-250 80-250C91-250 98-245 102-234Z"></path></g><g data-mml-node="mn" data-latex="2" transform="translate(1000,0)"><path data-c="32" d="M237 666C186 666 143 648 106 612C69 576 50 534 50 483C50 449 75 424 106 424C136 424 161 450 161 480C161 513 137 536 105 536C102 536 100 536 98 535C117 584 161 627 224 627C306 627 352 556 352 470C352 403 318 331 250 255L62 43C49 28 50 29 50 0L421 0L450 180L417 180C409 129 402 100 396 91C391 86 361 84 306 84L139 84L236 179C304 243 390 312 419 365C439 400 449 435 449 470C449 588 357 666 237 666Z"></path></g></g></g><g data-mml-node="mo" data-latex=")" transform="translate(9633.6,0)"><path data-c="29" d="M78-245C138-199 188-131 229-40C268 47 288 129 288 208L288 292C288 371 268 453 229 540C188 631 138 699 78 745C75 747 72 748 71 748C62 748 57 743 57 734C57 730 59 726 62 723C114 683 156 617 187 526C214 447 228 369 228 292L228 208C228 131 214 53 187-26C156-117 114-183 62-223C59-227 57-231 57-234C57-243 62-248 71-248C72-248 75-247 78-245Z"></path></g><g data-mml-node="mo" data-latex="," transform="translate(10022.6,0)"><path data-c="2C" d="M139 106C107 106 86 82 86 50C86 20 109-5 139-5C153-5 165-1 174 8L175 0C175-63 154-117 112-160C105-168 101-174 101-178C101-188 105-193 114-193C123-193 135-181 152-158C186-110 203-57 203 0C203 53 185 106 139 106Z"></path></g></g></g></g><g data-mml-node="mtr" data-latex="
" transform="translate(0,-701.8)"><g data-mml-node="mtd" transform="translate(764.1,0)"><g data-mml-node="msub" data-latex="q_1"><g data-mml-node="mi" data-latex="q"><path data-c="1D45E" d="M372 377C352 420 321 442 280 442C215 442 158 409 109 342C63 280 40 216 40 149C40 62 90-13 173-13C209-13 245 4 282 38L241-126C238-141 229-150 215-153C210-154 197-155 174-155C168-156 164-156 162-156C153-157 148-165 148-179L148-183C151-190 157-194 165-194C184-194 244-191 263-191C282-191 345-194 364-194C378-194 385-186 385-170C385-160 375-155 356-155C338-155 313-156 313-144C313-140 314-133 317-123L452 427C452 436 447 441 438 441C420 441 382 391 372 377M340 373C349 352 354 338 354 329C354 328 353 322 351 313L327 216C308 144 299 107 298 105C279 70 224 16 176 16C137 16 117 46 117 105C117 151 148 263 162 300C181 347 225 412 280 412C307 412 327 399 340 373Z"></path></g><g data-mml-node="mn" transform="translate(479,-150) scale(0.707)" data-latex="1"><path data-c="31" d="M269 666C228 624 168 603 89 603L89 564C141 564 184 572 217 588L217 82C217 64 213 52 204 47C195 42 170 39 130 39L95 39L95 0C120 2 174 3 257 3C340 3 394 2 419 0L419 39L384 39C343 39 318 42 310 47C302 52 297 64 297 82L297 636C297 660 295 666 269 666Z"></path></g></g></g><g data-mml-node="mtd" transform="translate(1646.7,0)"><g data-mml-node="mstyle"><g data-mml-node="mi"></g><g data-mml-node="mo" data-latex="=" transform="translate(277.8,0)"><path data-c="3D" d="M698 367L80 367C64 367 56 359 56 344C56 329 64 321 80 321L698 321C714 321 722 329 722 344C722 356 711 367 698 367M698 179L80 179C64 179 56 171 56 156C56 141 64 133 80 133L698 133C714 133 722 141 722 156C722 169 711 179 698 179Z"></path></g><g data-mml-node="msub" data-latex="q_0" transform="translate(1333.6,0)"><g data-mml-node="mi" data-latex="q"><path data-c="1D45E" d="M372 377C352 420 321 442 280 442C215 442 158 409 109 342C63 280 40 216 40 149C40 62 90-13 173-13C209-13 245 4 282 38L241-126C238-141 229-150 215-153C210-154 197-155 174-155C168-156 164-156 162-156C153-157 148-165 148-179L148-183C151-190 157-194 165-194C184-194 244-191 263-191C282-191 345-194 364-194C378-194 385-186 385-170C385-160 375-155 356-155C338-155 313-156 313-144C313-140 314-133 317-123L452 427C452 436 447 441 438 441C420 441 382 391 372 377M340 373C349 352 354 338 354 329C354 328 353 322 351 313L327 216C308 144 299 107 298 105C279 70 224 16 176 16C137 16 117 46 117 105C117 151 148 263 162 300C181 347 225 412 280 412C307 412 327 399 340 373Z"></path></g><g data-mml-node="mn" transform="translate(479,-150) scale(0.707)" data-latex="0"><path data-c="30" d="M249-22C390-22 460 92 460 320C460 473 428 575 365 625C330 652 291 666 250 666C109 666 39 551 39 320C39 136 88-22 249-22M361 524C368 489 371 425 371 332C371 240 367 172 360 128C347 48 310 8 249 8C226 8 203 17 182 34C155 57 139 104 132 176C129 201 128 253 128 332C128 419 131 480 136 513C145 568 163 603 191 618C213 630 232 636 249 636C314 636 350 583 361 524Z"></path></g></g><g data-mml-node="mo" data-latex="+" transform="translate(2438.3,0)"><path data-c="2B" d="M698 274L413 274L413 559C413 575 405 583 389 583C373 583 365 575 365 559L365 274L80 274C64 274 56 266 56 250C56 234 64 226 80 226L365 226L365-59C365-75 373-83 389-83C405-83 413-75 413-59L413 226L698 226C714 226 722 234 722 250C722 263 711 274 698 274Z"></path></g><g data-mml-node="mstyle" data-latex="\\tfrac\\epsilon2" transform="translate(3438.6,0)"><g data-mml-node="mfrac"><g data-mml-node="mi" transform="translate(253.2,394) scale(0.707)" data-latex="\\epsilon"><path data-c="1D716" d="M228-11C268-11 305 0 339 22C352 31 358 38 358 43C358 55 353 61 344 61L330 54C293 30 260 18 230 18C163 18 128 72 128 142C128 168 131 195 138 222L296 222C321 222 333 229 333 242C333 254 322 260 301 260L148 260C175 349 229 393 310 393L340 393C364 393 376 400 376 413C376 425 365 431 343 431L309 431C238 431 176 407 124 358C72 309 47 250 47 179C47 71 120-11 228-11Z"></path></g><g data-mml-node="mn" transform="translate(220,-345) scale(0.707)" data-latex="2"><path data-c="32" d="M237 666C186 666 143 648 106 612C69 576 50 534 50 483C50 449 75 424 106 424C136 424 161 450 161 480C161 513 137 536 105 536C102 536 100 536 98 535C117 584 161 627 224 627C306 627 352 556 352 470C352 403 318 331 250 255L62 43C49 28 50 29 50 0L421 0L450 180L417 180C409 129 402 100 396 91C391 86 361 84 306 84L139 84L236 179C304 243 390 312 419 365C439 400 449 435 449 470C449 588 357 666 237 666Z"></path></g><rect width="553.6" height="60" x="120" y="220"></rect></g></g><g data-mml-node="TeXAtom" data-latex="\\bigl(" data-mjx-texclass="OPEN" transform="translate(4232.1,0)"><g data-mml-node="mo"><path data-c="28" d="M444-472C455-472 461-466 461-455C461-449 459-445 454-442C382-387 325-294 282-164C245-53 226 57 226 164L226 336C226 443 245 552 282 664C325 793 382 886 454 942C459 945 461 949 461 955C461 966 455 972 444 972C440 972 437 971 434 968C353 905 285 809 232 681C181 560 156 445 156 336L156 164C156 55 181-60 232-181C285-310 353-405 434-468C437-471 440-472 444-472Z"></path></g></g><g data-mml-node="msub" data-latex="\\partial_p" transform="translate(4755.1,0)"><g data-mml-node="mi" data-latex="\\partial"><path data-c="1D715" d="M256 574C256 597 241 610 212 612C243 659 288 683 347 683C439 683 484 606 484 508C484 467 476 417 461 356C444 425 401 460 334 460C257 460 190 428 130 366C70 304 40 235 40 158C40 121 53 83 79 45C110 0 158-22 225-22C315-22 390 20 449 105C505 187 566 329 566 456C566 527 548 587 512 635C473 689 418 716 349 716C282 716 232 693 198 646C171 609 157 579 157 556C157 530 171 517 199 517C229 517 256 544 256 574M439 303C439 240 420 178 381 117C338 48 287 14 228 14C162 14 124 57 124 121C124 149 131 188 145 238C159 288 173 323 188 344C228 401 277 430 334 430C407 430 439 376 439 303Z"></path></g><g data-mml-node="mi" transform="translate(564,-150) scale(0.707)" data-latex="p"><path data-c="1D45D" d="M355 442C311 442 269 419 228 373C217 419 186 442 137 442C96 442 66 409 45 344C35 311 30 292 30 286C30 277 35 272 46 272C51 272 54 273 57 275C62 284 65 291 66 298C84 374 107 412 134 412C152 412 161 398 161 371C161 356 159 339 154 321L44-118C35-151 34-155-5-155C-23-155-32-163-32-178C-32-189-26-194-15-194C0-194 52-191 67-191C86-191 146-194 165-194C180-194 187-186 187-170C187-160 178-155 159-155C141-155 114-156 114-144C114-131 155 26 159 43C179 6 209-13 249-13C314-13 371 20 421 87C467 148 490 213 490 280C490 367 438 442 355 442M352 412C391 412 411 382 411 323C411 296 405 260 394 215C371 128 342 71 307 42C286 25 267 16 248 16C219 16 199 29 188 56C179 77 174 92 174 100L225 309C230 331 248 354 276 377C304 400 329 412 352 412Z"></path></g></g><g data-mml-node="mi" data-latex="H" transform="translate(5724.8,0)"><path data-c="1D43B" d="M881 668C881 678 875 683 863 683L736 680L609 683C593 683 586 674 586 659C586 652 589 647 594 646C604 645 612 644 617 644C648 643 665 641 670 640C675 639 678 636 678 631C677 628 676 622 674 613L615 375L321 375L379 602C384 623 393 636 406 641C413 643 430 644 458 644C485 644 496 644 496 668C496 678 490 683 478 683L351 680L223 683C207 683 200 674 200 659C200 652 203 647 209 646C219 645 227 644 232 644C263 643 281 641 286 640C291 639 293 636 293 631C293 629 292 623 289 613L156 82C151 60 141 47 126 42C119 40 101 39 70 39C48 39 39 37 39 15C39 5 45 0 57 0L183 3L246 2C257 2 299 0 310 0C326 0 334 8 334 24C334 34 323 39 302 39C262 39 242 43 242 52C242 52 243 55 245 68L312 336L605 336L538 68C535 53 523 43 503 40C498 39 481 39 452 39C433 39 424 31 424 15C424 5 430 0 442 0L568 3L631 2C642 2 683 0 696 0C712 0 720 8 720 24C720 34 709 39 688 39C647 39 627 43 627 52C627 52 628 55 630 68L764 602C769 623 778 636 791 641C797 643 814 644 843 644C869 644 881 644 881 668Z"></path></g><g data-mml-node="mo" data-latex="(" transform="translate(6605.8,0)"><path data-c="28" d="M318-248C327-248 332-243 332-234C332-231 330-227 327-223C275-183 233-117 202-26C175 53 161 131 161 208L161 292C161 369 175 447 202 526C233 617 275 683 327 723C330 726 332 730 332 734C332 743 327 748 318 748C317 748 314 747 311 745C251 699 201 631 160 540C121 453 101 371 101 292L101 208C101 129 121 47 160-40C201-131 251-199 311-245C314-247 317-248 318-248Z"></path></g><g data-mml-node="msub" data-latex="q_0" transform="translate(6994.8,0)"><g data-mml-node="mi" data-latex="q"><path data-c="1D45E" d="M372 377C352 420 321 442 280 442C215 442 158 409 109 342C63 280 40 216 40 149C40 62 90-13 173-13C209-13 245 4 282 38L241-126C238-141 229-150 215-153C210-154 197-155 174-155C168-156 164-156 162-156C153-157 148-165 148-179L148-183C151-190 157-194 165-194C184-194 244-191 263-191C282-191 345-194 364-194C378-194 385-186 385-170C385-160 375-155 356-155C338-155 313-156 313-144C313-140 314-133 317-123L452 427C452 436 447 441 438 441C420 441 382 391 372 377M340 373C349 352 354 338 354 329C354 328 353 322 351 313L327 216C308 144 299 107 298 105C279 70 224 16 176 16C137 16 117 46 117 105C117 151 148 263 162 300C181 347 225 412 280 412C307 412 327 399 340 373Z"></path></g><g data-mml-node="mn" transform="translate(479,-150) scale(0.707)" data-latex="0"><path data-c="30" d="M249-22C390-22 460 92 460 320C460 473 428 575 365 625C330 652 291 666 250 666C109 666 39 551 39 320C39 136 88-22 249-22M361 524C368 489 371 425 371 332C371 240 367 172 360 128C347 48 310 8 249 8C226 8 203 17 182 34C155 57 139 104 132 176C129 201 128 253 128 332C128 419 131 480 136 513C145 568 163 603 191 618C213 630 232 636 249 636C314 636 350 583 361 524Z"></path></g></g><g data-mml-node="mo" data-latex="," transform="translate(7877.3,0)"><path data-c="2C" d="M139 106C107 106 86 82 86 50C86 20 109-5 139-5C153-5 165-1 174 8L175 0C175-63 154-117 112-160C105-168 101-174 101-178C101-188 105-193 114-193C123-193 135-181 152-158C186-110 203-57 203 0C203 53 185 106 139 106Z"></path></g><g data-mml-node="msub" data-latex="p_{1/2}" transform="translate(8322,0)"><g data-mml-node="mi" data-latex="p"><path data-c="1D45D" d="M355 442C311 442 269 419 228 373C217 419 186 442 137 442C96 442 66 409 45 344C35 311 30 292 30 286C30 277 35 272 46 272C51 272 54 273 57 275C62 284 65 291 66 298C84 374 107 412 134 412C152 412 161 398 161 371C161 356 159 339 154 321L44-118C35-151 34-155-5-155C-23-155-32-163-32-178C-32-189-26-194-15-194C0-194 52-191 67-191C86-191 146-194 165-194C180-194 187-186 187-170C187-160 178-155 159-155C141-155 114-156 114-144C114-131 155 26 159 43C179 6 209-13 249-13C314-13 371 20 421 87C467 148 490 213 490 280C490 367 438 442 355 442M352 412C391 412 411 382 411 323C411 296 405 260 394 215C371 128 342 71 307 42C286 25 267 16 248 16C219 16 199 29 188 56C179 77 174 92 174 100L225 309C230 331 248 354 276 377C304 400 329 412 352 412Z"></path></g><g data-mml-node="TeXAtom" transform="translate(536,-176.7) scale(0.707)" data-latex="{1/2}" data-mjx-texclass="ORD"><g data-mml-node="mn" data-latex="1"><path data-c="31" d="M269 666C228 624 168 603 89 603L89 564C141 564 184 572 217 588L217 82C217 64 213 52 204 47C195 42 170 39 130 39L95 39L95 0C120 2 174 3 257 3C340 3 394 2 419 0L419 39L384 39C343 39 318 42 310 47C302 52 297 64 297 82L297 636C297 660 295 666 269 666Z"></path></g><g data-mml-node="mo" data-latex="/" transform="translate(500,0)"><path data-c="2F" d="M444 718C445 720 445 723 445 726C445 742 437 750 421 750C410 750 403 745 399 734L57-218C56-220 56-223 56-226C56-242 64-250 80-250C91-250 98-245 102-234Z"></path></g><g data-mml-node="mn" data-latex="2" transform="translate(1000,0)"><path data-c="32" d="M237 666C186 666 143 648 106 612C69 576 50 534 50 483C50 449 75 424 106 424C136 424 161 450 161 480C161 513 137 536 105 536C102 536 100 536 98 535C117 584 161 627 224 627C306 627 352 556 352 470C352 403 318 331 250 255L62 43C49 28 50 29 50 0L421 0L450 180L417 180C409 129 402 100 396 91C391 86 361 84 306 84L139 84L236 179C304 243 390 312 419 365C439 400 449 435 449 470C449 588 357 666 237 666Z"></path></g></g></g><g data-mml-node="mo" data-latex=")" transform="translate(9968.7,0)"><path data-c="29" d="M78-245C138-199 188-131 229-40C268 47 288 129 288 208L288 292C288 371 268 453 229 540C188 631 138 699 78 745C75 747 72 748 71 748C62 748 57 743 57 734C57 730 59 726 62 723C114 683 156 617 187 526C214 447 228 369 228 292L228 208C228 131 214 53 187-26C156-117 114-183 62-223C59-227 57-231 57-234C57-243 62-248 71-248C72-248 75-247 78-245Z"></path></g><g data-mml-node="mo" data-latex="+" transform="translate(10579.9,0)"><path data-c="2B" d="M698 274L413 274L413 559C413 575 405 583 389 583C373 583 365 575 365 559L365 274L80 274C64 274 56 266 56 250C56 234 64 226 80 226L365 226L365-59C365-75 373-83 389-83C405-83 413-75 413-59L413 226L698 226C714 226 722 234 722 250C722 263 711 274 698 274Z"></path></g><g data-mml-node="msub" data-latex="\\partial_p" transform="translate(11580.1,0)"><g data-mml-node="mi" data-latex="\\partial"><path data-c="1D715" d="M256 574C256 597 241 610 212 612C243 659 288 683 347 683C439 683 484 606 484 508C484 467 476 417 461 356C444 425 401 460 334 460C257 460 190 428 130 366C70 304 40 235 40 158C40 121 53 83 79 45C110 0 158-22 225-22C315-22 390 20 449 105C505 187 566 329 566 456C566 527 548 587 512 635C473 689 418 716 349 716C282 716 232 693 198 646C171 609 157 579 157 556C157 530 171 517 199 517C229 517 256 544 256 574M439 303C439 240 420 178 381 117C338 48 287 14 228 14C162 14 124 57 124 121C124 149 131 188 145 238C159 288 173 323 188 344C228 401 277 430 334 430C407 430 439 376 439 303Z"></path></g><g data-mml-node="mi" transform="translate(564,-150) scale(0.707)" data-latex="p"><path data-c="1D45D" d="M355 442C311 442 269 419 228 373C217 419 186 442 137 442C96 442 66 409 45 344C35 311 30 292 30 286C30 277 35 272 46 272C51 272 54 273 57 275C62 284 65 291 66 298C84 374 107 412 134 412C152 412 161 398 161 371C161 356 159 339 154 321L44-118C35-151 34-155-5-155C-23-155-32-163-32-178C-32-189-26-194-15-194C0-194 52-191 67-191C86-191 146-194 165-194C180-194 187-186 187-170C187-160 178-155 159-155C141-155 114-156 114-144C114-131 155 26 159 43C179 6 209-13 249-13C314-13 371 20 421 87C467 148 490 213 490 280C490 367 438 442 355 442M352 412C391 412 411 382 411 323C411 296 405 260 394 215C371 128 342 71 307 42C286 25 267 16 248 16C219 16 199 29 188 56C179 77 174 92 174 100L225 309C230 331 248 354 276 377C304 400 329 412 352 412Z"></path></g></g><g data-mml-node="mi" data-latex="H" transform="translate(12549.8,0)"><path data-c="1D43B" d="M881 668C881 678 875 683 863 683L736 680L609 683C593 683 586 674 586 659C586 652 589 647 594 646C604 645 612 644 617 644C648 643 665 641 670 640C675 639 678 636 678 631C677 628 676 622 674 613L615 375L321 375L379 602C384 623 393 636 406 641C413 643 430 644 458 644C485 644 496 644 496 668C496 678 490 683 478 683L351 680L223 683C207 683 200 674 200 659C200 652 203 647 209 646C219 645 227 644 232 644C263 643 281 641 286 640C291 639 293 636 293 631C293 629 292 623 289 613L156 82C151 60 141 47 126 42C119 40 101 39 70 39C48 39 39 37 39 15C39 5 45 0 57 0L183 3L246 2C257 2 299 0 310 0C326 0 334 8 334 24C334 34 323 39 302 39C262 39 242 43 242 52C242 52 243 55 245 68L312 336L605 336L538 68C535 53 523 43 503 40C498 39 481 39 452 39C433 39 424 31 424 15C424 5 430 0 442 0L568 3L631 2C642 2 683 0 696 0C712 0 720 8 720 24C720 34 709 39 688 39C647 39 627 43 627 52C627 52 628 55 630 68L764 602C769 623 778 636 791 641C797 643 814 644 843 644C869 644 881 644 881 668Z"></path></g><g data-mml-node="mo" data-latex="(" transform="translate(13430.8,0)"><path data-c="28" d="M318-248C327-248 332-243 332-234C332-231 330-227 327-223C275-183 233-117 202-26C175 53 161 131 161 208L161 292C161 369 175 447 202 526C233 617 275 683 327 723C330 726 332 730 332 734C332 743 327 748 318 748C317 748 314 747 311 745C251 699 201 631 160 540C121 453 101 371 101 292L101 208C101 129 121 47 160-40C201-131 251-199 311-245C314-247 317-248 318-248Z"></path></g><g data-mml-node="msub" data-latex="q_1" transform="translate(13819.8,0)"><g data-mml-node="mi" data-latex="q"><path data-c="1D45E" d="M372 377C352 420 321 442 280 442C215 442 158 409 109 342C63 280 40 216 40 149C40 62 90-13 173-13C209-13 245 4 282 38L241-126C238-141 229-150 215-153C210-154 197-155 174-155C168-156 164-156 162-156C153-157 148-165 148-179L148-183C151-190 157-194 165-194C184-194 244-191 263-191C282-191 345-194 364-194C378-194 385-186 385-170C385-160 375-155 356-155C338-155 313-156 313-144C313-140 314-133 317-123L452 427C452 436 447 441 438 441C420 441 382 391 372 377M340 373C349 352 354 338 354 329C354 328 353 322 351 313L327 216C308 144 299 107 298 105C279 70 224 16 176 16C137 16 117 46 117 105C117 151 148 263 162 300C181 347 225 412 280 412C307 412 327 399 340 373Z"></path></g><g data-mml-node="mn" transform="translate(479,-150) scale(0.707)" data-latex="1"><path data-c="31" d="M269 666C228 624 168 603 89 603L89 564C141 564 184 572 217 588L217 82C217 64 213 52 204 47C195 42 170 39 130 39L95 39L95 0C120 2 174 3 257 3C340 3 394 2 419 0L419 39L384 39C343 39 318 42 310 47C302 52 297 64 297 82L297 636C297 660 295 666 269 666Z"></path></g></g><g data-mml-node="mo" data-latex="," transform="translate(14702.3,0)"><path data-c="2C" d="M139 106C107 106 86 82 86 50C86 20 109-5 139-5C153-5 165-1 174 8L175 0C175-63 154-117 112-160C105-168 101-174 101-178C101-188 105-193 114-193C123-193 135-181 152-158C186-110 203-57 203 0C203 53 185 106 139 106Z"></path></g><g data-mml-node="msub" data-latex="p_{1/2}" transform="translate(15147,0)"><g data-mml-node="mi" data-latex="p"><path data-c="1D45D" d="M355 442C311 442 269 419 228 373C217 419 186 442 137 442C96 442 66 409 45 344C35 311 30 292 30 286C30 277 35 272 46 272C51 272 54 273 57 275C62 284 65 291 66 298C84 374 107 412 134 412C152 412 161 398 161 371C161 356 159 339 154 321L44-118C35-151 34-155-5-155C-23-155-32-163-32-178C-32-189-26-194-15-194C0-194 52-191 67-191C86-191 146-194 165-194C180-194 187-186 187-170C187-160 178-155 159-155C141-155 114-156 114-144C114-131 155 26 159 43C179 6 209-13 249-13C314-13 371 20 421 87C467 148 490 213 490 280C490 367 438 442 355 442M352 412C391 412 411 382 411 323C411 296 405 260 394 215C371 128 342 71 307 42C286 25 267 16 248 16C219 16 199 29 188 56C179 77 174 92 174 100L225 309C230 331 248 354 276 377C304 400 329 412 352 412Z"></path></g><g data-mml-node="TeXAtom" transform="translate(536,-176.7) scale(0.707)" data-latex="{1/2}" data-mjx-texclass="ORD"><g data-mml-node="mn" data-latex="1"><path data-c="31" d="M269 666C228 624 168 603 89 603L89 564C141 564 184 572 217 588L217 82C217 64 213 52 204 47C195 42 170 39 130 39L95 39L95 0C120 2 174 3 257 3C340 3 394 2 419 0L419 39L384 39C343 39 318 42 310 47C302 52 297 64 297 82L297 636C297 660 295 666 269 666Z"></path></g><g data-mml-node="mo" data-latex="/" transform="translate(500,0)"><path data-c="2F" d="M444 718C445 720 445 723 445 726C445 742 437 750 421 750C410 750 403 745 399 734L57-218C56-220 56-223 56-226C56-242 64-250 80-250C91-250 98-245 102-234Z"></path></g><g data-mml-node="mn" data-latex="2" transform="translate(1000,0)"><path data-c="32" d="M237 666C186 666 143 648 106 612C69 576 50 534 50 483C50 449 75 424 106 424C136 424 161 450 161 480C161 513 137 536 105 536C102 536 100 536 98 535C117 584 161 627 224 627C306 627 352 556 352 470C352 403 318 331 250 255L62 43C49 28 50 29 50 0L421 0L450 180L417 180C409 129 402 100 396 91C391 86 361 84 306 84L139 84L236 179C304 243 390 312 419 365C439 400 449 435 449 470C449 588 357 666 237 666Z"></path></g></g></g><g data-mml-node="mo" data-latex=")" transform="translate(16793.7,0)"><path data-c="29" d="M78-245C138-199 188-131 229-40C268 47 288 129 288 208L288 292C288 371 268 453 229 540C188 631 138 699 78 745C75 747 72 748 71 748C62 748 57 743 57 734C57 730 59 726 62 723C114 683 156 617 187 526C214 447 228 369 228 292L228 208C228 131 214 53 187-26C156-117 114-183 62-223C59-227 57-231 57-234C57-243 62-248 71-248C72-248 75-247 78-245Z"></path></g><g data-mml-node="TeXAtom" data-latex="\\bigr)" data-mjx-texclass="CLOSE" transform="translate(17182.7,0)"><g data-mml-node="mo"><path data-c="29" d="M89-468C170-405 238-310 291-181C342-60 367 55 367 164L367 336C367 445 342 560 291 681C238 810 170 905 89 968C85 971 82 972 79 972C68 972 62 966 62 955C62 950 64 945 68 942C140 887 198 795 241 664C278 552 297 443 297 336L297 164C297 57 278-52 241-164C198-295 140-387 68-442C64-445 62-450 62-455C62-466 68-472 79-472C82-472 86-471 89-468Z"></path></g></g><g data-mml-node="mo" data-latex="." transform="translate(17705.7,0)"><path data-c="2E" d="M192 53C192 82 168 106 139 106C110 106 86 82 86 53C86 24 110 0 139 0C168 0 192 24 192 53Z"></path></g></g></g></g></g></g></g>`,1)]]))])]),o[27]||=e(`<div class="language-julia" dir="ltr"><button title="Copy code" data-copied="Copied" class="copy"></button><span class="lang">julia</span><pre class="shiki shiki-themes github-light github-dark" style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;--shiki-light-bg:#fff;--shiki-dark-bg:#24292e;" tabindex="0" dir="ltr"><code><span class="line"><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF;">@kernel</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0;"> generalized_leapfrog!</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">(z; step_size, max_iterations, tolerance) </span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">=</span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;"> begin</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">    half_step </span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">=</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;"> step_size </span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">/</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF;"> 2</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">    q0, p0 </span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">=</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;"> z</span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">.</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">position, z</span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">.</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">momentum</span></span>
<span class="line"><span style="--shiki-light:#62687b;--shiki-dark:#818e99;">    # p = p0 - ε/2 ∂H/∂q(q0, p)</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">    converged </span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">=</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF;"> false</span></span>
<span class="line"><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">    for</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;"> _ </span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">in</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF;"> 0</span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">:</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">max_iterations</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">        p </span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">=</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;"> p0 </span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">.-</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;"> half_step </span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">.*</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;"> z</span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">.</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">dH_dq</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">        residual </span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">=</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF;"> maximum</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">(</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF;">abs</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">.(p </span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">.-</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;"> z</span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">.</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">momentum))</span></span>
<span class="line"><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF;">        isnan</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">(residual) </span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">&amp;&amp;</span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;"> return</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF;"> false</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">        converged </span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">=</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;"> residual </span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">&lt;=</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;"> tolerance</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">        converged </span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">&amp;&amp;</span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;"> break</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">        z</span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">.</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">momentum </span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">=</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;"> p</span></span>
<span class="line"><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">    end</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">    converged </span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">||</span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;"> return</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF;"> false</span></span>
<span class="line"><span style="--shiki-light:#62687b;--shiki-dark:#818e99;">    # q = q0 + ε/2 (∂H/∂p(q0, p) + ∂H/∂p(q, p))</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">    v0 </span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">=</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;"> z</span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">.</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">velocity</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">    converged </span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">=</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF;"> false</span></span>
<span class="line"><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">    for</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;"> _ </span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">in</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF;"> 0</span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">:</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">max_iterations</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">        q </span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">=</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;"> q0 </span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">.+</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;"> half_step </span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">.*</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;"> (v0 </span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">.+</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;"> z</span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">.</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">velocity)</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">        residual </span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">=</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF;"> maximum</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">(</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF;">abs</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">.(q </span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">.-</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;"> z</span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">.</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">position))</span></span>
<span class="line"><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF;">        isnan</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">(residual) </span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">&amp;&amp;</span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;"> return</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF;"> false</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">        converged </span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">=</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;"> residual </span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">&lt;=</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;"> tolerance</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">        converged </span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">&amp;&amp;</span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;"> break</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">        z</span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">.</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">position </span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">=</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;"> q</span></span>
<span class="line"><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">    end</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">    converged </span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">||</span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;"> return</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF;"> false</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">    z</span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">.</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">momentum </span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">=</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;"> z</span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">.</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">momentum </span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">.-</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;"> half_step </span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">.*</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;"> z</span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">.</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">dH_dq</span></span>
<span class="line"><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">    return</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF;"> isfinite</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">(z</span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">.</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">logdensity) </span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">&amp;</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF;"> all</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">(</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF;">isfinite</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">.(z</span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">.</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">momentum))</span></span>
<span class="line"><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">end</span></span></code></pre></div><p>Both loops update the phase point in place and stop when the largest coordinate of the residual is within the tolerance. JAX lowers the fixed-point iterations to <code>lax.while_loop</code>. A failed solve rejects the proposal. After a successful forward trajectory, the method flips momentum, integrates back, and checks the reconstruction error before allowing Metropolis acceptance.</p><h2 id="A-curved-metric-in-two-dimensions" tabindex="-1">A curved metric in two dimensions <a class="header-anchor" href="#A-curved-metric-in-two-dimensions" aria-label="Permalink to “A curved metric in two dimensions”">​</a></h2>`,3),i(`p`,null,[o[12]||=r(`Use `,-1),i(`mjx-container`,d,[(a(),t(`svg`,f,[...o[1]||=[e(`<g stroke="currentColor" fill="currentColor" stroke-width="0" transform="scale(1,-1)"><g data-mml-node="math" data-latex="G(q)=I+qq^\\mathsf{T}"><g data-mml-node="mi" data-latex="G"><path data-c="1D43A" d="M324-22C412-22 481 5 532 59C538 46 564 1 578 1C583 1 586 4 588 8C590 12 597 32 606 68L624 144C630 167 634 184 637 195C648 239 648 238 702 239C715 239 721 247 721 263C721 273 716 278 705 278C686 278 620 274 601 275L462 278C446 278 438 270 438 254C438 245 444 241 456 240C513 237 543 235 546 233C549 231 550 227 550 222C550 215 543 185 530 133C510 61 436 17 343 17C221 17 148 98 148 220C148 239 150 263 153 290C164 372 218 487 261 540C311 603 403 666 505 666C609 666 660 587 660 479C660 470 657 438 657 429C657 420 663 415 676 415C681 415 685 416 688 417C693 424 696 431 698 438L760 691C760 700 755 705 745 705C741 705 735 701 727 692L662 619C623 676 568 705 497 705C442 705 388 692 333 667C222 615 141 533 89 421C63 366 50 310 50 253C50 93 164-22 324-22Z"></path></g><g data-mml-node="mo" data-latex="(" transform="translate(786,0)"><path data-c="28" d="M318-248C327-248 332-243 332-234C332-231 330-227 327-223C275-183 233-117 202-26C175 53 161 131 161 208L161 292C161 369 175 447 202 526C233 617 275 683 327 723C330 726 332 730 332 734C332 743 327 748 318 748C317 748 314 747 311 745C251 699 201 631 160 540C121 453 101 371 101 292L101 208C101 129 121 47 160-40C201-131 251-199 311-245C314-247 317-248 318-248Z"></path></g><g data-mml-node="mi" data-latex="q" transform="translate(1175,0)"><path data-c="1D45E" d="M372 377C352 420 321 442 280 442C215 442 158 409 109 342C63 280 40 216 40 149C40 62 90-13 173-13C209-13 245 4 282 38L241-126C238-141 229-150 215-153C210-154 197-155 174-155C168-156 164-156 162-156C153-157 148-165 148-179L148-183C151-190 157-194 165-194C184-194 244-191 263-191C282-191 345-194 364-194C378-194 385-186 385-170C385-160 375-155 356-155C338-155 313-156 313-144C313-140 314-133 317-123L452 427C452 436 447 441 438 441C420 441 382 391 372 377M340 373C349 352 354 338 354 329C354 328 353 322 351 313L327 216C308 144 299 107 298 105C279 70 224 16 176 16C137 16 117 46 117 105C117 151 148 263 162 300C181 347 225 412 280 412C307 412 327 399 340 373Z"></path></g><g data-mml-node="mo" data-latex=")" transform="translate(1627,0)"><path data-c="29" d="M78-245C138-199 188-131 229-40C268 47 288 129 288 208L288 292C288 371 268 453 229 540C188 631 138 699 78 745C75 747 72 748 71 748C62 748 57 743 57 734C57 730 59 726 62 723C114 683 156 617 187 526C214 447 228 369 228 292L228 208C228 131 214 53 187-26C156-117 114-183 62-223C59-227 57-231 57-234C57-243 62-248 71-248C72-248 75-247 78-245Z"></path></g></g></g>`,1)]])),o[4]||=i(`mjx-break`,{size:`4`},`\xA0`,-1),(a(),t(`svg`,p,[...o[2]||=[e(`<g stroke="currentColor" fill="currentColor" stroke-width="0" transform="scale(1,-1)"><g data-mml-node="math" data-latex="G(q)=I+qq^\\mathsf{T}"><g data-mml-node="mo" data-latex="="><path data-c="3D" d="M698 367L80 367C64 367 56 359 56 344C56 329 64 321 80 321L698 321C714 321 722 329 722 344C722 356 711 367 698 367M698 179L80 179C64 179 56 171 56 156C56 141 64 133 80 133L698 133C714 133 722 141 722 156C722 169 711 179 698 179Z"></path></g><g data-mml-node="mi" data-latex="I" transform="translate(1055.8,0)"><path data-c="1D43C" d="M497 667C497 678 491 683 478 683L349 680L218 683C202 684 194 676 194 659C194 649 205 644 226 644C269 644 290 639 290 630C290 625 289 620 288 615L155 82C150 60 140 47 125 42C118 40 100 39 69 39C44 39 34 38 34 15C34 5 40 0 53 0L181 3L313 0C329-1 337 7 337 23C337 39 325 39 303 39C264 39 240 37 240 53C240 58 241 65 244 75L376 602C381 623 391 636 406 641C413 643 431 644 462 644C486 644 497 645 497 667Z"></path></g></g></g>`,1)]])),o[5]||=i(`mjx-break`,{size:`3`},`\xA0`,-1),(a(),t(`svg`,m,[...o[3]||=[e(`<g stroke="currentColor" fill="currentColor" stroke-width="0" transform="scale(1,-1)"><g data-mml-node="math" data-latex="G(q)=I+qq^\\mathsf{T}"><g data-mml-node="mo" data-latex="+"><path data-c="2B" d="M698 274L413 274L413 559C413 575 405 583 389 583C373 583 365 575 365 559L365 274L80 274C64 274 56 266 56 250C56 234 64 226 80 226L365 226L365-59C365-75 373-83 389-83C405-83 413-75 413-59L413 226L698 226C714 226 722 234 722 250C722 263 711 274 698 274Z"></path></g><g data-mml-node="mi" data-latex="q" transform="translate(1000.2,0)"><path data-c="1D45E" d="M372 377C352 420 321 442 280 442C215 442 158 409 109 342C63 280 40 216 40 149C40 62 90-13 173-13C209-13 245 4 282 38L241-126C238-141 229-150 215-153C210-154 197-155 174-155C168-156 164-156 162-156C153-157 148-165 148-179L148-183C151-190 157-194 165-194C184-194 244-191 263-191C282-191 345-194 364-194C378-194 385-186 385-170C385-160 375-155 356-155C338-155 313-156 313-144C313-140 314-133 317-123L452 427C452 436 447 441 438 441C420 441 382 391 372 377M340 373C349 352 354 338 354 329C354 328 353 322 351 313L327 216C308 144 299 107 298 105C279 70 224 16 176 16C137 16 117 46 117 105C117 151 148 263 162 300C181 347 225 412 280 412C307 412 327 399 340 373Z"></path></g><g data-mml-node="msup" data-latex="q^\\mathsf{T}" transform="translate(1452.2,0)"><g data-mml-node="mi" data-latex="q"><path data-c="1D45E" d="M372 377C352 420 321 442 280 442C215 442 158 409 109 342C63 280 40 216 40 149C40 62 90-13 173-13C209-13 245 4 282 38L241-126C238-141 229-150 215-153C210-154 197-155 174-155C168-156 164-156 162-156C153-157 148-165 148-179L148-183C151-190 157-194 165-194C184-194 244-191 263-191C282-191 345-194 364-194C378-194 385-186 385-170C385-160 375-155 356-155C338-155 313-156 313-144C313-140 314-133 317-123L452 427C452 436 447 441 438 441C420 441 382 391 372 377M340 373C349 352 354 338 354 329C354 328 353 322 351 313L327 216C308 144 299 107 298 105C279 70 224 16 176 16C137 16 117 46 117 105C117 151 148 263 162 300C181 347 225 412 280 412C307 412 327 399 340 373Z"></path></g><g data-mml-node="TeXAtom" transform="translate(535.3,363) scale(0.707)" data-latex="\\mathsf{T}" data-mjx-texclass="ORD"><g data-mml-node="mi" data-latex="T"><path data-c="1D5B3" d="M644 616L644 688L36 688L36 616L190 616C198 617 204 617 208 617L293 617L293 0L388 0L388 617L472 617C476 617 482 617 490 616Z"></path></g></g></g></g></g>`,1)]]))]),o[13]||=r(` and `,-1),i(`mjx-container`,h,[(a(),t(`svg`,g,[...o[6]||=[e(`<g stroke="currentColor" fill="currentColor" stroke-width="0" transform="scale(1,-1)"><g data-mml-node="math" data-latex="\\ell(q)=-q^\\mathsf{T}q/2"><g data-mml-node="mi" data-latex="\\ell"><path data-c="2113" d="M317 392C371 473 398 551 398 624C398 678 377 705 336 705C297 705 260 676 223 617C200 580 182 547 169 517C117 398 91 284 91 176L17 104C13 99 11 95 11 92C11 81 16 75 27 75C31 75 53 95 94 135C108 37 146-12 207-12C244-12 289 11 341 58C357 72 365 82 365 88C365 99 360 104 349 104C346 104 341 101 334 94C282 43 240 18 209 18C172 18 153 59 153 142C153 202 152 195 178 221C227 270 274 327 317 392M337 675C357 675 367 659 367 628C367 521 300 396 165 252C179 331 229 515 262 585C291 645 316 675 337 675Z"></path></g><g data-mml-node="mo" data-latex="(" transform="translate(417,0)"><path data-c="28" d="M318-248C327-248 332-243 332-234C332-231 330-227 327-223C275-183 233-117 202-26C175 53 161 131 161 208L161 292C161 369 175 447 202 526C233 617 275 683 327 723C330 726 332 730 332 734C332 743 327 748 318 748C317 748 314 747 311 745C251 699 201 631 160 540C121 453 101 371 101 292L101 208C101 129 121 47 160-40C201-131 251-199 311-245C314-247 317-248 318-248Z"></path></g><g data-mml-node="mi" data-latex="q" transform="translate(806,0)"><path data-c="1D45E" d="M372 377C352 420 321 442 280 442C215 442 158 409 109 342C63 280 40 216 40 149C40 62 90-13 173-13C209-13 245 4 282 38L241-126C238-141 229-150 215-153C210-154 197-155 174-155C168-156 164-156 162-156C153-157 148-165 148-179L148-183C151-190 157-194 165-194C184-194 244-191 263-191C282-191 345-194 364-194C378-194 385-186 385-170C385-160 375-155 356-155C338-155 313-156 313-144C313-140 314-133 317-123L452 427C452 436 447 441 438 441C420 441 382 391 372 377M340 373C349 352 354 338 354 329C354 328 353 322 351 313L327 216C308 144 299 107 298 105C279 70 224 16 176 16C137 16 117 46 117 105C117 151 148 263 162 300C181 347 225 412 280 412C307 412 327 399 340 373Z"></path></g><g data-mml-node="mo" data-latex=")" transform="translate(1258,0)"><path data-c="29" d="M78-245C138-199 188-131 229-40C268 47 288 129 288 208L288 292C288 371 268 453 229 540C188 631 138 699 78 745C75 747 72 748 71 748C62 748 57 743 57 734C57 730 59 726 62 723C114 683 156 617 187 526C214 447 228 369 228 292L228 208C228 131 214 53 187-26C156-117 114-183 62-223C59-227 57-231 57-234C57-243 62-248 71-248C72-248 75-247 78-245Z"></path></g></g></g>`,1)]])),o[9]||=i(`mjx-break`,{size:`4`},`\xA0`,-1),(a(),t(`svg`,_,[...o[7]||=[i(`g`,{stroke:`currentColor`,fill:`currentColor`,"stroke-width":`0`,transform:`scale(1,-1)`},[i(`g`,{"data-mml-node":`math`,"data-latex":`\\ell(q)=-q^\\mathsf{T}q/2`},[i(`g`,{"data-mml-node":`mo`,"data-latex":`=`},[i(`path`,{"data-c":`3D`,d:`M698 367L80 367C64 367 56 359 56 344C56 329 64 321 80 321L698 321C714 321 722 329 722 344C722 356 711 367 698 367M698 179L80 179C64 179 56 171 56 156C56 141 64 133 80 133L698 133C714 133 722 141 722 156C722 169 711 179 698 179Z`})])])],-1)]])),o[10]||=i(`mjx-break`,{size:`4`},`\xA0`,-1),(a(),t(`svg`,v,[...o[8]||=[e(`<g stroke="currentColor" fill="currentColor" stroke-width="0" transform="scale(1,-1)"><g data-mml-node="math" data-latex="\\ell(q)=-q^\\mathsf{T}q/2"><g data-mml-node="mo" data-latex="-"><path data-c="2212" d="M698 270L80 270C64 270 56 263 56 250C56 237 64 230 80 230L698 230C714 230 722 237 722 250C722 262 710 270 698 270Z"></path></g><g data-mml-node="msup" data-latex="q^\\mathsf{T}" transform="translate(778,0)"><g data-mml-node="mi" data-latex="q"><path data-c="1D45E" d="M372 377C352 420 321 442 280 442C215 442 158 409 109 342C63 280 40 216 40 149C40 62 90-13 173-13C209-13 245 4 282 38L241-126C238-141 229-150 215-153C210-154 197-155 174-155C168-156 164-156 162-156C153-157 148-165 148-179L148-183C151-190 157-194 165-194C184-194 244-191 263-191C282-191 345-194 364-194C378-194 385-186 385-170C385-160 375-155 356-155C338-155 313-156 313-144C313-140 314-133 317-123L452 427C452 436 447 441 438 441C420 441 382 391 372 377M340 373C349 352 354 338 354 329C354 328 353 322 351 313L327 216C308 144 299 107 298 105C279 70 224 16 176 16C137 16 117 46 117 105C117 151 148 263 162 300C181 347 225 412 280 412C307 412 327 399 340 373Z"></path></g><g data-mml-node="TeXAtom" transform="translate(535.3,363) scale(0.707)" data-latex="\\mathsf{T}" data-mjx-texclass="ORD"><g data-mml-node="mi" data-latex="T"><path data-c="1D5B3" d="M644 616L644 688L36 688L36 616L190 616C198 617 204 617 208 617L293 617L293 0L388 0L388 617L472 617C476 617 482 617 490 616Z"></path></g></g></g><g data-mml-node="mi" data-latex="q" transform="translate(1844.8,0)"><path data-c="1D45E" d="M372 377C352 420 321 442 280 442C215 442 158 409 109 342C63 280 40 216 40 149C40 62 90-13 173-13C209-13 245 4 282 38L241-126C238-141 229-150 215-153C210-154 197-155 174-155C168-156 164-156 162-156C153-157 148-165 148-179L148-183C151-190 157-194 165-194C184-194 244-191 263-191C282-191 345-194 364-194C378-194 385-186 385-170C385-160 375-155 356-155C338-155 313-156 313-144C313-140 314-133 317-123L452 427C452 436 447 441 438 441C420 441 382 391 372 377M340 373C349 352 354 338 354 329C354 328 353 322 351 313L327 216C308 144 299 107 298 105C279 70 224 16 176 16C137 16 117 46 117 105C117 151 148 263 162 300C181 347 225 412 280 412C307 412 327 399 340 373Z"></path></g><g data-mml-node="mo" data-latex="/" transform="translate(2296.8,0)"><path data-c="2F" d="M444 718C445 720 445 723 445 726C445 742 437 750 421 750C410 750 403 745 399 734L57-218C56-220 56-223 56-226C56-242 64-250 80-250C91-250 98-245 102-234Z"></path></g><g data-mml-node="mn" data-latex="2" transform="translate(2796.8,0)"><path data-c="32" d="M237 666C186 666 143 648 106 612C69 576 50 534 50 483C50 449 75 424 106 424C136 424 161 450 161 480C161 513 137 536 105 536C102 536 100 536 98 535C117 584 161 627 224 627C306 627 352 556 352 470C352 403 318 331 250 255L62 43C49 28 50 29 50 0L421 0L450 180L417 180C409 129 402 100 396 91C391 86 361 84 306 84L139 84L236 179C304 243 390 312 419 365C439 400 449 435 449 470C449 588 357 666 237 666Z"></path></g></g></g>`,1)]]))]),o[14]||=r(`. Start at `,-1),o[15]||=i(`code`,null,`[0.25, -0.5]`,-1),o[16]||=r(`, supply normal noise `,-1),o[17]||=i(`code`,null,`[0.5, 0.375]`,-1),o[18]||=r(` and uniform `,-1),o[19]||=i(`code`,null,`0.2`,-1),o[20]||=r(`, and take three steps of size `,-1),o[21]||=i(`code`,null,`0.125`,-1),o[22]||=r(`. The initial momentum is `,-1),i(`mjx-container`,y,[(a(),t(`svg`,b,[...o[11]||=[e(`<g stroke="currentColor" fill="currentColor" stroke-width="0" transform="scale(1,-1)"><g data-mml-node="math" data-latex="L(q)\\xi"><g data-mml-node="mi" data-latex="L"><path data-c="1D43F" d="M520 667C520 678 513 683 500 683L354 680L223 683C208 684 200 676 200 659C200 652 203 647 209 646C218 645 226 644 231 644C262 643 279 641 284 640C289 639 292 636 292 631C292 629 291 623 288 613L156 82C150 60 140 47 125 42C119 40 101 39 70 39C49 39 39 31 39 15C39 5 49 0 70 0L527 0C552 0 554 0 561 19L639 233C642 240 643 245 643 248C643 258 638 263 627 263C617 263 612 254 607 240C588 191 570 154 555 131C518 75 455 39 363 39L270 39C259 39 252 39 249 40C242 40 239 42 239 45C239 47 241 54 244 67L377 601C383 624 396 637 415 642C421 643 442 644 478 644C506 644 520 644 520 667Z"></path></g><g data-mml-node="mo" data-latex="(" transform="translate(681,0)"><path data-c="28" d="M318-248C327-248 332-243 332-234C332-231 330-227 327-223C275-183 233-117 202-26C175 53 161 131 161 208L161 292C161 369 175 447 202 526C233 617 275 683 327 723C330 726 332 730 332 734C332 743 327 748 318 748C317 748 314 747 311 745C251 699 201 631 160 540C121 453 101 371 101 292L101 208C101 129 121 47 160-40C201-131 251-199 311-245C314-247 317-248 318-248Z"></path></g><g data-mml-node="mi" data-latex="q" transform="translate(1070,0)"><path data-c="1D45E" d="M372 377C352 420 321 442 280 442C215 442 158 409 109 342C63 280 40 216 40 149C40 62 90-13 173-13C209-13 245 4 282 38L241-126C238-141 229-150 215-153C210-154 197-155 174-155C168-156 164-156 162-156C153-157 148-165 148-179L148-183C151-190 157-194 165-194C184-194 244-191 263-191C282-191 345-194 364-194C378-194 385-186 385-170C385-160 375-155 356-155C338-155 313-156 313-144C313-140 314-133 317-123L452 427C452 436 447 441 438 441C420 441 382 391 372 377M340 373C349 352 354 338 354 329C354 328 353 322 351 313L327 216C308 144 299 107 298 105C279 70 224 16 176 16C137 16 117 46 117 105C117 151 148 263 162 300C181 347 225 412 280 412C307 412 327 399 340 373Z"></path></g><g data-mml-node="mo" data-latex=")" transform="translate(1522,0)"><path data-c="29" d="M78-245C138-199 188-131 229-40C268 47 288 129 288 208L288 292C288 371 268 453 229 540C188 631 138 699 78 745C75 747 72 748 71 748C62 748 57 743 57 734C57 730 59 726 62 723C114 683 156 617 187 526C214 447 228 369 228 292L228 208C228 131 214 53 187-26C156-117 114-183 62-223C59-227 57-231 57-234C57-243 62-248 71-248C72-248 75-247 78-245Z"></path></g><g data-mml-node="mi" data-latex="\\xi" transform="translate(1911,0)"><path data-c="1D709" d="M101 420C101 375 121 340 161 315C69 244 23 174 23 105C23 70 40 42 52 24C69 7 86-6 105-16C154-37 226-64 286-88C307-98 318-101 318-127C318-152 299-175 274-175C246-175 218-165 190-144C185-141 180-139 177-139C168-139 163-144 163-153C163-158 169-165 180-174C207-195 238-205 274-205C331-205 380-152 380-95C380-58 364-34 331-21L271 2C242 13 222 20 211 25L152 48C105 67 81 96 81 133C81 200 149 271 198 297C222 289 251 285 284 285C347 285 379 296 379 319C379 340 351 350 295 350C265 350 238 346 214 339C196 358 187 382 187 412C187 485 239 549 291 575C304 561 325 554 355 554C416 554 446 566 446 589C446 610 418 620 361 620C338 620 318 618 301 615C299 624 298 633 298 643C298 652 300 665 303 680C303 691 298 697 287 697C272 697 265 679 265 644C265 637 267 626 271 609C190 584 101 516 101 420M362 590C376 590 389 589 400 587C388 585 373 584 356 584C343 584 333 585 326 588C335 589 347 590 362 590M294 320C309 320 323 319 334 318C323 315 307 314 287 314C274 314 262 315 253 318C265 319 279 320 294 320Z"></path></g></g></g>`,1)]]))]),o[23]||=r(`. The two fixed-point solves allow up to 50 iterations each, with tolerance `,-1),o[24]||=i(`code`,null,`32eps(Float64)`,-1),o[25]||=r(`.`,-1)]),o[28]||=e(`<table tabindex="0"><thead><tr><th>Quantity</th><th>Julia</th><th>JAX</th></tr></thead><tbody><tr><td>Returned position</td><td><code>[0.4105391055, -0.3204559029]</code></td><td><code>[0.4105391055, -0.3204559029]</code></td></tr><tr><td>Returned momentum</td><td><code>[0.282962265, 0.6237067138]</code></td><td><code>[0.282962265, 0.6237067138]</code></td></tr><tr><td>Reverse reconstruction error</td><td><code>9.55e-15</code></td><td><code>9.66e-15</code></td></tr><tr><td>Forward / reverse convergence</td><td><code>true / true</code></td><td><code>true / true</code></td></tr><tr><td>Accepted</td><td><code>true</code></td><td><code>true</code></td></tr></tbody></table><p>The two backends follow the same trajectory. Their reconstruction errors differ in the last bits of the arithmetic.</p><p>From the package checkout, run the Julia script with <code>julia --project=. examples/samplers/riemannian.jl</code>. The JAX script imports the tracked module from <code>generated/samplers/jax</code>.</p><details class="kernel-full-source"><summary>Julia example</summary><a href="/ReactiveKernelMethods.jl/dev/files/examples/samplers/riemannian.jl" download="riemannian.jl">Download riemannian.jl</a><pre tabindex="0" aria-label="riemannian.jl"><code>using ReactiveKernelMethods, LinearAlgebra

q = [0.25, -0.5]
draw = [0.5, 0.375]
joint(q, _) = (-dot(q, q) / 2, -q)
function geometry(q, control)
    d = length(q)
    G = Matrix{eltype(q)}(I, d, d) + q*q&#39;
    dG = [(i == k)*q[j] + (j == k)*q[i] for i in 1:d, j in 1:d, k in 1:d]
    G, dG
end
sampler = riemannian_hmc(joint, geometry; position=q, noise=draw, uniform=0.2,
    step_size=0.125, n_steps=3, cached=joint(q, ()))
native = prepare_julia(sampler)
result = transition!(native)
println(result)
</code></pre></details><details class="kernel-full-source"><summary>JAX example</summary><a href="/ReactiveKernelMethods.jl/dev/files/examples/samplers/riemannian.py" download="riemannian.py">Download riemannian.py</a><pre tabindex="0" aria-label="riemannian.py"><code>import sys

# Imports may read installed Julia package trees; never add bytecode there.
sys.dont_write_bytecode = True

import emitted  # noqa: F401  (import path for the emitted modules)
import jax
import jax.numpy as jnp
import riemannian as module

q = jnp.array([0.25, -0.5], dtype=jnp.float64)
draw = jnp.array([0.5, 0.375], dtype=q.dtype)
def joint(q, control):
    return -jnp.dot(q, q) / 2, -q
value, gradient = joint(q, ())
def metric(q):
    return jnp.eye(q.size, dtype=q.dtype) + jnp.outer(q, q)

def geometry(q, control):
    return metric(q), jax.jacfwd(metric)(q)

bound = module.bind(value_and_gradient=joint, metric_and_jacobian=geometry)
tol = 32 * jnp.finfo(q.dtype).eps
args = (q, (), draw, 0.2, 0.125, 3, 50, tol, 16*tol, value, gradient)
out = dict(zip(bound.OUTPUTS, jax.jit(bound.transition)(*args)))
for name, result in out.items():
    print(name, result.tolist())
</code></pre></details>`,5)])}]]);export{o as __pageData,x as default};