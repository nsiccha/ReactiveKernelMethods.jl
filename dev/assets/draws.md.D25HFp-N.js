import{at as e,it as t,n,yt as r}from"./chunks/framework.Dv6LW42v.js";var i=JSON.parse(`{"title":"Random draws","description":"","frontmatter":{},"headers":[],"relativePath":"draws.md","filePath":"draws.md","lastUpdated":0}`),a=n({name:`draws.md`},[[`render`,function(n,i,a,o,s,c){return r(),t(`div`,null,[...i[0]||=[e(`<h1 id="Random-draws" tabindex="-1">Random draws <a class="header-anchor" href="#Random-draws" aria-label="Permalink to “Random draws”">​</a></h1><p>A method draws its random numbers where a paper writes them: <code>p ~ N(0, M)</code> becomes a line of the update. The update calls <code>rand</code>, <code>randn</code> or <code>randexp</code> on a stream, which it receives or makes itself.</p><h2 id="The-calls" tabindex="-1">The calls <a class="header-anchor" href="#The-calls" aria-label="Permalink to “The calls”">​</a></h2><table tabindex="0"><thead><tr><th style="text-align:left;">Call</th><th style="text-align:left;">Draw</th></tr></thead><tbody><tr><td style="text-align:left;"><code>rand(rng)</code></td><td style="text-align:left;">a uniform number in the open interval (0, 1)</td></tr><tr><td style="text-align:left;"><code>rand(rng, Bool)</code></td><td style="text-align:left;">a fair coin</td></tr><tr><td style="text-align:left;"><code>rand(rng, 1:n)</code></td><td style="text-align:left;">a uniform index from 1 to <code>n</code>; <code>n</code> can differ from call to call</td></tr><tr><td style="text-align:left;"><code>rand(rng, length(x))</code></td><td style="text-align:left;">a vector of uniform numbers, as long as <code>x</code>, and <code>Float32</code> where <code>x</code> is a <code>Float32</code> vector</td></tr><tr><td style="text-align:left;"><code>randn(rng)</code></td><td style="text-align:left;">a standard normal number</td></tr><tr><td style="text-align:left;"><code>randn(rng, length(x))</code></td><td style="text-align:left;">a vector of standard normal numbers, as long as <code>x</code>, and <code>Float32</code> where <code>x</code> is a <code>Float32</code> vector</td></tr><tr><td style="text-align:left;"><code>rand(rng, Float64, length(x))</code>, <code>randn(rng, Float64, length(x))</code></td><td style="text-align:left;">the same vectors as 64-bit numbers, whatever <code>x</code> is</td></tr><tr><td style="text-align:left;"><code>randexp(rng)</code></td><td style="text-align:left;">an exponential number with rate 1</td></tr></tbody></table><h2 id="The-stream" tabindex="-1">The stream <a class="header-anchor" href="#The-stream" aria-label="Permalink to “The stream”">​</a></h2><p><code>rng</code> is a stream made with <code>random_stream(key)</code>: the pair of a key and a counter. A draw is number <code>counter</code> of the stream <code>key</code>, and it moves the counter on by the number of values it took. The same key and counter always give the same number, so a step that receives the same stream repeats itself.</p><p><code>random_stream(seed, t, 0)</code> is the stream of transition <code>t</code> of the chain <code>seed</code>. A chain that gives each transition its own stream is the same whatever calls it is split into and wherever it stands in a batch.</p><div class="language-julia" dir="ltr"><button title="Copy code" data-copied="Copied" class="copy"></button><span class="lang">julia</span><pre class="shiki shiki-themes github-light github-dark" style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;--shiki-light-bg:#fff;--shiki-dark-bg:#24292e;" tabindex="0" dir="ltr"><code><span class="line"><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">function</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0;"> hmc_chain</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">(value_and_gradient, position, seed, n; options</span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">...</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">)</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">    step </span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">=</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF;"> hamiltonian_monte_carlo</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">(value_and_gradient; position, options</span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">...</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">, rng</span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">=</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF;">random_stream</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">(seed, </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF;">1</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">, </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF;">0</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">))</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">    prepared </span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">=</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF;"> prepare_julia</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">(step)</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">    out </span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">=</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF;"> transition!</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">(prepared)</span></span>
<span class="line"><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">    for</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;"> t </span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">in</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF;"> 2</span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">:</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">n</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">        out </span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">=</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF;"> transition!</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">(prepared; position</span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">=</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">out</span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">.</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">position, rng</span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">=</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF;">random_stream</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">(seed, t, </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF;">0</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">))</span></span>
<span class="line"><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">    end</span></span>
<span class="line"><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF;">    copy</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">(out</span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">.</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">position)</span></span>
<span class="line"><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">end</span></span></code></pre></div><p>A transition that draws from <code>rng</code> also returns <code>rng</code>, the stream after its draws. Pass it to the next transition to continue one stream instead.</p><p>An update can also make a stream itself, as a named tuple of two integers, <code>key</code> and <code>counter</code>: <code>made = stream_at(n)</code>, where <code>stream_at</code> is a <code>@traceable</code> function that returns <code>(; key, counter)</code>. A draw from <code>made</code> leaves every other stream where it is. A stream made from the same values gives the same numbers again, at another step and in another chain. So make its key from something that each step and each chain has to itself. <code>test/random_draws.jl</code> draws from such a stream in an update, in a loop, under a condition and in a method without <code>!</code>.</p><h2 id="A-draw-as-the-default-of-an-argument" tabindex="-1">A draw as the default of an argument <a class="header-anchor" href="#A-draw-as-the-default-of-an-argument" aria-label="Permalink to “A draw as the default of an argument”">​</a></h2><p>A value that a caller may want to supply is an argument of the update, and its draw is the default. Hamiltonian Monte Carlo has its momentum and its acceptance uniform this way. <code>kinetic_momentum(M⁻¹, ξ)</code> is the momentum <code>M^½ ξ</code> of standard normal numbers <code>ξ</code>: the constructor gives the method <code>ξ ./ sqrt.(M⁻¹)</code> for a diagonal inverse mass and <code>L&#39; \\ ξ</code> for a matrix <code>M⁻¹ = L L&#39;</code>.</p><div class="language-julia" dir="ltr"><button title="Copy code" data-copied="Copied" class="copy"></button><span class="lang">julia</span><pre class="shiki shiki-themes github-light github-dark" style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;--shiki-light-bg:#fff;--shiki-dark-bg:#24292e;" tabindex="0" dir="ltr"><code><span class="line"><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF;">@kernel</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF;"> hmc!</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">(z; rng </span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">=</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF;"> nothing</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">, kinetic_momentum </span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">=</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF;"> nothing</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">, step_size, n_steps,</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">        momentum </span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">=</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF;"> kinetic_momentum</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">(z</span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">.</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">inverse_mass, </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF;">randn</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">(rng, </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF;">length</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">(z</span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">.</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">position))),</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">        uniform </span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">=</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0;"> rand</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">(rng)) </span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">=</span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;"> begin</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">    z</span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">.</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">momentum </span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">=</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;"> momentum</span></span></code></pre></div><p><code>hamiltonian_monte_carlo(target; position, step_size, n_steps, rng = random_stream(key))</code> builds the transition that draws both. With <code>momentum</code> and <code>uniform</code> in place of <code>rng</code> it builds the transition that takes them from its caller, which repeats a step exactly and needs no stream. Defaults are evaluated in the order they are written, as in Julia: the momentum takes the first numbers of the stream and the uniform the next one. A default sees the arguments declared before it, as <code>momentum</code> sees <code>rng</code>, and none declared after it: such a name is what it means outside the call, also where the call gives the later argument.</p><p>The method keeps the stream that it was built with as the default of <code>rng</code>. A call that gives neither a stream nor a generator starts from that stream again, so every such call draws the same numbers. Give each step of a chain its own stream, <code>transition!(prepared; rng = random_stream(seed, t, 0))</code>.</p><p><code>transition!(prepared, generator)</code> with a Julia generator takes one key from it for the step. An error in the other inputs is found first and leaves the generator as it was.</p><h2 id="Draws-in-the-body,-in-a-loop-and-in-a-branch" tabindex="-1">Draws in the body, in a loop and in a branch <a class="header-anchor" href="#Draws-in-the-body,-in-a-loop-and-in-a-branch" aria-label="Permalink to “Draws in the body, in a loop and in a branch”">​</a></h2><p>A draw can stand anywhere in the body. This is the HMC step with each draw where it is used; a caller can repeat it with the same stream, and cannot supply the momentum itself.</p><div class="language-julia" dir="ltr"><button title="Copy code" data-copied="Copied" class="copy"></button><span class="lang">julia</span><pre class="shiki shiki-themes github-light github-dark" style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;--shiki-light-bg:#fff;--shiki-dark-bg:#24292e;" tabindex="0" dir="ltr"><code><span class="line"><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF;">@kernel</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0;"> hmc_in_body!</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">(z; rng, step_size, n_steps) </span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">=</span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;"> begin</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">    z</span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">.</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">momentum </span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">=</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF;"> randn</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">(rng, </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF;">length</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">(z</span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">.</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">position)) </span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">./</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF;"> sqrt</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">.(z</span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">.</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">inverse_mass)</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">    z0 </span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">=</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF;"> copy</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">(z)</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">    finite_gradient </span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">=</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF;"> all</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">(</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF;">isfinite</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">.(z0</span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">.</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">gradient))</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">    energy0 </span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">=</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF;"> _from_usable_point</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">(z0</span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">.</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">energy, z0</span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">.</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">logdensity, finite_gradient)</span></span>
<span class="line"><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">    for</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;"> _ </span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">in</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF;"> 1</span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">:</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">n_steps</span></span>
<span class="line"><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF;">        leapfrog!</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">(z; step_size)</span></span>
<span class="line"><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">    end</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">    energy_error </span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">=</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;"> z</span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">.</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">energy </span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">-</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;"> energy0</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">    log_acceptance </span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">=</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF;"> _proposal_log_acceptance</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">(</span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">-</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">energy_error, z</span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">.</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">logdensity)</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">    accepted </span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">=</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF;"> log</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">(</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF;">rand</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">(rng)) </span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">&lt;</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;"> log_acceptance</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">    accepted </span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">||</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF;"> copy!</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">(z, z0)</span></span>
<span class="line"><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">    return</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;"> accepted, log_acceptance, energy_error</span></span>
<span class="line"><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">end</span></span></code></pre></div><p><code>_from_usable_point</code> and <code>_proposal_log_acceptance</code> are the package&#39;s own: the refusal of a start that no chain leaves, and the rule by which every sampler here takes a proposal (<a href="./samplers/hmc">Hamiltonian Monte Carlo</a> shows it).</p><p>Two draws in one call come in Julia&#39;s order: the arguments from left to right, and those after a <code>;</code> last. In <code>f(randn(rng); scale=randn(rng))</code> the first number is the positional argument&#39;s.</p><p>A draw in a loop or a branch moves the stream on only when it runs. The first update below draws until a value lies between <code>low</code> and <code>high</code>. The second takes an exponential draw only when a coin shows heads.</p><div class="language-julia" dir="ltr"><button title="Copy code" data-copied="Copied" class="copy"></button><span class="lang">julia</span><pre class="shiki shiki-themes github-light github-dark" style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;--shiki-light-bg:#fff;--shiki-dark-bg:#24292e;" tabindex="0" dir="ltr"><code><span class="line"><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF;">@kernel</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0;"> truncated_normal!</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">(s; rng, low, high, limit) </span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">=</span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;"> begin</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">    tries </span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">=</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF;"> 0</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">    candidate </span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">=</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;"> s</span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">.</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">value</span></span>
<span class="line"><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">    while</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;"> tries </span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">&lt;</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;"> limit</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">        tries </span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">+=</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF;"> 1</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">        candidate </span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">=</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF;"> randn</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">(rng)</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">        inside </span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">=</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;"> (low </span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">&lt;=</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;"> candidate) </span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">&amp;</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;"> (candidate </span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">&lt;=</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;"> high)</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">        inside </span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">&amp;&amp;</span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;"> break</span></span>
<span class="line"><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">    end</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">    s</span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">.</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">x </span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">=</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;"> candidate</span></span>
<span class="line"><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">    return</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;"> tries</span></span>
<span class="line"><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">end</span></span></code></pre></div><div class="language-julia" dir="ltr"><button title="Copy code" data-copied="Copied" class="copy"></button><span class="lang">julia</span><pre class="shiki shiki-themes github-light github-dark" style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;--shiki-light-bg:#fff;--shiki-dark-bg:#24292e;" tabindex="0" dir="ltr"><code><span class="line"><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF;">@kernel</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0;"> coin_walk!</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">(s; rng, n_moves) </span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">=</span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;"> begin</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">    scale </span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">=</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF;"> one</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">(s</span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">.</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">value)</span></span>
<span class="line"><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">    if</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF;"> rand</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">(rng, Bool)</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">        scale </span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">=</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF;"> randexp</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">(rng)</span></span>
<span class="line"><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">    end</span></span>
<span class="line"><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">    for</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;"> _ </span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">in</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF;"> 1</span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">:</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">n_moves</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">        s</span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">.</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">x </span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">=</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;"> s</span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">.</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">value </span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">+</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF;"> ifelse</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">(</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF;">rand</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">(rng, Bool), scale, </span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">-</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">scale)</span></span>
<span class="line"><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">    end</span></span>
<span class="line"><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">    return</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;"> scale</span></span>
<span class="line"><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">end</span></span></code></pre></div><p>In a batch, every chain has its own stream and its own counter, so the result of a chain does not depend on the chains beside it.</p><h2 id="A-drawn-index" tabindex="-1">A drawn index <a class="header-anchor" href="#A-drawn-index" aria-label="Permalink to “A drawn index”">​</a></h2><p>The index that <code>rand(rng, 1:n)</code> returns can choose the entry that is written. This is one step of reservoir sampling.</p><div class="language-julia" dir="ltr"><button title="Copy code" data-copied="Copied" class="copy"></button><span class="lang">julia</span><pre class="shiki shiki-themes github-light github-dark" style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;--shiki-light-bg:#fff;--shiki-dark-bg:#24292e;" tabindex="0" dir="ltr"><code><span class="line"><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF;">@kernel</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0;"> keep!</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">(s; rng, item, seen) </span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">=</span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;"> begin</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">    slot </span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">=</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF;"> rand</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">(rng, </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF;">1</span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">:</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">seen)</span></span>
<span class="line"><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">    if</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;"> slot </span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">&lt;=</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF;"> length</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">(s</span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">.</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">kept)</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">        s</span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">.</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">kept[slot] </span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">=</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;"> item</span></span>
<span class="line"><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">    end</span></span>
<span class="line"><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">    return</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;"> slot</span></span>
<span class="line"><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">end</span></span></code></pre></div><h2 id="Draws-named-by-purpose-and-position" tabindex="-1">Draws named by purpose and position <a class="header-anchor" href="#Draws-named-by-purpose-and-position" aria-label="Permalink to “Draws named by purpose and position”">​</a></h2><p>With one counter, the place of a draw in the stream depends on the draws before it. A draw that must stay where it is when another draw is skipped or added names its own place instead: a stream for a purpose and an index, and a position in that stream. The functions are ReactiveKernels&#39; <code>random_fold</code>, <code>random_uniform</code>, <code>random_normal</code> and <code>random_bool</code> on the stream&#39;s key.</p><div class="language-julia" dir="ltr"><button title="Copy code" data-copied="Copied" class="copy"></button><span class="lang">julia</span><pre class="shiki shiki-themes github-light github-dark" style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;--shiki-light-bg:#fff;--shiki-dark-bg:#24292e;" tabindex="0" dir="ltr"><code><span class="line"><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF;">@kernel</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0;"> tree_draws!</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">(s; rng, doubling, leaf) </span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">=</span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;"> begin</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">    directions </span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">=</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF;"> random_fold</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">(rng</span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">.</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">key, </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF;">1</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">)                        </span><span style="--shiki-light:#62687b;--shiki-dark:#818e99;"># purpose 1: the direction of each doubling</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">    choices </span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">=</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF;"> random_fold</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">(</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF;">random_fold</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">(rng</span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">.</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">key, </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF;">2</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">), doubling)    </span><span style="--shiki-light:#62687b;--shiki-dark:#818e99;"># purpose 2: the leaf choices of this doubling</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">    forward </span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">=</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF;"> random_bool</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">(directions, doubling)</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">    uniform </span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">=</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF;"> random_uniform</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">(choices, leaf)</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">    s</span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">.</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">x </span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">=</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;"> s</span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">.</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">value </span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">+</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;"> uniform</span></span>
<span class="line"><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">    return</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;"> forward, uniform</span></span>
<span class="line"><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">end</span></span></code></pre></div><p>&quot;Leaf choice, doubling 3, leaf 5&quot; is draw 5 of the stream that the purpose 2 and the doubling 3 give. The stream&#39;s counter plays no part in these draws. NUTS draws this way from one integer for each chain: see <a href="./samplers/nuts">No-U-Turn sampler</a>.</p><h2 id="What-is-the-same-on-every-target" tabindex="-1">What is the same on every target <a class="header-anchor" href="#What-is-the-same-on-every-target" aria-label="Permalink to “What is the same on every target”">​</a></h2><p>Each draw is one equation of the method, over ReactiveKernels&#39; counter-based draws (Threefry2x32 with 20 rounds). Compiled Julia, JAX and C++ are generated from that one equation.</p><ul><li><p>Uniform numbers, coins and indices have the same bits on every target.</p></li><li><p>Normal and exponential numbers can differ in the last places, where a target rounds <code>log</code>, <code>sqrt</code> or a fused multiply-add differently. <code>test/random_draws.py</code> holds compiled Julia and JAX on the same processor to 8 units in the last place.</p></li><li><p>The draws are not the numbers that Julia&#39;s own generators give for a seed.</p></li></ul><h2 id="A-Float32-method" tabindex="-1">A <code>Float32</code> method <a class="header-anchor" href="#A-Float32-method" aria-label="Permalink to “A Float32 method”">​</a></h2><p>A draw is a 64-bit number. A vector of draws as long as a <code>Float32</code> vector is <code>Float32</code>, so that <code>randn(rng, length(x))</code> can stand where <code>x</code> stands: the normal numbers are the 64-bit ones rounded, and the uniform numbers are the 64-bit ones rounded toward zero, which keeps them between 0 and 1. <code>hamiltonian_monte_carlo</code> and <code>metropolis_hastings</code> with a <code>Float32</code> position and a stream draw this way. Their acceptance test compares the logarithm of the 64-bit uniform number.</p><p>The vector can be an input of the method or a vector that the method computes in the lines before the draw. The build chooses the type of a draw where it builds the draw. It has the type of an input by then, and for a computed vector it asks the lines before the draw. A draw as long as a computed vector so has the float type of that vector: <code>Float32</code> for a <code>Float32</code> vector, and 64-bit numbers for a <code>Float64</code> vector and for a vector of integers. <code>test/random_draws.jl</code> draws as long as a computed vector of each of the three, and holds those numbers from the interpreter and from compiled Julia. It also asks the build which draw it took, so that a build which did not find the vector&#39;s type fails the test. Up to 0.1.96 the build did not ask, and a draw as long as a computed <code>Float32</code> vector was 64-bit numbers.</p><p>A draw as long as a <code>Float32</code> matrix is a vector of 64-bit numbers, as it is for a <code>Float64</code> matrix, whether the matrix is an input or computed. Only a vector can stand where the vector of draws stands. <code>test/random_draws.jl</code> draws as long as a <code>Float32</code> matrix of one row and of several rows, given and computed.</p><p>Where the lines before the draw do not give the vector&#39;s type, the build takes a draw that converts its numbers when the method runs, to the float type of the vector&#39;s elements. That is the same rule: <code>Float32</code> numbers for a <code>Float32</code> vector, and the 64-bit numbers as they are for a <code>Float64</code> vector and for a vector of integers. No test has a method whose own draw gets there, so <code>test/random_draws.jl</code> calls the two updates of that draw by name, for a <code>Float32</code>, a <code>Float64</code> and an <code>Int</code> vector. One thing differs in that place: a <code>Float32</code> matrix gets <code>Float32</code> numbers there, since the build does not know there that it is no vector.</p><p>A draw written with its type, <code>rand(rng, Float64, length(x))</code> or <code>randn(rng, Float64, length(x))</code>, is a vector of 64-bit numbers for every <code>x</code>.</p><p>A JAX module of such a method runs without JAX&#39;s 64-bit mode and draws in 32 bits. Its coins and indices are Julia&#39;s, its uniform numbers are the 64-bit ones rounded toward zero, and its normal numbers agree with Julia&#39;s to <code>Float32</code> rounding. A transition whose acceptance probability lies within rounding of its uniform number can therefore decide differently in Julia and in JAX.</p><p>Such a module holds an integer in 32 bits, so a key beyond 32 bits cannot enter it as an integer. The key of <code>random_stream(seed, t, 0)</code> is such a key: it is <code>random_fold(seed, t)</code>, a full 64-bit number. It enters a 32-bit module as one of JAX&#39;s typed keys, made from the key&#39;s two 32-bit words, the high word first:</p><div class="language-python" dir="ltr"><button title="Copy code" data-copied="Copied" class="copy"></button><span class="lang">python</span><pre class="shiki shiki-themes github-light github-dark" style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;--shiki-light-bg:#fff;--shiki-dark-bg:#24292e;" tabindex="0" dir="ltr"><code><span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">bits </span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">=</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;"> key </span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">%</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF;"> 2</span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">**</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF;">64</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">typed </span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">=</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;"> jax.random.wrap_key_data(jnp.asarray(np.array([bits </span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">&gt;&gt;</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF;"> 32</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">, bits </span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">&amp;</span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;"> 0x</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF;">FFFFFFFF</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">], </span><span style="--shiki-light:#c13617;--shiki-dark:#FFAB70;">dtype</span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">=</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">np.uint32)), </span><span style="--shiki-light:#c13617;--shiki-dark:#FFAB70;">impl</span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">=</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF;">&quot;threefry2x32&quot;</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">)</span></span></code></pre></div><p><code>test/random_draws.jl</code> gives the <code>hmc</code> module two such streams and holds each step to compiled Julia&#39;s: the decision exactly, the position and the logarithm of the acceptance probability to <code>Float32</code> rounding. The stream that the step returns has to be the one it was given: its key as a typed key of the same two words, and its counter the one that compiled Julia returns. A stream whose key fits in 32 bits is given as a 32-bit integer there, as before. Up to 0.1.96 a 32-bit module refused a typed key: &quot;ValueError: Cannot convert_element_type from key&lt;fry&gt; to int32&quot;. The step that reads the key out of the stream draws nothing, and ReactiveKernels hands a typed key on in such a step from its 0.2.345.</p><h2 id="Limits" tabindex="-1">Limits <a class="header-anchor" href="#Limits" aria-label="Permalink to “Limits”">​</a></h2><ul><li><p>With a matrix as inverse mass, <code>hamiltonian_monte_carlo</code> factors the matrix in every transition to draw the momentum, as the draw at <code>transition!(prepared, rng)</code> does. A step with a stream allocates nothing in compiled Julia, for a diagonal inverse mass and for a matrix.</p></li><li><p>A single draw is a 64-bit number whatever the method computes in. Convert a normal or an exponential number where a <code>Float32</code> value is needed: <code>oftype(x, randn(rng))</code>. Do not convert a uniform number this way. <code>oftype(x, rand(rng))</code> rounds to the nearest <code>Float32</code>, and every number from <code>1 - 2^-25</code> rounds to 1, so once in 2^25 draws the number is 1 and no longer inside (0, 1). Compare the 64-bit number as it is, as the samplers do, or take the number from a vector, <code>rand(rng, length(x))</code>, whose numbers are rounded toward zero and stay below 1.</p></li></ul><details class="kernel-full-source"><summary>The examples of this page</summary><a href="/ReactiveKernelMethods.jl/dev/files/examples/random_draws.jl" download="random_draws.jl">Download random_draws.jl</a><pre tabindex="0" aria-label="random_draws.jl"><code># Updates that draw their own random numbers.
#
# The package&#39;s HMC and Metropolis steps have their draws as the defaults of
# the arguments a caller may supply (\`src/hamiltonian.jl\`, \`src/metropolis.jl\`).
# This file shows the other places a draw can stand: in the body, in a loop and
# in a branch. It also shows a draw named by its purpose and position, a drawn
# index, and a chain that gives each transition a stream of its own.
module RandomDraws

using ReactiveKernelMethods
using ReactiveKernelMethods: @kernel, euclidean_phasepoint, leapfrog!
using ReactiveKernelMethods: _from_usable_point, _proposal_log_acceptance
using ReactiveKernels: random_fold, random_uniform, random_bool

# ---- Draws in the body ---------------------------------------------------
#
# The HMC step with each draw where it is used. A caller repeats a step by
# passing the same stream; it cannot supply the momentum itself. When a proposal
# is taken, and which start a chain would never leave, the package&#39;s samplers say
# in one place (\`src/acceptance.jl\`), and this step asks it there.

@kernel hmc_in_body!(z; rng, step_size, n_steps) = begin
    z.momentum = randn(rng, length(z.position)) ./ sqrt.(z.inverse_mass)
    z0 = copy(z)
    finite_gradient = all(isfinite.(z0.gradient))
    energy0 = _from_usable_point(z0.energy, z0.logdensity, finite_gradient)
    for _ in 1:n_steps
        leapfrog!(z; step_size)
    end
    energy_error = z.energy - energy0
    log_acceptance = _proposal_log_acceptance(-energy_error, z.logdensity)
    accepted = log(rand(rng)) &lt; log_acceptance
    accepted || copy!(z, z0)
    return accepted, log_acceptance, energy_error
end

# ---- Draws in loops and branches -----------------------------------------
#
# A draw inside a loop or a branch advances the stream only when it runs.
# \`truncated_normal!\` draws until a value lies in [low, high]; \`coin_walk!\`
# moves each coordinate up or down by a fair coin and takes a step size from an
# exponential draw only when the first coin is heads.

@kernel number(x) = begin
    value = x
end

@kernel truncated_normal!(s; rng, low, high, limit) = begin
    tries = 0
    candidate = s.value
    while tries &lt; limit
        tries += 1
        candidate = randn(rng)
        inside = (low &lt;= candidate) &amp; (candidate &lt;= high)
        inside &amp;&amp; break
    end
    s.x = candidate
    return tries
end

@kernel coin_walk!(s; rng, n_moves) = begin
    scale = one(s.value)
    if rand(rng, Bool)
        scale = randexp(rng)
    end
    for _ in 1:n_moves
        s.x = s.value + ifelse(rand(rng, Bool), scale, -scale)
    end
    return scale
end

# ---- Draws by purpose and position ----------------------------------------
#
# A draw that must not move when another draw is skipped or added names its
# place: a stream of its own for a purpose and an index, and a position in it.
# &quot;Leaf choice, doubling 3, leaf 5&quot; is draw 5 of the stream (2, 3), where 2 is
# the number this update gives the purpose &quot;leaf choice&quot;. These are
# ReactiveKernels&#39; functions on the stream&#39;s key, written as ordinary calls;
# the stream&#39;s counter plays no part.

@kernel tree_draws!(s; rng, doubling, leaf) = begin
    directions = random_fold(rng.key, 1)                        # purpose 1: the direction of each doubling
    choices = random_fold(random_fold(rng.key, 2), doubling)    # purpose 2: the leaf choices of this doubling
    forward = random_bool(directions, doubling)
    uniform = random_uniform(choices, leaf)
    s.x = s.value + uniform
    return forward, uniform
end

# ---- A drawn index --------------------------------------------------------
#
# Reservoir sampling: item number \`seen\` of a sequence takes the place of a
# kept one with probability length(kept) / seen. The index that is drawn
# chooses the entry that is written.

@kernel reservoir(kept) = begin
    total = sum(kept)
end

@kernel keep!(s; rng, item, seen) = begin
    slot = rand(rng, 1:seen)
    if slot &lt;= length(s.kept)
        s.kept[slot] = item
    end
    return slot
end

# ---- A chain ----------------------------------------------------------------

&quot;&quot;&quot;
    hmc_chain(value_and_gradient, position, seed, n; step_size, n_steps, options...)

The position after \`n\` HMC transitions that draw inside the method. Transition
\`t\` of the chain \`seed\` has the stream \`random_stream(seed, t, 0)\`, so the chain
is the same whatever calls it is split into and wherever it stands in a batch.
&quot;&quot;&quot;
function hmc_chain(value_and_gradient, position, seed, n; options...)
    step = hamiltonian_monte_carlo(value_and_gradient; position, options..., rng=random_stream(seed, 1, 0))
    prepared = prepare_julia(step)
    out = transition!(prepared)
    for t in 2:n
        out = transition!(prepared; position=out.position, rng=random_stream(seed, t, 0))
    end
    copy(out.position)
end

# ---- A transition -------------------------------------------------------

const HMC_OUTPUTS = (:position, :logdensity, :gradient, :accepted, :log_acceptance, :energy_error, :rng)

&quot;&quot;&quot;
    hmc_in_body(value_and_gradient; position, rng, step_size, n_steps, inverse_mass=ones(...))

The fixed-length HMC transition of \`hmc_in_body!\`, with a diagonal inverse
mass. \`rng\` is a stream \`random_stream(key)\`: an entry input of the step, like
the step size. \`transition!(prepared, generator)\` gives each step one key from
a Julia generator.
&quot;&quot;&quot;
function hmc_in_body(value_and_gradient; position::Vector{Float64}, rng, step_size, n_steps::Integer,
        inverse_mass=ones(length(position)), control=())
    entry = (; position, rng, step_size=Float64(step_size), n_steps=Int(n_steps), inverse_mass, control)
    # The bindings carry the names the package&#39;s constructor gives them.
    named = ReactiveKernelMethods._sampler_binding
    transition = compile_state_transition(euclidean_phasepoint, hmc_in_body!, entry; outputs=HMC_OUTPUTS,
        bindings=(; target=named(:value_and_gradient, value_and_gradient),
            kinetic_velocity=named(:velocity, ReactiveKernelMethods._nuts_diagonal_velocity)),
        hints=(; logdensity=0.0, gradient=position, velocity=position), cache_mode=:static)
    draws_from(transition, :rng)
end

end
</code></pre></details><details class="kernel-full-source"><summary>The draws</summary><a href="/ReactiveKernelMethods.jl/dev/files/src/random_draws.jl" download="random_draws.jl">Download random_draws.jl</a><pre tabindex="0" aria-label="random_draws.jl"><code># Random draws written inside an update.
#
# An update draws with ordinary Julia calls on a stream that it receives or has
# made itself:
#
#     z.momentum = randn(rng, length(z.position)) ./ sqrt.(z.inverse_mass)
#     accepted = log(rand(rng)) &lt; log_acceptance
#
# The pass in kernel_syntax.jl turns each such call into a call of an update on
# \`rng\` (\`_DRAW_METHODS\`). This file holds those updates. Each draw has this one
# definition, an equation over ReactiveKernels&#39; counter-based draws, so it is
# part of the scheduled program like any other arithmetic and every target
# that ReactiveKernels generates computes it from the same graph.

using ReactiveKernels: random_normals, random_uniforms, random_index

# ---- The stream ----------------------------------------------------------

# \`(; key, counter)\`: draw number \`counter\` of the stream \`key\`, with
# ReactiveKernels&#39; counter-based draws (Threefry2x32-20, JAX&#39;s default). A draw
# is a pure function of the two integers, and the update that takes it adds the
# number of values to \`counter\`. Compiled Julia, the interpreter, JAX and C++
# compute the same numbers.

&quot;&quot;&quot;
    random_stream(key, counter=0)
    random_stream(seed, transition, counter)

The stream \`(; key, counter)\` from which an update draws: its next draw is
number \`counter\` of the stream \`key\`. The three-argument form gives transition
\`transition\` of the chain \`seed\` a stream of its own
(\`random_fold(seed, transition)\`), so a run is the same whatever calls it is
split into and wherever the chain stands in a batch.

An update takes the stream as an argument, or makes one itself as a named
tuple \`(; key, counter)\`, and draws with \`rand(rng)\`, \`rand(rng, Bool)\`,
\`rand(rng, 1:n)\`, \`rand(rng, length(x))\`, \`randn(rng)\`,
\`randn(rng, length(x))\` or \`randexp(rng)\`. Each draw is ReactiveKernels&#39;
counter-based draw at the stream&#39;s counter and advances the counter, so
compiled Julia, the interpreter, JAX and C++ compute it from the same
definition. Uniforms, coins and indices have the same bits on every target;
normals and exponentials can differ in the last places where a target rounds
differently. The draws are 64-bit numbers. A vector of draws as long as a
\`Float32\` vector is \`Float32\`, for an input of the method and for a vector
that the method computes in the lines before the draw: the same normal
numbers rounded, and the same uniform numbers rounded toward zero. Written
with the type, \`rand(rng, Float64, length(x))\` or
\`randn(rng, Float64, length(x))\`, the vector is 64-bit numbers for every \`x\`.

A draw that must not move when another draw is skipped names its place
instead of using the counter: \`random_uniform(random_fold(rng.key, purpose), position)\`,
with ReactiveKernels&#39; functions.
&quot;&quot;&quot;
random_stream(key::Integer, counter::Integer=0) = (; key=key % Int64, counter=Int64(counter))
random_stream(seed::Integer, transition::Integer, counter::Integer) =
    random_stream(random_fold(seed, transition), counter)

@kernel counter_uniform!(rng) = begin
    drawn = random_uniform(rng.key, rng.counter)
    rng.counter += 1
    return drawn
end
@kernel counter_bool!(rng) = begin
    drawn = random_bool(rng.key, rng.counter)
    rng.counter += 1
    return drawn
end
@kernel counter_normal!(rng) = begin
    drawn = random_normal(rng.key, rng.counter)
    rng.counter += 1
    return drawn
end
@kernel counter_exponential!(rng) = begin
    drawn = -log(random_uniform(rng.key, rng.counter))
    rng.counter += 1
    return drawn
end
# A uniform index in 1:n. It takes one counter whatever the count is: ReactiveKernels
# retries inside a stream of the draw&#39;s own.
@kernel counter_index!(rng, n) = begin
    drawn = random_index(rng.key, rng.counter, n)
    rng.counter += 1
    return drawn
end
@kernel counter_uniforms!(rng, like) = begin
    drawn = random_uniforms(rng.key, rng.counter, length(like))
    rng.counter += length(like)
    return drawn
end
@kernel counter_normals!(rng, like) = begin
    drawn = random_normals(rng.key, rng.counter, length(like))
    rng.counter += length(like)
    return drawn
end

const _COUNTER_DRAWS = (; uniform=counter_uniform!, bool=counter_bool!, uniforms=counter_uniforms!,
    normal=counter_normal!, normals=counter_normals!, exponential=counter_exponential!, index=counter_index!,
    uniforms64=counter_uniforms!, normals64=counter_normals!)

# A vector of draws as long as a \`Float32\` vector is the same draws in
# \`Float32\`, so that it can stand where the vector stands. The build takes
# these where it finds the vector&#39;s type as it builds the draw
# (\`_vector_draws\`), and not where the draw is written with \`Float64\`. A
# normal number is
# rounded to the nearest one. A uniform number is rounded toward zero, which
# keeps it inside (0, 1) and is the number that a 32-bit JAX module draws.
# Where rounding to the nearest went up, the number is the next \`Float32\`
# below. A uniform number is at least 2^-53, and for a \`Float32\` above the
# smallest normal one the next below is one product with \`prevfloat(1f0)\`,
# written as a literal because the targets translate a product and not
# \`prevfloat\`.
@kernel counter_uniforms32!(rng, like) = begin
    exact = random_uniforms(rng.key, rng.counter, length(like))
    nearest = oftype.(like, exact)
    drawn = ifelse.(nearest .&gt; exact, nearest .* 0.99999994f0, nearest)
    rng.counter += length(like)
    return drawn
end
@kernel counter_normals32!(rng, like) = begin
    drawn = oftype.(like, random_normals(rng.key, rng.counter, length(like)))
    rng.counter += length(like)
    return drawn
end
const _COUNTER_DRAWS32 = (; uniforms=counter_uniforms32!, normals=counter_normals32!)

# The same vector where the build finds no type for the length-giver as it
# builds the draw: neither a recorded type nor the lines before the draw give
# one (\`_vector_draws\`). These convert when the method runs, to the float type
# of the length-giver&#39;s elements. \`vec(like) ./ 1\` is a vector of that type,
# as long as the draws: \`Float32\` for \`Float32\` elements, and \`Float64\` for
# \`Float64\` ones, for integers and for Bools. So a \`Float32\` vector gets the
# numbers of the two updates above, and a \`Float64\` vector and a vector of
# integers the 64-bit numbers as they are.
#   * \`oftype.(like, …)\` would give a vector of integers its draws as
#     integers.
#   * Without \`vec\`, a matrix would be set against a vector of as many
#     numbers, and the two do not broadcast to that vector. With it a
#     \`Float32\` array of any shape gets \`Float32\` numbers here. That differs
#     from the place with a type, where a \`Float32\` matrix gets the 64-bit
#     numbers: the rank is not known here, and no text chooses by it.
#   * A number of the element&#39;s type, \`zero(eltype(like)) / 1\`, would do for
#     Julia, and the build has no layout for it: \`eltype(like)\` is no number
#     (\`_layout_start\`, source_layout.jl). It has one for \`vec\` and for a
#     dotted division.
@kernel counter_uniforms_like!(rng, like) = begin
    exact = random_uniforms(rng.key, rng.counter, length(like))
    nearest = oftype.(vec(like) ./ 1, exact)
    drawn = ifelse.(nearest .&gt; exact, nearest .* 0.99999994f0, nearest)
    rng.counter += length(like)
    return drawn
end
@kernel counter_normals_like!(rng, like) = begin
    drawn = oftype.(vec(like) ./ 1, random_normals(rng.key, rng.counter, length(like)))
    rng.counter += length(like)
    return drawn
end
const _COUNTER_DRAWS_LIKE = (; uniforms=counter_uniforms_like!, normals=counter_normals_like!)
# Whether the routine \`f\` is what a draw calls. All of its writes move a stream on.
const _DRAW_ROUTINES = Any[_COUNTER_DRAWS..., _COUNTER_DRAWS32..., _COUNTER_DRAWS_LIKE...]
function _is_draw(@nospecialize(f))
    for draw in _DRAW_ROUTINES      # a closure over \`f\` would be of a type of its own for each routine
        draw === f &amp;&amp; return true
    end
    false
end

# ---- The update a draw calls ---------------------------------------------

_draw_kind(name::Symbol) = keys(_DRAW_METHODS)[findfirst(==(name), values(_DRAW_METHODS))]

_has_stream_fields(@nospecialize(T)) = !isnothing(T) &amp;&amp; hasfield(T, :key) &amp;&amp; hasfield(T, :counter)
# Whether a draw can take its number from \`generator\`, as far as the build knows it.
Base.@nospecializeinfer function _is_stream(s, @nospecialize(generator))
    if generator isa Symbol
        # A stream that reaches the draw as one value is held as a record from here on, also a copy of one, as \`mine\` of
        # \`mine = rng\`, whose type is known by what it copies. The example of an input that has only the name in common
        # with it says that it can be a stream, and not which fields it has. So it stays one value then.
        record = _parts!(s.source, generator)
        record isa Symbol &amp;&amp; return _has_stream_fields(_whole_type(s.source, generator; spare=true))
        generator = record
    elseif generator isa _Part
        # While what a call can write is collected, a stream that no quantity holds by itself: its fields are asked for.
        return _has_stream_fields(_whole_type(s.source, generator; spare=true))
    end
    generator isa NamedTuple &amp;&amp; isdefined(generator, :key) &amp;&amp; isdefined(generator, :counter)
end
# The same for a value of which the build knows nothing yet, as \`made\` of \`made = stream_at(n)\`. The equations are asked
# once more what it holds (\`_ask_fields!\`). The first pass over a free update has none, and asks only what the update
# reads: there the value is a stream, and the second pass decides. The same for a field that the value can have besides
# these two (\`_can_have_more\`).
const _ASKED_STREAM = NamedTuple{(:key, :counter),Tuple{Int64,Int64}}
_can_have_more(ctx, @nospecialize(T)) = isnothing(ctx.layouts) &amp;&amp; T === _ASKED_STREAM
Base.@nospecializeinfer function _asked_stream(s, @nospecialize(generator))
    ctx = s.source
    generator isa Symbol &amp;&amp; generator !== :self &amp;&amp; _unknown_value(ctx, generator) || return false
    if isnothing(ctx.layouts)
        ctx.types[generator] = _ASKED_STREAM
    else
        _ask_fields!(ctx, generator) || return false
    end
    _is_stream(s, generator)
end
# The refusal of a draw from what is no stream. Of a value that no equation gives an example of, as the result of a
# function of \`bindings\`, the build cannot say that. Then the words name what takes \`hints\`: for a field, the value that
# it is read of, where the build does not know that one either.
Base.@nospecializeinfer function _no_stream_said(s, name::Symbol, @nospecialize(generator))
    ctx = s.source
    generator isa Symbol &amp;&amp; generator !== :self &amp;&amp; !isnothing(ctx.layouts) &amp;&amp; _nothing_says(ctx, generator) ||
        return &quot;\`$name\` draws from a stream, and this step was given none: pass the update \`random_stream(key)\` as that argument&quot;
    whole, of = _wholes(ctx), generator
    while haskey(whole, of) &amp;&amp; _nothing_says(ctx, whole[of])
        of = whole[of]
    end
    &quot;\`$name\` draws from a stream, and the build does not know what $(_said_name(ctx, generator)) holds. &quot; *
        (of === generator &amp;&amp; Base.isidentifier(of) ?
            &quot;Say that it is one with \`hints\`, as in \`hints=(; $of=random_stream(0))\`&quot; : _name_or_hint_said(of))
end
&quot;&quot;&quot;The update that the draw \`name\` calls on \`generator\`, for a vector draw as long as \`like\`.&quot;&quot;&quot;
Base.@nospecializeinfer function _kernel_draw(s, name::Symbol, @nospecialize(generator), @nospecialize(like=nothing))
    routine = _draw_routine(s, name, generator, like)
    _check_unsure_draw(s, name, generator)
    routine
end
# A draw moves its stream on. An argument is a copy of what the call gave, or of what its default names, where the equations
# did not say at the call that this is a stream (\`_hands_unknown!\`). A line of the update can have found it since, as
# \`noted = r\` does where \`noted\` is one, and the draw would move the copy. Asked where the draw is built, since the build
# can cut the arm that it stands in.
Base.@nospecializeinfer function _check_unsure_draw(s, name::Symbol, @nospecialize(generator))
    ctx = s.source
    generator isa NamedTuple &amp;&amp; _check_owned_record(ctx, generator)
    generator isa Symbol &amp;&amp; !isnothing(ctx.layouts) || return
    # A draw writes the stream, so it is asked as every write into the copy of a method without \`!\` is.
    _check_owned_write(ctx, generator)
    for (held, caller) in ctx.layouts.unsure
        _is_part_of(ctx, generator, held) || continue
        # A free update has the name to itself, also after a line that gives it another stream. With \`hints\` it is refused
        # at the call, in these words.
        own = get(ctx.layouts.owned, held, nothing)
        isnothing(own) || throw(ArgumentError(_owned_said(own, true)))
        # An update that such a method hands the name to has a copy of its copy.
        _check_owned_write(ctx, caller)
        update = _kernel_update(s)
        throw(ArgumentError(&quot;\`$name\`$(isnothing(update) ? &quot;&quot; : &quot; in \`$(update.name)\`&quot;) draws from an argument that &quot; *
            &quot;$(_unsure_said(caller)), so the caller&#39;s stream would stay where it is. $(_hints_said(caller))&quot;))
    end
end
Base.@nospecializeinfer function _draw_routine(s, name::Symbol, @nospecialize(generator), @nospecialize(like))
    _is_stream(s, generator) || _asked_stream(s, generator) || throw(ArgumentError(_no_stream_said(s, name, generator)))
    kind = _draw_kind(name)
    draws = like isa Symbol &amp;&amp; haskey(_COUNTER_DRAWS32, kind) ? _vector_draws(s.source, like) : _COUNTER_DRAWS
    getfield(draws, kind)
end
# The updates of a vector of draws as long as \`like\`, where the build builds the draw: those of the type that the
# build has for \`like\`. With a type, they are the \`Float32\` ones for a \`Float32\` vector and the 64-bit ones for any
# other. A \`Float32\` matrix is such another: the \`Float32\` updates set \`like\` against a vector of as many numbers,
# which only a vector broadcasts with, and only a vector can stand where the draws stand. The source has the type of
# an input, of a hint and of a copy of either from their examples. For a vector that the method computes it has no
# type yet, and for a name that a routine has to itself it has a spare example at most (\`_type_so_far\`). The lines
# before the draw are then asked for the vector&#39;s layout (\`_layout_so_far\`), which records nothing but an answer by a
# spare example.
#
# Where neither gives a type, the draw takes the updates that convert when the method runs, so that no vector gets
# numbers of another float type than its own without a word. No method that could be written for a test reaches this
# place with a draw that runs, and the tests call the two updates by name. The probe that finds the fields an update
# reads has no layouts and gets here. It takes every quantity&#39;s dependencies, and the kernel of each draw has
# \`rng.key\`, \`rng.counter\` and \`like\` among them in all three: the plain one reads \`length(like)\`.
function _vector_draws(source, like::Symbol)
    T = get(source.types, like, nothing)
    if isnothing(T)
        example = _layout_so_far(source, like)
        isnothing(example) &amp;&amp; return _COUNTER_DRAWS_LIKE
        T = typeof(example)
    end
    T &lt;: AbstractVector{Float32} ? _COUNTER_DRAWS32 : _COUNTER_DRAWS
end
# What the draw \`name\` can write, while what a call can write is collected (\`_kernel_writes!\`). No statement of the update
# has run by then, and an arm that the build cuts can be among those collected. So a draw from what is no stream here
# writes nothing: \`mine\` of \`mine = (; r..., counter=0)\` has no value yet, and \`p.rng\` can be \`nothing\` under
# \`if !isnothing(p.rng)\`. Whether a stream is there is asked where the draw is built (\`_kernel_draw\`). A value of which
# the build knows nothing can be one: the draw may write it (\`_may_draw!\`).
Base.@nospecializeinfer function _kernel_draw_writes!(writes, s, name::Symbol, @nospecialize(args::Tuple))
    generator, like = getfield(args, 1), nfields(args) &gt; 1 ? getfield(args, 2) : nothing
    if _is_stream(s, generator)
        _kernel_writes!(writes, s, _draw_routine(s, name, generator, like), args, (;))
    elseif generator isa _Part
        isconcretetype(generator.type) || _may_draw!(writes, generator)
    elseif generator isa Symbol &amp;&amp; _unknown_value(s.source, generator)
        _may_draw!(writes, generator)
    end
    nothing
end

# ---- The built-in samplers ----------------------------------------------

# The entry and the random-input contract of a built-in step that draws inside
# from the stream \`rng\`. \`name\` and \`uniform\` are the variates a caller would
# supply instead.
function _stream_variates(position::AbstractVector{T}, rng, name, value, uniform) where T
    isnothing(value) &amp;&amp; isnothing(uniform) ||
        throw(ArgumentError(&quot;supply either a stream \`rng\` or $name and uniform&quot;))
    rng isa NamedTuple{(:key, :counter),Tuple{Int64,Int64}} || throw(ArgumentError(&quot;\`rng\` is a stream made with &quot; *
        &quot;\`random_stream(key)\`; a Julia generator goes to \`transition!(prepared, rng)\`&quot;))
    (; rng), _RandomInputs{(:rng,),false,()}()
end

# One key from the caller&#39;s Julia generator for the step&#39;s stream.
_stream_key(rng, entry) = (; rng=random_stream(rand(rng, Int64)))

# ---- A Julia generator at the call ---------------------------------------

# The draw of a transition of \`draws_from\`: one key from the caller&#39;s generator for the stream in the entry input
# \`name\`. It knows the name it writes, so the entry of a call refuses a generator beside a stream of that name:
# the key would replace the stream, and the call would run on the generator without a word.
struct _StreamKey{name} end
(::_StreamKey{name})(rng, entry) where name = NamedTuple{(name,)}((random_stream(rand(rng, Int64)),))
@inline function _one_stream(::_StreamKey{name}, updates, rng) where name
    isnothing(rng) || !haskey(updates, name) || _two_streams(name)
    rng
end
@noinline _two_streams(name) = throw(ArgumentError(&quot;a Julia generator and \`$name = random_stream(key)\` were both &quot; *
    &quot;given, and the generator&#39;s key would replace the stream; give one of the two&quot;))

# The draw of a transition that takes no generator, with the words that say what the method lacks. A call with a
# generator is refused in these words after its entry is checked, and takes no key; a call without one runs.
struct _NoGenerator
    words::String
end
(draw::_NoGenerator)(rng, entry) = throw(ArgumentError(draw.words))
function _refuses_generator(s::SamplerTransition{Names}, words) where Names
    draw = _NoGenerator(words)
    exemplars = getfield(s, :exemplars)
    SamplerTransition{Names,typeof(exemplars),typeof(s.inputs),typeof(s.outputs),typeof(draw),Nothing,
        typeof(s.check)}(s.method, s.program, exemplars, s.inputs, s.outputs, s.gradient, draw, nothing, s.check)
end

&quot;&quot;&quot;
    draws_from(transition, name)

The transition that takes the stream in its entry input \`name\` from a Julia
generator: \`transition!(prepared, rng)\` and \`run!(transition, rng)\` take one
key from \`rng\` for the step and start that stream at draw 0. The entry is
checked before the key is taken, so an entry error leaves \`rng\` as it was.
A call that gives a generator and the stream \`name\` together is refused: the
key would replace the stream.
Use it for a transition made with \`compile_state_transition\` whose update
draws; the built-in samplers do this themselves when given a stream.
&quot;&quot;&quot;
function draws_from(s::SamplerTransition{Names}, name::Symbol) where Names
    haskey(s.inputs, name) || throw(ArgumentError(&quot;the transition has no entry input $name&quot;))
    draw = _StreamKey{name}()
    exemplars = getfield(s, :exemplars)
    SamplerTransition{Names,typeof(exemplars),typeof(s.inputs),typeof(s.outputs),typeof(draw),Nothing,
        typeof(s.check)}(s.method, s.program, exemplars, s.inputs, s.outputs, s.gradient, draw, nothing, s.check)
end
</code></pre></details>`,49)]])}]]);export{i as __pageData,a as default};