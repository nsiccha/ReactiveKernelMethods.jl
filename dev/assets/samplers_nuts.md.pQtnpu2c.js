import{at as e,it as t,n,yt as r}from"./chunks/framework.Dv6LW42v.js";var i=JSON.parse(`{"title":"No-U-Turn Sampler","description":"","frontmatter":{},"headers":[],"relativePath":"samplers/nuts.md","filePath":"samplers/nuts.md","lastUpdated":0}`),a=n({name:`samplers/nuts.md`},[[`render`,function(n,i,a,o,s,c){return r(),t(`div`,null,[...i[0]||=[e(`<h1 id="No-U-Turn-Sampler" tabindex="-1">No-U-Turn Sampler <a class="header-anchor" href="#No-U-Turn-Sampler" aria-label="Permalink to “No-U-Turn Sampler”">​</a></h1><p>NUTS grows a trajectory by doubling in a sampled direction and chooses a proposal by its trajectory weight. The method is a loop over leapfrog steps without recursion, as NumPyro and BlackJAX run it.</p><h2 id="The-loop-over-leaves" tabindex="-1">The loop over leaves <a class="header-anchor" href="#The-loop-over-leaves" aria-label="Permalink to “The loop over leaves”">​</a></h2><p>Doubling number <code>k</code> adds a new half of <code>2^k</code> states at one end of the trajectory. <code>extend!</code> takes one leapfrog step and joins the new state with the subtrees it completes. A half ends early when a state diverges or a joined run turns.</p><div class="language-julia" dir="ltr"><button title="Copy code" data-copied="Copied" class="copy"></button><span class="lang">julia</span><pre class="shiki shiki-themes github-light github-dark" style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;--shiki-light-bg:#fff;--shiki-dark-bg:#24292e;" tabindex="0" dir="ltr"><code><span class="line"><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0;">step!</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">() </span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">=</span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;"> begin</span></span>
<span class="line"><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF;">    begin_transition!</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">()</span></span>
<span class="line"><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">    while</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;"> expanding</span></span>
<span class="line"><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF;">        begin_doubling!</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">()</span></span>
<span class="line"><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">        for</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;"> leaf </span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">in</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF;"> 0</span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">:</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">(half_size </span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">-</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF;"> 1</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">)</span></span>
<span class="line"><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF;">            extend!</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">(leaf)</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">            (diverged </span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">|</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;"> turning) </span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">&amp;&amp;</span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;"> break</span></span>
<span class="line"><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">        end</span></span>
<span class="line"><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF;">        finish_doubling!</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">()</span></span>
<span class="line"><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">    end</span></span>
<span class="line"><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF;">    end_transition!</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">()</span></span>
<span class="line"><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">end</span></span></code></pre></div><p><code>src/nuts.jl</code> writes this loop, the choice of the draw and the tape once, in <code>nuts_trajectory</code>. A stopping rule adds what it keeps of a trajectory and when that turns. The state <code>nuts</code> stops as DynamicHMC does. It reads of the phase point <code>z</code> only the position, momentum, velocity, gradient, energy, log density and metric. The metric is constant during a transition. The draw of a new momentum stands beside the phase point as <code>refresh!</code>. The state <code>blackjax_nuts</code> keeps the stopping rule and the arithmetic of BlackJAX and reads the Euclidean metric. None of these names is exported. <code>reactive_nuts_method</code> composes the transition from them, and <code>rule</code> selects the stopping rule.</p><h2 id="Join-the-subtrees-a-state-completes" tabindex="-1">Join the subtrees a state completes <a class="header-anchor" href="#Join-the-subtrees-a-state-completes" aria-label="Permalink to “Join the subtrees a state completes”">​</a></h2><p>The new half is a binary tree over its states in the order of integration. A subtree of <code>2^j</code> states is two neighbouring subtrees of <code>2^(j-1)</code> states, joined. One subtree waits at each height: <code>pending[j + 1]</code> is the one of <code>2^j</code> states. State number <code>leaf</code> of the half completes one subtree for each trailing one bit of <code>leaf</code>. <code>join_pending!</code> makes those joins and leaves the result to wait at the next height.</p><div class="language-julia" dir="ltr"><button title="Copy code" data-copied="Copied" class="copy"></button><span class="lang">julia</span><pre class="shiki shiki-themes github-light github-dark" style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;--shiki-light-bg:#fff;--shiki-dark-bg:#24292e;" tabindex="0" dir="ltr"><code><span class="line"><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0;">join_pending!</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">(leaf) </span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">=</span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;"> begin</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">    tree </span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">=</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;"> (; first</span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">=</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">z</span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">.</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">momentum, last</span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">=</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">z</span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">.</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">momentum, rho</span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">=</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">z</span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">.</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">momentum, v_first</span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">=</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">z</span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">.</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">velocity, v_last</span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">=</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">z</span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">.</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">velocity)</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">    height </span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">=</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF;"> 0</span></span>
<span class="line"><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">    while</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF;"> isodd</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">(leaf </span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">&gt;&gt;</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;"> height) </span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">&amp;</span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;"> !</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">turning</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">        waiting </span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">=</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;"> pending[height </span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">+</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF;"> 1</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">]</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">        tree, turning </span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">=</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF;"> join</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">(</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF;">moving</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">(waiting), tree, height)</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">        height </span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">+=</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF;"> 1</span></span>
<span class="line"><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">    end</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">    pending[height </span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">+</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF;"> 1</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">] </span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">=</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF;"> kept</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">(tree)</span></span>
<span class="line"><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">end</span></span></code></pre></div><p>A run of states is a record: the momenta at its two ends and the sum of all its momenta. A join also needs the velocities at the ends, and the run that grows carries them. A run that waits has one of two forms, and the metric decides which when the method is built. With a dense metric a velocity is a product with a full matrix: the waiting run keeps its velocities, and no join computes one. With a diagonal or a low-rank metric the waiting run keeps its momenta only, and a join computes the two velocities. A low-rank metric is on that side although its velocity is a product too: with kept velocities a transition in compiled Julia is faster, and a call for many chains on a GPU slower. The tree of the one-step form is a state its callers save, so its fields are the same on every target. The tree of a segment lives inside one call, so <code>nuts_segment_method(; metric=:lowrank, keep_velocities=true)</code> builds the segment that keeps them, for a caller that runs it as compiled Julia; what goes in and comes out is the same. The text has both forms in four small functions (<code>span</code>, <code>kept</code>, <code>moving</code>, <code>reversed</code>), and a built method holds one of them. <code>pending</code> holds one record per height. The compiler stores it as one array per field with one row per height. The method can also record one row per leaf when <code>record_leaves=true</code>.</p><p>The tests keep the doubling recursion as ordinary Julia, and the compiled loop must give its draws.</p><p><a href="/ReactiveKernelMethods.jl/dev/files/test/nuts_reference.jl" download="nuts_reference.jl">The recursion the loop must match</a> · <a href="/ReactiveKernelMethods.jl/dev/files/src/nuts.jl" download="nuts.jl">Complete method</a></p><h2 id="Test-a-join-for-a-U-turn" tabindex="-1">Test a join for a U-turn <a class="header-anchor" href="#Test-a-join-for-a-U-turn" aria-label="Permalink to “Test a join for a U-turn”">​</a></h2><p>With <code>rule=:dynamichmc</code> a run turns when its summed momentum has a negative dot product with the velocity at either end. A dot product of exactly zero is not a turn, as in DynamicHMC. With <code>rule=:stan</code> it is one, as in Stan.</p><div class="language-julia" dir="ltr"><button title="Copy code" data-copied="Copied" class="copy"></button><span class="lang">julia</span><pre class="shiki shiki-themes github-light github-dark" style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;--shiki-light-bg:#fff;--shiki-dark-bg:#24292e;" tabindex="0" dir="ltr"><code><span class="line"><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0;">turns</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">(u, v, rho) </span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">=</span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;"> begin</span></span>
<span class="line"><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">    if</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;"> zero_turns</span></span>
<span class="line"><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">        return</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;"> (</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF;">dot</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">(u, rho) </span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">&lt;=</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF;"> 0</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">) </span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">|</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;"> (</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF;">dot</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">(v, rho) </span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">&lt;=</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF;"> 0</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">)</span></span>
<span class="line"><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">    else</span></span>
<span class="line"><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">        return</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;"> (</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF;">dot</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">(u, rho) </span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">&lt;</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF;"> 0</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">) </span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">|</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;"> (</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF;">dot</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">(v, rho) </span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">&lt;</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF;"> 0</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">)</span></span>
<span class="line"><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">    end</span></span>
<span class="line"><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">end</span></span></code></pre></div><p>A join tests the run as a whole, and each of the two runs together with the nearest state of the other. Both rules make these three tests.</p><div class="language-julia" dir="ltr"><button title="Copy code" data-copied="Copied" class="copy"></button><span class="lang">julia</span><pre class="shiki shiki-themes github-light github-dark" style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;--shiki-light-bg:#fff;--shiki-dark-bg:#24292e;" tabindex="0" dir="ltr"><code><span class="line"><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0;">join</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">(a, b, height) </span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">=</span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;"> begin</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">    rho </span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">=</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;"> a</span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">.</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">rho </span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">.+</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;"> b</span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">.</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">rho</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">    turned </span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">=</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF;"> turns</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">(a</span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">.</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">v_first, b</span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">.</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">v_last, rho)</span></span>
<span class="line"><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">    if</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF;"> only_saves_work</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">(height </span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">&gt;</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF;"> 0</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">)</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">        turned </span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">=</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;"> turned </span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">|</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF;"> turns</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">(a</span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">.</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">v_first, b</span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">.</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">v_first, a</span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">.</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">rho </span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">.+</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;"> b</span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">.</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">first) </span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">|</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF;"> turns</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">(a</span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">.</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">v_last, b</span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">.</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">v_last, a</span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">.</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">last </span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">.+</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;"> b</span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">.</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">rho)</span></span>
<span class="line"><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">    end</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">    joined </span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">=</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;"> (; a</span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">.</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">first, b</span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">.</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">last, rho, a</span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">.</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">v_first, b</span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">.</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">v_last)</span></span>
<span class="line"><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">    return</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;"> joined, turned</span></span>
<span class="line"><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">end</span></span></code></pre></div><p>For two single states the three tests are one and the same, on the same numbers. So the two further ones stand under <code>only_saves_work(height &gt; 0)</code>: the author&#39;s word that they change nothing where the height is zero. Compiled Julia skips them there, which is about half of all joins. Emitted JAX, C, C++ and WebAssembly make all three tests always: written as an ordinary branch on the height, a first call on a GPU took longer at 20 dimensions, and not at 100. <code>test/claims_samplers.jl</code> runs every sampler built from this text both ways and holds the outputs to the same bits.</p><p>The BlackJAX rule, <code>rule=:blackjax</code>, subtracts half of each endpoint momentum from the summed momentum. It checks the resulting vector against each endpoint velocity, and only for the run as a whole. A dot product of zero or less at either end is a turn.</p><div class="backend-comparison" data-backend-comparison data-comparison-title="Stop when an endpoint turns back"><div data-backend-pane="source" data-label="Authored method"><div class="language-julia" dir="ltr"><button title="Copy code" data-copied="Copied" class="copy"></button><span class="lang">julia</span><pre class="shiki shiki-themes github-light github-dark" style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;--shiki-light-bg:#fff;--shiki-dark-bg:#24292e;" tabindex="0" dir="ltr"><code><span class="line"><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0;">turns</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">(p, rho) </span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">=</span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;"> begin</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">    inner </span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">=</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;"> rho </span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">.-</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;"> (p </span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">.+</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;"> z</span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">.</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">momentum) </span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">./</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF;"> 2</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">    v_a </span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">=</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF;"> kinetic_velocity</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">(z</span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">.</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">inverse_mass, p)</span></span>
<span class="line"><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">    return</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;"> (</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF;">dot</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">(v_a, inner) </span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">&lt;=</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF;"> 0</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">) </span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">|</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;"> (</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF;">dot</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">(z</span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">.</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">velocity, inner) </span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">&lt;=</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF;"> 0</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">)</span></span>
<span class="line"><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">end</span></span></code></pre></div><details class="kernel-full-source"><summary>Velocity equations of the metrics</summary><a href="/ReactiveKernelMethods.jl/dev/files/src/nuts_kernels.jl" download="nuts_kernels.jl">Download nuts_kernels.jl</a><pre tabindex="0" aria-label="nuts_kernels.jl"><code>using LinearAlgebra: dot

# Policies whose arithmetic is shared by multiple NUTS tree operations.
@kernel _nuts_diagonal_velocity(metric, p) = begin
    velocity = metric .* p
end
@kernel _nuts_dense_velocity(metric, p) = begin
    velocity = metric * p
end

# The low-rank metric \`(D, U, S)\`: M⁻¹ = D^½ (I + U (S - 1) Uᵀ) D^½, with \`D\` the
# diagonal inverse mass, \`U\` (d × k) orthonormal columns and \`S\` the variance
# along each column in the frame scaled by \`D\`. Every product is O(dk). The
# diagonal term is computed as the diagonal metric computes it, so a metric
# with zero columns and \`S = 1\` gives the diagonal&#39;s velocity and momentum bit
# for bit: the added low-rank terms are exact zeros.
@traceable _lowrank_velocity(D, U, S, p) =
    D .* p .+ sqrt.(D) .* (U * ((S .- 1) .* (transpose(U) * (sqrt.(D) .* p))))
# Momentum from standard normals \`z\` with covariance M: p = D^-½ (z + U (S^-½ - 1) Uᵀ z).
@traceable _lowrank_momentum(D, U, S, z) = (z .+ U * ((inv.(sqrt.(S)) .- 1) .* (transpose(U) * z))) ./ sqrt.(D)
@kernel _nuts_lowrank_velocity(metric, p) = begin
    velocity = _lowrank_velocity(metric[1], metric[2], metric[3], p)
end
# The low-rank metric&#39;s three entry arguments as the one value the shared tree
# reads where the other metrics read \`inverse_mass\`.
@kernel _nuts_lowrank_metric(inverse_mass, metric_directions, metric_variances) = begin
    metric = (inverse_mass, metric_directions, metric_variances)
end
# A momentum from standard normals \`z\`, distributed with covariance M.
@kernel _nuts_diagonal_momentum(metric, z) = begin
    momentum = z ./ sqrt.(metric)
end
@kernel _nuts_lowrank_momentum(metric, z) = begin
    momentum = _lowrank_momentum(metric[1], metric[2], metric[3], z)
end
# The same for a matrix M⁻¹ = L L&#39;: L&#39;⁻¹ z has the covariance (L L&#39;)⁻¹ = M.
# The factor is a 64-bit one, and the momentum has the type of z.
@kernel _dense_momentum(metric, z) = begin
    lower = ReactiveKernels.rk_cholesky_lower(metric)
    momentum = oftype.(z, transpose(lower) \\ z)
end

# The momentum&#39;s draw from a stream (\`_stream_momentum\`) for these two metrics:
# the same normal numbers, rounded to the chain&#39;s type and mapped as above.
@kernel _stream_dense_momentum(key, position, inverse_mass) = begin
    normals = oftype.(position, random_normals(random_fold(key, 0), 0, length(position)))
    momentum = _dense_momentum(inverse_mass, normals)
    tree_key = key
end
@kernel _stream_lowrank_momentum(key, position, inverse_mass) = begin
    normals = oftype.(position, random_normals(random_fold(key, 0), 0, length(position)))
    momentum = _nuts_lowrank_momentum(inverse_mass, normals)
    tree_key = key
end
const _STREAM_MOMENTA = (; dense=_stream_dense_momentum, lowrank=_stream_lowrank_momentum)

@kernel _nuts_error(initial, energy) = begin
    delta = initial - energy
    error = ifelse(isnan(delta), oftype(delta, -Inf), delta)
end
@kernel _nuts_logaddexp(a, b) = begin
    total = LogExpFunctions.logaddexp(a, b)
end

# The type of each metric&#39;s value, as the shared tree reads it.
_nuts_metric_type(::Type{T}, metric::Symbol) where {T} = _nuts_metric_type(T, Val(metric))
_nuts_metric_type(::Type{T}, ::Val{:diagonal}) where {T} = Vector{T}
_nuts_metric_type(::Type{T}, ::Val{:dense}) where {T} = Matrix{T}
_nuts_metric_type(::Type{T}, ::Val{:lowrank}) where {T} = Tuple{Vector{T},Matrix{T},Vector{T}}
_nuts_metric_type(::Type{T}, ::Val{M}) where {T,M} = throw(ArgumentError(&quot;unknown metric $M&quot;))

# Whether a run of the tree that waits keeps the velocities at its ends
# (\`nuts\`), on every target. One method for each metric that keeps them.
# Under any other metric a waiting run keeps its momenta only.
#
# The dense metric keeps them: its velocity is a product with a full matrix.
# The low-rank metric does not, though its velocity is a product too. Kept
# velocities made its native transition faster, and a call for many chains on
# a GPU slower, in the segment and in the one-step form. The tree of the
# one-step form is a state that its callers keep and save, so its fields must
# not depend on where it runs. The tree of a segment lives inside one call,
# so there a caller can ask for the other form (\`nuts_segment_method\`,
# \`keep_velocities\`).
_nuts_keeps_velocities(metric::Symbol) = _nuts_keeps_velocities(Val(metric))
_nuts_keeps_velocities(::Val) = false
_nuts_keeps_velocities(::Val{:dense}) = true

function _nuts_kernels(::Type{T}, metric, rule) where {T}
    V = Vector{T}
    K = _nuts_metric_type(T, metric)
    rk = _typed_kernel
    velocity = metric === :diagonal ? _nuts_diagonal_velocity :
        metric === :lowrank ? _nuts_lowrank_velocity : _nuts_dense_velocity
    momentum = metric === :diagonal ? rk(_nuts_diagonal_momentum, :momentum; metric=K, z=V) :
        metric === :lowrank ? rk(_nuts_lowrank_momentum, :momentum; metric=K, z=V) : nothing
    (; velocity=rk(velocity, :velocity; metric=K, p=V),
       # BlackJAX moves the position along the gradient of dot(M⁻¹ p, p) / 2,
       # which it differentiates in both occurrences of p: two products with
       # a dense M⁻¹, each halved. M⁻¹ is symmetric, so that is M⁻¹ p, the
       # velocity, and one product.
       drift_velocity=rk(velocity, :velocity; metric=K, p=V),
       energy_error=rk(_nuts_error, :error; initial=T, energy=T),
       logaddexp=rk(_nuts_logaddexp, :total; a=T, b=T), momentum)
end
</code></pre></details><details class="kernel-full-source"><summary>Complete trajectory and doubling method</summary><a href="/ReactiveKernelMethods.jl/dev/files/src/nuts.jl" download="nuts.jl">Download nuts.jl</a><pre tabindex="0" aria-label="nuts.jl"><code># The No-U-Turn sampler of Hoffman &amp; Gelman with Betancourt&#39;s multinomial
# proposal, written without recursion, as NumPyro and BlackJAX run it: one
# leapfrog step at a time.
#
# A trajectory doubles until it turns back on itself. Doubling number k adds a
# new half of 2^k states at one end. The half is a binary tree over its states
# in the order of integration: a subtree of 2^j states is two neighbouring
# subtrees of 2^(j-1), joined. \`extend!\` adds one state and joins every pair of
# subtrees that the state completes, so one subtree waits per height:
# \`pending[j + 1]\` is the one of 2^j states.
#
# \`nuts\` stops as DynamicHMC does and \`blackjax_nuts\` as BlackJAX does, and each
# gives that implementation&#39;s draws from the same random numbers. These kernels
# change the representation and the execution of both; see THIRD_PARTY_NOTICES.md.
# With \`zero_turns\`, \`nuts\` stops as Stan does: its three tests of a join also
# count a dot product of exactly zero.

# What the two rules below have in common: the loop over doublings, the choice
# of the draw and the tape. A rule adds what it keeps of a trajectory and when
# that turns: \`seed_tree!\`, \`extend!\`, \`finish_doubling!\` and \`end_transition!\`.
@kernel nuts_trajectory(z, step_size, max_depth, divergence_threshold) = begin
    expanding = (num_doublings &lt; max_depth) &amp; !diverged &amp; !turning

    step!() = begin
        begin_transition!()
        while expanding
            begin_doubling!()
            for leaf in 0:(half_size - 1)
                extend!(leaf)
                (diverged | turning) &amp;&amp; break
            end
            finish_doubling!()
        end
        end_transition!()
    end

    # The body of that loop, one leapfrog step per call, for lanes that each
    # follow their own tree: after \`begin_transition!()\` and \`begin_doubling!()\`,
    # each call adds one state, and \`in_transition\` turns false when the
    # trajectory ends.
    nuts_advance!() = begin
        extend!(leaf)
        leaf += 1
        if (leaf == half_size) | diverged | turning
            finish_doubling!()
            if expanding
                begin_doubling!()
            else
                end_transition!()
                in_transition = false
            end
        end
    end

    begin_transition!() = begin
        refresh!()
        seed_tree!()
    end

    # A trajectory of one state: both ends, the draw and the new half&#39;s draw are z.
    seed_ends!() = begin
        momentum0 = z.momentum
        energy0 = z.energy
        left = (; z.position, z.momentum, z.logdensity, z.gradient)
        right = copy(left)
        proposal = (; z.position, z.momentum, z.logdensity, z.gradient, z.energy)
        candidate = copy(proposal)
    end

    # The weight of that one state, the acceptance of no proposal yet, and a tape
    # without the shares of the transition before: \`n_states\` is still that
    # transition&#39;s count here, and the rule sets it to zero next.
    seed_weights!() = begin
        weight = zero(step_size)
        sum_log_accept = oftype(step_size, -Inf)
        # The two sums of a half. The first state of every half sets both (\`propose_first!\`), so nothing reads
        # these two values. They are assigned here so that a transition does not take the two at entry:
        # the schedule cannot show that the loop over a half&#39;s states writes them before they are read.
        half_weight = zero(step_size)
        half_accept = zero(step_size)
        if record
            zero_weight = zero(step_size)
            for old_row in 1:n_states
                leaf_weights[old_row + 1] = zero_weight
            end
        end
    end

    # That state&#39;s row of the tape, and its observation. \`n_states\` is zero.
    record_seed!() = begin
        if record
            leaf_weights[n_states + 1] = one(step_size)
            energy_error = weight
            record_state!()
        end
        if observe
            observe_initial!(; z=point)
        end
    end

    # The new half starts at one end of the trajectory and doubles its length.
    begin_doubling!() = begin
        half_size = 2^num_doublings
        forward, subtree_key, choice_key = doubling(tree_key, num_doublings)
        signed_step = ifelse(forward, step_size, -step_size)
        if forward
            copy!(z, right)
        else
            copy!(z, left)
        end
        leaf = 0
    end

    # What the state z counts for: its share of the acceptance rate, whether it
    # diverged, and its row of the tape.
    weigh_state!() = begin
        log_accept = min(energy_error, zero(energy_error))
        diverged = energy_error &lt; -divergence_threshold
        if record
            leaf_weights[n_states + 1] = zero_weight
            record_state!()
        end
        if observe
            observe_leaf!(; z=point, energy_error, index=n_states)
        end
    end

    # The half proposes each of its states with probability proportional to
    # exp(-energy). It holds one of them, at first its first state.
    propose_first!() = begin
        copy!(candidate, z)
        half_weight = energy_error
        half_accept = log_accept
    end

    # A later state z takes the place of the one that the half holds, with z&#39;s
    # share of the weight so far. The choice is made at every state, not once
    # per joined pair: that keeps the draws that earlier versions gave for a
    # key. \`leaf\` counts the states of the half from zero.
    propose_next!(leaf) = begin
        probability = inv(one(half_weight) + exp(half_weight - energy_error))
        take = choose_leaf(subtree_key, leaf, probability)
        if take
            copy!(candidate, z)
        end
        half_weight = logaddexp(half_weight, energy_error)
        half_accept = logaddexp(half_accept, log_accept)
    end

    # The new half takes the draw with probability min(1, w_new / w_old).
    accept_half!() = begin
        log_switch = min(half_weight - weight, zero(weight))
        probability = exp(log_switch)
        take = choose_doubling(choice_key, probability)
        if take
            copy!(proposal, candidate)
        end
        if record
            reweight_tape!()
        end
        weight = logaddexp(weight, half_weight)
    end

    # With \`record\`, a tape holds every state in the order of integration, its
    # energy error and its probability of being the draw.
    record_state!() = begin
        leaf_positions[n_states + 1] = z.position
        leaf_gradients[n_states + 1] = z.gradient
        energy_errors[n_states + 1] = energy_error
    end
    # The new half takes the draw with \`probability\`. The states before it keep
    # their shares of the rest, and its own states share \`probability\` in
    # proportion to exp(-energy).
    reweight_tape!() = begin
        stay_probability = -expm1(log_switch)
        for old_row in 1:half_size
            leaf_weights[old_row] = leaf_weights[old_row] * stay_probability
            new_row = old_row + half_size
            leaf_weights[new_row] = ifelse(probability &gt; 0, probability * exp(energy_errors[new_row] - half_weight), zero(probability))
        end
    end
end

# \`nuts\` reads of the phase point z only its position, momentum, velocity,
# gradient, energy, log density and the constant metric \`z.inverse_mass\`, with
# which the momentum at an end of a run gives the velocity there. The draw of a new
# momentum also depends on the metric: it is \`refresh!\`, which stands beside
# the phase point (\`euclidean_refresh\`).
@kernel nuts(z, step_size, max_depth, divergence_threshold) = begin
    # A run of consecutive states: the momenta at its two ends and their sum
    # over the run. A join also needs the velocities at the two ends, and the
    # run that grows carries them.
    #
    # A run that waits has one of two forms, fixed when the method is built
    # (\`keep_velocities\`). Under a dense metric, where a velocity is a product
    # with a full matrix, the run keeps its velocities: then no join computes
    # one, and a chain carries two more vectors for every height of the tree.
    # Under a diagonal or a low-rank metric the run keeps its momenta only,
    # and \`moving\` computes the two velocities for a join; a low-rank segment
    # can be built in the first form. These four functions are all that knows
    # the form.
    #
    # The run of the one state z, as it waits.
    span() = keep_velocities ?
        (; first=z.momentum, last=z.momentum, rho=z.momentum, v_first=z.velocity, v_last=z.velocity) :
        (; first=z.momentum, last=z.momentum, rho=z.momentum)
    # A run with its velocities as it waits, and a waiting run with its velocities.
    kept(a) = keep_velocities ? a : (; a.first, a.last, a.rho)
    moving(a) = keep_velocities ? a :
        (; a.first, a.last, a.rho, v_first=velocity_of(a.first), v_last=velocity_of(a.last))
    # A run as it waits, seen from its other end.
    reversed(a) = keep_velocities ?
        (; first=a.last, last=a.first, a.rho, v_first=a.v_last, v_last=a.v_first) :
        (; first=a.last, last=a.first, a.rho)
    velocity_of(p) = kinetic_velocity(z.inverse_mass, p)

    # Does a run whose momenta sum to rho move against the velocity u or v at
    # either end? As DynamicHMC stops, a dot product of exactly zero is no
    # turn. As Stan stops (\`rule=:stan\`), it is one.
    turns(u, v, rho) = begin
        if zero_turns
            return (dot(u, rho) &lt;= 0) | (dot(v, rho) &lt;= 0)
        else
            return (dot(u, rho) &lt; 0) | (dot(v, rho) &lt; 0)
        end
    end

    # Two neighbouring runs of 2^height states each as one, and whether it
    # turns: as a whole, or either run together with the nearest state of the
    # other. For two single states those three tests are one and the same, on
    # the same numbers, so the two further ones only repeat the first.
    join(a, b, height) = begin
        rho = a.rho .+ b.rho
        turned = turns(a.v_first, b.v_last, rho)
        if only_saves_work(height &gt; 0)
            turned = turned | turns(a.v_first, b.v_first, a.rho .+ b.first) | turns(a.v_last, b.v_last, a.last .+ b.rho)
        end
        joined = (; a.first, b.last, rho, a.v_first, b.v_last)
        return joined, turned
    end

    # The next state of the new half, joined with the subtrees it completes.
    # \`leaf\` counts the states of the half from zero.
    extend!(leaf) = begin
        leapfrog!(z; step_size=signed_step)
        n_states += 1
        energy_error = energy0 - z.energy
        # A state that the target cannot evaluate has no weight. DynamicHMC
        # reads every log density that is not finite as -Inf, also one of +Inf.
        unusable = isnan(energy_error) | (z.logdensity == oftype(z.logdensity, Inf))
        energy_error = ifelse(unusable, oftype(energy_error, -Inf), energy_error)
        weigh_state!()
        if leaf == 0
            propose_first!()
        else
            propose_next!(leaf)
        end
        if !diverged
            join_pending!(leaf)
        end
    end

    # The new state as a subtree of its own, joined with every waiting subtree
    # that it completes: one join for each trailing one bit of \`leaf\`. All joins
    # of a state are here, so that a program for many chains can do them in one
    # pass over the waiting subtrees without a change elsewhere. The sum of the
    # momenta goes from height to height, in this order of addition.
    join_pending!(leaf) = begin
        tree = (; first=z.momentum, last=z.momentum, rho=z.momentum, v_first=z.velocity, v_last=z.velocity)
        height = 0
        while isodd(leaf &gt;&gt; height) &amp; !turning
            waiting = pending[height + 1]
            tree, turning = join(moving(waiting), tree, height)
            height += 1
        end
        pending[height + 1] = kept(tree)
    end

    # A trajectory of the one state z.
    seed_tree!() = begin
        seed_ends!()
        path = span()
        pending = Vector{typeof(path)}(undef, max_depth)    # the subtree that waits at each height
        seed_weights!()
        n_states = 0
        num_doublings = 0
        num_joined = 0
        diverged = false
        turning = false
        record_seed!()
    end

    finish_doubling!() = begin
        sum_log_accept = logaddexp(sum_log_accept, half_accept)
        if !diverged &amp; !turning
            accept_half!()
            num_joined += 1
            half = pending[num_doublings + 1]
            if forward
                joined, turning = join(moving(path), moving(half), num_doublings)
                path = kept(joined)
                copy!(right, z)
            else
                # Seen from its left end, the trajectory runs the other way.
                joined, turning = join(moving(reversed(path)), moving(half), num_doublings)
                path = reversed(joined)
                copy!(left, z)
            end
        end
        num_doublings += 1
    end

    end_transition!() = begin
        copy!(z, proposal)
        depth = num_joined
        # A mean of probabilities. Summed as logarithms it can round to more
        # than 1, and DynamicHMC limits it here.
        acceptance_rate = min(exp(sum_log_accept) / n_states, one(step_size))
    end
end

# The same sampler with the stopping rule and the arithmetic of BlackJAX. It
# differs from \`nuts\` in four ways. A waiting subtree is kept as its first
# momentum and the sum of the half up to that state, so the momenta of a joined
# run are summed as a difference of two running sums. A run turns when it moves
# against the velocity at an end or across it (\`&lt;=\`), tested on the sum without
# half of each end momentum, and only for the run as a whole. A state that
# diverged still joins, and a half that stopped early still extends the
# trajectory. The position moves along the gradient of the kinetic energy
# (\`drift\`), which is the velocity.
#
# This text keeps BlackJAX&#39;s arithmetic for the same-key comparison, so it is
# written for a Euclidean phase point: it reads the metric \`z.inverse_mass\`.
# With a diagonal metric the values are BlackJAX&#39;s bit for bit. With a dense
# metric they agree to rounding, and bit for bit where the products are summed
# in the same order: BlackJAX sums two halved products for the drift where
# this text has one.
@kernel blackjax_nuts(z, step_size, max_depth, divergence_threshold) = begin
    # Does the run from the state with momentum p to z, whose momenta sum to rho, turn?
    turns(p, rho) = begin
        inner = rho .- (p .+ z.momentum) ./ 2
        v_a = kinetic_velocity(z.inverse_mass, p)
        return (dot(v_a, inner) &lt;= 0) | (dot(z.velocity, inner) &lt;= 0)
    end

    extend!(leaf) = begin
        z.momentum = z.momentum .+ (signed_step / 2) .* z.gradient
        drift_velocity = drift(z.inverse_mass, z.momentum)
        z.position = z.position .+ signed_step .* drift_velocity
        z.momentum = z.momentum .+ (signed_step / 2) .* z.gradient
        n_states += 1
        energy_error = energy0 - z.energy
        energy_error = ifelse(isnan(energy_error), oftype(energy_error, -Inf), energy_error)
        weigh_state!()
        if leaf == 0
            propose_first!()
            half_sum = z.momentum
        else
            propose_next!(leaf)
            half_sum = half_sum .+ z.momentum
        end
        join_pending!(leaf)
    end

    # All joins of the new state: one for each trailing one bit of \`leaf\`. A
    # waiting subtree is the first momentum of its run and the sum of the half
    # up to that state, so the momenta of a joined run sum to a difference.
    join_pending!(leaf) = begin
        tree = (; first=z.momentum, sum=half_sum)
        height = 0
        while isodd(leaf &gt;&gt; height) &amp; !turning
            waiting = pending[height + 1]
            rho = (half_sum .- waiting.sum) .+ waiting.first
            turning = turns(waiting.first, rho)
            tree = waiting                          # the joined run starts where the waiting one did
            height += 1
        end
        pending[height + 1] = tree
    end

    seed_tree!() = begin
        seed_ends!()
        total = momentum0                       # the sum of the trajectory&#39;s momenta
        half_sum = momentum0
        tree = (; first=z.momentum, sum=half_sum)
        pending = Vector{typeof(tree)}(undef, max_depth)
        seed_weights!()
        n_states = 0
        num_doublings = 0
        diverged = false
        turning = false
        record_seed!()
    end

    finish_doubling!() = begin
        sum_log_accept = logaddexp(sum_log_accept, half_accept)
        if !diverged &amp; !turning
            accept_half!()
        end
        total = total .+ half_sum
        if forward
            far_turn = turns(left.momentum, total)
            copy!(right, z)
        else
            far_turn = turns(right.momentum, total)
            copy!(left, z)
        end
        turning = turning | far_turn
        num_doublings += 1
    end

    end_transition!() = begin
        copy!(z, proposal)
        depth = num_doublings
        # BlackJAX returns this quotient as it is, also where it rounds to more
        # than 1.
        acceptance_rate = exp(sum_log_accept) / n_states
    end
end

# A new momentum for a Euclidean phase point, drawn for its metric from the
# transition&#39;s key, and the key that the rest of the transition draws from.
@kernel euclidean_refresh(z, key) = begin
    refresh!() = begin
        momentum0, tree_key = momentum_and_tree(key, z.position, z.inverse_mass)
        z.momentum = momentum0
    end
end

# One transition of a chain whose draws come from a stream. The state carries
# the number of the transition, counted from 1, and moves it on, so that who
# runs the chain folds no key and counts nothing.
@kernel _nuts_chain_step(chain_key, transition) = begin
    chain_step!() = begin
        transition = counted_from_one(transition)
        key = transition_key(chain_key, transition)
        step!()
        transition += 1
        transition = counted_from_one(transition)
    end
end

const _NUTS_RULES = (:dynamichmc, :stan, :blackjax)
# A rule type is given as a value of it, \`StanRule()\`. The type alone is a slip that the words name.
_nuts_rule(rule) = rule in _NUTS_RULES ? rule : throw(ArgumentError(&quot;unknown stopping rule $rule&quot; *
    (rule isa Type &amp;&amp; rule &lt;: NUTSRule ? &quot;: a rule type is given as a value of it, \`$rule()\`&quot; : &quot;&quot;)))
_nuts_states(rule) = (nuts_trajectory, rule === :blackjax ? blackjax_nuts : nuts, euclidean_refresh)
# What the text of a rule takes as fixed when a method is built from it.
# \`keep_velocities\` is the form of a run that waits (\`nuts\`): what the metric
# keeps on every target (\`_nuts_keeps_velocities\`), unless a builder whose
# tree no caller holds was asked for the other form (\`nuts_segment_method\`).
# \`zero_turns\` is Stan&#39;s test of a turn. The pieces of a method say which rule they are of, and a builder
# takes the test from them (\`_zero_turns\`).
_nuts_constants(rule, metric; record, observe, keep_velocities=_nuts_keeps_velocities(metric),
        zero_turns=rule === :stan) =
    (; record, observe, zero_turns, keep_velocities)
# Where added code may listen: at the first state of a transition, and at every
# state a leapfrog step adds, after it is weighed. Both pass the phase point as
# \`z\`; a leaf also its \`energy_error\` and its \`index\`, the number of the state.
# A listener takes those it names. \`z\` is the group \`point\` of the builder
# (\`_POINT\`): the position, the momentum and what the phase point computes from
# them, \`logdensity\`, \`gradient\`, \`velocity\` and \`energy\`. The phase point&#39;s
# other inputs are the method&#39;s, the metric and the control; a point does not
# pass them, and a chain that keeps its metric does not offer it.
# \`energy_error\` is the energy of the transition&#39;s first state less the energy
# of this one, and \`-Inf\` where that difference is NaN (\`_nuts_error\`). The
# transition&#39;s \`acceptance_rate\` is the mean of \`exp(min(energy_error, 0))\` over
# these states: NUTS accepts no single state.
const _NUTS_POINTS = (:observe_initial!, :observe_leaf!)
# Where a chain that runs this transition lets added code listen besides: once in a chain, in its first round and
# before its first transition. There a listener starts what it keeps over the whole run. The point passes the
# \`position\` that the chain starts from, which gives a field its shape, and no phase point: no momentum is drawn yet,
# so a momentum and an energy would belong to no trajectory. The first \`observe_initial!\` follows from the same
# position and passes its log density and its gradient.
# Each chain calls it behind a condition on its own state, which a chain that goes on from stored values has passed.
# So it is not called there again, and not at a restart of the warm-up either. The loop of a method that takes
# examples is its caller&#39;s, and so is the start of a run: such a method has no such point.
const _NUTS_CHAIN_POINTS = (:observe_chain_start!,)
# What a layer may replace: the test of a turn. \`nuts\` has \`turns(u, v, rho)\`
# and \`blackjax_nuts\` has \`turns(p, rho)\`, so a layer names the state it is for.
# The second assigns \`inner\` and \`v_a\`. No other statement names either, and none
# may before a call of \`turns\`, or of a method that calls it: a layer may leave
# the assignments out (the head of kernel_extensions.jl, &quot;Which routine the
# author may open&quot;).
const _NUTS_OPEN = _OPEN_ROUTINES
# What the header of an extension may name besides the inputs: the number of
# doublings done, 0 while the first tree is built. A tree of \`num_doublings\`
# doublings has \`2^num_doublings\` states.
const _NUTS_OFFERED = (:num_doublings,)
# What a chain that runs this transition offers besides. On the single
# transition these two are inputs, which a header names anyway; a chain keeps
# them in its state, and offers them so that an observer written for the
# transition runs on the chain. At both points the value is the one that the
# transition under way uses: the warm-up assigns \`step_size\` in its first search,
# before any transition, and after a transition&#39;s last leaf; the fixed-metric
# chain after a transition&#39;s last leaf, and between rounds when it freezes the
# metric, where it ends every transition that is under way. Neither assigns
# \`max_depth\`. \`inverse_mass\` is not offered: its form differs by metric.
const _NUTS_CHAIN_OFFERED = (:step_size, :max_depth)

# Which texts make up a NUTS method (kernel_extensions.jl). Beside the Symbols,
# a rule can be a value of a type that describes it, and an ordinary Julia
# function gives the texts of its method for a metric. Another package adds a
# rule with its own type and one method, \`nuts_pieces(::ItsRule, metric::Val)\`,
# and can choose by the metric too, as in \`nuts_pieces(::ItsRule, ::Val{:dense})\`.
# Every builder of a NUTS method takes its texts from here.
&quot;&quot;&quot;
    NUTSRule

The supertype of a value that describes the stopping rule of a NUTS method. A builder of a NUTS method
takes such a value as \`rule\`, beside the Symbols: \`DynamicHMCRule()\`, \`StanRule()\` and \`BlackJAXRule()\`
give the methods of \`:dynamichmc\`, \`:stan\` and \`:blackjax\`.

Another package describes a method of its own with a subtype and one method of [\`nuts_pieces\`](@ref),
which returns the texts the method is built from:

    struct CountedRule &lt;: NUTSRule end
    ReactiveKernelMethods.nuts_pieces(::CountedRule, metric::Val) =
        merge(nuts_pieces(DynamicHMCRule(), metric), leaf_count)

\`reactive_nuts_method(; value_and_gradient, rule=CountedRule())\` is then the method that
\`observers=(leaf_count,)\` gives. The texts of a subtype are DynamicHMC&#39;s, with what it merges into them:
a subtype of another package takes DynamicHMC&#39;s kernels, so its pieces are built on \`DynamicHMCRule()\` or
on \`StanRule()\`, and pieces built on \`BlackJAXRule()\` are refused under it.
&quot;&quot;&quot;
abstract type NUTSRule end
&quot;&quot;&quot;\`DynamicHMCRule()\`: the stopping rule of \`rule=:dynamichmc\`, as a [\`NUTSRule\`](@ref).&quot;&quot;&quot;
struct DynamicHMCRule &lt;: NUTSRule end
&quot;&quot;&quot;\`StanRule()\`: the stopping rule of \`rule=:stan\`, as a [\`NUTSRule\`](@ref).&quot;&quot;&quot;
struct StanRule &lt;: NUTSRule end
&quot;&quot;&quot;\`BlackJAXRule()\`: the stopping rule of \`rule=:blackjax\`, as a [\`NUTSRule\`](@ref).&quot;&quot;&quot;
struct BlackJAXRule &lt;: NUTSRule end

&quot;&quot;&quot;
    nuts_pieces(rule, metric)

The texts that a NUTS method is built from, for a stopping rule and a metric. \`rule\` is a Symbol or a
[\`NUTSRule\`](@ref); \`metric\` is the builder&#39;s Symbol, or a \`Val\` of it where a method chooses by the metric,
as in \`nuts_pieces(::MyRule, ::Val{:dense})\`.

\`merge(pieces, observer)\` returns the pieces with one more observer behind those they have, and leaves
\`pieces\` as it was.

The pieces say which rule they are of, and a method takes its test of a turn from them. So
\`nuts_pieces(:stan, metric)\` and \`nuts_pieces(StanRule(), metric)\` give Stan&#39;s method wherever they are
built from: under a builder that is given them, under the warm-up, which has no \`rule\`, and under a rule
type of another package whose method builds on them.

A builder takes pieces as \`pieces=\`, in place of those of its \`rule\`. With pieces of DynamicHMC&#39;s rule or
of Stan&#39;s, \`rule\` is left out. Pieces of BlackJAX&#39;s rule are given together with \`rule=:blackjax\`: the
kernels of a method are those of the builder&#39;s \`rule\`, and DynamicHMC&#39;s, which it has where \`rule\` is left
out, serve Stan&#39;s texts too. A \`rule\` of the package beside pieces that are of another rule is refused.
&quot;&quot;&quot;
nuts_pieces(rule, metric::Symbol) = nuts_pieces(rule, Val(metric))
nuts_pieces(rule::Symbol, ::Val) = _KernelPieces(_nuts_states(_nuts_rule(rule));
    points=_NUTS_POINTS, open=_NUTS_OPEN, offered=_NUTS_OFFERED, rule)
nuts_pieces(::DynamicHMCRule, metric::Val) = nuts_pieces(:dynamichmc, metric)
nuts_pieces(::BlackJAXRule, metric::Val) = nuts_pieces(:blackjax, metric)
# Stan stops as DynamicHMC does and also at a dot product of exactly zero: the
# texts of \`:stan\` with the test of a turn replaced. (\`rule=:stan\` reaches the
# same test through the constant \`zero_turns\`, which these pieces say too and
# which the replaced test does not read.)
nuts_pieces(::StanRule, metric::Val) = merge(nuts_pieces(:stan, metric), stan_turns; replace=(:turns,))
@kernel stan_turns() = begin
    nuts.turns(u, v, rho) = (dot(u, rho) &lt;= 0) | (dot(v, rho) &lt;= 0)
end

# The built-in rule on whose arithmetic the texts of a rule are written: it
# gives the kernels they call and what they take as fixed.
nuts_family(rule) = _nuts_rule(rule)
nuts_family(::NUTSRule) = :dynamichmc
nuts_family(::BlackJAXRule) = :blackjax
# Is the rule a type of another package? Such a rule is of DynamicHMC&#39;s family,
# whatever its method of \`nuts_pieces\` builds on. The refusal below tells its
# author the two rules to build on, and does not name \`nuts_family\`, which is
# not public.
_rule_of_another_package(rule) = rule isa NUTSRule &amp;&amp; !(rule isa Union{DynamicHMCRule,StanRule,BlackJAXRule})
# The rule of the package that a \`rule\` names: a Symbol names itself, the package&#39;s three types name
# theirs, and a rule type of another package names none.
_nuts_rule_name(rule) = _nuts_rule(rule)
_nuts_rule_name(::DynamicHMCRule) = :dynamichmc
_nuts_rule_name(::StanRule) = :stan
_nuts_rule_name(::BlackJAXRule) = :blackjax
_nuts_rule_name(::NUTSRule) = nothing
# The rule that a builder with the keywords \`rule\` and \`pieces\` builds by. \`rule\` is \`nothing\` where the
# caller left it out, which is DynamicHMC&#39;s rule. Pieces say which rule they are of, and the method takes
# its test of a turn from them (\`_zero_turns\`). So a rule of the package beside pieces of another rule
# says two things, and is refused. A rule type of another package names no rule of the package: its
# method takes what its pieces say. Pieces of the other family of kernels are refused with the text they
# hold (\`_nuts_method_pieces\`).
function _nuts_asked(@nospecialize(rule), @nospecialize(pieces))
    isnothing(rule) &amp;&amp; return :dynamichmc
    named = _nuts_rule_name(rule)
    said = pieces isa _KernelPieces ? pieces.rule : nothing
    (isnothing(named) || isnothing(said) || named === said || (named === :blackjax) != (said === :blackjax)) &amp;&amp;
        return rule
    throw(ArgumentError(&quot;the pieces are of the rule \`$(repr(said))\`, and the builder was given &quot; *
        &quot;\`rule=$(repr(rule))\`. Pieces say which rule they are of, and a method takes its test of a turn from &quot; *
        &quot;them: leave \`rule\` out, or build the pieces with \`nuts_pieces\` on the rule that is meant&quot;))
end
# Does the method count a dot product of exactly zero as a turn? The text of \`nuts\` holds that fixed
# (\`zero_turns\`), and the pieces say it with the rule they are of, which is Stan&#39;s or not. Pieces that say
# no rule leave it to the builder&#39;s.
_zero_turns(pieces::_KernelPieces, rule) = something(pieces.rule, rule) === :stan

# The first of \`states\` that stands in \`other\` and not in \`mine\`, or \`nothing\`.
# A state is a large immutable value of a type of its own. Where Julia knows the
# types of both sides, it compiles \`===\` field by field: a \`filter\` with a
# closure took a sixth of a first build&#39;s code generation for that. Here the
# types are not known, \`===\` is one call, and the loop is compiled once for all
# states (\`test/builder_new_target.jl\`).
Base.@nospecializeinfer function _state_of_another(@nospecialize(states::Tuple), @nospecialize(mine::Tuple),
        @nospecialize(other::Tuple))
    for i in 1:nfields(states)
        state = getfield(states, i)
        _stands_in(state, other) &amp;&amp; !_stands_in(state, mine) &amp;&amp; return state
    end
    nothing
end
Base.@nospecializeinfer function _stands_in(@nospecialize(state), @nospecialize(states::Tuple))
    for i in 1:nfields(states)
        getfield(states, i) === state &amp;&amp; return true
    end
    false
end

# The texts that a builder makes its method from: those of the rule and the
# metric, or the \`pieces\` it was given; the builder&#39;s own states behind them;
# and then the extensions given by keyword. \`layers\` are states that replace a
# routine of \`_NUTS_OPEN\`, and \`observers\` are states that listen at \`_NUTS_POINTS\`
# and at the points that the builder&#39;s own states name (\`points\`).
function _nuts_method_pieces(rule, metric, more::Tuple=(); pieces=nothing, layers=(), observers=(), offered=(),
        points=(), added=(), ruled::Bool=true)
    # Where the extensions came from that the pieces bring: for the refusal of one that is given again.
    held = isnothing(pieces) ? &quot;the pieces of \`rule=$(repr(rule))\` hold it&quot; : &quot;the pieces given as \`pieces=\` hold it&quot;
    pieces = isnothing(pieces) ? nuts_pieces(rule, metric) : pieces
    # The kernels follow the rule&#39;s family, and the texts follow the pieces:
    # the two have to be of one family. \`ruled\` says that the builder has a
    # keyword \`rule\`, which a chain has not.
    family = nuts_family(rule)
    mine, other = _nuts_states(family), _nuts_states(family === :blackjax ? :dynamichmc : :blackjax)
    foreign = _state_of_another(pieces.states, mine, other)
    isnothing(foreign) || throw(ArgumentError(
        &quot;the pieces hold the text \`$(foreign.name)\`, which is the text of another rule than this method&#39;s, &quot; *
        &quot;\`$(repr(rule))\`. A method takes its kernels from its rule and its texts from the &quot; *
        &quot;pieces, so the two are of one rule&quot; * (_rule_of_another_package(rule) ?
            &quot;. A rule type of another package takes DynamicHMC&#39;s kernels in this version: build its pieces with &quot; *
            &quot;\`nuts_pieces\` on \`DynamicHMCRule()\` or \`StanRule()\`&quot; :
            &quot;: build the pieces with \`nuts_pieces\` on that rule&quot; * (ruled &amp;&amp; !isnothing(pieces.rule) ?
                &quot;, or give the builder \`rule=$(repr(pieces.rule))\`, which is the rule of these pieces&quot; : &quot;&quot;))))
    # The builder&#39;s own states come with their points and with what their author offers for reading.
    isempty(more) || (pieces = _pieces(pieces; states=(pieces.states..., more...), points=(pieces.points..., points...),
        offered=(pieces.offered..., (n for n in offered if n ∉ pieces.offered)...)))
    # The inputs that the builder&#39;s caller added for the extensions (\`_check_added\`).
    _with_extensions(_pieces(pieces; added); layers, observers, held)
end

&quot;&quot;&quot;
    reactive_nuts_method(; value_and_gradient, rule=nothing, metric=:diagonal,
                         float_type=Float64, randomness=nuts_randomness(), record_leaves=false,
                         pieces=nothing, observers=(), inputs=(;), axes=(;))

Construct one fixed-metric NUTS transition. The target binding takes
\`(position, control)\` and returns \`(logdensity, gradient)\`. With cached
initial log density and gradient, it runs once per visited leaf.
\`rule\` is \`:dynamichmc\`, which it is where it is left out, \`:stan\` or
\`:blackjax\`, and \`metric\` is \`:diagonal\` or \`:dense\`. \`:stan\` makes the three
turn tests of \`:dynamichmc\` and also counts a dot product of exactly zero as a
turn, as Stan does.
\`pieces\` are the texts of the method, as [\`nuts_pieces\`](@ref) gives them, in
place of those of \`rule\`. They say which rule they are of. With pieces of
\`:dynamichmc\` or \`:stan\`, leave \`rule\` out: beside Stan&#39;s pieces,
\`rule=:dynamichmc\` written out is refused. Give pieces of \`:blackjax\` together
with \`rule=:blackjax\`.
The output \`acceptance_rate\` is the mean acceptance probability of the visited
leaves. Under \`:dynamichmc\` and \`:stan\` it is at most 1, as in DynamicHMC. Under
\`:blackjax\` it is BlackJAX&#39;s quotient, which can exceed 1 by a few units in the
last place.
With recording enabled the leaf tape starts at the initial point, followed
by leapfrog evaluation order. Its valid prefix has \`n_states + 1\` rows.

\`observers\` are states that listen at the points \`observe_initial!\` and \`observe_leaf!\` of the transition
(manual: &quot;Adding code to a sampler&quot;). They run in the order given, write only their own fields, and leave
the draws as they are. \`inputs\` gives an example of every input that an observer names in its header and
the method does not have, by name, as in \`inputs=(; limit=0.5)\`. A floating-point example takes
\`float_type\`. A value given later, as \`reactive_nuts_state(method; ..., inputs=(; limit=0.25))\`, takes the
example&#39;s type: a real number for a floating-point input, an integer for an integer, a flag for a flag,
an array of as many dimensions for an array. Any other value is refused, and a whole floating-point
number such as \`2.0\` is no integer. \`rule\` is also a [\`NUTSRule\`](@ref).

\`axes\` says what the axes of an array in \`inputs\` follow, by name and with one word for each axis, as in
\`inputs=(; eye=ones(1, 1)), axes=(; eye=(:dimension, :dimension))\`. The words are \`:dimension\` for the length of
the position, \`:max_depth\` for the depth limit and \`:own\` for a size of the array&#39;s own. On an axis with one of the
first two words the number of entries of the example does not count, and a value given later that has another number
there is refused. An array that \`axes\` does not name has sizes of its own, and two axes with one number of entries in
the examples count as one size. An axis with \`:own\` has the size of the value that a state is given, whatever its
example has there. Where a text combines such an axis with another, as \`observed .- table * z.position\` does for
\`table\` given as \`(:own, :dimension)\`, the two have to agree in the examples and in every state, and the method is
built by the numbers of the examples on every axis with \`:own\` (manual: &quot;Adding code to a sampler&quot;).

With \`randomness=nuts_randomness(:stream)\` the method draws its own random numbers. It then takes the chain&#39;s
key, one integer, and the number of the transition, \`chain_key\` and \`transition\`, in place of \`key\`, and
returns \`transition\` one higher. See [\`nuts_randomness\`](@ref).
&quot;&quot;&quot;
function reactive_nuts_method(; value_and_gradient, rule=nothing, metric=:diagonal,
        float_type::Type{T}=Float64, randomness=nuts_randomness(), record_leaves=false,
        pieces=nothing, layers=(), observers=(), inputs=(;), axes=(;)) where {T&lt;:AbstractFloat}
    # \`rule\` left out is DynamicHMC&#39;s (\`_nuts_asked\`).
    _nuts_method(T, value_and_gradient, _nuts_asked(rule, pieces), metric, randomness, record_leaves, pieces,
        layers, observers, inputs, axes)
end
# \`value_and_gradient\` holds the type of the user&#39;s function, and so do the
# bindings made of it. Here they stand before a \`;\` and are taken as
# \`@nospecialize\` (\`_standard_transition\`, \`test/builder_new_target.jl\`). Of the
# code that builds a NUTS method, Julia compiles for a new target the two
# methods of \`reactive_nuts_method\` above, which hand the keywords on, the
# \`rule\` as it was asked for (\`_nuts_asked\`, which takes nothing of a target).
Base.@nospecializeinfer function _nuts_method(::Type{T}, @nospecialize(value_and_gradient), rule, metric,
        @nospecialize(randomness), record_leaves, @nospecialize(pieces), @nospecialize(layers),
        @nospecialize(observers), @nospecialize(inputs), @nospecialize(axes)) where {T&lt;:AbstractFloat}
    family = nuts_family(rule)
    metric in (:diagonal, :dense) || throw(ArgumentError(&quot;unknown metric $metric&quot;))
    # \`rule\` may be a \`NUTSRule\`; \`observers\` extend the method, and so do
    # \`layers\`, which are not public (kernel_extensions.jl); \`inputs\` gives an
    # example of every input they add, as in \`inputs=(; limit=0.5)\`. A
    # floating-point example takes \`float_type\`, on every target (\`_examples\`);
    # an integer stays an integer. \`pieces\` takes the texts with what \`merge\`
    # added to them. No example has a name that the method has (\`_add_inputs!\`,
    # \`_check_added\`). \`axes\` says what the axes of an added array follow.
    added = _examples(T, inputs)
    declared = _declared_axes(added, axes)
    extended = _nuts_extended(rule, pieces, layers, observers, added)
    # With a stream the transition runs under a driver of its own, which makes
    # its key. The texts of every other method stay as they are.
    stream = _draws_from_stream(randomness)
    driver, entry, chain = stream ? ((_nuts_chain_step,), :chain_step!, _NUTS_CHAIN) : ((), :step!, (;))
    pieces = _nuts_method_pieces(rule, metric, driver; pieces, layers, observers, added=keys(added))
    source(example, added) = _nuts_source(T, metric, record_leaves; example, chain, added)
    _nuts_from(_NUTSBuild(source, pieces, entry,
            _nuts_bindings(T, family, metric, value_and_gradient, _nuts_draws(randomness, T, metric)),
        _nuts_constants(family, metric; record=record_leaves, observe=_listens(pieces),
            zero_turns=_zero_turns(pieces, family)),
        (; point=_POINT), ()), added, extended, declared)
end
</code></pre></details></div><div data-backend-pane="julia" data-label="Generated Julia"><div class="language-julia" dir="ltr"><button title="Copy code" data-copied="Copied" class="copy"></button><span class="lang">julia</span><pre class="shiki shiki-themes github-light github-dark" style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;--shiki-light-bg:#fff;--shiki-dark-bg:#24292e;" tabindex="0" dir="ltr"><code><span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">rho </span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">=</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;"> (rho_buffer .</span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">=</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;"> (half_sum </span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">.-</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;"> waiting_sum) </span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">.+</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;"> waiting_first)</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">turns_70_inner </span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">=</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;"> (turns_70_inner_buffer .</span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">=</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;"> rho </span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">.-</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;"> (waiting_first </span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">.+</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;"> momentum) </span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">./</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF;"> 2</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">)</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">turns_70_v_a </span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">=</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;"> (turns_70_v_a_buffer .</span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">=</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;"> inverse_mass </span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">.*</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;"> waiting_first)</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">turns_70_result </span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">=</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;"> (</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF;">dot</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">(turns_70_v_a, turns_70_inner) </span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">&lt;=</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF;"> 0</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">) </span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">|</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;"> (</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF;">dot</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">(velocity, turns_70_inner) </span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">&lt;=</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF;"> 0</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">)</span></span></code></pre></div><details class="kernel-full-source"><summary>Complete generated Julia transition</summary><a href="/ReactiveKernelMethods.jl/dev/files/generated/samplers/julia/nuts.jl" download="nuts.jl">Download nuts.jl</a><pre tabindex="0" aria-label="nuts.jl"><code>((ws, out, oracle, args)-&gt;begin
        local joint8, momentum, expanding, tree_first, tree_sum, half_size, forward, subtree_key, choice_key, signed_step, leaf, count, index, more, drift_velocity, energy_error, log_accept, condition1, probability, take, height, condition2, waiting_first, waiting_sum, rho, turns_70_inner, turns_70_v_a, turns_70_result, condition3, condition4, log_switch, turns_76_inner, turns_76_v_a, turns_76_result, far_turn, turns_80_inner, turns_80_v_a, turns_80_result
        local momentum0_buffer = ws.banks.momentum0_buffer
        local velocity_buffer = ws.banks.velocity_buffer
        local left_position_buffer = ws.banks.left_position_buffer
        local left_momentum_buffer = ws.banks.left_momentum_buffer
        local left_gradient_buffer = ws.banks.left_gradient_buffer
        local right_position_buffer = ws.banks.right_position_buffer
        local right_momentum_buffer = ws.banks.right_momentum_buffer
        local right_gradient_buffer = ws.banks.right_gradient_buffer
        local proposal_position_buffer = ws.banks.proposal_position_buffer
        local proposal_gradient_buffer = ws.banks.proposal_gradient_buffer
        local candidate_position_buffer = ws.banks.candidate_position_buffer
        local candidate_gradient_buffer = ws.banks.candidate_gradient_buffer
        local total_buffer = ws.banks.total_buffer
        local half_sum_buffer = ws.banks.half_sum_buffer
        local position_buffer = ws.banks.position_buffer
        local momentum_buffer = ws.banks.momentum_buffer
        local gradient_buffer = ws.banks.gradient_buffer
        local drift_velocity_buffer = ws.banks.drift_velocity_buffer
        local joint8_buffer = ws.banks.joint8_buffer
        local tree_first_buffer = ws.banks.tree_first_buffer
        local tree_sum_buffer = ws.banks.tree_sum_buffer
        local waiting_first_buffer = ws.banks.waiting_first_buffer
        local waiting_sum_buffer = ws.banks.waiting_sum_buffer
        local rho_buffer = ws.banks.rho_buffer
        local turns_70_inner_buffer = ws.banks.turns_70_inner_buffer
        local turns_70_v_a_buffer = ws.banks.turns_70_v_a_buffer
        local pending_first_buffer = ws.banks.pending_first_buffer
        local pending_sum_buffer = ws.banks.pending_sum_buffer
        local turns_76_inner_buffer = ws.banks.turns_76_inner_buffer
        local turns_76_v_a_buffer = ws.banks.turns_76_v_a_buffer
        local turns_80_inner_buffer = ws.banks.turns_80_inner_buffer
        local turns_80_v_a_buffer = ws.banks.turns_80_v_a_buffer
        key = args[1]
        position = args[2]
        inverse_mass = args[3]
        control = args[4]
        step_size = args[5]
        max_depth = args[6]
        divergence_threshold = args[7]
        pending_first = args[8]
        pending_sum = args[9]
        logdensity = args[10]
        gradient = args[11]
        local input_leaves = _julia_data_leaves((args[3],))
        (momentum0, tree_key) = _julia_results!((momentum0_buffer, nothing), ws.kernels.momentum_and_tree((momentum0_buffer, nothing), key, position, inverse_mass), input_leaves, ())
        velocity = (velocity_buffer .= inverse_mass .* momentum0)
        energy = dot(momentum0, velocity) / 2 - logdensity
        energy0 = energy
        (left_position, left_momentum, left_logdensity, left_gradient) = (_julia_store!(left_position_buffer, position), _julia_keep!(left_momentum_buffer, momentum0, input_leaves, ()), logdensity, _julia_store!(left_gradient_buffer, gradient))
        (right_position, right_momentum, right_logdensity, right_gradient) = (_julia_store!(right_position_buffer, position), _julia_keep!(right_momentum_buffer, momentum0, input_leaves, ()), logdensity, _julia_store!(right_gradient_buffer, gradient))
        (proposal_position, proposal_logdensity, proposal_gradient, proposal_energy) = (_julia_store!(proposal_position_buffer, position), logdensity, _julia_store!(proposal_gradient_buffer, gradient), energy)
        (candidate_position, candidate_logdensity, candidate_gradient, candidate_energy) = (_julia_store!(candidate_position_buffer, position), logdensity, _julia_store!(candidate_gradient_buffer, gradient), energy)
        total = _julia_keep!(total_buffer, momentum0, input_leaves, ())
        half_sum = _julia_keep!(half_sum_buffer, momentum0, input_leaves, ())
        weight = zero(step_size)
        sum_log_accept = oftype(step_size, -Inf)
        half_weight = zero(step_size)
        half_accept = zero(step_size)
        n_states = 0
        num_doublings = 0
        diverged = false
        turning = false
        while true
            expanding = ((num_doublings &lt; max_depth) &amp; !diverged) &amp; !turning
            expanding || break
            half_size = 2 ^ num_doublings
            (forward, subtree_key, choice_key) = _julia_results!((nothing, nothing, nothing), ws.kernels.doubling(tree_key, num_doublings))
            signed_step = ifelse(forward, step_size, -step_size)
            if forward
                (position, momentum, logdensity, gradient) = (_julia_store!(position_buffer, right_position), _julia_keep!(momentum_buffer, right_momentum, input_leaves, ()), right_logdensity, _julia_store!(gradient_buffer, right_gradient))
            else
                (position, momentum, logdensity, gradient) = (_julia_store!(position_buffer, left_position), _julia_keep!(momentum_buffer, left_momentum, input_leaves, ()), left_logdensity, _julia_store!(gradient_buffer, left_gradient))
            end
            count = max((half_size - 1) + 1, 0)
            index = 0
            more = index &lt; count
            while true
                more || break
                index = index + 1
                more = index &lt; count
                leaf = index - 1
                momentum = (momentum_buffer .= momentum .+ (signed_step / 2) .* gradient)
                drift_velocity = (drift_velocity_buffer .= inverse_mass .* momentum)
                position = (position_buffer .= position .+ signed_step .* drift_velocity)
                joint8 = _julia_store!(joint8_buffer, (_oracle_value!(oracle, ws.oracle_frames[1], joint8_buffer[2], position, control)::Float64, joint8_buffer[2]))
                gradient = _julia_store!(gradient_buffer, joint8[2])
                momentum = (momentum_buffer .= momentum .+ (signed_step / 2) .* gradient)
                n_states = n_states + 1
                velocity = (velocity_buffer .= inverse_mass .* momentum)
                logdensity = joint8[1]
                energy = dot(momentum, velocity) / 2 - logdensity
                energy_error = energy0 - energy
                energy_error = ifelse(isnan(energy_error), oftype(energy_error, -Inf), energy_error)
                log_accept = min(energy_error, zero(energy_error))
                diverged = energy_error &lt; -divergence_threshold
                condition1 = leaf == 0
                if condition1
                    (candidate_position, candidate_logdensity, candidate_gradient, candidate_energy) = (_julia_store!(candidate_position_buffer, position), logdensity, _julia_store!(candidate_gradient_buffer, gradient), energy)
                    half_weight = energy_error
                    half_accept = log_accept
                    half_sum = _julia_store!(half_sum_buffer, momentum)
                else
                    probability = inv(one(half_weight) + exp(half_weight - energy_error))
                    take = _julia_store!(nothing, ws.kernels.choose_leaf(subtree_key, leaf, probability))
                    if take
                        (candidate_position, candidate_logdensity, candidate_gradient, candidate_energy) = (_julia_store!(candidate_position_buffer, position), logdensity, _julia_store!(candidate_gradient_buffer, gradient), energy)
                    end
                    half_weight = _julia_store!(nothing, LogExpFunctions.logaddexp(half_weight, energy_error))
                    half_accept = _julia_store!(nothing, LogExpFunctions.logaddexp(half_accept, log_accept))
                    half_sum = (half_sum_buffer .= half_sum .+ momentum)
                end
                (tree_first, tree_sum) = (_julia_store!(tree_first_buffer, momentum), _julia_store!(tree_sum_buffer, half_sum))
                height = 0
                while true
                    condition2 = isodd(leaf &gt;&gt; height) &amp; !turning
                    condition2 || break
                    waiting_first = _julia_store!(waiting_first_buffer, ws.kernels.compute_waiting_first(pending_first, height))
                    waiting_sum = _julia_store!(waiting_sum_buffer, ws.kernels.compute_waiting_sum(pending_sum, height))
                    rho = (rho_buffer .= (half_sum .- waiting_sum) .+ waiting_first)
                    turns_70_inner = (turns_70_inner_buffer .= rho .- (waiting_first .+ momentum) ./ 2)
                    turns_70_v_a = (turns_70_v_a_buffer .= inverse_mass .* waiting_first)
                    turns_70_result = (dot(turns_70_v_a, turns_70_inner) &lt;= 0) | (dot(velocity, turns_70_inner) &lt;= 0)
                    turning = turns_70_result
                    (tree_first, tree_sum) = (_julia_store!(tree_first_buffer, waiting_first), _julia_store!(tree_sum_buffer, waiting_sum))
                    height = height + 1
                end
                pending_first = _julia_store!(pending_first_buffer, begin
                            ws.kernels.compute_pending_first(pending_first_buffer, pending_first, height, tree_first)
                            pending_first_buffer
                        end)
                pending_sum = _julia_store!(pending_sum_buffer, begin
                            ws.kernels.compute_pending_sum(pending_sum_buffer, pending_sum, height, tree_sum)
                            pending_sum_buffer
                        end)
                condition3 = diverged | turning
                if condition3
                    more = false
                end
            end
            sum_log_accept = _julia_store!(nothing, LogExpFunctions.logaddexp(sum_log_accept, half_accept))
            condition4 = !diverged &amp; !turning
            if condition4
                log_switch = min(half_weight - weight, zero(weight))
                probability = exp(log_switch)
                take = _julia_store!(nothing, ws.kernels.choose_doubling(choice_key, probability))
                if take
                    (proposal_position, proposal_logdensity, proposal_gradient, proposal_energy) = (_julia_store!(proposal_position_buffer, candidate_position), candidate_logdensity, _julia_store!(proposal_gradient_buffer, candidate_gradient), candidate_energy)
                end
                weight = _julia_store!(nothing, LogExpFunctions.logaddexp(weight, half_weight))
            end
            total = (total_buffer .= total .+ half_sum)
            if forward
                turns_76_inner = (turns_76_inner_buffer .= total .- (left_momentum .+ momentum) ./ 2)
                turns_76_v_a = (turns_76_v_a_buffer .= inverse_mass .* left_momentum)
                velocity = (velocity_buffer .= inverse_mass .* momentum)
                turns_76_result = (dot(turns_76_v_a, turns_76_inner) &lt;= 0) | (dot(velocity, turns_76_inner) &lt;= 0)
                far_turn = turns_76_result
                (right_position, right_momentum, right_logdensity, right_gradient) = (_julia_store!(right_position_buffer, position), _julia_keep!(right_momentum_buffer, momentum, input_leaves, ()), logdensity, _julia_store!(right_gradient_buffer, gradient))
            else
                turns_80_inner = (turns_80_inner_buffer .= total .- (right_momentum .+ momentum) ./ 2)
                turns_80_v_a = (turns_80_v_a_buffer .= inverse_mass .* right_momentum)
                velocity = (velocity_buffer .= inverse_mass .* momentum)
                turns_80_result = (dot(turns_80_v_a, turns_80_inner) &lt;= 0) | (dot(velocity, turns_80_inner) &lt;= 0)
                far_turn = turns_80_result
                (left_position, left_momentum, left_logdensity, left_gradient) = (_julia_store!(left_position_buffer, position), _julia_keep!(left_momentum_buffer, momentum, input_leaves, ()), logdensity, _julia_store!(left_gradient_buffer, gradient))
            end
            turning = turning | far_turn
            num_doublings = num_doublings + 1
        end
        (position, logdensity, gradient, energy) = (_julia_store!(position_buffer, proposal_position), proposal_logdensity, _julia_store!(gradient_buffer, proposal_gradient), proposal_energy)
        depth = num_doublings
        acceptance_rate = exp(sum_log_accept) / n_states
        return _julia_outputs!(ws.outputs, out, (position, logdensity, gradient, energy, momentum0, n_states, depth, num_doublings, diverged, turning, acceptance_rate, left_position, left_momentum, left_logdensity, left_gradient, right_position, right_momentum, right_logdensity, right_gradient))
    end)
</code></pre></details></div><div data-backend-pane="jax" data-label="Generated JAX"><div class="language-python" dir="ltr"><button title="Copy code" data-copied="Copied" class="copy"></button><span class="lang">python</span><pre class="shiki shiki-themes github-light github-dark" style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;--shiki-light-bg:#fff;--shiki-dark-bg:#24292e;" tabindex="0" dir="ltr"><code><span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">rho </span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">=</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;"> half_sum_array_2 </span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">-</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;"> waiting_sum_array </span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">+</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;"> waiting_first_array</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">turns_70_inner </span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">=</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;"> rho </span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">-</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;"> (waiting_first_array </span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">+</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;"> momentum) </span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">/</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF;"> 2</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">turns_70_v_a </span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">=</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;"> inverse_mass_array </span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">*</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;"> waiting_first_array</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">turns_70_result </span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">=</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;"> jnp.asarray((jnp.vdot(turns_70_v_a, turns_70_inner) </span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">&lt;=</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF;"> 0</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">) </span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">|</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;"> (jnp.vdot(velocity_2, turns_70_inner) </span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">&lt;=</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF;"> 0</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">), </span><span style="--shiki-light:#c13617;--shiki-dark:#FFAB70;">dtype</span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">=</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">jnp.bool_)</span></span></code></pre></div><details class="kernel-full-source"><summary>Complete generated JAX module</summary><a href="/ReactiveKernelMethods.jl/dev/files/generated/samplers/jax/nuts.py" download="nuts.py">Download nuts.py</a><pre tabindex="0" aria-label="nuts.py"><code># Generated by ReactiveKernelMethods. Do not edit.
from __future__ import annotations
from types import SimpleNamespace
from collections import namedtuple

BINDINGS = (&quot;choose_doubling&quot;, &quot;choose_leaf&quot;, &quot;doubling&quot;, &quot;eval&quot;, &quot;momentum_and_tree&quot;,)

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

    INPUTS = (&quot;key&quot;, &quot;position&quot;, &quot;inverse_mass&quot;, &quot;control&quot;, &quot;step_size&quot;, &quot;max_depth&quot;, &quot;divergence_threshold&quot;, &quot;pending_first&quot;, &quot;pending_sum&quot;, &quot;logdensity&quot;, &quot;gradient&quot;,)
    OUTPUTS = (&quot;position&quot;, &quot;logdensity&quot;, &quot;gradient&quot;, &quot;energy&quot;, &quot;momentum0&quot;, &quot;n_states&quot;, &quot;depth&quot;, &quot;num_doublings&quot;, &quot;diverged&quot;, &quot;turning&quot;, &quot;acceptance_rate&quot;, &quot;left_position&quot;, &quot;left_momentum&quot;, &quot;left_logdensity&quot;, &quot;left_gradient&quot;, &quot;right_position&quot;, &quot;right_momentum&quot;, &quot;right_logdensity&quot;, &quot;right_gradient&quot;,)

    def transition(
        key, position, inverse_mass, control, step_size, max_depth, divergence_threshold,
        pending_first, pending_sum, logdensity, gradient,
    ):
        if not isinstance(max_depth, jax.core.Tracer) and not 1 &lt;= int(max_depth) &lt;= 62:
            raise ValueError(&quot;max_depth must be in 1:62&quot;)
        (momentum0, tree_key) = _outputs(callbacks.momentum_and_tree(key, position, inverse_mass), 2)
        momentum = momentum0
        momentum0 = momentum
        inverse_mass_array = jnp.asarray(inverse_mass)
        momentum_array = jnp.asarray(momentum)
        velocity = inverse_mass_array * momentum_array
        energy = jnp.asarray(jnp.vdot(momentum_array, velocity) / 2 - logdensity, dtype=jnp.float64)
        energy0 = energy
        (left_position, left_momentum, left_logdensity, left_gradient) = (position, momentum, logdensity, gradient)
        (right_position, right_momentum, right_logdensity, right_gradient) = (left_position, left_momentum, left_logdensity, left_gradient)
        (proposal_position, proposal_logdensity, proposal_gradient, proposal_energy) = (position, logdensity, gradient, energy)
        (candidate_position, candidate_logdensity, candidate_gradient, candidate_energy) = (proposal_position, proposal_logdensity, proposal_gradient, proposal_energy)
        total = momentum0
        half_sum = momentum0
        weight = jnp.asarray(jnp.zeros_like(step_size), dtype=jnp.float64)
        sum_log_accept = jnp.asarray(-jnp.inf, dtype=jnp.float64)
        half_weight = jnp.asarray(jnp.zeros_like(step_size), dtype=jnp.float64)
        half_accept = jnp.asarray(jnp.zeros_like(step_size), dtype=jnp.float64)
        n_states = _scalar_like(0, None)
        num_doublings = _scalar_like(0, None)
        diverged = _scalar_like(False, None)
        turning = _scalar_like(False, None)
        def test_expanding(carry):
            (
                num_doublings, diverged, turning, left_position, left_momentum,
                left_logdensity, left_gradient, right_position, right_momentum,
                right_logdensity, right_gradient, proposal_position, proposal_logdensity,
                proposal_gradient, proposal_energy, candidate_position, candidate_logdensity,
                candidate_gradient, candidate_energy, total, half_sum, pending_first,
                pending_sum, weight, sum_log_accept, half_weight, half_accept, n_states,
            ) = carry
            expanding = jnp.asarray((num_doublings &lt; max_depth) &amp; jnp.logical_not(diverged) &amp; jnp.logical_not(turning), dtype=jnp.bool_)
            return (
                expanding, num_doublings, diverged, turning, left_position, left_momentum,
                left_logdensity, left_gradient, right_position, right_momentum,
                right_logdensity, right_gradient, proposal_position, proposal_logdensity,
                proposal_gradient, proposal_energy, candidate_position, candidate_logdensity,
                candidate_gradient, candidate_energy, total, half_sum, pending_first,
                pending_sum, weight, sum_log_accept, half_weight, half_accept, n_states,
            )
        def advance_expanding(carry_2):
            (
                expanding, num_doublings, diverged, turning, left_position, left_momentum,
                left_logdensity, left_gradient, right_position, right_momentum,
                right_logdensity, right_gradient, proposal_position, proposal_logdensity,
                proposal_gradient, proposal_energy, candidate_position, candidate_logdensity,
                candidate_gradient, candidate_energy, total, half_sum, pending_first,
                pending_sum, weight, sum_log_accept, half_weight, half_accept, n_states,
            ) = carry_2
            half_size = _kernel_half_size(num_doublings)
            (forward, subtree_key, choice_key) = _outputs(callbacks.doubling(tree_key, num_doublings), 3)
            signed_step = jnp.asarray(jnp.where(forward, step_size, -step_size), dtype=jnp.float64)
            def when_forward():
                (position_2, momentum_2, logdensity_2, gradient_2) = (right_position, right_momentum, right_logdensity, right_gradient)
                return (position_2, logdensity_2, gradient_2, momentum_2)
            def unless_forward():
                (position_3, momentum_3, logdensity_3, gradient_3) = (left_position, left_momentum, left_logdensity, left_gradient)
                return (position_3, logdensity_3, gradient_3, momentum_3)
            (position_4, logdensity_4, gradient_4, momentum_4) = jax.lax.cond(_boolean(forward), when_forward, unless_forward)
            count = jnp.asarray(jnp.maximum(half_size - 1 + 1, 0), dtype=jnp.int64)
            index = _scalar_like(0, None)
            more = jnp.asarray(index &lt; count, dtype=jnp.bool_)
            def test_more(carry_3):
                (
                    more, position, logdensity, gradient, momentum, diverged, turning,
                    candidate_position, candidate_logdensity, candidate_gradient,
                    candidate_energy, half_sum, pending_first, pending_sum, half_weight,
                    half_accept, n_states, index,
                ) = carry_3
                return (
                    more, position, logdensity, gradient, momentum, diverged, turning,
                    candidate_position, candidate_logdensity, candidate_gradient,
                    candidate_energy, half_sum, pending_first, pending_sum, half_weight,
                    half_accept, n_states, index,
                )
            def advance_more(carry_4):
                (
                    more, position, logdensity, gradient, momentum, diverged, turning,
                    candidate_position, candidate_logdensity, candidate_gradient,
                    candidate_energy, half_sum, pending_first, pending_sum, half_weight,
                    half_accept, n_states, index,
                ) = carry_4
                index = jnp.asarray(index + 1, dtype=jnp.int64)
                more = jnp.asarray(index &lt; count, dtype=jnp.bool_)
                leaf = jnp.asarray(index - 1, dtype=jnp.int64)
                momentum_array_2 = jnp.asarray(momentum)
                gradient_array = jnp.asarray(gradient)
                momentum = momentum_array_2 + signed_step / 2 * gradient_array
                drift_velocity = inverse_mass_array * momentum
                position_array = jnp.asarray(position)
                position = position_array + signed_step * drift_velocity
                joint8 = callbacks.eval(position, control)
                gradient = _kernel_gradient(_record_input(joint8, ((0, None), (1, None))))
                gradient_array_2 = jnp.asarray(gradient)
                momentum = momentum + signed_step / 2 * gradient_array_2
                n_states = jnp.asarray(n_states + 1, dtype=jnp.int64)
                velocity_2 = inverse_mass_array * momentum
                logdensity = _kernel_logdensity(_record_input(joint8, ((0, None), (1, None))))
                energy_2 = jnp.asarray(jnp.vdot(momentum, velocity_2) / 2 - logdensity, dtype=jnp.float64)
                energy_error = jnp.asarray(energy0 - energy_2, dtype=jnp.float64)
                energy_error = jnp.asarray(jnp.where(jnp.isnan(energy_error), -jnp.inf, energy_error), dtype=jnp.float64)
                log_accept = jnp.asarray(jnp.minimum(energy_error, jnp.zeros_like(energy_error)), dtype=jnp.float64)
                diverged = jnp.asarray(energy_error &lt; -divergence_threshold, dtype=jnp.bool_)
                condition1 = jnp.asarray(leaf == 0, dtype=jnp.bool_)
                def when_condition1():
                    (
                        candidate_position_2, candidate_logdensity_2, candidate_gradient_2,
                        candidate_energy_2,
                    ) = (position, logdensity, gradient, energy_2)
                    half_weight_2 = energy_error
                    half_accept_2 = log_accept
                    half_sum_2 = momentum
                    return (
                        candidate_position_2, candidate_logdensity_2, candidate_gradient_2,
                        candidate_energy_2, half_sum_2, half_weight_2, half_accept_2,
                    )
                def unless_condition1():
                    probability = jnp.asarray(jnp.ones_like(jnp.ones_like(half_weight) + jnp.exp(half_weight - energy_error)) / (jnp.ones_like(half_weight) + jnp.exp(half_weight - energy_error)), dtype=jnp.float64)
                    take = callbacks.choose_leaf(subtree_key, leaf, probability)
                    def when_take():
                        (
                            candidate_position_3, candidate_logdensity_3,
                            candidate_gradient_3, candidate_energy_3,
                        ) = (position, logdensity, gradient, energy_2)
                        return (
                            candidate_position_3, candidate_logdensity_3,
                            candidate_gradient_3, candidate_energy_3,
                        )
                    def unless_take():
                        return (
                            candidate_position, candidate_logdensity, candidate_gradient,
                            candidate_energy,
                        )
                    (
                        candidate_position_4, candidate_logdensity_4, candidate_gradient_4,
                        candidate_energy_4,
                    ) = jax.lax.cond(_boolean(take), when_take, unless_take)
                    half_weight_3 = _kernel_half_weight(half_weight, energy_error)
                    half_accept_3 = _kernel_half_weight(half_accept, log_accept)
                    half_sum_array = jnp.asarray(half_sum)
                    half_sum_3 = half_sum_array + momentum
                    return (
                        candidate_position_4, candidate_logdensity_4, candidate_gradient_4,
                        candidate_energy_4, half_sum_3, half_weight_3, half_accept_3,
                    )
                (
                    candidate_position, candidate_logdensity, candidate_gradient,
                    candidate_energy, half_sum, half_weight, half_accept,
                ) = jax.lax.cond(_boolean(condition1), when_condition1, unless_condition1)
                (tree_first, tree_sum) = (momentum, half_sum)
                height = _scalar_like(0, None)
                def test_condition2(carry_5):
                    (turning, tree_first, tree_sum, height) = carry_5
                    condition2 = _kernel__condition2(leaf, height, turning)
                    return (condition2, turning, tree_first, tree_sum, height)
                def advance_condition2(carry_6):
                    (condition2, turning, tree_first, tree_sum, height) = carry_6
                    waiting_first = _kernel_load_axis_1(pending_first, height)
                    waiting_sum = _kernel_load_axis_1(pending_sum, height)
                    half_sum_array_2 = jnp.asarray(half_sum)
                    waiting_sum_array = jnp.asarray(waiting_sum)
                    waiting_first_array = jnp.asarray(waiting_first)
                    rho = half_sum_array_2 - waiting_sum_array + waiting_first_array
                    turns_70_inner = rho - (waiting_first_array + momentum) / 2
                    turns_70_v_a = inverse_mass_array * waiting_first_array
                    turns_70_result = jnp.asarray((jnp.vdot(turns_70_v_a, turns_70_inner) &lt;= 0) | (jnp.vdot(velocity_2, turns_70_inner) &lt;= 0), dtype=jnp.bool_)
                    turning = turns_70_result
                    (tree_first, tree_sum) = (waiting_first, waiting_sum)
                    height = jnp.asarray(height + 1, dtype=jnp.int64)
                    return test_condition2((turning, tree_first, tree_sum, height))
                (condition2, turning, tree_first, tree_sum, height) = jax.lax.while_loop(lambda state: _boolean(state[0]), advance_condition2, test_condition2((turning, tree_first, tree_sum, height)))
                pending_first = _kernel_store_axis_1(pending_first, height, tree_first)
                pending_sum = _kernel_store_axis_1(pending_sum, height, tree_sum)
                condition3 = jnp.asarray(diverged | turning, dtype=jnp.bool_)
                def when_condition3():
                    more_2 = _scalar_like(False, more)
                    return (more_2,)
                def unless_condition3():
                    return (more,)
                (more,) = jax.lax.cond(_boolean(condition3), when_condition3, unless_condition3)
                return test_more((
                    more, position, logdensity, gradient, momentum, diverged, turning,
                    candidate_position, candidate_logdensity, candidate_gradient,
                    candidate_energy, half_sum, pending_first, pending_sum, half_weight,
                    half_accept, n_states, index,
                ))
            (
                more, position_4, logdensity_4, gradient_4, momentum_4, diverged, turning,
                candidate_position, candidate_logdensity, candidate_gradient,
                candidate_energy, half_sum, pending_first, pending_sum, half_weight,
                half_accept, n_states, index,
            ) = jax.lax.while_loop(lambda state: _boolean(state[0]), advance_more, test_more((
                more, position_4, logdensity_4, gradient_4, momentum_4, diverged, turning,
                candidate_position, candidate_logdensity, candidate_gradient,
                candidate_energy, half_sum, pending_first, pending_sum, half_weight,
                half_accept, n_states, index,
            )))
            sum_log_accept = _kernel_half_weight(sum_log_accept, half_accept)
            condition4 = jnp.asarray(jnp.logical_not(diverged) &amp; jnp.logical_not(turning), dtype=jnp.bool_)
            def when_condition4():
                log_switch = jnp.asarray(jnp.minimum(half_weight - weight, jnp.zeros_like(weight)), dtype=jnp.float64)
                probability = jnp.asarray(jnp.exp(log_switch), dtype=jnp.float64)
                take = callbacks.choose_doubling(choice_key, probability)
                def when_take_2():
                    (
                        proposal_position_2, proposal_logdensity_2, proposal_gradient_2,
                        proposal_energy_2,
                    ) = (
                        candidate_position, candidate_logdensity, candidate_gradient,
                        candidate_energy,
                    )
                    return (
                        proposal_position_2, proposal_logdensity_2, proposal_gradient_2,
                        proposal_energy_2,
                    )
                def unless_take_2():
                    return (
                        proposal_position, proposal_logdensity, proposal_gradient,
                        proposal_energy,
                    )
                (
                    proposal_position_3, proposal_logdensity_3, proposal_gradient_3,
                    proposal_energy_3,
                ) = jax.lax.cond(_boolean(take), when_take_2, unless_take_2)
                weight_2 = _kernel_half_weight(weight, half_weight)
                return (
                    proposal_position_3, proposal_logdensity_3, proposal_gradient_3,
                    proposal_energy_3, weight_2,
                )
            def unless_condition4():
                return (
                    proposal_position, proposal_logdensity, proposal_gradient,
                    proposal_energy, weight,
                )
            (
                proposal_position, proposal_logdensity, proposal_gradient, proposal_energy,
                weight,
            ) = jax.lax.cond(_boolean(condition4), when_condition4, unless_condition4)
            total_array = jnp.asarray(total)
            half_sum_array_3 = jnp.asarray(half_sum)
            total = total_array + half_sum_array_3
            def when_forward_2():
                left_momentum_array = jnp.asarray(left_momentum)
                momentum_4_array = jnp.asarray(momentum_4)
                turns_76_inner = total - (left_momentum_array + momentum_4_array) / 2
                turns_76_v_a = inverse_mass_array * left_momentum_array
                velocity_3 = inverse_mass_array * momentum_4_array
                turns_76_result = jnp.asarray((jnp.vdot(turns_76_v_a, turns_76_inner) &lt;= 0) | (jnp.vdot(velocity_3, turns_76_inner) &lt;= 0), dtype=jnp.bool_)
                far_turn = turns_76_result
                (right_position_2, right_momentum_2, right_logdensity_2, right_gradient_2) = (position_4, momentum_4, logdensity_4, gradient_4)
                return (
                    left_position, left_momentum, left_logdensity, left_gradient,
                    right_position_2, right_momentum_2, right_logdensity_2, right_gradient_2,
                    far_turn,
                )
            def unless_forward_2():
                right_momentum_array = jnp.asarray(right_momentum)
                momentum_4_array_2 = jnp.asarray(momentum_4)
                turns_80_inner = total - (right_momentum_array + momentum_4_array_2) / 2
                turns_80_v_a = inverse_mass_array * right_momentum_array
                velocity_4 = inverse_mass_array * momentum_4_array_2
                turns_80_result = jnp.asarray((jnp.vdot(turns_80_v_a, turns_80_inner) &lt;= 0) | (jnp.vdot(velocity_4, turns_80_inner) &lt;= 0), dtype=jnp.bool_)
                far_turn = turns_80_result
                (left_position_2, left_momentum_2, left_logdensity_2, left_gradient_2) = (position_4, momentum_4, logdensity_4, gradient_4)
                return (
                    left_position_2, left_momentum_2, left_logdensity_2, left_gradient_2,
                    right_position, right_momentum, right_logdensity, right_gradient,
                    far_turn,
                )
            (
                left_position, left_momentum, left_logdensity, left_gradient, right_position,
                right_momentum, right_logdensity, right_gradient, far_turn,
            ) = jax.lax.cond(_boolean(forward), when_forward_2, unless_forward_2)
            turning = jnp.asarray(turning | far_turn, dtype=jnp.bool_)
            num_doublings = jnp.asarray(num_doublings + 1, dtype=jnp.int64)
            return test_expanding((
                num_doublings, diverged, turning, left_position, left_momentum,
                left_logdensity, left_gradient, right_position, right_momentum,
                right_logdensity, right_gradient, proposal_position, proposal_logdensity,
                proposal_gradient, proposal_energy, candidate_position, candidate_logdensity,
                candidate_gradient, candidate_energy, total, half_sum, pending_first,
                pending_sum, weight, sum_log_accept, half_weight, half_accept, n_states,
            ))
        (
            expanding, num_doublings, diverged, turning, left_position, left_momentum,
            left_logdensity, left_gradient, right_position, right_momentum, right_logdensity,
            right_gradient, proposal_position, proposal_logdensity, proposal_gradient,
            proposal_energy, candidate_position, candidate_logdensity, candidate_gradient,
            candidate_energy, total, half_sum, pending_first, pending_sum, weight,
            sum_log_accept, half_weight, half_accept, n_states,
        ) = jax.lax.while_loop(lambda state: _boolean(state[0]), advance_expanding, test_expanding((
            num_doublings, diverged, turning, left_position, left_momentum, left_logdensity,
            left_gradient, right_position, right_momentum, right_logdensity, right_gradient,
            proposal_position, proposal_logdensity, proposal_gradient, proposal_energy,
            candidate_position, candidate_logdensity, candidate_gradient, candidate_energy,
            total, half_sum, pending_first, pending_sum, weight, sum_log_accept, half_weight,
            half_accept, n_states,
        )))
        (position, logdensity, gradient, energy) = (proposal_position, proposal_logdensity, proposal_gradient, proposal_energy)
        depth = num_doublings
        acceptance_rate = jnp.asarray(jnp.exp(sum_log_accept) / n_states, dtype=jnp.float64)
        return (
            position, logdensity, gradient, energy, momentum0, n_states, depth, num_doublings,
            diverged, turning, acceptance_rate, left_position, left_momentum, left_logdensity,
            left_gradient, right_position, right_momentum, right_logdensity, right_gradient,
        )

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
    from rkm_nuts_random import momentum_and_tree as default_momentum_and_tree
    callbacks.momentum_and_tree = bindings.get(&quot;momentum_and_tree&quot;, default_momentum_and_tree)

    def _build_kernel_half_size():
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


        def kernel(num_doublings: ArrayLike) -&gt; jax.Array:
            &quot;&quot;&quot;Compute \`half_size\` from the inputs.&quot;&quot;&quot;
            _rk_check(jnp.all(((num_doublings &gt;= 0) | ((2 == 1) | (2 == -1)))), &quot;DomainError: cannot raise an integer to a negative power&quot;)
            half_size = jnp.power(2, jnp.where(num_doublings &lt; 0, num_doublings % 2, num_doublings))
            return jnp.asarray(half_size, dtype=jnp.int64)

        return kernel

    _kernel_half_size = _build_kernel_half_size()

    from rkm_nuts_random import doubling as default_doubling
    callbacks.doubling = bindings.get(&quot;doubling&quot;, default_doubling)

    from rkm_nuts import value_gradient as default_eval
    callbacks.eval = bindings.get(&quot;eval&quot;, default_eval)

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

    from rkm_nuts_random import choose_leaf as default_choose_leaf
    callbacks.choose_leaf = bindings.get(&quot;choose_leaf&quot;, default_choose_leaf)

    def _build_kernel_half_weight():
        &quot;&quot;&quot;Generated by ReactiveKernels.jax_source; do not edit.&quot;&quot;&quot;
        from typing import Any

        import jax
        import jax.numpy as jnp
        import jax.scipy.linalg
        import jax.scipy.special as jsp
        from jax.typing import ArrayLike

        jax.config.update(&quot;jax_enable_x64&quot;, True)


        def _rk_logaddexp(x, y):
            # log(exp(x) + exp(y)), as ReactiveKernels&#39; tie-exact logaddexp.
            tie = jnp.isinf(x) &amp; (x == y)
            first = x &gt;= y
            high = jnp.where(tie, 0.0, jnp.where(first, x, y))
            low = jnp.where(tie, 0.0, jnp.where(first, y, x))
            return jnp.where(tie, x, high + jnp.log1p(jnp.exp(low - high)))


        def kernel(a: ArrayLike, b: ArrayLike) -&gt; jax.Array:
            &quot;&quot;&quot;Compute \`total\` from the inputs.&quot;&quot;&quot;
            total = _rk_logaddexp(a, b)
            return jnp.asarray(total, dtype=jnp.float64)

        return kernel

    _kernel_half_weight = _build_kernel_half_weight()

    def _build_kernel__condition2():
        &quot;&quot;&quot;Generated by ReactiveKernels.jax_source; do not edit.&quot;&quot;&quot;
        from typing import Any

        import jax
        import jax.numpy as jnp
        import jax.scipy.linalg
        import jax.scipy.special as jsp
        from jax.typing import ArrayLike

        jax.config.update(&quot;jax_enable_x64&quot;, True)


        def _rk_shift(x, n, kind, dtype):
            # Julia&#39;s \`x &lt;&lt; n\`, \`x &gt;&gt; n\` or \`x &gt;&gt;&gt; n\` (\`kind\`) of integers, \`x\` of
            # dtype \`dtype\`, elementwise. Every count is clipped below the width
            # before it is shifted by, so no shift is out of range.
            x = jnp.asarray(x, dtype=dtype)
            n = jnp.asarray(n)
            bits = jnp.iinfo(x.dtype).bits
            if jnp.issubdtype(n.dtype, jnp.signedinteger):
                negative = n &lt; 0
                # |n|, less one where n is negative: \`~n\` is \`-n - 1\`, which never overflows.
                m = jnp.where(negative, ~n, n)
                out = jnp.where(negative, m &gt;= bits - 1, m &gt;= bits)
                k = jnp.minimum(m, bits) + negative
            else:
                negative = jnp.zeros(jnp.shape(n), dtype=bool)
                out = n &gt;= bits
                k = jnp.minimum(n, bits)
            k = jnp.where(out, 0, k).astype(x.dtype)
            left = ~negative if kind == &quot;&lt;&lt;&quot; else negative
            shifted_left = jnp.where(out, 0, jnp.left_shift(x, k))
            if kind != &quot;&gt;&gt;&gt;&quot; and jnp.issubdtype(x.dtype, jnp.signedinteger):
                shifted_right = jnp.right_shift(x, jnp.where(out, bits - 1, k))
            else:
                # Unsigned bits shift in zeros.
                u = jnp.dtype(&quot;uint%d&quot; % bits)
                shifted_right = jnp.where(out, 0, jnp.right_shift(x.astype(u), k.astype(u)).astype(x.dtype))
            return jnp.where(left, shifted_left, shifted_right)


        def kernel(leaf: ArrayLike, height: ArrayLike, turning: ArrayLike) -&gt; jax.Array:
            &quot;&quot;&quot;Compute \`result_1\` from the inputs.&quot;&quot;&quot;
            result_1 = (jnp.mod(_rk_shift(leaf, height, &quot;&gt;&gt;&quot;, jnp.int64), 2) != 0) &amp; jnp.logical_not(turning)
            return jnp.asarray(result_1, dtype=jnp.bool_)

        return kernel

    _kernel__condition2 = _build_kernel__condition2()

    def _kernel_load_axis_1(array, index):
        from jax.experimental import checkify
        index = jnp.asarray(index)
        if index.shape or not jnp.issubdtype(index.dtype, jnp.integer):
            raise TypeError(&#39;slice index must be a scalar integer&#39;)
        if jnp.iinfo(index.dtype).bits &lt; 32:
            index = index.astype(jnp.int32)
        axis = 0
        if axis &lt; 0 or axis &gt;= array.ndim:
            raise ValueError(&#39;indexed dimension exceeds the array rank&#39;)
        n = array.shape[axis]
        valid = (index &gt;= 0) &amp; (index &lt; n + 0)
        if isinstance(valid, jax.core.Tracer):
            checkify.debug_check(valid, &#39;slice index out of bounds&#39;)
        elif not bool(valid):
            raise IndexError(&#39;slice index out of bounds&#39;)
        shape = array.shape[:axis] + array.shape[axis + 1:]
        selection = (slice(None),) * axis + (index - 0,)
        return array[selection] if n else jnp.zeros(shape, dtype=array.dtype)
    def _kernel_store_axis_1(array, index, rhs):
        from jax.experimental import checkify
        index = jnp.asarray(index)
        if index.shape or not jnp.issubdtype(index.dtype, jnp.integer):
            raise TypeError(&#39;slice index must be a scalar integer&#39;)
        if jnp.iinfo(index.dtype).bits &lt; 32:
            index = index.astype(jnp.int32)
        axis = 0
        if axis &lt; 0 or axis &gt;= array.ndim:
            raise ValueError(&#39;indexed dimension exceeds the array rank&#39;)
        n = array.shape[axis]
        valid = (index &gt;= 0) &amp; (index &lt; n + 0)
        if isinstance(valid, jax.core.Tracer):
            checkify.debug_check(valid, &#39;slice index out of bounds&#39;)
        elif not bool(valid):
            raise IndexError(&#39;slice index out of bounds&#39;)
        shape = array.shape[:axis] + array.shape[axis + 1:]
        selection = (slice(None),) * axis + (index - 0,)
        if jnp.shape(rhs) != shape:
            raise ValueError(&#39;replacement slice shape&#39;)
        return array.at[selection].set(rhs) if n else array
    from rkm_nuts_random import choose_doubling as default_choose_doubling
    callbacks.choose_doubling = bindings.get(&quot;choose_doubling&quot;, default_choose_doubling)


    return SimpleNamespace(transition=transition, INPUTS=INPUTS, OUTPUTS=OUTPUTS)

_default = bind()
transition = _default.transition
INPUTS = _default.INPUTS
OUTPUTS = _default.OUTPUTS

from operator import index as _rk_index
import jax.numpy as jnp
TARGET_BINDING = &quot;eval&quot;
POSITION_DTYPE = jnp.float64
METRIC_NDIM = 1

def pack_inputs(key, position, logdensity, gradient, step_size, inverse_mass, control,
                max_depth, divergence_threshold):
    # The integer itself: a comparison of a \`jnp\` array is traced in a function that JAX traces, though its value is known.
    max_depth = _rk_index(max_depth)
    if not 1 &lt;= max_depth &lt;= 62:
        raise ValueError(&quot;max_depth must be in 1:62&quot;)
    if position.ndim != 1 or position.size == 0 or position.dtype != POSITION_DTYPE:
        raise ValueError(&quot;position must be a nonempty vector of the emitted precision&quot;)
    if gradient.shape != position.shape or gradient.dtype != position.dtype:
        raise ValueError(&quot;gradient must match position&quot;)
    d = position.shape[0]
    shape = (d,) if METRIC_NDIM == 1 else (d, d)
    if inverse_mass.shape != shape:
        raise ValueError(&quot;inverse mass shape differs from the emitted metric&quot;)
    zero = jnp.zeros((), dtype=position.dtype)
    counter = jnp.asarray(0)
    flag = jnp.asarray(False)
    step_size = jnp.asarray(step_size, dtype=position.dtype)
    inverse_mass = jnp.asarray(inverse_mass, dtype=position.dtype)
    logdensity = jnp.asarray(logdensity, dtype=position.dtype)
    divergence_threshold = jnp.asarray(divergence_threshold, dtype=position.dtype)
    if isinstance(key, tuple):
        momentum, directions, leaf_draws, doubling_draws = key
        if (momentum.shape != (d,) or directions.ndim != 1 or leaf_draws.ndim != 1
                or doubling_draws.ndim != 1 or directions.size &lt; max_depth
                or leaf_draws.size &lt; (1 &lt;&lt; max_depth) - 1 or doubling_draws.size &lt; max_depth):
            raise ValueError(&quot;injected momentum or draw tape has the wrong shape&quot;)
        leaf_key = (key[2], jnp.ones_like(counter))
        doubling_key = zero
    else:
        leaf_key = doubling_key = key
    return (
        key,  # key
        position,  # position
        inverse_mass,  # inverse_mass
        control,  # control
        step_size,  # step_size
        max_depth,  # max_depth
        divergence_threshold,  # divergence_threshold
        jnp.zeros((max_depth, d,), dtype=position.dtype),  # pending_first
        jnp.zeros((max_depth, d,), dtype=position.dtype),  # pending_sum
        logdensity,  # logdensity
        gradient,  # gradient
    )
</code></pre></details></div></div><p>The generated programs are those of the example below, which uses the BlackJAX rule and omits the leaf tape. They join the waiting subtrees in the loop of <code>join_pending!</code>. The Julia driver keeps the rows of <code>pending</code> in its prepared workspace. Both evaluate the joint target once per visited leaf when the starting density and gradient are supplied.</p><p>A transition returns the mean acceptance probability of its states as <code>acceptance_rate</code>. With <code>rule=:dynamichmc</code> and <code>rule=:stan</code> it is at most 1, as in DynamicHMC. With <code>rule=:blackjax</code> it is BlackJAX&#39;s quotient, which can exceed 1 by a few units in the last place.</p><h2 id="One-stochastic-transition" tabindex="-1">One stochastic transition <a class="header-anchor" href="#One-stochastic-transition" aria-label="Permalink to “One stochastic transition”">​</a></h2><p>Start at the origin of an eight-dimensional standard Gaussian. Use an identity diagonal inverse mass, step size <code>0.25</code>, maximum depth <code>10</code>, cached log density <code>0</code>, and cached zero gradient. Both runs use BlackJAX stopping. The native Julia draw uses <code>UInt64(731)</code> and JAX uses <code>jax.random.key(731)</code>. The backend generators produce different momenta and tree choices.</p><table tabindex="0"><thead><tr><th>Returned quantity</th><th>Julia</th><th>JAX</th></tr></thead><tbody><tr><td>Visited leaves</td><td><code>11</code></td><td><code>15</code></td></tr><tr><td>Attempted doublings</td><td><code>4</code></td><td><code>4</code></td></tr><tr><td>First two coordinates</td><td><code>[-0.9734987803, 0.3257740576]</code></td><td><code>[-0.08894943989, 0.2469893293]</code></td></tr><tr><td>Selected log density</td><td><code>-3.427039352</code></td><td><code>-0.2342080946</code></td></tr><tr><td>Mean acceptance statistic</td><td><code>0.9419440565</code></td><td><code>0.9879004573</code></td></tr><tr><td>Stop reason</td><td><code>U-turn</code></td><td><code>U-turn</code></td></tr></tbody></table><p>The Julia example counts its target calls.</p><table tabindex="0"><thead><tr><th>Returned quantity</th><th>Julia</th></tr></thead><tbody><tr><td>Visited leaves</td><td><code>11</code></td></tr><tr><td>Target calls</td><td><code>11</code></td></tr></tbody></table><p>To replay identical random choices across backends, construct the method with <code>nuts_randomness(:injected)</code> and supply the same momentum, directions and choice uniforms to each.</p><h2 id="Draws-from-a-chain&#39;s-stream" tabindex="-1">Draws from a chain&#39;s stream <a class="header-anchor" href="#Draws-from-a-chain&#39;s-stream" aria-label="Permalink to “Draws from a chain&#39;s stream”">​</a></h2><p>With <code>randomness=nuts_randomness(:stream)</code> the method draws its random numbers itself, with the draws of <a href="./../draws">Random draws</a>. Its caller gives the key of the chain, which is one integer, and the number of the transition:</p><div class="language-julia" dir="ltr"><button title="Copy code" data-copied="Copied" class="copy"></button><span class="lang">julia</span><pre class="shiki shiki-themes github-light github-dark" style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;--shiki-light-bg:#fff;--shiki-dark-bg:#24292e;" tabindex="0" dir="ltr"><code><span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">method </span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">=</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF;"> reactive_nuts_method</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">(; value_and_gradient, randomness</span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">=</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF;">nuts_randomness</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">(</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF;">:stream</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">))</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">state </span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">=</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF;"> reactive_nuts_state</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">(method; chain_key</span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">=</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF;">17</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">, position, control, step_size, inverse_mass)</span></span>
<span class="line"><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF;">run!</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">(state, method)   </span><span style="--shiki-light:#62687b;--shiki-dark:#818e99;"># transition 1</span></span>
<span class="line"><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF;">run!</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">(state, method)   </span><span style="--shiki-light:#62687b;--shiki-dark:#818e99;"># transition 2: the state counts</span></span></code></pre></div><p>One integer belongs to one chain. The chain&#39;s transitions count from 1, and its step-size search has the number 0. A number below 1 is refused, by compiled code too: under 0 a transition would repeat the momentum of the search. A chain is therefore the same whether it is made transition by transition, in one segment or in several, or one leapfrog step at a time:</p><table tabindex="0"><thead><tr><th style="text-align:left;">Method</th><th style="text-align:left;">It takes, in place of supplied numbers</th><th style="text-align:left;">It returns, to continue from</th></tr></thead><tbody><tr><td style="text-align:left;">one transition, <code>reactive_nuts_method</code></td><td style="text-align:left;"><code>chain_key</code>, <code>transition</code></td><td style="text-align:left;"><code>transition</code>, one higher</td></tr><tr><td style="text-align:left;">a segment, <code>nuts_segment_method</code></td><td style="text-align:left;"><code>chain_key</code>, <code>first_transition</code></td><td style="text-align:left;"><code>first_transition</code>, higher by <code>n_transitions</code></td></tr><tr><td style="text-align:left;">one leapfrog step, <code>nuts_advance_kernel</code></td><td style="text-align:left;"><code>chain_key</code>, <code>transition</code></td><td style="text-align:left;"><code>transition</code>, one higher when the tree is done</td></tr><tr><td style="text-align:left;">the step-size search, <code>nuts_step_size_search_method</code></td><td style="text-align:left;"><code>chain_key</code></td><td style="text-align:left;">the step size; it draws the same momentum for the same key</td></tr></tbody></table><p>What else draws under the same integer repeats the chain&#39;s keys, and no check can see it:</p><ul><li><p>Give every chain of a batch its own integer. Neighbours such as 17 and 18 will do.</p></li><li><p>A warm-up with <code>warmuphmc_randomness(:stream)</code> counts its transitions from 1 too. One whose step size nothing adapts, with a <code>stepsize_adaptation_limit</code> of 0 or 1, searches again after each restart, and each such search takes a number among those of the transitions. A segment that goes on from <code>warmuphmc_method</code> under the same integer starts behind them all, at <code>first_transition = read!(state, :transitions) + read!(state, :restarts) + 1</code>. At a limit of 2 or more this leaves one number unused for each restart, which costs nothing.</p></li><li><p><code>random_stream(17, t, 0)</code>, the stream of transition <code>t</code> of an HMC chain, has the key of transition <code>t</code> of the NUTS chain 17. Give the HMC chain another integer.</p></li></ul><p>A draw is named by the transition, by its purpose and by its place, so a draw that is not needed moves no other:</p><table tabindex="0"><thead><tr><th style="text-align:left;">Purpose</th><th style="text-align:left;">Draw</th><th style="text-align:left;">Place, counted from 0</th></tr></thead><tbody><tr><td style="text-align:left;">0</td><td style="text-align:left;">the standard normal numbers of the momentum</td><td style="text-align:left;">the coordinate</td></tr><tr><td style="text-align:left;">1</td><td style="text-align:left;">the direction of a doubling</td><td style="text-align:left;">the doubling</td></tr><tr><td style="text-align:left;">2</td><td style="text-align:left;">whether a new state becomes the proposal of its half, a stream for each doubling</td><td style="text-align:left;">the state&#39;s number in the half</td></tr><tr><td style="text-align:left;">3</td><td style="text-align:left;">whether the proposal of the half becomes that of the trajectory, a stream for each doubling</td><td style="text-align:left;">always 0</td></tr></tbody></table><p>The numbers are those of the same transition in a <a href="./warmup">warm-up</a> with <code>warmuphmc_randomness(:stream)</code>, where the kernels are printed. They differ from those of the default mode. Each draw has one definition for the interpreter, compiled Julia, JAX and C++, so one key gives the same chain on each, up to the rounding of each target&#39;s arithmetic.</p><p>In Python with JAX&#39;s 64-bit mode on, <code>bind_nuts</code> gives a step that takes the two integers. Giving the first transition number as an array avoids a second compilation when a Python integer becomes an array.</p><div class="language-python" dir="ltr"><button title="Copy code" data-copied="Copied" class="copy"></button><span class="lang">python</span><pre class="shiki shiki-themes github-light github-dark" style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;--shiki-light-bg:#fff;--shiki-dark-bg:#24292e;" tabindex="0" dir="ltr"><code><span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">step </span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">=</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;"> jax.jit(bind_nuts(module, </span><span style="--shiki-light:#c13617;--shiki-dark:#FFAB70;">logdensity</span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">=</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">logdensity, </span><span style="--shiki-light:#c13617;--shiki-dark:#FFAB70;">max_depth</span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">=</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF;">10</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">))</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">draw </span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">=</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;"> step(</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF;">17</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">, jnp.asarray(</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF;">1</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">, </span><span style="--shiki-light:#c13617;--shiki-dark:#FFAB70;">dtype</span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">=</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">jnp.int64), position, value, gradient, step_size, inverse_mass)</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">draw </span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">=</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;"> step(</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF;">17</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">, draw[</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF;">&quot;transition&quot;</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">], draw[</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF;">&quot;position&quot;</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">], draw[</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF;">&quot;logdensity&quot;</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">], draw[</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF;">&quot;gradient&quot;</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">], step_size, inverse_mass)</span></span></code></pre></div><p>With 64-bit mode off, a <code>Float32</code> step takes one typed Threefry key. For a seed from 0 through <code>2**31 - 1</code>, <code>jax.random.key(seed, impl=&quot;threefry2x32&quot;)</code> starts the same chain as the integer in Julia. A key you have already split or folded starts its own chain.</p><div class="language-python" dir="ltr"><button title="Copy code" data-copied="Copied" class="copy"></button><span class="lang">python</span><pre class="shiki shiki-themes github-light github-dark" style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;--shiki-light-bg:#fff;--shiki-dark-bg:#24292e;" tabindex="0" dir="ltr"><code><span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">key </span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">=</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;"> jax.random.key(</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF;">17</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">, </span><span style="--shiki-light:#c13617;--shiki-dark:#FFAB70;">impl</span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">=</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF;">&quot;threefry2x32&quot;</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">)</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">draw </span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">=</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;"> step(key, jnp.int32(</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF;">1</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">), position, value, gradient, step_size, inverse_mass)</span></span></code></pre></div><p>For any 64-bit seed, keep both words with <code>jax.random.wrap_key_data(jnp.array([high, low], dtype=jnp.uint32), impl=&quot;threefry2x32&quot;)</code>, high word first. The step refuses a raw pair of words, a batch of keys, a key from another generator and, in this mode, an integer key.</p><p>The last transition in 32 bits is 2,147,483,646. It returns 2,147,483,647, and another step would overflow, so the program refuses it. A segment must leave room for its next number too. Check a wider integer before giving it to <code>jax.jit</code>, which can discard high bits before the step sees it.</p><h2 id="The-complete-examples" tabindex="-1">The complete examples <a class="header-anchor" href="#The-complete-examples" aria-label="Permalink to “The complete examples”">​</a></h2><p>From the package checkout, run the Julia script with <code>julia --project=. examples/samplers/nuts.jl</code>. The JAX script imports the tracked module from <code>generated/samplers/jax</code> and its support modules from <code>python</code>.</p><details class="kernel-full-source"><summary>Julia example</summary><a href="/ReactiveKernelMethods.jl/dev/files/examples/samplers/nuts.jl" download="nuts.jl">Download nuts.jl</a><pre tabindex="0" aria-label="nuts.jl"><code>using ReactiveKernelMethods, LinearAlgebra

joint(q, _) = (-dot(q, q) / 2, -q)
target = BlackBoxKernel(:eval; native=NativeBinding(joint),
    jax=JAXBinding(&quot;rkm_nuts&quot;, &quot;value_gradient&quot;))
method = reactive_nuts_method(; value_and_gradient=target, rule=:blackjax)
q = zeros(8)
prototypes = reactive_nuts_prototypes(method; position=q, logdensity=0.0,
    gradient=-q, inverse_mass=ones(8), step_size=0.25, max_depth=10,
    key=UInt64(731), control=())
inputs, outputs = nuts_inputs(method), nuts_outputs(method)
program = resolve_method(method; valid=inputs, outputs)
native = prepare_julia(program, prototypes; gradient=:eval)
destinations = map(outputs) do name
    x = prototypes[name]
    x isa AbstractArray ? similar(x) : nothing
end
calls = Ref(0)
function oracle!(gradient, q, control)
    calls[] += 1
    gradient .= .-q
    -dot(q,q)/2
end
args = Tuple(NamedTuple{inputs}(prototypes))
# The target is handed over as it is. Julia compiles the transition once for a
# workspace&#39;s types, whichever function it is handed; the image of an installed
# package holds it for this call.
result = NamedTuple{outputs}(transition!(native, destinations, oracle!; inputs=args))
@show result.position result.logdensity result.n_states result.depth result.turning result.diverged result.acceptance_rate calls[]
</code></pre></details><details class="kernel-full-source"><summary>JAX example</summary><a href="/ReactiveKernelMethods.jl/dev/files/examples/samplers/nuts.py" download="nuts.py">Download nuts.py</a><pre tabindex="0" aria-label="nuts.py"><code>import sys

# Imports may read installed Julia package trees; never add bytecode there.
sys.dont_write_bytecode = True

import emitted  # noqa: F401  (import path for the emitted modules)
import jax
import jax.numpy as jnp
import nuts

def joint(q, control):
    return -jnp.dot(q, q) / 2, -q

compiled = nuts.bind(eval=joint)
q = jnp.zeros(8, dtype=jnp.float64)
args = nuts.pack_inputs(jax.random.key(731), q, 0.0, -q, 0.25, jnp.ones_like(q), (), 10, 1000.0)
out = dict(zip(compiled.OUTPUTS, jax.jit(compiled.transition)(*args)))
for name in (&quot;position&quot;, &quot;logdensity&quot;, &quot;n_states&quot;, &quot;depth&quot;, &quot;turning&quot;, &quot;diverged&quot;, &quot;acceptance_rate&quot;):
    print(name, out[name].tolist())
</code></pre></details>`,48)]])}]]);export{i as __pageData,a as default};