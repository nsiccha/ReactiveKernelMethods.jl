import{at as e,it as t,n,yt as r}from"./chunks/framework.Dv6LW42v.js";var i=JSON.parse(`{"title":"Warm-up schedules","description":"","frontmatter":{},"headers":[],"relativePath":"samplers/warmup.md","filePath":"samplers/warmup.md","lastUpdated":0}`),a=n({name:`samplers/warmup.md`},[[`render`,function(n,i,a,o,s,c){return r(),t(`div`,null,[...i[0]||=[e(`<h1 id="Warm-up-schedules" tabindex="-1">Warm-up schedules <a class="header-anchor" href="#Warm-up-schedules" aria-label="Permalink to “Warm-up schedules”">​</a></h1><p>The rules that adapt a step size and a metric during warm-up are each written once, and a warm-up holds them by name.</p><h2 id="Adaptation-rules" tabindex="-1">Adaptation rules <a class="header-anchor" href="#Adaptation-rules" aria-label="Permalink to “Adaptation rules”">​</a></h2><p>A rule is a state with its own updates. Dual averaging moves the logarithm of the step size towards a target acceptance rate:</p><div class="language-julia" dir="ltr"><button title="Copy code" data-copied="Copied" class="copy"></button><span class="lang">julia</span><pre class="shiki shiki-themes github-light github-dark" style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;--shiki-light-bg:#fff;--shiki-dark-bg:#24292e;" tabindex="0" dir="ltr"><code><span class="line"><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF;">@kernel</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF;"> dual_averaging</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">(mu, m, hbar, log_step, log_step_bar; target,</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">        gamma</span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">=</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0;">oftype</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">(target, </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF;">0.05</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">), t0</span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">=</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF;">10</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">, kappa</span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">=</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0;">oftype</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">(target, </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF;">0.75</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">)) </span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">=</span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;"> begin</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">    step </span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">=</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF;"> exp</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">(log_step)</span></span>
<span class="line"><span style="--shiki-light:#62687b;--shiki-dark:#818e99;">    # The log state only knows the proposal. Until the first fit a holder</span></span>
<span class="line"><span style="--shiki-light:#62687b;--shiki-dark:#818e99;">    # keeps its actual step, including any halving after the restart.</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">    average </span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">=</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF;"> exp</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">(</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF;">ifelse</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">(m </span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">==</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF;"> 0</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">, log_step, log_step_bar))</span></span>
<span class="line"></span>
<span class="line"><span style="--shiki-light:#62687b;--shiki-dark:#818e99;">    # Start again from \`step_size\`: the iterates shrink to ten times it.</span></span>
<span class="line"><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0;">    restart!</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">(step_size) </span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">=</span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;"> begin</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">        (; mu, m, hbar, log_step, log_step_bar) </span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">=</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF;"> dual_averaging_restart</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">(step_size)</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">        t </span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">=</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF;"> oftype</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">(hbar, m)</span></span>
<span class="line"><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">    end</span></span>
<span class="line"></span>
<span class="line"><span style="--shiki-light:#62687b;--shiki-dark:#818e99;">    # Give the first proposal weight one.</span></span>
<span class="line"><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0;">    fit!</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">(acceptance) </span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">=</span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;"> begin</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">        (; m, hbar, log_step, log_step_bar) </span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">=</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF;"> dual_averaging_update</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">(</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">            (; mu </span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">=</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;"> mu, m </span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">=</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;"> m, hbar </span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">=</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;"> hbar, log_step </span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">=</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;"> log_step, log_step_bar </span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">=</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;"> log_step_bar),</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">            acceptance, target, gamma, t0, kappa)</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">        t </span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">=</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF;"> oftype</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">(hbar, m)</span></span>
<span class="line"><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">    end</span></span>
<span class="line"></span>
<span class="line"><span style="--shiki-light:#62687b;--shiki-dark:#818e99;">    # BlackJAX averages the step used before proposing the next step.</span></span>
<span class="line"><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0;">    fit_used!</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">(acceptance) </span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">=</span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;"> begin</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">        (; m, hbar, log_step, log_step_bar) </span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">=</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF;"> dual_averaging_update_used</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">(</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">            (; mu </span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">=</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;"> mu, m </span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">=</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;"> m, hbar </span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">=</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;"> hbar, log_step </span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">=</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;"> log_step, log_step_bar </span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">=</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;"> log_step_bar),</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">            acceptance, target, gamma, t0, kappa)</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">        t </span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">=</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF;"> oftype</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">(hbar, m)</span></span>
<span class="line"><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">    end</span></span>
<span class="line"><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">end</span></span></code></pre></div><p>Both updates start from zero completed updates (<code>m = 0</code>). The first fit sets <code>m = 1</code> and gives one log step the full weight. In <code>warmuphmc_method</code>, <code>fit!</code> averages the proposed step. In <code>fixed_dense_method</code>, <code>fit_used!</code> averages the step just used. For example, start at 0.001 and let the first acceptance equal the target. The proposal is 0.01. The two averages then give 0.01 and 0.001 respectively.</p><p>Before the first fit, keep the actual step. For a record <code>state</code>, call <code>dual_averaging_averaged_step_size(state, step_size)</code> with the current step, including any halving. The restart&#39;s <code>log_step_bar = 0</code> represents an empty history. A held rule&#39;s log fields alone cannot reproduce a change made by the caller.</p><p>This changes the meaning of <code>m</code> and <code>da_m</code> in saved RKM states. Start a fresh history when moving from the old convention. Changing just the count cannot recover a running average made with different weights. The new proposal can change the second transition and later seeded draws and restarts.</p><p>Each update calls a plain Julia function in <code>src/dual_averaging.jl</code>. The proposed-step update uses this function.</p><div class="language-julia" dir="ltr"><button title="Copy code" data-copied="Copied" class="copy"></button><span class="lang">julia</span><pre class="shiki shiki-themes github-light github-dark" style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;--shiki-light-bg:#fff;--shiki-dark-bg:#24292e;" tabindex="0" dir="ltr"><code><span class="line"><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">function</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0;"> dual_averaging_update</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">(state, acceptance_rate, target, gamma, t0, kappa)</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">    m </span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">=</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;"> state</span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">.</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">m </span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">+</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF;"> 1</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">    hbar </span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">=</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;"> state</span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">.</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">hbar </span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">+</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;"> (target </span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">-</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;"> acceptance_rate </span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">-</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;"> state</span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">.</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">hbar) </span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">/</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;"> (m </span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">+</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;"> t0)</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">    log_step </span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">=</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;"> state</span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">.</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">mu </span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">-</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF;"> sqrt</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">(</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF;">oftype</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">(hbar, m)) </span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">/</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;"> gamma </span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">*</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;"> hbar</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">    log_step_bar </span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">=</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;"> state</span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">.</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">log_step_bar </span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">+</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF;"> oftype</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">(hbar, m)</span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">^</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">(</span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">-</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">kappa) </span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">*</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;"> (log_step </span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">-</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;"> state</span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">.</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">log_step_bar)</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">    (; mu </span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">=</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;"> state</span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">.</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">mu, m </span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">=</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;"> m, hbar </span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">=</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;"> hbar, log_step </span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">=</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;"> log_step, log_step_bar </span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">=</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;"> log_step_bar)</span></span>
<span class="line"><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">end</span></span></code></pre></div><p>Welford&#39;s running covariance and Stan&#39;s window schedule are written the same way:</p><div class="language-julia" dir="ltr"><button title="Copy code" data-copied="Copied" class="copy"></button><span class="lang">julia</span><pre class="shiki shiki-themes github-light github-dark" style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;--shiki-light-bg:#fff;--shiki-dark-bg:#24292e;" tabindex="0" dir="ltr"><code><span class="line"><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF;">@kernel</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0;"> welford</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">(n, mean, m2; eye) </span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">=</span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;"> begin</span></span>
<span class="line"><span style="--shiki-light:#62687b;--shiki-dark:#818e99;">    # Stan&#39;s estimate for a metric: the sample covariance shrunk towards 0.001 I.</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">    weight </span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">=</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF;"> oftype</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">(m2[</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF;">1</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">, </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF;">1</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">], n)</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">    regularized </span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">=</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;"> (weight </span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">/</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;"> ((weight </span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">+</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF;"> 5</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">) </span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">*</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;"> (weight </span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">-</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF;"> 1</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">))) </span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">.*</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;"> m2 </span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">.+</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">        (</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF;">oftype</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">(weight, </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF;">0.005</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">) </span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">/</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;"> (weight </span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">+</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF;"> 5</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">)) </span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">.*</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;"> eye</span></span>
<span class="line"></span>
<span class="line"><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0;">    fit!</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">(x) </span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">=</span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;"> begin</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">        n </span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">+=</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF;"> 1</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">        delta </span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">=</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;"> x </span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">.-</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;"> mean</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">        mean </span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">=</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;"> mean </span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">.+</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;"> delta </span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">./</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;"> n</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">        m2 </span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">=</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;"> m2 </span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">.+</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;"> (x </span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">.-</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;"> mean) </span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">*</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF;"> transpose</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">(delta)</span></span>
<span class="line"><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">    end</span></span>
<span class="line"><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0;">    reset!</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">() </span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">=</span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;"> begin</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">        n </span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">=</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF;"> 0</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">        mean </span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">=</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF;"> zero</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">(mean)</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">        m2 </span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">=</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF;"> zero</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">(m2)</span></span>
<span class="line"><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">    end</span></span>
<span class="line"><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">end</span></span></code></pre></div><div class="language-julia" dir="ltr"><button title="Copy code" data-copied="Copied" class="copy"></button><span class="lang">julia</span><pre class="shiki shiki-themes github-light github-dark" style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;--shiki-light-bg:#fff;--shiki-dark-bg:#24292e;" tabindex="0" dir="ltr"><code><span class="line"><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF;">@kernel</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0;"> stan_windows</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">(total, index, stop) </span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">=</span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;"> begin</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">    initial </span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">=</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF;"> ifelse</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">(total </span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">&lt;</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF;"> 150</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">, </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF;">div</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">(</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF;">15</span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;"> *</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;"> total, </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF;">100</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">), </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF;">75</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">)</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">    terminal </span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">=</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;"> total </span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">-</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF;"> ifelse</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">(total </span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">&lt;</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF;"> 150</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">, </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF;">div</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">(total, </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF;">10</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">), </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF;">50</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">)</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">    slow </span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">=</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;"> (total </span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">&gt;=</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF;"> 20</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">) </span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">&amp;</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;"> (index </span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">&gt;</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;"> initial) </span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">&amp;</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;"> (index </span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">&lt;=</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;"> terminal)</span></span>
<span class="line"><span style="--shiki-light:#62687b;--shiki-dark:#818e99;">    # Fold a short remainder into the first window, just as at later refits.</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">    first_stop </span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">=</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF;"> ifelse</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">((total </span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">&gt;=</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF;"> 150</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">) </span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">&amp;</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;"> (terminal </span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">-</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;"> initial </span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">&gt;=</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF;"> 3</span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;"> *</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF;"> 25</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">), initial </span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">+</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF;"> 25</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">, terminal)</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">    boundary </span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">=</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF;"> ifelse</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">(stop </span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">==</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF;"> 0</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">, first_stop, stop)</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">    refit </span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">=</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;"> slow </span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">&amp;</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;"> (index </span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">==</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;"> boundary)</span></span>
<span class="line"></span>
<span class="line"><span style="--shiki-light:#62687b;--shiki-dark:#818e99;">    # The window that ends here held \`n\` transitions. The next one is twice as</span></span>
<span class="line"><span style="--shiki-light:#62687b;--shiki-dark:#818e99;">    # long, and takes the rest too if that is shorter than another window.</span></span>
<span class="line"><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0;">    next!</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">(n) </span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">=</span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;"> begin</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">        stop </span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">=</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF;"> ifelse</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">(</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF;">6</span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;"> *</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;"> n </span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">&lt;=</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;"> terminal </span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">-</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;"> boundary, boundary </span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">+</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF;"> 2</span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;"> *</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;"> n, terminal)</span></span>
<span class="line"><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">    end</span></span>
<span class="line"><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">end</span></span></code></pre></div><p>A warm-up holds a rule under a name in its own state. An input given there names a quantity of the warm-up. Every other input and field of the rule is the warm-up&#39;s <code>&lt;name&gt;_&lt;field&gt;</code>, such as <code>da_log_step</code>. The dense warm-up of <code>fixed_dense_method</code> holds all three:</p><div class="language-julia" dir="ltr"><button title="Copy code" data-copied="Copied" class="copy"></button><span class="lang">julia</span><pre class="shiki shiki-themes github-light github-dark" style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;--shiki-light-bg:#fff;--shiki-dark-bg:#24292e;" tabindex="0" dir="ltr"><code><span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">da </span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">=</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF;"> dual_averaging</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">(; target</span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">=</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">target_acceptance)</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">schedule </span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">=</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF;"> stan_windows</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">(warmup, warmup_index, window_stop)</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">covariance </span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">=</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF;"> welford</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">(samples, center, m2; eye</span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">=</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">identity_matrix)</span></span></code></pre></div><p>Its adaptation step calls their updates and reads their fields:</p><div class="language-julia" dir="ltr"><button title="Copy code" data-copied="Copied" class="copy"></button><span class="lang">julia</span><pre class="shiki shiki-themes github-light github-dark" style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;--shiki-light-bg:#fff;--shiki-dark-bg:#24292e;" tabindex="0" dir="ltr"><code><span class="line"><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF;">fit_used!</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">(da, acceptance_rate)</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">step_size </span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">=</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;"> da</span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">.</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">step</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">average_step </span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">=</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;"> da</span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">.</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">average</span></span>
<span class="line"><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">if</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;"> schedule</span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">.</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">slow</span></span>
<span class="line"><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF;">    fit!</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">(covariance, position)</span></span>
<span class="line"><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">    if</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;"> schedule</span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">.</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">refit</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">        inverse_mass </span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">=</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;"> covariance</span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">.</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">regularized</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">        metric_changed </span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">=</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF;"> true</span></span>
<span class="line"><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF;">        next!</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">(schedule, covariance</span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">.</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">n)</span></span>
<span class="line"><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF;">        reset!</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">(covariance)</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">        step_size </span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">=</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;"> average_step</span></span>
<span class="line"><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF;">        restart!</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">(da, step_size)</span></span>
<span class="line"><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">    end</span></span>
<span class="line"><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">end</span></span></code></pre></div><p><code>warmuphmc_method</code> holds the same dual averaging with <code>fit!</code>, and WarmupHMC&#39;s halo recorder, which keeps running sums of the recorded positions and gradients:</p><div class="language-julia" dir="ltr"><button title="Copy code" data-copied="Copied" class="copy"></button><span class="lang">julia</span><pre class="shiki shiki-themes github-light github-dark" style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;--shiki-light-bg:#fff;--shiki-dark-bg:#24292e;" tabindex="0" dir="ltr"><code><span class="line"><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF;">@kernel</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0;"> shifted_sums</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">(shift, total, squares; count) </span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">=</span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;"> begin</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">    mean </span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">=</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF;"> _sums_mean</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">.(count, shift, total)</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">    sd </span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">=</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF;"> _sums_sd</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">.(count, total, squares)</span></span>
<span class="line"></span>
<span class="line"><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0;">    start!</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">(x) </span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">=</span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;"> begin</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">        shift </span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">=</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;"> x</span></span>
<span class="line"><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">    end</span></span>
<span class="line"><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0;">    add!</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">(x) </span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">=</span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;"> begin</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">        delta </span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">=</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;"> x </span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">.-</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;"> shift</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">        total </span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">=</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;"> total </span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">.+</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;"> delta</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">        squares </span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">=</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;"> squares </span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">.+</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;"> delta </span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">.*</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;"> delta</span></span>
<span class="line"><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">    end</span></span>
<span class="line"><span style="--shiki-light:#62687b;--shiki-dark:#818e99;">    # Take \`x\` in where \`adds\` holds, and \`old\` out where \`drops\` holds.</span></span>
<span class="line"><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0;">    replace!</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">(x, adds, old, drops) </span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">=</span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;"> begin</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">        added </span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">=</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF;"> ifelse</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">.(adds, x </span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">.-</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;"> shift, </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF;">zero</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">.(shift))</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">        dropped </span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">=</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF;"> ifelse</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">.(drops, old </span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">.-</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;"> shift, </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF;">zero</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">.(shift))</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">        total </span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">=</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;"> total </span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">.+</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;"> added </span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">.-</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;"> dropped</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">        squares </span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">=</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;"> squares </span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">.+</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;"> added </span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">.*</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;"> added </span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">.-</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;"> dropped </span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">.*</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;"> dropped</span></span>
<span class="line"><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">    end</span></span>
<span class="line"><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0;">    empty!</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">() </span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">=</span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;"> begin</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">        total </span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">=</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF;"> zero</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">(total)</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">        squares </span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">=</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF;"> zero</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">(squares)</span></span>
<span class="line"><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">    end</span></span>
<span class="line"><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">end</span></span></code></pre></div><div class="language-julia" dir="ltr"><button title="Copy code" data-copied="Copied" class="copy"></button><span class="lang">julia</span><pre class="shiki shiki-themes github-light github-dark" style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;--shiki-light-bg:#fff;--shiki-dark-bg:#24292e;" tabindex="0" dir="ltr"><code><span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">da </span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">=</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF;"> dual_averaging</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">(; target</span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">=</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">target_acceptance)</span></span>
<span class="line"><span style="--shiki-light:#62687b;--shiki-dark:#818e99;"># The halo: the leaves the metric is fitted to.</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">halo </span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">=</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF;"> leaf_recorder</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">(; point, rows</span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">=</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">ring, thin, capacity</span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">=</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">recording_target, pick</span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">=</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">pick_halo_leaf,</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">    online</span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">=</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">online_halo)</span></span></code></pre></div><h2 id="A-diagonal-scale-from-a-window" tabindex="-1">A diagonal scale from a window <a class="header-anchor" href="#A-diagonal-scale-from-a-window" aria-label="Permalink to “A diagonal scale from a window”">​</a></h2><p>The sums give each coordinate&#39;s spread, <code>sd</code>, once their holder tells them how many values they hold. The scale rule of a diagonal metric is held on two spreads, those of the positions and of the gradients of a window: <code>sqrt(sd(position) / sd(gradient))</code>, coordinate by coordinate.</p><div class="language-julia" dir="ltr"><button title="Copy code" data-copied="Copied" class="copy"></button><span class="lang">julia</span><pre class="shiki shiki-themes github-light github-dark" style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;--shiki-light-bg:#fff;--shiki-dark-bg:#24292e;" tabindex="0" dir="ltr"><code><span class="line"><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF;">@kernel</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0;"> diagonal_scale</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">(position_sd, gradient_sd, previous) </span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">=</span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;"> begin</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">    estimate </span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">=</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF;"> _spread_scale</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">.(position_sd, gradient_sd)</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">    skipped </span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">=</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;"> .</span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">!</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF;">_is_scale</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">.(estimate)</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">    scale </span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">=</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF;"> ifelse</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">.(skipped, previous, estimate)</span></span>
<span class="line"><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">end</span></span></code></pre></div><p>A window does not always determine a scale: it may hold fewer than two points, a coordinate may not have moved, or its gradients may all be equal. Such a coordinate is skipped. It keeps its previous scale, and <code>skipped</code> says so, so the rule gives no zero and no NaN and raises nothing. An author holds the rule like any other:</p><div class="language-julia" dir="ltr"><button title="Copy code" data-copied="Copied" class="copy"></button><span class="lang">julia</span><pre class="shiki shiki-themes github-light github-dark" style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;--shiki-light-bg:#fff;--shiki-dark-bg:#24292e;" tabindex="0" dir="ltr"><code><span class="line"><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">using</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;"> ReactiveKernelMethods</span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">:</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF;"> @kernel</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">, shifted_sums, diagonal_scale</span></span>
<span class="line"></span>
<span class="line"><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF;">@kernel</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0;"> scale_window</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">(n, scales, position, gradient) </span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">=</span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;"> begin</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">    q </span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">=</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF;"> shifted_sums</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">(; count</span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">=</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">n)</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">    g </span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">=</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF;"> shifted_sums</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">(; count</span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">=</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">n)</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">    fit </span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">=</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF;"> diagonal_scale</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">(q</span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">.</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">sd, g</span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">.</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">sd, scales)</span></span>
<span class="line"></span>
<span class="line"><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0;">    see!</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">() </span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">=</span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;"> begin</span><span style="--shiki-light:#62687b;--shiki-dark:#818e99;">                       # one point of the window</span></span>
<span class="line"><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">        if</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;"> n </span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">==</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF;"> 0</span></span>
<span class="line"><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF;">            start!</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">(q, position)</span></span>
<span class="line"><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF;">            start!</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">(g, gradient)</span></span>
<span class="line"><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">        end</span></span>
<span class="line"><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF;">        add!</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">(q, position)</span></span>
<span class="line"><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF;">        add!</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">(g, gradient)</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">        n </span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">+=</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF;"> 1</span></span>
<span class="line"><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">    end</span></span>
<span class="line"><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0;">    refit!</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">() </span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">=</span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;"> begin</span><span style="--shiki-light:#62687b;--shiki-dark:#818e99;">                     # the end of the window</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">        skipped </span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">=</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;"> fit</span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">.</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">skipped</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">        scales </span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">=</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;"> fit</span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">.</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">scale</span></span>
<span class="line"><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF;">        empty!</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">(q)</span></span>
<span class="line"><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF;">        empty!</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">(g)</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">        n </span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">=</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF;"> 0</span></span>
<span class="line"><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">        return</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;"> skipped</span></span>
<span class="line"><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">    end</span></span>
<span class="line"><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">end</span></span></code></pre></div><p>The spreads are in the frame in which the values were added, so a window of <code>L \\ position</code> and <code>L&#39; * gradient</code> gives the scales in that frame. <code>position_scale(q.sd, scales)</code> is the same rule from positions alone, with <code>sd(position)</code> as the scale. <code>warmuphmc_method</code> uses the rule in its restart test and in its refit, where WarmupHMC&#39;s own cases for a constant gradient, a one-sided window and positions at rest come on top of it.</p><details class="kernel-full-source"><summary>Complete adaptation rules</summary><a href="/ReactiveKernelMethods.jl/dev/files/src/adaptation.jl" download="adaptation.jl">Download adaptation.jl</a><pre tabindex="0" aria-label="adaptation.jl"><code># The adaptation rules of the shipped warm-ups. Each is written once, as a state
# with its own updates. A warm-up holds one inside its chain state,
#
#     da = dual_averaging(; target=target_acceptance)
#
# calls its updates on it, \`fit!(da, acceptance_rate)\`, and reads its fields,
# \`da.step\`. The chain carries the instance&#39;s own fields under its name: \`da_m\`.

# A rule that a package can take is a file of plain functions: no module, no
# \`using\`, no macro of this package. The package takes such a file with
# \`@traceable\` on each definition, so that a kernel can call the functions and
# every form of a method is printed from the one text. A docstring stays on
# its definition. Anything but a function definition is refused.
#
# Whether Revise keeps this wrapper when such a file is edited in a running
# session is not checked: start a new Julia process after an edit of one.
function _traceable_text(x)
    Meta.isexpr(x, :macrocall) &amp;&amp; x.args[1] == GlobalRef(Core, Symbol(&quot;@doc&quot;)) &amp;&amp;
        return Expr(:macrocall, x.args[1:end-1]..., _traceable_text(x.args[end]))
    Meta.isexpr(x, :function, 2) || (Meta.isexpr(x, :(=), 2) &amp;&amp; Meta.isexpr(x.args[1], (:call, :where))) ||
        throw(ArgumentError(&quot;a rule that a package can take holds function definitions alone; got \`$x\`&quot;))
    Expr(:macrocall, Symbol(&quot;@traceable&quot;), LineNumberNode(@__LINE__, Symbol(@__FILE__)), x)
end

# The shared restart, both updates and the settled step.
include(_traceable_text, &quot;dual_averaging.jl&quot;)

# Dual averaging of the logarithm of a step size towards the acceptance rate
# \`target\` (Hoffman and Gelman 2014, section 3.2.1), as a state. \`mu\` is the
# point the iterates shrink to, \`m\` the completed update count, \`hbar\` the averaged
# acceptance error, \`log_step\` the step of the next transition and
# \`log_step_bar\` the average that gives the step size to keep. The arithmetic
# is that of \`dual_averaging.jl\`, which each update calls: the text is written
# once, and a kernel over a record, which cannot hold a state, calls the same
# functions (\`nuts_segment.jl\`).
#
# An update gives the function the fields as one record, written in the call
# with each field&#39;s name, and takes the fields of what it returns. A record
# under a name of its own would be one more value that the state keeps.
#
# \`t\` is the iteration as a float. The functions compute it for themselves;
# the state keeps it under its name, as it did when the arithmetic stood here.
# A name that a held state keeps is one that an extension cannot use for a
# value of its own (\`da_t\` in a warm-up, kernel_extensions.jl), so a state does
# not lose one because its arithmetic moved.
@kernel dual_averaging(mu, m, hbar, log_step, log_step_bar; target,
        gamma=oftype(target, 0.05), t0=10, kappa=oftype(target, 0.75)) = begin
    step = exp(log_step)
    # The log state only knows the proposal. Until the first fit a holder
    # keeps its actual step, including any halving after the restart.
    average = exp(ifelse(m == 0, log_step, log_step_bar))

    # Start again from \`step_size\`: the iterates shrink to ten times it.
    restart!(step_size) = begin
        (; mu, m, hbar, log_step, log_step_bar) = dual_averaging_restart(step_size)
        t = oftype(hbar, m)
    end

    # Give the first proposal weight one.
    fit!(acceptance) = begin
        (; m, hbar, log_step, log_step_bar) = dual_averaging_update(
            (; mu = mu, m = m, hbar = hbar, log_step = log_step, log_step_bar = log_step_bar),
            acceptance, target, gamma, t0, kappa)
        t = oftype(hbar, m)
    end

    # BlackJAX averages the step used before proposing the next step.
    fit_used!(acceptance) = begin
        (; m, hbar, log_step, log_step_bar) = dual_averaging_update_used(
            (; mu = mu, m = m, hbar = hbar, log_step = log_step, log_step_bar = log_step_bar),
            acceptance, target, gamma, t0, kappa)
        t = oftype(hbar, m)
    end
end
# What a chain carries for it before the first restart, by its own names.
_dual_averaging_fields(::Type{T}) where {T} =
    (; mu=zero(T), m=0, hbar=zero(T), log_step=zero(T), log_step_bar=zero(T))

# What the chain of \`warmuphmc_method\` uses of the step-size rule it holds. A
# state that gives these can be held in place of \`dual_averaging\`
# (\`step_size_rule\`, kernel_extensions.jl).
#
#   - \`inputs\`: the chain gives the target acceptance rate as \`target\`.
#   - \`offered\`: a header may also name \`epoch_transitions\`, the number of
#     transitions since the chain last restarted (1 in the first \`fit!\` after a
#     restart; in the \`restart!\` itself still the count before it), and
#     \`restarts\`, the number of restarts, with the one under way. A window that
#     closes without a restart changes neither (\`finish_window!\`, warmuphmc.jl).
#   - \`updates\`: \`restart!(step_size)\` starts the rule again from a step size,
#     and \`fit!(acceptance)\` tells it the acceptance rate of one transition. An
#     update writes the rule&#39;s own values and not what it is told. A rule may
#     hold a state in its own text, also \`dual_averaging\` itself, give it of
#     the rule&#39;s own values to keep, and call its updates from its own.
#   - \`values\`: the chain reads the step size of the next transition (\`step\`)
#     and the one to keep (\`average\`).
#
# Every other input of the rule is its own: the prototype carries it as
# \`da_&lt;name&gt;\`. The text of the rule names nothing else of the chain. A binding
# under the name \`dual_averaging\` stands for this state, so anything bound there
# is a state. The fixed-metric chain (fixed.jl) holds the same rule and calls
# \`fit_used!\` too; it has no such door, and its promise would name that update.
const _STEP_SIZE_RULE = (; inputs=(:target,), offered=(:epoch_transitions, :restarts),
    updates=(; restart! = 1, fit! = 1), values=(:step, :average))

# Welford&#39;s running mean of vectors and sum of the outer products of their
# deviations from it. After \`n\` values \`m2 / (n - 1)\` is the sample covariance.
@kernel welford(n, mean, m2; eye) = begin
    # Stan&#39;s estimate for a metric: the sample covariance shrunk towards 0.001 I.
    weight = oftype(m2[1, 1], n)
    regularized = (weight / ((weight + 5) * (weight - 1))) .* m2 .+
        (oftype(weight, 0.005) / (weight + 5)) .* eye

    fit!(x) = begin
        n += 1
        delta = x .- mean
        mean = mean .+ delta ./ n
        m2 = m2 .+ (x .- mean) * transpose(delta)
    end
    reset!() = begin
        n = 0
        mean = zero(mean)
        m2 = zero(m2)
    end
end

# One coordinate of \`count\` values from their sum and their sum of squares,
# both taken less a shift: the mean, and the corrected standard deviation, which
# is NaN below two values.
@traceable _sums_mean(count, shift, total) = shift + total / oftype(total, count)
@traceable function _sums_sd(count, total, squares)
    k = oftype(total, count)
    variance = (squares - total * total / k) / (k - 1)
    ifelse(count &gt; 1, sqrt(max(variance, zero(total))), oftype(total, NaN))
end

# The other running moments of the warm-ups: the sum of the values a recorder
# holds and of their squares, coordinate by coordinate. Unlike Welford&#39;s, these
# can give a value back. Both sums are of the values less \`shift\`, the first
# value taken, so that they do not cancel when every value is far from zero.
# \`count\` is how many values the sums hold. Whoever holds the sums counts them,
# because a recorder that gives values back counts in its own way.
@kernel shifted_sums(shift, total, squares; count) = begin
    mean = _sums_mean.(count, shift, total)
    sd = _sums_sd.(count, total, squares)

    start!(x) = begin
        shift = x
    end
    add!(x) = begin
        delta = x .- shift
        total = total .+ delta
        squares = squares .+ delta .* delta
    end
    # Take \`x\` in where \`adds\` holds, and \`old\` out where \`drops\` holds.
    replace!(x, adds, old, drops) = begin
        added = ifelse.(adds, x .- shift, zero.(shift))
        dropped = ifelse.(drops, old .- shift, zero.(shift))
        total = total .+ added .- dropped
        squares = squares .+ added .* added .- dropped .* dropped
    end
    empty!() = begin
        total = zero(total)
        squares = zero(squares)
    end
end

# How many of the values a recorder holds lie above zero and how many below,
# coordinate by coordinate. Like the sums, the counts can give a value back,
# which a running minimum or maximum cannot. A zero is in neither count, so a
# coordinate whose values all lie on one side, zeros included, has one count
# at zero.
@kernel sign_counts(above, below) = begin
    add!(x) = begin
        above = above .+ ifelse.(x .&gt; 0, 1, 0)
        below = below .+ ifelse.(x .&lt; 0, 1, 0)
    end
    # Take \`x\` in where \`adds\` holds, and \`old\` out where \`drops\` holds.
    replace!(x, adds, old, drops) = begin
        above = above .+ ifelse.(adds, ifelse.(x .&gt; 0, 1, 0), 0) .-
            ifelse.(drops, ifelse.(old .&gt; 0, 1, 0), 0)
        below = below .+ ifelse.(adds, ifelse.(x .&lt; 0, 1, 0), 0) .-
            ifelse.(drops, ifelse.(old .&lt; 0, 1, 0), 0)
    end
    empty!() = begin
        above = zero(above)
        below = zero(below)
    end
end

# The scale rule of the diagonal metric, for one coordinate of a window of
# positions and gradients: sqrt(sd(position) / sd(gradient)). In a Gaussian
# with standard deviation \`s\` the positions spread by \`s\` and the gradients by
# \`1 / s\`, so the rule gives \`s\`. \`_is_scale\` says whether an estimate is a
# scale: finite and not below the smallest normal number. A window of fewer
# than two points, a spread of zero and a spread that is not finite all fail it.
@traceable _spread_scale(position_sd, gradient_sd) = sqrt(max(position_sd / gradient_sd, zero(position_sd)))
@traceable _is_scale(estimate) = isfinite(estimate) &amp; (estimate &gt;= floatmin(typeof(estimate)))

# The rule as a warm-up holds it, on the spreads of two \`shifted_sums\`:
#
#     q = shifted_sums(; count=n)
#     g = shifted_sums(; count=n)
#     fit = diagonal_scale(q.sd, g.sd, scales)
#
# \`fit.scale\` is the new scale of every coordinate, and \`fit.skipped\` says
# which coordinates the window did not determine. A skipped coordinate keeps
# its \`previous\` scale, so the result is never zero, NaN or an exception. The
# spreads are in whatever frame their values were added in.
@kernel diagonal_scale(position_sd, gradient_sd, previous) = begin
    estimate = _spread_scale.(position_sd, gradient_sd)
    skipped = .!_is_scale.(estimate)
    scale = ifelse.(skipped, previous, estimate)
end
# The same from positions alone: the scale is sd(position).
@kernel position_scale(position_sd, previous) = begin
    skipped = .!_is_scale.(position_sd)
    scale = ifelse.(skipped, previous, position_sd)
end

# The scale of one coordinate from a window of positions and gradients, as
# WarmupHMC&#39;s \`update_loss!(::Diagonal, …)\` computes it (\`src/MatrixExpressions.jl\`,
# lines 489 to 519 at WarmupHMC 0.3.54). Its inputs are per coordinate: the
# spread of the positions \`s1\` and of the gradients \`s2\`, the mean gradient,
# how many gradients lie above and below zero, and the previous scale \`old\`.
#
#     ordinary window     sqrt(s1 / s2), the shared rule, with the loss s1 * s2
#     one-sided window    tail / abs(mean_g), where that is the smaller scale
#     constant gradient   tail / abs(mean_g)
#     positions at rest   max(old, 1 / s2)
#
# \`tail\` is \`sqrt(2)\`: under a Laplace tail the slope is constant, and
# \`sqrt(2) / abs(slope)\` is that distribution&#39;s standard deviation. A window is
# one-sided when no gradient lies above zero or none below; roundoff or slight
# curvature then gives the gradients a spread that says nothing about the
# scale. An estimate that is not finite or underflows is not usable, and the
# coordinate keeps \`old\`. The loss is \`Inf\` wherever the window does not
# determine the scale by its two spreads. \`limited\` says where the slope set
# the scale.
@traceable function _diagonal_scale(s1, s2, mean_g, above, below, old, tail)
    T = eltype(old)
    slope_scale = tail ./ abs.(mean_g)
    curvature_scale = _spread_scale.(s1, s2)
    constant = s2 .== 0
    at_rest = (s2 .!= 0) .&amp; (s1 .== 0)
    one_sided = (above .== 0) .| (below .== 0)
    use_slope = isfinite.(s1) .&amp; (slope_scale .&lt; curvature_scale) .&amp; one_sided
    ordinary = ifelse.(use_slope, slope_scale, curvature_scale)
    moved = ifelse.(at_rest, max.(old, 1 ./ s2), ordinary)
    estimate = ifelse.(constant, slope_scale, moved)
    usable = _is_scale.(estimate)
    determined = usable .&amp; (s2 .!= 0) .&amp; (s1 .!= 0)
    (; scale=ifelse.(usable, estimate, old), usable,
       loss=ifelse.(determined, s1 .* s2, convert(T, Inf)),
       limited=ifelse.(constant, usable, usable .&amp; (s1 .!= 0) .&amp; use_slope))
end

# How far the log density of a run of retained draws is still rising: the mean
# over its second half less the mean over its first half, in units of
# \`sqrt(dimension / 2)\`, the standard deviation of the log density of a Gaussian
# of that dimension (WarmupHMC&#39;s \`_log_density_rise\`,
# \`src/adaptive_warmup_mcmc.jl\`, line 1528 at WarmupHMC 0.3.54). Positive when
# rising. How often a warm-up restarts on it belongs to the warm-up.
@traceable _log_density_rise(first_mean, second_mean, dimension) =
    (second_mean - first_mean) / sqrt(oftype(first_mean, dimension) / 2)

# Whether a change of coordinates and its way back return every model
# coordinate: \`before\` and \`after\` are the same point&#39;s model coordinates, and
# each must be finite and agree within \`tolerance\`, absolutely or relative to
# the larger of the two (WarmupHMC&#39;s \`_roundtrip_failure\`,
# \`src/Reparametrizations.jl\`, line 1929 at WarmupHMC 0.3.54, where the
# tolerance is \`sqrt(eps)\`). Each coordinate is compared on its own, so that a
# large coordinate cannot hide the loss of a small one: a tiny group effect
# added to a large location can round away entirely.
@traceable function _roundtrip_holds(before, after, tolerance)
    bound = max.(tolerance, tolerance .* max.(abs.(before), abs.(after)))
    all(isfinite.(before) .&amp; isfinite.(after) .&amp; (abs.(before .- after) .&lt;= bound))
end
</code></pre></details><details class="kernel-full-source"><summary>Complete halo recorder and WarmupHMC chain</summary><a href="/ReactiveKernelMethods.jl/dev/files/src/warmuphmc.jl" download="warmuphmc.jl">Download warmuphmc.jl</a><pre tabindex="0" aria-label="warmuphmc.jl"><code># The adaptive warm-up of WarmupHMC 0.3.14 (\`adaptive_warmup_mcmc\`) as one
# reactive state composed with the reactive NUTS tree. The default metric is
# WarmupHMC&#39;s \`:diagonal\` candidate. Centring
# controls stay as given or adapt. Of the rules that WarmupHMC changed or added
# after 0.3.14 it has the ones that the documentation of \`warmuphmc_method\`
# lists, and no others.
# design/warmuphmc-jax.md maps every step to its WarmupHMC and DynamicHMC
# source, and so the four later rules that were written from WarmupHMC 0.3.54.

# Phase codes of one chain; the quorum&#39;s admission reads codes 4 and 5.
const WARMUPHMC_PHASES = (&quot;warming&quot;, &quot;initializing&quot;, &quot;sampling&quot;, &quot;completed&quot;, &quot;exhausted&quot;)

# Per-coordinate spread of the halo from its shifted running sums: corrected
# standard deviations of positions and gradients (NaN below two rows), by the
# rule of \`shifted_sums\` (\`_sums_sd\`, \`src/adaptation.jl\`). Taken over whole
# vectors: a loop over coordinates would emit a JAX loop of \`d\` iterations, and
# under \`vmap\` the window-end branch runs at every evaluation.
@traceable function _halo_spreads(n, sum_q, sum_qq, sum_g, sum_gg)
    return _sums_sd.(n, sum_q, sum_qq), _sums_sd.(n, sum_g, sum_gg)
end

# WarmupHMC&#39;s restart test (\`_halo_restart_scales!\`, \`_linear_restart_condition\`):
# in the frame of the active diagonal metric each coordinate&#39;s scale is
# sqrt(sd(q) / sd(g)), the shared rule \`_spread_scale\` (\`src/adaptation.jl\`);
# the condition is the largest over the smallest scale,
# and Inf when any scale is not finite and positive.
#
# A halo that holds fewer than two leaves has no spread, so its condition is Inf
# and the window restarts. This differs from WarmupHMC, which does not restart
# there. It reads the spreads from OnlineStats&#39; \`Variance\`, which reports 1
# below two observations, so its scales are 1 and its condition is 1
# (\`_halo_restart_scales!\`, lines 1409 to 1423 at WarmupHMC 0.3.54, the same at
# 0.3.14). WarmupHMC&#39;s own rule sends every other window without a finite
# positive scale to a restart (\`_linear_restart_condition\`, line 1439).
@traceable function _halo_condition_value(n, sum_q, sum_qq, sum_g, sum_gg, inverse_mass)
    T = eltype(sum_q)
    spreads = _halo_spreads(n, sum_q, sum_qq, sum_g, sum_gg)
    scale = _spread_scale.(spreads[1], spreads[2]) ./ sqrt.(inverse_mass)
    ok = isfinite.(scale) .&amp; (scale .&gt; 0)
    hi = maximum(ifelse.(ok, scale, zero(T)))
    lo = minimum(ifelse.(ok, scale, convert(T, Inf)))
    ifelse(all(ok), hi / lo, convert(T, Inf))
end
@kernel _halo_condition(n, sum_q, sum_qq, sum_g, sum_gg, inverse_mass) = begin
    condition = _halo_condition_value(n, sum_q, sum_qq, sum_g, sum_gg, inverse_mass)
end

# WarmupHMC&#39;s diagonal refit (\`update_loss!(::Diagonal, …)\` on the halo): each
# coordinate&#39;s scale by \`_diagonal_scale\` (\`src/adaptation.jl\`), from the halo&#39;s
# running sums and the sign counts of its gradients. A coordinate without a
# usable estimate keeps its inverse mass.
@traceable function _halo_refit_value(n, sum_q, sum_qq, sum_g, sum_gg, shift_g, above_g, below_g, inverse_mass)
    T = eltype(sum_q)
    spreads = _halo_spreads(n, sum_q, sum_qq, sum_g, sum_gg)
    mean_g = _sums_mean.(n, shift_g, sum_g)
    fit = _diagonal_scale(spreads[1], spreads[2], mean_g, above_g, below_g, sqrt.(inverse_mass),
        sqrt(convert(T, 2)))
    ifelse.(fit.usable, fit.scale .* fit.scale, inverse_mass)
end
@kernel _halo_refit(n, sum_q, sum_qq, sum_g, sum_gg, shift_g, above_g, below_g, inverse_mass) = begin
    refit = _halo_refit_value(n, sum_q, sum_qq, sum_g, sum_gg, shift_g, above_g, below_g, inverse_mass)
end

# Whether a centring selection changed any control, whether a moved state is
# usable (finite position and gradient), and whether a point&#39;s model coordinates
# came back from the new frame (\`_roundtrip_holds\`, \`src/adaptation.jl\`).
@kernel _controls_changed(selected, control) = begin
    changed = any(selected .!= control)
end
@kernel _all_finite(position, gradient) = begin
    finite = all(isfinite.(position)) &amp; all(isfinite.(gradient))
end
@kernel _roundtrip(before, after, tolerance) = begin
    holds = _roundtrip_holds(before, after, tolerance)
end

# The rise of the log density over the \`limit\` draws a chain returns
# (\`_log_density_rise\`, \`src/adaptation.jl\`), from its sum over the first
# \`limit ÷ 2\` of them and its sum over the others.
@kernel _whmc_rise(first_sum, second_sum, limit, position) = begin
    half = div(limit, 2)
    first_mean = first_sum / oftype(first_sum, half)
    second_mean = second_sum / oftype(second_sum, limit - half)
    rise = _log_density_rise(first_mean, second_mean, length(position))
end

# How many transitions ended at each tree depth (index depth + 1).
@traceable function _count_at_value(counts, depth)
    result = copy(counts)
    result[depth + 1] = counts[depth + 1] + 1
    result
end
@kernel _count_at(counts, depth) = begin
    counted = _count_at_value(counts, depth)
end

# Whether the quorum left the chain out while it ran (\`_admit\`&#39;s early stop,
# status \`stuck_stepsize\`). Natively such a chain evaluates nothing more. In a
# batched JAX round that keeps its lane, the lane still computes and the result
# is dropped.
@kernel _whmc_left_out(verdict) = begin
    stopped = verdict[1] == 4
end

# WarmupHMC&#39;s halo recorder (\`record!\` with \`LimitedRecorder2\`): one good leaf
# drawn uniformly from each block of \`thin\` leaf visits. \`pick\` says whether the
# leaf being visited is its block&#39;s draw. The running sums of the recorded
# positions and gradients follow every change, and so do the counts of the
# recorded gradients above and below zero. All of them restart whenever the
# recorder is emptied.
@kernel leaf_recorder(size, slot, inner, triggered, written, shift_q, sum_q, sum_qq, shift_g, sum_g, sum_gg,
        above_g, below_g; point, rows, thin, capacity, pick, online) = begin
    q = shifted_sums(shift_q, sum_q, sum_qq; count=size)
    g = shifted_sums(shift_g, sum_g, sum_gg; count=size)
    signs = sign_counts(above_g, below_g)

    visit!(good) = begin
        write = good &amp; !triggered
        if online
            keep_block!(write)
        else
            keep_row!(write)
        end
        count!()
    end
    # A visit that keeps nothing, as the first point of a trajectory. It counts
    # in its block.
    pass!() = begin
        count!()
    end
    # Online, the recorder keeps no rows: the block&#39;s current pick joins the
    # running sums when its block closes.
    keep_block!(write) = begin
        if write
            block_q = point.position
            block_g = point.gradient
            written = true
            triggered = pick
        end
    end
    # With rows, the pick takes the row at \`slot\` in a ring of \`capacity\` rows,
    # in place of the row an earlier block left there.
    keep_row!(write) = begin
        replaces = write &amp; (slot &lt;= size)
        old_position = rows[slot].position
        old_gradient = rows[slot].gradient
        if write &amp; (size == 0)
            start!(q, point.position)
            start!(g, point.gradient)
        end
        replace!(q, point.position, write, old_position, replaces)
        replace!(g, point.gradient, write, old_gradient, replaces)
        replace!(signs, point.gradient, write, old_gradient, replaces)
        if write
            rows[slot].position = point.position
            rows[slot].gradient = point.gradient
            written = true
            size = max(size, slot)
            triggered = pick
        end
    end
    # One more visit in the block. A block that closes with a pick takes the
    # pick into the running sums (online) or moves on to the next row.
    count!() = begin
        inner += 1
        if inner == thin
            if written
                if online
                    if size == 0
                        start!(q, block_q)
                        start!(g, block_g)
                    end
                    add!(q, block_q)
                    add!(g, block_g)
                    add!(signs, block_g)
                    size += 1
                else
                    slot = 1 + mod(slot, capacity)
                end
            end
            inner = 0
            triggered = false
            written = false
        end
    end

    # Forget the recorded leaves.
    empty!() = begin
        size = 0
        empty!(q)
        empty!(g)
        empty!(signs)
    end
    # Forget them and begin with a new block at the first row.
    restart!() = begin
        slot = 1
        inner = 0
        triggered = false
        written = false
        empty!()
    end
end

@kernel _whmc_chain(point, ring, left, key, chain_key, control, diagonal_mass, step_size) = begin
    stopped = left_out(verdict)
    # A chain evaluates while it warms up or samples. One that is to search
    # (\`phase == 2\`) does so at the start of a round, before the round&#39;s
    # evaluations, and evaluates nothing before it has.
    active = ((phase == 1) | (phase == 3)) &amp; !stopped
    # Some transition adapts the step size where \`stepsize_adaptation_limit &gt; 1\`:
    # the transitions that adapt are those with a number below the limit, so
    # with a limit of 0 or 1 none does (WarmupHMC&#39;s \`_adapts_stepsize\`). Such a
    # chain samples with what its step-size search gives it and searches again
    # after each restart (\`search_stepsize!\`, \`restart_epoch!\`). Each of these
    # searches draws its momentum under a key of its own, so it takes a number
    # between those of the transitions: after \`restarts\` of them the next step,
    # a transition or a search, is step \`transitions + restarts\`. Every place
    # that asks writes the comparison out. An equation of its own would be
    # computed again in every pass of the round&#39;s loop, and a name for it in
    # an update would be one more quantity of the chain. The same holds for
    # \`step_number\`, which the search and the start of a transition share.
    retains = (epoch_transitions + 1) &gt; stepsize_adaptation_limit
    starting = !in_transition &amp; !(retains &amp; ((restarts != trace_epoch) | (trace_count &gt;= segment_length)))
    mass = stream_mass(block_means, block_squares, block_range, density_means, density_squares,
        density_max, draw_index, n_draws, mass_min_blocks, mass_block_ratio, mass_growth_cap)
    summary = summarize(phase, step_size, sampling_divergences, draw_index, mass, window_step,
        previous_window_step)
    # Each fit averages its proposal. The dense chain in fixed.jl averages
    # the step used by the transition. Both count completed updates.
    da = dual_averaging(; target=target_acceptance)
    # The halo: the leaves the metric is fitted to.
    halo = leaf_recorder(; point, rows=ring, thin, capacity=recording_target, pick=pick_halo_leaf,
        online=online_halo)
    # The keyed draw is a derived quantity. Only its decision needs to survive
    # a leaf visit, and the comparison uses the chain&#39;s floating-point type.
    halo_draw = halo_uniform(key, n_states)
    pick_halo_leaf = oftype(step_size, halo_draw) &lt;= one(step_size) / (thin - halo.inner)
    # The halo&#39;s sums in a new centring frame, while its rows are moved there.
    moved_q = shifted_sums(moved_shift_q, moved_sum_q, moved_sum_qq; count=halo.size)
    moved_g = shifted_sums(moved_shift_g, moved_sum_g, moved_sum_gg; count=halo.size)
    moved_signs = sign_counts(moved_above_g, moved_below_g)

    # The first point of a trajectory is no leaf to keep.
    observe_initial!() = begin
        pass!(halo)
    end
    observe_leaf!() = begin
        leaf_good = energy_error &gt; good_leaf_threshold
        visit!(halo, leaf_good)
        if score_pairs
            score_leaf!(leaf_good)
        end
    end
    # WarmupHMC&#39;s online centring evidence (\`record_nonlinear!\` with
    # \`:all_good_leaves\`, unit weights): every good leaf of the trajectory,
    # not its start, adds each cell&#39;s candidate observations to the moments;
    # the trajectory counts as one group.
    score_leaf!(good) = begin
        if good
            leaf_model, leaf_jacobian = to_model(point.position, control)
            leaf_location, leaf_log_scale = model_geometry(leaf_model)
            leaf_group = ifelse(centering_recorded, zero(step_size), one(step_size))
            centering_acc = score_observation(centering_acc, point.position, point.gradient, control,
                leaf_location, leaf_log_scale, centering_indices, centering_candidates, leaf_group)
            centering_recorded = true
        end
    end

    # DynamicHMC&#39;s search for a step size (\`_cross_threshold!\`), with one
    # momentum draw.
    search_stepsize!() = begin
        # The search runs at the start of a round, for a chain that is to
        # search (\`phase == 2\`): a new chain in its first round, and a chain
        # whose step size no transition adapts in the round after each restart
        # (\`restart_epoch!\`), at its current point and under the metric of the
        # restart. For a new chain this is its first evaluation of the model. A
        # round takes the point&#39;s log density and gradient at its entry as
        # values carried from the round before, and a new chain holds
        # placeholders there. Assigning the position to itself has the target
        # evaluated before they are read. The search of a caller that brings an
        # evaluated point has no such line (\`_step_size_search\`).
        point.position = point.position
        step_number = ifelse(stepsize_adaptation_limit &gt; 1, 0, transitions + restarts)
        key = transition_key(chain_key, step_number)
        if factor_metric !== :diagonal
            refresh!()
        else
            momentum0, tree_key = momentum_and_tree(key, point.position, diagonal_mass)
            point.momentum = momentum0
        end
        # A mapped branch can try the initial step for every chain. Only chains
        # that enter the search in round! may keep the loop running. A stopped
        # chain can still be in phase 2 after a restart.
        search_step, doubling_search, crossed, search_iterations = _cross_threshold!(point, left;
            step_size=initial_step_size, log_threshold=log_acceptance_threshold,
            max_iterations=ifelse((phase == 2) &amp; !stopped, max_search_iterations, 0))
        # Where the search doubled, its result is the first step size that
        # failed the test: a start for an adaptation, which the first updates
        # bring down, and too large to keep. A chain whose step size no
        # transition adapts takes half of it, the last step size that passed
        # (WarmupHMC&#39;s \`_unadapted_stepsize\`). Where the search halved, its
        # result is the first that passed.
        search_step = ifelse((stepsize_adaptation_limit &gt; 1) | !doubling_search, search_step, search_step / 2)
        step_size = search_step
        initial_step = search_step
        restart!(da, search_step)
        # The search after a restart gives the step size at the window end
        # before it, which is what WarmupHMC publishes there: its restart
        # searches before the boundary is reported. So the step sizes of the
        # chain&#39;s last two window ends move up here and not at that window&#39;s
        # end (\`finish_window!\`). A new chain has no window end yet.
        previous_window_step = ifelse(restarts &gt; 0, window_step, previous_window_step)
        window_step = ifelse(restarts &gt; 0, step_size, window_step)
        phase = ifelse(crossed, 1, 5)
    end

    record_draw!() = begin
        if mapped
            model_position, model_jacobian = to_model(point.position, control)
        else
            model_position = point.position
            model_jacobian = zero(point.logdensity)
        end
        draw_slot = min(trace_count + 1, segment_length)
        # The rising gate reads the log density in the sampling frame, summed
        # over each half of the draws the chain returns.
        if draw_index &lt; div(n_draws, 2)
            rise_first += point.logdensity
        else
            if draw_index &lt; n_draws
                rise_second += point.logdensity
            end
        end
        (log_densities, trace_divergent, trace_count, draw_index, sampling_divergences) =
            record_counts(log_densities, trace_divergent, trace_count, draw_index, n_draws,
                sampling_divergences, point.logdensity, model_jacobian, diverged)
        # A draw that the round&#39;s trace took is its next column.
        if trace_count == draw_slot
            draws[:, draw_slot] = model_position
        end
        phase = 3
    end

    # A restart (\`_finish_outer_iteration!\`): drop the epoch&#39;s draws, restart
    # dual averaging from its averaged step size, refit the diagonal metric
    # from the halo and empty the halo. The dropped draws leave the chain&#39;s
    # blocks at the end of the round (\`join_blocks!\`).
    #
    # A window ends after at least one transition. Its first transition
    # fits exactly when the limit exceeds one. Otherwise keep the actual
    # step until the next round searches under the newly installed metric.
    restart_epoch!() = begin
        restarts += 1
        draw_index = 0
        sampling_divergences = 0
        rise_first = zero(rise_first)
        rise_second = zero(rise_second)
        phase = ifelse(stepsize_adaptation_limit &gt; 1, 1, 2)
        final_step = ifelse(stepsize_adaptation_limit &gt; 1, da.average, step_size)
        restart!(da, final_step)
        # As at the initial search, keep the exact value given to restart!.
        step_size = final_step
        epoch_transitions = 0
        if adapt_centering
            select_centering!()
        else
            finish_restart!()
        end
    end
    # Install the refit after any centring update moved the halo. Without
    # frame selection the refitted diagonal replaces Pathfinder&#39;s factor.
    finish_restart!() = begin
        if factor_metric === :reflections || factor_metric === :combined
            install_frame!()
        else
            diagonal_mass = halo_refit(halo.size, halo.sum_q, halo.sum_qq, halo.sum_g, halo.sum_gg,
                halo.shift_g, halo.above_g, halo.below_g, diagonal_mass)
            if factor_metric === :pathfinder
                pf_active = false
            end
        end
        restart!(halo)
    end
    # WarmupHMC&#39;s centring selection at a restart (\`find_reparametrization!\`
    # with the online recorder): each cell&#39;s first minimal finite loss once
    # its candidates hold more than two groups, else its control, and the
    # recorder restarts. A changed control moves the halo and the current point
    # into the new frame, which \`transport!\` does between rounds; until then
    # the chain does not evaluate.
    select_centering!() = begin
        if score_pairs
            pending_control = select_window(centering_acc, control, centering_candidates)
            centering_acc = zero(centering_acc)
        else
            pending_control = control
        end
        transport_pending = controls_changed(pending_control, control)
        if adapt_chains
            transport_pending = transport_pending | (halo.size &gt; 2)
        end
        if !transport_pending
            finish_restart!()
        end
    end
    # \`_validated_transport!\`: the halo&#39;s rows and the current point go through
    # the model frame into the selected one. A moved row&#39;s gradient is its
    # stored gradient taken through the derivative of the two frame maps
    # (\`_centering_transport\`, \`src/centering.jl\`), as in WarmupHMC; the target
    # is evaluated once, for the current point: an accepted update carries its
    # log density and gradient on, and a rejected one leaves the point&#39;s own.
    # The moved rows only feed the
    # metric refit, as WarmupHMC empties the halo after it, so their running
    # sums are formed here and nothing is overwritten until the update is
    # accepted. A nonfinite
    # moved row, point, density or gradient keeps the previous controls, and so
    # does a row or point whose model coordinates do not come back from the new
    # frame (\`_pool_roundtrip_rejection\`, \`_checked_centering_point\`).
    transport!() = begin
        if adapt_chains
            if halo.size &gt; 2
                select_chains!()
            end
        end
        if controls_changed(pending_control, control)
            move_rows!()
        end
        finish_restart!()
        transport_pending = false
    end

    # Score the chain cells on the retained halo. A window&#39;s new shares
    # are known only here, after the last observation. Both passes keep
    # O(states) scratch, independent of the number of retained rows.
    select_chains!() = begin
        chain_regression, chain_scores, trial_terms, chain_groups = empty_chain(control, point.position)
        for row in 1:halo.size
            row_position = ring[row].position
            row_model, row_jacobian = to_model(row_position, control)
            leaf_location, leaf_log_scale = model_geometry(row_model)
            chain_regression = regress_chain(chain_regression, row_model, leaf_location,
                leaf_log_scale, control, false)
        end
        pending_control = fit_chain(pending_control, chain_regression)
        for row in 1:halo.size
            row_position = ring[row].position
            row_gradient = ring[row].gradient
            row_model, row_jacobian = to_model(row_position, control)
            leaf_location, leaf_log_scale = model_geometry(row_model)
            chain_scores = score_chain(chain_scores, row_model, row_gradient, leaf_location,
                leaf_log_scale, control, pending_control, centering_candidates)
        end
        pending_control = fit_scales(pending_control, chain_scores, centering_candidates)
        chain_regression = zero(chain_regression)
        trial_count = min(halo.size, 500)
        for sample in 1:trial_count
            row_index = 1 + div((sample - 1) * (halo.size - 1) + div(trial_count - 1, 2), trial_count - 1)
            row_position = ring[row_index].position
            row_model, row_jacobian = to_model(row_position, control)
            leaf_location, leaf_log_scale = model_geometry(row_model)
            chain_regression = regress_chain(chain_regression, row_model, leaf_location,
                leaf_log_scale, pending_control, true)
        end
        refit_control = fit_chain(pending_control, chain_regression)
        # Compare whole trajectories, including the parent gradients
        # through all coordinate changes. As in transport, a row&#39;s gradient
        # in a trial frame is its stored gradient taken through the maps.
        trial_options = 4
        for group in 1:chain_groups
            for trial in 1:trial_options
                trial_control = chain_trial(pending_control, refit_control, group, trial)
                trial_moments = empty_trial(point.position)
                for sample in 1:trial_count
                    row_index = 1 + div((sample - 1) * (halo.size - 1) + div(trial_count - 1, 2), trial_count - 1)
                    row_position = ring[row_index].position
                    row_gradient = ring[row_index].gradient
                    row_model, row_jacobian = to_model(row_position, control)
                    moved_position = from_model(row_model, trial_control)
                    moved_gradient = transport_gradient(moved_position, row_gradient, control, trial_control)
                    trial_moments = trial_observe(trial_moments, moved_position, moved_gradient)
                end
                trial_terms = add_terms(trial_terms, trial_moments, trial)
            end
            choice = best_trial(trial_terms)
            pending_control = chain_trial(pending_control, refit_control, group, choice)
        end
    end

    move_rows!() = begin
        moved_finite = true
        moved_returns = true
        empty!(moved_q)
        empty!(moved_g)
        empty!(moved_signs)
        if factor_metric === :reflections || factor_metric === :combined
            begin_move!()
        end
        for row in 1:halo.size
            row_position = ring[row].position
            row_gradient = ring[row].gradient
            row_model, row_jacobian = to_model(row_position, control)
            moved_position = from_model(row_model, pending_control)
            moved_model, moved_jacobian = to_model(moved_position, pending_control)
            row_returns = roundtrip_holds(row_model, moved_model, roundtrip_tolerance)
            moved_returns = moved_returns &amp; row_returns
            moved_gradient = transport_gradient(moved_position, row_gradient, control, pending_control)
            if factor_metric === :reflections || factor_metric === :combined
                store_moved!(row)
            end
            moved_finite = moved_finite &amp; all_finite(moved_position, moved_gradient)
            if row == 1
                start!(moved_q, moved_position)
                start!(moved_g, moved_gradient)
            end
            add!(moved_q, moved_position)
            add!(moved_g, moved_gradient)
            add!(moved_signs, moved_gradient)
        end
        current_model, current_jacobian = to_model(point.position, control)
        moved_point = from_model(current_model, pending_control)
        recovered_model, recovered_jacobian = to_model(moved_point, pending_control)
        point_returns = roundtrip_holds(current_model, recovered_model, roundtrip_tolerance)
        if holds_data
            point_value, point_gradient = target(moved_point, pending_control, data)
        else
            point_value, point_gradient = target(moved_point, pending_control)
        end
        point_finite = all_finite(moved_point, point_gradient) &amp; isfinite(point_value)
        if moved_finite &amp; point_finite &amp; moved_returns &amp; point_returns
            control = pending_control
            point.position = moved_point
            # The target was asked just now at this point and these controls,
            # so the chain takes its answer into the next round.
            point.logdensity, point.gradient = point_value, point_gradient
            halo.shift_q = moved_shift_q
            halo.shift_g = moved_shift_g
            halo.sum_q = moved_sum_q
            halo.sum_qq = moved_sum_qq
            halo.sum_g = moved_sum_g
            halo.sum_gg = moved_sum_gg
            halo.above_g = moved_above_g
            halo.below_g = moved_below_g
            if factor_metric === :reflections || factor_metric === :combined
                propose!(moved_positions, moved_gradients)
            end
            centering_updates += 1
        else
            centering_rejections += 1
        end
    end
    finish_window!() = begin
        if window_evaluations &gt;= window_budget
            if factor_metric === :reflections || factor_metric === :combined
                test_shape!()
            else
                variance_cond = halo_condition(halo.size, halo.sum_q, halo.sum_qq, halo.sum_g,
                    halo.sum_gg, diagonal_mass)
            end
            restart = variance_cond &gt;= variance_cond_target
            if score_pairs
                # WarmupHMC&#39;s centring part of the restart test
                # (\`_centering_restart\`): the scales fit, but the window&#39;s
                # evidence would move a pair&#39;s centring by more than
                # \`centering_restart_gap\`. The window that returns the draws
                # is not tested.
                centering_gap = centering_loss_gap(centering_acc, control, centering_candidates,
                    candidate_tolerance)
                poor_centering = !restart &amp; (draw_index &lt; n_draws) &amp; (centering_gap &gt; centering_restart_gap)
                if poor_centering
                    centering_restarts += 1
                    restart = true
                end
            end
        end
        if (draw_index &gt;= n_draws) | (window_evaluations &gt;= window_budget)
            finished = false
            if draw_index &gt;= n_draws
                # WarmupHMC&#39;s divergence gate (\`_divergence_gate!\`).
                gate = (sampling_divergences &gt; max_divergent_fraction * draw_index) &amp;
                    (gate_restarts &lt; max_gate_restarts)
                # WarmupHMC&#39;s rising log-density gate (\`_rising_gate!\`), read when the
                # divergence gate does not restart: a chain whose draws still climb
                # has not reached the bulk of the posterior, and warm-up restarts
                # where it is, at most \`max_rising_restarts\` times. After that the
                # draws are returned and \`still_rising\` says so.
                log_density_rise = density_rise(rise_first, rise_second, n_draws, point.position)
                rising = (n_draws &gt;= 4) &amp; (log_density_rise &gt; max_log_density_rise)
                rising_gate = !gate &amp; rising &amp; (rising_restarts &lt; max_rising_restarts)
                if gate
                    gate_restarts += 1
                end
                if rising_gate
                    rising_restarts += 1
                end
                if gate | rising_gate
                    restart = true
                else
                    still_rising = rising
                    finished = true
                    phase = 4
                end
            end
            if !finished
                window_budget = 2 * window_budget
                thin = max(1, div(window_budget, recording_target))
                if restart
                    restart_epoch!()
                end
                # Online, the halo&#39;s sums cover one window.
                if online_halo
                    empty!(halo)
                end
                window_index += 1
                window_evaluations = 0
                if window_index &gt;= max_windows
                    phase = 5
                end
            end
            # The step size at the chain&#39;s last two window ends, after any restart:
            # what WarmupHMC publishes at a window boundary (\`_report_boundary!\`
            # with \`window=true\`), and what the quorum&#39;s early stop compares.
            # A chain that is to search (\`phase == 2\`) has the step size of this
            # end only when its search has run, at the start of its next round,
            # and the two move up there (\`search_stepsize!\`). Until then they are
            # those of the two window ends before. Moved up here, both would be
            # the step size before the restart once the chain has restarted
            # twice, and the judgment between the two rounds would leave the
            # chain out on one step size.
            previous_window_step = ifelse(phase == 2, previous_window_step, window_step)
            window_step = ifelse(phase == 2, window_step, step_size)
        end
    end

    # The round&#39;s draws join the chain&#39;s blocks once, here, and not where each
    # is recorded: under \`vmap\` that branch&#39;s outputs are selected whole at
    # every evaluation. A round holds draws of one epoch. A restart during the
    # round dropped that epoch, and the blocks are emptied instead.
    join_blocks!() = begin
        same_epoch = restarts == trace_epoch
        if (trace_count &gt; 0) | (!same_epoch &amp; (trace_start &gt; 0))
            (block_means, block_squares, block_range, density_means, density_squares, density_max) =
                stream_blocks(block_means, block_squares, block_range, density_means, density_squares,
                    density_max, draws, log_densities, trace_count, trace_start, n_draws, same_epoch)
        end
    end

    # The warm-up&#39;s work at the end of one NUTS transition (\`run_outer_iteration!\`):
    # its evaluation count, step-size adaptation or retained draw, and the
    # window&#39;s restart test and end.
    transition_end!() = begin
        evaluations += n_states
        window_evaluations += n_states
        if diverged
            warmup_divergences += 1
        end
        if epoch_transitions &gt; stepsize_adaptation_limit
            sampling_depths = count_depth(sampling_depths, depth)
        else
            warmup_depths = count_depth(warmup_depths, depth)
        end
        if epoch_transitions &lt; stepsize_adaptation_limit
            fit!(da, acceptance_rate)
            step_size = da.step
        elseif epoch_transitions == stepsize_adaptation_limit
            # With a limit of 1 there was no fit. Keep the search step even
            # though ifelse can evaluate the rule&#39;s average.
            step_size = ifelse(stepsize_adaptation_limit &gt; 1, da.average, step_size)
        else
            record_draw!()
        end
        if factor_metric === :reflections || factor_metric === :combined
            defer_window!()
        else
            finish_window!()
        end
    end

    transition_start!() = begin
        transitions += 1
        epoch_transitions += 1
        if adapt_centering
            centering_recorded = false
        end
        step_number = transitions + ifelse(stepsize_adaptation_limit &gt; 1, 0, restarts)
        key = transition_key(chain_key, step_number)
        begin_transition!()
        begin_doubling!()
        in_transition = true
    end

    # One gradient evaluation of this chain. A chain whose tree ended starts its
    # next transition, unless that transition would retain a draw the round&#39;s
    # trace cannot hold: one of another epoch, or one past its capacity.
    evaluation!() = begin
        if starting
            transition_start!()
        end
        if in_transition
            nuts_advance!()
            if !in_transition
                transition_end!()
            end
        end
    end

    round!() = begin
        trace_count = 0
        trace_epoch = restarts
        trace_start = draw_index
        trace_transition_start = transitions
        # A chain searches for a step size in its first round, and one whose step size no transition adapts
        # searches again in the round after each restart (\`restart_epoch!\`). The chain starts once, at the first
        # of these searches: a restart has counted itself before it leaves the chain to search. The search leaves
        # the point where the chain starts.
        if (phase == 2) &amp; !stopped
            search_stepsize!()
            if restarts == 0
                observe_chain_start!(; position=point.position)
            end
        end
        for _ in 1:segment_evaluations
            if factor_metric === :reflections || factor_metric === :combined
                if active &amp; !window_pending
                    evaluation!()
                end
            else
                if adapt_centering
                    if active &amp; !transport_pending
                        evaluation!()
                    end
                else
                    if active
                        evaluation!()
                    end
                end
            end
        end
        if factor_metric === :reflections || factor_metric === :combined
            if !window_pending
                join_blocks!()
            end
        else
            join_blocks!()
        end
    end
end

# Only a chain that fits reflections includes this piece. The extension
# builder reserves the fields of both branches before it specializes an
# update, so even guarded writes would take names away from observers
# of the original chain.
@kernel _whmc_reflection_window() = begin
    defer_window!() = begin
        window_pending = (draw_index &gt;= n_draws) | (window_evaluations &gt;= window_budget)
    end
    begin_move!() = begin
        # Row writes preserve the other rows. Start with defined local
        # buffers even for an empty or partially filled window.
        moved_positions = zero(halo_positions)
        moved_gradients = zero(halo_gradients)
    end
    store_moved!(index) = begin
        moved_positions[index, :] = moved_position
        moved_gradients[index, :] = moved_gradient
    end
    install_frame!() = begin
        diagonal_mass = next_diagonal
        reflections = next_reflections
        reflection_count = next_count
        reflection_variance = next_variance
        reflection_active = next_frame == 3
        if factor_metric === :combined
            pf_available = pf_active | pf_available
            pf_active = next_frame == 2
            pf_variance = next_pf
        end
    end

    # Window fitting runs in the chain&#39;s own step between rounds. Under vmap
    # a fit inside the evaluation loop would run for every leaf of the batch.
    propose!(positions, gradients) = begin
        if factor_metric === :combined
            (next_diagonal, next_variance, next_reflections, next_count, marginal, next_frame,
                improvement, next_pf) = frame_proposal(positions, gradients, halo.size, diagonal_mass,
                    reflection_active, reflections, reflection_count, reflection_variance,
                    pf_active, pf_available, pf_variance, pf_unit, pf_scale, pf_along, pf_across, pf_gain)
        else
            (next_diagonal, next_variance, next_reflections, next_count, marginal, next_frame,
                improvement) = frame_proposal(positions, gradients, halo.size, diagonal_mass,
                    reflection_active, reflections, reflection_count, reflection_variance)
        end
    end
    # Test the original proposal once, before a centring change can refit
    # the moved observations. The active diagonal still belongs to the old
    # window, even if the winning frame is another set of reflections.
    test_shape!() = begin
        variance_cond = marginal
        if (marginal &lt; variance_cond_target) &amp; (improvement &gt; 1)
            if factor_metric === :combined
                shape_evidence = shape_change(improvement, reflection_active, reflections,
                    reflection_count, reflection_variance, diagonal_mass, next_frame,
                    next_reflections, next_count, next_variance, next_diagonal, pf_active,
                    pf_variance, next_pf, pf_unit, pf_scale, pf_along, pf_across, pf_gain)
            else
                shape_evidence = shape_change(improvement, reflection_active, reflections,
                    reflection_count, reflection_variance, diagonal_mass, next_frame,
                    next_reflections, next_count, next_variance, next_diagonal)
            end
            variance_cond = max(marginal, shape_evidence)
        end
    end
    close_window!() = begin
        propose!(halo_positions, halo_gradients)
        finish_window!()
        if adapt_centering
            if transport_pending
                transport!()
            end
        end
        window_pending = false
        join_blocks!()
    end
end

# Per-transition keys and the halo&#39;s reservoir uniforms. Native keys are UInt64
# seeds mixed by SplitMix64; JAX keys are raw PRNG keys folded with the counter.
_whmc_transition_key(chain_key::UInt64, t) = _nuts_mix(chain_key + 0xd1b54a32d192ed03 * UInt64(t))
_whmc_halo_uniform(key::UInt64, leaf) = _nuts_uniform(_nuts_mix(key + 0x5851f42d4c957f2d) + UInt64(leaf))

# Replay: the chain key is a tape of every transition&#39;s variates (row t + 1 for
# transition t, row 1 for the step-size search), and a transition key is its row
# in NUTS&#39;s injected format plus the halo uniforms of its leaves. Where no
# transition adapts the step size, \`t\` is the number that the transition or
# the search takes (\`_whmc_chain\`), which counts the restarts too.
_whmc_replay_key(tapes, t) = (tapes[1][t + 1, :], tapes[2][t + 1, :], tapes[3][t + 1, :],
    tapes[4][t + 1, :], tapes[5][t + 1, :])
_whmc_replay_uniform(key, leaf) = key[5][leaf + 1]
_whmc_replay_momentum(key, position, inverse_mass) = (key[1] ./ sqrt.(inverse_mass), key)

# With a stream the transition&#39;s key is NUTS&#39;s (nuts_random.jl), and the halo&#39;s
# uniform of a state is purpose 4 under that key, at the state&#39;s counter.
@kernel _stream_halo_uniform(key, leaf) = begin
    uniform = random_uniform(random_fold(key, 4), leaf)
end
const _WHMC_STREAM_DRAWS = (; _NUTS_STREAM_DRAWS...,
    halo_uniform=_StreamDraw(_stream_halo_uniform, :uniform, T -&gt; (; key=Int64, leaf=Int)))

&quot;&quot;&quot;
    warmuphmc_randomness(mode=:native)

The warm-up&#39;s random bindings: NUTS&#39;s four, the per-transition keys and the
halo&#39;s reservoir uniforms. \`:native\` derives everything from a chain key (a
UInt64 seed natively, a JAX PRNG key in JAX). \`:replay\` reads pre-drawn variates
from a chain key that is a tape tuple (see [\`warmuphmc_replay_tapes\`](@ref)),
the same on both targets.

With \`:stream\` every draw is a kernel of the package, an equation over
ReactiveKernels&#39; counter-based draws, so the target is the only function of the
host that a round calls. The chain key is the \`Int64\` key of a stream
([\`random_stream\`](@ref)) on every target: build the prototype with an \`Int64\`
key, \`warmuphmc_prototype(T, d; key=0)\`, and give each chain its own,
\`warmuphmc_state(method, prototype; key=17, ...)\`. Each draw is named by its
transition, its purpose and its position under the chain&#39;s key, so compiled
Julia, the interpreter and JAX compute it from one definition. For \`Float64\`
the directions and the uniform numbers have the same bits on every target,
and the normal numbers agree to the last places. For \`Float32\` a chain in
Julia takes the 64-bit normal numbers rounded. Its choices of a leaf and of a
doubling compare the 64-bit uniform number, and the halo&#39;s choice of a leaf
compares that number rounded to the nearest \`Float32\`. A 32-bit JAX module
draws the uniform numbers cut to \`Float32\`, which decides a leaf and a
doubling as Julia does and can decide the halo&#39;s leaf differently, at most once
in 2^25 leaves. The draws are not those of \`:native\`.

\`fixed_dense_method\` takes two keys for a chain, \`key\` for its warm-up and
\`sampling_key\` for its draws. Transition \`t\` of either part draws under
\`random_fold(root, t)\` of its root, with \`t\` counted from 1, so the same
integer for both would give the draws the random numbers of the warm-up. Take
\`sampling_key = random_fold(key, 0)\`, which no transition of the warm-up
uses: \`fixed_dense_state(method, prototype; key=17, sampling_key=ReactiveKernels.random_fold(17, 0), ...)\`.
Python&#39;s \`rkm_warmuphmc.warmuphmc_state\` takes the same two keys, with
\`sampling_key=rkm_warmuphmc.stream_fold(17, 0)\`, and refuses a dense chain from
one key in every mode.
&quot;&quot;&quot;
function warmuphmc_randomness(mode=:native)
    mode === :stream &amp;&amp; return _WHMC_STREAM_DRAWS
    if mode === :native
        nuts = nuts_randomness(:native)
        key, uniform = (_whmc_transition_key, &quot;transition_key&quot;), (_whmc_halo_uniform, &quot;halo_uniform&quot;)
    elseif mode === :replay
        injected = nuts_randomness(:injected)
        nuts = (; momentum_and_tree=BlackBoxKernel(:momentum_and_tree; native=NativeBinding(_whmc_replay_momentum),
                jax=JAXBinding(&quot;rkm_warmuphmc&quot;, &quot;replay_momentum&quot;)),
            doubling=BlackBoxKernel(:doubling; native=injected.doubling.native,
                jax=JAXBinding(&quot;rkm_warmuphmc&quot;, &quot;replay_doubling&quot;)),
            injected.choose_leaf, injected.choose_doubling)
        key, uniform = (_whmc_replay_key, &quot;replay_transition_key&quot;), (_whmc_replay_uniform, &quot;replay_halo_uniform&quot;)
    else
        throw(ArgumentError(&quot;unknown warm-up randomness mode $mode&quot;))
    end
    (; nuts..., transition_key=BlackBoxKernel(:transition_key; native=NativeBinding(key[1]),
            jax=JAXBinding(&quot;rkm_warmuphmc&quot;, key[2])),
       halo_uniform=BlackBoxKernel(:halo_uniform; native=NativeBinding(uniform[1]),
            jax=JAXBinding(&quot;rkm_warmuphmc&quot;, uniform[2])))
end

function _whmc_depth(depth)
    limit = 8sizeof(Int) - 2
    depth isa Integer &amp;&amp; !(depth isa Bool) &amp;&amp; 1 &lt;= depth &lt;= limit ||
        throw(ArgumentError(&quot;max_tree_depth must be an integer in 1:$limit&quot;))
    Int(depth)
end

function _whmc_inputs(T, dimension, n_cells, position, inverse_mass, control)
    for (name, value, n) in ((:position, position, dimension),
            (:inverse_mass, inverse_mass, dimension), (:control, control, n_cells))
        value isa AbstractVector &amp;&amp; length(value) == n ||
            throw(DimensionMismatch(&quot;$name must be a vector of length $n&quot;))
    end
    mass = collect(T, inverse_mass)
    all(x -&gt; isfinite(x) &amp;&amp; x &gt; 0, mass) ||
        throw(ArgumentError(&quot;inverse_mass must be positive and finite in $T&quot;))
    (; position=collect(T, position), inverse_mass=mass, control=collect(T, control))
end

&quot;&quot;&quot;
    warmuphmc_replay_tapes(rng, T, dimension, transitions; max_tree_depth=10)

Variates for \`transitions\` transitions and the step-size search: standard
normal momenta (divided by the current metric&#39;s \`sqrt.(inverse_mass)\` when
drawn), direction bits, NUTS&#39;s leaf and doubling uniforms and the
halo&#39;s uniforms. Use with \`warmuphmc_randomness(:replay)\`. The same positive
integer depth as in \`warmuphmc_prototype\` is required.

A chain with a \`stepsize_adaptation_limit\` of 0 or 1 searches again after each
restart, and each of these searches takes a row between those of the
transitions ([\`warmuphmc_prototype\`](@ref)). Give \`transitions\` as the number
of transitions plus the number of restarts there.
&quot;&quot;&quot;
function warmuphmc_replay_tapes(rng, ::Type{T}, dimension, transitions; max_tree_depth=10) where {T}
    D = _whmc_depth(max_tree_depth)
    n = transitions + 1
    (randn(rng, T, n, dimension), rand(rng, Bool, n, D), rand(rng, T, n, (1 &lt;&lt; D) - 1),
     rand(rng, T, n, D), rand(rng, T, n, 1 &lt;&lt; D))
end

# Settings with WarmupHMC&#39;s defaults (\`adaptive_warmup_mcmc\` and DynamicHMC&#39;s
# \`InitialStepsizeSearch\` and \`DualAveraging\`).
const WARMUPHMC_DEFAULTS = (; n_draws=1000, n_evaluations=1000, recording_target=1000,
    stepsize_adaptation_limit=50, target_acceptance_rate=0.8, max_tree_depth=10,
    variance_cond_target=2.0, max_divergent_fraction=0.5, max_log_density_rise=50.0,
    centering_restart_gap=0.1, max_windows=16, segment_evaluations=256, segment_length=128)

# The declaration belongs to the prototype alone. Its name is already
# bound to the proposal kernel on a chain that fits reflections. At cap
# zero an observer may use that name and even supply an entire set of
# inputs with the names, types and sizes of a reflection frame.
struct _WhmcFrameProposal
    cap::Int
end

&quot;&quot;&quot;
    warmuphmc_prototype(T, dimension; n_cells=0, kwargs...)

Fixed-shape exemplars of one chain&#39;s state, with WarmupHMC&#39;s defaults for every
setting not given. One quorum round is \`segment_evaluations\` gradient
evaluations of every chain; \`segment_length\` draws bound a round&#39;s streamed
trace (a chain waits for the next round rather than overfill it).

\`max_tree_depth\` must be an integer in \`1:(8sizeof(Int) - 2)\`. Position and
diagonal inverse mass each need one entry per coordinate, and \`control\` needs
one entry per centring cell. All three are vectors. The inverse mass must be
positive and finite after conversion to \`T\`.

\`metric=:diagonal\` starts with the diagonal alone. A prototype with \`metric=:pathfinder\`
also holds the winning Gaussian&#39;s factor, with six pairs. Give [\`warmuphmc_state\`](@ref)
the complete result of [\`pathfinder_start_method\`](@ref) built with that metric.
While the factor C is active, an observer reads \`momentum\` in the factor&#39;s
coordinates (w = Cᵀp). With m the diagonal in those coordinates, the energy
uses wᵀ diag(m) w / 2. The observer&#39;s \`velocity\` is C (m .* w) in the position
coordinates, and \`gradient\` is the gradient there.

With the default \`max_reflections=0\`, the factor is the metric until the chain&#39;s first restart, and the diagonal that the
restart refits is the metric after it. A chain that never restarts keeps the factor
for its draws. \`pf_active\` in the state says which of the two the chain uses. The test
at a window&#39;s end compares the window with the diagonal, also while the factor is the
metric, so a restart can replace a factor that was the better metric. Dual averaging
goes on from the step size that it found under the factor, so the first transitions
after that restart may be poor.

Take the factor for a target with a few long directions, not everywhere. Three Gaussians
in 50 coordinates, 20 chains of 1,000 draws each, against the diagonal:

- Every pair correlated by 0.95: the worst direction had over 1,000 effective draws in
  19 chains, and 1 to 13 with the diagonal.
- Neighbours correlated by 0.95: no gain was shown. Nearly every chain restarted after its
  first window and went on with the diagonal.
- Independent coordinates with scales from 0.1 to 10: every chain restarted, and an
  effective draw cost about 3 percent more gradients.

Set \`max_reflections=16\` to add WarmupHMC&#39;s \`:adaptive\` frame at window ends.
Any integer from 1 through 16 bounds the number of Householder reflections.
Use \`metric=:pathfinder, max_reflections=16\` for all three candidates. A start
that fell back to the diagonal has no Pathfinder factor to offer.
The prototype records the positive cap in a \`frame_proposal\` declaration.
It is a setting for building the method and takes no space in a chain&#39;s state.

Each chain tests the marginal scales in its active frame. On restart it fits
scales in each candidate&#39;s own coordinates. It takes the whole frame with the
smallest mean product of position and gradient standard deviations. A change
of centring moves the observations before this refit. \`reflection_active\`
says whether the chain uses the fitted frame. \`reflection_count\` counts the
fitted columns even when a different frame won.

When the marginal scales fit, a better frame can still trigger a restart.
Both its score improvement and the estimated condition number of the change
of scale must reach \`variance_cond_target\`. An adaptive fit that improves the
mean by a factor above 1.1 may also use its improvement in the worst score.
For old scale A and proposed scale B the estimate multiplies the largest
singular values of A⁻¹B and B⁻¹A. Each comes from a library eigensolver on
the corresponding normal operator, with relative residual at most
\`sqrt(eps(T))\`. Failure of either check supplies no shape evidence. The
fixed start can miss a leading direction. WarmupHMC uses the same start
with a different iteration and stopping rule, so decisions can differ.

With reflections, the spread is computed from differences to the first
observation. Near the resolution of a coordinate, WarmupHMC&#39;s running mean
can round back to the first observation and change the restart decision.
For example, let \`a = 2.0^40\` and \`u = eps(a)\`. For positions \`[a, a+u, a+u]\`
and gradients \`[0, -u/3, -u/3]\`, the sample spread of the stored positions is
\`u/√3\`. With unit mass and a second axis of unit scale, the condition here
is \`√3\`. WarmupHMC gets spread \`u\` and condition \`√(3√3)\`. At a threshold
of 2 this chain continues and WarmupHMC restarts.

For dimension d and window capacity n, the ring holds \`2 × n × d\` numbers per chain.
An adaptive centring already has this ring. The reflection vectors and their
variances add d × (max_reflections + 1) numbers. The scratch for fitting
includes the rotated window, centered observations and a thin library SVD.
Its space is O(d n) at fixed reflection cap, separate from the carried state.
The library computes all thin singular vectors where WarmupHMC 0.3.64 can
use a truncated decomposition. We test up to ten directions and skip singular
values indistinguishable from zero at the working precision. Tied singular
values can give different directions on different devices.

For an adaptive level frame, \`n_cells=length(k.indices)\` counts all cells and
\`n_states=length(k.level.effect)\` counts the trailing walk states. Pass
\`indices=k.indices, control=k.initial_control\`. The prototype appends one phi
per state, initially 1-c, unless supplied explicitly after the c vector.

\`halo=:online\` keeps no halo rows: running sums of the leaves picked in the
current window, which restart at every window end, so a chain&#39;s state stays
O(dimension). \`halo=:ring\` keeps WarmupHMC&#39;s halo: the last \`recording_target\`
picked leaves, two \`recording_target × dimension\` matrices per chain. Both pick
the same leaves; the statistics differ from WarmupHMC&#39;s only when a window picks
more or fewer than \`recording_target\`. The default is \`:online\`. A positive
\`max_reflections\` or \`centering=:adapt\` selects and requires \`:ring\`.

\`stepsize_adaptation_limit\` (50) is the number of the transition, counted from
each restart, at whose end the chain fixes its step size. The transitions
before it adapt, so a limit of \`L\` gives \`max(L - 1, 0)\` updates in an epoch
that reaches the limit. The first update has weight one. With a limit of 2
the chain keeps that first proposal. With the default limit it averages
49 proposals on the log scale (see [\`dual_averaging_update\`](@ref)).

A limit of 0 or 1 adapts no step size, and the chain samples with one that
passed the test of its search, which is WarmupHMC&#39;s rule from 0.3.61. Where the
search halved, that is its result. Where it doubled, its result is the first
step size to fail, and the chain takes half of it.

Such a chain searches again after each restart, at the point where it is and
under the metric of the restart, because the step size of a window belongs to
that window&#39;s metric. What this means for a caller:

- The search runs at the start of the chain&#39;s next round. Until then the chain
  evaluates nothing and its \`phase\` is 2 (\`&quot;initializing&quot;\`), which up to 0.1.96
  only a new chain had. A chain that is left out before its search does not
  search and keeps that phase.
- Each search tries the initial step once, then makes up to \`max_search_iterations\`
  further trials. Only those further trials count toward \`search_iterations\`.
  If the search never crosses the threshold, the chain ends as \`&quot;exhausted&quot;\`.
- \`initial_step\` is the step size that the latest search gave.
- The step sizes of the chain&#39;s last two window ends, which the judgment of
  collapsed step sizes compares, move up when that search has run: to its step
  size and the one of the window end before, as WarmupHMC publishes them.
  Between the round of the restart and the round of the search the chain shows
  the two of before.
- The trials of a search are no evaluations of the chain&#39;s count, after a
  restart as for a new chain.
- Each search draws one momentum under a number of its own. At these limits a
  transition or a search takes the number \`transitions + restarts\`, where a
  chain that adapts gives transition \`t\` the number \`t\`. The tapes of
  \`warmuphmc_randomness(:replay)\` then need a row for every search as well
  ([\`warmuphmc_replay_tapes\`](@ref)).

Up to 0.1.96 a chain sampled at these limits with a step size of 1, with 1
from its second transition on and with 0 from its first restart on, and with 0
a chain that never restarted kept the step size of its search, the first to
fail where the search doubled. WarmupHMC did the same up to 0.3.60, and
changed both limits in 0.3.61 (its commit \`52db9d9\`).

\`max_log_density_rise\` (50) sets the rising log-density gate. The gate is read
when a chain has its \`n_draws\` draws, if these are four or more and the
divergence gate does not restart the chain. The chain then restarts its
warm-up where it is when the log density of the draws rises by more than this
from the mean of their first half to the mean of their second, in units of
\`sqrt(dimension / 2)\`. It does so at most twice. After that it returns its
draws, and its state says \`still_rising\`. \`Inf\` switches the gate off.

\`centering_restart_gap\` (0.1) sets the centring part of the restart test under
\`centering=:adapt\`. A window whose scales fit restarts anyway when the control
of a pair cell scores worse than the cell&#39;s best candidate by more than this.
The score is the correlation of position and gradient that the selection reads.
A cell is tested only while its control is one of the eleven candidates
\`0:0.1:1\` and that candidate has a finite score: a cell that starts at
\`control=[0.55]\` is not tested until a restart has selected a candidate for
it. The window that returns the draws is not tested. \`Inf\` switches the test
off.

\`step_size_rule\` is the step-size rule of [\`warmuphmc_method\`](@ref), where the chain holds another one
than dual averaging. The prototype carries the rule&#39;s inputs, other than \`target\` and what the chain
offers it, as \`da_&lt;name&gt;\`. \`step_size_start\` gives their start by the rule&#39;s own names, as in
\`step_size_start=(; log_step=0.0, told=0)\`. With the standard rule it changes a start value and no
name.

\`data\` is a named tuple of the model&#39;s data, for a target that reads them
([\`warmuphmc_method\`](@ref)). It is the last field of the prototype and an example: a chain&#39;s state is
made from a prototype with the data of its fit, as in \`merge(prototype, (; data=other))\`, whose arrays
may have other lengths. Names, types and numbers of axes are those of the example, and
[\`warmuphmc_state\`](@ref) refuses other ones by the name of the entry. Without \`data\` the prototype has
no such field.
&quot;&quot;&quot;
function warmuphmc_prototype(::Type{T}, dimension::Integer; n_cells::Integer=0, key=UInt64(0),
        metric::Symbol=:diagonal, max_reflections::Integer=0,
        chain_key=key,
        position=zeros(T, dimension), inverse_mass=ones(T, dimension), control=zeros(T, n_cells),
        n_draws=WARMUPHMC_DEFAULTS.n_draws, n_evaluations=WARMUPHMC_DEFAULTS.n_evaluations,
        recording_target=WARMUPHMC_DEFAULTS.recording_target,
        stepsize_adaptation_limit=WARMUPHMC_DEFAULTS.stepsize_adaptation_limit,
        target_acceptance_rate=WARMUPHMC_DEFAULTS.target_acceptance_rate,
        max_tree_depth=WARMUPHMC_DEFAULTS.max_tree_depth,
        variance_cond_target=WARMUPHMC_DEFAULTS.variance_cond_target,
        max_divergent_fraction=WARMUPHMC_DEFAULTS.max_divergent_fraction,
        max_log_density_rise=WARMUPHMC_DEFAULTS.max_log_density_rise,
        centering_restart_gap=WARMUPHMC_DEFAULTS.centering_restart_gap,
        max_windows=WARMUPHMC_DEFAULTS.max_windows,
        segment_evaluations=WARMUPHMC_DEFAULTS.segment_evaluations,
        segment_length=WARMUPHMC_DEFAULTS.segment_length, centering::Symbol=:fixed,
        halo::Symbol=(centering === :adapt || max_reflections &gt; 0 ? :ring : :online),
        indices=Int[], n_states::Integer=0, record_leaves::Bool=false,
        step_size_rule=dual_averaging, step_size_start=nothing,
        data::Union{Nothing,NamedTuple}=nothing) where {T&lt;:AbstractFloat}
    D = _whmc_depth(max_tree_depth)
    # What the chain carries for its step-size rule, under the rule&#39;s own names
    # (\`da_mu\`). Another rule comes with its own start.
    # A start given for the standard rule changes its values and none of its names.
    da_start = something(step_size_start, (;))
    step_size_rule === dual_averaging &amp;&amp; (da_start = merge(
        (; NamedTuple{(:gamma, :kappa, :t0)}(dual_averaging_settings(T))..., _dual_averaging_fields(T)...), da_start))
    da = _held_slots(:da, _check_held(step_size_rule, _STEP_SIZE_RULE, &quot;step-size rule&quot;), da_start,
        _held_given(_STEP_SIZE_RULE))
    d = Int(dimension)
    d &gt; 0 || throw(ArgumentError(&quot;the warm-up needs a nonempty position&quot;))
    factor = _pf_enabled(metric) ? (; _pf_initial(T, d, 6)..., pf_variance=ones(T, d)) : (;)
    0 &lt;= max_reflections &lt;= 16 || throw(ArgumentError(&quot;max_reflections must lie in 0:16&quot;))
    if max_reflections &gt; 0
        halo === :ring || throw(ArgumentError(&quot;reflection fitting needs the window&#39;s positions and gradients, halo=:ring&quot;))
        proposal = _WhmcFrameProposal(Int(max_reflections))
        factor = (; factor..., frame_proposal=proposal, reflections=zeros(T, d, proposal.cap), reflection_count=0,
            reflection_active=false, reflection_variance=ones(T, d), window_pending=false,
            (metric === :pathfinder ? (; pf_available=false) : (;))...)
    end
    0 &lt;= n_states &lt;= n_cells || throw(ArgumentError(&quot;invalid number of chain states&quot;))
    n_states == 0 || centering === :adapt || throw(ArgumentError(&quot;independent shares need adaptive centering&quot;))
    if n_states &gt; 0 &amp;&amp; length(control) == n_cells
        control = vcat(control, 1 .- control[end-n_states+1:end])
    end
    inputs = _whmc_inputs(T, d, n_cells + n_states, position, inverse_mass, control)
    segment_length &gt;= 1 &amp;&amp; segment_evaluations &gt;= 1 || throw(ArgumentError(&quot;rounds need evaluations and trace room&quot;))
    n_draws &gt;= 0 &amp;&amp; n_evaluations &gt;= 1 &amp;&amp; recording_target &gt;= 1 &amp;&amp; max_windows &gt;= 1 ||
        throw(ArgumentError(&quot;invalid warm-up counts&quot;))
    0 &lt; target_acceptance_rate &lt; 1 || throw(ArgumentError(&quot;target_acceptance_rate must lie in (0, 1)&quot;))
    0 &lt;= max_divergent_fraction &lt;= 1 || throw(ArgumentError(&quot;max_divergent_fraction must lie in [0, 1]&quot;))
    max_log_density_rise &gt; 0 || throw(ArgumentError(
        &quot;max_log_density_rise must be positive, in units of sqrt(dimension / 2); Inf switches the rising log-density gate off&quot;))
    centering_restart_gap &gt; 0 || throw(ArgumentError(
        &quot;centering_restart_gap must be positive, a difference of two candidate losses; Inf switches the centring restart test off&quot;))
    variance_cond_target &gt;= 1 || throw(ArgumentError(&quot;variance_cond_target must be at least 1&quot;))
    halo in (:ring, :online) || throw(ArgumentError(&quot;halo must be :ring or :online&quot;))
    centering in (:fixed, :adapt) || throw(ArgumentError(&quot;centering must be :fixed or :adapt&quot;))
    if centering === :adapt
        n_cells &gt; 0 || throw(ArgumentError(&quot;centring adaptation needs centring cells&quot;))
        length(indices) == n_cells || throw(DimensionMismatch(&quot;one coordinate index per centring cell&quot;))
        halo === :ring || throw(ArgumentError(
            &quot;the online halo keeps no rows to move into a new centring frame; adapt centring with halo=:ring&quot;))
    end
    S, R = Int(segment_length), Int(recording_target)
    vec() = zeros(T, d)
    # The online halo stores no rows; its one-row ring is never read.
    rows = halo === :ring ? R : 1
    online = halo === :online ? (; halo_block_q=vec(), halo_block_g=vec()) : (;)
    # WarmupHMC&#39;s candidate grid, 0.0:0.1:1.0, per cell; moments as \`_score_leaf\`&#39;s.
    adapt = centering === :adapt ? (; centering_acc=zeros(T, (n_cells - n_states) * 11, 8),
        centering_candidates=T.(collect(0.0:0.1:1.0)), centering_indices=Int.(collect(indices)[1:n_cells-n_states]),
        centering_recorded=false, transport_pending=false, pending_control=copy(inputs.control),
        centering_updates=0, centering_rejections=0, roundtrip_tolerance=sqrt(eps(T)),
        centering_restart_gap=T(centering_restart_gap), candidate_tolerance=T(1e-12),
        centering_gap=zero(T), centering_restarts=0) : (;)
    # The names in \`da.settings\` and \`da.fields\` are known only when this runs, and a \`merge\` of two
    # such records has a type the compiler does not know. So the record ends after the second of them,
    # with its type stated, and the rest begins with it: no \`merge\` here has a first value of unknown
    # type. Such a call is one that a method of another package for a type of its own could take, and
    # loading that package would drop this function&#39;s compiled code from the image. The names and
    # their order are those of the one record.
    head = (; control=inputs.control, inverse_mass=inputs.inverse_mass, key, chain_key, step_size=one(T),
       max_depth=D, divergence_threshold=T(1000), position=inputs.position,
       phase=2, segment_evaluations=Int(segment_evaluations), segment_length=S, in_transition=false,
       warmup_depths=zeros(Int, D + 1), sampling_depths=zeros(Int, D + 1), n_draws=Int(n_draws), stepsize_adaptation_limit=Int(stepsize_adaptation_limit),
       recording_target=R, variance_cond_target=T(variance_cond_target),
       max_divergent_fraction=T(max_divergent_fraction), max_gate_restarts=2, max_windows=Int(max_windows),
       max_log_density_rise=T(max_log_density_rise), max_rising_restarts=2, rising_restarts=0,
       still_rising=false, rise_first=zero(T), rise_second=zero(T), log_density_rise=zero(T),
       target_acceptance=T(target_acceptance_rate), da.settings...,
       initial_step_size=T(0.1), log_acceptance_threshold=T(log(0.8)), max_search_iterations=400, search_iterations=0,
       good_leaf_threshold=T(log(1e-2)),
       da.fields...)::NamedTuple
    (; head..., factor...,
       epoch_transitions=0, window_evaluations=0, window_budget=Int(n_evaluations),
       thin=max(1, div(Int(n_evaluations), R)), window_index=0, transitions=0, evaluations=0,
       restart=false, restarts=0, gate_restarts=0, warmup_divergences=0, sampling_divergences=0,
       draw_index=0, variance_cond=T(Inf),
       halo_positions=zeros(T, rows, d), halo_gradients=zeros(T, rows, d), online..., adapt...,
       halo_size=0, halo_slot=1,
       halo_inner=0, halo_triggered=false, halo_written=false, halo_shift_q=vec(), halo_shift_g=vec(),
       halo_sum_q=vec(), halo_sum_qq=vec(), halo_sum_g=vec(), halo_sum_gg=vec(),
       halo_above_g=zeros(Int, d), halo_below_g=zeros(Int, d),
       draws=zeros(T, d, S),
       log_densities=zeros(T, S), _stream_initial(T, d, S)..., _score_initial(T, d)...,
       window_step=T(NaN), previous_window_step=T(NaN),
       initial_step=zero(T), verdict=T[0, NaN, NaN, NaN],
       (record_leaves ? (; leaf_positions=zeros(T, 1 &lt;&lt; D, d), leaf_gradients=zeros(T, 1 &lt;&lt; D, d),
           energy_errors=zeros(T, 1 &lt;&lt; D), leaf_weights=zeros(T, 1 &lt;&lt; D)) : (;))...,
       # Last, because the precision of a method is that of the first number of its prototype, and the data
       # may have another one.
       (isnothing(data) ? (;) : (; data))...)
end

&quot;&quot;&quot;
    warmuphmc_halo(prototype)

The halo a [\`warmuphmc_prototype\`](@ref) was built for: \`:ring\` or \`:online\`.
&quot;&quot;&quot;
warmuphmc_halo(prototype::NamedTuple) = haskey(prototype, :halo_block_q) ? :online : :ring

&quot;&quot;&quot;
    warmuphmc_centering(prototype)

Whether a [\`warmuphmc_prototype\`](@ref) keeps its centring controls (\`:fixed\`)
or adapts them from WarmupHMC&#39;s online leaf evidence (\`:adapt\`).
&quot;&quot;&quot;
warmuphmc_centering(prototype::NamedTuple) = haskey(prototype, :centering_acc) ? :adapt : :fixed

function _whmc_reflection_cap(p)
    proposal = get(p, :frame_proposal, nothing)
    proposal isa _WhmcFrameProposal || return 0
    T, d = eltype(p.position), length(p.position)
    cap = proposal.cap
    1 &lt;= cap &lt;= 16 &amp;&amp; warmuphmc_halo(p) === :ring &amp;&amp;
        get(p, :reflections, nothing) isa AbstractMatrix{T} &amp;&amp; size(p.reflections) == (d, cap) &amp;&amp;
        get(p, :reflection_variance, nothing) isa AbstractVector{T} &amp;&amp; length(p.reflection_variance) == d &amp;&amp;
        get(p, :reflection_count, nothing) isa Int &amp;&amp; 0 &lt;= p.reflection_count &lt;= cap &amp;&amp;
        get(p, :reflection_active, nothing) isa Bool &amp;&amp; get(p, :window_pending, nothing) isa Bool &amp;&amp;
        (_pf_metric_of(p) === :diagonal || get(p, :pf_available, nothing) isa Bool) ||
        throw(ArgumentError(&quot;the prototype lacks the reflection frame for $d coordinates and max_reflections=$cap&quot;))
    cap
end

# A prototype&#39;s settings as an exported bundle records them in \`export.json\`,
# where \`WarmupHMCBundle\` reads them (\`python/rkm_bundle.py\`). The two
# thresholds of the later rules can be \`Inf\`, which JSON has no number for:
# they are written as the state&#39;s floats are (\`_whmc_json_float\`).
# \`centering_restart_gap\` belongs to a prototype that adapts its centring.
_warmuphmc_settings(prototype::NamedTuple) = (; (n =&gt; getproperty(prototype, n) for n in (:n_draws,
        :segment_evaluations, :segment_length, :recording_target, :stepsize_adaptation_limit, :target_acceptance,
        :max_depth, :variance_cond_target, :max_divergent_fraction, :max_windows, :window_budget))...,
    halo=String(warmuphmc_halo(prototype)), centering=String(warmuphmc_centering(prototype)),
    max_log_density_rise=_whmc_json_float(prototype.max_log_density_rise),
    (_pf_metric_of(prototype) === :pathfinder ? (; metric=&quot;pathfinder&quot;) : (;))...,
    (_whmc_reflection_cap(prototype) &gt; 0 ? (; max_reflections=prototype.frame_proposal.cap) : (;))...,
    (haskey(prototype, :centering_restart_gap) ?
        (; centering_restart_gap=_whmc_json_float(prototype.centering_restart_gap)) : (;))...)

# Layouts of the keys NUTS derives from a transition key.
_whmc_key_hints(key::Union{UInt64,Int64}) = (; tree_key=key, subtree_key=key, choice_key=key)
_whmc_key_hints(key::Tuple) = (; tree_key=key, subtree_key=(key[3], 0), choice_key=zero(eltype(key[4])))

# Every transition takes a row of each replay tape. The tree keeps the
# whole key, and a subtree keeps the third field with a scalar offset.
function _whmc_key_axes!(ctx, key)
    key isa Tuple || return
    _declare_axes!(ctx, :tree_key) do path, i, n
        _EntrySize(_EntryPath(:key, path.fields, path.places), i, n)
    end
    _declare_axes!(ctx, :subtree_key) do path, i, n
        _EntrySize(_EntryPath(:key, (3,), (3,)), i, n)
    end
end

function _whmc_axes!(ctx, prototype, hints, groups)
    _whmc_key_axes!(ctx, prototype.key)
    # Phase vectors, halo changes and the model frame all have one value per
    # coordinate. The mass report and chain summary have fixed field counts.
    other = (:mass, :summary, :refit_control, :trial_control, :leaf_location, :leaf_log_scale)
    _coordinate_axes!(ctx, filter(n -&gt; hints[n] isa AbstractVector &amp;&amp; n ∉ other, keys(hints)))
    _declare_axes!((_,i,n) -&gt; 3, ctx, :mass)
    _declare_axes!((_,i,n) -&gt; 9, ctx, :summary)
    haskey(hints, :leaf_location) || return
    cells = _EntrySize(_root_path(:control), 1, length(prototype.control))
    for field in (:leaf_location, :leaf_log_scale)
        _declare_axes!((_,i,n) -&gt; iszero(groups) ? cells : _axis_calculation(:-, cells, groups), ctx, field)
    end
    haskey(hints, :trial_terms) || return
    _coordinate_axes!(ctx, (:refit_control, :trial_control), :control)
    # The number of groups belongs to the centring map of this method.
    d = _EntrySize(_root_path(:position), 1, length(prototype.position))
    for (field, axes) in pairs((; chain_regression=(groups, 8), chain_scores=(11groups, 8),
                                 trial_terms=(d, 4), trial_moments=(d, 5)))
        _declare_axes!((_,i,n) -&gt; axes[i], ctx, field)
    end
end

# The random bindings of a warm-up, each draw of a stream typed for the chain.
# A stream&#39;s key is an \`Int64\`, and no other mode reads one.
function _whmc_randomness(randomness::NamedTuple, prototype::NamedTuple)
    if _draws_from_stream(randomness)
        prototype.key isa Int64 || throw(ArgumentError(
            &quot;the draws of \`warmuphmc_randomness(:stream)\` read an \`Int64\` key, and the prototype&#39;s key is a &quot; *
            &quot;$(typeof(prototype.key)): build the prototype with \`key=0\`&quot;))
    elseif prototype.key isa Int64
        throw(ArgumentError(&quot;the prototype&#39;s key is an \`Int64\`, the key of a stream: pass &quot; *
            &quot;\`randomness=warmuphmc_randomness(:stream)\`, or build the prototype without \`key\`&quot;))
    end
    _typed_randomness(randomness, eltype(prototype.position))
end
# A chain&#39;s root key as its prototype holds it: a stream&#39;s key is the \`Int64\`
# with the bits of the integer given, as \`random_stream\` reads it, and nothing
# but an integer is one.
_whmc_root_key(::Int64, key::Integer) = key % Int64
_whmc_root_key(::Int64, key) = throw(ArgumentError(
    &quot;a chain that draws from a stream (\`warmuphmc_randomness(:stream)\`) takes an integer for a key, and the one &quot; *
    &quot;given is a $(typeof(key)): pass an integer, as in \`key=17\`&quot;))
_whmc_root_key(_, key) = key

# What an answer of the frame says of a call&#39;s target, from whether the caller
# gave \`value_and_gradient\` and whether they gave \`logdensity\`. The frame is
# checked before the target, so a call can have neither or both.
# - \`keyword\` is the target in the call that an answer shows: the keyword that
#   the caller gave, \`logdensity\` where they gave both, and
#   \`value_and_gradient\` where they gave neither.
# - \`density\` says that the call shown has a log density, which needs its
#   backend with every prototype.
# - \`owed\` is a sentence for a call that the method refuses for its target
#   next. It says what that refusal says, and it names the call that was
#   refused: an answer may show a call with a target just before the sentence,
#   and &quot;this call&quot; would read as the call shown.
function _frame_target(gradient_given::Bool, density_given::Bool)
    owed = gradient_given != density_given ? &quot;&quot; :
        &quot;. Give \`warmuphmc_method\` its target as \`value_and_gradient\` or as \`logdensity\`, &quot; *
        (density_given ? &quot;and not as both&quot; : &quot;and the call that was refused has neither&quot;)
    (; keyword=density_given ? &quot;logdensity&quot; : &quot;value_and_gradient&quot;, density=density_given, owed)
end
# The target and the prototype in the call for a prototype that does not adapt.
# A log density brings its backend there, and \`_density_backend\` is what an
# answer says of it after \`lead\`.
_frame_free(target) = target.density ? &quot;logdensity, ad_backend, prototype&quot; : &quot;value_and_gradient, prototype&quot;
_density_backend(target, lead) = target.density ?
    &quot;$lead \`ad_backend\` the backend that differentiates the log density, $_BACKEND_LOADED&quot; : &quot;&quot;
# The call for a prototype without centring cells, which takes neither a frame
# nor a map.
_cell_free_call(target) = &quot;\`warmuphmc_method(; $(_frame_free(target)))\`&quot; * _density_backend(target, &quot;, with&quot;) *
    target.owed

# The call that builds a method for a prototype, in the answer for a keyword
# that the frame replaced. Each kind of prototype has its own: one that adapts
# its centring takes the frame and a backend and no \`to_model\`, one with fixed
# controls takes the frame&#39;s map alone, and one without centring cells takes
# neither. The call has the target that the caller gave (\`_frame_target\`), and
# with a log density its backend.
function _warmuphmc_frame_call(prototype, to_model, target)
    returned = &quot;with \`k\` what \`centering_kernels\` or \`brm_centering_kernels\` returns&quot;
    if warmuphmc_centering(prototype) === :adapt
        replaced = isnothing(to_model) ? &quot;&quot; : &quot;, in place of \`to_model\` too&quot;
        differentiated = target.density ? &quot;the log density and the frame&#39;s maps&quot; : &quot;the frame&#39;s maps&quot;
        return &quot;Give the centring frame as one argument$replaced: &quot; *
            &quot;\`warmuphmc_method(; $(target.keyword), prototype, centering=k, ad_backend)\`, $returned, and &quot; *
            &quot;\`ad_backend\` the backend that differentiates $differentiated, $_BACKEND_LOADED&quot; * target.owed
    end
    isempty(prototype.control) &amp;&amp; return &quot;The prototype has no centring cells, so the method takes no frame: &quot; *
        _cell_free_call(target)
    &quot;The prototype&#39;s centring is fixed, so the method takes the frame&#39;s map alone: &quot; *
        &quot;\`warmuphmc_method(; $(_frame_free(target)), to_model=k.map)\`, $returned&quot; *
        _density_backend(target, &quot;, and&quot;) * target.owed
end

# The centring frame of an adaptive warm-up, checked: what \`centering_kernels\`
# or \`brm_centering_kernels\` returns, or a named tuple of the same kernels. A
# fixed prototype has its map only. \`retired\` are keywords the method does not
# take; the four the frame replaced are answered with the new spelling. A
# caller who writes what an answer shows gets a method, and not the next
# refusal: the answer is chosen by the prototype&#39;s kind, a prototype that
# adapts its centring is told of \`ad_backend\` and of what the backend needs
# loaded, and a caller who passed \`to_model\` is told that the frame takes its
# place. \`target\` is what the answers say of the call&#39;s target
# (\`_frame_target\`): a caller who gave \`logdensity\` is not shown
# \`value_and_gradient\`, which they do not have.
function _warmuphmc_frame(prototype, to_model, centering, retired, target)
    for name in keys(retired)
        name in (:from_model, :geometry, :level, :score) &amp;&amp; throw(ArgumentError(
            &quot;warmuphmc_method no longer takes \`$name\`. &quot; * _warmuphmc_frame_call(prototype, to_model, target)))
        throw(ArgumentError(&quot;warmuphmc_method has no keyword \`$name\`&quot;))
    end
    if warmuphmc_centering(prototype) !== :adapt
        # A prototype without centring cells takes no map either: the method refuses \`to_model\` for it.
        isnothing(centering) || throw(ArgumentError(isempty(prototype.control) ?
            &quot;the prototype has no centring cells, so the method takes neither \`centering\` nor \`to_model\`: &quot; *
            _cell_free_call(target) :
            &quot;the prototype&#39;s centring is fixed: pass the frame&#39;s map as \`to_model=k.map\`, and no \`centering\`&quot;))
        return (; to_model, from_model=nothing, geometry=nothing, score=nothing, level=nothing)
    end
    isnothing(centering) &amp;&amp; throw(ArgumentError(
        &quot;the prototype adapts its centring: pass its frame as \`centering=k\`&quot; *
        (isnothing(to_model) ? &quot;&quot; : &quot; in place of \`to_model\`&quot;) * &quot;, with \`k\` what &quot; *
        &quot;\`centering_kernels\` or \`brm_centering_kernels\` returns, and the backend that differentiates &quot; *
        (target.density ? &quot;the log density and &quot; : &quot;&quot;) *
        &quot;the frame&#39;s maps as \`ad_backend\`, $_BACKEND_LOADED&quot; * target.owed))
    isnothing(to_model) || throw(ArgumentError(
        &quot;with \`centering=k\` the map is the frame&#39;s \`k.map\`: leave \`to_model\` out&quot;))
    haskey(centering, :score) || throw(ArgumentError(
        &quot;the centring frame has no field \`score\`, its leaf score where a block has more than one &quot; *
        &quot;cell or a cell is an HSGP weight. Write \`score=nothing\` if every block has one cell and &quot; *
        &quot;none is an HSGP weight&quot;))
    for name in (:map, :from_model, :geometry)
        get(centering, name, nothing) isa PureKernel || throw(ArgumentError(
            &quot;the centring frame needs the kernel \`$name\`&quot;))
    end
    centering.score isa Union{Nothing,PureKernel} || throw(ArgumentError(
        &quot;the centring frame&#39;s \`score\` is a kernel or \`nothing\`&quot;))
    # A level frame without states adapts its pairs only.
    level = get(centering, :level, nothing)
    (; to_model=centering.map, centering.from_model, centering.geometry, centering.score,
       level=isnothing(level) || isempty(level.effect) ? nothing : level)
end

&quot;&quot;&quot;
    warmuphmc_method(; value_and_gradient, prototype, to_model=nothing, centering=nothing,
        ad_backend=nothing, randomness=warmuphmc_randomness(), observers=(), inputs=(;),
        step_size_rule=dual_averaging)
    warmuphmc_method(; logdensity, ad_backend, prototype, ...)

The warm-up of WarmupHMC as a [\`QuorumMethod\`](@ref) whose rounds run up to
\`segment_evaluations\` gradient evaluations of every chain in lockstep: each
chain follows its own NUTS tree, one leapfrog step per evaluation, and starts
its next transition as soon as its tree ends, with its own windows. \`value_and_gradient(position, control) -&gt; (logdensity, gradient)\`
is the sampler-frame target: a [\`BlackBoxKernel\`](@ref), which every form of the
method calls from outside, or a kernel with those two inputs and two results,
which every form has inside, so that no caller supplies it: a [\`PureKernel\`](@ref),
or what \`@kernel\` defines, with the inputs and results of its text. Its one
result may also be the tuple of the two, as in \`return pair\`. The builder
declares the kernel&#39;s inputs as vectors of the prototype&#39;s element type, and
refuses a kernel whose own declaration does not hold them.
\`prototype\` is [\`warmuphmc_prototype\`](@ref)&#39;s exemplar state.

\`logdensity\` takes the model&#39;s log density in the target&#39;s place: a kernel of
ReactiveKernels (a \`KernelSpec\`, or a \`PureKernel\`) of the position in the
model&#39;s own coordinates, with one result. The method maps a chain&#39;s position
to these coordinates and adds the log Jacobian where there are centring cells,
and \`ad_backend\` names the DifferentiationInterface backend that differentiates
the whole, as in \`ad_backend=AutoEnzyme()\` after
\`using DifferentiationInterface, Enzyme\`. Emitted JAX differentiates it with
\`jax.value_and_grad\`. Every form of the method has the target inside, as with a
\`PureKernel\`.

Where the prototype has \`data\`, the target reads them: the model is
\`logdensity(position, data)\`, and a \`value_and_gradient\` of either kind is
called with \`(position, control, data)\`. The data are no part of what a chain
carries. They are an input of the method (\`method.data\`), so one method serves
every dataset of the model: a chain&#39;s state takes them from the prototype it is
made from, a compiled round as declared data
(\`prepare_julia(program, prototypes; data=method.data)\`), and an emitted module
through \`bind(data=module.prepare_data(data))\`.

The chains of a batch hold one \`segment_evaluations\`: the method names it as a
\`common\` quantity of its [\`QuorumMethod\`](@ref), and a quorum refuses a batch
whose chains were built with different values.

With centring cells and fixed controls, \`to_model(position, control) -&gt;
(model_position, log_jacobian)\` maps retained draws to the model frame: the
frame&#39;s \`k.map\`. A prototype that adapts its centring takes the whole frame
instead, \`centering=k\`, where \`k\` is what [\`centering_kernels\`](@ref) or
\`brm_centering_kernels\` returns. The method reads \`k.map\`, \`k.from_model\`,
\`k.geometry\`, \`k.score\` and, for level walks, \`k.level\`. \`k.score\` is the
frame&#39;s own leaf score where a block has more than one cell: it scores a
cell&#39;s candidates with the gradient with respect to the cell&#39;s innovation, so
that the control of no other cell of its block enters. The control of a cell in
another block still enters if that cell&#39;s location contains this one. Where
\`k.score\` is \`nothing\` every cell is scored as a block of one. A frame written by hand is a named tuple of the same
fields, and one without \`score\` is refused: write \`score=nothing\` if every
block has one cell and none is an HSGP weight. At restarts level walks
use retained halo rows for slope and scale selection and whole-chain checks.

A prototype that adapts its centring also names \`ad_backend\`, the
DifferentiationInterface backend that differentiates the frame&#39;s two maps, as
in \`ad_backend=AutoEnzyme()\` after \`using DifferentiationInterface, Enzyme\`.
When a chain changes its controls, that derivative takes each retained halo
row&#39;s gradient into the new frame without evaluating the target at the row.
The step between rounds checks the target at the chain&#39;s current point in
the proposed frame. This is its only call of the target, in the interpreter,
in a compiled Julia step and in the emitted JAX \`between\`. If the change is
accepted, the chain carries this log density and gradient into the next round.
If it is rejected, the chain keeps those it had.

The moved gradient is correct when the target is the model&#39;s log density
at the first result of \`k.map(position, control)\` plus the log Jacobian
that \`k.map\` returns second.
A target given as \`logdensity\` is built so. A \`value_and_gradient\` of the
caller&#39;s own has to be that function of the position and the controls, and
nothing checks it. Emitted JAX differentiates the maps with
\`jax.value_and_grad\` and does not use the backend, but the method is built with
it. With fixed controls only \`logdensity\` reads \`ad_backend\`.

The NUTS is the reactive NUTS with DynamicHMC&#39;s
stopping rule, observing every leaf for the halo.

A frame with HSGP cells brings \`k.score\` too, also where every block has one
cell: an HSGP cell on its scale floor (spectral log scale at or below -110) is
scored with scale 1 and location 0 for every candidate, as
BayesianRegressionModels scores it. A cell that stays on the floor then goes
to \`c = 0\` at the first selection after more than two trajectories scored it.
A frame written by hand for such cells should bring that score:
\`score=nothing\` is right only for a frame without HSGP cells. Nothing checks
this. With \`score=nothing\` the method takes the frame and scores its HSGP
cells without the rule. In single precision the rule needs
\`c * |log scale|\` below 88.7 (a control below 0.6 at -150, below 0.9 at -110);
past that the cell has no finite loss and keeps its control.

For fresh histories the default rule shares its dual averaging code with
WarmupHMC 0.3.65. The first update gives the proposed log step weight one.
Start a fresh history when upgrading to RKM 0.1.103. At adaptation limits of
0 and 1 the chain skips fitting and uses a step that passed the search, as
in WarmupHMC 0.3.61. See [\`warmuphmc_prototype\`](@ref) for the restart rule.

A positive \`max_reflections\` on the prototype adds the adaptive frame of
WarmupHMC 0.3.64. The chain sets \`window_pending\` at a window boundary and
completes that window in its own step between rounds. This includes any
centring transport. Individual callers of a round must also run the step
when the flag is true. Other chains can continue their own trees.

The method also adopts the following changes to WarmupHMC since 0.3.14, with
and without reflections.

- the whole-chain check of level walks (WarmupHMC 0.3.46);
- the one-sided limit of the diagonal scale (0.3.20): where the recorded
  gradients of a coordinate all have one sign, the refit takes \`sqrt(2)\` over
  the size of their mean when that is smaller than \`sqrt(sd(q) / sd(g))\`. A
  coordinate whose positions did not move, and one whose estimate is not
  usable, are refitted as before;
- the rising log-density gate (0.3.31), set by \`max_log_density_rise\` and read
  when the divergence gate does not restart a chain that returns four draws or
  more;
- the round-trip check of a centring update (0.3.19): an update is refused when
  a recorded point&#39;s model coordinates do not come back from the new frame;
- the centring part of the restart test (0.3.44, as 0.3.54 runs it), set by
  \`centering_restart_gap\`. A cell whose control is none of the eleven
  candidates is not tested.

Known differences from WarmupHMC 0.3.14 in the rules the method has:

- Without reflections a window with fewer than two leaves restarts because the
  halo has no spread to judge the scales by. With reflections the scales fit
  there, as in WarmupHMC, because OnlineStats reports a variance of 1 below
  two observations. A halo is that small with \`recording_target=1\`, or when at
  most one leaf of a window has an energy error above \`log(0.01)\`.
- The online halo (\`halo=:online\`) keeps sums over the leaves picked in the
  current window, where WarmupHMC keeps the last \`recording_target\` picked
  leaves. Its statistics differ from WarmupHMC&#39;s when a window picks more or
  fewer than \`recording_target\`.
- A chain ends as \`exhausted\` when it has not returned its draws after
  \`max_windows\` windows, or when its step-size search fails to cross the
  threshold. Each search makes one initial trial and up to
  \`max_search_iterations\` further trials (400 by default). WarmupHMC does not
  bound the number of windows, and DynamicHMC raises an error where the search runs out.

The tests compare with WarmupHMC&#39;s own code from a diagonal start with and
without reflections.

\`observers\` and \`inputs\` are those of [\`reactive_nuts_method\`](@ref). On a chain the example is the
input&#39;s value unless the prototype that a chain&#39;s state is made from has a field of the name. The chain
keeps an observer&#39;s fields in its state: zero in a new state, and kept from one transition and one round
to the next. An observer may also listen at \`observe_chain_start!\`, which the chain calls once, before its
first transition, with the \`position\` that it starts from. In its header an observer may name \`step_size\`
and \`max_depth\` of the transition under way, \`epoch_transitions\` and \`restarts\`, and a setting of the prototype.

\`pieces\` are the texts of [\`nuts_pieces\`](@ref) in place of the chain&#39;s own. The warm-up has no \`rule\`:
it tests a turn by the rule that its pieces are of, which is DynamicHMC&#39;s or Stan&#39;s, as in
\`pieces=nuts_pieces(:stan, :diagonal)\`. Pieces of BlackJAX&#39;s rule are refused.

\`step_size_rule\` has another state held in place of the chain&#39;s dual averaging (manual: &quot;Adding code to
a sampler&quot;). A rule gives the input \`target\`, the updates \`restart!(step_size)\` and \`fit!(acceptance)\`,
and the values \`step\` and \`average\`. Its header may also name \`epoch_transitions\` and \`restarts\`. The
prototype is built with the same rule, which carries the rule&#39;s other inputs as \`da_&lt;name&gt;\`
([\`warmuphmc_prototype\`](@ref)). A rule may hold a state in its own text, also the package&#39;s
\`dual_averaging\`: it gives that state the rule&#39;s own values to keep and calls its updates.

The first transition after a search or an adapting restart uses the exact argument to \`restart!\`.
Changing \`step\` inside a custom \`restart!\` no longer changes that transition. The chain takes \`step\`
after each \`fit!\`. It selects \`average\` at the adaptation limit or on an adapting restart, only if
the epoch has had a fit. Define \`average\` even before the first fit because \`ifelse\` can evaluate both arms.
&quot;&quot;&quot;
function warmuphmc_method(; value_and_gradient::Union{Nothing,BlackBoxKernel,PureKernel,ReactiveKernels.KernelSpec}=nothing,
        logdensity=nothing, prototype::NamedTuple,
        to_model::Union{Nothing,PureKernel}=nothing, centering::Union{Nothing,NamedTuple}=nothing,
        ad_backend=nothing, randomness=warmuphmc_randomness(), pieces=nothing, layers=(), observers=(), inputs=(;),
        step_size_rule=dual_averaging, retired...)
    (; to_model, from_model, geometry, score, level) = _warmuphmc_frame(prototype, to_model, centering, retired,
        _frame_target(!isnothing(value_and_gradient), !isnothing(logdensity)))
    randomness = _whmc_randomness(randomness, prototype)
    T = eltype(prototype.position)
    d = length(prototype.position)
    initial_metric = _pf_metric_of(prototype)
    factor_metric = initial_metric === :pathfinder
    reflect = _whmc_reflection_cap(prototype) &gt; 0
    # Bind the proposal below. Only the numerical frame enters the graph.
    reflect &amp;&amp; (prototype = Base.structdiff(prototype, (; frame_proposal=nothing)))
    record = haskey(prototype, :leaf_positions)
    online_halo = warmuphmc_halo(prototype) === :online
    mapped = !isnothing(to_model)
    mapped == !isempty(prototype.control) || throw(ArgumentError(&quot;supply to_model exactly when there are centring cells&quot;))
    _check_target_given(&quot;warmuphmc_method&quot;, value_and_gradient, logdensity, ad_backend, true)
    holds_data = haskey(prototype, :data)
    adapt_centering = warmuphmc_centering(prototype) === :adapt
    adapt_chains = !isnothing(level)
    score_pairs = adapt_centering &amp;&amp; !isempty(prototype.centering_indices)
    ns = adapt_chains ? length(level.effect) : 0
    if adapt_centering
        length(prototype.control) == length(prototype.centering_indices) + 2ns ||
            throw(DimensionMismatch(&quot;level states need both c and phi&quot;))
        isnothing(ad_backend) &amp;&amp; throw(ArgumentError(
            &quot;the prototype adapts its centring: name the backend that differentiates the frame&#39;s maps, &quot; *
            &quot;$_BACKEND_LOADED. It takes the retained gradients into a new frame when a chain changes its controls&quot;))
    end
    k = _nuts_kernels(T, :diagonal, :dynamichmc)
    stream = _stream_kernels(T)
    V = Vector{T}
    rk = _typed_kernel
    condition = rk(_halo_condition, :condition; n=Int, sum_q=V, sum_qq=V, sum_g=V, sum_gg=V, inverse_mass=V)
    refit = rk(_halo_refit, :refit; n=Int, sum_q=V, sum_qq=V, sum_g=V, sum_gg=V, shift_g=V,
        above_g=Vector{Int}, below_g=Vector{Int}, inverse_mass=V)
    summarize = rk(_chain_summary, :summary; phase=Int, step_size=T, divergences=Int, count=Int, estimate=V,
        window_step=T, previous_window_step=T)
    left_out = rk(_whmc_left_out, :stopped; verdict=V)
    count_depth = rk(_count_at, :counted; counts=Vector{Int}, depth=Int)
    density_rise = rk(_whmc_rise, :rise; first_sum=T, second_sum=T, limit=Int, position=V)
    target = _chain_target(value_and_gradient, logdensity, to_model, ad_backend, prototype)
    bindings = (; target, kinetic_velocity=k.velocity, drift=k.drift_velocity,
        k.logaddexp, randomness...,
        record_counts=stream.record_counts, stream_blocks=stream.blocks, stream_mass=stream.mass,
        summarize, left_out, halo_condition=condition, halo_refit=refit, count_depth, density_rise)
    reflect &amp;&amp; (bindings = (; bindings..., frame_proposal=_proposal_kernel(T, factor_metric),
        shape_change=_shape_kernel(T, factor_metric)))
    mapped &amp;&amp; (bindings = (; bindings..., to_model))
    # The chain holds its step-size rule as \`da = dual_averaging(...)\`. Another
    # rule (\`step_size_rule\`) is bound under that name, and the prototype carries
    # its inputs as \`da_&lt;name&gt;\` (\`warmuphmc_prototype(...; step_size_rule, step_size_start)\`).
    # The prototype is the one of this rule, whichever rule it is.
    _check_held(step_size_rule, _STEP_SIZE_RULE, &quot;step-size rule&quot;)
    _check_carried(:da, step_size_rule, prototype, _held_given(_STEP_SIZE_RULE), &quot;step-size rule&quot;,
        &quot;warmuphmc_prototype(...; step_size_rule=$(step_size_rule.name), step_size_start=(; ...))&quot;)
    step_size_rule === dual_averaging ||
        (bindings = (; bindings..., dual_averaging=_held_binding(:dual_averaging, step_size_rule, _STEP_SIZE_RULE)))
    if adapt_centering
        # A frame with a block of more than one cell or with HSGP cells brings its own score.
        score_observation = isnothing(score) ?
            _leaf_score_kernel(T, adapt_chains ? _cdar_score_pairs : _score_leaf) : score
        n = length(prototype.control)
        bindings = (; bindings..., model_geometry=geometry, score_observation, from_model,
            select_window=rk(adapt_chains ? _cdar_select_pairs : _select_window, :selected; acc=Matrix{T}, control=V, candidates=V),
            controls_changed=rk(_controls_changed, :changed; selected=V, control=V),
            all_finite=rk(_all_finite, :finite; position=V, gradient=V),
            roundtrip_holds=rk(_roundtrip, :holds; before=V, after=V, tolerance=T),
            transport_gradient=rk(_centering_transport(to_model, from_model, ad_backend), :moved_gradient;
                position=V, old_gradient=V, old_control=V, new_control=V),
            centering_loss_gap=rk(_centering_gap, :gap; acc=Matrix{T}, control=V, candidates=V,
                tolerance=T))
    end
    if adapt_chains
        bindings = (; bindings..., _cdar_selection_kernels(level, T)...)
    end
    z = zero(T)
    hints = (; momentum=zeros(T, d), logdensity=z, gradient=zeros(T, d), velocity=zeros(T, d),
        # Both conditional products in _pf_products preserve the vector layout.
        (factor_metric || reflect ? (; pulled_gradient=zeros(T, d), pushed_velocity=zeros(T, d)) : (;))...,
        (reflect ? (; next_diagonal=zeros(T, d), next_variance=zeros(T, d),
            next_reflections=zero(prototype.reflections), next_count=0, next_frame=1, marginal=z, improvement=z,
            shape_evidence=z,
            (factor_metric ? (; next_pf=zeros(T, d)) : (;))...,
            (adapt_centering ? (; moved_positions=zero(prototype.halo_positions),
                moved_gradients=zero(prototype.halo_gradients)) : (;))...) : (;))...,
        momentum0=zeros(T, d), _whmc_key_hints(prototype.key)..., mass=zeros(T, 3), summary=zeros(T, 9),
        model_position=zeros(T, d), model_jacobian=z, forward=false, signed_step=z,
        halo_q_delta=zeros(T, d), halo_g_delta=zeros(T, d), halo_q_added=zeros(T, d), halo_g_added=zeros(T, d),
        halo_q_dropped=zeros(T, d), halo_g_dropped=zeros(T, d),
        # The chain holds the moved sums whether or not its centring adapts, and
        # their mean and spread are quantities of every build.
        moved_shift_q=zeros(T, d), moved_shift_g=zeros(T, d), moved_sum_q=zeros(T, d),
        moved_sum_qq=zeros(T, d), moved_sum_g=zeros(T, d), moved_sum_gg=zeros(T, d),
        (record ? (; zero_weight=z, stay_probability=z, old_row=0, new_row=0) : (;))...,
        (adapt_chains ? (; chain_regression=zeros(T, ns, 8), chain_scores=zeros(T, ns*11, 8),
            trial_terms=zeros(T, d, 4), trial_moments=zeros(T, d, 5),
            refit_control=zero(prototype.control), trial_control=zero(prototype.control),
            trial_count=0, row_index=0, choice=0, chain_groups=0, trial_options=4) : (;))...,
        (adapt_centering ? (; leaf_model=zeros(T, d), leaf_jacobian=z,
            leaf_location=zeros(T, length(prototype.control)-ns),
            leaf_log_scale=zeros(T, length(prototype.control)-ns), leaf_group=z,
            row_position=zeros(T, d), row_gradient=zeros(T, d), row_model=zeros(T, d), row_jacobian=z,
            moved_position=zeros(T, d), moved_gradient=zeros(T, d),
            moved_model=zeros(T, d), moved_jacobian=z, moved_returns=false,
            recovered_model=zeros(T, d), recovered_jacobian=z, point_returns=false,
            moved_q_delta=zeros(T, d), moved_g_delta=zeros(T, d), moved_above_g=zeros(Int, d),
            moved_below_g=zeros(Int, d), moved_finite=false,
            current_model=zeros(T, d), current_jacobian=z, moved_point=zeros(T, d),
            point_value=z, point_gradient=zeros(T, d), point_finite=false) : (;))...)
    ctx = MethodSource(; inputs=prototype, hints)
    _whmc_axes!(ctx, prototype, hints, ns)
    # An input that an extension adds is given by its example, as in
    # \`inputs=(; limit=0.5)\`, and comes behind the fields of the prototype
    # (kernel_extensions.jl).
    added = _chain_examples(T, inputs)
    _add_inputs!(ctx, added)
    # The chain names the phase point \`point\`. Its step-size search starts every
    # trial from \`left\`, the trajectory&#39;s left end, which no tree uses meanwhile.
    groups = (; point=_POINT, left=_SEARCH_START, ring=(; position=:halo_positions, gradient=:halo_gradients),
        diagonal_mass=:inverse_mass)
    # The chain listens at the two points of NUTS (\`observe_initial!\`, \`observe_leaf!\`),
    # before any extension does, and names a third, its own start
    # (\`_NUTS_CHAIN_POINTS\`). Of the fields of the prototype a header names
    # what the chain offers, which is the step size and the depth limit of the
    # transition under way and what the chain offers its step-size rule, and
    # the settings of the prototype (\`_chain_settings\`).
    # Every other field is the chain&#39;s state.
    chain = reflect ? (_whmc_chain, _whmc_reflection_window) : (_whmc_chain,)
    specs = _nuts_method_pieces(:dynamichmc, :diagonal, chain; pieces, layers, observers,
        offered=(_NUTS_CHAIN_OFFERED..., _STEP_SIZE_RULE.offered...), points=_NUTS_CHAIN_POINTS, added=keys(added),
        ruled=false)
    phase = holds_data ? _data_phasepoint : euclidean_phasepoint
    phases = (; z=phase)
    if factor_metric || reflect
        groups = _pf_groups(groups)
        bindings = (; bindings..., leapfrog! = _factor_leapfrog!)
        mass = reflect ? (factor_metric ? _combined_mass : _reflection_mass) : _pf_mass
        products = reflect ? (factor_metric ? _combined_products : _reflection_products) : _pf_products
        phases = (; pf_mass=mass, pf_base=phase, pf_products=products)
    end
    settings = _chain_settings(warmuphmc_prototype, prototype, specs, groups)
    kept = _kept_fields(prototype, settings)
    # The chain has no \`rule\`: it tests a turn by the rule that its pieces are of.
    # Keep the new choices under the existing name. Each top-level
    # constant reserves a name that an extension could otherwise use.
    # A record here also changes the order of the packed records in
    # the original diagonal program, so keep this choice a scalar.
    mode = reflect ? (factor_metric ? :combined : :reflections) : initial_metric
    constants = (; _nuts_constants(:dynamichmc, :diagonal; record, observe=true,
            zero_turns=_zero_turns(specs, :dynamichmc))...,
        mapped, online_halo, adapt_centering, score_pairs, adapt_chains, holds_data,
        factor_metric=mode)
    # The text writes a row of the ring and a draw where its rule says so, in a
    # branch. Under \`vmap\` a branch selects each array it writes whole, so these
    # three are stored after their branches (\`stored_outside.jl\`).
    stored_outside = (:halo_positions, :halo_gradients, :draws)
    # A centring update moves the halo between rounds (\`transport!\`), for the
    # chains whose \`transport_pending\` is set.
    boundary = reflect ? :close_window! : :transport!
    round, between = (adapt_centering || reflect) ?
        kernel_method(ctx, specs, (:round!, boundary); bindings, groups, constants, phases, kept, settings,
            stored_outside) :
        (kernel_method(ctx, specs, :round!; bindings, groups, constants, phases, kept, settings, stored_outside), nothing)
    prototypes = method_prototypes(ctx)
    # A round is the same number of evaluations in every chain of a batch.
    QuorumMethod(round, _centering_admission(T); summary=:summary, verdict=:verdict,
        phases=WARMUPHMC_PHASES, statuses=CENTERING_STATUSES, prototypes,
        between, between_when=reflect ? :window_pending : (isnothing(between) ? nothing : :transport_pending),
        common=(:segment_evaluations,), data=holds_data ? (:data,) : (), inputs=added,
        extension_fields=_extension_fields(ctx, prototypes))
end

&quot;&quot;&quot;
    warmuphmc_state(method, prototype; key, position, inverse_mass, control=prototype.control)
    warmuphmc_state(method, prototype; key, start, control=prototype.control)

One chain&#39;s initial state from WarmupHMC&#39;s \`init = (; position, squared_scale)\`,
with \`key\` as the chain&#39;s root key:
the start position and the diagonal of the initial covariance as inverse mass.
Position, inverse mass and control must match the prototype&#39;s vector shapes.
The chain owns its copies of those inputs. The \`data\` of the prototype it
holds as they are, so the chains of a fit share one dataset. Data of another
kind than the method was built with are refused.
The first round evaluates the target there and runs the initial step-size search.
Alternatively pass the complete usable \`start\` from [\`pathfinder_start_method\`](@ref), built for
the prototype&#39;s metric. A prototype with \`metric=:pathfinder\` needs the complete start.
&quot;&quot;&quot;
function warmuphmc_state(method::QuorumMethod, prototype::NamedTuple; key, position=nothing,
        inverse_mass=nothing, start=nothing, control=prototype.control)
    T = eltype(prototype.position)
    if isnothing(start)
        _pf_metric_of(prototype) === :pathfinder &amp;&amp; throw(ArgumentError(
            &quot;metric=:pathfinder requires a complete start from pathfinder_start_method with the same metric&quot;))
        isnothing(position) &amp;&amp; throw(UndefKeywordError(:position))
        isnothing(inverse_mass) &amp;&amp; throw(UndefKeywordError(:inverse_mass))
        factor = (;)
    else
        isnothing(position) &amp;&amp; isnothing(inverse_mass) ||
            throw(ArgumentError(&quot;give either start or position and inverse_mass&quot;))
        factor = _pf_start(prototype, start)
        position, inverse_mass = start.position, start.inverse_mass
    end
    inputs = _whmc_inputs(T, length(prototype.position), length(prototype.control),
        position, inverse_mass, control)
    # Local workspace starts at zero; every local is written before it is read.
    _whmc_check_inputs(method, prototype)
    _whmc_start(method, merge(_whmc_workspace(method), _whmc_added(method, prototype), inputs, factor,
        (; chain_key=_whmc_root_key(prototype.chain_key, key))))
end
# The state of one chain from \`values\`: its own copies, and the data of its fit as they are.
function _whmc_start(method::QuorumMethod, values::NamedTuple)
    foreach(name -&gt; _check_data(method, name, values[name]), method.data)
    graph = method.method.graph
    sources = (q.name for q in graph.quantities if q.kernel === nothing)
    MethodState(graph; (n =&gt; n in method.data ? values[n] : deepcopy(values[n]) for n in sources)...)
end

# The method&#39;s layout exemplars, zeroed: they may hold uninitialized memory, and
# an export must not depend on it.
_whmc_workspace(method::QuorumMethod) = map(_whmc_zero, method.prototypes)

# A chain&#39;s values are the prototype&#39;s, over that zeroed workspace. An input of
# the method that the prototype lacks would therefore start at zero without a
# word. The inputs are the fields of the prototype that the method was built
# with, and the graph keeps a layout for every other value. An input that an
# extension added is no field of that prototype: the method keeps the example
# that its builder was given (\`_whmc_added\`).
function _whmc_check_inputs(method::QuorumMethod, prototype::NamedTuple)
    graph = method.method.graph
    # A graph entry can belong to an observer. Only a source supplied by
    # the chain&#39;s own prototype identifies a Pathfinder factor. Fixed dense
    # chains share this check and have a matrix as their inverse mass.
    factor = !isnothing(graph.entry_types) &amp;&amp; haskey(graph.entry_types, :pf_active) &amp;&amp;
        !haskey(method.inputs, :pf_active)
    dense = method.prototypes.inverse_mass isa AbstractMatrix
    cap = method.between_when === :window_pending ? size(method.prototypes.reflections, 2) : 0
    ((!haskey(prototype, :inverse_mass) || dense == (prototype.inverse_mass isa AbstractMatrix)) &amp;&amp;
        (dense || factor == (_pf_metric_of(prototype) === :pathfinder)) &amp;&amp;
        cap == _whmc_reflection_cap(prototype)) ||
        throw(ArgumentError(&quot;the warm-up method and prototype must have the same metric&quot;))
    isnothing(graph.layouts) &amp;&amp; return
    lacking = Symbol[q.name for q in graph.quantities
        if q.kernel === nothing &amp;&amp; !haskey(graph.layouts, q.name) &amp;&amp; !haskey(prototype, q.name) &amp;&amp;
            !haskey(method.inputs, q.name)]
    isempty(lacking) || throw(ArgumentError(
        &quot;the prototype has no \`$(first(lacking))\`, which is an input of this method. A chain&#39;s state takes every &quot; *
        &quot;input from the prototype, and what the prototype lacks would start at zero: give the prototype that the &quot; *
        &quot;method was built with&quot;))
end
# The prototype with the inputs that an extension added. Each has the example
# that the method&#39;s builder was given, as its value in every chain. A caller
# who wants another value in one chain puts a field of the name into the
# prototype that the chain&#39;s state is made from: the chain takes it as an entry
# takes an input that an extension added (\`_as_example\`), at the type of the
# method&#39;s exemplar. A real number for a floating-point input takes the
# method&#39;s precision, so that a chain&#39;s state has no double where the method
# has none, and a value of another kind is refused. The chain&#39;s own fields are
# taken as they are.
function _whmc_added(method::QuorumMethod, prototype::NamedTuple)
    # Validation has read the build setting. A record field such as
    # frame.proposal can share its flattened name and must start at zero.
    if get(prototype, :frame_proposal, nothing) isa _WhmcFrameProposal
        prototype = Base.structdiff(prototype, (; frame_proposal=nothing))
    end
    isempty(method.inputs) &amp;&amp; return prototype
    names = keys(method.inputs)
    merge(prototype, NamedTuple{names}(map(names) do name
        haskey(prototype, name) || return method.inputs[name]
        _as_example(name, typeof(method.prototypes[name]), prototype[name])
    end))
end
_whmc_zero(x::Union{Number,AbstractArray{&lt;:Number}}) = zero(x)
_whmc_zero(x) = x

# The keys of a chain that draws from a stream are \`Int64\`, as its counts are,
# so the spec knows them by name.
const _WHMC_STREAM_KEYS = (:key, :chain_key, :sampling_key, :tree_key, :subtree_key, :choice_key)
_whmc_spec_value(x::UInt64) = (; kind=&quot;key&quot;)
_whmc_spec_value(x::Bool) = (; kind=&quot;bool&quot;, value=x)
_whmc_spec_value(x::Integer) = (; kind=&quot;int&quot;, value=Int(x))
_whmc_spec_value(x::AbstractFloat) = (; kind=&quot;float&quot;, value=_whmc_json_float(x))
function _whmc_spec_value(x::AbstractArray)
    kind = eltype(x) === Bool ? &quot;bool&quot; : eltype(x) &lt;: Integer ? &quot;int&quot; : &quot;float&quot;
    value = kind == &quot;float&quot; ? _whmc_json_float.(x) : x
    allequal(x) &amp;&amp; !isempty(x) ? (; kind, shape=collect(size(x)), fill=first(value)) :
        isempty(x) ? (; kind, shape=collect(size(x)), fill=kind == &quot;float&quot; ? 0.0 : 0) :
        (; kind, shape=collect(size(x)), values=vec(permutedims(value, ndims(x):-1:1)))
end
_whmc_json_float(x) = isfinite(x) ? Float64(x) : isnan(x) ? &quot;nan&quot; : x &gt; 0 ? &quot;inf&quot; : &quot;-inf&quot;

&quot;&quot;&quot;
    warmuphmc_state_spec(method)

A JSON-ready description of every carried quantity of \`method\`, in order, with
\`prototype\`&#39;s values where it has them:
its kind (\`key\`, \`stream_key\`, \`bool\`, \`int\`, \`float\`), shape and value (\`fill\` for a constant
array, \`values\` in row-major order otherwise). A \`stream_key\` is the \`Int64\` key
of a chain whose draws are kernels (\`warmuphmc_randomness(:stream)\`). Python&#39;s
\`rkm_warmuphmc.warmuphmc_state\` builds a chain&#39;s state from it, so the Julia
prototype stays the one source of the warm-up&#39;s settings.
&quot;&quot;&quot;
warmuphmc_state_spec(method::QuorumMethod, prototype::NamedTuple) =
    let workspace = (_whmc_check_inputs(method, prototype); _whmc_workspace(method)),
            stream = prototype.key isa Int64, prototype = _whmc_added(method, prototype)
        # A key of a stream is known by its name. An input that an extension
        # added is none under any name: the warm-up has no \`sampling_key\`, so
        # an extension may add one.
        [merge((; name=String(n)), stream &amp;&amp; n in _WHMC_STREAM_KEYS &amp;&amp; !haskey(method.inputs, n) ?
                (; kind=&quot;stream_key&quot;) :
            _whmc_spec_value(n in keys(prototype) ? prototype[n] : workspace[n]))
         for n in warmuphmc_carried(method)]
    end

&quot;&quot;&quot;
    warmuphmc_carried(method)

The quantities a chain keeps between rounds: what the prototype names, the
target evaluation at the current point, and the locals that a round reads before
it writes them, which are the NUTS tree a round can end inside of. They are the
resolved quorum module&#39;s entry (\`jax_source(method, carried)\`). Every other
local is scratch of one round. JAX would copy it for every chain in every round.
A field of an observer, of a layer or of a step-size rule that the caller gave
is no scratch: it is carried whether a round reads it or not, if it is a real
number or an array of them.
The data of the method (\`method.data\`) are an input of a round that no chain
carries, and are not among them.
&quot;&quot;&quot;
function warmuphmc_carried(q::QuorumMethod)
    graph = q.method.graph
    sources = Tuple(x.name for x in graph.quantities if x.kernel === nothing)
    entry = (sources..., :logdensity, :gradient)
    carried(names) = Tuple(n for n in names if n ∉ q.data)
    isnothing(graph.layouts) &amp;&amp; return carried(entry)
    read = union!(_entry_reads(q.method, entry, entry), (:logdensity, :gradient),
        _entry_reads(MethodSpec(graph, Sequence()), entry, (q.summary,)))
    isnothing(q.between) || union!(read, _entry_reads(MethodSpec(graph, q.between), entry, entry))
    carried(n for n in entry if !haskey(graph.layouts, n) || n in read || n in q.extension_fields)
end
</code></pre></details><h2 id="A-rule-that-calls-its-holder" tabindex="-1">A rule that calls its holder <a class="header-anchor" href="#A-rule-that-calls-its-holder" aria-label="Permalink to “A rule that calls its holder”">​</a></h2><p>A rule can leave one step to the state that holds it. An input whose name ends in <code>!</code> is an update, and the holder gives it where it holds the rule. A walk that offers every point it reaches to an observer:</p><div class="language-julia" dir="ltr"><button title="Copy code" data-copied="Copied" class="copy"></button><span class="lang">julia</span><pre class="shiki shiki-themes github-light github-dark" style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;--shiki-light-bg:#fff;--shiki-dark-bg:#24292e;" tabindex="0" dir="ltr"><code><span class="line"><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF;">@kernel</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0;"> walk</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">(x, n; step, observe! </span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">=</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF;"> nothing</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">) </span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">=</span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;"> begin</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">    point </span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">=</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;"> (; position </span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">=</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;"> x, index </span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">=</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;"> n)</span></span>
<span class="line"><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0;">    advance!</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">() </span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">=</span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;"> begin</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">        x </span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">+=</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;"> step</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">        n </span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">+=</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF;"> 1</span></span>
<span class="line"><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF;">        observe!</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">(point)</span></span>
<span class="line"><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">    end</span></span>
<span class="line"><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">end</span></span></code></pre></div><p>The record <code>point</code> puts the walk&#39;s quantities under one name. Nothing is copied. A holder gives the walk one of its own updates, which reads the fields it needs and writes the holder&#39;s own fields:</p><div class="language-julia" dir="ltr"><button title="Copy code" data-copied="Copied" class="copy"></button><span class="lang">julia</span><pre class="shiki shiki-themes github-light github-dark" style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;--shiki-light-bg:#fff;--shiki-dark-bg:#24292e;" tabindex="0" dir="ltr"><code><span class="line"><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF;">@kernel</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0;"> watched</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">(x, n, total; step, limit) </span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">=</span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;"> begin</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">    path </span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">=</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF;"> walk</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">(x, n; step, observe! </span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">=</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;"> see!)</span></span>
<span class="line"><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0;">    see!</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">(point) </span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">=</span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;"> begin</span></span>
<span class="line"><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">        if</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;"> point</span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">.</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">position </span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">&gt;</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;"> limit</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">            total </span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">+=</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;"> point</span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">.</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">position</span></span>
<span class="line"><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">        end</span></span>
<span class="line"><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">    end</span></span>
<span class="line"><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0;">    run!</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">() </span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">=</span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;"> begin</span></span>
<span class="line"><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF;">        advance!</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">(path)</span></span>
<span class="line"><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">    end</span></span>
<span class="line"><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">end</span></span></code></pre></div><p>A walk that is given no observer calls nothing, because its input says <code>observe! = nothing</code>. Without that default the update is required. A holder gives none by leaving the input out: <code>observe! = nothing</code> belongs to the walk&#39;s own inputs, and where the walk is held it is refused with these words. Write <code>observe! = see!</code> with spaces: Julia reads <code>observe!=see!</code> as a comparison.</p><p>This is for a state that an author&#39;s own state holds. NUTS and the warm-ups of the package call an observer another way: a builder adds states to the method, and they listen at its points, <code>observe_initial!</code>, <code>observe_leaf!</code> and, on a chain, <code>observe_chain_start!</code> (<a href="./../extending">Adding code to a sampler</a>).</p><p>The holder also reads what the rule keeps. A field is <code>path.n</code>. A record that an update of the rule has made, as in <code>right = (; x, v)</code>, is <code>path.right.x</code> in the holder after that update, and a transition returns it as the named tuple <code>path_right</code>. A record of names such as <code>point</code> is only a way to read: a transition returns the quantities it names.</p><h2 id="Moving-the-halo-to-a-new-centring" tabindex="-1">Moving the halo to a new centring <a class="header-anchor" href="#Moving-the-halo-to-a-new-centring" aria-label="Permalink to “Moving the halo to a new centring”">​</a></h2><p>When a chain of <code>warmuphmc_method</code> changes its centring controls, the halo rows it has kept go into the new frame. A row&#39;s position goes through the frame&#39;s two maps. Its gradient is the gradient of one number, formed from the stored gradient and the same two maps:</p><div class="language-julia" dir="ltr"><button title="Copy code" data-copied="Copied" class="copy"></button><span class="lang">julia</span><pre class="shiki shiki-themes github-light github-dark" style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;--shiki-light-bg:#fff;--shiki-dark-bg:#24292e;" tabindex="0" dir="ltr"><code><span class="line"><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">function</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0;"> _centering_transport</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">(to_model</span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">::</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF;">PureKernel</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">, from_model</span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">::</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF;">PureKernel</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">, backend)</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">    forward, inverse </span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">=</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;"> to_model</span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">.</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">prepared, from_model</span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">.</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">prepared</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">    objective </span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">=</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF;"> @kernel</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0;"> centering_transport_objective</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">(position, old_gradient, old_control, new_control) </span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">=</span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;"> begin</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">        model_position, new_jacobian </span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">=</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF;"> forward</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">(position, new_control)</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">        old_position </span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">=</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF;"> inverse</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">(model_position, old_control)</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">        old_mapped </span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">=</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF;"> forward</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">(old_position, old_control)</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">        old_jacobian </span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">=</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;"> old_mapped[</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF;">2</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">]</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">        transported </span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">=</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;"> new_jacobian </span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">-</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;"> old_jacobian </span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">+</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF;"> sum</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">(old_gradient </span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">.*</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;"> old_position)</span></span>
<span class="line"><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">    end</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">    gradient </span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">=</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;"> ReactiveKernels</span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">.</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF;">ad_value_and_gradient_kernel</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">(objective, backend; active</span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">=</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF;">:position</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">, want</span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">=</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF;">:transported</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">)</span></span>
<span class="line"><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF;">    @kernel</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0;"> centering_transport</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">(position, old_gradient, old_control, new_control) </span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">=</span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;"> begin</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">        differentiated </span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">=</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF;"> gradient</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">(position, old_gradient, old_control, new_control)</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">        moved_gradient </span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">=</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;"> differentiated[</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF;">2</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">]</span></span>
<span class="line"><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">    end</span></span>
<span class="line"><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">end</span></span></code></pre></div><p>ReactiveKernels differentiates that number with the backend named as <code>ad_backend</code> in Julia, such as <code>AutoEnzyme()</code> after <code>using DifferentiationInterface, Enzyme</code>, and with <code>jax.value_and_grad</code> in the emitted JAX.</p><p>The step between rounds evaluates the target once, at the chain&#39;s current point in the proposed frame, to check that point. If the change is accepted, the chain carries this log density and gradient into the next round. If it is rejected, the chain keeps those it had. This holds for <code>advance!</code> and <code>advance_streaming!</code>, for a compiled Julia step and for <code>between</code> in an emitted JAX module.</p><p>A module emitted before 0.1.99 evaluates the target a second time when a change is accepted. Emit it again to save that call. Through 0.1.96 the warm-up also evaluated the target at every moved halo row.</p><p>In JAX the chains of a batch take this step together. <code>round_quorum</code> and <code>run_quorum</code> run it only after a round in which at least one chain asks for it. If one does, <code>jax.vmap</code> computes the step for every chain, and the chains that did not ask keep their values.</p><h2 id="Running-a-round" tabindex="-1">Running a round <a class="header-anchor" href="#Running-a-round" aria-label="Permalink to “Running a round”">​</a></h2><p>Julia runs a complete warm-up with <code>run!(states, method)</code>: rounds of every chain until the quorum is met. The emitted JAX modules expose <code>run</code> for a single chain&#39;s round and <code>run_quorum</code> for a batch.</p><h2 id="A-target-that-is-a-kernel" tabindex="-1">A target that is a kernel <a class="header-anchor" href="#A-target-that-is-a-kernel" aria-label="Permalink to “A target that is a kernel”">​</a></h2><p><code>value_and_gradient</code> of either warm-up is a function that each form calls from outside, as a <code>BlackBoxKernel</code>, or a kernel of the position and the centring controls, as the NUTS methods take one:</p><div class="language-julia" dir="ltr"><button title="Copy code" data-copied="Copied" class="copy"></button><span class="lang">julia</span><pre class="shiki shiki-themes github-light github-dark" style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;--shiki-light-bg:#fff;--shiki-dark-bg:#24292e;" tabindex="0" dir="ltr"><code><span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">value_and_gradient </span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">=</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF;"> PureKernel</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">(target; have</span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">=</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">(</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF;">:position</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">, </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF;">:control</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">), want</span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">=</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">(</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF;">:logdensity</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">, </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF;">:gradient</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">))</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">method </span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">=</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF;"> warmuphmc_method</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">(; value_and_gradient, prototype)</span></span></code></pre></div><p>Every form then has the target inside: <code>prepare_julia</code> takes no <code>gradient</code>, <code>resolved_kernel</code> no <code>bindings</code>, and an emitted JAX module says <code>TARGET_BINDING = None</code>, because it has no target to bind. Its <code>bind</code> raises a <code>TypeError</code> for <code>value_and_gradient=</code>, as the <code>bind</code> of every module does for a name that the module does not take. A module says the names that its <code>bind</code> takes in <code>BINDINGS</code>, a sorted tuple of strings; here <code>&quot;value_and_gradient&quot;</code> is not among them. The kernel&#39;s inputs are vectors of the prototype&#39;s element type. The builder declares that where the kernel does not, and refuses a kernel whose declared types do not hold them. A kernel that names its results, as <code>want=(; logdensity=:lp, gradient=:slope)</code>, gives them in the order it names them. What <code>@kernel</code> defines can be given without a <code>PureKernel</code>: it has the inputs of its text, and the results of its <code>return</code> by their place: names, expressions, or one tuple of the two. A kernel that returns one number is refused where the build knows it, because its gradient is missing.</p><p>Data written into a kernel&#39;s text are compiled with it, and another dataset needs another method. The next section gives a target its data apart from the method.</p><p><code>rkm_bundle</code> refuses a method whose target is a kernel, also one that an earlier version exported: a bundle binds its own model, with the data of each fit.</p><h2 id="A-model&#39;s-log-density-and-its-data" tabindex="-1">A model&#39;s log density and its data <a class="header-anchor" href="#A-model&#39;s-log-density-and-its-data" aria-label="Permalink to “A model&#39;s log density and its data”">​</a></h2><p>Either warm-up also takes the model as it is, a log density in the model&#39;s own coordinates, and nobody writes a gradient:</p><div class="language-julia" dir="ltr"><button title="Copy code" data-copied="Copied" class="copy"></button><span class="lang">julia</span><pre class="shiki shiki-themes github-light github-dark" style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;--shiki-light-bg:#fff;--shiki-dark-bg:#24292e;" tabindex="0" dir="ltr"><code><span class="line"><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">using</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;"> ReactiveKernels</span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">:</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF;"> @kernel</span></span>
<span class="line"><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">using</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;"> DifferentiationInterface</span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">:</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;"> AutoEnzyme</span></span>
<span class="line"><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">import</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;"> Enzyme</span></span>
<span class="line"></span>
<span class="line"><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF;">@kernel</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0;"> regression</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">(parameters, observed) </span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">=</span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;"> begin</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">    centre </span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">=</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF;"> sum</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">(observed</span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">.</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">y) </span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">/</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF;"> length</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">(observed</span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">.</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">y)</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">    residual </span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">=</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;"> observed</span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">.</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">y </span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">.-</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;"> centre </span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">.-</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;"> observed</span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">.</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">x </span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">*</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;"> parameters</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">    log_posterior </span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">=</span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;"> -</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">(</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF;">sum</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">(abs2, residual) </span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">+</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF;"> sum</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">(abs2, parameters)) </span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">/</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF;"> 2</span></span>
<span class="line"><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">    return</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;"> log_posterior</span></span>
<span class="line"><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">end</span></span>
<span class="line"></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">prototype </span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">=</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF;"> warmuphmc_prototype</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">(Float64, </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF;">3</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">; data</span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">=</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">(; x, y))</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">method </span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">=</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF;"> warmuphmc_method</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">(; logdensity</span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">=</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">regression, ad_backend</span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">=</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF;">AutoEnzyme</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">(), prototype)</span></span></code></pre></div><p><code>logdensity</code> is a kernel of the position, or of the position and the data, with one result. Its names are its own. With centring cells the method adds the frame: the chain&#39;s density is the model&#39;s at the mapped position plus the log Jacobian of the map. ReactiveKernels differentiates the whole, with <code>ad_backend</code> in Julia and with <code>jax.value_and_grad</code> in emitted JAX, and every form of the method has the target inside.</p><p>The prototype&#39;s <code>data</code> are an example. They are an input of the method and no part of what a chain carries, so one method serves every dataset of the model, also of another length:</p><ul><li><p>A chain&#39;s state holds the data of the prototype that it is made from, as they are: <code>warmuphmc_state(method, merge(prototype, (; data)); key, position, inverse_mass)</code>. The chains of a quorum have one dataset.</p></li><li><p>A compiled round takes them as declared data, behind what the chain carries. One preparation runs datasets of any length. <code>state</code> is a chain&#39;s state, whose values are the examples of what the round carries:</p></li></ul><div class="language-julia" dir="ltr"><button title="Copy code" data-copied="Copied" class="copy"></button><span class="lang">julia</span><pre class="shiki shiki-themes github-light github-dark" style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;--shiki-light-bg:#fff;--shiki-dark-bg:#24292e;" tabindex="0" dir="ltr"><code><span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">carried </span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">=</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF;"> warmuphmc_carried</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">(method)</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">program </span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">=</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF;"> resolve_method</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">(method</span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">.</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">method; valid</span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">=</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">(carried</span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">...</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">, method</span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">.</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">data</span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">...</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">), outputs</span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">=</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">carried)</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">examples </span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">=</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF;"> NamedTuple{carried}</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">(</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF;">map</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">(name </span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">-&gt;</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF;"> read!</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">(state, name), carried))</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">workspace </span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">=</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF;"> prepare_julia</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">(program, </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF;">merge</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">(method</span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">.</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">prototypes, examples); data</span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">=</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">method</span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">.</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">data)</span></span></code></pre></div><ul><li><p>Another dataset has the names, the types and the numbers of axes of the example. Data of another kind are refused by the name of their entry, as in &quot;<code>data.counts</code> holds Float64 values, and Int64 values in the data that the method was built with&quot;: in Julia where a chain&#39;s state is made and where a compiled round is called, in Python by <code>prepare_data</code>. Integers where the example has floating-point numbers are data of another kind, too, and the refusal says what converts them. Python takes a dictionary in any order, and numbers of another width that the module holds: 32 bits for each number unless JAX&#39;s 64-bit mode is on, and for a floating-point number in a module of <code>float_type=Float32</code>.</p></li><li><p>After <code>using ReactiveKernelsJAX</code>, the module of <code>jax_source(method, carried)</code> takes them once. <code>prepare_data</code> computes on the host what depends on the data alone, such as <code>centre</code> above, and <code>bind</code> returns the module for them:</p></li></ul><div class="language-python" dir="ltr"><button title="Copy code" data-copied="Copied" class="copy"></button><span class="lang">python</span><pre class="shiki shiki-themes github-light github-dark" style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;--shiki-light-bg:#fff;--shiki-dark-bg:#24292e;" tabindex="0" dir="ltr"><code><span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">fit </span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">=</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;"> module.bind(</span><span style="--shiki-light:#c13617;--shiki-dark:#FFAB70;">data</span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">=</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">module.prepare_data({</span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF;">&quot;x&quot;</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">: x, </span><span style="--shiki-light:#032F62;--shiki-dark:#9ECBFF;">&quot;y&quot;</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">: y}))</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">states </span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">=</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;"> fit.run_quorum(states, min_completed, thresholds)</span></span></code></pre></div><p>A function of a module that was not given its data raises. To have one compiled function for many datasets of a size, bind inside of it and pass the prepared data as its argument.</p><p>Where the prototype has <code>data</code>, a <code>value_and_gradient</code> is called with them too, as <code>value_and_gradient(position, control, data)</code>, whether it is a black box or a kernel.</p><p><code>fixed_dense_method</code> takes <code>logdensity</code>, <code>ad_backend</code> and a prototype with <code>data</code> in the same way, and <code>fixed_dense_state</code> gives a chain the data of its prototype. It has no centring cells, so a chain moves in the model&#39;s own coordinates:</p><div class="language-julia" dir="ltr"><button title="Copy code" data-copied="Copied" class="copy"></button><span class="lang">julia</span><pre class="shiki shiki-themes github-light github-dark" style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;--shiki-light-bg:#fff;--shiki-dark-bg:#24292e;" tabindex="0" dir="ltr"><code><span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">prototype </span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">=</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF;"> fixed_dense_prototype</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">(Float64, </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF;">3</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">; data</span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">=</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">(; x, y))</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">method </span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">=</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF;"> fixed_dense_method</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">(; logdensity</span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">=</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">regression, ad_backend</span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">=</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF;">AutoEnzyme</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">(), prototype)</span></span></code></pre></div><p>With <code>fixed_dense_method(; value_and_gradient, prototype)</code>, leave out <code>ad_backend</code>. Only <code>warmuphmc_method</code> can use it beside a supplied gradient to differentiate a centring frame.</p><p>The same model kernel works for <a href="/ReactiveKernelMethods.jl/dev/samplers/nuts#A-model-kernel-and-its-data">fixed-metric NUTS</a> and <a href="/ReactiveKernelMethods.jl/dev/samplers/hmc#Letting-the-method-take-the-gradient">fixed-length HMC</a>. Those methods take the data through <code>control</code>. A warm-up reserves <code>control</code> for centring and takes the model&#39;s data through its prototype.</p><h2 id="The-random-draws" tabindex="-1">The random draws <a class="header-anchor" href="#The-random-draws" aria-label="Permalink to “The random draws”">​</a></h2><p>A round draws a key for each transition, the momentum, the direction of each doubling, the choices of the tree and, in <code>warmuphmc_method</code>, the leaves that the halo records. <code>warmuphmc_randomness</code> gives both warm-ups these draws.</p><p>With <code>warmuphmc_randomness(:stream)</code> each draw is an equation over ReactiveKernels&#39; counter-based draws, named by its transition, its purpose and its position under the chain&#39;s key, as in <a href="./../draws">Random draws</a>:</p><div class="language-julia" dir="ltr"><button title="Copy code" data-copied="Copied" class="copy"></button><span class="lang">julia</span><pre class="shiki shiki-themes github-light github-dark" style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;--shiki-light-bg:#fff;--shiki-dark-bg:#24292e;" tabindex="0" dir="ltr"><code><span class="line"><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF;">@kernel</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0;"> _stream_momentum</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">(key, position, inverse_mass) </span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">=</span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;"> begin</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">    normals </span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">=</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF;"> random_normals</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">(</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF;">random_fold</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">(key, </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF;">0</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">), </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF;">0</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">, </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF;">length</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">(position))</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">    momentum </span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">=</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF;"> oftype</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">.(inverse_mass, normals) </span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">./</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF;"> sqrt</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">.(inverse_mass)</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">    tree_key </span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">=</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;"> key</span></span>
<span class="line"><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">end</span></span>
<span class="line"><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF;">@kernel</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0;"> _stream_doubling</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">(key, depth) </span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">=</span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;"> begin</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">    forward </span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">=</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF;"> random_bool</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">(</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF;">random_fold</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">(key, </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF;">1</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">), depth)</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">    subtree_key </span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">=</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF;"> random_fold</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">(</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF;">random_fold</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">(key, </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF;">2</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">), depth)</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">    choice_key </span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">=</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF;"> random_fold</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">(</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF;">random_fold</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">(key, </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF;">3</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">), depth)</span></span>
<span class="line"><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">end</span></span>
<span class="line"><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF;">@kernel</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0;"> _stream_leaf</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">(key, leaf, probability) </span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">=</span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;"> begin</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">    take </span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">=</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF;"> random_uniform</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">(key, leaf) </span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">&lt;</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;"> probability</span></span>
<span class="line"><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">end</span></span>
<span class="line"><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF;">@kernel</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0;"> _stream_choice</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">(key, probability) </span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">=</span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;"> begin</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">    take </span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">=</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF;"> random_uniform</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">(key, </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF;">0</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">) </span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">&lt;</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;"> probability</span></span>
<span class="line"><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">end</span></span></code></pre></div><p>The dense warm-up&#39;s factor of its metric is then an equation too, and the target is the only function of the host that a round calls. The chain&#39;s key is an <code>Int64</code> on every target: build the prototype with <code>key=0</code> and give each chain its own key.</p><div class="language-julia" dir="ltr"><button title="Copy code" data-copied="Copied" class="copy"></button><span class="lang">julia</span><pre class="shiki shiki-themes github-light github-dark" style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;--shiki-light-bg:#fff;--shiki-dark-bg:#24292e;" tabindex="0" dir="ltr"><code><span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">prototype </span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">=</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF;"> warmuphmc_prototype</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">(Float64, d; key</span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">=</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF;">0</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">)</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">method </span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">=</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF;"> warmuphmc_method</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">(; value_and_gradient, prototype, randomness</span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">=</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF;">warmuphmc_randomness</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">(</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF;">:stream</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">))</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">state </span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">=</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF;"> warmuphmc_state</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">(method, prototype; key</span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">=</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF;">17</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">, position, inverse_mass)</span></span></code></pre></div><p>A draw has one definition for the interpreter, compiled Julia and an emitted JAX module, so one key gives the same chain on each, up to the rounding of each target&#39;s arithmetic. For <code>Float64</code> the directions and the uniform numbers have the same bits on every target, and the normal numbers agree to the last places. For <code>Float32</code> a chain in Julia takes the 64-bit normal numbers rounded. Its choices of a leaf and of a doubling compare the 64-bit uniform number. The halo&#39;s choice of a leaf compares that number rounded to the nearest <code>Float32</code>, so the halo also takes a leaf whose number lies up to half a <code>Float32</code> step above the threshold. A 32-bit JAX module draws the uniform numbers cut to <code>Float32</code>, which decides a leaf and a doubling as Julia does. Its halo also takes a leaf whose number lies up to a whole step above the threshold. So the two can record another leaf where the number lies in the upper half of that step, at most once in 2^25 leaves.</p><p>In Python, <code>rkm_warmuphmc.warmuphmc_state(module, spec, key=17, ...)</code> builds the chain&#39;s state from the integer. It needs JAX&#39;s 64-bit mode. It takes the integer by its low 64 bits, as <code>warmuphmc_state</code> does in Julia, and refuses a JAX key in words of its own, as it refuses an integer for a method of the default mode.</p><p>For a <code>Float32</code> warm-up of this mode the builder gives the keys that a round computes as typed JAX keys, of the same bits, and the chain&#39;s own key as the integer. A round of a <code>Float32</code> module computes its keys as typed JAX keys, and both branches of a round have to give the same type. <code>test/warmup_draws.jl</code> runs such a module from the builder&#39;s state for 3 rounds and holds it to the interpreter&#39;s state. In 0.1.96 the builder gave those keys as <code>int64</code>, and JAX refused the module.</p><p><code>fixed_dense_method</code> takes two keys for a chain: <code>key</code> for its warm-up and <code>sampling_key</code> for its draws. Transition <code>t</code> of either part draws under <code>random_fold(root, t)</code> of its root, with <code>t</code> counted from 1. The same integer for both would give the draws the random numbers of the warm-up, and <code>key + 100</code> would give them the numbers of another chain&#39;s warm-up. Take the key with 0 folded in, under which no transition of the warm-up draws:</p><div class="language-julia" dir="ltr"><button title="Copy code" data-copied="Copied" class="copy"></button><span class="lang">julia</span><pre class="shiki shiki-themes github-light github-dark" style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;--shiki-light-bg:#fff;--shiki-dark-bg:#24292e;" tabindex="0" dir="ltr"><code><span class="line"><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">using</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;"> ReactiveKernels</span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">:</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;"> random_fold</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">prototype </span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">=</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF;"> fixed_dense_prototype</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">(Float64, d; key</span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">=</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF;">0</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">)</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">method </span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">=</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF;"> fixed_dense_method</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">(; value_and_gradient, prototype, randomness</span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">=</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF;">warmuphmc_randomness</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">(</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF;">:stream</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">))</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">state </span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">=</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF;"> fixed_dense_state</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">(method, prototype; key</span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">=</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF;">17</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">, sampling_key</span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">=</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF;">random_fold</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">(</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF;">17</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">, </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF;">0</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">), position, step_size, inverse_mass)</span></span></code></pre></div><p>Python&#39;s builder takes the two keys as <code>fixed_dense_state</code> does and refuses a dense chain from one, in this mode and in the default mode. <code>rkm_warmuphmc.stream_fold(key, data)</code> is <code>random_fold</code> in Python. The builder also takes the target&#39;s value and gradient at the start, and refuses a dense chain without them:</p><div class="language-python" dir="ltr"><button title="Copy code" data-copied="Copied" class="copy"></button><span class="lang">python</span><pre class="shiki shiki-themes github-light github-dark" style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;--shiki-light-bg:#fff;--shiki-dark-bg:#24292e;" tabindex="0" dir="ltr"><code><span class="line"><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">from</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;"> rkm_warmuphmc </span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">import</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;"> stream_fold, warmuphmc_state</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">logdensity, gradient </span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">=</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;"> value_and_gradient(position, control)</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">state </span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">=</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;"> warmuphmc_state(module, spec, </span><span style="--shiki-light:#c13617;--shiki-dark:#FFAB70;">key</span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">=</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF;">17</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">, </span><span style="--shiki-light:#c13617;--shiki-dark:#FFAB70;">sampling_key</span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">=</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">stream_fold(</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF;">17</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">, </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF;">0</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">), </span><span style="--shiki-light:#c13617;--shiki-dark:#FFAB70;">position</span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">=</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">position, </span><span style="--shiki-light:#c13617;--shiki-dark:#FFAB70;">inverse_mass</span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">=</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">inverse_mass,</span></span>
<span class="line"><span style="--shiki-light:#c13617;--shiki-dark:#FFAB70;">    logdensity</span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">=</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">logdensity, </span><span style="--shiki-light:#c13617;--shiki-dark:#FFAB70;">gradient</span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">=</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">gradient, </span><span style="--shiki-light:#c13617;--shiki-dark:#FFAB70;">dtype</span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">=</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">jnp.float64)</span></span></code></pre></div><p><code>value_and_gradient</code> is the function that the module was bound with. A dense chain&#39;s first transition takes the target&#39;s value and gradient at the start from the state, and the builder does not hold the target. A chain of <code>warmuphmc_method</code> evaluates the target before its first transition, so the builder takes neither for it.</p><p>In the default mode the keys are JAX keys, and transition <code>t</code> draws under <code>jax.random.fold_in(root, t)</code>. The second key is then <code>sampling_key=jax.random.fold_in(key, 0)</code>.</p><p>The builder leaves the step size at the prototype&#39;s. Write another one into the state with the module&#39;s writer of <code>step_size</code>.</p><p>From 0.1.101, a JAX batch of <code>fixed_dense_method</code> chains in <code>:stream</code> mode skips the factorization when every chain can reuse its factor. If any chain needs a new factor, the batch computes the factors together. Only chains whose metrics changed take a new factor. This is also how the default mode handles a batch. Regenerate modules exported with earlier versions to get this change.</p><p>Through 0.1.100, <code>jax.vmap</code> evaluated both branches of the stream mode&#39;s conditional, so the batch factored every metric at every evaluation. With the default schedule for 1,000 warm-up transitions, a chain needs a factor just seven times, at the first evaluation, after each of five slow windows and after the freeze. In the earlier four-chain CPU measurement, the extra work cost more at dimension 100 than at 20. A single chain took about the same time in both modes.</p><p>In compiled Julia a round of either warm-up takes about the default mode&#39;s time.</p><p>To generate C++ for a round in <code>:stream</code> mode, bind the target as a kernel. From 0.1.99, add ReactiveKernelsCpp to your project and run <code>using ReactiveKernelsCpp</code> before calling <code>cpp_source</code>. Choose an entry name such as <code>name=:warmup_round</code> because the C math library already declares <code>round</code>.</p><p>With ReactiveKernelMethods 0.1.98 and ReactiveKernels 0.2.417, we generated C++ for one round each of <code>warmuphmc_method</code> and <code>fixed_dense_method</code> for a three-dimensional chain. We renamed the entry to <code>warmup_round</code> and compiled both sources as C++17 with Clang 21 and Eigen&#39;s headers. We did not run the compiled rounds or compare their results with Julia&#39;s.</p><p>The sampler table (<code>generated/sampler_forms.md</code>) covers only <code>warmuphmc_method</code> of the two warm-ups. It records C++ source generation and construction of a single kernel.</p><p>The default, <code>:native</code>, draws with Julia functions of the package and their Python counterparts, and <code>:replay</code> reads supplied variates. Their numbers are unchanged, and they are not the numbers of <code>:stream</code>.</p>`,89)]])}]]);export{i as __pageData,a as default};