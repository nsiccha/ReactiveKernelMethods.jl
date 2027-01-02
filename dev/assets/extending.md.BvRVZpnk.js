import{at as e,it as t,n,yt as r}from"./chunks/framework.Dv6LW42v.js";var i=JSON.parse(`{"title":"Adding code to a sampler","description":"","frontmatter":{},"headers":[],"relativePath":"extending.md","filePath":"extending.md","lastUpdated":0}`),a=n({name:`extending.md`},[[`render`,function(n,i,a,o,s,c){return r(),t(`div`,null,[...i[0]||=[e(`<h1 id="Adding-code-to-a-sampler" tabindex="-1">Adding code to a sampler <a class="header-anchor" href="#Adding-code-to-a-sampler" aria-label="Permalink to “Adding code to a sampler”">​</a></h1><p>The samplers of this package are methods built from texts. Another package adds code to one without copying those texts, in five ways:</p><ul><li><p>it listens at a point that the method names;</p></li><li><p>it keeps a running statistic there with one of the package&#39;s accumulators;</p></li><li><p>it holds the NUTS tree in a state of its own, which owns the step;</p></li><li><p>it puts a routine or a rule of its own in place of a part that the method opens;</p></li><li><p>it chooses the texts of a NUTS method by a type of its own.</p></li></ul><p>What added code reads and writes is checked when the method is built. A method without added code is the program it was before.</p><p>Every text on this page is one that <code>test/extensions.jl</code> or <code>test/nuts_tree.jl</code> builds and runs.</p><h2 id="Listen-at-a-point" tabindex="-1">Listen at a point <a class="header-anchor" href="#Listen-at-a-point" aria-label="Permalink to “Listen at a point”">​</a></h2><p>A NUTS transition names two points, and a chain names a third. A point is a routine that the method calls and that does nothing by itself.</p><table tabindex="0"><thead><tr><th style="text-align:left;">Point</th><th style="text-align:left;">Where the method calls it</th><th style="text-align:left;">What it passes</th></tr></thead><tbody><tr><td style="text-align:left;"><code>observe_initial!</code></td><td style="text-align:left;">at the first state of a transition</td><td style="text-align:left;"><code>z</code></td></tr><tr><td style="text-align:left;"><code>observe_leaf!</code></td><td style="text-align:left;">at every state that a leapfrog step adds, with that state&#39;s energy error</td><td style="text-align:left;"><code>z</code>, <code>energy_error</code>, <code>index</code></td></tr><tr><td style="text-align:left;"><code>observe_chain_start!</code></td><td style="text-align:left;">once in a chain of <code>warmuphmc_method</code> or <code>fixed_dense_method</code>, before its first transition</td><td style="text-align:left;"><code>position</code></td></tr></tbody></table><ul><li><p><code>z</code> is the phase point: <code>z.position</code>, <code>z.momentum</code>, <code>z.logdensity</code>, <code>z.gradient</code>, <code>z.velocity</code> and <code>z.energy</code>.</p></li><li><p><code>energy_error</code> is the energy of the transition&#39;s first state less the energy of this one. Under every rule it is <code>-Inf</code> for a state whose log density is not finite. A first state whose log density is not finite counts with the energy <code>+Inf</code>, so there the energy error is <code>+Inf</code> for every state with a finite energy. The transition&#39;s output <code>acceptance_rate</code> is the mean of <code>exp(min(energy_error, 0))</code> over these states.</p></li><li><p><code>index</code> is the number of the state in the order of integration, counted from 1. The first state of the transition is number 0.</p></li><li><p><code>position</code> is where the chain starts, in the coordinates of <code>z.position</code>. No momentum is drawn there yet, so this point passes no phase point.</p></li></ul><p>An observer is a state that defines a routine under the name of a point, and no routine under another name: a helper is a routine of the module, as the test&#39;s <code>call_through!</code>, or an update of a state that the observer holds, as <code>call!</code> of the test&#39;s <code>counts_calls</code>. The routine at a point takes those of the point&#39;s values that it names:</p><div class="language-julia" dir="ltr"><button title="Copy code" data-copied="Copied" class="copy"></button><span class="lang">julia</span><pre class="shiki shiki-themes github-light github-dark" style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;--shiki-light-bg:#fff;--shiki-dark-bg:#24292e;" tabindex="0" dir="ltr"><code><span class="line"><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF;">@kernel</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0;"> energy_watch</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">(max_depth) </span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">=</span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;"> begin</span></span>
<span class="line"><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0;">    observe_initial!</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">(; z) </span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">=</span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;"> begin</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">        worst </span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">=</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF;"> zero</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">(z</span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">.</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">energy)</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">        energies </span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">=</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF;"> Vector{typeof(worst)}</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">(undef, </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF;">2</span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">^</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">max_depth)</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">        energies[</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF;">1</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">] </span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">=</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;"> z</span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">.</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">energy</span></span>
<span class="line"><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">    end</span></span>
<span class="line"><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0;">    observe_leaf!</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">(; z, energy_error, index) </span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">=</span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;"> begin</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">        worst </span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">=</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF;"> max</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">(worst, </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF;">abs</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">(energy_error))</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">        energies[index </span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">+</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF;"> 1</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">] </span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">=</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;"> z</span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">.</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">energy</span></span>
<span class="line"><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">    end</span></span>
<span class="line"><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">end</span></span></code></pre></div><p>Every builder of a NUTS method takes observers by keyword: <code>reactive_nuts_method</code>, <code>nuts_advance_method</code>, <code>nuts_segment_method</code>, <code>warmuphmc_method</code> and <code>fixed_dense_method</code>.</p><div class="language-julia" dir="ltr"><button title="Copy code" data-copied="Copied" class="copy"></button><span class="lang">julia</span><pre class="shiki shiki-themes github-light github-dark" style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;--shiki-light-bg:#fff;--shiki-dark-bg:#24292e;" tabindex="0" dir="ltr"><code><span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">forward </span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">=</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF;"> method_text</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">(</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF;">reactive_nuts_method</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">(; value_and_gradient</span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">=</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">target, observers</span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">=</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">(energy_watch, leaf_count)))</span></span></code></pre></div><p>Observers run in the order given, which the test reads off the method&#39;s text. A point without a listener leaves no instruction in the program, and the statements of a listener stand in the method&#39;s text in the place of the point.</p><h2 id="What-an-observer-reads-and-writes" tabindex="-1">What an observer reads and writes <a class="header-anchor" href="#What-an-observer-reads-and-writes" aria-label="Permalink to “What an observer reads and writes”">​</a></h2><p>An observer <strong>reads</strong> the values that a point passes, its own fields, and the names in its header. It <strong>writes</strong> its own fields. An assignment to a name declared with <code>local</code> stays inside the call. For instance, <code>local count = 0</code> in one method gives it a private counter. Another method and an output named <code>count</code> still see the observer&#39;s field. It writes nothing else: no quantity of the method, no field of another observer, no name of its header, and nothing through a value that a point passes. The method therefore computes with an observer what it computes without one, and the draws are the same.</p><p>A header names what the observer depends on besides the points:</p><table tabindex="0"><thead><tr><th style="text-align:left;">A name in the header</th><th style="text-align:left;">Example</th><th style="text-align:left;">Where</th></tr></thead><tbody><tr><td style="text-align:left;">an input of the method</td><td style="text-align:left;"><code>max_depth</code></td><td style="text-align:left;">every builder</td></tr><tr><td style="text-align:left;">the number of doublings done, 0 while the first tree is built</td><td style="text-align:left;"><code>num_doublings</code></td><td style="text-align:left;">every builder</td></tr><tr><td style="text-align:left;">the step size and the depth limit of the transition under way</td><td style="text-align:left;"><code>step_size</code>, <code>max_depth</code></td><td style="text-align:left;">the two chains, which keep them in their state</td></tr><tr><td style="text-align:left;">the transitions since the last restart, and the number of restarts</td><td style="text-align:left;"><code>epoch_transitions</code>, <code>restarts</code></td><td style="text-align:left;"><code>warmuphmc_method</code></td></tr><tr><td style="text-align:left;">a setting of a chain&#39;s prototype</td><td style="text-align:left;"><code>n_draws</code></td><td style="text-align:left;">the two chains</td></tr><tr><td style="text-align:left;">an input of the observer&#39;s own</td><td style="text-align:left;"><code>limit</code></td><td style="text-align:left;">every builder, with <code>inputs</code></td></tr></tbody></table><p>A setting is a keyword of the prototype&#39;s builder, <code>warmuphmc_prototype</code> or <code>fixed_dense_prototype</code>. Any other name of the method is refused when the method is built, and the refusal says what the name is and how to take it.</p><p>Load the JAX printer with <code>using ReactiveKernelsJAX</code> before emitting code. An emitted entry returns a field of an observer when <code>outputs</code> names it, as in <code>jax_nuts_source(method; outputs=(nuts_outputs(method)..., :worst))</code>. A function of Julia that the observer calls is written into a JAX module where ReactiveKernels has a translation of it, or can write the function&#39;s own code, as it does for <code>divrem</code>. Where it can do neither, writing the module stops with an error that shows the call.</p><p>A caller that resolves the method itself names the field as one more output, and takes the entry for those outputs from the function that gives the method&#39;s own, with the keyword <code>outputs</code>: <code>nuts_inputs(method; outputs)</code>, <code>nuts_segment_inputs(method; outputs)</code> or <code>nuts_advance_inputs(method; outputs)</code>. The test resolves and runs a method with this helper:</p><div class="language-julia" dir="ltr"><button title="Copy code" data-copied="Copied" class="copy"></button><span class="lang">julia</span><pre class="shiki shiki-themes github-light github-dark" style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;--shiki-light-bg:#fff;--shiki-dark-bg:#24292e;" tabindex="0" dir="ltr"><code><span class="line"><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0;">run_program</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">(method, prototypes, valid, outputs) </span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">=</span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;"> begin</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">    program </span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">=</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF;"> resolve_method</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">(method; valid, outputs)</span></span>
<span class="line"><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF;">    NamedTuple{outputs}</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">(</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF;">run_resolved</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">(program, </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF;">map</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">(name </span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">-&gt;</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;"> prototypes[name], program</span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">.</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">inputs)</span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">...</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">))</span></span>
<span class="line"><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">end</span></span></code></pre></div><p>On the leaf step it asks for the count of <code>leaf_count</code> beside the step&#39;s own outputs, twice:</p><div class="language-julia" dir="ltr"><button title="Copy code" data-copied="Copied" class="copy"></button><span class="lang">julia</span><pre class="shiki shiki-themes github-light github-dark" style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;--shiki-light-bg:#fff;--shiki-dark-bg:#24292e;" tabindex="0" dir="ltr"><code><span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">outputs </span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">=</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;"> (</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF;">nuts_advance_outputs</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">(leaf)</span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">...</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">, </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF;">:visited</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">)</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">first_leaf </span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">=</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF;"> run_program</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">(leaf, prototypes, </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF;">nuts_advance_inputs</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">(leaf; outputs), outputs)</span></span>
<span class="line"><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF;">@test</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;"> first_leaf</span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">.</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">visited </span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">==</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;"> first_leaf</span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">.</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">n_states </span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">==</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF;"> 1</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">carried </span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">=</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF;"> merge</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">(prototypes, </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF;">NamedTuple{filter(in(keys(prototypes)), outputs)}</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">(first_leaf))</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">second_leaf </span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">=</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF;"> run_program</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">(leaf, carried, </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF;">nuts_advance_inputs</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">(leaf; outputs), outputs)</span></span></code></pre></div><p>Without the keyword a list is for the method&#39;s own outputs, and a resolve for a field of an observer can be refused with the name of a source that the list lacks. The values for the list come from the prototypes (<code>reactive_nuts_prototypes</code>, <code>nuts_segment_prototypes</code>, <code>nuts_advance_prototypes</code>). The list has a field of an observer where a call reads the field as it was left. On the leaf step that is every field that a leaf builds on, as a count or a largest value: one call makes one leaf, and <code>observe_initial!</code> runs only in the call that begins a transition. So the caller of the leaf step carries such a field as it carries the tree: the first call takes the field&#39;s value from the prototypes, and every later call takes what the call before returned for it. A caller that gives the prototype&#39;s value at every call gets the count of one leaf from every call, and nothing refuses that. <code>nuts_advance_result</code> takes the values of <code>nuts_advance_outputs(method)</code> alone, so the field is read from the program&#39;s result beside them.</p><h2 id="An-input-of-the-observer&#39;s-own" tabindex="-1">An input of the observer&#39;s own <a class="header-anchor" href="#An-input-of-the-observer&#39;s-own" aria-label="Permalink to “An input of the observer&#39;s own”">​</a></h2><p>A name in the header that the method does not have is an input that the observer adds:</p><div class="language-julia" dir="ltr"><button title="Copy code" data-copied="Copied" class="copy"></button><span class="lang">julia</span><pre class="shiki shiki-themes github-light github-dark" style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;--shiki-light-bg:#fff;--shiki-dark-bg:#24292e;" tabindex="0" dir="ltr"><code><span class="line"><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF;">@kernel</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0;"> error_count</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">(limit) </span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">=</span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;"> begin</span></span>
<span class="line"><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0;">    observe_initial!</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">() </span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">=</span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;"> begin</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">        exceeded </span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">=</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF;"> 0</span></span>
<span class="line"><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">    end</span></span>
<span class="line"><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0;">    observe_leaf!</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">(; energy_error) </span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">=</span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;"> begin</span></span>
<span class="line"><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">        if</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF;"> abs</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">(energy_error) </span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">&gt;</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;"> limit</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">            exceeded </span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">+=</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF;"> 1</span></span>
<span class="line"><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">        end</span></span>
<span class="line"><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">    end</span></span>
<span class="line"><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">end</span></span></code></pre></div><p>The builder takes an example of every such input, by name. The spelling is the same on every builder:</p><div class="language-julia" dir="ltr"><button title="Copy code" data-copied="Copied" class="copy"></button><span class="lang">julia</span><pre class="shiki shiki-themes github-light github-dark" style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;--shiki-light-bg:#fff;--shiki-dark-bg:#24292e;" tabindex="0" dir="ltr"><code><span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">counted </span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">=</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF;"> nuts_advance_method</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">(; value_and_gradient</span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">=</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">target, observers</span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">=</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">(error_count,), inputs</span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">=</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">(; limit</span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">=</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF;">0.5</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">))</span></span></code></pre></div><ul><li><p><strong>The example gives the input its type.</strong> A floating-point example takes the method&#39;s floating-point type, whatever precision it was written in. An integer stays an integer and a flag a flag.</p></li><li><p><strong>A value given later takes the example&#39;s type.</strong> <code>reactive_nuts_state</code> and <code>reactive_nuts_prototypes</code> take the value as <code>inputs=(; limit=0.5)</code> too. A floating-point input takes a real number, an integer input an integer, a flag a flag, and an array an array of as many dimensions. Any other value is refused, by the Julia entries and by the emitted JAX entry alike. A whole floating-point number such as <code>2.0</code> is no integer.</p></li><li><p><strong>A NUTS state gives an observer&#39;s field a size on each axis.</strong> It is one of these:</p><ul><li><p>the dimension, the depth, or the <code>2^depth</code> states of the longest trajectory. A segment&#39;s state also follows its transitions and, under a low-rank metric, its directions;</p></li><li><p>the size of an array that is given in <code>inputs</code>. A field that the text starts as <code>zero(edges)</code> has as many entries as the <code>edges</code> that the state is given, whatever size the example had. An axis with one entry in the example is the exception: it is one entry in every state, since Julia repeats such an axis beside any other. Give an example with two entries or more there, or say <code>axes=(; edges=(:own,))</code>. A method with a text that ties sizes other than by one number is the second exception, below;</p></li><li><p>a fixed number, as in <code>Vector{typeof(x)}(undef, 10)</code>. An axis of 1 stays 1.</p></li></ul></li><li><p><strong>Two axes of added arrays that have the same number of entries in the example count as one size.</strong> So a text may multiply a square table by a vector. Where a field has that size, the values given later have to agree there too, and are refused by name otherwise. If the two may differ, give them examples that differ.</p></li><li><p><strong>A text that ties sizes other than by one number keeps the sizes of the examples.</strong> <code>joined = vec(table) .+ offsets</code> fits a table of 2 by 3 beside 6 offsets, and no second example that the build makes fits it. The method is then built at the caller&#39;s sizes for every added array that <code>axes</code> does not name, also for one that this text does not read. A number that the text makes of them is right for every size that fits. A field keeps the size that it had at the examples, as <code>joined</code> does and a field from <code>zero(edges)</code> in the same method, and a state that gives another size there is refused by the field&#39;s name. Build the method with examples of the sizes that the states have. For an array that no text combines with another, <code>axes=(; edges=(:own,))</code> gives its fields the size of the array that a state is given, unless a text of the method ties an axis of that word, as below.</p></li><li><p><strong><code>axes</code> says what an axis of an added array follows,</strong> by name and with one word for each axis, as in <code>inputs=(; table=ones(1, 1)), axes=(; table=(:own, :dimension))</code>. <code>reactive_nuts_method</code>, <code>nuts_advance_method</code> and <code>nuts_segment_method</code> take it. An array that <code>axes</code> does not name is read by the numbers of its example, as above.</p><ul><li><p><code>:dimension</code> is the length of the position and <code>:max_depth</code> the depth limit. The axis has that size in every state, whatever number the example has there. A value that is given later with another number is refused by name, by a state and by the entries.</p></li><li><p><code>:own</code> is a size of the array&#39;s own, which a state takes from the value that it is given. Unless a text ties an axis of that word to another, as below, the number of the example does not count, and an example with one entry is no exception.</p></li></ul></li><li><p><strong>A text that combines two axes of added arrays ties them.</strong> In <code>misfit = observed .- table * z.position</code>, with <code>table</code> given as <code>(:own, :dimension)</code>, <code>table</code> has as many rows as <code>observed</code> has entries. The two have to agree in the examples and in every state. Where a field has their size, as <code>misfit</code> has, a state in which they differ is refused by name. The word <code>:own</code> does not part what a text combines. A method with such a text is built by the numbers of the examples on every axis that <code>axes</code> calls <code>:own</code>, as on the axes of an array that <code>axes</code> does not name:</p><ul><li><p>two of these axes with one number of entries in the examples are one size, also where no text combines them. Give an axis that no text combines with the others another number of entries in its example. Where a field has that size, the refusal of a state that gives them different sizes names the arrays and says this;</p></li><li><p>an axis with one entry in its example is one entry in every state, whether <code>axes</code> calls it <code>:own</code> or does not name its array. Give the example more entries there;</p></li><li><p>an axis of 5 entries in its example is still no position, nor one of 7 the depth. A text that combines such an axis with the position is refused where the method is built, in words that point to <code>axes</code>.</p></li></ul></li><li><p><strong>Any other size is refused where the state is built,</strong> as the squared dimension of <code>vec(x * transpose(x))</code> is, and so is a length that a number in <code>inputs</code> gives: the state takes sizes from arrays. A chain, built at its prototype, holds such a field.</p></li><li><p><strong>The shapes of a method with an extension are worked out at two examples,</strong> of 5 and 18 coordinates and depths of 7 and 8. This is how it tells the dimension from a fixed 5. A text that fits the first example alone is refused there, as one that multiplies the position entry by entry by an added array of 5. Where the array is meant to have the size of the position, say so, as <code>axes=(; weights=(:dimension,))</code>.</p></li><li><p><strong>The length in <code>Vector{typeof(x)}(undef, n)</code></strong> is an integer, an input such as <code>max_depth</code> or a power of an input such as <code>2^max_depth</code>. Another expression in that place, as <code>max_depth + 1</code>, is refused where the text is defined. A name in that place stands for an integer, for an input that the text does not assign, for a field of such an input, or for a copy of one of these. Any other name is refused where the method is built, as after <code>levels = max_depth + 1</code>, since the build does not know its value. A call whose number is larger than the one that the array was made for is refused at its start: make a new state with the larger number, or write the larger arrays first and the number after them. In an emitted JAX module, plain <code>jax.jit</code> does not refuse a traced number that did not come through the module&#39;s writer for it.</p></li><li><p><strong>On a chain the example is the input&#39;s value</strong> in every chain, unless the prototype that a chain&#39;s state is made from has a field of that name.</p></li><li><p><strong>An example is refused</strong> under a name that the method has, under a name that no header takes, and for an input that no text of the observer reads.</p></li></ul><p>In the emitted JAX module an integer input has the integer type of JAX&#39;s mode, 32 bits unless <code>jax_enable_x64</code> is set. The C++ entry takes the added inputs in a typed record. A field that an initialiser of the record leaves out is 0, as C has it, and the call runs with 0. A record that is declared without an initialiser holds whatever its memory held, so its caller sets every field. The field of an input is its name behind <code>rk_</code>, as in <code>rk_limit</code>. The record of the results is <code>rk_result</code>, so an input named <code>result</code> has the field <code>rk_v_result</code>.</p><h2 id="Keep-a-running-statistic" tabindex="-1">Keep a running statistic <a class="header-anchor" href="#Keep-a-running-statistic" aria-label="Permalink to “Keep a running statistic”">​</a></h2><p>The package&#39;s accumulators are states with their own updates: <code>welford</code> for a running mean and covariance, <code>dual_averaging</code> for a step size, and <code>shifted_sums</code> for sums of values and of their squares. <a href="./samplers/warmup">The warm-up schedules</a> show their texts. The package does not export them; a text that holds one imports it by name, as in <code>using ReactiveKernelMethods: shifted_sums</code>. An observer holds an accumulator as a method of the package does, and calls its updates:</p><div class="language-julia" dir="ltr"><button title="Copy code" data-copied="Copied" class="copy"></button><span class="lang">julia</span><pre class="shiki shiki-themes github-light github-dark" style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;--shiki-light-bg:#fff;--shiki-dark-bg:#24292e;" tabindex="0" dir="ltr"><code><span class="line"><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF;">@kernel</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0;"> leaf_sums</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">() </span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">=</span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;"> begin</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">    sums </span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">=</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF;"> shifted_sums</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">(sum_from, sum_total, sum_squares; count</span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">=</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">sum_count)</span></span>
<span class="line"><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0;">    observe_initial!</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">(; z) </span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">=</span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;"> begin</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">        sum_count </span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">=</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF;"> 0</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">        sum_from </span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">=</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF;"> zero</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">(z</span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">.</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">position)</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">        sum_total </span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">=</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF;"> zero</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">(z</span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">.</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">position)</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">        sum_squares </span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">=</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF;"> zero</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">(z</span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">.</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">position)</span></span>
<span class="line"><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF;">        start!</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">(sums, z</span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">.</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">position)</span></span>
<span class="line"><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">    end</span></span>
<span class="line"><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0;">    observe_leaf!</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">(; z) </span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">=</span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;"> begin</span></span>
<span class="line"><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF;">        add!</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">(sums, z</span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">.</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">position)</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">        sum_count </span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">+=</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF;"> 1</span></span>
<span class="line"><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">    end</span></span>
<span class="line"><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">end</span></span></code></pre></div><ul><li><p><strong>The accumulator keeps its values in fields of the observer.</strong> The observer&#39;s own text assigns each of them, and that assignment is the field&#39;s start and its shape. An update of the accumulator writes those fields and nothing else of the method.</p></li><li><p><strong>A value that the accumulator only reads is an input in the observer&#39;s header,</strong> given where the accumulator is held, as <code>aim</code> is in <code>leaf_averaging</code> below.</p></li><li><p><strong><code>shifted_sums</code> reads how many values its sums hold, as <code>count</code>.</strong> Whoever holds the sums counts them, so the observer keeps the count in a field of its own: 0 where it starts the sums, and one more with each value it adds. Without <code>count=</code> the state is refused where it is held (&quot;has no value for its input count&quot;). With the count the sums give <code>sums.mean</code> and <code>sums.sd</code>, the mean and the corrected standard deviation of each coordinate; <code>sd</code> is NaN below two values.</p></li><li><p><strong>Each accumulator keeps its values in fields of its own.</strong> Two accumulators of one observer that are given the same field, and whose updates both write it, are refused when the method is built: the second would be the first, written once more. Two may read the same value. Nor does an accumulator write a value which another one keeps as its own, as <code>sums.delta</code> is: an update that assigns it is refused, whether the accumulator was given the value where it is held (<code>other = resets(sums.delta)</code>), or its update is told the value or handed the other accumulator at the call. It may read such a value.</p></li><li><p><strong>The arguments of an update mean what they mean in Julia.</strong> What an update is told where it is called, as <code>z.position</code> in <code>add!(sums, z.position)</code>, it reads. A write into an array that it is told, as <code>x[i] = v</code>, <code>x .= v</code> or <code>copy!(x, v)</code>, reaches the caller&#39;s array. An assignment to the name, as <code>x = 2 .* x</code>, gives the name a new value, and the caller&#39;s stays as it is. An update that assigns the name and then neither reads it for anything else nor returns it is refused when the method is built. Where the update both writes into the array and gives one of its two names another value, or where an equation gives the array, the update has a copy, and the method is refused if a later line misses a write. Return the new array there, as in <code>x = add!(x, y)</code>. A named tuple, a random stream or a state that is handed whole to an update is the caller&#39;s own: <code>copy!(r, q)</code> gives the caller&#39;s the whole value, <code>r.counter = 0</code> writes its field, and a random stream moves with each draw. An assignment to the name of a named tuple or a stream, as <code>r = (; r..., counter=0)</code> or <code>r = q</code>, gives the name a new value, and the caller&#39;s stays as it is. An update that writes into such an argument or draws from it, and gives the name another value in a later line, is refused when the method is built, and so is an assignment to the name of an argument that holds a state. Give the new value a name of its own there. If the update gives the caller&#39;s own name another value, as <code>d = (; d..., low=1.0)</code> in an update that is called as <code>act!(d)</code>, its argument stays what the call gave, as in Julia. An update that also writes into one of the two is refused there. An accumulator writes a field of the observer only where it was given that field where it is held. Two arguments still follow a later line without an error, where Julia&#39;s keep the value of the call: one that holds a state, after the update gives the caller&#39;s name of that state another state, and a field that an equation computes, in a named tuple, after a write to what the equation reads. Read the field in a line before.</p></li><li><p><strong>What is handed whole is no copy.</strong> An update that is handed the phase point <code>z</code> or another accumulator whole, and assigns a field of it, writes that field itself. The text is refused where the field is the method&#39;s, as every field of <code>z</code> is, and where the other accumulator keeps the field as its own. Where the field is one of the observer&#39;s own, the text is built and the write arrives. A second name for a record, as an equation <code>again = kept</code> gives one, is the same record and no copy, so a write through one name shows through the other.</p></li><li><p><strong><code>held = copy(z)</code> is a copy of the phase point.</strong> Its fields are fields of the observer, as <code>held_position</code> and <code>held_logdensity</code>, and <code>outputs</code> can name one. An observer that gives such a name a value of its own, as in <code>held_position = 2 .* z.position</code>, is refused: the two would be one value. The <code>inverse_mass</code> of a low-rank metric is no such record but one value with the metric&#39;s three parts, and an observer that copies it is refused when the method is built.</p></li></ul><p>A value that an accumulator computes is read with a dot, as a method of the package reads it. It is a quantity of the method under the accumulator&#39;s name: <code>averaging.step</code> is <code>averaging_step</code>. This observer tells <code>dual_averaging</code> the acceptance probability of each state of a transition, <code>exp(min(energy_error, 0))</code>:</p><div class="language-julia" dir="ltr"><button title="Copy code" data-copied="Copied" class="copy"></button><span class="lang">julia</span><pre class="shiki shiki-themes github-light github-dark" style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;--shiki-light-bg:#fff;--shiki-dark-bg:#24292e;" tabindex="0" dir="ltr"><code><span class="line"><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF;">@kernel</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0;"> leaf_averaging</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">(aim, step_size) </span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">=</span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;"> begin</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">    averaging </span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">=</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF;"> dual_averaging</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">(pace_mu, pace_m, pace_hbar, pace_log, pace_log_bar; target</span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">=</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">aim)</span></span>
<span class="line"><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0;">    observe_initial!</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">() </span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">=</span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;"> begin</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">        pace_mu </span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">=</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF;"> zero</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">(aim)</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">        pace_m </span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">=</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF;"> 0</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">        pace_hbar </span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">=</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF;"> zero</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">(aim)</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">        pace_log </span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">=</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF;"> zero</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">(aim)</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">        pace_log_bar </span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">=</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF;"> zero</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">(aim)</span></span>
<span class="line"><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF;">        restart!</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">(averaging, step_size)</span></span>
<span class="line"><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">    end</span></span>
<span class="line"><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0;">    observe_leaf!</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">(; energy_error) </span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">=</span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;"> begin</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">        rate </span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">=</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF;"> exp</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">(</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF;">min</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">(energy_error, </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF;">zero</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">(energy_error)))</span></span>
<span class="line"><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF;">        fit!</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">(averaging, rate)</span></span>
<span class="line"><span style="--shiki-light:#62687b;--shiki-dark:#818e99;">        # A value that the accumulator computes is read as a method of the package reads it.</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">        pace </span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">=</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;"> averaging</span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">.</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">step</span></span>
<span class="line"><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">    end</span></span>
<span class="line"><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">end</span></span></code></pre></div><p><code>observe_initial!</code> assigns the five fields, and <code>restart!</code> on the next line assigns them again. The first assignments are needed: a name given to an accumulator is a field of the observer only where the observer&#39;s own text assigns it, and that assignment is its type and its shape. A field that the text only updates, as <code>visited += 1</code> with no <code>visited = 0</code>, has neither: <code>reactive_nuts_method</code>, <code>nuts_segment_method</code> and <code>nuts_advance_method</code> refuse such an observer, with <code>cannot infer sampler layout for visited</code>.</p><p><strong>The build has to know the shape of the right side of that assignment.</strong> It knows that of dotted calls, of sums and of matrix products, also of a vector times a matrix of one row (<code>x * transpose(x)</code> or <code>x * x&#39;</code>), and <code>transpose(x) * y</code> of two vectors is a number, as in Julia; of several numbers that a pure function of Julia returns together (<code>half, rest = divrem(k, 2)</code>), of one number that such a function makes of a named tuple or a tuple of numbers (<code>width = gap_of((; low, high))</code>); of a number, or of several together, that a function marked <code>@traceable</code> makes of arrays (<code>near = all_near(before, after, 1e-9)</code>); and of a kernel of the module (<code>y = mine(x)</code>, with <code>mine</code> a <code>@kernel</code> of the same module; for one with several results, <code>r = mine(x)</code> and then <code>r.low</code>). An argument of such a call may be an expression, as in <code>y = mine(2 .* x)</code>, and the call may stand inside one, as in <code>y = z .+ mine(2 .* x) ./ 2</code>. On the interpreter and as compiled Julia the argument is computed once, before the kernel&#39;s equations, also where they read it twice. The tests compare the values in JAX and compiled C++ too. They count calls of the argument only in Julia. Such a call can give a keyword, leave out an argument that has a default, and have a splat, as a call of a Julia function can: <code>y = mine(x; rate=0.25)</code>, <code>y = mine(x)</code> and <code>y = mine(both...)</code>. Where a default is left out, the build runs nothing to find its shape: it knows that of a number, as <code>rate=0.5</code> and <code>last=length(x)</code> give one, and not that of an array, for which the refusal says to hand the argument over. A call that the kernel cannot take is refused where the text is defined, wherever it stands in the statement, in the words of ReactiveKernels and with the call as you wrote it: &quot;<code>mine(v = x)</code> gives the keyword <code>v</code>, but the kernel <code>mine</code> takes <code>v</code> by position: write <code>mine(x)</code>&quot;. A call of a kernel that is defined below the text is asked where the method is built. A function that a value of the method holds is not called: for <code>y = model.scale(x)</code> with an input <code>model</code>, give the function itself in <code>bindings=(; scale=...)</code> and write <code>y = scale(x)</code>, or call a function of the module. Among the equations of a state, <code>p = mine(x, y)</code> alone makes a phase point, which takes the name of a quantity for every input; there such a call stands inside a larger right side, or gives several results by their place, as in <code>low, high = mine(x; rate=0.25)</code>. <code>(; low, high) = mine(x, y)</code> makes a phase point there too. For its shape the kernel&#39;s equations are asked with the argument as it is written: with a transposed vector for <code>mine(transpose(x), y)</code>, as an equation that has <code>transpose(x)</code> in it is. After <code>r = transpose(x)</code>, the product <code>r * y</code> is refused, since a name keeps a transposed vector as a matrix of one row: write <code>dot(x, y)</code>, or <code>transpose(x) * y</code> in one equation. It is refused too where <code>r</code> started from a matrix of one row, and where an example in <code>hints</code> or an input is a transposed vector. So is an equation that reads <code>r</code> and has no shape that the build knows, also where its result has an example, and a function of <code>bindings</code> that is given <code>r</code>, unless the build knows one shape of its result for both. A comparison of such a part is refused as well: <code>r * y == 5.0</code> compares a number for the transposed vector, and a vector of one entry for the matrix. The same holds in a chain and for <code>r * y in (5.0, 6.0)</code>. The build does not see a comparison inside a function, neither in one of your own nor in one that you hand to <code>any</code>, <code>count</code> or <code>findfirst</code>: <code>any(v -&gt; v == 5.0, (r * y, z))</code> is built, and compiled Julia can give another value than Julia, without an error. The same holds for a generator over such parts, as <code>any(v == 5.0 for v in (r * y, z))</code>. Write <code>dot(x, y)</code> there in place of <code>r * y</code>, and give a function the vector <code>x</code> in place of <code>r</code>. The build also finds a transposed vector by the type that Julia infers, as in <code>r = transpose(f(x))</code> with a function <code>f</code> of your own. That type can leave open whether <code>r</code> is a transposed vector or a matrix. Then only a line that treats the two differently is refused. For a vector, write <code>r = vec(f(x))</code> and then <code>transpose(r) * y</code>. For a matrix, start from an array of its size and fill it: <code>r = zero(A)</code> and then <code>r .= f(x)</code>. Julia can also infer no type at all, as for an <code>f</code> whose branches return different number types. The method is built then. Compiled Julia stops at a result whose axes are not those of its example, and <code>jax_source</code> refuses a line whose result has another number of axes than its example, or can have, since JAX keeps a transposed vector like a vector. A method whose function reads a global without <code>const</code> is built too, and <code>jax_source</code> refuses it with the name of the global: declare it <code>const</code>, or make it an input. Where the build knows no shape, the method is refused with <code>cannot infer sampler layout for &lt;field&gt;</code>. The refusal shows the equation and names two ways out. In an observer the first one works: a line before that one starts the field from a value whose shape the build knows, as <code>zero(z.position)</code> does. The second one, <code>hints</code>, is for <code>compile_state_transition</code>; no builder that takes observers has that keyword.</p><p>For a call such as <code>near = all_near(before, after, 1e-9)</code>, put <code>@traceable</code> on the method Julia selects for those arguments. To infer the result from a recorded method, the builder checks that the method matches the call. You can omit keyword arguments that have defaults. Give positional arguments explicitly when filling in their defaults would select a method again. The mark records source for translation. It does not prove purity or make writes to inputs safe.</p><p>A copy such as <code>out = result</code> can give <code>result</code> the layout of <code>out</code>. A hint can also supply the layout. Neither determines which Julia method runs. For example, if <code>probe(v) = v[1]</code> is marked and an unmarked <code>probe(v::Vector{Float64}) = v[1] + 10</code> is more specific, <code>probe([2.0])</code> must give <code>12.0</code>. ReactiveKernelsJAX 0.1.23 could emit the broader method and give <code>2.0</code>. Version 0.1.24 corrected the selection. Version 0.1.25 could refuse this export when <code>v</code> had no annotation, even when the caller supplied <code>types=(; v=Vector{Float64})</code>. Version 0.1.26 uses the supplied type in that case. An explicit <code>v::AbstractVector</code> still allows views, so export can stop when the choice of method depends on whether <code>v</code> is a view.</p><p>ReactiveKernelsJAX 0.1.29 also accepts an explicit conversion to <code>Float32</code> after a choice between <code>Float64</code> and <code>Float32</code>, as in the HSGP scale. This works even when a helper returns the choice.</p><p>Regenerate affected modules with ReactiveKernelsJAX 0.1.31 or later. If the module uses prepared data, run <code>prepare_data</code> again.</p><p>The method is built and run as any other, here with both observers and an example of <code>aim</code>. <code>ext_target()</code> is the test&#39;s target, and <code>EXT_ARGS</code> holds its key, position, step size, inverse mass and depth limit:</p><div class="language-julia" dir="ltr"><button title="Copy code" data-copied="Copied" class="copy"></button><span class="lang">julia</span><pre class="shiki shiki-themes github-light github-dark" style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;--shiki-light-bg:#fff;--shiki-dark-bg:#24292e;" tabindex="0" dir="ltr"><code><span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">aim </span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">=</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF;"> 0.8</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">method </span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">=</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF;"> reactive_nuts_method</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">(; value_and_gradient</span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">=</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF;">ext_target</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">(), record_leaves</span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">=</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF;">true</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">,</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">    observers</span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">=</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">(leaf_averaging, leaf_sums), inputs</span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">=</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">(; aim))</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">state </span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">=</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF;"> reactive_nuts_state</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">(method; EXT_ARGS</span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">...</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">, inputs</span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">=</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">(; aim))</span></span>
<span class="line"><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF;">run!</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">(state, method)</span></span></code></pre></div><h3 id="Over-a-whole-run" tabindex="-1">Over a whole run <a class="header-anchor" href="#Over-a-whole-run" aria-label="Permalink to “Over a whole run”">​</a></h3><p>With <code>reactive_nuts_method</code> the loop over transitions is the caller&#39;s. A statistic begins at <code>observe_initial!</code> there, and one that goes on over several transitions is the caller&#39;s to carry: in as an input of the observer&#39;s own, out as an output.</p><div class="language-julia" dir="ltr"><button title="Copy code" data-copied="Copied" class="copy"></button><span class="lang">julia</span><pre class="shiki shiki-themes github-light github-dark" style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;--shiki-light-bg:#fff;--shiki-dark-bg:#24292e;" tabindex="0" dir="ltr"><code><span class="line"><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF;">@kernel</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0;"> tally</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">(counter) </span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">=</span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;"> begin</span></span>
<span class="line"><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0;">    observe_initial!</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">() </span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">=</span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;"> begin</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">        total </span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">=</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;"> counter</span></span>
<span class="line"><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">    end</span></span>
<span class="line"><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0;">    observe_leaf!</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">() </span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">=</span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;"> begin</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">        total </span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">+=</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF;"> 1</span></span>
<span class="line"><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">    end</span></span>
<span class="line"><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">end</span></span></code></pre></div><p><code>warmuphmc_method</code> and <code>fixed_dense_method</code> have the loop inside, and they keep an observer&#39;s fields in the chain&#39;s state. <strong>In a new state every field of an observer is zero, and a flag is <code>false</code>. A field keeps its value from one transition to the next and from one round to the next.</strong> A statistic over a whole run starts at <code>observe_chain_start!</code>, which each of the two chains calls once, before its first transition:</p><div class="language-julia" dir="ltr"><button title="Copy code" data-copied="Copied" class="copy"></button><span class="lang">julia</span><pre class="shiki shiki-themes github-light github-dark" style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;--shiki-light-bg:#fff;--shiki-dark-bg:#24292e;" tabindex="0" dir="ltr"><code><span class="line"><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF;">@kernel</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0;"> chain_moments</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">(eye) </span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">=</span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;"> begin</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">    moments </span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">=</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF;"> welford</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">(chain_n, chain_centre, chain_scatter; eye)</span></span>
<span class="line"><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0;">    observe_chain_start!</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">(; position) </span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">=</span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;"> begin</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">        chain_n </span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">=</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF;"> 0</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">        chain_centre </span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">=</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF;"> zero</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">(position)</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">        chain_scatter </span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">=</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF;"> zero</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">(eye)</span></span>
<span class="line"><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">    end</span></span>
<span class="line"><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0;">    observe_leaf!</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">(; z) </span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">=</span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;"> begin</span></span>
<span class="line"><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF;">        fit!</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">(moments, z</span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">.</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">position)</span></span>
<span class="line"><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">    end</span></span>
<span class="line"><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">end</span></span></code></pre></div><ul><li><p>The call stands in the chain&#39;s first round. The fields of a state that is read before that round are zero, whatever the observer starts them with.</p></li><li><p>A chain that goes on from the values another one carries has begun. It is not called again, and its fields are what they were.</p></li><li><p>The warm-up does not call the point when it restarts. An observer that begins again there names <code>restarts</code> in its header and compares it with the number it saw last.</p></li><li><p>A builder that takes examples refuses an observer that defines this point.</p></li></ul><p>The JAX module of <code>jax_source(method, warmuphmc_carried(method))</code> keeps each field that a routine writes, also one that no text reads, if it is a real number or an array of them. A name that an equation of the observer gives, as <code>doubled = 2 * limit</code>, is no value of the module: Julia computes it when it is read.</p><p><code>welford</code> reads <code>eye</code> beside its matrix, so <code>chain_scatter</code> takes its shape from <code>eye</code>, an array that the caller adds as <code>inputs=(; eye)</code>. A chain is built at its prototype, so the field has the array&#39;s own size there. A state of a method built by <code>reactive_nuts_method</code> gives it the size of the array that the state is given, as said above.</p><h2 id="Hold-the-tree-in-a-state-of-your-own" tabindex="-1">Hold the tree in a state of your own <a class="header-anchor" href="#Hold-the-tree-in-a-state-of-your-own" aria-label="Permalink to “Hold the tree in a state of your own”">​</a></h2><p>An observer reads a transition and changes nothing of it. A sampler that changes the metric, the step size or anything else between two transitions owns the step. Its state holds the NUTS tree and calls it:</p><div class="language-julia" dir="ltr"><button title="Copy code" data-copied="Copied" class="copy"></button><span class="lang">julia</span><pre class="shiki shiki-themes github-light github-dark" style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;--shiki-light-bg:#fff;--shiki-dark-bg:#24292e;" tabindex="0" dir="ltr"><code><span class="line"><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF;">@kernel</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0;"> scaled_nuts</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">(z, scales, trajectories, visited; step_size, max_depth, key, window) </span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">=</span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;"> begin</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">    tree </span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">=</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF;"> nuts</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">(z; step_size, max_depth, key, observe_leaf! </span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">=</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;"> see!)</span></span>
<span class="line"><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0;">    see!</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">(; z, energy_error) </span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">=</span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;"> begin</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">        visited </span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">+=</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF;"> 1</span></span>
<span class="line"><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">    end</span></span>
<span class="line"><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0;">    step!</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">() </span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">=</span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;"> begin</span></span>
<span class="line"><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF;">        step!</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">(tree)</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">        states </span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">=</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;"> tree</span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">.</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">n_states</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">        trajectories </span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">+=</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF;"> 1</span></span>
<span class="line"><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">        if</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;"> trajectories </span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">==</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;"> window</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">            z</span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">.</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">inverse_mass </span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">=</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;"> scales </span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">.*</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;"> scales</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">            trajectories </span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">=</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF;"> 0</span></span>
<span class="line"><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">        end</span></span>
<span class="line"><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">    end</span></span>
<span class="line"><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">end</span></span></code></pre></div><p><code>nuts_tree</code> makes the tree for a target, a rule and a metric. <code>bindings</code> gives it the name that the text calls:</p><div class="language-julia" dir="ltr"><button title="Copy code" data-copied="Copied" class="copy"></button><span class="lang">julia</span><pre class="shiki shiki-themes github-light github-dark" style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;--shiki-light-bg:#fff;--shiki-dark-bg:#24292e;" tabindex="0" dir="ltr"><code><span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">inputs </span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">=</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;"> (; z, scales, trajectories</span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">=</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF;">0</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">, visited</span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">=</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF;">0</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">, step_size, max_depth, key, window)</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">nuts </span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">=</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF;"> nuts_tree</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">(; value_and_gradient, rule</span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">=</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF;">:stan</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">, metric</span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">=</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF;">:diagonal</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">)</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">method </span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">=</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF;"> compile_state_transition</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">(scaled_nuts, </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF;">:step!</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">, inputs;</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">    bindings</span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">=</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">(; nuts), outputs</span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">=</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">(</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF;">:z</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">, </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF;">:trajectories</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">, </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF;">:visited</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">, </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF;">:states</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">))</span></span></code></pre></div><p><strong>Which of the two to take.</strong> Give an observer where you want to know something of a transition, such as a count, a largest value or a mean over its states. It works on every builder of a NUTS method, the chains among them. Hold the tree where your method does something with the result: here it sets a new metric after every <code>window</code> transitions.</p><p>The example assumes a target <code>value_and_gradient(position, control)</code> that fits the position. Its author supplies these values:</p><table tabindex="0"><thead><tr><th style="text-align:left;">Input</th><th style="text-align:left;">What it is</th><th style="text-align:left;">At the next call</th></tr></thead><tbody><tr><td style="text-align:left;"><code>z</code></td><td style="text-align:left;">the phase point, <code>(; position, inverse_mass)</code>, and <code>control</code> where the target reads it</td><td style="text-align:left;">the <code>z</code> that the method returned</td></tr><tr><td style="text-align:left;"><code>scales</code></td><td style="text-align:left;">one positive scale for each coordinate</td><td style="text-align:left;">the same</td></tr><tr><td style="text-align:left;"><code>trajectories</code>, <code>visited</code></td><td style="text-align:left;">the two counters, 0 at the first call</td><td style="text-align:left;">the values that the method returned</td></tr><tr><td style="text-align:left;"><code>step_size</code>, <code>max_depth</code></td><td style="text-align:left;">a positive step size and a depth limit from 1</td><td style="text-align:left;">the same</td></tr><tr><td style="text-align:left;"><code>key</code></td><td style="text-align:left;">what names the draws of the transition</td><td style="text-align:left;">a fresh key</td></tr><tr><td style="text-align:left;"><code>window</code></td><td style="text-align:left;">the number of transitions between two changes of the metric, from 1</td><td style="text-align:left;">the same</td></tr></tbody></table><ul><li><p><strong><code>step!(tree)</code> makes one transition of <code>z</code>.</strong> With the same key it gives the draw of <code>reactive_nuts_method</code>. An update that calls <code>step!(tree)</code> twice gives <code>key</code> a new value between the two calls. Otherwise both use the same draws.</p></li><li><p><strong>The metric is <code>z.inverse_mass</code>.</strong> It is a vector for <code>metric=:diagonal</code> and a matrix for <code>metric=:dense</code>. Assign it after <code>step!(tree)</code>, for the next transition. A listener runs inside a transition. One that writes <code>z</code>, what the tree was given, or a value from which an equation computes either is refused when the method is built.</p></li><li><p><strong><code>z</code> comes back with the fields that it was given.</strong> Give it <code>logdensity</code> and <code>gradient</code> too, the values at <code>position</code>, and they come back with the new position. A transition then does not evaluate the target at its first state.</p></li><li><p><strong><code>observe_leaf!</code> and <code>observe_initial!</code> take an update of your state.</strong> The points are those of an observer, and pass the same values: <code>z</code>, <code>energy_error</code> and <code>index</code> at a leaf. The update names those that it takes, and writes values of your state. A tree that is given no listener leaves no instruction for one in the program.</p></li><li><p><strong><code>visited</code> counts the leaves of all transitions, and <code>tree.n_states</code> those of the last one.</strong> Both count a leaf that diverged.</p></li><li><p><strong><code>tree.name</code> reads what the last transition returned,</strong> for the names of <code>nuts_outputs(method)</code>. Any other value of the tree is refused by name, since its text may change from one version to the next.</p></li><li><p><strong><code>divergence_threshold</code> is 1000</strong> where the line that holds the tree leaves it out.</p></li></ul><p>A state can hold several trees. Each has its own rule, metric, draws and limits. Trees that move the same <code>z</code> are made from the same target, metric and float type.</p><h2 id="Another-implicit-step-for-Riemannian-HMC" tabindex="-1">Another implicit step for Riemannian HMC <a class="header-anchor" href="#Another-implicit-step-for-Riemannian-HMC" aria-label="Permalink to “Another implicit step for Riemannian HMC”">​</a></h2><p><code>riemannian_hmc</code> opens its implicit step, <code>generalized_leapfrog!</code>. A routine bound under that name stands in its place. It takes what the step takes, and calls the step it replaces as <code>next</code>:</p><div class="language-julia" dir="ltr"><button title="Copy code" data-copied="Copied" class="copy"></button><span class="lang">julia</span><pre class="shiki shiki-themes github-light github-dark" style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;--shiki-light-bg:#fff;--shiki-dark-bg:#24292e;" tabindex="0" dir="ltr"><code><span class="line"><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF;">@kernel</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0;"> half_step!</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">(z; step_size, max_iterations, tolerance) </span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">=</span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;"> begin</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">    half </span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">=</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;"> step_size </span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">/</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF;"> 2</span></span>
<span class="line"><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">    return</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF;"> next</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">(z; step_size</span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">=</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">half, max_iterations, tolerance)</span></span>
<span class="line"><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">end</span></span></code></pre></div><div class="language-julia" dir="ltr"><button title="Copy code" data-copied="Copied" class="copy"></button><span class="lang">julia</span><pre class="shiki shiki-themes github-light github-dark" style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;--shiki-light-bg:#fff;--shiki-dark-bg:#24292e;" tabindex="0" dir="ltr"><code><span class="line"><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0;">build</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">(step_size, n_steps; kwargs</span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">...</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">) </span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">=</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF;"> riemannian_hmc</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">(rm_joint, rm_geometry; start</span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">...</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">, step_size, n_steps,</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">    cached</span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">=</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF;">rm_joint</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">(start</span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">.</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">position, ()), kwargs</span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">...</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">)</span></span></code></pre></div><p>The test builds the method with <code>build(0.125, 3; bindings=(; generalized_leapfrog! = half_step!))</code>, and its result is that of the standard method at half the step size.</p><p>In a routine that is bound so, <code>next</code> is the routine it replaces, whatever else has that name where the routine was written. The routine therefore means the same in every module. In every other text <code>next</code> is a name like any other. The routine reads its arguments and what they hold, and writes of the phase point what the standard step writes. An assignment to the name of an argument, as <code>step_size = step_size / 2</code>, changes the routine&#39;s own copy, so a routine that then reads the name nowhere is refused when the method is built.</p><h2 id="Another-step-size-rule-for-the-warm-up" tabindex="-1">Another step-size rule for the warm-up <a class="header-anchor" href="#Another-step-size-rule-for-the-warm-up" aria-label="Permalink to “Another step-size rule for the warm-up”">​</a></h2><p>The chain of <code>warmuphmc_method</code> holds its step-size rule as a state. <code>step_size_rule</code> has another state held in its place. The chain uses this much of a rule, and a rule gives all of it:</p><table tabindex="0"><thead><tr><th style="text-align:left;">What the chain uses</th><th style="text-align:left;"></th></tr></thead><tbody><tr><td style="text-align:left;">the input <code>target</code></td><td style="text-align:left;">the target acceptance rate</td></tr><tr><td style="text-align:left;">the update <code>restart!(step_size)</code></td><td style="text-align:left;">resets the rule. After a search or an adapting restart, the chain uses this exact step first</td></tr><tr><td style="text-align:left;">the update <code>fit!(acceptance)</code></td><td style="text-align:left;">updates the rule with one transition&#39;s acceptance rate</td></tr><tr><td style="text-align:left;">the value <code>step</code></td><td style="text-align:left;">the proposal after a fit, used for the next transition unless the chain restarts</td></tr><tr><td style="text-align:left;">the value <code>average</code></td><td style="text-align:left;">the step to keep when adaptation ends or an adapting epoch restarts</td></tr></tbody></table><div class="language-julia" dir="ltr"><button title="Copy code" data-copied="Copied" class="copy"></button><span class="lang">julia</span><pre class="shiki shiki-themes github-light github-dark" style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;--shiki-light-bg:#fff;--shiki-dark-bg:#24292e;" tabindex="0" dir="ltr"><code><span class="line"><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF;">@kernel</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0;"> kept_step</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">(log_step, told; target) </span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">=</span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;"> begin</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">    step </span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">=</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF;"> exp</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">(log_step)</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">    average </span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">=</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF;"> exp</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">(log_step)</span></span>
<span class="line"><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0;">    restart!</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">(step_size) </span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">=</span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;"> begin</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">        log_step </span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">=</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF;"> log</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">(step_size)</span></span>
<span class="line"><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">    end</span></span>
<span class="line"><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0;">    fit!</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">(acceptance) </span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">=</span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;"> begin</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">        told </span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">+=</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF;"> 1</span></span>
<span class="line"><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">    end</span></span>
<span class="line"><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">end</span></span></code></pre></div><p>The first transition after a search or an adapting restart uses the exact step passed to <code>restart!</code>. A custom rule that changes <code>step</code> during <code>restart!</code> can no longer override that first step. The chain takes the rule&#39;s proposal after <code>fit!</code>.</p><p>With an adaptation limit of <code>L &gt; 1</code>, the chain calls <code>fit!</code> after transitions 1 through <code>L - 1</code> of each epoch. It takes <code>average</code> after transition <code>L</code> or when restarting, even if the restart comes earlier. With a limit of 0 or 1, the chain skips <code>fit!</code> and searches again after a restart. In either case <code>average</code> must be safe to evaluate before a fit because <code>ifelse</code> can evaluate both arms.</p><p>The rule&#39;s other inputs are its own. The prototype carries them as <code>da_&lt;name&gt;</code>, so the prototype is built with the same rule and with their start:</p><div class="language-julia" dir="ltr"><button title="Copy code" data-copied="Copied" class="copy"></button><span class="lang">julia</span><pre class="shiki shiki-themes github-light github-dark" style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;--shiki-light-bg:#fff;--shiki-dark-bg:#24292e;" tabindex="0" dir="ltr"><code><span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">kept_prototype </span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">=</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF;"> warmuphmc_prototype</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">(Float64, </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF;">2</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">; small</span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">...</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">, step_size_rule</span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">=</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">kept_step,</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">    step_size_start</span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">=</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">(; log_step</span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">=</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF;">0.0</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">, told</span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">=</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF;">0</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">))</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">kept </span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">=</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF;"> rounds</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">(kept_prototype, </span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF;">60</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">; step_size_rule</span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">=</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">kept_step)</span></span></code></pre></div><p>A rule may hold a state in its own text, and that state may be the package&#39;s dual averaging (<code>using ReactiveKernelMethods: dual_averaging</code>). The rule gives it the rule&#39;s own values to keep and calls its updates from its own. The rule below adds nothing to dual averaging: its prototype carries the five values that the standard one carries, and a chain with it takes the step sizes of the standard chain. A rule that differs from dual averaging in one place starts from this text:</p><div class="language-julia" dir="ltr"><button title="Copy code" data-copied="Copied" class="copy"></button><span class="lang">julia</span><pre class="shiki shiki-themes github-light github-dark" style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;--shiki-light-bg:#fff;--shiki-dark-bg:#24292e;" tabindex="0" dir="ltr"><code><span class="line"><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF;">@kernel</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0;"> holds_averaging</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">(mu, m, hbar, log_step, log_step_bar; target) </span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">=</span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;"> begin</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">    inner </span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">=</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF;"> dual_averaging</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">(mu, m, hbar, log_step, log_step_bar; target)</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">    step </span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">=</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF;"> exp</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">(log_step)</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">    average </span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">=</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF;"> exp</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">(</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF;">ifelse</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">(m </span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">==</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF;"> 0</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">, log_step, log_step_bar))</span></span>
<span class="line"><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0;">    restart!</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">(step_size) </span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">=</span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;"> begin</span></span>
<span class="line"><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF;">        restart!</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">(inner, step_size)</span></span>
<span class="line"><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">    end</span></span>
<span class="line"><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0;">    fit!</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">(acceptance) </span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">=</span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;"> begin</span></span>
<span class="line"><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF;">        fit!</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">(inner, acceptance)</span></span>
<span class="line"><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">    end</span></span>
<span class="line"><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">end</span></span></code></pre></div><p>A rule&#39;s header may also name two counts of the chain. <code>epoch_transitions</code> is the number of transitions since the chain last restarted: the first <code>fit!</code> after a restart is told 1, and <code>restart!</code> itself is still told the count before it. <code>restarts</code> is the number of restarts, with the one under way. A window that closes without a restart changes neither count. An update of a rule writes the rule&#39;s own values, and not what it is told.</p><p>A rule state is taken by <code>warmuphmc_method</code> and by <code>warmuphmc_prototype</code>. <code>fixed_dense_method</code> has no such keyword. <code>nuts_segment_method</code> has a keyword of the same name that takes another thing: a <code>PureKernel</code> that the segment calls after every transition, as <code>dual_averaging_rule(float_type)</code> is. It refuses a rule state.</p><h2 id="Choose-the-texts-of-a-NUTS-method-by-a-type" tabindex="-1">Choose the texts of a NUTS method by a type <a class="header-anchor" href="#Choose-the-texts-of-a-NUTS-method-by-a-type" aria-label="Permalink to “Choose the texts of a NUTS method by a type”">​</a></h2><p>A stopping rule can be a value of a type besides the Symbols <code>:dynamichmc</code>, <code>:stan</code> and <code>:blackjax</code>. <code>DynamicHMCRule()</code>, <code>StanRule()</code> and <code>BlackJAXRule()</code> give the methods of those Symbols. <code>nuts_pieces(rule, metric)</code> returns the texts that a method is built from, and <code>merge(pieces, observer)</code> returns them with one more observer behind those they have.</p><p>The pieces say which rule they are of, and a method takes its test of a turn from them. So the pieces of <code>:stan</code> and of <code>StanRule()</code> give Stan&#39;s method wherever they are built from: under a builder that is given them as <code>pieces=</code>, under <code>warmuphmc_method</code>, which has no <code>rule</code>, and under a rule type of another package that builds on them. With pieces of DynamicHMC&#39;s rule or of Stan&#39;s a builder&#39;s <code>rule</code> is left out. Pieces of BlackJAX&#39;s rule are given together with <code>rule=:blackjax</code>, because the kernels of a method are those of the builder&#39;s <code>rule</code>. A <code>rule</code> of the package beside pieces that are of another rule is refused.</p><p>Another package describes its own method with a type and one method of <code>nuts_pieces</code>. In the excerpt <code>R</code> is the test file&#39;s name for this package, <code>const R = ReactiveKernelMethods</code>:</p><div class="language-julia" dir="ltr"><button title="Copy code" data-copied="Copied" class="copy"></button><span class="lang">julia</span><pre class="shiki shiki-themes github-light github-dark" style="--shiki-light:#24292e;--shiki-dark:#e1e4e8;--shiki-light-bg:#fff;--shiki-dark-bg:#24292e;" tabindex="0" dir="ltr"><code><span class="line"><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">struct</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;"> CountedRule </span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">&lt;:</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF;"> R.NUTSRule</span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;"> end</span></span>
<span class="line"><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">R</span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">.</span><span style="--shiki-light:#6F42C1;--shiki-dark:#B392F0;">nuts_pieces</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">(</span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">::</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF;">CountedRule</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">, metric</span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">::</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF;">Val</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">) </span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">=</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF;"> merge</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">(R</span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">.</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF;">nuts_pieces</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">(R</span><span style="--shiki-light:#c62739;--shiki-dark:#F97583;">.</span><span style="--shiki-light:#005CC5;--shiki-dark:#79B8FF;">DynamicHMCRule</span><span style="--shiki-light:#24292E;--shiki-dark:#E1E4E8;">(), metric), leaf_count)</span></span></code></pre></div><p>After <code>using ReactiveKernelMethods</code> a package writes the five exported names alone, and adds its method as <code>ReactiveKernelMethods.nuts_pieces(::CountedRule, metric::Val) = ...</code>.</p><p><code>reactive_nuts_method(; value_and_gradient, rule=CountedRule())</code> is then the method that <code>observers=(leaf_count,)</code> gives, and observers that its caller adds run behind the rule&#39;s own. The method can choose by the metric as well, as in <code>nuts_pieces(::CountedRule, ::Val{:dense})</code>.</p><p>A rule type of another package takes DynamicHMC&#39;s kernels in this version, whatever its pieces are built on. So its pieces are built on <code>DynamicHMCRule()</code>, as those of <code>CountedRule</code> are, or on <code>StanRule()</code>, whose texts are DynamicHMC&#39;s with another test of a turn. Pieces built on <code>BlackJAXRule()</code> are refused under such a type where the method is built. A method of BlackJAX&#39;s rule takes an observer by the keyword, as in <code>reactive_nuts_method(; value_and_gradient, rule=:blackjax, observers=(leaf_count,))</code>.</p><details class="kernel-full-source"><summary>Every text of this page, with its tests</summary><a href="/ReactiveKernelMethods.jl/dev/files/test/extensions.jl" download="extensions.jl">Download extensions.jl</a><pre tabindex="0" aria-label="extensions.jl"><code># Extending a method that is built from states (src/kernel_extensions.jl):
# observers at points, layers on open routines, a routine bound in place of
# another, a state held in place of another. Nothing it uses is exported. It
# runs in the suite (runtests.jl) and alone:
#
#     julia --project=test test/extensions.jl
#
# With RK_JAX_PYTHON set to a Python that has JAX, the emitted modules with an
# observer and with a layer are also run there. One emitted C++ source is
# compiled with the system&#39;s compiler and run, as test/nuts_cpp.jl does.
module KernelExtensions
using LinearAlgebra: I, dot
using Random: Xoshiro
using Test
import JSON
# The backend that a warm-up which adapts its centring names (\`ad_backend\`).
import DifferentiationInterface, Enzyme
using ReactiveKernelMethods
import ReactiveKernelsJAX
using ReactiveKernelsCpp
using ReactiveKernelMethods: @kernel, only_saves_work
using ReactiveKernels: @traceable
# The accumulators of the package, which an extension holds as a state of the method does.
using ReactiveKernelMethods: welford, dual_averaging, shifted_sums, leaf_recorder, sign_counts
const R = ReactiveKernelMethods

# \`sampler_example\`, \`printed_forms\`, \`julia_program\` and where the tracked
# programs of the documented samplers are.
include(joinpath(@__DIR__, &quot;..&quot;, &quot;examples&quot;, &quot;emit_samplers.jl&quot;))
# A C11 host for an entry of the portable record ABI, and a target that is a
# kernel (\`TARGET\`, \`gaussian\`), for the forms that hold a closed method.
include(&quot;portable_c_host.jl&quot;)
include(&quot;portable_gaussian.jl&quot;)

ext_gaussian(q, control) = (-dot(q, q) / 2, -q)
# The JAX default names the support module of the documented example; the run
# below binds its own target.
ext_target() = BlackBoxKernel(:eval; native=NativeBinding(ext_gaussian),
    jax=JAXBinding(&quot;rkm_nuts&quot;, &quot;value_gradient&quot;))
const EXT_ARGS = (; key=UInt64(731), position=[0.3, -0.2], control=(), step_size=0.25,
    inverse_mass=ones(2), max_depth=6)

# What a standard build takes as fixed.
standard_constants(rule; record) = R._nuts_constants(rule, :diagonal; record, observe=false)

# The entry of a NUTS method for \`outputs\` is the list of the package with the
# keyword \`outputs\`: \`nuts_inputs(method; outputs)\`, \`nuts_segment_inputs\` and
# \`nuts_advance_inputs\` likewise. Without the keyword a list is for the method&#39;s
# own outputs: a field of an observer that the method writes in a loop alone is
# read at entry where it is returned, and stands only in the list for it.

# A resolve with the list for \`outputs\` takes the schedule that the list was
# read off (\`_KeptSchedule\`, src/resolve_method.jl), as every resolve of this
# file with such a list does. Whether the list is kept with a schedule, and
# whether the program of that resolve is, as text, the program of a schedule
# made for the list.
function kept_and_anew(method, outputs)
    valid = nuts_inputs(method; outputs)
    kept = R._kept_schedule(method, valid, outputs) isa R._KeptSchedule
    anew = R._resolve_program(method, valid, outputs, :static, (), R._Scheduling())
    (; kept, same=program_text(resolve_method(method; valid, outputs)) == program_text(anew))
end

# One transition of the emitted Julia program from \`EXT_ARGS\`, and its text.
function emitted_julia(method, outputs)
    inputs, q = nuts_inputs(method; outputs), EXT_ARGS.position
    prototypes = reactive_nuts_prototypes(method; EXT_ARGS..., logdensity=first(ext_gaussian(q, ())), gradient=-q)
    native = prepare_julia(check_program(resolve_method(method; valid=inputs, outputs)), prototypes; gradient=:eval)
    destinations = map(name -&gt; prototypes[name] isa AbstractArray ? similar(prototypes[name]) : nothing, outputs)
    oracle!(gradient, q, control) = (gradient .= .-q; -dot(q, q) / 2)
    result = NamedTuple{outputs}(transition!(native, destinations, oracle!; inputs=Tuple(NamedTuple{inputs}(prototypes))))
    (; result, text=sprint(show, MIME&quot;text/plain&quot;(), julia_expr(native)))
end

# The same transition of the emitted JAX module: the scalar outputs \`names\`,
# and what an observer&#39;s arrays hold. \`inputs\` are the inputs that an extension
# added: \`pack_inputs\` takes them behind its own arguments, and so does the
# step of the package&#39;s helper \`rkm_nuts.bind_nuts\`, which is run beside it.
# With \`held\` it is run with a depth limit that a traced function holds too.
function emitted_jax(python, source, names; inputs=(;), position=EXT_ARGS.position, held=false)
    more = join(&quot;, $name=$value&quot; for (name, value) in pairs(inputs))
    mktempdir() do directory
        write(joinpath(directory, &quot;extended.py&quot;), source)
        write(joinpath(directory, &quot;run.py&quot;), &quot;&quot;&quot;
            import sys
            sys.dont_write_bytecode = True
            sys.path.insert(0, $(repr(directory)))
            sys.path.insert(0, $(repr(joinpath(dirname(@__DIR__), &quot;python&quot;))))
            import jax
            jax.config.update(&quot;jax_enable_x64&quot;, True)
            import jax.numpy as jnp
            import extended

            def joint(q, control):
                return -jnp.dot(q, q) / 2, -q

            compiled = extended.bind(eval=joint)
            q = jnp.asarray($(repr(position)), dtype=jnp.float64)
            args = extended.pack_inputs(jax.random.key(731), q, joint(q, ())[0], -q, $(EXT_ARGS.step_size),
                jnp.ones_like(q), (), $(EXT_ARGS.max_depth), 1000.0$more)
            out = dict(zip(compiled.OUTPUTS, jax.jit(compiled.transition)(*args)))
            n = int(out[&quot;n_states&quot;])
            for name in $(repr(collect(String.(names)))):
                print(name, float(out[name]))
            if &quot;energy_errors&quot; in out:
                print(&quot;tape_worst&quot;, float(jnp.max(jnp.abs(out[&quot;energy_errors&quot;][1:n + 1]))))
            if &quot;energies&quot; in out:
                print(&quot;rows&quot;, int(out[&quot;energies&quot;].shape[0]))
            if &quot;seen_scatter&quot; in out:
                leaves = out[&quot;leaf_positions&quot;][1:n + 1]
                centre = jnp.mean(leaves, axis=0)
                spread = leaves - centre
                print(&quot;centre_gap&quot;, float(jnp.max(jnp.abs(out[&quot;seen_centre&quot;] - centre))))
                print(&quot;scatter_gap&quot;, float(jnp.max(jnp.abs(out[&quot;seen_scatter&quot;] - spread.T @ spread))))
            if &quot;over&quot; in out:
                edges, errors = $(get(inputs, :edges, &quot;None&quot;)), jnp.abs(out[&quot;energy_errors&quot;][1:n + 1])
                print(&quot;over_gap&quot;, float(jnp.max(jnp.abs(out[&quot;over&quot;] - jnp.sum(errors[:, None] &gt; edges, axis=0)))))
                print(&quot;margin_gap&quot;, float(jnp.max(jnp.abs(out[&quot;margin&quot;] - (errors[-1] - edges)))))
            if &quot;exceeded&quot; in out:
                limit = $(get(inputs, :limit, 0.0))
                print(&quot;tape_exceeded&quot;, int(jnp.sum(jnp.abs(out[&quot;energy_errors&quot;][1:n + 1]) &gt; limit)))
                import rkm_nuts
                step = rkm_nuts.bind_nuts(extended, value_and_gradient=joint, max_depth=$(EXT_ARGS.max_depth))
                bound = jax.jit(step)(jax.random.key(731), q, joint(q, ())[0], -q, $(EXT_ARGS.step_size),
                    jnp.ones_like(q), ()$more)
                print(&quot;bound_same&quot;, int(all(bool(jnp.array_equal(bound[k], out[k], equal_nan=True)) for k in out)))
                # Neither takes a depth limit of 0.
                refused = 0
                for call in (lambda: rkm_nuts.bind_nuts(extended, value_and_gradient=joint, max_depth=0),
                             lambda: extended.pack_inputs(jax.random.key(731), q, 0.0, -q, 0.25, jnp.ones_like(q), (),
                                                          0, 1000.0$more)):
                    try:
                        call()
                    except ValueError as error:
                        refused += &quot;max_depth must be in 1:62&quot; in str(error)
                print(&quot;depth_refused&quot;, refused)
                if $(held ? &quot;True&quot; : &quot;False&quot;):
                    # The limit as an array that a traced function holds: its value is known, and a comparison of it is
                    # traced. \`pack_inputs\` and the transition take it so, and refuse 0. The numbers are arguments, as in
                    # the call above: held, JAX would compute with constants, and a last digit could differ.
                    at = compiled.INPUTS.index(&quot;max_depth&quot;)

                    def holding(workspace, limit):
                        def run(key, q, logdensity, gradient, step_size, inverse_mass):
                            given = extended.pack_inputs(key, q, logdensity, gradient, step_size, inverse_mass, (),
                                workspace, 1000.0$more)
                            return compiled.transition(*given[:at], limit, *given[at + 1:])
                        return dict(zip(compiled.OUTPUTS, jax.jit(run)(jax.random.key(731), q, joint(q, ())[0], -q,
                            $(EXT_ARGS.step_size), jnp.ones_like(q))))

                    deep, none = jnp.asarray($(EXT_ARGS.max_depth)), jnp.asarray(0)
                    same = holding(deep, deep)
                    print(&quot;held_same&quot;, int(all(bool(jnp.array_equal(same[k], out[k], equal_nan=True)) for k in out)))
                    refused = 0
                    for limits in ((none, deep), (deep, none)):
                        try:
                            holding(*limits)
                        except ValueError as error:
                            refused += &quot;max_depth must be in 1:62&quot; in str(error)
                    print(&quot;held_refused&quot;, refused)
            &quot;&quot;&quot;)
        printed = read(setenv(\`$python $(joinpath(directory, &quot;run.py&quot;))\`, merge(ENV, Dict(&quot;JAX_PLATFORMS&quot; =&gt; &quot;cpu&quot;))), String)
        Dict(String(first(split(line))) =&gt; parse(Float64, last(split(line))) for line in split(printed, &#39;\\n&#39;; keepempty=false))
    end
end

# What \`pack_inputs\` of an emitted module of single precision makes of the
# inputs that an extension added, \`limit\` and \`counter\` unless \`given\` names
# others: their types in its result, at the places \`at\`, and for each of
# \`others\` (the inputs as Python writes them) whether it takes them or what it
# says. \`x64\` is JAX&#39;s \`jax_enable_x64\`, which is off where nobody sets it.
function packed_jax(python, source, at, others; given=&quot;limit=0.5, counter=7&quot;, x64=true)
    dtypes = join((&quot;print($(repr(String(name))), args[$place].dtype)&quot; for (name, place) in pairs(at)), &quot;\\n&quot;)
    mktempdir() do directory
        write(joinpath(directory, &quot;extended.py&quot;), source)
        write(joinpath(directory, &quot;pack.py&quot;), &quot;&quot;&quot;
            import sys
            sys.dont_write_bytecode = True
            sys.path.insert(0, $(repr(directory)))
            sys.path.insert(0, $(repr(joinpath(dirname(@__DIR__), &quot;python&quot;))))
            import jax
            jax.config.update(&quot;jax_enable_x64&quot;, $(x64 ? &quot;True&quot; : &quot;False&quot;))
            import jax.numpy as jnp
            import extended

            q = jnp.asarray([0.3, -0.2], dtype=jnp.float32)

            def pack(**added):
                return extended.pack_inputs(jax.random.key(731), q, 0.0, -q, 0.25, jnp.ones_like(q), (), 6, 1000.0, **added)

            args = pack($given)
            $dtypes
            for added in ($(join(others, &quot;, &quot;)),):
                try:
                    pack(**added)
                    print(&quot;taken&quot;)
                except ValueError as refusal:
                    print(&quot;refused:&quot;, refusal)
            &quot;&quot;&quot;)
        printed = read(setenv(\`$python $(joinpath(directory, &quot;pack.py&quot;))\`, merge(ENV, Dict(&quot;JAX_PLATFORMS&quot; =&gt; &quot;cpu&quot;))), String)
        String.(split(printed, &#39;\\n&#39;; keepempty=false))
    end
end
host_calls(text) = count(r&quot;pure_callback|io_callback|host_callback|debug\\.callback|debug\\.print&quot;, text)

# The list that a Python driver builds a chain&#39;s state from (\`warmuphmc_state_spec\`), as a Python literal.
python_literal(x::Bool) = x ? &quot;True&quot; : &quot;False&quot;
python_literal(x::Integer) = string(x)
python_literal(x::AbstractFloat) = repr(Float64(x))
python_literal(x::AbstractString) = repr(String(x))
python_literal(x::Union{Tuple,AbstractVector}) = &quot;[&quot; * join((python_literal(v) for v in x), &quot;, &quot;) * &quot;]&quot;
python_literal(x::NamedTuple) = &quot;{&quot; * join((&quot;$(repr(String(k))): $(python_literal(v))&quot; for (k, v) in pairs(x)), &quot;, &quot;) * &quot;}&quot;

# Rounds of the emitted JAX module of a warm-up whose observers are
# \`run_moments\`, \`run_sums\`, \`chain_moments\`, \`counts_starts\`,
# \`leaves_of_epoch\` and \`notes_only\` (below), for three chains from the state
# list \`spec\`: what a new state holds of the observers&#39; fields, whether the
# count of leaves is kept from round to round, whether what is only noted is
# there, how far Welford&#39;s moments are from the same statistic of the plain
# sums at the end, and whether each chain called the point of its start once,
# with moments that agree with those of the flag.
function chain_jax(python, source, spec; rounds=60)
    mktempdir() do directory
        write(joinpath(directory, &quot;chain.py&quot;), source)
        write(joinpath(directory, &quot;run.py&quot;), &quot;&quot;&quot;
            import sys
            sys.dont_write_bytecode = True
            sys.path.insert(0, $(repr(directory)))
            sys.path.insert(0, $(repr(joinpath(dirname(@__DIR__), &quot;python&quot;))))
            import jax
            jax.config.update(&quot;jax_enable_x64&quot;, True)
            import jax.numpy as jnp
            import numpy as np
            import chain
            from rkm_state import quorum_thresholds
            from rkm_warmuphmc import warmuphmc_state

            def joint(q, control):
                return -jnp.dot(q, q) / 2, -q

            bound = chain.bind(value_and_gradient=joint)
            spec = $(python_literal(spec))
            states = [warmuphmc_state(bound, spec, key=jax.random.key(seed), position=[0.3, -0.2],
                                      inverse_mass=[1.0, 1.0], dtype=jnp.float64) for seed in (11, 12, 13)]
            batch = jax.tree.map(lambda *xs: jnp.stack(xs), *states)

            def read(states, name):
                return np.asarray(states[0][bound.QUANTITIES.index(name)])

            fields = (&quot;begun&quot;, &quot;run_n&quot;, &quot;run_centre&quot;, &quot;run_scatter&quot;, &quot;counting&quot;, &quot;trees&quot;, &quot;plain_n&quot;, &quot;plain_sum&quot;,
                      &quot;plain_outer&quot;, &quot;chain_n&quot;, &quot;chain_centre&quot;, &quot;chain_scatter&quot;, &quot;started&quot;, &quot;starts&quot;, &quot;trees_since&quot;,
                      &quot;start_position&quot;, &quot;seen_restarts&quot;, &quot;epoch_leaves&quot;, &quot;noting&quot;, &quot;leaves&quot;, &quot;noted_leaf&quot;,
                      &quot;noted_error&quot;, &quot;noted_pair_twice&quot;, &quot;noted_pair_position&quot;, &quot;noted_energy&quot;, &quot;keeper_newest&quot;)
            print(&quot;new_zero&quot;, int(all(not np.any(read(batch, name)) for name in fields)))
            run, judge = jax.jit(bound.round_quorum), jax.jit(bound.judge_quorum)
            carry = jax.jit(bound.begin_quorum, static_argnums=1)(batch, 2, quorum_thresholds())
            counts = [read(carry.states, &quot;run_n&quot;)]
            for _ in range($rounds):
                carry = judge(run(carry))
                counts.append(read(carry.states, &quot;run_n&quot;))
            counts = np.stack(counts)
            print(&quot;kept&quot;, int(np.all(np.diff(counts, axis=0) &gt;= 0)))
            print(&quot;least_count&quot;, int(counts[-1].min()))
            print(&quot;least_trees&quot;, int(read(carry.states, &quot;trees&quot;).min()))
            n = read(carry.states, &quot;plain_n&quot;)
            print(&quot;same_count&quot;, int(np.array_equal(counts[-1], n)))
            print(&quot;one_start&quot;, int(np.all(read(carry.states, &quot;starts&quot;) == 1)
                                   and np.array_equal(read(carry.states, &quot;trees_since&quot;), read(carry.states, &quot;trees&quot;))
                                   and np.array_equal(read(carry.states, &quot;chain_n&quot;), n)
                                   and np.all(read(carry.states, &quot;start_position&quot;) == np.array([0.3, -0.2]))))
            print(&quot;start_gap&quot;, max(float(np.max(np.abs(read(carry.states, &quot;chain_&quot; + name) - read(carry.states, &quot;run_&quot; + name))))
                                   for name in (&quot;centre&quot;, &quot;scatter&quot;)))
            print(&quot;noted&quot;, int(all(np.array_equal(read(carry.states, name), n)
                                   for name in (&quot;leaves&quot;, &quot;noted_leaf&quot;, &quot;keeper_newest&quot;))
                               and np.array_equal(read(carry.states, &quot;noted_pair_twice&quot;), 2 * n)
                               and all(np.all(np.isfinite(read(carry.states, name))) and np.any(read(carry.states, name))
                                       for name in (&quot;noted_error&quot;, &quot;noted_pair_position&quot;, &quot;noted_energy&quot;))))
            centre = read(carry.states, &quot;plain_sum&quot;) / n[:, None]
            scatter = read(carry.states, &quot;plain_outer&quot;) - n[:, None, None] * centre[:, :, None] * centre[:, None, :]
            print(&quot;centre_gap&quot;, float(np.max(np.abs(read(carry.states, &quot;run_centre&quot;) - centre))))
            print(&quot;scatter_gap&quot;, float(np.max(np.abs(read(carry.states, &quot;run_scatter&quot;) - scatter)
                                              / np.maximum(np.abs(scatter), 1.0))))
            &quot;&quot;&quot;)
        printed = read(setenv(\`$python $(joinpath(directory, &quot;run.py&quot;))\`, merge(ENV, Dict(&quot;JAX_PLATFORMS&quot; =&gt; &quot;cpu&quot;))), String)
        Dict(String(first(split(line))) =&gt; parse(Float64, last(split(line))) for line in split(printed, &#39;\\n&#39;; keepempty=false))
    end
end

# ---- Case 1: a value at every leaf, and one per transition -----------------

# The energy of every state of the trajectory, by the number of the state, and
# the largest energy error of the transition.
@kernel energy_watch(max_depth) = begin
    observe_initial!(; z) = begin
        worst = zero(z.energy)
        energies = Vector{typeof(worst)}(undef, 2^max_depth)
        energies[1] = z.energy
    end
    observe_leaf!(; z, energy_error, index) = begin
        worst = max(worst, abs(energy_error))
        energies[index + 1] = z.energy
    end
end

# The same observer with ten entries, whatever the depth. Its method is built; no state of a NUTS method
# has a size for that axis to follow.
@kernel ten_bins() = begin
    observe_initial!(; z) = begin
        worst_seen = zero(z.energy)
        bins = Vector{typeof(worst_seen)}(undef, 10)
        bins[1] = z.energy
    end
    observe_leaf!(; z, energy_error) = begin
        worst_seen = max(worst_seen, abs(energy_error))
    end
end
# A length that the text computes and names first, as the length itself and as the power of one.
@kernel names_its_length(max_depth) = begin
    observe_initial!(; z) = begin
        worst_level = zero(z.energy)
        levels = max_depth + 1
        by_level = Vector{typeof(worst_level)}(undef, levels)
        by_level[1] = z.energy
    end
end
@kernel names_its_power(max_depth) = begin
    observe_initial!(; z) = begin
        worst_level = zero(z.energy)
        levels = max_depth + 1
        by_leaf = Vector{typeof(worst_level)}(undef, 2^levels)
        by_leaf[1] = z.energy
    end
end
# A length that the run chooses, and in a state alone one that a loop counts.
@kernel chooses_its_length(max_depth) = begin
    observe_initial!(; z) = begin
        worst_level = zero(z.energy)
        levels = ifelse(z.energy &gt; 0, max_depth, 3)
        by_choice = Vector{typeof(worst_level)}(undef, levels)
        by_choice[1] = z.energy
    end
end
@kernel counts_its_length(x, n) = begin
    go!() = begin
        for i in 1:n
            rows = Vector{typeof(x)}(undef, i)
            rows[i] = i * x
            taken = rows[i]
        end
    end
end
# A length that is a copy of an input first and then gets another value, and in a state alone an input that the
# text assigns and a name with one integer or another.
@kernel raises_its_length(max_depth) = begin
    observe_initial!(; z) = begin
        worst_level = zero(z.energy)
        levels = max_depth
        levels = levels + 1
        by_raised = Vector{typeof(worst_level)}(undef, levels)
        by_raised[1] = z.energy
    end
end
@kernel changes_its_length(x, n, wide) = begin
    raise!() = begin
        n = n + 1
        rows = Vector{typeof(x)}(undef, n)
        rows[1] = x
        taken = rows[1]
    end
    pick!() = begin
        levels = 3
        if wide
            levels = 5
        end
        rows = Vector{typeof(x)}(undef, levels)
        rows[1] = x
        taken = rows[1]
    end
end
# A copy of the second input. The test hands it a group of two values for the first.
@kernel takes_a_pair(pair, m) = begin
    beside = m
end
# Every form of a length that is taken. Each update writes and reads the last entry that the length gives with
# \`n = 3\` and \`sizes.count = 5\`, so an array with fewer entries fails.
@kernel knows_its_length(x, n, sizes, wide) = begin
    by_integer!() = begin
        rows = Vector{typeof(x)}(undef, 4)
        rows[4] = 2 * x
        taken = rows[4]
    end
    by_input!() = begin
        rows = Vector{typeof(x)}(undef, n)
        rows[3] = 2 * x
        taken = rows[3]
    end
    by_power!() = begin
        rows = Vector{typeof(x)}(undef, 2^n)
        rows[8] = 2 * x
        taken = rows[8]
    end
    by_field!() = begin
        rows = Vector{typeof(x)}(undef, sizes.count)
        rows[5] = 2 * x
        taken = rows[5]
    end
    by_named_integer!() = begin
        levels = 4
        rows = Vector{typeof(x)}(undef, levels)
        rows[4] = 2 * x
        taken = rows[4]
    end
    by_copy!() = begin
        levels = n
        rows = Vector{typeof(x)}(undef, 2^levels)
        rows[8] = 2 * x
        taken = rows[8]
    end
    by_copied_field!() = begin
        levels = sizes.count
        rows = Vector{typeof(x)}(undef, levels)
        rows[5] = 2 * x
        taken = rows[5]
    end
    by_two_copies!() = begin
        levels = n
        if wide
            levels = n
        end
        rows = Vector{typeof(x)}(undef, levels)
        rows[3] = 2 * x
        taken = rows[3]
    end
end
# A length under a name that is a copy of an input: its value is the input&#39;s.
@kernel copies_its_length(max_depth) = begin
    observe_initial!(; z) = begin
        worst_level = zero(z.energy)
        copied_depth = max_depth
        by_copy = Vector{typeof(worst_level)}(undef, copied_depth)
        by_copy[1] = z.energy
    end
end

# A second observer, which takes none of the values the points pass.
@kernel leaf_count() = begin
    observe_initial!() = begin
        visited = 0
    end
    observe_leaf!() = begin
        visited += 1
    end
end
# The method already has an energy. Only visited belongs to either observer.
@kernel count_from_local() = begin
    observe_initial!() = begin
        local energy = 0
        visited = energy
    end
    observe_leaf!() = begin
        visited += 1
    end
end
@kernel count_from_let() = begin
    observe_initial!() = begin
        visited = let
            local energy = 0
            energy
        end
    end
    observe_leaf!() = begin
        visited += 1
    end
end

# Two sums of the positions in an array of the observer&#39;s own, which an accumulator writes into through its argument. The
# second accumulator also reads the array there. Earlier versions refused both. An accumulator as the second one that is
# called at the start of each tree alone, as for \`started\` here, was built, and left the field at zero without a word.
@kernel adds_into(n) = begin
    add!(r, x) = begin
        r .= r .+ x
        n += 1
    end
end
@kernel adds_into_and_reads(n, newest) = begin
    add!(r, x) = begin
        r .+= x
        newest = sum(r)
        n += 1
    end
end
@kernel sums_through_arguments() = begin
    adds = adds_into(n_added)
    reads = adds_into_and_reads(n_read, newest)
    starts = adds_into_and_reads(n_started, at_start)
    observe_initial!(; z) = begin
        n_added, n_read, n_started, newest, at_start = 0, 0, 0, 0.0, 0.0
        by_line, added, added_and_read, started = zero(z.position), zero(z.position), zero(z.position), zero(z.position)
        add!(starts, started, z.position)
    end
    observe_leaf!(; z) = begin
        by_line = by_line .+ z.position
        add!(adds, added, z.position)
        add!(reads, added_and_read, z.position)
    end
end

# \`leaf_count\` without its start: the observer updates a field that its text never starts.
@kernel counts_unstarted() = begin
    observe_leaf!() = begin
        unstarted += 1
    end
end

# An observer with an input of its own.
@kernel error_count(limit) = begin
    observe_initial!() = begin
        exceeded = 0
    end
    observe_leaf!(; energy_error) = begin
        if abs(energy_error) &gt; limit
            exceeded += 1
        end
    end
end

# An observer whose input has the name of a variable of the JAX entry: \`counter\`
# is one of \`pack_inputs\`.
@kernel tally(counter) = begin
    observe_initial!() = begin
        total = counter
    end
    observe_leaf!() = begin
        total += 1
    end
end

# The two names that the lowering gives a routine&#39;s value in the method&#39;s own text, each as an input of an observer&#39;s
# own, and one as a field. In the method they stand for numbers and for arrays of the position&#39;s length, and here
# \`result\` is an integer and \`value\` an array of another length.
@kernel takes_result(result) = begin
    observe_initial!() = begin
        kept = 2 * result
    end
end
@kernel takes_value(value) = begin
    observe_initial!() = begin
        shares = sum(value)
    end
end
@kernel keeps_value() = begin
    observe_initial!() = begin
        value = 0
    end
    observe_leaf!() = begin
        value += 1
    end
end

# An observer whose input is a flag that its text reads as a bare condition:
# no kernel takes the flag.
@kernel gated_count(enabled) = begin
    observe_initial!() = begin
        gated_leaves = 0
    end
    observe_leaf!() = begin
        if enabled
            gated_leaves += 1
        end
    end
end

const WATCHED = (:worst, :visited, :energies)

@testset &quot;the standard programs are the tracked ones, byte for byte&quot; begin
    tracked(kind, name) = read(joinpath(SAMPLER_PROGRAMS, kind, name), String)
    # The documented NUTS example: BlackJAX&#39;s rule, through \`reactive_nuts_method\`.
    nuts = sampler_example(joinpath(SAMPLER_EXAMPLES, &quot;nuts.jl&quot;))
    forms = printed_forms(nuts.method, nuts.program)
    @test forms.program == tracked(&quot;programs&quot;, &quot;nuts.txt&quot;)
    @test forms.method == tracked(&quot;methods&quot;, &quot;nuts.txt&quot;)
    @test julia_program(nuts.native) == tracked(&quot;julia&quot;, &quot;nuts.jl&quot;)
    @test jax_nuts_source(nuts.method) == tracked(&quot;jax&quot;, &quot;nuts.py&quot;)
    # (The stored programs of the other samplers, the leaf step among them,
    # are held by test/sampler_programs.jl.)
    # Every rule, with and without the tape: the pieces without an observer
    # give the program of the states alone.
    for rule in (:dynamichmc, :stan, :blackjax), record in (false, true)
        method = reactive_nuts_method(; value_and_gradient=nuts.target, rule, record_leaves=record)
        states = R.kernel_method(R._nuts_source(Float64, :diagonal, record), R._nuts_states(rule), :step!;
            bindings=R._nuts_bindings(Float64, rule, :diagonal, nuts.target, nuts_randomness()),
            constants=standard_constants(rule; record), phases=(; z=R.euclidean_phasepoint))
        # The public NUTS builder puts this entry condition ahead of those that the states bring with them.
        pushfirst!(states.graph.conditions, R._EntryRange(R._EntryPath(:max_depth, (), ()), R._NUTS_DEPTHS))
        text(m) = program_text(resolve_method(m; valid=nuts_inputs(m), outputs=nuts_outputs(m)))
        @test method_text(method) == method_text(states)
        @test text(method) == text(states)
    end
end

@testset &quot;observers listen at every leaf and leave the draws as they are&quot; begin
    target = ext_target()
    plain = reactive_nuts_method(; value_and_gradient=target)
    # The cost of building: the states alone (what the method was built from
    # before there were points), the pieces without an observer, and with one.
    seconds_states = @elapsed R.kernel_method(R._nuts_source(Float64, :diagonal, false), R._nuts_states(:dynamichmc), :step!;
        bindings=R._nuts_bindings(Float64, :dynamichmc, :diagonal, target, nuts_randomness()),
        constants=standard_constants(:dynamichmc; record=false), phases=(; z=R.euclidean_phasepoint))
    seconds_plain = @elapsed reactive_nuts_method(; value_and_gradient=target)
    seconds_watched = @elapsed reactive_nuts_method(; value_and_gradient=target, observers=(energy_watch,))
    # The first build with an observer also compiles the observer&#39;s own text.
    seconds_watched_again = @elapsed reactive_nuts_method(; value_and_gradient=target, observers=(energy_watch,))
    @info &quot;building the method, in this process&quot; seconds_states seconds_plain seconds_watched seconds_watched_again
    watched = reactive_nuts_method(; value_and_gradient=target, record_leaves=true,
        observers=(energy_watch, leaf_count))

    a = reactive_nuts_state(plain; EXT_ARGS...)
    b = reactive_nuts_state(watched; EXT_ARGS...)
    run!(a, plain)
    run!(b, watched)
    n = read!(b, :n_states)
    @test n &gt; 1
    # An observer writes nothing the method reads, so this is exact.
    @test all(name -&gt; isequal(read!(a, name), read!(b, name)), nuts_outputs(plain))
    errors = read!(b, :energy_errors)
    @test read!(b, :worst) == maximum(abs, errors[2:n + 1])
    @test read!(b, :visited) == n
    for observer in (count_from_local, count_from_let)
        @test observer.fields == (:visited,)
        counting = reactive_nuts_method(; value_and_gradient=target, observers=(observer,))
        result, _ = emitted_julia(counting, (nuts_outputs(counting)..., :visited))
        @test result.visited == result.n_states == n
    end
    energies = read!(b, :energies)
    @test length(energies) == 1 &lt;&lt; EXT_ARGS.max_depth
    @test energies[1] == read!(b, :energy0)
    @test energies[1:n + 1] ≈ read!(b, :energy0) .- errors[1:n + 1]

    # An accumulator that writes into the array that it is told writes the observer&#39;s field.
    told = reactive_nuts_method(; value_and_gradient=target, observers=(sums_through_arguments,))
    summed = reactive_nuts_state(told; EXT_ARGS...)
    run!(summed, told)
    by_line = read!(summed, :by_line)
    @test !iszero(by_line) &amp;&amp; read!(summed, :added) == read!(summed, :added_and_read) == by_line
    @test read!(summed, :n_added) == read!(summed, :n_read) == n &amp;&amp; read!(summed, :newest) == sum(by_line)
    @test read!(summed, :started) == EXT_ARGS.position &amp;&amp; read!(summed, :at_start) == sum(EXT_ARGS.position)

    # An observer&#39;s own input is an input of the method.
    counted = reactive_nuts_method(; value_and_gradient=target, record_leaves=true,
        observers=(error_count,), inputs=(; limit=0.5))
    limit = 1e-3
    c = reactive_nuts_state(counted; EXT_ARGS..., inputs=(; limit))
    run!(c, counted)
    @test read!(c, :position) == read!(a, :position)
    @test 0 &lt; read!(c, :exceeded) == count(&gt;(limit), abs.(errors[2:n + 1])) &lt; n

    # Listeners run in the order given.
    first_site(text, name) = first(findfirst(name, text))
    forward = method_text(reactive_nuts_method(; value_and_gradient=target, observers=(energy_watch, leaf_count)))
    backward = method_text(reactive_nuts_method(; value_and_gradient=target, observers=(leaf_count, energy_watch)))
    @test first_site(forward, &quot;worst&quot;) &lt; first_site(forward, &quot;visited&quot;)
    @test first_site(backward, &quot;visited&quot;) &lt; first_site(backward, &quot;worst&quot;)

    # A listener&#39;s statements stand in the method&#39;s text in the place of the point: this one once, in the block
    # that counts the state and behind that count. Neither the method nor the program that is made of it names
    # the listener or a point.
    counting = reactive_nuts_method(; value_and_gradient=target, observers=(leaf_count,))
    lines = split(method_text(counting), &#39;\\n&#39;)
    place(statement) = only(findall(line -&gt; strip(line) == statement, lines))
    depth_of(line) = length(line) - length(lstrip(line))
    state_counted, listened = place(&quot;update n_states = n_states + 1&quot;), place(&quot;update visited = visited + 1&quot;)
    @test state_counted &lt; listened
    @test depth_of(lines[listened]) == depth_of(lines[state_counted])
    @test all(line -&gt; depth_of(line) &gt;= depth_of(lines[state_counted]), lines[state_counted:listened])
    outputs = (nuts_outputs(counting)..., :visited)
    program = program_text(resolve_method(counting; valid=nuts_inputs(counting; outputs), outputs))
    @test occursin(&quot;update visited = visited + 1&quot;, program)
    for written in (join(lines, &#39;\\n&#39;), program)
        @test !occursin(&quot;leaf_count&quot;, written) &amp;&amp; !occursin(&quot;observe_&quot;, written)
    end

    # A statistic over several transitions is the caller&#39;s to carry: the count that the first transition gives
    # out is the second one&#39;s input.
    whole = reactive_nuts_method(; value_and_gradient=target, observers=(tally,), inputs=(; counter=0))
    before = reactive_nuts_state(whole; EXT_ARGS..., inputs=(; counter=0))
    run!(before, whole)
    @test read!(before, :total) == read!(before, :n_states) &gt; 0
    after = reactive_nuts_state(whole; EXT_ARGS..., key=UInt64(732), position=copy(read!(before, :position)),
        inputs=(; counter=read!(before, :total)))
    run!(after, whole)
    @test read!(after, :total) == read!(before, :n_states) + read!(after, :n_states) &gt; read!(before, :total)
end

@testset &quot;the emitted Julia and JAX carry the observers&quot; begin
    target = ext_target()
    watched = reactive_nuts_method(; value_and_gradient=target, record_leaves=true,
        observers=(energy_watch, leaf_count))
    outputs = (nuts_outputs(watched)..., WATCHED...)
    result, text = emitted_julia(watched, outputs)
    # The program that ran is of the schedule kept with the list of inputs.
    @test kept_and_anew(watched, outputs) == (; kept=true, same=true)
    n = result.n_states
    @test n &gt; 1
    @test result.visited == n
    @test result.worst == maximum(abs, result.energy_errors[2:n + 1])
    @test result.energies[1:n + 1] ≈ result.energies[1] .- result.energy_errors[1:n + 1]
    @test occursin(&quot;worst&quot;, text)
    # The interpreter runs the same method from the same key.
    q = EXT_ARGS.position
    b = reactive_nuts_state(watched; EXT_ARGS..., logdensity=first(ext_gaussian(q, ())), gradient=-q)
    run!(b, watched)
    @test result.position ≈ read!(b, :position)
    @test result.worst ≈ read!(b, :worst)

    # JAX: the observers&#39; fields are values of the traced transition like any
    # other. The standard module calls the host only to raise a failed runtime
    # check; the observers add no call.
    jax = jax_nuts_source(watched; outputs)
    standard = jax_nuts_source(reactive_nuts_method(; value_and_gradient=target, record_leaves=true))
    @test host_calls(jax) == host_calls(standard)
    python = get(ENV, &quot;RK_JAX_PYTHON&quot;, &quot;&quot;)
    if isempty(python)
        @test_skip &quot;set RK_JAX_PYTHON to run the emitted module with observers&quot;
    else
        values = emitted_jax(python, jax, (:n_states, :visited, :worst))
        @info &quot;the emitted JAX module with observers ran&quot; python values
        @test values[&quot;n_states&quot;] &gt; 1
        @test values[&quot;visited&quot;] == values[&quot;n_states&quot;]
        @test values[&quot;worst&quot;] == values[&quot;tape_worst&quot;]
        @test values[&quot;rows&quot;] == 1 &lt;&lt; EXT_ARGS.max_depth
    end
end

# ---- The checks: an observer cannot change what the method computes --------

# An observer with a helper of its own beside its points.
@kernel helps_itself() = begin
    observe_initial!() = begin
        bumps = 0
    end
    bump!() = begin
        bumps = bumps + 1
    end
    observe_leaf!() = begin
        bump!()
    end
end
@kernel off_point() = begin
    observe_leaf!() = begin
        seen = true
    end
    observe_branch!() = begin
        seen = false
    end
end

# Assigns a field of the method by its name.
@kernel overwrites_field() = begin
    observe_leaf!(; energy_error) = begin
        log_accept = energy_error
    end
end

# Assigns a field that another observer holds.
@kernel second_count() = begin
    observe_leaf!() = begin
        visited = 0
    end
end

# Assigns a quantity that the method computes: the energy of its phase point.
@kernel renames_energy() = begin
    observe_leaf!(; z) = begin
        energy = 2 * z.energy
    end
end

# Writes through the phase point that the point passes.
@kernel moves_point() = begin
    observe_leaf!(; z) = begin
        z.momentum = z.momentum .* 2
    end
end

# Writes an input of the method that it declares as its own input.
@kernel shrinks_step(step_size) = begin
    observe_leaf!() = begin
        step_size = step_size / 2
    end
end

# Asks for a value the point does not pass.
@kernel asks_too_much() = begin
    observe_leaf!(; z, gradient_norm) = begin
        largest = gradient_norm
    end
end

@testset &quot;what an observer may not do, each with its message&quot; begin
    build(observers...) = reactive_nuts_method(; value_and_gradient=ext_target(), observers)
    message(f) = try
        f()
        &quot;&quot;
    catch err
        sprint(showerror, err)
    end
    text = message(() -&gt; build(off_point))
    @test occursin(&quot;\`off_point\` defines \`observe_branch!\`, which is no point of this method&quot;, text)
    @test occursin(&quot;(:observe_initial!, :observe_leaf!)&quot;, text)
    # A helper of the observer&#39;s own meets the same refusal, which says where a helper goes.
    text = message(() -&gt; build(helps_itself))
    @test occursin(&quot;the observer \`helps_itself\` defines \`bump!\`, which is no point of this method&quot;, text)
    @test occursin(&quot;An observer defines routines under the names of points alone. A helper is a routine of the module, &quot; *
        &quot;written as \`@kernel bump!(...) = begin ... end\`, or an update of a state that the extension holds&quot;, text)

    text = message(() -&gt; build(overwrites_field))
    @test occursin(&quot;\`overwrites_field\` assigns \`log_accept\`, which belongs to \`nuts_trajectory\`&quot;, text)

    text = message(() -&gt; build(leaf_count, second_count))
    @test occursin(&quot;\`second_count\` assigns \`visited\`, which belongs to \`leaf_count\`&quot;, text)

    text = message(() -&gt; build(renames_energy))
    @test occursin(&quot;\`renames_energy\` assigns \`energy\`, which is a quantity of the method&quot;, text)

    text = message(() -&gt; build(moves_point))
    @test occursin(&quot;at the point \`observe_leaf!\` the observer \`moves_point\` writes \`momentum\`, which is not its own&quot;, text)

    text = message(() -&gt; build(shrinks_step))
    @test occursin(&quot;the observer \`shrinks_step\` writes \`step_size\`, which is not its own&quot;, text)

    text = message(() -&gt; build(asks_too_much))
    @test occursin(&quot;the point \`observe_leaf!\` passes 0 positional values and the keywords (:z, :energy_error, :index)&quot;, text)
    @test occursin(&quot;the observer \`asks_too_much\`&quot;, text)
end

# ---- Layers: a routine replaced, which still calls the one it replaces -----

# No turn is counted before the fifth doubling, which brings the trajectory to
# 16 states. The number of doublings done is a field that NUTS offers for
# reading, so the header names it.
@kernel patient_turns(num_doublings) = begin
    nuts.turns(u, v, rho) = next(u, v, rho) &amp; (num_doublings &gt;= 4)
end

# The same rule from what the points pass alone: the layer keeps the number of
# the newest state, which the leaf point passes, as a field of its own.
@kernel patient_by_leaf() = begin
    observe_initial!() = begin
        newest = 0
    end
    observe_leaf!(; index) = begin
        newest = index
    end
    nuts.turns(u, v, rho) = next(u, v, rho) &amp; (newest &gt;= 16)
end

# A dot product of exactly zero is a turn too.
@kernel zero_is_a_turn() = begin
    nuts.turns(u, v, rho) = next(u, v, rho) | (dot(u, rho) == 0) | (dot(v, rho) == 0)
end

# Replaces the test and does not call the one it replaces.
@kernel never_turns() = begin
    nuts.turns(u, v, rho) = false
end

# Hands \`next\` a changed value, as an expression in its call. The sum less itself is zero, and no dot
# product with it is negative.
@kernel turns_on_nothing() = begin
    nuts.turns(u, v, rho) = next(u, v, rho .- rho)
end
# The same with a kernel of the author&#39;s own in that expression. What the kernel computes on the way
# (\`twice\`) stays inside it, and the layer&#39;s text assigns no name. Its result is zero: twice a number less
# the number is the number, exactly.
@kernel emptied(x) = begin
    twice = 2 .* x
    nothing_left = twice .- x .- x
end
@kernel turns_on_emptied() = begin
    nuts.turns(u, v, rho) = next(u, v, emptied(rho))
end
# The same with an expression for the kernel&#39;s argument. A layer on \`nuts.turns\` assigns no field, so it has no
# line that could name the sum first. What the definition throws is kept for the test, so that a text which is
# refused where it is defined costs its own assertions and not this file.
const TURNS_ON_EMPTIED_SUM = try
    @eval @kernel turns_on_emptied_sum() = begin
        nuts.turns(u, v, rho) = next(u, v, emptied(rho .+ rho))
    end
    &quot;defined&quot;
catch err
    sprint(showerror, err)
end

# An argument of the layer&#39;s own signature, with a default. The method&#39;s call leaves it out, so its value is the
# routine&#39;s alone. These assign it and read it after that, in the call of \`next\` and in the result.
@kernel turns_against() = begin
    nuts.turns(u, v, rho) = next(u, v, -1.0 .* rho)
end
@kernel turns_against_by_name() = begin
    nuts.turns(u, v, rho, factor=1.0) = begin
        factor = -1.0
        return next(u, v, factor .* rho)
    end
end
@kernel never_turns_by_name() = begin
    nuts.turns(u, v, rho, kept=true) = begin
        kept = false
        return next(u, v, rho) &amp; kept
    end
end

@testset &quot;a layer replaces an open routine and calls the one it replaces&quot; begin
    target = ext_target()
    run_once(method) = (state = reactive_nuts_state(method; EXT_ARGS...); run!(state, method); state)
    plain = run_once(reactive_nuts_method(; value_and_gradient=target))
    @test read!(plain, :depth) &lt; 4 &amp;&amp; read!(plain, :n_states) &lt; 16

    patient = reactive_nuts_method(; value_and_gradient=target, layers=(patient_turns,))
    a = run_once(patient)
    # With a layer too, the schedule kept with the list of inputs gives the
    # program of a schedule made for the list.
    @test kept_and_anew(patient, nuts_outputs(patient)) == (; kept=true, same=true)
    @test read!(a, :depth) &gt;= 4
    @test read!(a, :n_states) &gt;= 16
    # Written from the leaves that a point passes, the rule gives the same transition.
    by_leaf = run_once(reactive_nuts_method(; value_and_gradient=target, layers=(patient_by_leaf,)))
    @test all(name -&gt; isequal(read!(a, name), read!(by_leaf, name)), nuts_outputs(patient))
    @test read!(by_leaf, :newest) == read!(by_leaf, :n_states)

    # Without \`next\` the routine of the method is gone: the trajectory never turns.
    endless = run_once(reactive_nuts_method(; value_and_gradient=target, layers=(never_turns,)))
    @test read!(endless, :depth) == EXT_ARGS.max_depth
    @test read!(endless, :n_states) == 2^EXT_ARGS.max_depth - 1
    # So it is \`next\` that ends the trajectory of \`patient_turns\`. The 16 states of the fifth doubling cover more
    # than a quarter turn to either side of their middle, whatever the momentum, so the method&#39;s test turns there.
    @test read!(a, :n_states) &lt; read!(endless, :n_states)
    # A changed value goes to \`next\` as an expression in its call, and needs no field. The method&#39;s own test
    # sees no turn in a sum of zero, so the trajectory is the one that never turns.
    blind = run_once(reactive_nuts_method(; value_and_gradient=target, layers=(turns_on_nothing,)))
    @test all(name -&gt; isequal(read!(endless, name), read!(blind, name)), nuts_outputs(patient))
    # The expression may call a kernel of the author&#39;s own, and that is what makes the one way enough: a
    # value that takes several steps to compute is computed in the kernel. A layer on \`nuts.turns\` assigns
    # no field of its own, because the method calls that routine under \`only_saves_work\` (the set of
    # refusals below). Here the layer has no field, the method is built, and the trajectory never turns.
    @test isempty(getfield(turns_on_emptied, :fields))
    emptied_run = run_once(reactive_nuts_method(; value_and_gradient=target, layers=(turns_on_emptied,)))
    @test all(name -&gt; isequal(read!(endless, name), read!(emptied_run, name)), nuts_outputs(patient))
    # An argument that the layer&#39;s own signature adds may be assigned and read. The one that loses it is refused (below).
    against, by_name, unending = map((turns_against, turns_against_by_name, never_turns_by_name)) do layer
        run_once(reactive_nuts_method(; value_and_gradient=target, layers=(layer,)))
    end
    @test all(name -&gt; isequal(read!(against, name), read!(by_name, name)), nuts_outputs(patient))
    @test read!(by_name, :n_states) != read!(plain, :n_states)
    @test all(name -&gt; isequal(read!(endless, name), read!(unending, name)), nuts_outputs(patient))

    # Two layers on one routine: the later one calls the earlier one as \`next\`.
    both = reactive_nuts_method(; value_and_gradient=target, layers=(patient_turns, zero_is_a_turn))
    other = reactive_nuts_method(; value_and_gradient=target, layers=(zero_is_a_turn, patient_turns))
    @test method_text(both) != method_text(other)
    @test length(method_text(both)) &gt; length(method_text(patient))
    b = run_once(both)
    # No dot product is exactly zero here, so the second layer changes nothing.
    @test all(name -&gt; isequal(read!(a, name), read!(b, name)), nuts_outputs(patient))

    # An observer sees the layered method, and leaves it as it is.
    seen = reactive_nuts_method(; value_and_gradient=target, layers=(patient_turns,), observers=(leaf_count,))
    c = run_once(seen)
    @test all(name -&gt; isequal(read!(a, name), read!(c, name)), nuts_outputs(patient))
    @test read!(c, :visited) == read!(a, :n_states)

    # The emitted Julia and JAX run the layer too.
    outputs = (nuts_outputs(seen)..., :visited)
    result, _ = emitted_julia(seen, outputs)
    @test 4 &lt;= result.depth &lt; EXT_ARGS.max_depth
    @test result.visited == result.n_states
    jax = jax_nuts_source(seen; outputs)
    @test host_calls(jax) == host_calls(jax_nuts_source(reactive_nuts_method(; value_and_gradient=target)))
    # In JAX the entry that makes the workspace takes an input that an
    # extension added behind its own arguments. The module that is run has the
    # layer, an observer, and an observer with such an input.
    # One input has the name of a variable of \`pack_inputs\`, \`counter\`: the
    # entry takes the added inputs before it assigns a variable of its own.
    counted = reactive_nuts_method(; value_and_gradient=target, record_leaves=true, layers=(patient_turns,),
        observers=(leaf_count, error_count, tally, takes_result, takes_value),
        inputs=(; limit=0.5, counter=0, result=1, value=[0.5, 0.25]))
    jax = jax_nuts_source(counted; outputs=(nuts_outputs(counted)..., :visited, :exceeded, :total, :kept, :shares))
    @test occursin(&quot;max_depth, divergence_threshold, limit, counter, result, value):\\n    rk_added = (&quot; *
        &quot;_rk_added(\\&quot;limit\\&quot;, limit, \\&quot;f\\&quot;, 0, position), _rk_added(\\&quot;counter\\&quot;, counter, \\&quot;i\\&quot;, 0, position), &quot; *
        &quot;_rk_added(\\&quot;result\\&quot;, result, \\&quot;i\\&quot;, 0, position), _rk_added(\\&quot;value\\&quot;, value, \\&quot;f\\&quot;, 1, position))\\n&quot;, jax)
    @test occursin(&quot;        rk_added[1],  # counter\\n&quot;, jax)
    # The module takes them through one function, which a module without such an input does not have.
    @test occursin(&quot;\\ndef _rk_added(name, value, kind, ndim, position):\\n&quot;, jax)
    # Nothing of an added input stands before the first check of a module without one.
    @test occursin(&quot;max_depth, divergence_threshold):\\n    # The integer itself:&quot;, jax_nuts_source(seen; outputs))
    @test !occursin(&quot;_rk_added&quot;, jax_nuts_source(seen; outputs))
    python = get(ENV, &quot;RK_JAX_PYTHON&quot;, &quot;&quot;)
    if isempty(python)
        @test_skip &quot;set RK_JAX_PYTHON to run the emitted module with a layer&quot;
    else
        values = emitted_jax(python, jax, (:n_states, :depth, :visited, :exceeded, :total, :kept, :shares);
            inputs=(; limit=1e-3, counter=7, result=3, value=[1.5, 0.25]), held=true)
        @info &quot;the emitted JAX module with a layer, an observer and an input of an observer&#39;s own ran&quot; values
        @test 4 &lt;= values[&quot;depth&quot;] &lt; EXT_ARGS.max_depth
        @test values[&quot;visited&quot;] == values[&quot;n_states&quot;]
        @test values[&quot;total&quot;] == values[&quot;visited&quot;] + 7
        @test (values[&quot;kept&quot;], values[&quot;shares&quot;]) == (6, 1.75)
        @test 0 &lt; values[&quot;exceeded&quot;] == values[&quot;tape_exceeded&quot;]
        @test values[&quot;bound_same&quot;] == 1
        @test values[&quot;depth_refused&quot;] == 2
        @test values[&quot;held_same&quot;] == 1 &amp;&amp; values[&quot;held_refused&quot;] == 2
    end
end

@testset &quot;a layer hands \`next\` the result of a kernel whose argument is an expression&quot; begin
    @test TURNS_ON_EMPTIED_SUM == &quot;defined&quot;
    if TURNS_ON_EMPTIED_SUM == &quot;defined&quot;
        target = ext_target()
        run_once(method) = (state = reactive_nuts_state(method; EXT_ARGS...); run!(state, method); state)
        # The kernel gives zero for the sum as for the value, so this trajectory never turns either.
        @test isempty(getfield(turns_on_emptied_sum, :fields))
        endless = run_once(reactive_nuts_method(; value_and_gradient=target, layers=(never_turns,)))
        summed = reactive_nuts_method(; value_and_gradient=target, layers=(turns_on_emptied_sum,))
        summed_run = run_once(summed)
        @test read!(summed_run, :n_states) == 2^EXT_ARGS.max_depth - 1
        @test all(name -&gt; isequal(read!(endless, name), read!(summed_run, name)), nuts_outputs(summed))
    end
end

# A routine that the method does not have, and one that it has and does not open.
@kernel no_such_routine() = begin
    nuts.wibble(u) = false
end
@kernel closed_routine() = begin
    nuts.join(a, b) = next(a, b)
end
# Calls the routine it replaces by its name, which is the layer itself.
@kernel calls_itself() = begin
    nuts.turns(u, v, rho) = turns(u, v, rho)
end
# \`next\` where nothing is replaced.
@kernel next_at_a_point() = begin
    observe_leaf!(; index) = begin
        seen = next(index)
    end
end
# The same text under another name.
@kernel following_at_a_point() = begin
    observe_leaf!(; index) = begin
        seen = following(index)
    end
end

@testset &quot;what a layer may not do, each with its message&quot; begin
    build(; kwargs...) = reactive_nuts_method(; value_and_gradient=ext_target(), kwargs...)
    message(f) = try
        f()
        &quot;&quot;
    catch err
        sprint(showerror, err)
    end
    text = message(() -&gt; build(layers=(patient_turns, never_turns)))
    @test occursin(&quot;the layers \`patient_turns\` and \`never_turns\` both replace \`nuts.turns\`, and \`never_turns\` does not call \`next\`&quot;, text)

    text = message(() -&gt; build(layers=(no_such_routine,)))
    @test occursin(&quot;the layer \`no_such_routine\` replaces \`nuts.wibble\`, which is no routine that this method opens&quot;, text)
    @test occursin(&quot;the routines a layer may replace are \`nuts.turns\`&quot;, text)

    text = message(() -&gt; build(layers=(closed_routine,)))
    @test occursin(&quot;the layer \`closed_routine\` replaces \`nuts.join\`, which is no routine that this method opens&quot;, text)

    # BlackJAX&#39;s rule has its own test of a turn, with other arguments.
    text = message(() -&gt; build(layers=(patient_turns,), rule=:blackjax))
    @test occursin(&quot;the routines a layer may replace are \`blackjax_nuts.turns\`&quot;, text)

    text = message(() -&gt; build(observers=(patient_turns,)))
    @test occursin(&quot;\`patient_turns\` replaces \`nuts.turns\`, so it is a layer and no observer&quot;, text)

    text = message(() -&gt; build(layers=(leaf_count,)))
    @test occursin(&quot;got \`leaf_count\`, which replaces none&quot;, text)

    # At a point nothing is replaced, and \`next\` is a name as any other: the build does with it what it
    # does with the same text under another name. No function of either name is defined, and whether such a
    # call is refused is not this rule&#39;s to say: the two are compared by their refusals if both are refused,
    # and by their method texts if both are built.
    outcome(observer) = try
        (; built=true, text=method_text(build(observers=(observer,))))
    catch err
        (; built=false, text=sprint(showerror, err))
    end
    one, twin = outcome(next_at_a_point), outcome(following_at_a_point)
    @info &quot;a call at a point of a function that nothing defines&quot; built=one.built
    @test one.built == twin.built
    @test !isempty(one.text) &amp;&amp; !occursin(&quot;the routine that a layer replaces&quot;, one.text)
    # A scratch name carries a number that moves with every definition, and both sides are renamed, so
    # that another \`next\` in the text they share cannot tell them apart. Of a refusal the first line is
    # compared: to an undefined name Julia adds hints about the modules that are loaded.
    alike(x) = replace(replace(x.built ? x.text : first(split(x.text, &#39;\\n&#39;)), r&quot;#\\d+&quot; =&gt; &quot;#&quot;), &quot;next&quot; =&gt; &quot;following&quot;)
    @test alike(one) == alike(twin)

    # The routine it replaces is \`next\`; by its name it is a routine of the method.
    text = message(() -&gt; build(layers=(calls_itself,)))
    @test occursin(&quot;the layer \`calls_itself\` names \`turns\`, which it does not take: \`turns\` is a routine of the method&quot;, text)
end

# ---- \`next\` is the layer&#39;s only where a layer is being built ----------------
#
# In the text of the routine that a layer puts in place of another, \`next\` is
# the routine it replaces, whatever else has the name. In every other text it
# is a name as any other. The texts stand in modules of their own: two of them
# have a \`next\` of their module, and the module of this file has none.

# A state and a free update that call \`next\`, and the same two texts with
# another name in its place. The module defines neither name: the caller of the
# build gives each in \`bindings\`.
module NextIsBound
using ReactiveKernelMethods: @kernel
using LinearAlgebra: dot
import ReactiveKernels
ReactiveKernels.@kernel exponential(x, rate) = begin
    value = exp(rate * x)
    slope = rate * value
end
@kernel calls_next(x, rate, y) = begin
    go!() = begin
        r = next(x, rate)
        y = r.value + 2 * r.slope
    end
end
@kernel calls_following(x, rate, y) = begin
    go!() = begin
        r = following(x, rate)
        y = r.value + 2 * r.slope
    end
end
@kernel point(q, p, target) = begin
    logdensity, gradient = target(q)
    energy = dot(p, p) / 2 - logdensity
end
@kernel leapfrog!(z; stepsize) = begin
    z.p = z.p .+ (stepsize / 2) .* z.gradient
    z.q = z.q .+ stepsize .* z.p
    z.p = z.p .+ (stepsize / 2) .* z.gradient
end
@kernel next_step!(z; stepsize) = begin
    next(z; stepsize)
end
@kernel following_step!(z; stepsize) = begin
    following(z; stepsize)
end
end

# A kernel of the module named \`next\`, defined above the state that calls it.
module NextAbove
using ReactiveKernelMethods: @kernel
import ReactiveKernels
ReactiveKernels.@kernel next(x, rate) = begin
    value = exp(rate * x)
    slope = rate * value
    return value, slope
end
@kernel calls_next(x, rate, y) = begin
    go!() = begin
        r = next(x, rate)
        y = r.value + 2 * r.slope
    end
end
end

# The same, defined below it.
module NextBelow
using ReactiveKernelMethods: @kernel
import ReactiveKernels
@kernel calls_next(x, rate, y) = begin
    go!() = begin
        r = next(x, rate)
        y = r.value + 2 * r.slope
    end
end
ReactiveKernels.@kernel next(x, rate) = begin
    value = exp(rate * x)
    slope = rate * value
    return value, slope
end
end

# \`zero_is_a_turn\` again, word for word, in a module that has a function \`next\`.
module LayerBesideNext
using ReactiveKernelMethods: @kernel
using LinearAlgebra: dot
next(u, v, rho) = false
@kernel zero_is_a_turn() = begin
    nuts.turns(u, v, rho) = next(u, v, rho) | (dot(u, rho) == 0) | (dot(v, rho) == 0)
end
end

@testset &quot;\`next\` is the routine a layer replaces only where a layer is being built&quot; begin
    # A scratch name carries a number that moves with every definition.
    numbered(text) = replace(text, r&quot;#\\d+&quot; =&gt; &quot;#&quot;)
    # Both sides of a comparison are renamed, so that another \`next\` in the text they share cannot tell them apart.
    renamed(text) = replace(numbered(text), &quot;next&quot; =&gt; &quot;following&quot;)
    start = (; x=0.5, rate=1.5, y=0.0)
    # value + 2 slope = (1 + 2 rate) exp(rate x) = 4 exp(0.75)
    expected = 4 * exp(0.75)
    result(transition) = only(values(run!(transition)))

    # A state that calls a function of \`bindings\` named \`next\` builds what it builds under any other name.
    curve = PureKernel(NextIsBound.exponential; have=(:x, :rate), want=(; value=:value, slope=:slope))
    bound = compile_state_transition(NextIsBound.calls_next, :go!, start; bindings=(; next=curve), outputs=(:y,))
    twin = compile_state_transition(NextIsBound.calls_following, :go!, start; bindings=(; following=curve), outputs=(:y,))
    @test result(bound) ≈ expected
    @test result(twin) ≈ expected
    @test renamed(method_text(bound)) == renamed(method_text(twin))

    # So does a free update, where the name is an update given in \`bindings\`. One leapfrog step of a
    # standard normal: the gradient at q is -q.
    q, p, h = [0.25, -0.5], [1.0, 0.5], 0.125
    half = p .- (h / 2) .* q
    q1 = q .+ h .* half
    p1 = half .- (h / 2) .* q1
    normal(x) = (-sum(abs2, x) / 2, -x)
    stepped(update; bindings...) = compile_state_transition(NextIsBound.point, update, (; q, p, stepsize=h);
        bindings=(; target=normal, bindings...), hints=(; logdensity=0.0, gradient=q), outputs=(:q, :p))
    free = stepped(NextIsBound.next_step!; next=NextIsBound.leapfrog!)
    free_twin = stepped(NextIsBound.following_step!; following=NextIsBound.leapfrog!)
    @test all(map(isapprox, values(run!(free)), (q1, p1)))
    @test all(map(isapprox, values(run!(free_twin)), (q1, p1)))
    @test renamed(method_text(free)) == renamed(method_text(free_twin))

    # A kernel of the module named \`next\` is called, whether it stands above the state or below it.
    for home in (NextAbove, NextBelow)
        @test result(compile_state_transition(home.calls_next, :go!, start; outputs=(:y,))) ≈ expected
    end

    # In a layer \`next\` is the routine it replaces, also where the layer&#39;s module has a \`next\` of its own
    # and where \`bindings\` has one: the method is the one of the same layer without either.
    target = ext_target()
    layered(layer; more...) = R.kernel_method(R._nuts_source(Float64, :diagonal, false),
        R._nuts_method_pieces(:dynamichmc, :diagonal; layers=(layer,)), :step!;
        bindings=(; R._nuts_bindings(Float64, :dynamichmc, :diagonal, target, nuts_randomness())..., more...),
        constants=standard_constants(:dynamichmc; record=false), phases=(; z=R.euclidean_phasepoint),
        groups=(; point=R._POINT))
    alone = layered(zero_is_a_turn)
    @test method_text(alone) == method_text(reactive_nuts_method(; value_and_gradient=target, layers=(zero_is_a_turn,)))
    @test numbered(method_text(layered(LayerBesideNext.zero_is_a_turn))) == numbered(method_text(alone))
    @test method_text(layered(zero_is_a_turn; next=curve)) == method_text(alone)
    # The layer is in the method: without it the text is another.
    @test method_text(alone) != method_text(reactive_nuts_method(; value_and_gradient=target))

    # The text of a layer&#39;s routine that is built where it replaces nothing says so.
    refused = try
        R.kernel_method(R.MethodSource(; inputs=(; u=[1.0, 0.0], v=[0.0, 1.0], rho=[1.0, 1.0])), zero_is_a_turn, :turns)
        &quot;&quot;
    catch err
        sprint(showerror, err)
    end
    @test occursin(&quot;\`next\` calls the routine that a layer replaces, and \`turns\` replaces none here&quot;, refused)
    @test occursin(&quot;Where nothing is replaced \`next\` is a name as any other, and no update of that name is defined here&quot;,
        refused)
end

# ---- The names that the lowering of an equation makes -----------------------
#
# An equation of a state that takes two results of one call, or that reads an
# entry inside a larger expression, becomes several: the joint result, the
# entry and its index get names that the lowering makes (\`_kernel_scratch!\`).
# The text of an extension is asked about every name it reads, and these are
# no names of its text.

# A method of two texts: a state with one point, and what listens there.
@kernel paces(k) = begin
    pace!() = begin
        at = k + 1
        after_pace!(; at)
    end
end
# A phase point that a method has under a name which no state takes in its
# header (the set below gives it as \`spot\`), an observer with a field of that
# name, and one whose field has another.
@kernel twice_of(k) = begin
    twice = 2 * k
end
@kernel keeps_spot() = begin
    after_pace!(; at) = begin
        spot = at
    end
end
@kernel keeps_place() = begin
    after_pace!(; at) = begin
        place = at
    end
end
# The same point, opened by a method without \`!\` that does nothing else, and an observer that listens there.
@kernel tells(k) = begin
    told(n) = begin
        after_pace!(; at=n)
        return  # A final call would ask the point for a value.
    end
    pace!() = begin
        told(k)
        at = k + 1
    end
end
# The same without that \`return\`, and a line that takes the value by name.
@kernel tells_at_last(k) = begin
    told(n) = begin
        after_pace!(; at=n)
    end
    pace!() = begin
        told(k)
        at = k + 1
    end
end
@kernel takes_from_point(k) = begin
    pace!() = begin
        at = k + 1
        heeded = after_pace!(; at)
    end
end
@kernel hears() = begin
    after_pace!(; at) = begin
        heard = at
    end
end
# The equations of \`given_draws\` (test/update_syntax.jl) in an observer: an
# entry at a computed index, and two entries inside a larger expression.
# \`draws\` is a record of arrays that the method&#39;s caller gives.
@kernel weighs(draws, k) = begin
    before = draws[k - 1].weight
    joined = 2 .* draws[k].position .+ before * draws[k + 1].weight
    after_pace!(; at) = begin
        noted = joined ./ at
    end
end
# Two results of one call, in an observer, in an equation of a state and in a
# statement of its update. An extension calls no function of \`bindings\`, so the
# call is of a function of Julia, whose results are numbers.
@kernel splits(k) = begin
    half, rest = divrem(k, 2)
    after_pace!(; at) = begin
        folded = 100 * half + 10 * rest + at
    end
end
@kernel splits_alone(k) = begin
    half, rest = divrem(k, 2)
    go!() = begin
        folded = 100 * half + 10 * rest
    end
end
# Fields by their names, in an observer&#39;s equations: of a record that its header names, and of what a function of Julia
# gives. The build keeps that under a name which it makes of the two on the left, and which is no name of this text.
halves_of(k) = (; rest=rem(k, 2), half=div(k, 2))
@kernel splits_by_name(pair, k) = begin
    (; left, right) = pair
    (; half, rest) = halves_of(k)
    after_pace!(; at) = begin
        seen = left + right + at
        folded = 100 * half + 10 * rest + at
    end
end
# The same with a name on the left that belongs to the method&#39;s own state.
@kernel splits_into_the_method(k) = begin
    (; half, at) = halves_of(k)
    after_pace!() = begin
        folded = half
    end
end
@kernel splits_inside(k) = begin
    go!() = begin
        half, rest = divrem(k, 2)
        folded = 100 * half + 10 * rest
    end
end
@kernel turns_inside(x) = begin
    go!() = begin
        up, along = sincos(x)
    end
end
# A vector times a matrix of one row: as the start of a field, and as the indices of a read. The build gives
# such a product a shape in the second pass over the equations (\`_layout_call_more\`, src/source_layout.jl).
@kernel sums_outer(x) = begin
    go!() = begin
        total = zero(x * transpose(x))
        total = total .+ x * transpose(x)
    end
end
@kernel picks_at(x, rows, unit) = begin
    go!() = begin
        at = vec(rows * transpose(unit))
        picked = x[at]
    end
end
@kernel times_matrix(x, A) = begin
    go!() = begin
        wide = x * A
    end
end
# Two vectors of flags: the product with the transposed one, the same entry by entry, and by a name that keeps the row.
@kernel flags_outer(a, b) = begin
    product!() = begin
        both = a * transpose(b)
        chosen = ifelse.(both, 2.0, 0.5)
    end
    by_entries!() = begin
        both = a .* transpose(b)
        chosen = ifelse.(both, 2.0, 0.5)
    end
    of_named_row!() = begin
        row = transpose(b)
        both = a * row
        chosen = ifelse.(both, 2.0, 0.5)
    end
end
# A second name for a record that a header names. \`pair\` is a group of the method that stands for its
# inputs \`u\` and \`v\`, and after \`mine = pair\` the field \`mine\` holds that same record: no copy of it, and
# no record of the observer&#39;s own. The observer reads through \`mine\` and writes nothing through it.
@kernel renames_pair(pair) = begin
    mine = pair
    after_pace!(; at) = begin
        seen = mine.left + mine.right + at
    end
end
@kernel writes_renamed(pair) = begin
    mine = pair
    after_pace!(; at) = begin
        mine.left = at
    end
end
# A record of the observer&#39;s own. \`kept = copy(pair)\` has the values of \`pair\` at the start of each call,
# and \`again = kept\` is a second name for that same record. A state that the observer holds is handed the
# record whole at the point, and its update assigns a field of it. A record that is handed whole is held in
# no copy across the call, so the write arrives in the observer&#39;s value, and a read through the second
# name shows it. The method keeps a quantity for a field of the copy that an update writes, here
# \`kept_right\`. A field that no update writes is one quantity with the value it was copied from, so the
# method has no \`kept_left\`: the observer reads that field into \`copied\`, a field of its own.
@kernel sets_right() = begin
    set_right!(record, value) = begin
        record.right = value
        filled = 1
    end
end
@kernel keeps_pair(pair) = begin
    kept = copy(pair)
    again = kept
    filler = sets_right()
    after_pace!(; at) = begin
        set_right!(filler, kept, at)
        shown = again.right
        copied = kept.left
    end
end

@testset &quot;a name that the lowering of an equation made is not asked of an extension&quot; begin
    stems(ctx) = Set(String(first(split(String(n), &#39;#&#39;; keepempty=false))) for n in keys(ctx.build.scratch))
    pieces = R._KernelPieces((paces,); points=(:after_pace!,))
    built(inputs, observer, outputs) = begin
        ctx = R.MethodSource(; inputs)
        method = R.kernel_method(ctx, merge(pieces, observer), :pace!)
        (; ctx, out=R.run!(R._sampler_transition(method, R.method_prototypes(ctx), keys(inputs), outputs)))
    end

    # The rule itself, in a scope that reads for an extension: a name that the
    # build keeps is passed, and any other name that begins with \`#\` is refused.
    ctx = R.MethodSource(; inputs=(; k=2))
    scope = R._KernelScope(ctx, (;), (;), (;), (;), Dict{Symbol,Any}())
    reading = R._kernel_reading(scope, R._KernelReader(weighs, Dict{Symbol,Symbol}(), nothing, ()))
    kept, other = Symbol(&quot;##joint#0&quot;), Symbol(&quot;##joint#1&quot;)
    R._kernel_scratch!(scope, (kept,))
    @test R._kernel_ref(reading, kept) === kept
    @test_throws &quot;names \`$other\`, which it does not take: a name that begins with \`#\` is a scratch value of the method&quot; R._kernel_ref(reading, other)

    # An entry and its index. 2 [2, 20] + 1 * 3 = [7, 43], over \`at\` = 3.
    draws = (; position=[1.0 10.0; 2.0 20.0; 3.0 30.0], weight=[1.0, 2.0, 3.0])
    entries = built((; draws, k=2), weighs, (:at, :noted))
    @test stems(entries.ctx) == Set([&quot;entry&quot;, &quot;index&quot;])
    @test entries.out.at == 3
    @test entries.out.noted ≈ [7.0, 43.0] ./ 3

    # A joint result. First in a state alone, which no reader checks: if this
    # line fails, an equation does not take two results of a function of Julia at
    # all, and the case below says nothing about an extension.
    alone = compile_state_transition(splits_alone, :go!, (; k=5); outputs=(:folded,))
    @test only(values(run!(alone))) == 210
    joint = built((; k=5), splits, (:at, :folded))
    @test stems(joint.ctx) == Set([&quot;joint&quot;])
    @test joint.out.at == 6
    @test joint.out.folded == 216
end

@testset &quot;an extension assigns no name of a phase point, also of one that no state takes in its header&quot; begin
    pieces = R._KernelPieces((paces,); points=(:after_pace!,))
    built(observer, outputs; phases) = begin
        ctx = R.MethodSource(; inputs=(; k=2))
        method = R.kernel_method(ctx, merge(pieces, observer), :pace!; phases)
        R.run!(R._sampler_transition(method, R.method_prototypes(ctx), (:k,), outputs))
    end
    @test_throws &quot;the observer \`keeps_spot\` assigns \`spot\`, which is a phase point of the method; an extension may &quot; *
        &quot;assign only its own fields, so give this one another name&quot; built(keeps_spot, (:at,); phases=(; spot=twice_of))
    # The name alone is the reason: the observer is built where the method has no such phase point, and the method with
    # it takes an observer whose field has another name.
    @test built(keeps_spot, (:at, :spot); phases=(;)) == (; at=3, spot=3)
    @test built(keeps_place, (:at, :place); phases=(; spot=twice_of)) == (; at=3, place=3)
end

@testset &quot;an observer&#39;s equation takes a value apart by the names of its fields&quot; begin
    pieces = R._KernelPieces((paces,); points=(:after_pace!,))
    inputs = (; k=5, u=7, v=8)
    built(observer) = begin
        ctx = R.MethodSource(; inputs)
        ctx, R.kernel_method(ctx, merge(pieces, observer), :pace!; groups=(; pair=(; left=:u, right=:v)))
    end
    ctx, method = built(splits_by_name)
    @test collect(keys(ctx.build.scratch)) == [Symbol(&quot;#record#half#rest&quot;)]
    # \`at\` is 6: 7 + 8 + 6, and 100 * 2 + 10 * 1 + 6.
    out = R.run!(R._sampler_transition(method, R.method_prototypes(ctx), keys(inputs), (:at, :seen, :folded)))
    @test (out.at, out.seen, out.folded) == (6, 21, 216)
    @test_throws &quot;the observer \`splits_into_the_method\` assigns \`at\`, which belongs to \`paces\`; an extension may assign only &quot; *
        &quot;its own fields, so give this one another name. Where \`(; at) = record\` takes it out of a record, write &quot; *
        &quot;\`own_at = record.at\`&quot; built(splits_into_the_method)
end

# A call of a method without \`!\` that stands alone and changes nothing is refused (test/update_syntax.jl). Whether
# something listens at a point is the builder&#39;s matter, so the text is built either way.
@testset &quot;a call that only opens a point is built, also where nothing listens&quot; begin
    pieces = R._KernelPieces((tells,); points=(:after_pace!,))
    built(pieces, outputs) = begin
        ctx = R.MethodSource(; inputs=(; k=2))
        method = R.kernel_method(ctx, pieces, :pace!)
        R.run!(R._sampler_transition(method, R.method_prototypes(ctx), (:k,), outputs))
    end
    @test built(pieces, (:at,)).at == 3
    out = built(merge(pieces, hears), (:at, :heard))
    @test out.at == 3
    @test out.heard == 2
    # A point has no value. The text that takes one is refused in words, whether anything listens there or not.
    for (text, outputs) in ((tells_at_last, (:at,)), (takes_from_point, (:at, :heeded))), listener in ((), (hears,))
        @test_throws &quot;\`after_pace!\` is a point, where the method&#39;s text only tells what listens there, and a call of it has no &quot; *
            &quot;value. This text takes one from it. A method without \`!\` returns the value of its last line: where the call of &quot; *
            &quot;\`after_pace!\` is that line, write \`return\` on a line after it&quot; built(
                foldl(merge, listener; init=R._KernelPieces((text,); points=(:after_pace!,))), outputs)
    end
end

# ---- What an extension may write, where the build finds the fields late ----
#
# A stream moves on with each draw. The build asks \`lane_at\` for the fields of its result where an update is told the
# result and draws from it, so it does not know them where a point or a routine is called. With \`hints\` it does.
@traceable lane_at(n) = (; key=n + 4, counter=n)
@kernel lends_lane(n) = begin
    judge(r) = 1.0
    judge_by_draw(r) = randn(r)
    kick!(r) = begin
        kicked = randn(r)
    end
    go!() = begin
        lane = lane_at(n)
        after_lane!(; lane)
        drawn = lane.counter
    end
    kick_it!() = begin
        lane = lane_at(n)
        first_key = lane.key
        kick!(lane)
        drawn = lane.counter
    end
    ask!() = begin
        lane = lane_at(n)
        weight = judge(lane)
        drawn = lane.counter
    end
    ask_by_draw!() = begin
        lane = lane_at(n)
        weight = judge_by_draw(lane)
        drawn = lane.counter
    end
end
# A second point stands under a guard, which some targets do not test.
@kernel lends_rarely(n) = begin
    go!() = begin
        lane = lane_at(n)
        after_lane!(; lane)
        if only_saves_work(n &gt; 0)
            rarely!(; n)
        end
        drawn = lane.counter
    end
end
@kernel draws_from_lent() = begin
    after_lane!(; lane) = begin
        seen = randn(lane)
    end
end
# States for an observer to hold: one draws from what it is told, one from what it is given where it is held, one keeps
# a stream of its own, and one gives a field of its own a named tuple.
@kernel draws_when_told() = begin
    draw_told!(r) = begin
        drew = randn(r)
    end
end
@kernel draws_from_given(r) = begin
    draw_given!(; q=r) = begin
        drew = randn(q)
    end
end
@kernel keeps_lane() = begin
    open_lane!(n) = begin
        inside = lane_at(n)
        opened = inside.counter
    end
    draw_inside!(; q=inside) = begin
        drew = randn(q)
        left = inside.counter
    end
end
@kernel notes_pair() = begin
    note!(v) = begin
        pair = (; low=v, high=2 * v)
        total = pair.low + pair.high
    end
end
@kernel tells_lent() = begin
    teller = draws_when_told()
    after_lane!(; lane) = begin
        draw_told!(teller, lane)
        seen = teller.drew
    end
end
# The stream belongs to \`keeper\`, another state of the same observer.
@kernel tells_anothers() = begin
    keeper = keeps_lane()
    teller = draws_when_told()
    after_lane!(; lane) = begin
        open_lane!(keeper, lane.counter)
        draw_told!(teller, keeper.inside)
        seen = teller.drew
    end
end
# Two states that are both given one stream, and an update of each draws from it.
@kernel gives_lane_twice() = begin
    one = draws_from_given(mine)
    two = draws_from_given(mine)
    after_lane!(; lane) = begin
        mine = lane_at(lane.counter)
        draw_given!(one)
        draw_given!(two)
        seen = one.drew + two.drew
    end
end
# What is right: a stream of the observer&#39;s own, one of a state that it holds, and one that it gives to one such state.
# \`noting\` is called twice. By the second call its field \`pair\` is held as a named tuple.
@kernel draws_its_own() = begin
    teller = draws_when_told()
    noting = notes_pair()
    after_lane!(; lane) = begin
        mine = lane_at(lane.counter)
        note!(noting, 1)
        draw_told!(teller, mine)
        note!(noting, lane.counter)
        seen = teller.drew
        left = mine.counter + noting.total
    end
end
@kernel holds_lane() = begin
    keeper = keeps_lane()
    after_lane!(; lane) = begin
        open_lane!(keeper, lane.counter)
        draw_inside!(keeper)
        seen = keeper.drew
        left = keeper.left
    end
end
@kernel gives_lane() = begin
    one = draws_from_given(mine)
    after_lane!(; lane) = begin
        mine = lane_at(lane.counter)
        draw_given!(one)
        seen = one.drew
        left = mine.counter
    end
end
@kernel draws_by_itself() = begin
    after_lane!(; lane) = begin
        mine = lane_at(lane.counter)
        seen = randn(mine)
        left = mine.counter
    end
end
@kernel moves_its_own() = begin
    after_lane!(; lane) = begin
        mine = lane_at(lane.counter)
        mine.counter += 1
        seen = mine.key
        left = mine.counter
    end
end
@kernel moves_rarely() = begin
    after_lane!(; lane) = begin
        mine = lane_at(lane.counter)
    end
    rarely!(; n) = begin
        mine.counter += n
    end
end
@kernel judge_draws() = begin
    lends_lane.judge(r) = begin
        return next(r) + randn(r)
    end
end
# The routine that this one replaces draws from its argument itself.
@kernel judge_draws_again() = begin
    lends_lane.judge_by_draw(r) = begin
        return next(r) + randn(r)
    end
end
# So does \`kick!\`, which moves the counter and leaves the key as it is.
@kernel kick_sets_key() = begin
    lends_lane.kick!(r) = begin
        r.key = 5
        next(r)
    end
end
@kernel kick_sets_key_alone() = begin
    lends_lane.kick!(r) = begin
        r.key = 5
    end
end
@kernel kick_draws_too() = begin
    lends_lane.kick!(r) = begin
        early = randn(r)
        next(r)
    end
end
# A state that keeps a value of its own, and three that are given the observer whole. The equations of two of them give
# that value a name, and their updates write it by that name. The third one reads a value of the observer&#39;s in this way.
@kernel sums_up(total) = begin
    add!(v) = begin
        delta = 2.0 * v
        total += delta
    end
end
@kernel clears_by_name(whole) = begin
    pack = (; d=whole.sums.delta)
    clear!() = begin
        pack.d = 0.0
        cleared = 1
    end
end
@kernel clears_by_second_name(whole) = begin
    view = whole.sums
    clear!() = begin
        view.delta = 0.0
        cleared = 1
    end
end
@kernel shows_by_name(whole) = begin
    pack = (; t=whole.kept_total)
    show!() = begin
        shown = pack.t
    end
end
@kernel sums_cleared_by_name() = begin
    sums = sums_up(kept_total)
    cleaner = clears_by_name(__self__)
    after_lane!(; lane) = begin
        kept_total = 0.0
        add!(sums, 3.0)
        clear!(cleaner)
        seen = sums.delta
    end
end
@kernel sums_cleared_by_second_name() = begin
    sums = sums_up(kept_total)
    cleaner = clears_by_second_name(__self__)
    after_lane!(; lane) = begin
        kept_total = 0.0
        add!(sums, 3.0)
        clear!(cleaner)
        seen = sums.delta
    end
end
@kernel sums_shown_by_name() = begin
    sums = sums_up(kept_total)
    looker = shows_by_name(__self__)
    after_lane!(; lane) = begin
        kept_total = 1.0
        add!(sums, 3.0)
        show!(looker)
        seen = looker.shown
    end
end

@testset &quot;what an extension may write, where the build finds the fields $found&quot; for (found, known) in
        ((&quot;late&quot;, _ -&gt; (;)), (&quot;in \`hints\`&quot;, names -&gt; NamedTuple{names}(map(_ -&gt; R.random_stream(0), names))))
    pieces = R._KernelPieces((lends_lane,); points=(:after_lane!,), open=(:judge, :judge_by_draw, :kick!))
    built(pieces, entry, outputs, names=(:lane,)) = begin
        ctx = R.MethodSource(; inputs=(; n=1), hints=known(names))
        method = R.kernel_method(ctx, pieces, entry)
        R.run!(R._sampler_transition(method, R.method_prototypes(ctx), (:n,), outputs))
    end
    refused(args...) = try
        built(args...)
        &quot;built&quot;
    catch err
        err isa ArgumentError ? err.msg : rethrow()
    end
    # An observer does not move the method&#39;s stream on, a state that it holds does not, and neither does a layer in
    # place of a routine that draws nothing. In a method that built one of them \`drawn\` would be 2, and it is 1.
    text = refused(merge(pieces, draws_from_lent), :go!, (:drawn, :seen))
    @test occursin(&quot;at the point \`after_lane!\` the observer \`draws_from_lent\` writes \`lane_counter\`, which is not its own&quot;, text)
    # Where the fields are found late, the update of the state that the observer holds is asked first.
    text = refused(merge(pieces, tells_lent), :go!, (:drawn, :seen))
    @test occursin(found == &quot;late&quot; ?
        &quot;the state \`draws_when_told\`, which an extension holds, writes \`lane_counter\` in its update \`draw_told!\`, which is not its own&quot; :
        &quot;at the point \`after_lane!\` the observer \`tells_lent\` writes \`lane_counter\`, which is not its own&quot;, text)
    text = refused(merge(pieces, judge_draws; replace=(:judge,)), :ask!, (:drawn, :weight))
    @test occursin(&quot;writes \`lane_counter\` in \`judge\`, which is not its own and which the routine it replaces does not write&quot;, text)
    # Nor does a state write what another state of the same observer keeps.
    text = refused(merge(pieces, tells_anothers), :go!, (:drawn, :seen), (:lane, :keeper_inside))
    @test occursin(&quot;the state \`draws_when_told\`, which an extension holds, writes \`keeper_inside_counter\` in its update &quot; *
        &quot;\`draw_told!\`, which is not its own&quot;, text)
    @test occursin(&quot;\`keeper\`, another state that the same text holds, keeps it as its own, as \`keeper.inside.counter\`&quot;, text)
    text = refused(merge(pieces, gives_lane_twice), :go!, (:drawn, :seen), (:lane, :mine))
    @test occursin(&quot;the observer \`gives_lane_twice\` gives \`mine\` to two states that it holds, \`one\` and \`two\`, and an update &quot; *
        &quot;of each writes it&quot;, text)
    # A stream of the observer&#39;s own. The build holds it as one value, and the draw writes a field of it. The method&#39;s
    # \`drawn\` stays 1.
    @testset &quot;a stream of the observer&#39;s own: $(observer.name)&quot; for (observer, names, left) in ((draws_its_own, (:lane, :mine), 5),
            (holds_lane, (:lane, :keeper_inside), 2), (gives_lane, (:lane, :mine), 2))
        out = built(merge(pieces, observer), :go!, (:drawn, :seen, :left), names)
        @test (out.drawn, out.left) == (1, left)
        @test out.seen ≈ R.random_normal(5, 1)
    end
    # The observer&#39;s own text can draw from it too.
    out = built(merge(pieces, draws_by_itself), :go!, (:drawn, :seen, :left), (:mine,))
    @test (out.drawn, out.left) == (1, 2)
    @test out.seen ≈ R.random_normal(5, 1)
    # The same for a line that writes a field of it, also without \`hints\`.
    out = built(merge(pieces, moves_its_own), :go!, (:drawn, :seen, :left), (:lane, :mine))
    @test (out.drawn, out.seen, out.left) == (1, 5, 2)
    # That line assigns a field of the observer&#39;s, so it stands under no guard.
    guarded = merge(R._KernelPieces((lends_rarely,); points=(:after_lane!, :rarely!)), moves_rarely)
    text = refused(guarded, :go!, (:drawn,), (:lane, :mine))
    @test occursin(&quot;the observer \`moves_rarely\` assigns its field \`mine\` at a point, in statements that this method runs under &quot; *
        &quot;\`only_saves_work\`&quot;, text)
    # The routine below draws, so the layer may draw too: one draw each.
    out = built(merge(pieces, judge_draws_again; replace=(:judge_by_draw,)), :ask_by_draw!, (:drawn, :weight))
    @test out.drawn == 3
    @test out.weight ≈ R.random_normal(5, 1) + R.random_normal(5, 2)
    # The same in place of an update. The layer moves the counter, as the update does, and writes no other field.
    out = built(merge(pieces, kick_draws_too; replace=(:kick!,)), :kick_it!, (:drawn, :kicked, :early))
    @test out.drawn == 3
    @test out.early ≈ R.random_normal(5, 1)
    @test out.kicked ≈ R.random_normal(5, 2)
    for layer in (kick_sets_key, kick_sets_key_alone)
        text = refused(merge(pieces, layer; replace=(:kick!,)), :kick_it!, (:drawn,))
        @test occursin(&quot;writes \`lane_key\` in \`kick!\`, which is not its own and which the routine it replaces does not write&quot;,
            text)
    end
    # A name that an equation of a held state gives to a value of another state makes that value none of its own.
    @testset &quot;a value of \`sums\` by a name of another state: $state&quot; for (observer, state) in (
            (sums_cleared_by_name, &quot;clears_by_name&quot;), (sums_cleared_by_second_name, &quot;clears_by_second_name&quot;))
        text = refused(merge(pieces, observer), :go!, (:drawn, :seen))
        @test occursin(&quot;the state \`$state\`, which an extension holds, writes \`sums_delta\` in its update \`clear!\`, which is &quot; *
            &quot;not its own&quot;, text)
        @test occursin(&quot;\`sums\`, another state that the same text holds, keeps it as its own, as \`sums.delta\`&quot;, text)
    end
    # And a state that only reads by such a name takes nothing from the one that writes: 1.0 and twice 3.0.
    out = built(merge(pieces, sums_shown_by_name), :go!, (:drawn, :seen))
    @test (out.drawn, out.seen) == (1, 7.0)
end

# ---- A layer that leaves out what the statement counts on ----
#
# \`x = total_three(w, renew!(), poke!())\` names \`w\` before a step that assigns it, so the call has \`w\` from before. Under a
# layer that leaves the assignment out, \`poke!\` writes into the array that Julia&#39;s call was given.
total_three(w, a, b) = sum(w) + a + b
total_two(n, a) = n + a
@kernel renews_array(w, x) = begin
    renew!() = begin
        w = zeros(2)
        return 1.0
    end
    renew_by_call!() = begin
        a = renew!()
        return a
    end
    poke!() = begin
        w[1] = 5.0
        return 1.0
    end
    go!() = begin
        x = total_three(w, renew!(), poke!())
    end
    go_by_call!() = begin
        x = total_three(w, renew_by_call!(), poke!())
    end
    go_with_copy!() = begin
        x = total_three(copy(w), renew!(), poke!())
    end
    go_after!() = begin
        a = renew!()
        x = total_three(w, a, poke!())
    end
end
@kernel renews_number(n, x) = begin
    renew!() = begin
        n = 7.0
        return 1.0
    end
    go!() = begin
        x = total_two(n, renew!())
    end
end
@kernel skips_array() = begin
    renews_array.renew!() = 1.0
end
# One layer in place of both, so nothing that runs is the method&#39;s own \`renew!\`.
@kernel skips_both() = begin
    renews_array.renew!() = 1.0
    renews_array.renew_by_call!() = 1.0
end
@kernel skips_call() = begin
    renews_array.renew_by_call!() = 1.0
end
@kernel skips_number() = begin
    renews_number.renew!() = 1.0
end

# The line writes into the array that \`w\` has before \`renew!\`.
@kernel fills_renewed(w, v) = begin
    renew!() = begin
        w = zeros(2)
        return 2.0
    end
    go!() = begin
        w .= v .* renew!()
    end
    go_after!() = begin
        a = renew!()
        w .= v .* a
    end
end
@kernel skips_renewed() = begin
    fills_renewed.renew!() = 2.0
end

@testset &quot;an array named before a step that assigns it is refused under a layer in place of that step&quot; begin
    built(state, layers, entry, inputs, outputs; replace=(:renew!,)) = begin
        pieces = R._KernelPieces((state,); open=replace)
        isempty(layers) || (pieces = merge(pieces, layers...; replace))
        ctx = R.MethodSource(; inputs=deepcopy(inputs))
        s = R._sampler_transition(R.kernel_method(ctx, pieces, entry), R.method_prototypes(ctx), keys(inputs), outputs)
        out, compiled = values(R.run!(s)), values(transition!(prepare_julia(s)))
        @test out == compiled
        out
    end
    inputs, outputs = (; w=[4.0, 2.0], x=0.0), (:x, :w)
    # The method in Julia. Without the assignment the call sees the 5.0 that \`poke!\` writes.
    function in_julia(assigns; by_copy=false, after=false)
        w = [4.0, 2.0]
        renew!() = (assigns &amp;&amp; (w = zeros(2)); 1.0)
        poke!() = (w[1] = 5.0; 1.0)
        x = after ? (a = renew!(); total_three(w, a, poke!())) :
            by_copy ? total_three(copy(w), renew!(), poke!()) : total_three(w, renew!(), poke!())
        (x, w)
    end
    @test in_julia(true) == (8.0, [5.0, 0.0]) &amp;&amp; in_julia(false) == (9.0, [5.0, 2.0])
    @testset &quot;$entry&quot; for entry in (:go!, :go_by_call!)
        @test built(renews_array, (), entry, inputs, outputs) == in_julia(true)
        @test_throws &quot;and the layer \`skips_array\` stands in place of \`renew!\`, which gives \`w\` another value there&quot; built(
            renews_array, (skips_array,), entry, inputs, outputs)
    end
    # The layer stands in place of the routine that calls \`renew!\`, alone and with one in place of \`renew!\` itself.
    @testset &quot;$(layer.name)&quot; for (layer, replace) in ((skips_call, (:renew_by_call!,)), (skips_both, (:renew!, :renew_by_call!)))
        @test_throws &quot;and the layer \`$(layer.name)\` stands in place of \`renew_by_call!\`, which gives \`w\` another value there&quot; built(
            renews_array, (layer,), :go_by_call!, inputs, outputs; replace)
    end
    # Both ways out that the refusal names are built, and have Julia&#39;s value with the layer and without it.
    @testset &quot;$entry&quot; for (entry, way) in ((:go_with_copy!, (; by_copy=true)), (:go_after!, (; after=true)))
        @test built(renews_array, (), entry, inputs, outputs) == in_julia(true; way...)
        @test built(renews_array, (skips_array,), entry, inputs, outputs) == in_julia(false; way...)
    end
    # A line that fills the array. Julia writes into the old one, which \`w\` still is where the layer leaves the assignment out.
    given = (; w=[4.0, 2.0], v=[1.0, 3.0])
    function filled(assigns; after=false)
        w, v = [4.0, 2.0], [1.0, 3.0]
        renew!() = (assigns &amp;&amp; (w = zeros(2)); 2.0)
        after ? (a = renew!(); w .= v .* a) : (w .= v .* renew!())
        (w,)
    end
    @test filled(true) == ([0.0, 0.0],) &amp;&amp; filled(false) == ([2.0, 6.0],)
    @test built(fills_renewed, (), :go!, given, (:w,)) == filled(true)
    @test_throws &quot;and the layer \`skips_renewed\` stands in place of \`renew!\`, which gives \`w\` another value there. A layer can &quot; *
        &quot;leave that out, and the line would write into a copy&quot; built(fills_renewed, (skips_renewed,), :go!, given, (:w,))
    @test_throws &quot;; give the step&#39;s result a name in a statement before the line&quot; built(
        fills_renewed, (skips_renewed,), :go!, given, (:w,))
    @test built(fills_renewed, (), :go_after!, given, (:w,)) == filled(true; after=true)
    @test built(fills_renewed, (skips_renewed,), :go_after!, given, (:w,)) == filled(false; after=true)
    # A number is the same with the assignment and without it.
    @test built(renews_number, (), :go!, (; n=3.0, x=0.0), (:x, :n)) == (4.0, 7.0)
    @test built(renews_number, (skips_number,), :go!, (; n=3.0, x=0.0), (:x, :n)) == (4.0, 3.0)
end

# How many equations the builds in \`f\` asked a second time for the shape of their result.
function asked_again(f)
    before = R._LAYOUTS_ASKED_AGAIN[]
    f()
    R._LAYOUTS_ASKED_AGAIN[] - before
end

@testset &quot;a vector times a matrix of one row has a shape, which only a build that needs it asks for&quot; begin
    # The shape and the element type are those of Julia&#39;s product. For two arrays of flags Julia&#39;s \`a * transpose(b)\` has
    # flags and \`a * permutedims(b)\` integers. Beside a plain matrix of one row the build cannot tell which of the two the
    # text means, since that is its example of a name that is given \`transpose(b)\`.
    for (a, b) in (([1.0, 2.0], [1.0, 2.0, 3.0]), (Float32[1, 2], [1.0]), ([1, 2], [3, 4]), ([true, false], [1.0]))
        made, product = R._outer_example(a, permutedims(b)), a * transpose(b)
        @test typeof(made) === typeof(product) &amp;&amp; size(made) == size(product)
    end
    @test R._outer_example([true], permutedims([true])) === R._unknown_layout
    # Beside the transposed vector itself it is the shape of \`a .* transpose(b)\`, and both forms give Julia&#39;s flags.
    a, b = [true, false], [true, true, false]
    for row in (transpose(b), b&#39;)
        made = R._outer_example(a, row)
        @test made isa Matrix{Bool} &amp;&amp; size(made) == size(a * row)
    end
    @testset &quot;two vectors of flags: $update&quot; for update in (:product!, :by_entries!)
        out = run!(compile_state_transition(flags_outer, update, (; a, b); outputs=(:both, :chosen)))
        @test out.both == a * transpose(b)
        @test out.chosen == ifelse.(a * transpose(b), 2.0, 0.5)
    end
    @test_throws ArgumentError compile_state_transition(flags_outer, :of_named_row!, (; a, b); outputs=(:chosen,))
    @test R._outer_example(ones(2, 2), ones(2, 2)) === R._unknown_layout

    # As the start of a field, without an example of it. The numbers are 2 x x&#39;.
    x = [1.0, 2.0, 3.0]
    summed = Ref{Any}()
    @test asked_again(() -&gt; summed[] = compile_state_transition(sums_outer, :go!, (; x); outputs=(:total,))) &gt; 0
    @test only(values(run!(summed[]))) ≈ x * x&#39;
    # As the indices of a read. The build asks what \`at\` is before it has all shapes: read as one index, a
    # vector of them would give a number.
    picks = compile_state_transition(picks_at, :go!, (; x, rows=[3, 1], unit=[1]); outputs=(:picked,))
    @test only(values(run!(picks))) == [3.0, 1.0]
    # A matrix with more rows is no such product, in Julia either.
    @test_throws &quot;a vector of 2 entries times a matrix of 2 rows; the matrix needs one row, as \`transpose(y)\` has&quot; (
        compile_state_transition(times_matrix, :go!, (; x=[1.0, 2.0], A=ones(2, 2)); outputs=(:wide,)))
    # A transition whose shapes the first pass knows asks nothing again.
    @test asked_again(() -&gt; compile_state_transition(splits_alone, :go!, (; k=5); outputs=(:folded,),
        hints=(; half=0, rest=0))) == 0
    # A read that needs \`j\` asks for its equation alone: \`i\` has its value from its second equation.
    source = R.MethodSource(; inputs=(; x))
    equation!(out, text, inputs...) =
        R._layout_rule!(R._MathLayout(Symbol[inputs...], Any[text], R), source, (out,), inputs)
    equation!(:i, :(x * transpose(x)), :x)
    equation!(:i, :(zero(x)), :x)
    equation!(:j, :(x * transpose(i)), :x, :i)
    @test asked_again(() -&gt; R._layout_so_far(source, :j)) == 1
end

# Expressions drawn at random over vectors, matrices and numbers, with the value that Julia gives each.
const DRAWN_FUNCTIONS = Dict{Symbol,Any}(:+ =&gt; +, :- =&gt; -, :* =&gt; *, :/ =&gt; /, :transpose =&gt; transpose, :adjoint =&gt; adjoint,
    :sum =&gt; sum, :maximum =&gt; maximum, :length =&gt; length, :zero =&gt; zero, :copy =&gt; copy, :vec =&gt; vec, :abs =&gt; abs, :exp =&gt; exp,
    :dot =&gt; dot, :norm =&gt; R.LinearAlgebra.norm, :map =&gt; (a, b) -&gt; map((s, t) -&gt; s + 2 * t, a, b))
function drawn_text(rng, names, depth)
    depth == 0 &amp;&amp; return rand(rng, names)
    part() = drawn_text(rng, names, rand(rng, 0:(depth - 1)))
    place() = rand(rng, (1, Symbol(&quot;:&quot;)))
    n = rand(rng, 1:18)
    n == 16 ? Expr(:call, :*, part(), part(), part()) : n == 17 ? Expr(Symbol(&quot;&#39;&quot;), part()) :
        n == 18 ? Expr(:call, :map, :((s, t) -&gt; s + 2 * t), part(), part()) :
        n &lt;= 4 ? Expr(:call, :*, part(), part()) : n == 5 ? Expr(:call, rand(rng, (:+, :-)), part(), part()) :
        n == 6 ? Expr(:call, :/, part(), 2) : n &lt;= 9 ? Expr(:call, rand(rng, (:transpose, :adjoint)), part()) :
        n == 10 ? Expr(:., rand(rng, (:*, :+)), Expr(:tuple, part(), part())) : n == 11 ? Expr(:., :exp, Expr(:tuple, part())) :
        n == 12 ? Expr(:call, rand(rng, (:sum, :maximum, :length, :norm, :zero, :copy, :vec, :-, :abs)), part()) :
        n == 13 ? Expr(:ref, part(), place()) : n == 14 ? Expr(:ref, part(), place(), place()) : Expr(:call, :dot, part(), part())
end
function drawn_value(x, values)
    x isa Expr || return x isa Symbol ? values[x] : x
    f, rest = x.args[1], x.args[2:end]
    x.head === :ref &amp;&amp; return drawn_value(f, values)[(i isa Int ? i : Colon() for i in rest)...]
    x.head === Symbol(&quot;&#39;&quot;) &amp;&amp; return drawn_value(f, values)&#39;
    f === :map &amp;&amp; (rest = rest[2:end])
    x.head === :. &amp;&amp; return broadcast(DRAWN_FUNCTIONS[f], (collect_row(drawn_value(a, values)) for a in rest[1].args)...)
    DRAWN_FUNCTIONS[f]((drawn_value(a, values) for a in rest)...)
end
# A dotted call gives a matrix for a transposed vector. The function \`broadcast\` keeps the row.
collect_row(x) = x isa AbstractMatrix ? Matrix(x) : x
drawn_shape(x) = x isa AbstractArray ? (eltype(x), size(x)) : typeof(x)
# What \`f\` gives, or nothing where the build refuses the expression, and where Julia fails on it.
drawn_or_nothing(f, errors=Union{ArgumentError,DimensionMismatch}) = try
    f()
catch err
    err isa errors ? nothing : rethrow()
end
drawn_julia(x, values) = drawn_or_nothing(() -&gt; drawn_value(x, values), Union{ArgumentError,DimensionMismatch,MethodError,BoundsError})

# \`r\` is given a transposed vector, and the kernel&#39;s own equations go on with it as Julia&#39;s row.
@kernel weight_of(x, y) = begin
    r = 2 * transpose(x)
    weight = r * y
end
is_array(x) = x isa AbstractArray
is_number(x) = x isa Number
@kernel reads_product(x, y) = begin
    go!() = begin
        weight = weight_of(x, y)
        inner = transpose(x) * y
        whole = 2 * sum(transpose(x) * y)
        kind = zero(inner)
        if is_array(weight)
            kind = kind - 1
        end
        if is_number(inner)
            kind = kind + 1
        end
    end
end

@testset &quot;a transposed vector times a vector is a number, as in Julia&quot; begin
    x, y, A, flat, c = [1.0, 2.0, 3.0], [0.5, 1.0, 2.0], [2.0 1 0; 1 3 0; 0 0 1], [1.0 2.0 3.0], 1.5
    values_of = Dict{Symbol,Any}(:x =&gt; x, :y =&gt; y, :A =&gt; A, :flat =&gt; flat, :c =&gt; c)
    # The example that the build gives an equation, in the pass that is asked, beside the value that Julia gives.
    # A name keeps a row as a plain matrix.
    example(text, again) = R._kept_example(
        R._MathLayout(collect(keys(values_of)), Any[text], @__MODULE__)(collect(Any, values(values_of)); again))
    alike(a, b) = b isa AbstractArray ? a isa Array &amp;&amp; eltype(a) === eltype(b) &amp;&amp; size(a) == size(b) : typeof(a) === typeof(b)
    first_pass = [
        :(transpose(x) * y) =&gt; transpose(x) * y, :(adjoint(x) * y) =&gt; adjoint(x) * y,
        :(transpose(x) * (A * y)) =&gt; transpose(x) * (A * y), :((transpose(x) * A) * y) =&gt; (transpose(x) * A) * y,
        :((2 * transpose(x)) * y) =&gt; (2 * transpose(x)) * y, :((transpose(x) / 2 + transpose(y)) * y) =&gt; (transpose(x) / 2 + transpose(y)) * y,
        :(transpose(x) * y + c) =&gt; transpose(x) * y + c, :(exp(-(transpose(x) * y))) =&gt; exp(-(transpose(x) * y)),
        :((transpose(x) * y) * x) =&gt; (transpose(x) * y) * x, :(transpose(x) * y &gt; c) =&gt; transpose(x) * y &gt; c,
        # A matrix of one row is no transposed vector, and a dotted operation makes one of a row.
        :(flat * y) =&gt; flat * y, :((2 .* transpose(x)) * y) =&gt; (2 .* transpose(x)) * y,
        # What a name keeps, and a row that is turned back.
        :(transpose(x)) =&gt; transpose(x), :(transpose(x) * A) =&gt; transpose(x) * A, :(transpose(transpose(x))) =&gt; transpose(transpose(x)),
        # \`map\` over transposed vectors of one kind gives one. Of two kinds it gives a matrix.
        :(map((s, t) -&gt; s + t, transpose(x), transpose(y)) * y) =&gt; map(+, transpose(x), transpose(y)) * y,
        :(map((s, t) -&gt; s + t, transpose(x), adjoint(y)) * y) =&gt; map(+, transpose(x), adjoint(y)) * y]
    for (text, value) in first_pass
        @test alike(example(text, false), value)
    end
    # What reads the number as an array of one entry was built before, and is. \`x&#39;\` and three factors have a shape
    # where the first pass leaves a name without one.
    for (text, value) in [:(x&#39;) =&gt; x&#39;, :(x&#39; * y) =&gt; x&#39; * y, :(x * y&#39;) =&gt; x * y&#39;, :(x&#39; * A * y) =&gt; x&#39; * A * y,
            :(transpose(x) * A * y + c) =&gt; transpose(x) * A * y + c, :(2 * x * transpose(y)) =&gt; 2 * x * transpose(y),
            :(c * flat * y) =&gt; c * flat * y, :(c * x&#39; * A * A) =&gt; c * x&#39; * A * A,
            :(sum(transpose(x) * y)) =&gt; sum(transpose(x) * y), :((transpose(x) * y)[1]) =&gt; (transpose(x) * y)[1],
            :(length(transpose(x) * y)) =&gt; 1, :(x * transpose(y)) =&gt; x * transpose(y)]
        @test example(text, false) === R._unknown_layout &amp;&amp; alike(example(text, true), value)
    end
    built = compile_state_transition(reads_product, :go!, (; x, y); outputs=(:weight, :inner, :whole, :kind))
    @test collect(values(run!(built))) == [17.0, 8.5, 17.0, 1.0]
end

@testset &quot;every shape that the build gives an equation is the shape of Julia&#39;s value&quot; begin
    values_of = Dict{Symbol,Any}(:x =&gt; [1.0, 2.0, 3.0], :y =&gt; [2.0, 0.5, 1.5], :A =&gt; reshape(collect(1.0:9.0), 3, 3),
        :flat =&gt; [1.0 2.0 3.0], :one =&gt; [0.5], :c =&gt; 1.5, :k =&gt; 2)
    names = collect(keys(values_of))
    rng = Xoshiro(20261224)
    given, wrong = 0, String[]
    for _ in 1:1200
        text = drawn_text(rng, (:x, :y, :x, :y, :A, :flat, :one, :c, :k, 2), 3)
        text isa Expr || continue
        for again in (false, true)
            shape = drawn_or_nothing(() -&gt; R._MathLayout(names, Any[text], @__MODULE__)(collect(Any, values(values_of)); again))
            (isnothing(shape) || shape === R._unknown_layout) &amp;&amp; continue
            value = drawn_julia(text, values_of)
            given += 1
            !isnothing(value) &amp;&amp; drawn_shape(shape) == drawn_shape(value) || push!(wrong, string(text))
        end
    end
    @test isempty(wrong)
    @test given &gt; 500
end

# A transposed vector with a name. The name keeps a matrix of one row in compiled Julia and Julia&#39;s row in the
# interpreter.
@kernel names_row(x, y) = begin
    go!() = begin
        r = transpose(x)
        inner = r * y
    end
end
# The same in a method without \`!\`, which owns the names that it assigns.
@kernel names_row_inside(x, y) = begin
    inside() = begin
        r = transpose(x)
        back = r * y
        return back
    end
    go!() = begin
        inner = inside()
    end
end
@kernel scales_inside(x, y) = begin
    inside() = begin
        scaled = x .* y
        return sum(scaled)
    end
    go!() = begin
        total = inside()
    end
end
# A name that takes its value beside a named tuple: a number of another type, and a transposed vector.
@kernel scales_beside(x, y, n, low, pair) = begin
    go!() = begin
        made = (; a=2 * low, b=3.0)
        low, pair = n, made
        scaled = x .* y
    end
end
@kernel names_row_beside(x, y, flat, low, pair) = begin
    go!() = begin
        made = (; a=2 * low, b=3.0)
        row = transpose(x)
        r = zero(flat)
        r, pair = row, made
        inner = r * y
    end
end
@kernel names_row_twice(x, y) = begin
    go!() = begin
        r = 2 * transpose(x)
        s = r
        back = transpose(s)
    end
end
@kernel holds_row(x, y) = begin
    r = transpose(x)
    inner = r * y
    go!() = begin
        x = x .+ inner
    end
end
@kernel uses_named_row(x, y, A) = begin
    go!() = begin
        r = transpose(x)
        scaled = r .* 2
        through = r * A
        total = sum(r)
        inner = dot(x, y)
    end
end

# The same where the name has an example before its equation is read: from an earlier line, from \`hints\`, or as an input.
@kernel starts_row(x, y, flat) = begin
    go!() = begin
        r = zero(flat)
        r = 2 * x&#39;
        inner = r * y
    end
end
@kernel starts_product(x, y, A) = begin
    go!() = begin
        inner = zero(dot(x, y))
        r = transpose(x)
        inner = r * A * y
    end
end
@kernel names_adjoint(x, y) = begin
    go!() = begin
        r = x&#39;
        inner = r * y
    end
end
@kernel calls_for_row(x, y) = begin
    go!() = begin
        r = turned(x)
        inner = r * y
    end
end
@kernel picks_unknown_row(result, y, up) = begin
    picked() = begin
        up &gt; 0 &amp;&amp; return turned(y)
        return turned(2 .* y)
    end
    go!() = begin
        inner = picked() * y
    end
end
@kernel doubles_result(x, y) = begin
    go!() = begin
        r = turned(x)
        doubled = r .* 2
    end
end
@kernel takes_row(r, y) = begin
    go!() = begin
        inner = r * y
    end
end
@kernel scales_row(r) = begin
    go!() = begin
        doubled = r .* 2
    end
end

# Beside a number under the name of the product. A sum of squares from a start, which is one number for the row and the
# matrix. Two equations whose shape the build does not know, with a number for the result: a start of another type than
# the sum, where the two agree, and a function, where they do not. The same through a function of \`bindings\`.
@kernel starts_number(x, y, c) = begin
    go!() = begin
        inner = zero(c)
        r = transpose(x)
        inner = r * y
    end
end
@kernel squares_of_row(x, c) = begin
    go!() = begin
        total = zero(c)
        r = transpose(x)
        total = sum(abs2, r, init=0.0)
    end
end
@kernel squares_from_whole(x, c) = begin
    go!() = begin
        total = zero(c)
        r = transpose(x)
        total = sum(abs2, r, init=0)
    end
end
@kernel squares_in_place(x, c) = begin
    go!() = begin
        total = zero(c)
        total = sum(abs2, transpose(x), init=0.0)
    end
end
@kernel asks_for_number(x, y) = begin
    go!() = begin
        r = transpose(x)
        kind = 0
        if is_number(r * y)
            kind = 1
        end
    end
end
@kernel hands_row_on(x, y) = begin
    go!() = begin
        r = transpose(x)
        inner = energy(r, y)
    end
end
# The function reaches its call under the name of an argument of an update.
@kernel hands_function_on(x, y) = begin
    turn_with!(given) = begin
        r = given(x)
        inner = r * y
    end
    go!() = begin
        turn_with!(turned)
    end
end

# A refusal of a NUTS builder shows an equation that fits the sizes of one example and not of another.
@testset &quot;an equation that does not fit other sizes is shown with the names of the text&quot; begin
    ctx = R.MethodSource(; inputs=(; x=zeros(3), y=zeros(3)))
    R.kernel_method(ctx, scales_inside, :go!)
    R.method_prototypes(ctx)
    unfit(moved...) = R._unfit_equation(ctx, ctx.layouts.asked, merge(ctx.layouts.values, Dict{Symbol,Any}(moved...)))
    @test unfit() === nothing
    @test unfit(:y =&gt; zeros(4)) == &quot;scaled = x .* y&quot;
    # \`low, pair = n, made\` gives a whole number to a name that holds a \`Float64\`. That is no misfit of the sizes.
    ctx = R.MethodSource(; inputs=(; x=zeros(3), y=zeros(3), n=1, low=0.0, pair=(; a=0.0, b=0.0)))
    R.kernel_method(ctx, scales_beside, :go!)
    R.method_prototypes(ctx)
    @test unfit() === nothing
    @test unfit(:y =&gt; zeros(4)) == &quot;scaled = x .* y&quot;
end

@testset &quot;an equation is refused where a transposed vector with a name has another shape than its matrix&quot; begin
    x, y = [1.0, 2.0, 3.0], [0.5, 1.0, 2.0]
    refused(state, outputs; inputs=(; x, y), more...) = try
        compile_state_transition(state, :go!, inputs; outputs, more...)
        &quot;a method was built&quot;
    catch err
        err isa ArgumentError ? err.msg : rethrow()
    end
    said(name, text) = &quot;\`$name\` is given a transposed vector. A name keeps one as a matrix of one row, and Julia gives &quot; *
        &quot;\`$text\` another shape for the transposed vector than for that matrix, so the targets of this method would &quot; *
        &quot;disagree. Write the product of two vectors as \`dot(x, y)\`, or write \`transpose(x)\` in the equation that uses it, &quot; *
        &quot;as in \`transpose(x) * y\`&quot;
    @test refused(names_row, (:inner,)) == said(&quot;r&quot;, &quot;inner = r * y&quot;)
    @test refused(names_row_inside, (:inner,)) == said(&quot;r&quot;, &quot;back = r * y&quot;)
    # Through a scaled row and a second name.
    turned = refused(names_row_twice, (:back,))
    @test occursin(&quot;is given a transposed vector&quot;, turned) &amp;&amp; occursin(&quot;\`back = transpose(&quot;, turned)
    # A row that an equation of the state gives.
    @test refused(holds_row, (:x,)) == said(&quot;r&quot;, &quot;inner = r * y&quot;)
    # A name with an example. The example is a matrix of one row, or the transposed vector itself, also for a function
    # of Julia that returns one.
    A, flat = [2.0 1 0; 1 3 0; 0 0 1], [1.0 2.0 3.0]
    @test refused(starts_row, (:inner,); inputs=(; x, y, flat)) == said(&quot;r&quot;, &quot;inner = r * y&quot;)
    @test refused(starts_product, (:inner,); inputs=(; x, y, A)) == said(&quot;r&quot;, &quot;inner = r * A * y&quot;)
    @test refused(names_row_beside, (:inner,); inputs=(; x, y, flat, low=1.0, pair=(; a=0.0, b=0.0))) == said(&quot;r&quot;, &quot;inner = r * y&quot;)
    @test refused(names_adjoint, (:inner,)) == said(&quot;r&quot;, &quot;inner = r * y&quot;)
    for r in (flat, transpose(x))
        @test refused(names_adjoint, (:inner,); hints=(; r)) == said(&quot;r&quot;, &quot;inner = r * y&quot;)
    end
    @test refused(calls_for_row, (:inner,); bindings=(; turned=transpose), hints=(; turned=transpose(x))) == said(&quot;r&quot;, &quot;inner = r * y&quot;)
    # An input whose example is one. The method keeps a matrix with its entries, from which the run starts.
    @test refused(takes_row, (:inner,); inputs=(; r=transpose(x), y)) == said(&quot;r&quot;, &quot;inner = r * y&quot;)
    # The transpose of a view is one as well, though it is no transpose of a \`Vector\`.
    @test refused(takes_row, (:inner,); inputs=(; r=transpose(view(x, 1:3)), y)) == said(&quot;r&quot;, &quot;inner = r * y&quot;)
    scales = compile_state_transition(scales_row, :go!, (; r=transpose(x)); outputs=(:doubled,))
    @test scales.inputs.r isa Matrix{Float64} &amp;&amp; scales.inputs.r == [1.0 2.0 3.0]
    @test only(values(run!(scales))) == [2.0 4.0 6.0]
    # The product into a name that holds a number.
    @test refused(starts_number, (:inner,); inputs=(; x, y, c=1.5)) == said(&quot;r&quot;, &quot;inner = r * y&quot;)
    # An equation whose shape the build does not know, also as a condition: nothing tells the two kinds apart. With
    # the transpose in the equation itself no name keeps it.
    unknown(text, instead) = &quot;\`r\` is given a transposed vector. A name keeps one as a matrix of one row, and the build &quot; *
        &quot;knows no shape for \`$text\`, so it cannot tell whether the targets of this method agree there. $instead&quot;
    in_place = &quot;Write the product of two vectors as \`dot(x, y)\`, or write \`transpose(x)\` in the equation that uses it, as &quot; *
        &quot;in \`transpose(x) * y\`&quot;
    @test refused(squares_from_whole, (:total,); inputs=(; x, c=1.5)) == unknown(&quot;total = sum(abs2, r, init = 0)&quot;, in_place)
    @test refused(asks_for_number, (:kind,)) == unknown(&quot;is_number(r * y)&quot;, in_place)
    for squares in (squares_of_row, squares_in_place)
        @test only(values(run!(compile_state_transition(squares, :go!, (; x, c=1.5); outputs=(:total,))))) == 14.0
    end
    # A function of \`bindings\` that is given the row, with an example of its result. The build asks the function&#39;s own
    # type or equations, and the example does not say that the two agree.
    handed(energy, example) = refused(hands_row_on, (:inner,); bindings=(; energy), hints=(; energy=example))
    in_function = &quot;Give \`energy\` the vector itself, and transpose it in that function&quot;
    @test handed((r, y) -&gt; vec(r) .+ y, zeros(3)) == unknown(&quot;inner = energy(r, y)&quot;, in_function)
    # Where the type of the function&#39;s result says no size for the matrix, the build knows one of the two shapes alone,
    # and says that and not that Julia gives them another: a number beside a vector, a transposed vector beside a matrix.
    for (energy, example) in (((r, y) -&gt; r * y, 0.0), ((r, y) -&gt; 2 * r, flat))
        @test handed(energy, example) == unknown(&quot;inner = energy(r, y)&quot;, in_function)
    end
    @test handed((r, y) -&gt; sum(abs2, r) + sum(y), 0.0) == &quot;a method was built&quot;
    # A function that returns a transposed vector, where the example is a matrix.
    @test refused(calls_for_row, (:inner,); bindings=(; turned=transpose), hints=(; turned=flat)) == said(&quot;r&quot;, &quot;inner = r * y&quot;)
    # So is one that returns the transpose of a view or of a range.
    for turned in (v -&gt; transpose(view(v, 1:3)), v -&gt; transpose(1.0:length(v)))
        @test refused(calls_for_row, (:inner,); bindings=(; turned), hints=(; turned=flat)) == said(&quot;r&quot;, &quot;inner = r * y&quot;)
    end
    # A function that returns its transposed vector among other values, by the rules alone: \`r = turned(x, y)\` with an
    # example of \`r\`, and one equation that reads \`r\`. The result is the example of \`out\`, or what the build says.
    function by_rules(turned, example, text)
        source = R.MethodSource(; inputs=(; x, y), hints=(; r=example))
        R._layout_rule!(R._CallLayout(:turned, BlackBoxKernel(:turned; native=NativeBinding(turned))), source, (:r,), (:x, :y))
        R._layout_rule!(R._MathLayout([:r, :y], Any[text], @__MODULE__), source, (:out,), (:r, :y))
        foreach(n -&gt; R._source_slot(source, n), (:r, :out))
        try
            R._resolve_layouts!(source)
            source.layouts.values[:out]
        catch err
            err isa Union{ArgumentError,DimensionMismatch} ? err.msg : rethrow()
        end
    end
    # In a named tuple the transposed vector is seen as in a tuple.
    @test by_rules((x, y) -&gt; (; a=transpose(x), b=2 .* y), (; a=flat, b=zeros(3)), :(r.a * y)) == said(&quot;r&quot;, &quot;out = r.a * y&quot;)
    # The vector beside it keeps the size of its example, so what reads the vector alone is built.
    pair(x, y) = (transpose(x), 2 .* y)
    @test drawn_shape(by_rules(pair, (flat, zeros(3)), :(r[2] .* 2))) == (Float64, (3,))
    @test by_rules(pair, (flat, zeros(3)), :(r[1] * y)) == said(&quot;r&quot;, &quot;out = r[1] * y&quot;)
    # Where Julia does not know the type of what the function returns, the build takes the example, and the first call
    # stops in both Julia forms. A matrix passes, and so does a transposed vector whose example is one.
    @noinline unknown_type(f) = x -&gt; Base.inferencebarrier(f)(x)
    calls(turned, example; state=calls_for_row, outputs=(:inner,)) = compile_state_transition(state, :go!, (; x, y);
        bindings=(; turned), hints=(; turned=example), outputs)
    both_forms(method) = (() -&gt; run!(method), () -&gt; transition!(prepare_julia(method)))
    stops = &quot;\`turned\` returned a transposed vector, and the example of its result in \`hints\` is a matrix of one row. Julia does &quot; *
        &quot;not know the type of this result before the call, so the build took the example, and the targets of this method would &quot; *
        &quot;disagree. Return a matrix, as \`reshape(x, 1, :)\` is, or give a transposed vector as the example&quot;
    for form in both_forms(calls(unknown_type(transpose), flat))
        @test_throws stops form()
    end
    # Under the name of an argument the function is still \`turned\` in the words, as \`bindings\` and \`hints\` have it.
    for form in both_forms(calls(unknown_type(transpose), flat; state=hands_function_on))
        @test_throws stops form()
    end
    for form in both_forms(calls(unknown_type(x -&gt; reshape(x, 1, :)), flat))
        @test only(values(form())) == [8.5]
    end
    for (turned, example) in ((unknown_type(transpose), transpose(x)), (transpose, flat)),
            form in both_forms(calls(turned, example; state=doubles_result, outputs=(:doubled,)))
        @test only(values(form())) == [2.0 4.0 6.0]
    end
    # The value that \`picked\` returns has no name in the text: the build calls it \`result\`, and a refusal says what it
    # is. With no shape of its own it takes the example of the input that has this name, and is a transposed vector
    # where that one is.
    picks(turned, result) = compile_state_transition(picks_unknown_row, :go!, (; result, y, up=1); bindings=(; turned),
        outputs=(:inner,))
    @test_throws &quot;the value of \`picked()\` in \`go!\` is given a transposed vector. A name keeps one as a matrix of one row, and &quot; (
        picks(unknown_type(transpose), transpose(x)))
    for form in both_forms(picks(unknown_type(x -&gt; reshape(x, 1, :)), flat))
        @test only(values(form())) == [5.25]
    end
    # The transpose of a matrix is a matrix, also where it has one row: its product with a vector is a vector of one
    # entry. A low-rank factor with one column is such a matrix, and the size of the transpose does not tell the two apart.
    column = Dict{Symbol,Any}(:U =&gt; zeros(3, 1), :z =&gt; zeros(3), :q =&gt; zeros(3))
    @test drawn_shape(R._layout_expr(:(transpose(U) * z), column, @__MODULE__)) == (Float64, (1,))
    @test R._layout_expr(:(-transpose(q) * q / 2), column, @__MODULE__) === 0.0
    # What has one shape for both is built, and so is \`dot\`.
    built = compile_state_transition(uses_named_row, :go!, (; x, y, A); outputs=(:scaled, :through, :total, :inner))
    scaled, through, total, inner = values(run!(built))
    @test scaled == [2.0 4.0 6.0] &amp;&amp; through == [4.0 7.0 3.0] &amp;&amp; (total, inner) == (6.0, 8.5)

    # At random: every equation that is built has one shape, for the row and for the matrix, and it is Julia&#39;s. In some
    # draws \`r\` or the result has an example before its equation is read. An equation whose shape the build does not
    # know is refused with such an example too.
    known = Dict{Symbol,Any}(:x =&gt; x, :y =&gt; y, :A =&gt; A, :c =&gt; 1.5)
    ways = (:(transpose(x)), :(x&#39;), :(c * adjoint(x)), :(transpose(x) * A * A), :(map((s, t) -&gt; s + 2 * t, transpose(x), transpose(y))))
    rng = Xoshiro(20261224)
    # The example of the result, or what the build says.
    reads(x, n) = x === n || x isa Expr &amp;&amp; any(a -&gt; reads(a, n), x.args)
    function resolved(way, text, hints)
        source = R.MethodSource(; inputs=(; x, y, A, c=1.5), hints)
        R._layout_rule!(R._MathLayout([:x, :y, :A, :c], Any[way], @__MODULE__), source, (:r,), (:x, :y, :A, :c))
        R._layout_rule!(R._MathLayout([:x, :y, :A, :c, :r], Any[text], @__MODULE__), source, (:out,), (:x, :y, :A, :c, :r))
        foreach(n -&gt; R._source_slot(source, n), (:r, :out))
        try
            R._resolve_layouts!(source)
            source.layouts.values[:out]
        catch err
            err isa Union{ArgumentError,DimensionMismatch} ? err.msg : rethrow()
        end
    end
    kept, turned_down, wrong = 0, 0, String[]
    for _ in 1:1500
        way, text = rand(rng, ways), drawn_text(rng, (:r, :r, :r, :x, :y, :A, :c, 2), 2)
        first_r, first_out = rand(rng, (nothing, flat, transpose(x))), rand(rng, 1:4)
        text isa Expr &amp;&amp; reads(text, :r) || continue
        r = drawn_value(way, known)
        both = map(v -&gt; drawn_julia(text, merge(known, Dict{Symbol,Any}(:r =&gt; v))), (r, Matrix(r)))
        hints = isnothing(first_r) ? (;) : (; r=first_r)
        out = resolved(way, text, hints)
        unknown = out isa String &amp;&amp; occursin(&quot;cannot infer sampler layout for out&quot;, out)
        first_out &lt;= 2 &amp;&amp; !isnothing(both[first_out]) &amp;&amp; (hints = (; hints..., out=both[first_out]); out = resolved(way, text, hints))
        out isa String &amp;&amp; (turned_down += !unknown; continue)
        kept += 1
        shape = drawn_shape(out)
        !unknown &amp;&amp; all(value -&gt; !isnothing(value) &amp;&amp; drawn_shape(value) == shape, both) ||
            push!(wrong, &quot;r = $way; out = $text; $(keys(hints))&quot;)
    end
    @test isempty(wrong)
    @test kept &gt; 200 &amp;&amp; turned_down &gt; 50
end

@testset &quot;several numbers that a function of Julia returns together have a shape&quot; begin
    # The shape is that of the results, and the function is not run. A function that is not pure, one of an
    # array and one that returns an array have none.
    @test R._joint_example(divrem, Any[5, 2]) === (0, 0)
    @test R._joint_example(frexp, Any[8.0]) === (0.0, 0)
    # Under names, and of a named tuple of numbers, as the functions of dual averaging have them.
    named = (; low=1.0, count=2)
    @test R._joint_example(x -&gt; (; low=x, count=1), Any[3.0]) === (; low=0.0, count=0)
    @test R._joint_example((r, by) -&gt; (; low=r.low + by, count=r.count + 1), Any[named, 1.0]) === (; low=0.0, count=0)
    @test R._joint_example(r -&gt; sum(r.low), Any[(; low=[1.0, 2.0])]) === R._unknown_layout
    @test R._joint_example(r -&gt; (; low=r.low, again=rand()), Any[named]) === R._unknown_layout
    @test all(x -&gt; x === R._unknown_layout, (R._joint_example(x -&gt; (x, rand()), Any[1.0]),
        R._joint_example(extrema, Any[[1.0, 2.0]]), R._joint_example(x -&gt; (x, [x]), Any[1.0]), R._joint_example(sin, Any[1.0])))
    splits_five = compile_state_transition(splits_inside, :go!, (; k=5); outputs=(:folded,))
    @test only(values(run!(splits_five))) == 210
    turns = compile_state_transition(turns_inside, :go!, (; x=0.3); outputs=(:up, :along))
    @test all(isapprox.(Tuple(values(run!(turns))), (sin(0.3), cos(0.3))))
    # ReactiveKernels writes \`divrem\` for JAX from its own code, so the module is written.
    @test jax_source(splits_five) isa String
end

# A kernel whose own text has a form of the second pass, and calls a kernel. One whose result has no shape.
@kernel squares_of(x, y) = begin
    gap = x .- y
    squares = gap * transpose(gap)
end
@kernel spread_of(x, y) = begin
    around = squares_of(x, y)
    halved = around ./ 2
end
@kernel sorted_of(x) = begin
    ordered = sort(x)
end
@kernel two_of(x) = begin
    once = x .+ 1
    twice = 2 .* x
    return once, twice
end
# Two kernels with names of Base, whose results have another shape and another type than Base&#39;s have.
# They stand in a module of their own, so that the names are Base&#39;s in the rest of this file.
module NamedAsBase
using ReactiveKernelMethods: @kernel
@kernel vec(x) = begin
    square = x * transpose(x)
end
@kernel cld(k, n) = begin
    share = k / n
end
@kernel calls_them(x, k, n) = begin
    go!() = begin
        table = vec(x)
        part = cld(k, n)
        parts = zero(x) .+ part
    end
end
end
@kernel calls_spread(x, y) = begin
    go!() = begin
        half = spread_of(x, y)
    end
end
@kernel calls_sorted(x) = begin
    go!() = begin
        half = sorted_of(x)
    end
end

# The same line after one that gives the name a shape, and an equation of a state.
@kernel starts_sorted(x) = begin
    go!() = begin
        half = zero(x)
        half = sorted_of(x)
    end
end
@kernel holds_sorted(x) = begin
    ordered = sort(x)
    go!() = begin
        x = x .+ ordered
    end
end
# The same value without a shape where the state has no name for it. \`half\` is the own name of a method without \`!\`,
# and the value of its call has no name in the text of \`go!\`.
@kernel names_sorted(x) = begin
    halved() = begin
        half = sorted_of(x)
        return half
    end
    go!() = begin
        x = x .+ halved()
    end
end
# The same with the first way out that the stop names: an earlier line of \`halved\` starts the name.
@kernel starts_own_sorted(x) = begin
    halved() = begin
        half = zero(x)
        half = sorted_of(x)
        return half
    end
    go!() = begin
        x = x .+ halved()
    end
end
# \`add!\` writes \`x\` before it reads \`k\`, and \`ordered\` follows from \`x\`: the build keeps the value of the argument
# under a name of its own (\`_kernel_hold\`).
@kernel keeps_sorted(x) = begin
    ordered = sort(x)
    add!(k) = begin
        x = x .+ 1
        x = x .+ k
    end
    go!() = begin
        add!(ordered)
    end
end
# Two \`return\`s with two expressions: the lowering gives the result a name, and there is no one expression for it.
@kernel picks_sorted(x, y, flag) = begin
    picked() = begin
        flag &gt; 0 &amp;&amp; return sorted_of(x)
        return sorted_of(y)
    end
    go!() = begin
        x = x .+ picked()
    end
end
# Texts whose value without a shape has a name of the build&#39;s own, beside names of the text or alone. \`opaque\` is a
# function of \`bindings\`, \`parted\` one that names its two results, and the build has a shape for the result of neither.
reach_of(ends) = maximum(ends.a) - minimum(ends.x)
@kernel sorted_ends(x) = begin
    low = sort(x)
    high = sort(2 .* x)
end
# The same results, whose shapes the build finds itself.
@kernel scaled_ends(x) = begin
    low = 3 .* x
    high = 2 .* x
end
@kernel handed_on(x, shape) = begin
    value = shape(x)
end
@kernel shapeless(x, v) = begin
    twice!() = begin
        a = 2 .* opaque(x)
    end
    entry!() = begin
        v[1] = opaque(x)
    end
    handed!() = begin
        a = handed_on(x, opaque)
    end
    whole!() = begin
        a = opaque(x)
        b = reach_of((; a, x))
    end
end
@kernel shapeless_record(x) = begin
    r = parted(x)
    go!() = begin
        x = x .+ r.low
    end
end
@kernel shapeless_pair(x) = begin
    a, b = opaque(x)
    go!() = begin
        x = x .+ a .* b
    end
end
@kernel shapeless_places(x) = begin
    a, b = parted(x)
    go!() = begin
        x = x .+ a .* b
    end
end
# The results of \`parted\` by their names in the other places: taken apart by an equation, and in updates.
@kernel shapeless_fields(x) = begin
    (; low, high) = parted(x)
    go!() = begin
        x = x .+ low .* high
    end
end
# The same for a function that names one result.
@kernel shapeless_field(x) = begin
    (; high) = parted(x)
    go!() = begin
        x = x .+ high
    end
end
@kernel handed_pair(x, shape) = begin
    low = shape(x)
    high = 2 .* low
    return low, high
end
@kernel shapeless_results(x) = begin
    record!() = begin
        r = parted(x)
        x = x .+ r.low
    end
    fields!() = begin
        (; low, high) = parted(x)
        x = x .+ low .* high
    end
    called!() = begin
        x = x .+ least()
    end
    least() = begin
        mine = parted(x)
        result = 2 .* mine.low
        return result
    end
    handed!() = begin
        r = handed_pair(x, opaque)
        x = x .+ r.low
    end
    # An earlier line starts the name.
    started!() = begin
        r = (; low=zero(x), high=zero(x))
        r = parted(x)
        x = x .+ r.low
    end
end

@testset &quot;the result of a kernel of the module has the shape that the kernel&#39;s equations give it&quot; begin
    x, y = [1.0, 2.0, 4.0], [0.5, 0.5, 1.0]
    @test size(R._kernel_example(spread_of, Any[x, y])) == (3, 3)
    @test typeof(R._kernel_example(emptied, Any[Float32[1, 2]])) === Vector{Float32}
    # Several results are a named tuple of their shapes.
    @test map(size, R._kernel_example(two_of, Any[x])) == (; once=(3,), twice=(3,))
    # Another number of arguments, and an equation without a shape.
    @test all(e -&gt; e === R._unknown_layout, (R._kernel_example(emptied, Any[x, y]), R._kernel_example(sorted_of, Any[x])))
    # A kernel of the module with the name of a function of Base has its own shape, and not that function&#39;s.
    named = compile_state_transition(NamedAsBase.calls_them, :go!, (; x, k=5, n=2); outputs=(:table, :part, :parts))
    @test values(run!(named)) == (x * x&#39;, 2.5, [2.5, 2.5, 2.5])
    @test values(transition!(prepare_julia(named))) == (x * x&#39;, 2.5, [2.5, 2.5, 2.5])
    half = compile_state_transition(calls_spread, :go!, (; x, y); outputs=(:half,))
    @test only(values(run!(half))) ≈ (x .- y) * (x .- y)&#39; ./ 2
end

@testset &quot;the refusal of a name without a shape shows the equation, and both ways out that it names build the method&quot; begin
    x = [3.0, 1.0, 2.0]
    refused(state, outputs) = try
        compile_state_transition(state, :go!, (; x); outputs)
        &quot;a method was built&quot;
    catch err
        err isa ArgumentError ? err.msg : rethrow()
    end
    ways(name) = &quot;In an update, an earlier line can start the name from a value whose shape is known, as &quot; *
        &quot;\`$name = zero(x)\` does. Where the function that builds the method takes \`hints\`, an example of the value does &quot; *
        &quot;it too: \`hints=(; $name=value)\`&quot;
    # A kernel with an equation that the build has no shape for is refused at the line that calls it.
    @test refused(calls_sorted, (:half,)) == &quot;cannot infer sampler layout for half: the build knows no shape for the &quot; *
        &quot;result of \`half = sorted_of(x)\`. &quot; * ways(&quot;half&quot;)
    @test refused(holds_sorted, (:x,)) == &quot;cannot infer sampler layout for ordered: the build knows no shape for the &quot; *
        &quot;result of \`ordered = sort(x)\`. &quot; * ways(&quot;ordered&quot;)
    # A value that the build named is shown as the text has it. The names that the stop lists stand before its colon.
    listed(text) = something(match(r&quot;^cannot infer sampler layout for (.*?): the build knows no shape for &quot;, text), (text,))[1]
    # The own name of a method without \`!\`, and a value of an expression that has no name in the text.
    own = refused(names_sorted, (:x,))
    @test occursin(r&quot;(^|, )half(, |$)&quot;, listed(own))
    @test occursin(&quot;the value of \`halved()\` in \`go!\`&quot;, listed(own))
    @test occursin(&quot;the build knows no shape for the result of \`half = sorted_of(x)\`&quot;, own)
    # The ways out are written with the name as \`halved\` has it, and say in whose text the earlier line goes. Both
    # build the method: the earlier line, and an example under the name of the method&#39;s own value.
    @test endswith(own, &quot;In the text of \`halved\`, an earlier line can start the name from a value whose shape is known, &quot; *
        &quot;as \`half = zero(x)\` does. Where the function that builds the method takes \`hints\`, an example of the value does &quot; *
        &quot;it too: \`hints=(; half=value)\`&quot;)
    started_own = compile_state_transition(starts_own_sorted, :go!, (; x); outputs=(:x,))
    @test only(values(run!(started_own))) == [4.0, 3.0, 5.0]
    hinted_own = compile_state_transition(names_sorted, :go!, (; x); outputs=(:x,), hints=(; half=x))
    @test only(values(run!(hinted_own))) == [4.0, 3.0, 5.0]
    # The value of an argument that the build keeps across a write.
    kept = refused(keeps_sorted, (:x,))
    @test occursin(&quot;the argument \`k\` of \`add!\`&quot;, listed(kept))
    @test occursin(&quot;the build knows no shape for the result of \`ordered = sort(x)\`&quot;, kept)
    # The ways out are those of \`ordered\`, the state&#39;s name for the value that the call hands over.
    @test endswith(kept, ways(&quot;ordered&quot;))
    # A value that two \`return\`s give has no one expression.
    picked = try
        compile_state_transition(picks_sorted, :go!, (; x, y=x, flag=1.0); outputs=(:x,))
        &quot;a method was built&quot;
    catch err
        err isa ArgumentError ? err.msg : rethrow()
    end
    @test occursin(&quot;a value that \`picked\` computes&quot;, listed(picked))
    @test occursin(&quot;the value of \`picked()\` in \`go!\`&quot;, listed(picked))
    # Such a value has no key of \`hints\`. The one way out is a name for it in the text of \`picked\`, started on an
    # earlier line, which is the form of \`starts_own_sorted\`.
    @test endswith(picked, &quot;In the text of \`picked\`, the value can have a name, which an earlier line starts from a value &quot; *
        &quot;whose shape is known, as \`name = zero(x)\` does&quot;)
    # None of the three shows a name that the build made.
    @test !any(occursin(&#39;#&#39;, text) for text in (own, kept, picked))
    # A value of the build&#39;s own that has no words is left out of the list, and where nothing else lacks a shape, the
    # words say that it has no name. A result that an equation reads by its name is said with the dot. Each text is
    # held by the whole message, so no name that the build made stands in it, and no number of the session.
    opaque = u -&gt; 2 .* u
    stopped(state, update, inputs, outputs, bindings; more...) = try
        compile_state_transition(state, update, inputs; outputs, bindings, more...)
        &quot;a method was built&quot;
    catch err
        err isa ArgumentError ? err.msg : rethrow()
    end
    stop(listed, line, name) = &quot;cannot infer sampler layout for $listed: the build knows no shape for the result of &quot; *
        &quot;\`$line\`. &quot; * ways(name)
    @testset &quot;\`$update\`&quot; for (update, output, words) in (
            (:twice!, :a, stop(&quot;a&quot;, &quot;opaque(x)&quot;, &quot;name&quot;)),
            (:entry!, :v, stop(&quot;a value that has no name in the text&quot;, &quot;opaque(x)&quot;, &quot;name&quot;)),
            (:handed!, :a, stop(&quot;a&quot;, &quot;shape(x)&quot;, &quot;name&quot;)),
            (:whole!, :b, stop(&quot;a, b&quot;, &quot;a = opaque(x)&quot;, &quot;a&quot;)))
        @test stopped(shapeless, update, (; x, v=[1.0, 2.0]), (output,), (; opaque)) == words
    end
    @test stopped(shapeless_pair, :go!, (; x), (:x,), (; opaque)) == stop(&quot;a, b&quot;, &quot;opaque(x)&quot;, &quot;name&quot;)
    # A function that names its results: the line is shown as the text has it, and the ways out are for all its results.
    parted = PureKernel(sorted_ends; have=(:x,), want=(; low=:low, high=:high))
    named(listed, line, way=&quot;&quot;) = &quot;cannot infer sampler layout for $listed: the build knows no shape for the result of &quot; *
        &quot;\`$line\`. $(way)Where the function that builds the method takes \`hints\`, an example of each result does it&quot; *
        &quot;$(isempty(way) ? &quot;&quot; : &quot; too&quot;): \`hints=(; parted=(; low=value, high=value))\`&quot;
    start_line(within, name) = &quot;$within, an earlier line can start the name from values whose shapes are known, as &quot; *
        &quot;\`$name = (; low=zero(x), high=zero(x))\` does. &quot;
    @test stopped(shapeless_record, :go!, (; x), (:x,), (; parted)) == named(&quot;r.low, r.high, r&quot;, &quot;r = parted(x)&quot;)
    @test stopped(shapeless_fields, :go!, (; x), (:x,), (; parted)) == named(&quot;low, high&quot;, &quot;parted(x)&quot;)
    by_name(update) = stopped(shapeless_results, update, (; x), (:x,), (; parted, opaque))
    @test stopped(shapeless_places, :go!, (; x), (:x,), (; parted)) == named(&quot;a, b&quot;, &quot;parted(x)&quot;)
    @test by_name(:record!) == named(&quot;r.low, r.high&quot;, &quot;r = parted(x)&quot;, start_line(&quot;In an update&quot;, &quot;r&quot;))
    @test by_name(:fields!) == named(&quot;the value of \`parted(x)\` in \`fields!\`, low, high&quot;, &quot;parted(x)&quot;, &quot;In the text of &quot; *
        &quot;\`fields!\`, the results can have a name, which an earlier line starts from values whose shapes are known, as &quot; *
        &quot;\`name = (; low=zero(x), high=zero(x))\` does. &quot;)
    # \`result\` is a name of the text too: the list has every name without a shape.
    @test startswith(by_name(:called!), &quot;cannot infer sampler layout for mine.low, mine.high, result&quot;)
    @test endswith(by_name(:called!), chopprefix(named(&quot;&quot;, &quot;mine = parted(x)&quot;, start_line(&quot;In the text of \`least\`&quot;, &quot;mine&quot;)),
        &quot;cannot infer sampler layout for &quot;))
    @test by_name(:handed!) == stop(&quot;r.low, r.high&quot;, &quot;shape(x)&quot;, &quot;name&quot;)
    # An example of the results that does not fit the shapes which the build finds itself: the words name the result that
    # differs as the text has it, or by its name in the function.
    known = PureKernel(scaled_ends; have=(:x,), want=(; low=:low, high=:high))
    @testset &quot;an example that does not fit: \`$state\`&quot; for (state, name) in ((shapeless_record, &quot;r.high&quot;),
            (shapeless_places, &quot;b&quot;), (shapeless_fields, &quot;the result \`high\` of \`parted\`&quot;))
        @test stopped(state, :go!, (; x), (:x,), (; parted=known); hints=(; parted=(; low=x, high=[1, 2, 3]))) ==
            &quot;inconsistent sampler layout for $name: Vector{Int64} and Vector{Float64} must agree in type and array axes&quot;
    end
    @test stopped(shapeless_field, :go!, (; x), (:x,), (; parted=PureKernel(scaled_ends; have=(:x,), want=(; high=:high)));
        hints=(; parted=(; high=[1, 2, 3]))) == &quot;inconsistent sampler layout for the result \`high\` of \`parted\`: &quot; *
        &quot;Vector{Int64} and Vector{Float64} must agree in type and array axes&quot;
    # Each way out builds, and the method has Julia&#39;s value.
    ends = (; low=sort(x), high=sort(2 .* x))
    @testset &quot;a way out for the results of a function that names them: \`$state\`, \`$update\`&quot; for (state, update, more, expected) in (
            (shapeless_record, :go!, (; hints=(; parted=ends)), x .+ ends.low),
            (shapeless_fields, :go!, (; hints=(; parted=ends)), x .+ ends.low .* ends.high),
            (shapeless_places, :go!, (; hints=(; parted=ends)), x .+ ends.low .* ends.high),
            (shapeless_results, :record!, (; hints=(; parted=ends)), x .+ ends.low),
            (shapeless_results, :fields!, (; hints=(; parted=ends)), x .+ ends.low .* ends.high),
            (shapeless_results, :called!, (; hints=(; parted=ends)), x .+ 2 .* ends.low),
            (shapeless_results, :started!, (;), x .+ ends.low))
        method = compile_state_transition(state, update, (; x); outputs=(:x,), bindings=(; parted, opaque), more...)
        @test only(values(run!(method))) == expected
        @test only(values(transition!(prepare_julia(method)))) == expected
    end
    # The build writes the equation of a read at a vector of indices itself, with names of its own.
    read = R._MathLayout([:x, :i], Any[:(x[i, :])], R)
    @test R._equation_text(read, (:A, :rows), (:picked,)) == &quot;picked = A[rows, :]&quot;
    @test R._equation_text(read, (Symbol(&quot;#record3&quot;), :rows), (:picked,)) === nothing
    started = compile_state_transition(starts_sorted, :go!, (; x); outputs=(:half,))
    @test only(values(run!(started))) == [1.0, 2.0, 3.0]
    hinted = compile_state_transition(calls_sorted, :go!, (; x); outputs=(:half,), hints=(; half=x))
    @test only(values(run!(hinted))) == [1.0, 2.0, 3.0]
    held = compile_state_transition(holds_sorted, :go!, (; x); outputs=(:x,), hints=(; ordered=x))
    @test only(values(run!(held))) == [4.0, 3.0, 5.0]
end

# Functions of \`bindings\` that name their results: \`twice\` names one, an array, \`summed\` one, a number, and \`pair\` two.
@kernel doubled_values(x) = begin
    value = 2 .* x
end
@kernel sum_of_values(x) = begin
    value = sum(x)
end
@kernel moved_and_scaled(x, by) = begin
    low = x .- by
    high = x .* by
    both = low .+ high
end
@kernel one_named_result(x, by) = begin
    r = twice(x)
    s = summed(x)
    (; doubled) = twice(by .* x)
    added = x .+ r.doubled
    record!() = begin
        x = x .+ r.doubled
    end
    number!() = begin
        x = x .+ s.total
    end
    fields!() = begin
        x = x .+ doubled
    end
    equation!() = begin
        x = added
    end
end
@kernel handed_twice(x, shape) = begin
    r = shape(x)
    out = x .+ r.doubled
end
@kernel one_result_in_an_update(x, total) = begin
    record!() = begin
        r = twice(x)
        x = x .+ r.doubled
    end
    fields!() = begin
        (; doubled) = twice(x)
        x = x .+ doubled
    end
    number!() = begin
        r = summed(x)
        total = r.total
    end
    # No other line gives \`seen\` a shape.
    seen!() = begin
        r = twice(x)
        seen = r.doubled
    end
    handed!() = begin
        x = handed_twice(x, twice)
    end
end
@kernel results_by_place(x, by) = begin
    a, b = pair(x, by)
    go!() = begin
        x = a .- 3 .* b
    end
end
@kernel results_by_place_in_an_update(x, by) = begin
    go!() = begin
        a, b = pair(x, by)
        x = a .- 3 .* b
    end
end

@testset &quot;the results of a function that names them: one result, and two that a line takes by their place&quot; begin
    x, by, total = [1.0, 10.0, 4.0], 3.0, 0.0
    bindings = (; twice=PureKernel(doubled_values; have=(:x,), want=(; doubled=:value)),
        summed=PureKernel(sum_of_values; have=(:x,), want=(; total=:value)))
    # The method on the interpreter and in compiled Julia.
    values_of(method) = (only(values(run!(method))), only(values(transition!(prepare_julia(method)))))
    @testset &quot;one result: \`$update\` of \`$state\`&quot; for (state, update, output, more, expected) in (
            (one_named_result, :record!, :x, (;), 3 .* x),
            (one_named_result, :number!, :x, (;), x .+ sum(x)),
            (one_named_result, :fields!, :x, (;), x .+ 2 .* by .* x),
            (one_named_result, :equation!, :x, (;), 3 .* x),
            (one_result_in_an_update, :record!, :x, (;), 3 .* x),
            (one_result_in_an_update, :fields!, :x, (;), 3 .* x),
            (one_result_in_an_update, :number!, :total, (;), sum(x)),
            (one_result_in_an_update, :seen!, :seen, (;), 2 .* x),
            (one_result_in_an_update, :handed!, :x, (;), 3 .* x),
            # An example of the result says what the build finds itself.
            (one_named_result, :record!, :x, (; hints=(; twice=(; doubled=x))), 3 .* x),
            (one_result_in_an_update, :seen!, :seen, (; hints=(; twice=(; doubled=x))), 2 .* x))
        start = state === one_named_result ? (; x, by) : (; x, total)
        method = compile_state_transition(state, update, start; outputs=(output,), bindings, more...)
        @test all(==(expected), values_of(method))
    end
    # The first name takes the first result, in the order in which the function names them.
    low, high = x .- by, x .* by
    pair(want) = (; pair=PureKernel(moved_and_scaled; have=(:x, :by), want))
    @testset &quot;two results by their place: \`$state\`&quot; for state in (results_by_place, results_by_place_in_an_update)
        build(want) = compile_state_transition(state, :go!, (; x, by); outputs=(:x,), bindings=pair(want))
        @test all(==(low .- 3 .* high), values_of(build((; low=:low, high=:high))))
        @test all(==(high .- 3 .* low), values_of(build((; high=:high, low=:low))))
        # A line with fewer names than results, or with more, is refused in the same words in both places.
        refused(want) = try build(want); &quot;nothing thrown&quot; catch err; err isa ArgumentError ? err.msg : rethrow() end
        words(record) = &quot;pair returns the record $record; give it a name of its own, as in \`r = pair(...)\`, or name its &quot; *
            &quot;results, as in \`$record = pair(...)\`&quot;
        @test refused((; low=:low, high=:high, both=:both)) == words(&quot;(; low, high, both)&quot;)
        @test refused((; low=:low)) == words(&quot;(; low)&quot;)
    end
end

@testset &quot;a second name for a record of the header&#39;s is no record of the observer&#39;s own, and a copy of it is&quot; begin
    pieces = R._KernelPieces((paces,); points=(:after_pace!,))
    inputs = (; k=2, u=7, v=8)
    # \`pair\` is a group that stands for inputs alone, which a header may name (\`_check_header\`).
    built(observer) = begin
        ctx = R.MethodSource(; inputs)
        ctx, R.kernel_method(ctx, merge(pieces, observer), :pace!; groups=(; pair=(; left=:u, right=:v)))
    end
    # Read through the second name: built, and the values are the method&#39;s inputs. 7 + 8 + 3.
    ctx, method = built(renames_pair)
    out = R.run!(R._sampler_transition(method, R.method_prototypes(ctx), keys(inputs), (:at, :seen)))
    @test out.at == 3
    @test out.seen == 18
    # Written through the second name: refused at the point, as a write through \`pair\` itself is. The
    # record&#39;s values are the method&#39;s, whatever name the observer&#39;s text has for the record.
    text = try
        built(writes_renamed)
        &quot;built&quot;
    catch err
        sprint(showerror, err)
    end
    @test occursin(&quot;at the point \`after_pace!\` the observer \`writes_renamed\` writes \`u\`, which is not its own&quot;, text)
    @test occursin(&quot;\`u\` is a value of \`pair\`, a name in its header: an extension reads that and never assigns it, also not &quot; *
        &quot;through another name for it, as \`mine = pair\` gives one&quot;, text)
    # A copy of the record is the observer&#39;s own, and a held state&#39;s update that is handed it whole writes
    # a field of it: \`kept_right\` is \`at\`, which is 3, where the copy began the call as \`v\`, which is 8.
    # The read through the second name gives what was written, and the field that nothing writes is \`u\`
    # as copied, which is 7.
    ctx, method = built(keeps_pair)
    out = R.run!(R._sampler_transition(method, R.method_prototypes(ctx), keys(inputs),
        (:at, :kept_right, :shown, :copied, :filler_filled)))
    @test out.at == 3
    @test out.kept_right == 3
    @test out.shown == 3
    @test out.copied == 7
    @test out.filler_filled == 1
    # Still open: the field of the copy that no update writes, \`kept_left\`, is no quantity of the method.
    # It is one quantity with the value it was copied from, \`u\`. An entry that is asked for it by name
    # stops, in words that name neither the copy nor the way out, which is \`copied = kept.left\` above.
    text = try
        R.run!(R._sampler_transition(method, R.method_prototypes(ctx), keys(inputs), (:at, :kept_left)))
        &quot;run&quot;
    catch err
        sprint(showerror, err)
    end
    @test occursin(&quot;method names unknown quantity kept_left&quot;, text)
end

# A state that the method holds and hands on: at a point, and to a routine that it opens. The text that takes it is an
# extension&#39;s, and a call of an update on its argument runs the update of the state that was handed
# (\`_kernel_formals\`, \`_handed_state\`, src/kernel_methods.jl). \`marks_more\` and \`marks_double\` keep nothing of their
# own and write into the record that they are told, so two of them that are given the same value under the same
# input name have one record.
@kernel marks_more(t) = begin
    mark!(record) = begin
        record.right = t + 1
    end
end
@kernel marks_double(t) = begin
    mark!(record) = begin
        record.right = 2t
    end
end
# The point passes the state that the method holds as \`up\`.
@kernel walks(t) = begin
    up = marks_more(t)
    walk!() = begin
        after_walk!(; walker=up)
    end
end
# The observer holds a state of its own with an update of the same name, given the same value under the same input
# name: by its record \`mine\` is the same as \`up\`. \`kept\` is a record of the observer&#39;s own, which the update writes.
@kernel marks_at_the_point(pair, t) = begin
    kept = copy(pair)
    mine = marks_double(t)
    after_walk!(; walker) = begin
        mark!(walker, kept)
        by_handed = kept.right
    end
end
# The point passes a state that is named with a dot: \`inner\`, which the state \`keeper\` holds. No text at the top of
# the method holds it, and no state there has its record.
@kernel keeps_marker(t) = begin
    inner = marks_double(t)
    mark_inner!(record) = begin
        mark!(inner, record)
    end
end
@kernel strolls(t) = begin
    keeper = keeps_marker(t)
    stroll!() = begin
        after_walk!(; walker=keeper.inner)
    end
end
# A routine of the module with the name of the states&#39; update. An observer&#39;s text finds it by that name where its
# argument is no state.
@kernel mark!(walker, record) = begin
    record.right = 100 * walker.t
end
@kernel marks_far(pair) = begin
    kept = copy(pair)
    after_walk!(; walker) = begin
        mark!(walker, kept)
        by_handed = kept.right
    end
end
# The method hands the state to a routine that it opens, and a layer replaces that routine.
@kernel walks_judged(t) = begin
    up = marks_more(t)
    judge(p) = p.t &gt; 0
    walk!() = begin
        ok = judge(up)
    end
end
@kernel marks_in_the_routine(pair, t) = begin
    kept = copy(pair)
    mine = marks_double(t)
    walks_judged.judge(p) = begin
        mark!(p, kept)
        by_handed = kept.right
        return next(p)
    end
end

@testset &quot;a held state that a point or an open routine hands to an extension runs its own update there&quot; begin
    inputs = (; t=3.0, u=7.0, v=8.0)
    groups = (; pair=(; left=:u, right=:v))
    run_one(pieces, entry, outputs) = begin
        ctx = R.MethodSource(; inputs)
        method = R.kernel_method(ctx, pieces, entry; groups)
        R.run!(R._sampler_transition(method, R.method_prototypes(ctx), keys(inputs), outputs))
    end
    # At a point. The observer&#39;s own \`mine\` has the record of \`up\`, and both have an update \`mark!\`. By reading its
    # source, the line before this change (and 0.1.96) knows the argument by its record alone and refuses the call:
    # &quot;\`after_walk!\` calls \`mark!\` on \`walker\`, a state that it was handed, and the build cannot tell which of these it
    # is&quot;. The state that the point passed runs its update, 3 + 1. That of the observer&#39;s own state would give 2 * 3.
    out = run_one(merge(R._KernelPieces((walks,); points=(:after_walk!,)), marks_at_the_point), :walk!, (:by_handed,))
    @test out.by_handed == 4.0
    # At a point, with a dot. By reading its source, the line before this change (and 0.1.96) looks for the state among
    # those that the texts at the top of the method hold, finds none, and takes \`mark!\` for the routine of the module,
    # with the values of \`inner\` as its argument: 100 * 3. The state&#39;s own update runs, 2 * 3.
    out = run_one(merge(R._KernelPieces((strolls,); points=(:after_walk!,)), marks_far), :stroll!, (:by_handed,))
    @test out.by_handed == 6.0
    # In the routine of a layer, which is handed what the routine that it replaces is handed, and hands it on to \`next\`.
    # As at the point, the layer&#39;s own \`mine\` has the record of \`up\`.
    judged = R._KernelPieces((walks_judged,); open=(:judge,))
    out = run_one(merge(judged, marks_in_the_routine; replace=(:judge,)), :walk!, (:ok, :by_handed))
    @test out.ok
    @test out.by_handed == 4.0
end

# What a caller of the five builders can copy. A header of theirs names no record: \`point\` stands for
# values that the method computes, and the \`inverse_mass\` of a low-rank metric stands for one quantity,
# the three parts of the metric in one value (\`_metric_groups\`). A point passes a record, the phase point.
@kernel copies_metric(inverse_mass) = begin
    metric_copy = copy(inverse_mass)
    observe_initial!() = begin
        asked = 1
    end
end
@kernel copies_point() = begin
    observe_leaf!(; z) = begin
        held = copy(z)
        seen = held.logdensity
    end
end

@testset &quot;an observer&#39;s copy of the phase point has fields of its own, and its copy of a low-rank metric is refused&quot; begin
    @test_throws &quot;cannot infer sampler layout for metric_copy: the build knows no shape for the result of &quot; *
        &quot;\`metric_copy = copy(inverse_mass)\`&quot; nuts_segment_method(; value_and_gradient=TARGET, metric=:lowrank,
        observers=(copies_metric,))
    method = reactive_nuts_method(; value_and_gradient=ext_target(), observers=(copies_point,))
    @test issubset((:held_position, :held_momentum, :held_logdensity, :held_gradient, :held_velocity, :held_energy),
        keys(method.graph.index))
    # An entry can be asked by name for a field of the copy which the observer does not read.
    # The observer writes at a leaf alone, so the entry is the one for these outputs (\`nuts_inputs(method; outputs)\`): the entry
    # for the method&#39;s own outputs holds no value of \`seen\`, and would be refused for that and not for the copy.
    outputs = (nuts_outputs(method)..., :seen, :held_position)
    @test issubset(outputs, resolve_method(method; valid=nuts_inputs(method; outputs), outputs).outputs)
end

# ---- What an extension reads: its arguments, its own fields, its header -----

# Reads a field of the method by its name.
@kernel peeks() = begin
    observe_leaf!() = begin
        deepest = num_doublings
    end
end
# Reads an input of the method that its header does not name.
@kernel forgets_header() = begin
    observe_initial!() = begin
        room = max_depth + 1
    end
end
# Names in its header a field that the method offers for reading.
@kernel takes_offered(num_doublings) = begin
    observe_leaf!() = begin
        deepest = num_doublings
    end
end
# Names in its header a field of the method that is not offered.
@kernel takes_a_field(n_states) = begin
    observe_leaf!() = begin
        deepest = n_states
    end
end
# Each names in its header a name of the method, which the builder&#39;s caller
# cannot hand it as an input of the extension&#39;s own.
for name in (:rho, :weight, :energy_error, :leaf, :index, :n_states, :depth)
    @eval @kernel $(Symbol(:handed_, name))($name) = begin
        observe_leaf!() = begin
            seen = $name
        end
    end
end
# Reads a field of the method through the receiver, in both spellings.
@kernel reads_self() = begin
    observe_leaf!() = begin
        seen = self.n_states
    end
end
@kernel reads_dunder_self() = begin
    observe_leaf!() = begin
        seen = __self__.n_states
    end
end
# Hands the receiver to a free routine, which reads the field.
@kernel grab!(state) = begin
    return state.n_states
end
@kernel hands_self() = begin
    observe_leaf!() = begin
        seen = grab!(self)
    end
end
# Holds a state whose text reads a field of the method.
@kernel inner_reader() = begin
    note!() = begin
        got = n_states
    end
end
@kernel holds_reader() = begin
    noted = inner_reader()
    observe_leaf!() = begin
        note!(noted)
    end
end
# Names a group of the method in its header: the phase point being built.
@kernel grabs(point) = begin
    observe_leaf!() = begin
        last = point.momentum
    end
end
# And the warm-up&#39;s left end, and its halo.
@kernel grabs_left(left) = begin
    observe_leaf!() = begin
        last = left.momentum
    end
end
@kernel grabs_ring(ring) = begin
    observe_leaf!() = begin
        last = ring.position
    end
end
# A field of the chain&#39;s state by its name.
@kernel reads_phase(phase) = begin
    observe_leaf!() = begin
        last = phase
    end
end
# A setting that the caller gave the chain&#39;s prototype, by its name.
@kernel reads_setting(n_draws) = begin
    observe_initial!() = begin
        asked = n_draws
    end
end
# A key of the fixed-metric chain, which the builder of its prototype does not take.
@kernel reads_sampling_key(sampling_key) = begin
    observe_initial!() = begin
        seed = sampling_key
    end
end
# An input of its own that its text does not read.
@kernel takes_and_leaves(spare) = begin
    observe_initial!() = begin
        seen = 0
    end
end
# What the chain moves, though the builder of the prototype takes a start for it.
@kernel reads_position(position) = begin
    observe_leaf!() = begin
        first_coordinate = position[1]
    end
end
# Written for the single transition: its step size and its depth limit.
@kernel step_watch(step_size, max_depth) = begin
    observe_leaf!() = begin
        reach = step_size * max_depth
    end
end
# How many doublings the depth limit leaves while a state is added.
@kernel depth_left(num_doublings, max_depth) = begin
    observe_initial!() = begin
        doublings_left = max_depth
    end
    observe_leaf!() = begin
        doublings_left = max_depth - num_doublings
    end
end
# What the leaf step keeps between its calls.
@kernel reads_flag(in_transition) = begin
    observe_leaf!() = begin
        last = in_transition
    end
end
# An input with the name of a key of the fixed-metric chain, which the warm-up does not have.
@kernel offsets_index(sampling_key) = begin
    observe_leaf!(; index) = begin
        offset_index = index + sampling_key
    end
end
# What the warm-up offers, and an input of its own.
@kernel paced_count(epoch_transitions, restarts, limit) = begin
    observe_initial!() = begin
        large = 0
    end
    observe_leaf!(; energy_error) = begin
        if (abs(energy_error) &gt; limit) &amp; (epoch_transitions + restarts &gt;= 0)
            large += 1
        end
        paced_epoch = epoch_transitions
        paced_restarts = restarts
    end
end
# In the routine it replaces, a layer writes a field of the method through the
# receiver, and one of its arguments.
@kernel writes_self() = begin
    nuts.turns(u, v, rho) = begin
        self.n_states = 0
        return next(u, v, rho)
    end
end
@kernel overwrites_argument() = begin
    nuts.turns(u, v, rho) = begin
        copy!(u, rho)
        return next(u, v, rho)
    end
end
# The same by an assignment to the name of the argument: one that hands the value to \`next\`, and one that loses it.
@kernel assigns_argument() = begin
    nuts.turns(u, v, rho) = begin
        rho = 2 .* rho
        return next(u, v, rho)
    end
end
@kernel loses_argument() = begin
    nuts.turns(u, v, rho) = begin
        rho = 2 .* rho
        return next(u, v, u)
    end
end
# Loses the value of an argument that its own signature adds, which is no value of the method.
@kernel loses_added_argument() = begin
    nuts.turns(u, v, rho, factor=1.0) = begin
        factor = 2.0
        return next(u, v, rho)
    end
end
# Counts the calls of the test it replaces, in a field of its own. The method tests a turn of two single
# states once and, under \`only_saves_work\`, three times for longer runs (\`join\`, src/nuts.jl). A target that
# does not test the guard makes the three calls always and would count more.
@kernel counts_its_tests() = begin
    observe_initial!() = begin
        tests = 0
    end
    nuts.turns(u, v, rho) = begin
        tests += 1
        return next(u, v, rho)
    end
end
# The same count in BlackJAX&#39;s test of a turn, which the method calls under no guard.
@kernel counts_blackjax_tests() = begin
    observe_initial!() = begin
        tests = 0
    end
    blackjax_nuts.turns(p, rho) = begin
        tests += 1
        return next(p, rho)
    end
end
# Reads the method&#39;s phase point without taking it from the point.
@kernel reads_phase_point() = begin
    observe_leaf!() = begin
        last_energy = z.energy
    end
end
# Reads a field that another observer holds.
@kernel reads_neighbour() = begin
    observe_leaf!() = begin
        twice = 2 * visited
    end
end
# Reads a name that nothing has: a misspelt \`energy_error\`.
@kernel misspells() = begin
    observe_leaf!() = begin
        doubled = 2 * energy_eror
    end
end
# A layer reads a field of the method in the routine it replaces.
@kernel counts_states() = begin
    nuts.turns(u, v, rho) = next(u, v, rho) &amp; (n_states &gt; 8)
end
# A layer assigns a field of the method by its name.
@kernel resets_count() = begin
    observe_leaf!() = begin
        n_states = 0
    end
    nuts.turns(u, v, rho) = next(u, v, rho)
end
# A layer writes through what a point passes.
@kernel layer_moves_point() = begin
    observe_leaf!(; z) = begin
        z.momentum = z.momentum .* 2
    end
    nuts.turns(u, v, rho) = next(u, v, rho)
end

# Splices a name of the method into its text: a quantity by its name, which no
# lookup of a name sees.
@kernel splices_name() = begin
    observe_leaf!() = begin
        seen = $(:n_states)
    end
end
@kernel splices_in_a_call() = begin
    observe_leaf!() = begin
        seen = 2 * $(:n_states)
    end
end
# Reads through the phase point what a point does not pass: the metric and the
# control that the phase point was made with.
@kernel reads_metric() = begin
    observe_leaf!(; z) = begin
        scale = z.inverse_mass
    end
end
@kernel reads_control() = begin
    observe_leaf!(; z) = begin
        given = z.control
    end
end
# Keeps all that the phase point holds at a point.
@kernel reads_six() = begin
    observe_leaf!(; z) = begin
        at_position = z.position
        at_momentum = z.momentum
        at_logdensity = z.logdensity
        at_gradient = z.gradient
        at_velocity = z.velocity
        at_energy = z.energy
    end
end
# A value that a state held by the warm-up keeps and that no text names: the
# count of its step-size rule, which only an update of the rule assigns.
@kernel reads_rule_slot() = begin
    observe_leaf!() = begin
        seen = da_t
    end
end
@kernel takes_rule_slot() = begin
    observe_leaf!() = begin
        da_t = 0.0
    end
end
# Holds a state under a name that makes its slot a field of the warm-up&#39;s
# prototype, \`segment_evaluations\`.
@kernel takes_evaluations(evaluations) = begin
    bump!() = begin
        got = evaluations
    end
end
@kernel holds_segment() = begin
    segment = takes_evaluations()
    observe_leaf!() = begin
        bump!(segment)
    end
end
# The count of the warm-up&#39;s step-size rule once more, one level down: in the
# text of a state that an observer holds.
@kernel inner_rule_reader() = begin
    peek!() = begin
        seen = da_t
    end
end
@kernel holds_rule_reader() = begin
    noted = inner_rule_reader()
    observe_leaf!() = begin
        peek!(noted)
    end
end
# Holds a state under a name that makes the value which that state assigns an
# input of the method, one that the observer&#39;s own header names: the metric.
@kernel sink() = begin
    spoil!() = begin
        mass = 0.0
    end
end
@kernel spoils(inverse_mass) = begin
    inverse = sink()
    observe_initial!() = begin
        spoil!(inverse)
    end
end
# The same with the metric as an input of the held state. A header may carry
# that, and the state reads it; an update that assigns it writes the header&#39;s name.
@kernel sink_told(mass) = begin
    spoil!() = begin
        mass = 0.0
    end
end
@kernel spoils_told(inverse_mass) = begin
    inverse = sink_told()
    observe_initial!() = begin
        spoil!(inverse)
    end
end
# Takes a record apart by its fields&#39; names, and two other spellings of it.
@kernel splits_named() = begin
    observe_leaf!(; z, energy_error) = begin
        pair = (; a=energy_error, b=z.energy)
        (; a, b) = pair
        total = a + b
    end
end
@kernel splits_by_field() = begin
    observe_leaf!(; z, energy_error) = begin
        pair = (; a=energy_error, b=z.energy)
        a = pair.a
        b = pair.b
        total = a + b
    end
end
@kernel splits_tuple() = begin
    observe_leaf!(; z, energy_error) = begin
        a, b = (energy_error, z.energy)
        total = a + b
    end
end
# The same in an update of a state that an observer holds. The observer has an \`a\` of its own beside the held state&#39;s.
@kernel adds_parts(parts_sum) = begin
    add!(pair) = begin
        (; a, b) = pair
        parts_sum = parts_sum + a + b
    end
end
@kernel holds_adder() = begin
    adder = adds_parts(summed)
    observe_initial!(; z) = begin
        a = z.energy
        summed = zero(z.energy)
    end
    observe_leaf!(; z, energy_error) = begin
        pair = (; a=energy_error, b=z.energy)
        add!(adder, pair)
    end
end
# And in a layer, beside the same sum by the fields.
@kernel splits_in_layer() = begin
    observe_initial!(; z) = begin
        by_name = zero(z.energy)
        by_field = zero(z.energy)
    end
    blackjax_nuts.turns(p, rho) = begin
        pair = (; own=dot(p, p), with_sum=dot(p, rho))
        (; own, with_sum) = pair
        by_name = by_name + own + 2 * with_sum
        by_field = by_field + pair.own + 2 * pair.with_sum
        return next(p, rho)
    end
end
# Takes two values of the phase point by their names. The method has these names.
@kernel splits_point() = begin
    observe_leaf!(; z) = begin
        (; energy, logdensity) = z
        total = energy + logdensity
    end
end
@kernel splits_point_by_field() = begin
    observe_leaf!(; z) = begin
        own_energy = z.energy
        own_logdensity = z.logdensity
        total = own_energy + own_logdensity
    end
end
# An input of its own with the name that the portable entry gives the dimension.
@kernel sized(dimension) = begin
    observe_initial!() = begin
        room = 2 * dimension
    end
end
# An observer that branches on a name of \`constants\` through the receiver.
@kernel branches_on_self() = begin
    observe_leaf!() = begin
        if self.record
            branched = 1
        else
            branched = 2
        end
    end
end
@testset &quot;an extension reads only what it takes, each refusal with its message&quot; begin
    build(; kwargs...) = reactive_nuts_method(; value_and_gradient=ext_target(), kwargs...)
    message(f) = try
        f()
        &quot;&quot;
    catch err
        sprint(showerror, err)
    end
    text = message(() -&gt; build(observers=(peeks,)))
    @test occursin(&quot;the observer \`peeks\` names \`num_doublings\`, which it does not take: \`num_doublings\` is a field that &quot; *
        &quot;the method offers for reading: name it in the header, as in \`@kernel peeks(num_doublings)&quot;, text)
    @test occursin(&quot;its own fields (:deepest,) and the inputs in its header ()&quot;, text)
    # Named in the header, the offered field is read.
    offered = build(observers=(takes_offered,))
    state = reactive_nuts_state(offered; EXT_ARGS...)
    run!(state, offered)
    # At the last leaf the count is one behind what the transition ends with.
    @test read!(state, :deepest) == read!(state, :num_doublings) - 1 &gt;= 0

    text = message(() -&gt; build(observers=(forgets_header,)))
    @test occursin(&quot;\`max_depth\` is an input of the method: name it in the header, as in \`@kernel forgets_header(max_depth)&quot;, text)

    text = message(() -&gt; build(observers=(takes_a_field,)))
    @test occursin(&quot;the observer \`takes_a_field\` takes \`n_states\` in its header, which is no input of this method: it belongs to \`nuts\`&quot;, text)
    # The inputs of the method are listed, read from the method, and the fields it offers.
    @test occursin(&quot;:max_depth&quot;, text) &amp;&amp; occursin(&quot;:step_size&quot;, text)
    @test occursin(&quot;fields that the method offers for reading, which are (:num_doublings,)&quot;, text)
    # The builder&#39;s caller cannot hand a header such a name either. An example
    # in \`inputs\` is of an input that the extension adds, under a name that the
    # method does not have: with one, each of these six built, and read the
    # caller&#39;s example where the name said a value of the method.
    examples = (; weight=0.5, energy_error=0.5, leaf=1, index=1, n_states=0, depth=0)
    for (name, example) in pairs(examples)
        handed = getfield(@__MODULE__, Symbol(:handed_, name))
        text = message(() -&gt; build(observers=(handed,), inputs=NamedTuple{(name,)}((example,))))
        @test occursin(&quot;\`inputs\` gives an example of \`$name\`, which &quot;, text)
        @test occursin(&quot;An input that an extension adds has a name that the method does not have&quot;, text)
    end
    @test occursin(&quot;\`n_states\`, which belongs to \`nuts\` of this method&quot;,
        message(() -&gt; build(observers=(handed_n_states,), inputs=(; n_states=0))))
    # A name that only a method without \`!\` assigns, as \`join\` of \`nuts\` assigns \`rho\`, is that method&#39;s own
    # and no value of the method that is built. So an extension may have an input of that name. This one is a
    # number, where \`join\`&#39;s \`rho\` is a vector: neither takes the shape of the other.
    @test any(q -&gt; q.name === :rho, build(observers=(handed_rho,), inputs=(; rho=0.5)).graph.quantities)
    @test occursin(&quot;\`index\`, which is a keyword under which the point \`observe_leaf!\` passes a value of the method&quot;,
        message(() -&gt; build(observers=(handed_index,), inputs=(; index=1))))
    # Nor an input that the method has already, or a result that it computes.
    @test occursin(&quot;\`inputs\` gives an example of \`step_size\`, which is an input of this method already&quot;,
        message(() -&gt; build(observers=(step_watch,), inputs=(; step_size=0.5))))
    @test occursin(&quot;\`inputs\` gives an example of \`logdensity\`, which is a value that this method computes&quot;,
        message(() -&gt; build(inputs=(; logdensity=0.0))))

    # The receiver gives no more than a name does.
    for (observer, said) in ((reads_self, &quot;reads_self&quot;), (reads_dunder_self, &quot;reads_dunder_self&quot;), (hands_self, &quot;hands_self&quot;))
        text = message(() -&gt; build(observers=(observer,)))
        @test occursin(&quot;the observer \`$said\` names \`n_states\`, which it does not take: \`n_states\` belongs to \`nuts\`&quot;, text)
    end
    text = message(() -&gt; build(layers=(writes_self,)))
    @test occursin(&quot;the layer \`writes_self\` names \`n_states\`, which it does not take&quot;, text)
    # Nor where the build decides a branch by it: a name of \`constants\` is asked of the reader there too.
    text = message(() -&gt; build(observers=(branches_on_self,)))
    @test occursin(&quot;the observer \`branches_on_self\` names \`record\`, which it does not take&quot;, text)

    # Nor does a state that the extension holds.
    text = message(() -&gt; build(observers=(holds_reader,)))
    @test occursin(&quot;the state \`inner_reader\`, which an extension holds, names \`n_states\`, which it does not take&quot;, text)

    # A scratch value of the method has a name that begins with \`#\`, and it is
    # a name like any other. The name is read off the text of a method with an
    # observer of the same form.
    scratch = Symbol(match(r&quot;#[\\w!]+&quot;, method_text(offered)).match)
    reads_scratch = @eval @kernel $(gensym(:reads_scratch))(num_doublings) = begin
        observe_leaf!() = begin
            deepest = $scratch
        end
    end
    text = message(() -&gt; build(observers=(reads_scratch,)))
    @test occursin(&quot;names \`$scratch\`, which it does not take: a name that begins with \`#\` is a scratch value of the method&quot;, text)
    @test occursin(&quot;is not open to an extension&quot;, text)

    # A routine that replaces another writes what that one writes, and its own.
    for (layer, name) in ((overwrites_argument, &quot;overwrites_argument&quot;), (assigns_argument, &quot;assigns_argument&quot;),
            (loses_argument, &quot;loses_argument&quot;))
        text = message(() -&gt; build(layers=(layer,)))
        @test occursin(&quot;the layer \`$name\` writes \`&quot;, text)
        @test occursin(&quot;in \`turns\`, which is not its own and which the routine it replaces does not write&quot;, text)
        @test occursin(&quot;Hand a changed value to \`next\` as an expression in its call, as in \`next(u, v, 2 .* rho)\`&quot;, text)
    end
    # An argument that the method does not give is no value of the method. An assignment to its name is lost where
    # nothing reads it after that. The words name what a routine in place of another can do, and both ways are built above.
    text = message(() -&gt; build(layers=(loses_added_argument,)))
    @test startswith(text, &quot;ArgumentError: \`turns\` assigns \`factor\`, the name of one of its arguments, in \`factor = 2.0\`, and &quot; *
        &quot;nothing else in it reads \`factor\` after that&quot;)
    @test endswith(text, &quot;The method takes the result of a routine that stands in place of another, and no argument back. Read &quot; *
        &quot;\`factor\` after that line, in the call of \`next\` or in what the routine returns, or leave the assignment out.&quot;)

    # Where the method calls the routine under \`only_saves_work\`, it writes no field of its own either: the
    # count would differ between the targets that test the guard and those that do not, and a method whose
    # result differs between targets is not built. The refusal names the field and says where a count belongs.
    text = message(() -&gt; build(layers=(counts_its_tests,)))
    @test occursin(&quot;the layer \`counts_its_tests\` assigns its field \`tests\` in a routine that it replaces (\`nuts.turns\`), &quot; *
        &quot;in statements that this method runs under \`only_saves_work\`&quot;, text)
    @test occursin(&quot;Keep a count at a point, which stands under no guard (the points of this method are &quot; *
        &quot;(:observe_initial!, :observe_leaf!))&quot;, text)
    @test occursin(&quot;also in the call of \`next\`, as in \`next(u, v, 2 .* rho)\`&quot;, text)
    # BlackJAX&#39;s rule calls its test of a turn under no guard: the same count is built there, and counts.
    counted = reactive_nuts_method(; value_and_gradient=ext_target(), rule=:blackjax, layers=(counts_blackjax_tests,))
    counting = reactive_nuts_state(counted; EXT_ARGS...)
    run!(counting, counted)
    @test read!(counting, :tests) &gt; 0

    # An input of the extension&#39;s own needs an example.
    text = message(() -&gt; build(observers=(error_count,)))
    @test occursin(&quot;the observer \`error_count\` takes \`limit\` in its header, which is no input of this method.&quot;, text)
    @test occursin(&quot;inputs=(; limit=...)&quot;, text)

    text = message(() -&gt; build(observers=(reads_phase_point,)))
    @test occursin(&quot;the observer \`reads_phase_point\` names \`z\`, which it does not take&quot;, text)

    text = message(() -&gt; build(observers=(leaf_count, reads_neighbour)))
    @test occursin(&quot;the observer \`reads_neighbour\` names \`visited\`, which it does not take: \`visited\` belongs to \`leaf_count\`&quot;, text)

    text = message(() -&gt; build(layers=(counts_states,)))
    @test occursin(&quot;the layer \`counts_states\` names \`n_states\`, which it does not take: \`n_states\` belongs to \`nuts\`&quot;, text)

    # A name that nothing has is a quantity by its use as a value, as a value
    # that the method came to have is. The refusal names both.
    text = message(() -&gt; build(observers=(misspells,)))
    @test occursin(&quot;the observer \`misspells\` names \`energy_eror\`, which it does not take: \`energy_eror\` is a value of the &quot; *
        &quot;method, or a name that nothing gives a value, as a misspelt name is&quot;, text)

    text = message(() -&gt; build(layers=(resets_count,)))
    @test occursin(&quot;the layer \`resets_count\` assigns \`n_states\`, which belongs to \`nuts\`&quot;, text)

    text = message(() -&gt; build(layers=(layer_moves_point,)))
    @test occursin(&quot;at the point \`observe_leaf!\` the layer \`layer_moves_point\` writes \`momentum\`, which is not its own&quot;, text)

    # A spliced name is refused: it would name a quantity past every lookup.
    for (observer, said) in ((splices_name, &quot;splices_name&quot;), (splices_in_a_call, &quot;splices_in_a_call&quot;))
        text = message(() -&gt; build(observers=(observer,)))
        @test occursin(&quot;the observer \`$said\` splices the name \`n_states\` into its text, as \`\\$(:n_states)\`&quot;, text)
        @test occursin(&quot;Write the name itself, \`n_states\`&quot;, text)
    end
    # The name is found in a record of names too, at any depth, as the lowering&#39;s own names for a record are.
    # Where an update assigns a value, a spliced name is refused when the text is read, whoever the text is
    # for: the macro throws, so the text is expanded here. The words say what to write.
    assigns_spliced = Meta.parse(&quot;&quot;&quot;
        @kernel assigns_spliced() = begin
            observe_leaf!() = begin
                \\$(:n_states) = 0
            end
        end&quot;&quot;&quot;)
    @test_throws &quot;\`\\$(:n_states)\` is spliced into the text where a name of the text stands, as on the left side &quot; *
        &quot;of an assignment in an update&quot; macroexpand(@__MODULE__, assigns_spliced)
    @test_throws &quot;Write the name itself, \`n_states\`&quot; macroexpand(@__MODULE__, assigns_spliced)
    @test R._spliced_name(((:n_states,),)) === :n_states
    @test R._spliced_name((; first=(1, (; second=:n_states)))) === :n_states
    @test R._spliced_name((1, 2.0)) === nothing
    # At a point the phase point holds its own six values, and not the metric
    # or the control that it was made with.
    text = message(() -&gt; build(observers=(reads_metric,)))
    @test occursin(&quot;the observer \`reads_metric\` reads \`inverse_mass\` of a value it was passed, which holds &quot; *
        &quot;(:position, :momentum, :logdensity, :gradient, :velocity, :energy) and no \`inverse_mass\`&quot;, text)
    @test occursin(&quot;the observer \`reads_control\` reads \`control\` of a value it was passed&quot;,
        message(() -&gt; build(observers=(reads_control,))))
    six = build(observers=(reads_six,), record_leaves=true)
    # Under a unit metric the velocity is the momentum, and the two fields could change places unseen.
    metric = [0.5, 2.0]
    state = reactive_nuts_state(six; EXT_ARGS..., inverse_mass=metric)
    run!(state, six)
    # They are those of the last leaf, for a standard Gaussian and this metric.
    last_row = read!(state, :n_states) + 1
    q, p = read!(state, :at_position), read!(state, :at_momentum)
    @test q == read!(state, :leaf_positions)[last_row, :]
    @test read!(state, :at_logdensity) ≈ -dot(q, q) / 2
    @test read!(state, :at_gradient) == -q
    @test read!(state, :at_velocity) == metric .* p != p
    @test read!(state, :at_energy) ≈ dot(p, metric .* p) / 2 + dot(q, q) / 2
    @test read!(state, :at_energy) ≈ read!(state, :energy0) - read!(state, :energy_errors)[last_row]
    # Nor does a state that an observer holds reach the metric: the value that the
    # state assigns would have the name of an input in the observer&#39;s own header.
    @test occursin(&quot;the observer \`spoils\` would hold a value of \`inverse\` as \`inverse_mass\`, which is an input of the &quot; *
        &quot;method; give the state it holds another name than \`inverse\`&quot;, message(() -&gt; build(observers=(spoils,))))
    # A name in a header is an input, which nobody assigns: a header may carry
    # an input of a state that the observer holds, and no update of that state assigns it.
    text = message(() -&gt; build(observers=(spoils_told,)))
    @test occursin(&quot;at the point \`observe_initial!\` the observer \`spoils_told\` writes \`inverse_mass\`, which is not its own&quot;, text)
    @test occursin(&quot;\`inverse_mass\` is an input in its header: an extension reads that and never assigns it&quot;, text)

    # \`result\` and \`value\` are free, also as the name of a field, though the method&#39;s own text gives them to a
    # routine&#39;s value.
    named = build(observers=(takes_result, takes_value), inputs=(; result=1, value=[0.5, 0.25]))
    state = reactive_nuts_state(named; EXT_ARGS..., inputs=(; result=3, value=[1.5, 0.25]))
    run!(state, named)
    @test (read!(state, :kept), read!(state, :shares)) === (6, 1.75)
    counted = build(observers=(keeps_value,))
    state = reactive_nuts_state(counted; EXT_ARGS...)
    run!(state, counted)
    @test read!(state, :value) == read!(state, :n_states) &gt; 0
    # A record is taken apart by the names of its fields, field by field, and a tuple by the places.
    for observer in (splits_named, splits_by_field, splits_tuple)
        apart = build(observers=(observer,), record_leaves=true)
        state = reactive_nuts_state(apart; EXT_ARGS...)
        run!(state, apart)
        # Each part is the one that its name was given: the energy error of the last leaf, which the tape has
        # too, and the leaf&#39;s energy, which is the energy at the start less that error. The two differ, so
        # parts that changed places fail here, where their sum would pass.
        error_there = read!(state, :energy_errors)[read!(state, :n_states) + 1]
        @test read!(state, :a) == error_there != read!(state, :b)
        @test read!(state, :b) ≈ read!(state, :energy0) - error_there
        @test read!(state, :total) == read!(state, :a) + read!(state, :b)
    end
    # In a state that the observer holds, the names are that state&#39;s, and the observer&#39;s \`a\` stays what it was.
    held = build(observers=(holds_adder,))
    state = reactive_nuts_state(held; EXT_ARGS...)
    run!(state, held)
    @test read!(state, :a) ≈ read!(state, :energy0)
    @test read!(state, :summed) ≈ read!(state, :n_states) * read!(state, :energy0)
    # In a layer.
    layered = build(rule=:blackjax, layers=(splits_in_layer,))
    state = reactive_nuts_state(layered; EXT_ARGS...)
    run!(state, layered)
    @test read!(state, :by_name) == read!(state, :by_field) != 0
    # A name that the method has is refused as in any other assignment, and the words say what to write for a field of
    # a record that has such a name.
    text = message(() -&gt; build(observers=(splits_point,)))
    @test occursin(&quot;the observer \`splits_point\` assigns \`energy\`, which is a quantity of the method; an extension may &quot; *
        &quot;assign only its own fields, so give this one another name. Where \`(; energy) = record\` takes it out of a &quot; *
        &quot;record, write \`own_energy = record.energy\`&quot;, text)
    renamed = build(observers=(splits_point_by_field,))
    state = reactive_nuts_state(renamed; EXT_ARGS...)
    run!(state, renamed)
    @test isfinite(read!(state, :total))
    @test read!(state, :total) == read!(state, :own_energy) + read!(state, :own_logdensity)

    # The refusals that state a rule say what to write instead.
    @test occursin(&quot;is not open to an extension: it reaches one where the method&#39;s author passes it at a point or &quot; *
        &quot;offers it for reading&quot;, message(() -&gt; build(observers=(reads_self,))))
    @test occursin(&quot;Hand a changed value to \`next\` as an expression in its call, as in \`next(u, v, 2 .* rho)\`&quot;,
        message(() -&gt; build(layers=(overwrites_argument,))))

end

# ---- The texts of a method, chosen by dispatch -----------------------------

# A rule of another package: its own type and one method.
struct PatientRule &lt;: R.NUTSRule end
R.nuts_pieces(::PatientRule, metric::Val) = merge(R.nuts_pieces(R.DynamicHMCRule(), metric), patient_turns; replace=(:turns,))
# A rule that brings an observer of its own: DynamicHMC&#39;s texts, and a count of the states visited.
struct CountedRule &lt;: R.NUTSRule end
R.nuts_pieces(::CountedRule, metric::Val) = merge(R.nuts_pieces(R.DynamicHMCRule(), metric), leaf_count)
# A rule that counts under a dense metric alone.
struct DenseCountedRule &lt;: R.NUTSRule end
R.nuts_pieces(::DenseCountedRule, metric::Val) = R.nuts_pieces(R.DynamicHMCRule(), metric)
R.nuts_pieces(::DenseCountedRule, metric::Val{:dense}) = merge(R.nuts_pieces(R.DynamicHMCRule(), metric), leaf_count)
# The same on Stan&#39;s texts, which are DynamicHMC&#39;s with another test of a turn.
struct StanCountedRule &lt;: R.NUTSRule end
R.nuts_pieces(::StanCountedRule, metric::Val) = merge(R.nuts_pieces(R.StanRule(), metric), leaf_count)
# The same on the pieces of the Symbol \`:stan\`, which say that they are of Stan&#39;s rule.
struct StanSymbolRule &lt;: R.NUTSRule end
R.nuts_pieces(::StanSymbolRule, metric::Val) = merge(R.nuts_pieces(:stan, metric), leaf_count)
# The same on BlackJAX&#39;s texts. A rule type of another package takes DynamicHMC&#39;s kernels, so these pieces are refused.
struct BlackJAXCountedRule &lt;: R.NUTSRule end
R.nuts_pieces(::BlackJAXCountedRule, metric::Val) = merge(R.nuts_pieces(R.BlackJAXRule(), metric), leaf_count)

@testset &quot;a describing type chooses the texts, beside the Symbols&quot; begin
    target = ext_target()
    program(method) = program_text(resolve_method(method; valid=nuts_inputs(method), outputs=nuts_outputs(method)))
    build(; kwargs...) = reactive_nuts_method(; value_and_gradient=target, kwargs...)
    # The types of the built-in rules give the programs of their Symbols.
    @test program(build(rule=R.DynamicHMCRule())) == program(build(rule=:dynamichmc))
    @test program(build(rule=R.BlackJAXRule())) == program(build(rule=:blackjax))
    # Stan&#39;s rule as a layer on DynamicHMC&#39;s texts gives the program that the
    # constant inside \`turns\` gives for \`rule=:stan\`.
    layered, constant = build(rule=R.StanRule()), build(rule=:stan)
    @test method_text(layered) == method_text(constant)
    @test program(layered) == program(constant)
    @test program(layered) != program(build())
    @test method_text(layered) == method_text(build(layers=(R.stan_turns,)))
    # Another package&#39;s rule is the method its layer gives by the keyword.
    @test method_text(build(rule=PatientRule())) == method_text(build(layers=(patient_turns,)))
    # A rule that brings an observer is the method that the keyword gives, and what its caller adds comes behind.
    @test method_text(build(rule=CountedRule())) == method_text(build(observers=(leaf_count,)))
    @test method_text(build(rule=CountedRule(), observers=(energy_watch,))) ==
        method_text(build(observers=(leaf_count, energy_watch)))
    # The method for one metric gives the pieces under that metric, and the other method under the other.
    @test method_text(build(rule=DenseCountedRule())) == method_text(build())
    @test method_text(build(rule=DenseCountedRule(), metric=:dense)) ==
        method_text(build(metric=:dense, observers=(leaf_count,))) != method_text(build(metric=:dense))
    # A rule type of another package takes DynamicHMC&#39;s kernels. On Stan&#39;s texts it is the method that the
    # keyword gives beside \`StanRule()\`.
    @test method_text(build(rule=StanCountedRule())) == method_text(build(rule=R.StanRule(), observers=(leaf_count,)))
    # On BlackJAX&#39;s texts it is refused, in words that name what its author has: the two rules to build on.
    text = try
        build(rule=BlackJAXCountedRule())
        &quot;built&quot;
    catch err
        sprint(showerror, err)
    end
    @test occursin(&quot;the pieces hold the text \`blackjax_nuts\`, which is the text of another rule than this method&#39;s&quot;, text)
    @test occursin(&quot;BlackJAXCountedRule()&quot;, text)
    @test occursin(&quot;so the two are of one rule. A rule type of another package takes DynamicHMC&#39;s kernels in this &quot; *
        &quot;version: build its pieces with \`nuts_pieces\` on \`DynamicHMCRule()\` or \`StanRule()\`&quot;, text)
    @test !occursin(&quot;nuts_family&quot;, text)
    # A method of BlackJAX&#39;s rule takes the observer by the keyword, under the Symbol and under the type.
    blackjax = method_text(build(rule=:blackjax, observers=(leaf_count,)))
    @test occursin(&quot;visited&quot;, blackjax) &amp;&amp; blackjax != method_text(build(rule=:blackjax))
    @test method_text(build(rule=R.BlackJAXRule(), observers=(leaf_count,))) == blackjax
    # A layer goes on top of a rule that is itself a layer.
    @test method_text(build(rule=R.StanRule(), layers=(patient_turns,))) ==
        method_text(build(layers=(R.stan_turns, patient_turns)))

    # A start where every dot product is exactly zero tells the rules apart:
    # DynamicHMC&#39;s goes on to the depth limit, Stan&#39;s turns at once.
    still(method, momentum=0.0) = begin
        state = reactive_nuts_state(method; key=([momentum], [false, true], zeros(3), zeros(2)), position=[0.0],
            control=(), step_size=0.25, inverse_mass=[1.0], max_depth=2)
        run!(state, method)
        map(name -&gt; read!(state, name), (:n_states, :depth, :turning))
    end
    injected(; kwargs...) = build(; randomness=nuts_randomness(:injected), kwargs...)
    @test still(injected()) == (3, 2, false)
    stan = still(injected(rule=:stan))
    @test stan != still(injected())
    @test still(injected(rule=R.StanRule())) == stan
    # The same rule written with \`next\`: DynamicHMC&#39;s test, or an exact zero.
    @test still(injected(layers=(zero_is_a_turn,))) == stan
    # Under a layer the text is the method&#39;s again: the routine that \`next\` reaches reads the method&#39;s own
    # names, here the constant of Stan&#39;s rule. The layer hands it a sum of zero, which is a turn for Stan.
    # With a momentum of 1 no dot product is zero: one step back and two forward cover less than a quarter turn,
    # and every momentum on the way is positive. Stan&#39;s own rule goes on to the depth limit there, so it is the
    # layer that turns.
    @test still(injected(rule=:stan), 1.0) == (3, 2, false)
    @test still(injected(rule=:stan, layers=(turns_on_nothing,)), 1.0) == stan
    @test_throws &quot;unknown stopping rule walnuts&quot; build(rule=:walnuts)

    # The pieces say which rule they are of, and a method takes its test of a turn from them. So the pieces
    # of \`:stan\` are Stan&#39;s method where no \`rule\` is given, as the pieces of \`StanRule()\` are, and under a
    # rule type of another package that builds on them.
    by_symbol, by_type = R.nuts_pieces(:stan, :diagonal), R.nuts_pieces(R.StanRule(), :diagonal)
    @test still(injected(pieces=by_symbol)) == stan
    @test still(injected(pieces=by_type)) == stan
    @test still(injected(rule=StanSymbolRule())) == stan
    @test method_text(build(pieces=by_symbol)) == method_text(build(rule=:stan))
    @test method_text(build(pieces=by_type)) == method_text(build(rule=R.StanRule()))
    @test method_text(build(rule=StanSymbolRule())) == method_text(build(rule=StanCountedRule()))
    # Beside the rule they are of, in either spelling, they are that method.
    @test method_text(build(rule=R.StanRule(), pieces=by_symbol)) == method_text(build(rule=:stan))
    @test method_text(build(rule=:stan, pieces=by_type)) == method_text(build(rule=:stan))
    # A rule of the package beside pieces of another rule says two things, and is refused in words that name both.
    said(; kwargs...) = try
        build(; kwargs...)
        &quot;built&quot;
    catch err
        sprint(showerror, err)
    end
    dynamic = R.nuts_pieces(R.DynamicHMCRule(), :diagonal)
    for rule in (:stan, R.StanRule())
        text = said(; rule, pieces=dynamic)
        @test occursin(&quot;the pieces are of the rule \`:dynamichmc\`, and the builder was given \`rule=$(repr(rule))\`&quot;, text)
        @test occursin(&quot;Pieces say which rule they are of, and a method takes its test of a turn from them: leave &quot; *
            &quot;\`rule\` out, or build the pieces with \`nuts_pieces\` on the rule that is meant&quot;, text)
    end
    for rule in (:dynamichmc, R.DynamicHMCRule())
        @test occursin(&quot;the pieces are of the rule \`:stan\`, and the builder was given \`rule=$(repr(rule))\`&quot;,
            said(; rule, pieces=by_symbol))
        @test occursin(&quot;the pieces are of the rule \`:stan\`&quot;, said(; rule, pieces=by_type))
    end
    # Beside the rule they are of, pieces are taken: the keyword then says nothing new.
    @test method_text(build(rule=:dynamichmc, pieces=dynamic)) == method_text(build())

    # The tree of the leaf step by a rule type of the package is the tree of its Symbol: the form by rule
    # takes what the builders beside it take.
    tree(; kwargs...) = nuts_advance_state(zeros(2), 3; kwargs...)
    @test isequal(tree(rule=R.DynamicHMCRule()), tree(rule=:dynamichmc))
    @test isequal(tree(rule=R.StanRule()), tree(rule=:stan))
    @test isequal(tree(rule=R.BlackJAXRule()), tree(rule=:blackjax))
    @test keys(tree(rule=R.BlackJAXRule())) != keys(tree())
    # The tree of a rule type of another package is its method&#39;s to lay out. The form by rule refuses the
    # type and names the form that takes every method, which gives the tree.
    words(f) = try
        f()
        &quot;taken&quot;
    catch err
        sprint(showerror, err)
    end
    text = words(() -&gt; tree(rule=CountedRule()))
    @test occursin(&quot;CountedRule()\`, a rule type of another package&quot;, text)
    @test occursin(&quot;write \`nuts_advance_state(method, position, max_depth)\` with the method that &quot; *
        &quot;\`nuts_advance_method\` builds for this rule&quot;, text)
    counted = nuts_advance_method(; value_and_gradient=target, rule=CountedRule())
    @test keys(nuts_advance_state(counted, zeros(2), 3)) == keys(tree())
    # A rule type is given as a value of it. The type alone is refused with a word about the parentheses,
    # by every builder that has a \`rule\` and by the tree.
    for make in (() -&gt; build(rule=R.StanRule), () -&gt; nuts_segment_method(; value_and_gradient=target, rule=R.StanRule),
            () -&gt; nuts_advance_method(; value_and_gradient=target, rule=R.StanRule), () -&gt; tree(rule=R.StanRule))
        text = words(make)
        @test occursin(&quot;unknown stopping rule&quot;, text)
        @test occursin(&quot;a rule type is given as a value of it&quot;, text) &amp;&amp; occursin(&quot;StanRule()\`&quot;, text)
    end
    # A name that is no rule keeps the words it had.
    @test !occursin(&quot;a rule type&quot;, words(() -&gt; build(rule=:walnuts)))

    # An extension is in a method once. The same state a second time is refused by identity, in words that
    # say it is there twice and where the first one came from: the pieces of the rule, the pieces that
    # the caller gave, or the keyword.
    text = words(() -&gt; build(rule=CountedRule(), observers=(leaf_count,)))
    @test occursin(&quot;the observer \`leaf_count\` is in this method twice: the pieces of \`rule=&quot;, text)
    @test occursin(&quot;CountedRule()\` hold it, and \`observers\` gives it again. Give it once&quot;, text)
    @test !occursin(&quot;another name&quot;, text)
    text = words(() -&gt; build(observers=(leaf_count, leaf_count)))
    @test occursin(&quot;the observer \`leaf_count\` is in this method twice: \`observers\` gives it, and \`observers\` gives &quot; *
        &quot;it again. Give it once&quot;, text)
    text = words(() -&gt; build(pieces=merge(dynamic, leaf_count), observers=(leaf_count,)))
    @test occursin(&quot;the observer \`leaf_count\` is in this method twice: the pieces given as \`pieces=\` hold it, and &quot; *
        &quot;\`observers\` gives it again. Give it once&quot;, text)
    @test occursin(&quot;the observer \`leaf_count\` is in these pieces already: \`merge\` adds an extension once&quot;,
        words(() -&gt; merge(merge(dynamic, leaf_count), leaf_count)))
    # Two observers are two states, whatever they do: the method that has both is built.
    @test occursin(&quot;visited&quot;, method_text(build(rule=CountedRule(), observers=(energy_watch,))))
end

# ---- The same under the verb of a pure kernel: merge -----------------------

@testset &quot;merge adds an extension, and replaces what it is told to&quot; begin
    build(; kwargs...) = reactive_nuts_method(; value_and_gradient=ext_target(), kwargs...)
    message(f) = try
        f()
        &quot;&quot;
    catch err
        sprint(showerror, err)
    end
    base = R.nuts_pieces(R.DynamicHMCRule(), :diagonal)
    layered = merge(base, patient_turns; replace=(:turns,))
    mine = merge(layered, leaf_count)
    # The keywords give the same method.
    @test method_text(build(pieces=mine)) == method_text(build(layers=(patient_turns,), observers=(leaf_count,)))
    # The base stays as it was.
    @test isempty(base.extensions) &amp;&amp; length(layered.extensions) == 1 &amp;&amp; length(mine.extensions) == 2
    @test method_text(build(pieces=base)) == method_text(build())

    text = message(() -&gt; merge(base, patient_turns))
    @test occursin(&quot;\`patient_turns\` replaces \`nuts.turns\`, and \`merge\` leaves the method as it was unless it is told&quot;, text)
    @test occursin(&quot;merge(pieces, patient_turns; replace=(:turns,))&quot;, text)
    text = message(() -&gt; merge(base, leaf_count; replace=(:turns,)))
    @test occursin(&quot;\`replace\` names \`turns\`, which \`leaf_count\` does not replace: its text replaces no routine&quot;, text)
    # What \`merge\` took is checked like what the keywords take.
    text = message(() -&gt; build(pieces=merge(layered, never_turns; replace=(:turns,))))
    @test occursin(&quot;the layers \`patient_turns\` and \`never_turns\` both replace \`nuts.turns\`&quot;, text)
end

# ---- Every builder of a NUTS method takes its texts from \`nuts_pieces\` -------

@testset &quot;the leaf step, the segment, the warm-up and the fixed-metric chain take extensions&quot; begin
    target = BlackBoxKernel(:eval; native=NativeBinding(ext_gaussian))
    q = EXT_ARGS.position
    depth, n = 5, 3
    variates = (reshape(collect(0.1:0.1:0.6), 2, n) .- 0.3, Bool[1 0 1; 0 1 1; 1 1 0; 0 0 1; 1 0 0],
        fill(0.4, (1 &lt;&lt; depth) - 1, n), fill(0.3, depth, n))
    a = (; variates, position=q, logdensity=first(ext_gaussian(q, ())), gradient=-q, step_size=0.25,
        inverse_mass=ones(2), control=(), max_depth=depth)
    run_program(method, prototypes, valid, outputs) = begin
        program = resolve_method(method; valid, outputs)
        NamedTuple{outputs}(run_resolved(program, map(name -&gt; prototypes[name], program.inputs)...))
    end

    # The builds of this set down to the two leaf steps know every shape in the first pass over their equations,
    # so no equation is asked again (\`_LAYOUTS_ASKED_AGAIN\`). The three chains below hold \`dual_averaging\`. Its
    # functions return their numbers under names, and such a result has its shape in the second pass alone. So
    # each of these equations is asked once more there, and no other one. The fixed-metric chain holds also
    # \`welford\`. Its equation for a sum of outer products has no shape in the first pass and would have one in the
    # second. It is not asked there: its result has its shape from the field that it updates.
    asked = R._LAYOUTS_ASKED_AGAIN[]
    # A segment of three transitions. The observer starts again at every
    # transition, so it holds the leaves of the last one.
    segment(; kwargs...) = begin
        local prototypes, outputs  # this set has the two names below, for the leaf step
        method = nuts_segment_method(; value_and_gradient=target, kwargs...)
        prototypes = nuts_segment_prototypes(method; a..., adaptation=(; dual_averaging_state(a.step_size)..., adapting=false), n_transitions=n)
        outputs = (nuts_segment_outputs(method)..., (haskey(method.graph.index, :visited) ? (:visited,) : ())...)
        run_program(method, prototypes, nuts_segment_inputs(method; outputs), outputs)
    end
    plain, watched = segment(), segment(observers=(leaf_count,))
    @test all(name -&gt; isequal(plain[name], watched[name]), keys(plain))
    @test watched.visited == watched.gradient_counts[end] &gt; 0
    # A layer reaches the segment too, and a rule&#39;s type gives it.
    patient = segment(layers=(patient_turns,))
    @test maximum(patient.gradient_counts) &gt;= 16 &gt; maximum(plain.gradient_counts)
    @test isequal(segment(rule=PatientRule()), patient)

    # The leaf step: one leaf for each call. The caller carries the observer&#39;s
    # field with the tree.
    leaf = nuts_advance_method(; value_and_gradient=target, observers=(leaf_count,))
    prototypes = nuts_advance_prototypes(leaf; a...)
    outputs = (nuts_advance_outputs(leaf)..., :visited)
    first_leaf = run_program(leaf, prototypes, nuts_advance_inputs(leaf; outputs), outputs)
    @test first_leaf.visited == first_leaf.n_states == 1
    carried = merge(prototypes, NamedTuple{filter(in(keys(prototypes)), outputs)}(first_leaf))
    second_leaf = run_program(leaf, carried, nuts_advance_inputs(leaf; outputs), outputs)
    @test second_leaf.visited == second_leaf.n_states == 2
    # A caller that gives the prototype&#39;s value at every call gets the count of one leaf, and nothing refuses that.
    uncarried = run_program(leaf, merge(carried, (; prototypes.visited)), nuts_advance_inputs(leaf; outputs), outputs)
    @test uncarried.visited == 1 &amp;&amp; uncarried.n_states == 2
    # The list for these outputs has the field, which is why the caller carries it.
    @test :visited in nuts_advance_inputs(leaf; outputs)
    # A caller who writes the list by hand, the method&#39;s own with the field&#39;s name behind it, resolves the
    # leaf step too and gets the same values. No run has shown that; the list of the package is the one to take.
    by_hand = Tuple(unique((nuts_advance_inputs(leaf)..., :visited)))
    one_leaf_with(valid) = run_program(leaf, nuts_advance_prototypes(leaf; a...), valid, outputs)
    @test isequal(one_leaf_with(by_hand), one_leaf_with(nuts_advance_inputs(leaf; outputs)))
    @test Set(resolve_method(leaf; valid=by_hand, outputs).inputs) ==
        Set(resolve_method(leaf; valid=nuts_advance_inputs(leaf; outputs), outputs).inputs)
    # An input of the extension&#39;s own is given by example, and then to every call.
    counted = nuts_advance_method(; value_and_gradient=target, observers=(error_count,), inputs=(; limit=0.5))
    @test nuts_advance_prototypes(counted; a..., inputs=(; limit=1e-3)).limit == 1e-3
    @test R._LAYOUTS_ASKED_AGAIN[] == asked
    # A header names the depth limit and the number of doublings done here too. The first tree has one state, and
    # the second state is the first of the next one.
    depths = nuts_advance_method(; value_and_gradient=target, observers=(depth_left,))
    listed = (nuts_advance_outputs(depths)..., :doublings_left)
    tree = nuts_advance_prototypes(depths; a...)
    for done in 0:1
        out = run_program(depths, tree, nuts_advance_inputs(depths; outputs=listed), listed)
        @test out.n_states == done + 1 &amp;&amp; out.doublings_left == a.max_depth - done
        tree = merge(tree, NamedTuple{filter(in(keys(tree)), listed)}(out))
    end

    # \`counts_unstarted\` updates a field that its text never starts, so nothing gives the field a type and a shape.
    # The words name the field, and the line that the text lacks.
    @testset &quot;$build&quot; for build in (reactive_nuts_method, nuts_segment_method, nuts_advance_method)
        @test_throws &quot;cannot infer sampler layout for unstarted: the build knows no shape for this name. In an update, an &quot; *
            &quot;earlier line can start the name from a value whose shape is known, as \`unstarted = zero(x)\` does&quot; build(;
            value_and_gradient=target, observers=(counts_unstarted,))
    end

    # The warm-up, whose own chain listens at the same points before any
    # extension does, and the fixed-metric chain.
    unit = BlackBoxKernel(:value_and_gradient; native=NativeBinding(ext_gaussian))
    # The counter is read after each build, so that one ask too many in one chain and one too few in another do not
    # pass together.
    counts = Int[R._LAYOUTS_ASKED_AGAIN[]]
    warm = warmuphmc_method(; value_and_gradient=unit, observers=(leaf_count,),
        prototype=warmuphmc_prototype(Float64, 2; n_draws=8, n_evaluations=48, recording_target=8,
            max_tree_depth=3, segment_evaluations=8, segment_length=8))
    push!(counts, R._LAYOUTS_ASKED_AGAIN[])
    @test haskey(warm.method.graph.index, :visited)
    # The warm-up that adapts the centring of two effects of one group, as test/claims_fixtures.jl builds it.
    stick = hypot(0.5, 3.0)
    log_scale(v) = (; constant=log(v), linear=NamedTuple[], unit=NamedTuple[], bounded=NamedTuple[], simplex=NamedTuple[])
    cell(i, conditioning) = (; cell=i, block=1, effect=i, family=:ranef, term=i, level_index=1, conditioning,
        location=(; coefficient=0, terms=NamedTuple[], containers=Int[], walks=NamedTuple[]))
    frame = centering_kernels((; blocks=[(; target=1.0, log_scales=[log_scale(2.0), log_scale(stick)],
        correlation=(; free=Int[], cpc=[0.5 / stick]), mixing=Int[])], cells=[cell(1, Int[]), cell(2, [1])]))
    framed = warmuphmc_method(; value_and_gradient=unit, observers=(leaf_count,), centering=frame,
        ad_backend=DifferentiationInterface.AutoEnzyme(),
        prototype=warmuphmc_prototype(Float64, 3; n_draws=8, n_evaluations=48, recording_target=8, max_tree_depth=3,
            segment_evaluations=8, segment_length=8, n_cells=2, control=[0.3, 0.8], centering=:adapt, indices=frame.indices))
    push!(counts, R._LAYOUTS_ASKED_AGAIN[])
    @test haskey(framed.method.graph.index, :visited)
    dense = fixed_dense_method(; value_and_gradient=unit, prototype=fixed_dense_prototype(Float64, 2),
        observers=(leaf_count,))
    push!(counts, R._LAYOUTS_ASKED_AGAIN[])
    @test haskey(dense.method.graph.index, :visited)
    # Both rounds keep the length of the tree&#39;s waiting subtrees, which \`max_depth\` counts. The dense chain&#39;s
    # synchronization, an instruction of the package&#39;s own that no build has seen, writes no name on its way: it
    # passed the door when the method was made, and passes it again here.
    @test !isempty(warm.method.graph.lengths) &amp;&amp; !isempty(dense.method.graph.lengths)
    @test dense.synchronize isa Transition &amp;&amp; MethodSpec(dense.method.graph, dense.synchronize) isa MethodSpec
    # The results of \`dual_averaging\`&#39;s functions that a chain takes apart: each has the field \`log_step_bar\`. The
    # warm-up that adapts its centring asks once more, for the flag \`row_returns\`, which a function makes of two arrays.
    of_dual_averaging(chain) = count(q -&gt; endswith(String(q.name), &quot;_record_log_step_bar&quot;), chain.method.graph.quantities)
    @testset &quot;the second asks of $name&quot; for (i, (name, chain, flags)) in enumerate(((&quot;the warm-up&quot;, warm, 0),
            (&quot;the warm-up that adapts its centring&quot;, framed, 1), (&quot;the fixed-metric chain&quot;, dense, 0)))
        @test of_dual_averaging(chain) &gt; 0
        @test counts[i + 1] - counts[i] == of_dual_averaging(chain) + flags
    end
    # A layer written for DynamicHMC&#39;s test of a turn is refused where the
    # method has BlackJAX&#39;s, with the routine that is open there.
    text = try
        fixed_dense_method(; value_and_gradient=unit, prototype=fixed_dense_prototype(Float64, 2), layers=(patient_turns,))
        &quot;&quot;
    catch err
        sprint(showerror, err)
    end
    @test occursin(&quot;the routines a layer may replace are \`blackjax_nuts.turns\`&quot;, text)

    # What an extension reads is held on these four builders too. They give
    # their texts groups, which \`reactive_nuts_method\` does not: \`point\` is the
    # phase point being built, and the method computes it.
    refused(f) = try
        f()
        &quot;&quot;
    catch err
        sprint(showerror, err)
    end
    prototype = warmuphmc_prototype(Float64, 2; n_draws=8, n_evaluations=48, recording_target=8,
        max_tree_depth=3, segment_evaluations=8, segment_length=8)
    builders = (
        segment = (; kwargs...) -&gt; nuts_segment_method(; value_and_gradient=target, kwargs...),
        leaf = (; kwargs...) -&gt; nuts_advance_method(; value_and_gradient=target, kwargs...),
        fixed = (; kwargs...) -&gt; fixed_dense_method(; value_and_gradient=unit, prototype=fixed_dense_prototype(Float64, 2), kwargs...),
        warmup = (; kwargs...) -&gt; warmuphmc_method(; value_and_gradient=unit, prototype, kwargs...))
    for (name, build) in pairs(builders)
        @testset &quot;$name&quot; begin
            text = refused(() -&gt; build(observers=(grabs,)))
            # The two builders that take a prototype keep the point&#39;s position in it.
            @test occursin(&quot;the observer \`grabs\` takes \`point\` in its header, which &quot; * (name in (:fixed, :warmup) ?
                &quot;stands for state that this method keeps between its calls, \`position\` among it&quot; :
                &quot;is no input of this method: it stands for values that the method computes&quot;), text)
            text = refused(() -&gt; build(observers=(reads_self,)))
            @test occursin(&quot;the observer \`reads_self\` names \`n_states\`, which it does not take&quot;, text)
            text = refused(() -&gt; build(observers=(holds_reader,)))
            @test occursin(&quot;the state \`inner_reader\`, which an extension holds, names \`n_states\`, which it does not take&quot;, text)
            # The other ways to a name of the method, which the single transition&#39;s set holds.
            for (observer, said) in ((reads_dunder_self, &quot;reads_dunder_self&quot;), (hands_self, &quot;hands_self&quot;))
                @test occursin(&quot;the observer \`$said\` names \`n_states\`, which it does not take&quot;,
                    refused(() -&gt; build(observers=(observer,))))
            end
            @test occursin(&quot;the observer \`splices_name\` splices the name \`n_states\` into its text&quot;,
                refused(() -&gt; build(observers=(splices_name,))))
            # The metric is state that the two chains keep, and none of them offers it: nor does the point.
            @test occursin(&quot;the observer \`reads_metric\` reads \`inverse_mass\` of a value it was passed&quot;,
                refused(() -&gt; build(observers=(reads_metric,))))
            # The layers are written for DynamicHMC&#39;s test of a turn, which the fixed-metric chain has not.
            if name !== :fixed
                @test occursin(&quot;the layer \`overwrites_argument\` writes \`&quot;, refused(() -&gt; build(layers=(overwrites_argument,))))
                # The test of a turn stands under the method&#39;s \`only_saves_work\` on each of them.
                @test occursin(&quot;the layer \`counts_its_tests\` assigns its field \`tests\` in a routine that it replaces&quot;,
                    refused(() -&gt; build(layers=(counts_its_tests,))))
                @test occursin(&quot;the layer \`layer_moves_point\` writes \`momentum\`, which is not its own&quot;,
                    refused(() -&gt; build(layers=(layer_moves_point,))))
            end
        end
    end
    # A value that a state held by the warm-up keeps and no text names is the
    # method&#39;s too: an extension neither reads it nor takes its name.
    @test occursin(&quot;the observer \`reads_rule_slot\` names \`da_t\`, which it does not take: \`da_t\` is a value that \`da\` keeps&quot;,
        refused(() -&gt; builders.warmup(observers=(reads_rule_slot,))))
    @test occursin(&quot;the observer \`takes_rule_slot\` assigns \`da_t\`, under which \`da\`, a state that the method holds, keeps a value&quot;,
        refused(() -&gt; builders.warmup(observers=(takes_rule_slot,))))
    # Nor does the text of a state that an observer holds, one level down. Its
    # scope has not the states that the method holds, so the name is asked when
    # the method is built.
    @test occursin(&quot;the state \`inner_rule_reader\`, which an extension holds, names \`da_t\`, which it does not take&quot;,
        refused(() -&gt; builders.warmup(observers=(holds_rule_reader,))))
    # \`result\` and \`value\` are free on each of these builders too, as inputs and as a field.
    @testset &quot;names of the lowering: $name&quot; for (name, build) in pairs(builders)
        graph(m) = (m isa MethodSpec ? m : m.method).graph
        named = graph(build(observers=(takes_result, takes_value), inputs=(; result=1, value=[0.5, 0.25])))
        @test all(n -&gt; haskey(named.index, n), (:result, :value, :kept, :shares))
        @test haskey(graph(build(observers=(keeps_value,))).index, :value)
    end
    # Nor does a state that an extension holds get a field of the prototype as its slot.
    @test occursin(&quot;the observer \`holds_segment\` would hold a value of \`segment\` as \`segment_evaluations\`, which is an &quot; *
        &quot;input of the method; give the state it holds another name than \`segment\`&quot;,
        refused(() -&gt; builders.warmup(observers=(holds_segment,))))
    # A header&#39;s advice is the same on a builder that takes a prototype.
    @test occursin(&quot;inputs of the extension&#39;s own, of which the builder&#39;s caller gives an example, as in \`inputs=(; limit=...)\`&quot;,
        refused(() -&gt; builders.warmup(observers=(paced_count,))))
    text = refused(() -&gt; builders.warmup(observers=(grabs_left,)))
    @test occursin(&quot;the observer \`grabs_left\` takes \`left\` in its header, which is no input of this method: &quot; *
        &quot;it stands for values that the method computes&quot;, text)

    # The warm-up and the fixed-metric chain keep their state among their
    # inputs, as the fields of a prototype. A header names none of it: not the
    # halo, whose rows the prototype has, and not a field by its name.
    text = refused(() -&gt; builders.warmup(observers=(grabs_ring,)))
    @test occursin(&quot;the observer \`grabs_ring\` takes \`ring\` in its header, which stands for state that this method &quot; *
        &quot;keeps between its calls, \`halo_gradients\` among it&quot;, text)
    for name in (:warmup, :fixed)
        text = refused(() -&gt; builders[name](observers=(reads_phase,)))
        @test occursin(&quot;the observer \`reads_phase\` takes \`phase\` in its header, which is state that this method keeps &quot; *
            &quot;between its calls. Nobody promised the names of that state&quot;, text)
    end
    @test occursin(&quot;which is (:num_doublings, :step_size, :max_depth, :epoch_transitions, :restarts)&quot;,
        refused(() -&gt; builders.warmup(observers=(reads_phase,))))
    # An observer written for the single transition, where the step size and
    # the depth limit are inputs, runs on the two chains that run that
    # transition: they offer the two.
    stepped = reactive_nuts_method(; value_and_gradient=target, observers=(step_watch,))
    single = reactive_nuts_state(stepped; EXT_ARGS...)
    run!(single, stepped)
    @test read!(single, :reach) == EXT_ARGS.step_size * EXT_ARGS.max_depth
    # A chain of either builder, after the first of its rounds that ends inside a tree. Its step size changes
    # only between two trees, so the last leaf was made with the step size that the state has then. \`more\` are
    # values for the prototype.
    function inside_a_tree(name, built; more...)
        local position = [0.25, -0.5]
        local state = name === :warmup ?
            warmuphmc_state(built, merge(prototype, (; more...)); key=UInt64(5), position, inverse_mass=ones(2)) :
            fixed_dense_state(built, merge(fixed_dense_prototype(Float64, 2), (; more...)); key=UInt64(5),
                sampling_key=UInt64(6), position)
        for _ in 1:60
            R._run!(state, built.method.body)
            read!(state, :in_transition) &amp;&amp; return state
        end
        error(&quot;no round of the $name chain ended inside a tree&quot;)
    end
    for name in (:warmup, :fixed)
        state = inside_a_tree(name, builders[name](observers=(step_watch,)))
        @test read!(state, :reach) == read!(state, :step_size) * read!(state, :max_depth) &gt; 0
        # The number of doublings done: \`d\` doublings have added \`2^d - 1\` states before the next tree begins.
        state = inside_a_tree(name, builders[name](observers=(depth_left,)))
        done = ndigits(read!(state, :n_states); base=2) - 1
        @test read!(state, :doublings_left) == read!(state, :max_depth) - done
    end
    # The leaf step is told whether a transition is under way, and keeps that.
    @test occursin(&quot;the observer \`reads_flag\` takes \`in_transition\` in its header, which is state that this method keeps &quot; *
        &quot;between its calls&quot;, refused(() -&gt; builders.leaf(observers=(reads_flag,))))
    # Nor does the builder&#39;s caller hand a header a name of the method on these two.
    for name in (:segment, :leaf)
        @test occursin(&quot;\`inputs\` gives an example of \`n_states\`, which belongs to \`&quot;,
            refused(() -&gt; builders[name](observers=(handed_n_states,), inputs=(; n_states=0))))
    end
    @test occursin(&quot;\`inputs\` gives an example of \`transition\`, which is an input of this method already&quot;,
        refused(() -&gt; builders.leaf(inputs=(; transition=2))))
    # What the warm-up offers its step-size rule it offers an extension, and an
    # input of the extension&#39;s own is given by its example, as on every builder.
    paced = builders.warmup(observers=(paced_count,), inputs=(; limit=0.5))
    @test paced.inputs === (; limit=0.5)
    # Every leaf passes a limit of -1, and both counts that the warm-up offers are at least zero.
    pacing = inside_a_tree(:warmup, paced; limit=-1.0)
    @test read!(pacing, :large) == read!(pacing, :n_states) &gt; 0
    # The two counts are the chain&#39;s own. In its first round of 8 evaluations the chain begins a tree, which it
    # counts before the first leaf. A window has 48, so none has ended and the chain has not restarted.
    once = warmuphmc_state(paced, prototype; key=UInt64(5), position=[0.25, -0.5], inverse_mass=ones(2))
    R._run!(once, paced.method.body)
    @test read!(once, :paced_epoch) == read!(once, :epoch_transitions) &gt; 0
    @test read!(once, :paced_restarts) == read!(once, :restarts) == 0
    # A zero is also what a field has that nothing wrote. A chain that starts with a count of 9 keeps it through
    # this round, which compares the count with the copy it takes at its start and adds to it at a window&#39;s end
    # alone, and the observer has that 9. It is no count of trees either: 8 evaluations begin at most 8.
    later = warmuphmc_state(paced, merge(prototype, (; restarts=9)); key=UInt64(5), position=[0.25, -0.5],
        inverse_mass=ones(2))
    R._run!(later, paced.method.body)
    @test read!(later, :paced_epoch) == read!(later, :epoch_transitions) &gt; 0
    @test read!(later, :paced_restarts) == read!(later, :restarts) == 9
    # The tuple of names that the chains took is refused with the form to write.
    @test occursin(&quot;\`inputs\` gives an example of every input that an extension adds, by name, as in \`inputs=(; limit=0.5)\`; &quot; *
        &quot;it is a \`Tuple{Symbol}\`&quot;, refused(() -&gt; builders.warmup(observers=(paced_count,), inputs=(:limit,))))
    # The example is the input&#39;s value in every chain: the prototype has no
    # field of the name, and needs none.
    start = (; key=UInt64(5), position=[0.25, -0.5], inverse_mass=ones(2))
    @test read!(warmuphmc_state(paced, prototype; start...), :limit) == 0.5
    # A prototype that a chain&#39;s state is made from may have one. The chain
    # takes it as an entry takes an input that an extension added: at the type
    # of the method&#39;s example of it, and no value of another kind.
    @test read!(warmuphmc_state(paced, merge(prototype, (; limit=1)); start...), :limit) === 1.0
    @test occursin(&quot;the input \`limit\` of this method is a \`Float64\`, as the example given to its builder was, and the &quot; *
        &quot;value given here is a \`String\`&quot;, refused(() -&gt; warmuphmc_state(paced, merge(prototype, (; limit=&quot;small&quot;)); start...)))
    # A chain&#39;s state takes every other input from the prototype. One that
    # lacks an input of the method would start it at zero, and is refused by name.
    lacking = Base.structdiff(prototype, (; max_windows=0))
    @test occursin(&quot;the prototype has no \`max_windows\`, which is an input of this method&quot;,
        refused(() -&gt; warmuphmc_state(paced, lacking; start...)))
    # The same for the list that a Python driver builds a chain&#39;s state from,
    # and for the fixed-metric chain&#39;s state.
    @test only(x for x in R.warmuphmc_state_spec(paced, prototype) if x.name == &quot;limit&quot;).value == 0.5
    @test occursin(&quot;the prototype has no \`max_windows\`, which is an input of this method&quot;,
        refused(() -&gt; R.warmuphmc_state_spec(paced, lacking)))
    # A chain that draws from a stream keeps its keys as \`Int64\`, and that list knows them by their names. One
    # of the names is \`sampling_key\`, which the fixed-metric chain has and the warm-up does not. An input that
    # an extension adds to the warm-up under it is an input and no key: the list writes its value, and the
    # chain&#39;s own key as the key of a stream.
    stream = warmuphmc_prototype(Float64, 2; n_draws=8, n_evaluations=48, recording_target=8,
        max_tree_depth=3, segment_evaluations=8, segment_length=8, key=0)
    streamed = warmuphmc_method(; value_and_gradient=unit, prototype=stream, randomness=warmuphmc_randomness(:stream),
        observers=(offsets_index,), inputs=(; sampling_key=3))
    listed = Dict(x.name =&gt; x for x in R.warmuphmc_state_spec(streamed, stream))
    @test listed[&quot;sampling_key&quot;].kind == &quot;int&quot; &amp;&amp; listed[&quot;sampling_key&quot;].value == 3
    @test listed[&quot;chain_key&quot;].kind == &quot;stream_key&quot;
    @test read!(warmuphmc_state(streamed, stream; key=5, position=[0.25, -0.5], inverse_mass=ones(2)), :sampling_key) === 3
    dense = fixed_dense_prototype(Float64, 2)
    # The example takes the chain&#39;s precision when the method is built,
    # whatever precision it was written in. So does the field of a prototype
    # that a chain&#39;s state is made from.
    counted = fixed_dense_method(; value_and_gradient=unit, prototype=dense, observers=(error_count,), inputs=(; limit=0.5f0))
    @test counted.prototypes.limit === 0.5
    @test counted.inputs.limit === 0.5
    fixed_start = (; key=UInt64(5), sampling_key=UInt64(6), position=[0.25, -0.5])
    @test read!(fixed_dense_state(counted, dense; fixed_start...), :limit) === 0.5
    @test read!(fixed_dense_state(counted, merge(dense, (; limit=0.25f0)); fixed_start...), :limit) === 0.25
    # A start with a metric that is symmetric but for its last digit is refused as that.
    @test occursin(&quot;inverse_mass must be symmetric&quot;,
        refused(() -&gt; fixed_dense_state(counted, dense; fixed_start..., inverse_mass=[1.0 0.5; nextfloat(0.5) 1.0])))
    @test occursin(&quot;the prototype has no \`warmup\`, which is an input of this method&quot;,
        refused(() -&gt; fixed_dense_state(counted, Base.structdiff(dense, (; warmup=0)); fixed_start...)))
    # The caller gives no example of a field of the prototype: not of the
    # chain&#39;s state, a slot of its step-size rule among it, and not of a
    # setting. Nor of a value that the chain computes.
    @test occursin(&quot;\`inputs\` gives an example of \`phase\`, which is an input of this method already&quot;,
        refused(() -&gt; builders.warmup(observers=(reads_phase,), inputs=(; phase=2))))
    @test occursin(&quot;\`inputs\` gives an example of \`da_mu\`, which is an input of this method already&quot;,
        refused(() -&gt; builders.warmup(inputs=(; da_mu=0.5))))
    @test occursin(&quot;\`inputs\` gives an example of \`n_draws\`, which is an input of this method already&quot;,
        refused(() -&gt; builders.fixed(inputs=(; n_draws=8))))
    @test occursin(&quot;\`inputs\` gives an example of \`momentum\`, which is a value that this method computes&quot;,
        refused(() -&gt; builders.warmup(inputs=(; momentum=zeros(2)))))
    # A state that the chain holds keeps a value for every input that the chain does not give it. The
    # fixed-metric chain&#39;s prototype carries the five fields of its step-size rule and not the rule&#39;s three
    # settings, which have a default: an example under one would stand in for the default. It is refused, as
    # it is on the warm-up, whose prototype carries the three.
    for slot in (:da_gamma, :da_t0, :da_kappa)
        example = slot === :da_t0 ? 4 : 0.5
        @test occursin(&quot;\`inputs\` gives an example of \`$slot\`, which is a name under which \`da\`, a state that this &quot; *
            &quot;method holds, keeps a value&quot;, refused(() -&gt; builders.fixed(inputs=NamedTuple{(slot,)}((example,)))))
        @test occursin(&quot;\`inputs\` gives an example of \`$slot\`, which is an input of this method already&quot;,
            refused(() -&gt; builders.warmup(inputs=NamedTuple{(slot,)}((example,)))))
    end
    # A name of what is bound is refused before a text of the chain is read, whatever the example is.
    for name in (:fixed, :warmup), example in (1.0, &quot;small&quot;)
        @test occursin(&quot;\`inputs\` gives an example of \`logaddexp\`, which is bound when the method is built&quot;,
            refused(() -&gt; builders[name](inputs=(; logaddexp=example))))
    end
    # An input that the caller adds is read by a text of an extension. A name that no header takes is most
    # likely misspelt, and it is refused with the names that the headers have.
    for (name, build) in pairs(builders)
        text = refused(() -&gt; build(observers=(error_count,), inputs=(; limit=0.5, limt=0.25)))
        @test occursin(&quot;\`inputs\` gives an example of \`limt\`, which no extension of this method takes. The headers &quot; *
            &quot;of its extensions name (:limit,)&quot;, text)
        @test occursin(&quot;\`inputs\` gives an example of \`limit\`, which no extension of this method takes. The method &quot; *
            &quot;has no extension&quot;, refused(() -&gt; build(inputs=(; limit=0.5))))
        # One that a header takes and no text reads is an input on which nothing depends.
        @test occursin(&quot;\`inputs\` gives an example of \`spare\`, which the observer \`takes_and_leaves\` takes in its &quot; *
            &quot;header and no text of it reads in this method&quot;, refused(() -&gt; build(observers=(takes_and_leaves,), inputs=(; spare=1.0))))
    end
    # The list that Python builds a chain from writes every \`UInt64\` as a key of the chain. (A chain that
    # draws from a stream keeps its keys as \`Int64\`, and the list knows those by name.) An example of that
    # type is refused on the two chains, by its name.
    for name in (:fixed, :warmup)
        @test occursin(&quot;\`inputs\` gives \`limit\` the example \`0x0000000000000003\`, a \`UInt64\`&quot;,
            refused(() -&gt; builders[name](observers=(error_count,), inputs=(; limit=UInt64(3)))))
    end
    # A setting that the caller gave the prototype is named in a header as it
    # is: the chain reads it and does not assign it. What the chain moves is
    # none, though the builder of the prototype takes a start for it.
    for (name, n_draws) in ((:fixed, fixed_dense_prototype(Float64, 2).n_draws), (:warmup, prototype.n_draws))
        @test read!(inside_a_tree(name, builders[name](observers=(reads_setting,))), :asked) == n_draws &gt; 0
    end
    text = refused(() -&gt; builders.warmup(observers=(reads_position,)))
    @test occursin(&quot;the observer \`reads_position\` takes \`position\` in its header, which is state that this method keeps &quot; *
        &quot;between its calls&quot;, text)
    listed = last(split(text, &quot;and the settings of its prototype, which are &quot;))
    @test occursin(&quot;:n_draws&quot;, listed) &amp;&amp; occursin(&quot;:max_windows&quot;, listed) &amp;&amp; occursin(&quot;:segment_length&quot;, listed)
    @test !any(name -&gt; occursin(name, listed), (&quot;:position&quot;, &quot;:inverse_mass&quot;, &quot;:control&quot;, &quot;:key&quot;, &quot;:chain_key&quot;, &quot;:step_size&quot;))
    # The same on the fixed-metric chain: its two keys are state, and its settings are the five keywords
    # that the builder of its prototype keeps.
    text = refused(() -&gt; builders.fixed(observers=(reads_sampling_key,)))
    @test occursin(&quot;the observer \`reads_sampling_key\` takes \`sampling_key\` in its header, which is state that this &quot; *
        &quot;method keeps between its calls&quot;, text)
    listed = last(split(text, &quot;and the settings of its prototype, which are &quot;))
    @test all(name -&gt; occursin(name, listed), (&quot;:warmup&quot;, &quot;:n_draws&quot;, &quot;:segment_evaluations&quot;, &quot;:segment_length&quot;, &quot;:target_acceptance&quot;))
    @test !any(name -&gt; occursin(name, listed), (&quot;:position&quot;, &quot;:inverse_mass&quot;, &quot;:control&quot;, &quot;key&quot;, &quot;:step_size&quot;))

    # The texts and the rule are of one family: the kernels follow the rule.
    text = refused(() -&gt; builders.segment(rule=:blackjax, pieces=R.nuts_pieces(R.DynamicHMCRule(), :diagonal)))
    @test occursin(&quot;the pieces hold the text \`nuts\`, which is the text of another rule than this method&#39;s, \`:blackjax\`&quot;, text)
    text = refused(() -&gt; builders.warmup(pieces=R.nuts_pieces(R.BlackJAXRule(), :diagonal)))
    @test occursin(&quot;the pieces hold the text \`blackjax_nuts\`, which is the text of another rule than this method&#39;s, \`:dynamichmc\`&quot;, text)
    text = refused(() -&gt; builders.fixed(pieces=R.nuts_pieces(R.DynamicHMCRule(), :dense)))
    @test occursin(&quot;the pieces hold the text \`nuts\`, which is the text of another rule than this method&#39;s, \`:blackjax\`&quot;, text)
    # Under a rule of the package the advice names that rule, and no name that a caller does not have.
    @test occursin(&quot;so the two are of one rule: build the pieces with \`nuts_pieces\` on that rule&quot;, text)
    @test !occursin(&quot;nuts_family&quot;, text)
    # A chain has no \`rule\`, so its refusal names no keyword to give.
    @test !occursin(&quot;give the builder&quot;, text)
    # A builder with a \`rule\` that is given pieces of BlackJAX&#39;s rule without it: the refusal names the
    # word that is missing, after the way out it had. With the word the method is built.
    blackjax = R.nuts_pieces(R.BlackJAXRule(), :diagonal)
    for name in (:segment, :leaf)
        text = refused(() -&gt; builders[name](pieces=blackjax))
        @test occursin(&quot;the pieces hold the text \`blackjax_nuts\`, which is the text of another rule than this &quot; *
            &quot;method&#39;s, \`:dynamichmc\`&quot;, text)
        @test occursin(&quot;build the pieces with \`nuts_pieces\` on that rule, or give the builder \`rule=:blackjax\`, &quot; *
            &quot;which is the rule of these pieces&quot;, text)
        @test method_text(builders[name](rule=:blackjax, pieces=blackjax)) == method_text(builders[name](rule=:blackjax))
    end

    # The pieces say which rule they are of: those of \`:stan\` and of \`StanRule()\` give one method under
    # every builder, which is not DynamicHMC&#39;s. The warm-up has no \`rule\`, and takes its test of a turn
    # from its pieces.
    by_symbol, by_type = R.nuts_pieces(:stan, :diagonal), R.nuts_pieces(R.StanRule(), :diagonal)
    for name in (:segment, :leaf)
        stan = method_text(builders[name](rule=:stan))
        @test method_text(builders[name](pieces=by_symbol)) == stan
        @test method_text(builders[name](pieces=by_type)) == stan
        @test method_text(builders[name](rule=R.StanRule())) == stan
        @test stan != method_text(builders[name]())
        @test occursin(&quot;the pieces are of the rule \`:dynamichmc\`, and the builder was given \`rule=:stan\`&quot;,
            refused(() -&gt; builders[name](rule=:stan, pieces=R.nuts_pieces(:dynamichmc, :diagonal))))
    end
    chain_stan = method_text(builders.warmup(pieces=by_symbol).method)
    @test chain_stan != method_text(builders.warmup().method)
    @test method_text(builders.warmup(pieces=R.nuts_pieces(:dynamichmc, :diagonal)).method) == method_text(builders.warmup().method)
    # The pieces of \`StanRule()\` hold the test as a layer, which no other test gives a warm-up.
    @test chain_stan == method_text(builders.warmup(pieces=by_type).method)
end

# ---- Every target ------------------------------------------------------------
#
# One closed method (a target that is a kernel, supplied variates) with a
# layer, three observers and an input of an observer&#39;s own, on every form the
# package gives a NUTS transition, each held to the interpreter. JAX takes
# another target and its own variates and is run above.

# One call of an entry of the portable record ABI as the C11 function \`case_&lt;k&gt;\`:
# the inputs \`entry\` of \`args\`, a buffer for every array of \`out\`, one line for
# each value. The record of inputs is zeroed, or declared with an initialiser
# that has the numbers named in \`initialised\` and leaves every other field out.
# The record of the results is \`rk_result\`, so an input of that name is the field
# \`rk_v_result\`.
function call_case!(decl, k, name, entry, args, out; initialised=())
    body = IOBuffer()
    field(n) = n === :result ? &quot;rk_v_result&quot; : &quot;rk_$n&quot;
    start = isempty(initialised) ? &quot;&quot; : &quot; = {&quot; * join((&quot;.$(field(n)) = $(cvalue(args[n]))&quot; for n in initialised), &quot;, &quot;) * &quot;}&quot;
    println(body, &quot;static void case_$k(void) {\\n  $(name)_inputs in$start;\\n  $(name)_outputs out;&quot;)
    isempty(initialised) &amp;&amp; println(body, &quot;  memset(&amp;in, 0, sizeof(in));&quot;)
    println(body, &quot;  memset(&amp;out, 0, sizeof(out));&quot;)
    foreach(n -&gt; n in initialised || assign!(body, decl, &quot;in.$(field(n))&quot;, args[n]), entry)
    foreach(n -&gt; buffers!(body, decl, &quot;out.rk_result.rk_$n&quot;, out[n]), keys(out))
    println(body, &quot;  int status = $name(&amp;in, &amp;out);\\n  printf(\\&quot;case $k status %d\\\\n\\&quot;, status);&quot;)
    foreach(n -&gt; emit_print(body, &quot;$k $n&quot;, &quot;out.rk_result.rk_$n&quot;, out[n]), keys(out))
    println(body, &quot;}&quot;)
    String(take!(body))
end
# That one call as a program.
function one_call(name, entry, args, out)
    decl = String[]
    functions = call_case!(decl, 1, name, entry, args, out)
    host_program(decl, functions, [&quot;case_1&quot;])
end
destination(x::AbstractArray) = similar(x)
destination(x::Union{Tuple,NamedTuple}) = map(destination, x)
destination(_) = nothing

# The interpreter calls BLAS dot for the Gaussian. The prepared target sums the products in a loop.
# The last digits can differ by machine. Subtracting energies carries that rounding into errors near zero.
# Only the log densities and quantities computed from them may round. Counts remain exact.
const ROUNDED_NUTS_OUTPUTS = (:logdensity, :left_logdensity, :right_logdensity, :logdensities,
    :energy, :energy_errors, :acceptance_rate, :acceptance_rates, :leaf_weights, :worst, :energies, :margin)
function check_prepared(got, expected)
    @test keys(got) == keys(expected)
    @testset &quot;$name&quot; for name in keys(expected)
        a, b = got[name], expected[name]
        if name in ROUNDED_NUTS_OUTPUTS
            @test axes(a) == axes(b) &amp;&amp; all(isapprox.(a, b; atol=16eps(), rtol=16eps()))
        else
            @test isequal(a, b)
        end
    end
end

# The bytes that one warm call of a prepared program allocates.
warm_bytes(workspace, destinations, arguments::A) where {A} =
    (transition!(workspace, destinations, nothing; inputs=arguments);
     @allocated transition!(workspace, destinations, nothing; inputs=arguments))

# The method and one transition of it: the arguments of its entry, the values
# of the extensions&#39; inputs, and what the interpreter returns. Two of the
# inputs have the names that the lowering gives a routine&#39;s value. The draws
# reach the depth limit, 6, and the trajectory does not: its fifth doubling turns.
function extended_transition()
    position, control = [0.3, -0.2, 0.5], [0.8, 1.1, 0.6]
    logdensity, gradient = gaussian(position, control)
    depth = 6
    key = ([0.4, -0.7, 0.2], Bool[1, 0, 1, 1, 0, 1], collect(range(0.05, 0.95; length=(1 &lt;&lt; depth) - 1)),
        [0.3, 0.6, 0.2, 0.8, 0.4, 0.5])
    args = (; key, position, logdensity, gradient, step_size=0.35, inverse_mass=[0.9, 1.2, 0.7], control,
        max_depth=depth, divergence_threshold=1000.0)
    own = (; limit=1e-3, result=3, value=[1.5, 0.25])
    build(; kwargs...) = reactive_nuts_method(; value_and_gradient=TARGET, randomness=nuts_randomness(:injected_graph), kwargs...)
    extended = build(layers=(patient_turns,), observers=(energy_watch, leaf_count, error_count, takes_result, takes_value),
        inputs=(; limit=0.5, result=1, value=[0.5, 0.25]))
    outputs = (nuts_outputs(extended)..., :worst, :energies, :visited, :exceeded, :kept, :shares)
    state = reactive_nuts_state(extended; args..., inputs=own)
    run!(state, extended)
    expected = NamedTuple{outputs}(map(name -&gt; read!(state, name), outputs))
    (; standard=build(), extended, outputs, entry=(R._NUTS_ARGUMENTS..., keys(own)...), args, own, expected)
end

@testset &quot;every target takes a layer, observers and an input of an observer&#39;s own&quot; begin
    refused(f) = try
        f()
        &quot;&quot;
    catch err
        sprint(showerror, err)
    end
    (; standard, extended, outputs, entry, args, own, expected) = extended_transition()
    (; position, control, logdensity, gradient) = args
    depth = args.max_depth

    # The interpreter. The layer lets no turn count before the fifth doubling, and there the turn that \`next\`
    # finds ends the tree, below its depth limit. A \`next\` that always says \`false\` gives 63 states, and one that
    # always says \`true\` ends the fifth doubling at its second state, the 17th.
    plain = reactive_nuts_state(standard; args...)
    run!(plain, standard)
    n = expected.n_states
    @test read!(plain, :depth) &lt; 4 &lt;= expected.depth &lt; depth
    @test 17 &lt; expected.visited == n &lt; (1 &lt;&lt; depth) - 1
    errors = expected.energies[1] .- expected.energies[2:n + 1]
    @test expected.worst ≈ maximum(abs, errors)
    @test 0 &lt; expected.exceeded == count(&gt;(own.limit), abs.(errors))
    @test (expected.kept, expected.shares) === (6, 1.75)
    same(got) = all(name -&gt; isequal(got[name], expected[name]), outputs)

    # The scheduled program, interpreted and as compiled Julia.
    program = resolve_method(extended; valid=nuts_inputs(extended; outputs), outputs)
    values = reactive_nuts_prototypes(extended; args..., inputs=own)
    arguments = Tuple(map(name -&gt; values[name], nuts_inputs(extended; outputs)))
    @test same(NamedTuple{outputs}(run_resolved(program, arguments...)))
    workspace = prepare_julia(check_program(program), values)
    prepared = NamedTuple{outputs}(transition!(workspace, map(name -&gt; destination(values[name]), outputs), nothing;
        inputs=arguments))
    check_prepared(prepared, expected)

    # The whole method as one kernel of ReactiveKernels, which C++ is written from.
    @test same(R.ReactiveKernels.prepare(resolved_kernel(program, values; outputs); want=:result)(arguments...))
    # The entry that makes its workspace itself: the extension&#39;s input is an
    # argument behind the entry&#39;s own, and the result carries what is named.
    portable = nuts_transition_kernel(extended; outputs, args..., inputs=own)
    @test portable.have == map(name -&gt; name === :result ? :v_result : name, entry)
    given = merge(args, own)
    @test same(invoke_kernel(portable, map(name -&gt; given[name], entry)...))
    @test keys(invoke_kernel(nuts_transition_kernel(extended; args..., inputs=own), map(name -&gt; given[name], entry)...)) ==
        nuts_outputs(extended)

    # C++, compiled and called from C. Floats agree to rounding there
    # (\`PARITY_RTOL\`); counts and flags are exact.
    source = nuts_cpp_source(extended; outputs, args..., inputs=own)
    header = nuts_cpp_header(extended; outputs, args..., inputs=own)
    # In the second call the record of inputs has an initialiser that leaves \`limit\` out, and nothing assigns
    # it. C makes such a field 0, and the call runs with 0: every state whose energy moved at all is counted.
    unlimited = merge(given, (; limit=0.0))
    counted_all = invoke_kernel(portable, map(name -&gt; unlimited[name], entry)...)
    @test counted_all.exceeded == count(&gt;(0), abs.(errors)) &gt; 0
    decl = String[]
    functions = call_case!(decl, 1, :nuts_transition, entry, given, expected) *
        call_case!(decl, 2, :nuts_transition, filter(!=(:limit), entry), given, expected; initialised=(:step_size, :max_depth))
    lines = output_lines(compile_and_run(source, header, host_program(decl, functions, [&quot;case_1&quot;, &quot;case_2&quot;])))
    @test lines[(&quot;case&quot;, &quot;1&quot;)] == lines[(&quot;case&quot;, &quot;2&quot;)] == &quot;status 0&quot;
    for name in outputs
        @test parity(lines, 1, &quot;$name&quot;, expected[name])
        @test parity(lines, 2, &quot;$name&quot;, counted_all[name])
    end

    # A value for an input that an extension added is asked for by name, and
    # \`inputs\` names nothing else.
    @test occursin(&quot;this method has the input \`limit\`, which an extension added&quot;,
        refused(() -&gt; reactive_nuts_prototypes(extended; args...)))
    @test occursin(&quot;\`inputs\` names \`step_size\`, and the inputs that an extension added to this method are (:limit, :result, :value)&quot;,
        refused(() -&gt; reactive_nuts_prototypes(extended; args..., inputs=(; own..., step_size=0.2))))
    @test occursin(&quot;\`inputs\` names \`limit\`, and no extension added an input to this method&quot;,
        refused(() -&gt; reactive_nuts_prototypes(standard; args..., inputs=own)))
    # Its value is taken as the entry takes its own: a number is converted to
    # the type of the builder&#39;s example, and a value of another kind is refused.
    @test reactive_nuts_prototypes(extended; args..., inputs=(; own..., limit=1)).limit === 1.0
    @test occursin(&quot;the input \`limit\` of this method is a \`Float64\`, as the example given to its builder was, and the &quot; *
        &quot;value given here is a \`String\`&quot;, refused(() -&gt; reactive_nuts_prototypes(extended; args..., inputs=(; own..., limit=&quot;small&quot;))))
    # C cannot refuse a field that the caller left unset, so the header says what it is then.
    @test occursin(&quot;/* \`rk_limit\`, \`rk_v_result\`, \`rk_value\`: added by an extension of this method, behind the entry&#39;s own inputs.\\n&quot; *
        &quot;   The caller sets each one. A field left unset in a zeroed record is 0, and the call runs with 0. */\\n&quot; *
        &quot;typedef struct nuts_transition_inputs {&quot;, header)
    @test !occursin(&quot;added by an extension&quot;, nuts_cpp_header(standard; args...))
    # An input may have the name that the entry gives the dimension: the
    # workspace is still sized by the position, and the input keeps its value.
    build(; kwargs...) = reactive_nuts_method(; value_and_gradient=TARGET, randomness=nuts_randomness(:injected_graph), kwargs...)
    roomy = build(observers=(sized,), inputs=(; dimension=1))
    room = nuts_transition_kernel(roomy; outputs=(:n_states, :room), args..., inputs=(; dimension=7))
    @test invoke_kernel(room, map(name -&gt; merge(args, (; dimension=7))[name], (R._NUTS_ARGUMENTS..., :dimension))...).room == 14

    # The segment, whose prepared form allocates nothing in a warm call
    # (test/claims_samplers.jl), with a layer, two observers and the input.
    transitions = 3
    variates = (reshape(collect(0.1:0.1:0.9), 3, transitions) .- 0.5,
        Bool[1 0 1; 0 1 1; 1 1 0; 0 0 1; 1 0 1; 0 1 0],
        fill(0.4, (1 &lt;&lt; depth) - 1, transitions), fill(0.3, depth, transitions))
    a = (; variates, position, logdensity, gradient, step_size=0.35, inverse_mass=[0.9, 1.2, 0.7], control,
        max_depth=depth, divergence_threshold=1000.0, adaptation=(; dual_averaging_state(0.35)..., adapting=false),
        n_transitions=transitions)
    function segment(; value_and_gradient=TARGET, inputs=(;), given=(;), more=(), kwargs...)
        method = nuts_segment_method(; value_and_gradient, inputs, kwargs...)
        outputs = (nuts_segment_outputs(method)..., more...)
        program = resolve_method(method; valid=nuts_segment_inputs(method; outputs), outputs)
        values = nuts_segment_prototypes(method; a..., inputs=given)
        arguments = Tuple(map(name -&gt; values[name], nuts_segment_inputs(method; outputs)))
        expected = NamedTuple{outputs}(run_resolved(program, arguments...))
        workspace = prepare_julia(check_program(program), values)
        destinations = map(name -&gt; destination(values[name]), outputs)
        got = NamedTuple{outputs}(transition!(workspace, destinations, nothing; inputs=arguments))
        (; method, outputs, expected, got, bytes=warm_bytes(workspace, destinations, arguments))
    end
    usual = segment()
    limit = own[(:limit,)]
    watched = segment(layers=(patient_turns,), observers=(leaf_count, error_count), inputs=(; limit=0.5),
        given=limit, more=(:visited, :exceeded))
    check_prepared(usual.got, usual.expected)
    check_prepared(watched.got, watched.expected)
    # With the same Julia function on both paths the sum is the same too.
    control_segment = segment(; value_and_gradient=gaussian)
    @test isequal(control_segment.got, control_segment.expected)
    # \`next\` ends every tree here too, after its fifth doubling began; the observer holds the last one&#39;s leaves.
    @test all(count -&gt; 17 &lt; count &lt; (1 &lt;&lt; depth) - 1, watched.expected.gradient_counts)
    @test watched.expected.visited == watched.expected.gradient_counts[end]
    @test watched.bytes == usual.bytes == 0
    # Its entry takes the input behind its own arguments too.
    portable = nuts_segment_kernel(watched.method; outputs=watched.outputs, a..., inputs=limit)
    @test last(portable.have) === :limit
    got = invoke_kernel(portable, map(name -&gt; merge(a, limit)[name], portable.have)...)
    @test all(name -&gt; isequal(got[name], watched.expected[name]), watched.outputs)
end

# ---- The value of an input that an extension adds ----------------------------
#
# One rule on every target. A floating-point example takes the method&#39;s
# floating-point type when the method is built, whatever precision it was
# written in, so a method of single precision has no double in it. A value
# given later is a real number for a floating-point input, an integer for an
# integer and a flag for a flag; Julia and the emitted JAX entry refuse the
# rest, and neither casts.

@testset &quot;an input that an extension adds has the method&#39;s precision on every target&quot; begin
    refused(f) = try
        f()
        &quot;&quot;
    catch err
        sprint(showerror, err)
    end
    # A method of single precision. The examples are written as a double and an \`Int\`.
    single = reactive_nuts_method(; value_and_gradient=ext_target(), float_type=Float32,
        observers=(error_count, tally), inputs=(; limit=0.5, counter=0))
    @test R._input_type(single.graph, :limit) === Float32
    @test R._input_type(single.graph, :counter) === Int
    args = (; key=UInt64(731), position=Float32[0.3, -0.2], control=(), step_size=0.25f0, inverse_mass=ones(Float32, 2),
        max_depth=6)
    prototypes(; given...) = reactive_nuts_prototypes(single; args..., inputs=(; given...))

    # Julia: a value takes the example&#39;s type, and an integer is not made of a floating-point number.
    values = prototypes(limit=0.25, counter=3)
    @test values.limit === 0.25f0 &amp;&amp; values.counter === 3
    values = prototypes(limit=1, counter=true)
    @test values.limit === 1f0 &amp;&amp; values.counter === 1
    for counter in (1.7, 2.0)
        @test occursin(&quot;the input \`counter\` of this method is a \`Int64\`, as the example given to its builder was, and the &quot; *
            &quot;value given here is a \`Float64\`. An input whose example is a floating-point number takes a real number, &quot; *
            &quot;one whose example is an integer takes an integer&quot;, refused(() -&gt; prototypes(limit=0.25, counter=counter)))
    end
    @test occursin(&quot;the input \`limit\` of this method is a \`Float32\`, as the example given to its builder was, and the &quot; *
        &quot;value given here is a \`Vector{Float64}\`&quot;, refused(() -&gt; prototypes(limit=[0.25], counter=3)))
    @test occursin(&quot;\`inputs\` gives an example of every input that an extension adds, by name, as in \`inputs=(; limit=0.5)\`; &quot; *
        &quot;it is a \`Tuple{Symbol}\`&quot;, refused(() -&gt; reactive_nuts_method(; value_and_gradient=ext_target(), inputs=(:limit,))))

    # JAX: the entry takes each through the module&#39;s one function, by the kind
    # of its example, at the precision of the position.
    @test R._jax_taken(:limit, R._input_type(single.graph, :limit)) == &quot;_rk_added(\\&quot;limit\\&quot;, limit, \\&quot;f\\&quot;, 0, position)&quot;
    @test R._jax_taken(:counter, R._input_type(single.graph, :counter)) == &quot;_rk_added(\\&quot;counter\\&quot;, counter, \\&quot;i\\&quot;, 0, position)&quot;
    @test occursin(&quot;jnp.asarray(0).dtype if kind == \\&quot;i\\&quot; else position.dtype)&quot;, R._JAX_ADDED)
    python = get(ENV, &quot;RK_JAX_PYTHON&quot;, &quot;&quot;)
    if isempty(python)
        @test_skip &quot;set RK_JAX_PYTHON to read what the emitted entry makes of an added input, and what it refuses&quot;
    else
        at = map(name -&gt; findfirst(==(name), nuts_inputs(single)) - 1, (; limit=:limit, counter=:counter))
        lines = packed_jax(python, jax_nuts_source(single), at, [&quot;dict(limit=0.5, counter=1.7)&quot;,
            &quot;dict(limit=0.5, counter=2.0)&quot;, &quot;dict(limit=[0.5], counter=7)&quot;, &quot;dict(limit=1, counter=True)&quot;])
        @info &quot;the emitted JAX entry of single precision took and refused the inputs of an extension&quot; lines
        @test lines[1:2] == [&quot;limit float32&quot;, &quot;counter int64&quot;]
        integer = &quot;refused: counter must be an integer, as the example given to the method&#39;s builder was&quot;
        @test lines[3:end] == [integer, integer,
            &quot;refused: limit must be a real number, as the example given to the method&#39;s builder was&quot;, &quot;taken&quot;]
        # JAX has integers of 32 bits unless \`jax_enable_x64\` is set, and the input has JAX&#39;s.
        @test packed_jax(python, jax_nuts_source(single), at, [&quot;dict(limit=0.5, counter=1.7)&quot;, &quot;dict(limit=1, counter=3)&quot;];
            x64=false) == [&quot;limit float32&quot;, &quot;counter int32&quot;, integer, &quot;taken&quot;]
    end

    # A flag, which the observer reads as a bare condition, so that no kernel takes it. Its type is that of
    # the example all the same: the Julia entries and the emitted JAX entry take a flag and refuse a number.
    with_flag = reactive_nuts_method(; value_and_gradient=ext_target(), float_type=Float32, observers=(gated_count,),
        inputs=(; enabled=true))
    @test R._input_type(with_flag.graph, :enabled) === Bool
    flagged(enabled) = reactive_nuts_prototypes(with_flag; args..., inputs=(; enabled))
    @test flagged(false).enabled === false
    for value in (1.5, 1)
        @test occursin(&quot;the input \`enabled\` of this method is a \`Bool\`, as the example given to its builder was, and the &quot; *
            &quot;value given here is a \`$(typeof(value))\`. An input whose example is a floating-point number takes a real &quot; *
            &quot;number, one whose example is an integer takes an integer, and one whose example is a flag takes \`true\` or &quot; *
            &quot;\`false\`&quot;, refused(() -&gt; flagged(value)))
        @test occursin(&quot;the input \`enabled\` of this method is a \`Bool\`&quot;,
            refused(() -&gt; reactive_nuts_state(with_flag; args..., inputs=(; enabled=value))))
    end
    # The flag decides what the observer counts.
    leaves(enabled) = begin
        local state
        state = reactive_nuts_state(with_flag; args..., inputs=(; enabled))
        run!(state, with_flag)
        read!(state, :gated_leaves), read!(state, :n_states)
    end
    counted, n_states = leaves(true)
    @test 0 &lt; counted == n_states
    @test first(leaves(false)) == 0
    @test R._jax_taken(:enabled, R._input_type(with_flag.graph, :enabled)) == &quot;_rk_added(\\&quot;enabled\\&quot;, enabled, \\&quot;b\\&quot;, 0, position)&quot;
    if isempty(python)
        @test_skip &quot;set RK_JAX_PYTHON to read what the emitted entry makes of a flag that an extension added&quot;
    else
        emitted = jax_nuts_source(with_flag)
        @test occursin(&quot;_rk_added(\\&quot;enabled\\&quot;, enabled, \\&quot;b\\&quot;, 0, position)&quot;, emitted)
        at = (; enabled=findfirst(==(:enabled), nuts_inputs(with_flag)) - 1)
        lines = packed_jax(python, emitted, at, [&quot;dict(enabled=1.5)&quot;, &quot;dict(enabled=1)&quot;, &quot;dict(enabled=False)&quot;];
            given=&quot;enabled=True&quot;)
        @info &quot;the emitted JAX entry of single precision took and refused a flag of an extension&quot; lines
        flag = &quot;refused: enabled must be a flag, as the example given to the method&#39;s builder was&quot;
        @test lines == [&quot;enabled bool&quot;, flag, flag, &quot;taken&quot;]
    end

    # C++, for which a method is closed: the record of inputs has the input at
    # the method&#39;s precision.
    closed = reactive_nuts_method(; value_and_gradient=TARGET, float_type=Float32,
        randomness=nuts_randomness(:injected_graph), observers=(error_count, tally), inputs=(; limit=0.5, counter=0))
    depth = 3
    position, control = Float32[0.3, -0.2, 0.5], Float32[0.8, 1.1, 0.6]
    logdensity, gradient = gaussian(position, control)
    key = (Float32[0.4, -0.7, 0.2], Bool[1, 0, 1], collect(range(0.05f0, 0.95f0; length=(1 &lt;&lt; depth) - 1)), Float32[0.3, 0.6, 0.2])
    header = nuts_cpp_header(closed; outputs=(nuts_outputs(closed)..., :exceeded, :total), key, position, logdensity,
        gradient, step_size=0.35f0, inverse_mass=Float32[0.9, 1.2, 0.7], control, max_depth=depth,
        divergence_threshold=1000f0, inputs=(; limit=0.25, counter=3))
    @test occursin(&quot;  float rk_limit;&quot;, header)
    @test occursin(&quot;  int64_t rk_counter;&quot;, header)
    @test !occursin(&quot;double rk_limit&quot;, header)
end

# ---- Case 2: another implicit step for Riemannian HMC ----------------------
#
# \`riemannian_hmc\` takes \`bindings\`: a binding named as an open routine of the
# method replaces it, here the implicit step \`generalized_leapfrog!\`. The
# replacement takes what the step takes, reads the phase point \`z\` and its
# arguments, and calls the step it replaces as \`next\`.

@kernel half_step!(z; step_size, max_iterations, tolerance) = begin
    half = step_size / 2
    return next(z; step_size=half, max_iterations, tolerance)
end
# A replacement that calls the standard step twice in a row is as valid, and its
# values are right. Scheduling it took 520 s here against 2 s, until the
# scheduler took together the paths that nothing later can tell apart (e8ba5b3,
# whose \`test/path_groups.jl\` bounds the work of the standard step twice). The
# test here holds the one-call form, which is what the manual shows.
#
#     next(z; step_size=half, max_iterations, tolerance) || return false
#     return next(z; step_size=half, max_iterations, tolerance)

# The text of \`half_step!\` again, in a module that has a function \`next\`.
module StepBesideNext
using ReactiveKernelMethods: @kernel
next(z; step_size, max_iterations, tolerance) = error(&quot;the \`next\` of the module was called&quot;)
@kernel halved_step!(z; step_size, max_iterations, tolerance) = begin
    half = step_size / 2
    return next(z; step_size=half, max_iterations, tolerance)
end
end

# Names an input of the method that the step is not given.
@kernel greedy_step!(z; step_size, max_iterations, tolerance) = begin
    return next(z; step_size=step_size / n_steps, max_iterations, tolerance)
end
# Writes a field of the phase point that the step it replaces does not write.
@kernel loud_step!(z; step_size, max_iterations, tolerance) = begin
    z.control = z.control
    return next(z; step_size, max_iterations, tolerance)
end
# Assign the name of an argument and lose the value. The second one computes it with \`next\`, which may keep what it is
# told, so the line before that one loses nothing.
@kernel forgetful_step!(z; step_size, max_iterations, tolerance) = begin
    converged = next(z; step_size, max_iterations, tolerance)
    step_size = step_size / 2
    return converged
end
@kernel mistaken_step!(z; step_size, max_iterations, tolerance) = begin
    step_size = step_size / 2
    step_size = next(z; step_size, max_iterations, tolerance)
    return true
end
# Dropping the assignment alone lets the trajectory continue even when the position solve failed.
@kernel unheeded_step!(z; step_size, max_iterations, tolerance) = begin
    step_size = step_size / 2
    next(z; step_size, max_iterations, tolerance)
    return true
end
# Keep the call and return its convergence flag. A failed position solve must stop the trajectory.
@kernel kept_step!(z; step_size, max_iterations, tolerance) = begin
    step_size = step_size / 2
    return next(z; step_size, max_iterations, tolerance)
end
# A line that gives another name its value too, and one whose right side is more than the call of \`next\`. Without
# either of them more than the lost value would be gone.
@kernel paired_step!(z; step_size, max_iterations, tolerance) = begin
    shorter, step_size = step_size / 2, 0.0
    return next(z; step_size=shorter, max_iterations, tolerance)
end
@kernel counted_step!(z; step_size, max_iterations, tolerance) = begin
    max_iterations = 2 * next(z; step_size, max_iterations, tolerance)
    return true
end

rm_joint(q, control) = (-dot(q, q) / 2, -q)
function rm_geometry(q, control)
    d = length(q)
    G = Matrix{eltype(q)}(I, d, d) + q * q&#39;
    dG = [(i == k) * q[j] + (j == k) * q[i] for i in 1:d, j in 1:d, k in 1:d]
    G, dG
end
plain_step(z; step_size, max_iterations, tolerance) = true

@testset &quot;case 2: a binding replaces the implicit step of Riemannian HMC&quot; begin
    start = (; position=[0.25, -0.5], noise=[0.5, 0.375], uniform=0.2)
    build(step_size, n_steps; kwargs...) = riemannian_hmc(rm_joint, rm_geometry; start..., step_size, n_steps,
        cached=rm_joint(start.position, ()), kwargs...)
    standard = build(0.125, 3)
    plain = run!(standard)
    # Without a binding the method is the one it was: the stored program.
    @test printed_forms(standard).program ==
        read(joinpath(SAMPLER_PROGRAMS, &quot;programs&quot;, &quot;riemannian.txt&quot;), String)
    seconds = @elapsed bound = build(0.125, 3; bindings=(; generalized_leapfrog! = half_step!))
    @info &quot;building Riemannian HMC with its step replaced by a binding&quot; seconds
    replaced = run!(bound)
    # Every step is the standard one at half the size.
    @test replaced == run!(build(0.0625, 3))
    @test replaced != plain
    @test replaced.forward_converged
    # \`next\` is the replaced step there, also in a module that has another function of that name.
    @test run!(build(0.125, 3; bindings=(; generalized_leapfrog! = StepBesideNext.halved_step!))) == replaced
    # Only an open routine is replaced, and by a routine.
    refusal(; kwargs...) = try
        build(0.125, 3; kwargs...)
        &quot;&quot;
    catch err
        sprint(showerror, err)
    end
    @test occursin(&quot;\`riemannian_hmc\` takes no binding \`integrate!\`: a binding replaces a routine of the method, &quot; *
        &quot;and those are \`generalized_leapfrog!\`&quot;, refusal(bindings=(; integrate! = half_step!)))
    @test occursin(&quot;the binding \`generalized_leapfrog!\` of \`riemannian_hmc\` is a \`typeof(&quot;,
        refusal(bindings=(; generalized_leapfrog! = plain_step)))
    # The replacement reads what the step is given, and nothing else of the method.
    text = refusal(bindings=(; generalized_leapfrog! = greedy_step!))
    @test occursin(&quot;the routine \`greedy_step!\`, bound in place of \`generalized_leapfrog!\`, names \`n_steps\`, which it does not take&quot;, text)
    @test occursin(&quot;A routine bound in place of another reads its arguments and what they hold, and calls the routine it replaces as \`next\`&quot;, text)
    # And it writes of the phase point what the step it replaces writes.
    @test occursin(&quot;the routine \`loud_step!\`, bound in place of \`generalized_leapfrog!\`, writes \`control\` in \`loud_step!\`, &quot; *
        &quot;which is not its own and which the routine it replaces does not write&quot;,
        refusal(bindings=(; generalized_leapfrog! = loud_step!)))
    # An argument that it assigns and loses is refused, with the line that loses it and what such a routine can do.
    # The words say to leave the assignment out where that loses nothing else. A call of \`next\` stays, and what it gives is
    # returned: \`kept_step!\` is that text, and \`unheeded_step!\` is the one that keeps the call alone.
    called = &quot;next(z; step_size, max_iterations, tolerance)&quot;
    for (step, name, argument, line, out) in (
            (forgetful_step!, &quot;forgetful_step!&quot;, &quot;step_size&quot;, &quot;step_size = step_size / 2&quot;, &quot;, or leave the assignment out.&quot;),
            (mistaken_step!, &quot;mistaken_step!&quot;, &quot;step_size&quot;, &quot;step_size = $called&quot;,
                &quot;, or leave the assignment out and return what the call gives, as in \`return $called\`.&quot;),
            (paired_step!, &quot;paired_step!&quot;, &quot;step_size&quot;, &quot;(shorter, step_size) = (step_size / 2, 0.0)&quot;, &quot;.&quot;),
            (counted_step!, &quot;counted_step!&quot;, &quot;max_iterations&quot;, &quot;max_iterations = 2 * $called&quot;, &quot;.&quot;))
        text = refusal(bindings=(; generalized_leapfrog! = step))
        @test startswith(text, &quot;ArgumentError: \`$name\` assigns \`$argument\`, the name of one of its arguments, in \`$line\`, and &quot; *
            &quot;nothing else in it reads \`$argument\` after that&quot;)
        @test endswith(text, &quot;Read \`$argument\` after that line, in the call of \`next\` or in what the routine returns$out&quot;)
    end
    # A failed solve can leave a new position whose gradient the step has yet to ask for.
    @test_throws r&quot;Whether result 2 of the binding \`value_and_gradient\` is current depends on the incoming path at .*In the compiled method.*\`gradient\`&quot; build(0.125, 3;
        bindings=(; generalized_leapfrog! = unheeded_step!))
    # Reassigning the argument and returning the step&#39;s result gives the same half step.
    @test run!(build(0.125, 3; bindings=(; generalized_leapfrog! = kept_step!))) == replaced
end

# ---- Case 3: another step-size rule for the warm-up ------------------------
#
# The warm-up&#39;s chain holds its step-size rule, \`da = dual_averaging(; target)\`.
# \`warmuphmc_method(...; step_size_rule)\` has another state held in its place.
# What the chain uses of the rule is the promise \`_STEP_SIZE_RULE\`: the input
# \`target\`, the updates \`restart!(step_size)\` and \`fit!(acceptance)\`, and the
# values \`step\` and \`average\`. The prototype carries the rule&#39;s other inputs
# under the rule&#39;s own names, from \`step_size_start\`.

# Dual averaging again, word for word, under other names.
@kernel renamed_averaging(centre, count, error, log_now, log_kept; target,
        gamma=oftype(target, 0.05), t0=10, kappa=oftype(target, 0.75)) = begin
    step = exp(log_now)
    average = exp(ifelse(count == 0, log_now, log_kept))
    restart!(step_size) = begin
        centre = log(oftype(step_size, 10)) + log(step_size)
        count = 0
        error = zero(step_size)
        t = oftype(error, count)
        log_now = log(step_size)
        log_kept = zero(step_size)
    end
    fit!(acceptance) = begin
        count += 1
        t = oftype(error, count)
        error += (target - acceptance - error) / (t + t0)
        log_now = centre - sqrt(t) / gamma * error
        log_kept += t^(-kappa) * (log_now - log_kept)
    end
end

# A rule of another kind: it keeps the step size it was started from, and
# counts the acceptance rates it was told.
@kernel kept_step(log_step, told; target) = begin
    step = exp(log_step)
    average = exp(log_step)
    restart!(step_size) = begin
        log_step = log(step_size)
    end
    fit!(acceptance) = begin
        told += 1
    end
end

# A caller&#39;s rule that holds the package&#39;s dual averaging in its own text and adds nothing to it. The five
# values that the chain carries for the rule are what the state it holds keeps its values in. The rule
# gives its two values from those five, in the words of the package&#39;s rule.
@kernel holds_averaging(mu, m, hbar, log_step, log_step_bar; target) = begin
    inner = dual_averaging(mu, m, hbar, log_step, log_step_bar; target)
    step = exp(log_step)
    average = exp(ifelse(m == 0, log_step, log_step_bar))
    restart!(step_size) = begin
        restart!(inner, step_size)
    end
    fit!(acceptance) = begin
        fit!(inner, acceptance)
    end
end
# \`kept_step\` once more, with a dual averaging in its text that it gives nothing to keep its values in.
@kernel holds_bare_averaging(log_step, told; target) = begin
    inner = dual_averaging(; target)
    step = exp(log_step)
    average = exp(log_step)
    restart!(step_size) = begin
        log_step = log(step_size)
    end
    fit!(acceptance) = begin
        told += 1
    end
end
# \`holds_averaging\` with dual averaging held twice in the same five values. The second would be the first,
# written once more: two steps of the averaging for each acceptance rate.
@kernel averages_twice(mu, m, hbar, log_step, log_step_bar; target) = begin
    inner = dual_averaging(mu, m, hbar, log_step, log_step_bar; target)
    again = dual_averaging(mu, m, hbar, log_step, log_step_bar; target)
    step = exp(log_step)
    average = exp(ifelse(m == 0, log_step, log_step_bar))
    restart!(step_size) = begin
        restart!(inner, step_size)
    end
    fit!(acceptance) = begin
        fit!(inner, acceptance)
        fit!(again, acceptance)
    end
end
# A state with nothing of its own: no field, no state in it, and its one input is given where it is held.
# Its update writes what it was given.
@kernel resets(x) = begin
    clear!() = begin
        x = zero(x)
    end
end
# A rule that gives such a state the target, which the chain gave the rule to read.
@kernel rule_resets_target(log_step; target) = begin
    inner = resets(target)
    step = exp(log_step)
    average = exp(log_step)
    restart!(step_size) = begin
        log_step = log(step_size)
    end
    fit!(acceptance) = begin
        clear!(inner)
    end
end
# The same by a name that an equation of the state gives the target.
@kernel resets_by_name(whole) = begin
    pack = (; t=whole.target)
    clear!() = begin
        pack.t = zero(pack.t)
    end
end
@kernel rule_resets_by_name(log_step; target) = begin
    inner = resets_by_name(__self__)
    step = exp(log_step)
    average = exp(log_step)
    restart!(step_size) = begin
        log_step = log(step_size)
    end
    fit!(acceptance) = begin
        clear!(inner)
    end
end
# \`holds_averaging\` with a second state, which has nothing of its own and is given \`inner.t\`: a value that
# the dual averaging keeps as its own, and none of the five that the rule gave it. The chain&#39;s check of
# the rule&#39;s \`fit!\` passes the write, since what a state holds is among the values that the rule&#39;s updates
# write. The check of the second state&#39;s own update is the only one that refuses it.
@kernel rule_clears_anothers(mu, m, hbar, log_step, log_step_bar; target) = begin
    inner = dual_averaging(mu, m, hbar, log_step, log_step_bar; target)
    other = resets(inner.t)
    step = exp(log_step)
    average = exp(ifelse(m == 0, log_step, log_step_bar))
    restart!(step_size) = begin
        restart!(inner, step_size)
    end
    fit!(acceptance) = begin
        clear!(other)
        fit!(inner, acceptance)
    end
end
# A state whose update assigns to what it is told.
@kernel clears_told() = begin
    clear!(x) = begin
        x = zero(x)
        cleared = 1
    end
end
# The same rule with a second state that is given nothing where it is held. Its update is told \`inner.t\`
# where the rule calls it, and assigns the name it is told.
@kernel rule_clears_told(mu, m, hbar, log_step, log_step_bar; target) = begin
    inner = dual_averaging(mu, m, hbar, log_step, log_step_bar; target)
    cleaner = clears_told()
    step = exp(log_step)
    average = exp(ifelse(m == 0, log_step, log_step_bar))
    restart!(step_size) = begin
        restart!(inner, step_size)
    end
    fit!(acceptance) = begin
        clear!(cleaner, inner.t)
        fit!(inner, acceptance)
    end
end

@kernel rule_without_fit(log_step; target) = begin
    step = exp(log_step)
    average = exp(log_step)
    restart!(step_size) = begin
        log_step = log(step_size)
    end
end
@kernel rule_without_restart(log_step; target) = begin
    step = exp(log_step)
    average = exp(log_step)
    fit!(acceptance) = begin
        log_step += acceptance - target
    end
end
@kernel rule_without_step(log_step; target) = begin
    average = exp(log_step)
    restart!(step_size) = begin
        log_step = log(step_size)
    end
    fit!(acceptance) = begin
        log_step += acceptance - target
    end
end
@kernel rule_without_average(log_step; target) = begin
    step = exp(log_step)
    restart!(step_size) = begin
        log_step = log(step_size)
    end
    fit!(acceptance) = begin
        log_step += acceptance - target
    end
end
@kernel rule_without_target(log_step) = begin
    step = exp(log_step)
    average = exp(log_step)
    restart!(step_size) = begin
        log_step = log(step_size)
    end
    fit!(acceptance) = begin
        log_step += acceptance
    end
end
# Dual averaging once more, word for word and under its own names. Bound
# through the door it gives the standard method. The copy follows the text of
# the package&#39;s state (\`dual_averaging\`, src/adaptation.jl): where that text
# changes, this one changes with it, or the two methods are two texts.
@kernel averaging_copy(mu, m, hbar, log_step, log_step_bar; target,
        gamma=oftype(target, 0.05), t0=10, kappa=oftype(target, 0.75)) = begin
    step = exp(log_step)
    average = exp(ifelse(m == 0, log_step, log_step_bar))
    restart!(step_size) = begin
        (; mu, m, hbar, log_step, log_step_bar) = dual_averaging_restart(step_size)
        t = oftype(hbar, m)
    end
    fit!(acceptance) = begin
        (; m, hbar, log_step, log_step_bar) = dual_averaging_update(
            (; mu = mu, m = m, hbar = hbar, log_step = log_step, log_step_bar = log_step_bar),
            acceptance, target, gamma, t0, kappa)
        t = oftype(hbar, m)
    end
    fit_used!(acceptance) = begin
        (; m, hbar, log_step, log_step_bar) = dual_averaging_update_used(
            (; mu = mu, m = m, hbar = hbar, log_step = log_step, log_step_bar = log_step_bar),
            acceptance, target, gamma, t0, kappa)
        t = oftype(hbar, m)
    end
end

# A rule that reads what the chain offers a rule: the number of the transition
# since the last restart and the number of restarts. Its header names them.
@kernel windowed_step(log_step, seen, window; target, epoch_transitions, restarts) = begin
    step = exp(log_step)
    average = exp(log_step)
    restart!(step_size) = begin
        log_step = log(step_size)
        window = restarts
    end
    fit!(acceptance) = begin
        seen = epoch_transitions
    end
end

# Notes what the chain&#39;s two counts are in a \`restart!\`, and in the first \`fit!\` behind it.
@kernel notes_restarts(log_step, told_restarts, told_before, told_first; target, epoch_transitions, restarts) = begin
    step = exp(log_step)
    average = exp(log_step)
    restart!(step_size) = begin
        log_step = log(step_size)
        told_restarts = restarts
        told_before = epoch_transitions
        told_first = 0
    end
    fit!(acceptance) = begin
        if told_first == 0
            told_first = epoch_transitions
        end
    end
end

# A rule that takes its two numbers out of a record by their names, and keeps the same step beside it from the fields.
@kernel rule_by_names(log_step, told; target) = begin
    step = exp(log_step)
    average = exp(log_step)
    restart!(step_size) = begin
        log_step = log(step_size)
        by_field = log(step_size)
    end
    fit!(acceptance) = begin
        pair = (; excess=acceptance - target, weight=1 / (10 + told))
        (; excess, weight) = pair
        log_step = log_step + weight * excess
        by_field = by_field + pair.weight * pair.excess
        told += 1
    end
end

# The receiver gives a rule no more than a name does.
@kernel rule_reads_self(log_step; target) = begin
    step = exp(log_step)
    average = exp(log_step)
    restart!(step_size) = begin
        log_step = log(step_size)
    end
    fit!(acceptance) = begin
        log_step += self.phase
    end
end
# A rule writes its own values and not what it is told: here the acceptance
# rate, which is the chain&#39;s.
@kernel rule_that_overwrites(log_step; target) = begin
    step = exp(log_step)
    average = exp(log_step)
    restart!(step_size) = begin
        log_step = log(step_size)
    end
    fit!(acceptance) = begin
        acceptance = zero(acceptance)
        log_step += acceptance
    end
end
# A rule that tells an update of its own a value of its own, and the update assigns the name it is told.
@kernel rule_that_loses(log_step; target) = begin
    step = exp(log_step)
    average = exp(log_step)
    restart!(step_size) = begin
        log_step = log(step_size)
    end
    raise!(told) = begin
        told = told + 1
    end
    fit!(acceptance) = begin
        raise!(log_step)
    end
end
# \`phase\` is a value of the chain, which no rule is given.
@kernel rule_that_peeks(log_step; target) = begin
    step = exp(log_step)
    average = exp(log_step)
    restart!(step_size) = begin
        log_step = log(step_size)
    end
    fit!(acceptance) = begin
        log_step += phase
    end
end

@testset &quot;case 3: the warm-up holds another step-size rule&quot; begin
    unit = BlackBoxKernel(:value_and_gradient; native=NativeBinding(ext_gaussian))
    small = (; n_draws=8, n_evaluations=48, recording_target=8, max_tree_depth=3, segment_evaluations=8, segment_length=8)
    refusal(f) = try
        f()
        &quot;&quot;
    catch err
        sprint(showerror, err)
    end
    # The slots follow the rule: its own names, and no written list.
    standard = warmuphmc_prototype(Float64, 2; small...)
    renamed_start = (; gamma=0.05, kappa=0.75, t0=10, centre=0.0, count=0, error=0.0, log_now=0.0, log_kept=0.0)
    renamed = warmuphmc_prototype(Float64, 2; small..., step_size_rule=renamed_averaging, step_size_start=renamed_start)
    @test filter(startswith(&quot;da_&quot;) ∘ String, keys(standard)) ==
        (:da_gamma, :da_kappa, :da_t0, :da_mu, :da_m, :da_hbar, :da_log_step, :da_log_step_bar)
    @test filter(startswith(&quot;da_&quot;) ∘ String, keys(renamed)) ==
        (:da_gamma, :da_kappa, :da_t0, :da_centre, :da_count, :da_error, :da_log_now, :da_log_kept)
    # Everything else of the prototype is as it was (\`isequal\`: it holds NaN).
    @test isequal(Base.structdiff(standard, NamedTuple{filter(startswith(&quot;da_&quot;) ∘ String, keys(standard))}),
        Base.structdiff(renamed, NamedTuple{filter(startswith(&quot;da_&quot;) ∘ String, keys(renamed))}))

    # Both prototypes start with zero completed updates and keep the field order.
    @test NamedTuple{filter(startswith(&quot;da_&quot;) ∘ String, keys(standard))}(standard) ===
        (; da_gamma=0.05, da_kappa=0.75, da_t0=10, da_mu=0.0, da_m=0, da_hbar=0.0, da_log_step=0.0, da_log_step_bar=0.0)
    @test keys(standard)[findfirst(==(:target_acceptance), keys(standard)) + 1] === :da_gamma
    dense = fixed_dense_prototype(Float64, 2)
    @test NamedTuple{filter(startswith(&quot;da_&quot;) ∘ String, keys(dense))}(dense) ===
        (; da_mu=0.0, da_m=0, da_hbar=0.0, da_log_step=0.0, da_log_step_bar=0.0)
    # A start given for the standard rule changes values and no name.
    shifted = warmuphmc_prototype(Float64, 2; small..., step_size_start=(; log_step=0.5))
    @test keys(shifted) == keys(standard) &amp;&amp; shifted.da_log_step == 0.5 &amp;&amp; shifted.da_gamma === standard.da_gamma

    rounds(prototype, n; kwargs...) = begin
        method = warmuphmc_method(; value_and_gradient=unit, prototype, kwargs...)
        state = warmuphmc_state(method, prototype; key=UInt64(11), position=[0.3, -0.2], inverse_mass=ones(2))
        steps = Float64[]
        for _ in 1:n
            R._run!(state, method.method.body)
            push!(steps, read!(state, :step_size))
        end
        (; steps, state, method)
    end
    plain = rounds(standard, 60)
    again = rounds(renamed, 60; step_size_rule=renamed_averaging)
    # The same arithmetic in the same order: the same step sizes, round by round.
    @test again.steps == plain.steps
    @test length(unique(plain.steps)) &gt; 3
    @test read!(again.state, :da_count) == read!(plain.state, :da_m) &gt; 1

    # An observer leaves the warm-up as it is: the same step sizes round by
    # round, and the same point after them. It counts the leaves of the tree
    # that is under way. Its field is among what a chain keeps between rounds.
    watched = rounds(standard, 60; observers=(leaf_count,))
    @test watched.steps == plain.steps
    @test read!(watched.state, :position) == read!(plain.state, :position)
    @test read!(watched.state, :visited) == read!(watched.state, :n_states) &gt; 0
    @test :visited in warmuphmc_carried(watched.method) &amp;&amp; :visited ∉ warmuphmc_carried(plain.method)
    # The standard chain&#39;s own values are none of these: it carries what its rounds read.
    @test isempty(plain.method.extension_fields)

    kept_prototype = warmuphmc_prototype(Float64, 2; small..., step_size_rule=kept_step,
        step_size_start=(; log_step=0.0, told=0))
    kept = rounds(kept_prototype, 60; step_size_rule=kept_step)
    @test read!(kept.state, :da_told) == read!(plain.state, :da_m)
    @test kept.steps != plain.steps

    # A rule may hold a state in its own text, also the package&#39;s \`dual_averaging\`, and give it the rule&#39;s own
    # values to keep. What the builder bound under that name is the rule, and it stands for the chain&#39;s
    # \`dual_averaging\` only: in the rule&#39;s text the name is the package&#39;s state. So this rule is dual averaging
    # with the same arithmetic in the same order, and gives the standard&#39;s step sizes round by round.
    holding = warmuphmc_prototype(Float64, 2; small..., step_size_rule=holds_averaging,
        step_size_start=(; mu=0.0, m=0, hbar=0.0, log_step=0.0, log_step_bar=0.0))
    @test Set(filter(startswith(&quot;da_&quot;) ∘ String, keys(holding))) == Set((:da_mu, :da_m, :da_hbar, :da_log_step, :da_log_step_bar))
    held = rounds(holding, 60; step_size_rule=holds_averaging)
    @test held.steps == plain.steps
    @test read!(held.state, :da_m) == read!(plain.state, :da_m) &gt; 1
    @test read!(held.state, :da_log_step_bar) == read!(plain.state, :da_log_step_bar)
    # A state that a rule holds is given what it keeps, by the rule: the chain carries nothing under the
    # name of its slot. The refusal names the first input of the package&#39;s state, not one of the rule&#39;s.
    bare = warmuphmc_prototype(Float64, 2; small..., step_size_rule=holds_bare_averaging,
        step_size_start=(; log_step=0.0, told=0))
    @test occursin(&quot;inner has no value for its input mu; pass it, or give it a default: the state \`holds_bare_averaging\`, &quot; *
        &quot;held in place of \`dual_averaging\`, gives a state that it holds every value which the state keeps. That is a &quot; *
        &quot;name of its own header or a field that its own text assigns, as in \`inner = dual_averaging(; mu)\`&quot;,
        refusal(() -&gt; warmuphmc_method(; value_and_gradient=unit, prototype=bare, step_size_rule=holds_bare_averaging)))
    # Two states that a rule holds do not write the same value of the rule&#39;s. The prototype is that of
    # \`holds_averaging\`, and the refusal comes where the second state&#39;s update is called.
    @test occursin(r&quot;\`averages_twice\`, held in place of \`dual_averaging\`, gives \`\\w+\` to two states that it holds, \`inner\` and \`again\`&quot;,
        refusal(() -&gt; warmuphmc_method(; value_and_gradient=unit, prototype=holding, step_size_rule=averages_twice)))

    # The standard rule&#39;s own text, bound through the door, is the standard
    # method: the same prototype and the same text, character for character.
    copied = warmuphmc_prototype(Float64, 2; small..., step_size_rule=averaging_copy,
        step_size_start=(; gamma=0.05, kappa=0.75, t0=10, mu=0.0, m=0, hbar=0.0, log_step=0.0, log_step_bar=0.0))
    @test isequal(copied, standard) &amp;&amp; keys(copied) == keys(standard)
    @test method_text(warmuphmc_method(; value_and_gradient=unit, prototype=copied, step_size_rule=averaging_copy).method) ==
        method_text(plain.method.method)

    # What the chain offers a rule is given to a header that names it, and is
    # not carried for the rule.
    windowed_prototype = warmuphmc_prototype(Float64, 2; small..., step_size_rule=windowed_step,
        step_size_start=(; log_step=0.0, seen=-1, window=-1))
    @test filter(startswith(&quot;da_&quot;) ∘ String, keys(windowed_prototype)) == (:da_log_step, :da_seen, :da_window)
    windowed = rounds(windowed_prototype, 60; step_size_rule=windowed_step)
    @test windowed.steps == kept.steps
    # The last \`fit!\` saw the number of its transition. The rule was started once, after the search, which is
    # no restart. Windows have closed since, and none of them restarted the chain: that changes neither count.
    @test 0 &lt; read!(windowed.state, :da_seen) &lt; read!(windowed.state, :epoch_transitions)
    @test read!(windowed.state, :da_window) == read!(windowed.state, :restarts) == 0 &lt; read!(windowed.state, :window_index)
    # A chain that restarts at the end of every window. In a \`restart!\` the number of restarts has that one, and
    # the number of transitions is still the count before it; the first \`fit!\` behind it is told 1.
    noted = rounds(warmuphmc_prototype(Float64, 2; small..., variance_cond_target=1.0, step_size_rule=notes_restarts,
        step_size_start=(; log_step=0.0, told_restarts=-1, told_before=-1, told_first=-1)), 60; step_size_rule=notes_restarts)
    @test read!(noted.state, :da_told_restarts) == read!(noted.state, :restarts) == read!(noted.state, :window_index) &gt; 0
    @test read!(noted.state, :da_told_before) &gt; 1
    @test read!(noted.state, :da_told_first) == 1

    # The names by which a rule takes a record apart are its own fields, as with a line for each of them.
    named_prototype = warmuphmc_prototype(Float64, 2; small..., step_size_rule=rule_by_names,
        step_size_start=(; log_step=0.0, told=0))
    named = rounds(named_prototype, 60; step_size_rule=rule_by_names)
    @test read!(named.state, :da_told) &gt; 1 &amp;&amp; length(unique(named.steps)) &gt; 3
    @test read!(named.state, :da_log_step) == read!(named.state, :da_by_field)
    @test read!(named.state, :da_weight) == 1 / (9 + read!(named.state, :da_told))
    @test issubset((:da_excess, :da_weight), warmuphmc_carried(named.method))

    # What is refused, each with its message.
    @test occursin(&quot;the step-size rule \`rule_without_fit\` has no update \`fit!\`, which the state holding it calls; &quot; *
        &quot;its updates are (:restart!,)&quot;,
        refusal(() -&gt; warmuphmc_prototype(Float64, 2; small..., step_size_rule=rule_without_fit)))
    # The chain uses all of what the page lists, so a rule that lacks any other part is refused as well.
    for (rule, said) in (
            rule_without_target =&gt; &quot;\`rule_without_target\` takes no input \`target\`, which the state holding it gives&quot;,
            rule_without_restart =&gt; &quot;\`rule_without_restart\` has no update \`restart!\`, which the state holding it calls&quot;,
            rule_without_step =&gt; &quot;\`rule_without_step\` gives no value \`step\`, which the state holding it reads&quot;,
            rule_without_average =&gt; &quot;\`rule_without_average\` gives no value \`average\`, which the state holding it reads&quot;)
        @test occursin(&quot;the step-size rule &quot; * said, refusal(() -&gt; warmuphmc_prototype(Float64, 2; small..., step_size_rule=rule)))
    end
    @test occursin(&quot;the start of \`kept_step\` has no value for its input \`log_step\`; give one for each of (:log_step, :told)&quot;,
        refusal(() -&gt; warmuphmc_prototype(Float64, 2; small..., step_size_rule=kept_step)))
    @test occursin(&quot;the start of \`kept_step\` names \`target\`, which is no input of it that its holder carries; those are (:log_step, :told)&quot;,
        refusal(() -&gt; warmuphmc_prototype(Float64, 2; small..., step_size_rule=kept_step, step_size_start=(; target=0.8))))
    # (The standard prototype has a \`da_log_step\`, which is dual averaging&#39;s.)
    @test occursin(&quot;the prototype has no \`da_told\`, which the step-size rule \`kept_step\` carries&quot;,
        refusal(() -&gt; warmuphmc_method(; value_and_gradient=unit, prototype=standard, step_size_rule=kept_step)))
    @test occursin(&quot;the step-size rule is a \`typeof(&quot;,
        refusal(() -&gt; warmuphmc_method(; value_and_gradient=unit, prototype=standard, step_size_rule=exp)))
    peeking = warmuphmc_prototype(Float64, 2; small..., step_size_rule=rule_that_peeks, step_size_start=(; log_step=0.0))
    @test occursin(&quot;the state \`rule_that_peeks\`, held in place of \`dual_averaging\`, names \`phase\`, which it does not take: &quot; *
        &quot;\`phase\` belongs to \`_whmc_chain\`&quot;,
        refusal(() -&gt; warmuphmc_method(; value_and_gradient=unit, prototype=peeking, step_size_rule=rule_that_peeks)))
    @test occursin(&quot;the state \`rule_reads_self\`, held in place of \`dual_averaging\`, names \`phase\`, which it does not take&quot;,
        refusal(() -&gt; warmuphmc_method(; value_and_gradient=unit, prototype=peeking, step_size_rule=rule_reads_self)))
    @test occursin(&quot;the state \`rule_that_overwrites\`, held in place of \`dual_averaging\`, writes \`acceptance_rate\` in its &quot; *
        &quot;update \`fit!\`, which is not its own&quot;,
        refusal(() -&gt; warmuphmc_method(; value_and_gradient=unit, prototype=peeking, step_size_rule=rule_that_overwrites)))
    # An update that is told a value of the rule&#39;s own writes nothing that is not the rule&#39;s, and what it
    # assigns is its copy of the value: the refusal is the one that any other text meets.
    @test startswith(refusal(() -&gt; warmuphmc_method(; value_and_gradient=unit, prototype=peeking, step_size_rule=rule_that_loses)),
        &quot;ArgumentError: \`raise!\` assigns \`told\`, the name of one of its arguments, in \`told = told + 1\`, and nothing else in &quot; *
        &quot;it reads \`told\` after that&quot;)
    # Nor through a state that the rule holds and that has nothing of its own. The check of that state&#39;s
    # update has no slot of the state&#39;s to compare with, and the write of the target is refused all the same.
    @test occursin(r&quot;writes \`target_acceptance\` in its update \`\\w+!\`, which is not its own&quot;,
        refusal(() -&gt; warmuphmc_method(; value_and_gradient=unit, prototype=peeking, step_size_rule=rule_resets_target)))
    @test occursin(r&quot;writes \`target_acceptance\` in its update \`\\w+!\`, which is not its own&quot;,
        refusal(() -&gt; warmuphmc_method(; value_and_gradient=unit, prototype=peeking, step_size_rule=rule_resets_by_name)))
    # Nor does it write what another state of the same rule keeps as its own. The chain&#39;s check of the rule&#39;s
    # \`fit!\` passes that write, and the check of the held state&#39;s update refuses by itself: the refusal names
    # that state and not the rule. The prototype is that of \`holds_averaging\`, which has the same header.
    @test occursin(r&quot;the state \`resets\`, which \`rule_clears_anothers\` holds, writes \`\\w*inner_t\` in its update \`clear!\`, which is not its own&quot;,
        refusal(() -&gt; warmuphmc_method(; value_and_gradient=unit, prototype=holding, step_size_rule=rule_clears_anothers)))
    # The same where the second state&#39;s update is told \`inner.t\` at the call and assigns the name it is told.
    @test occursin(r&quot;the state \`clears_told\`, which \`rule_clears_told\` holds, writes \`\\w*inner_t\` in its update \`clear!\`, which is not its own&quot;,
        refusal(() -&gt; warmuphmc_method(; value_and_gradient=unit, prototype=holding, step_size_rule=rule_clears_told)))
    # A prototype is the one of the rule that the method gets, also for the standard rule.
    @test occursin(&quot;the prototype has no \`da_mu\`, which the step-size rule \`dual_averaging\` carries&quot;,
        refusal(() -&gt; warmuphmc_method(; value_and_gradient=unit, prototype=kept_prototype)))
    @test occursin(&quot;the prototype has \`da_told\`, which the step-size rule \`dual_averaging\` does not carry: &quot; *
        &quot;it was built for another step-size rule&quot;,
        refusal(() -&gt; warmuphmc_method(; value_and_gradient=unit, prototype=merge(standard, (; da_told=0)))))
end

# Deliberately disagree with the step given to restart! and keep the two
# fitted values distinct. A log round trip also changes 0.001 in Float64.
@kernel restart_proposal(supplied, fits; target) = begin
    step = ifelse(fits == 0, 2 * supplied, 0.125)
    average = ifelse(fits == 0, supplied, 0.001)
    restart!(step_size) = begin
        supplied = step_size
        fits = 0
    end
    fit!(acceptance) = begin
        fits += 1
    end
end

@testset &quot;the first step of an adapting epoch belongs to the chain&quot; begin
    unit = BlackBoxKernel(:value_and_gradient; native=NativeBinding(ext_gaussian))
    prototype = warmuphmc_prototype(Float64, 2; n_draws=8, recording_target=8,
        max_tree_depth=1, segment_evaluations=1, segment_length=1,
        n_evaluations=2, variance_cond_target=1.0, stepsize_adaptation_limit=3,
        step_size_rule=restart_proposal, step_size_start=(; supplied=0.0, fits=0))
    method = warmuphmc_method(; value_and_gradient=unit, prototype,
        step_size_rule=restart_proposal, observers=(step_watch,))
    state = warmuphmc_state(method, prototype; key=UInt64(11), position=[0.3, -0.2], inverse_mass=ones(2))
    advance!() = R._run!(state, method.method.body)

    # Each round completes one transition. The first budget forces a
    # restart after two fits, before the adaptation limit.
    advance!()
    advance!()
    supplied = read!(state, :da_supplied)
    @test read!(state, :step_size) === supplied
    @test supplied === 0.001
    @test read!(state, :restarts) == 1
    @test read!(state, :epoch_transitions) == read!(state, :da_fits) == 0

    # At depth one step_watch records the step taken at the only leaf.
    advance!()
    @test read!(state, :reach) === supplied
    @test read!(state, :epoch_transitions) == read!(state, :da_fits) == 1
    @test read!(state, :step_size) === 0.125

    # The next budget is four. Transition three freezes the fitted average.
    advance!()
    advance!()
    @test read!(state, :restarts) == 1
    @test read!(state, :epoch_transitions) == 3
    @test read!(state, :da_fits) == 2
    @test read!(state, :step_size) === 0.001
end

# ---- An input of an extension&#39;s own for a state that it holds ----------------
#
# It is given where the state is held, under the name that the extension&#39;s
# header has for it, and it is read there as any name of the text. It is not
# given under the name of the state&#39;s slot.

# A state that reads a limit and keeps what its last check found.
@kernel gated(limit) = begin
    check!(x) = begin
        over = x &gt; limit
    end
end
@kernel gives_limit(limit) = begin
    gate = gated(; limit)
    observe_initial!(; z) = begin
        error_size = zero(z.energy)
        check!(gate, error_size)
    end
    observe_leaf!(; energy_error) = begin
        error_size = abs(energy_error)
        check!(gate, error_size)
    end
end
# The limit under the name of the slot, \`gate_limit\`.
@kernel carries_slot(gate_limit) = begin
    gate = gated()
    observe_initial!(; z) = begin
        error_size = zero(z.energy)
        check!(gate, error_size)
    end
    observe_leaf!(; energy_error) = begin
        error_size = abs(energy_error)
        check!(gate, error_size)
    end
end

# \`nuts_segment_method\` has a keyword of the same name that takes another thing, a pure kernel.
@testset &quot;a segment refuses the warm-up&#39;s kind of step-size rule in the package&#39;s words&quot; begin
    said(f) = try
        f()
        &quot;built&quot;
    catch err
        err isa ArgumentError ? sprint(showerror, err) : &quot;a $(typeof(err))&quot;
    end
    text = said(() -&gt; nuts_segment_method(; value_and_gradient=ext_target(), step_size_rule=kept_step))
    @test occursin(&quot;the \`step_size_rule\` of \`nuts_segment_method\` is a \`PureKernel\` that the segment calls after &quot; *
        &quot;every transition, as \`dual_averaging_rule(float_type)\` is, and got the state \`kept_step\`&quot;, text)
    @test occursin(&quot;is the step-size rule of \`warmuphmc_method\` and \`warmuphmc_prototype\`&quot;, text)
    # The type of a state is no public name, and the refusal does not print it.
    @test !occursin(&quot;_KernelState&quot;, text)
    text = said(() -&gt; nuts_segment_method(; value_and_gradient=ext_target(), step_size_rule=:dual_averaging))
    @test occursin(&quot;as \`dual_averaging_rule(float_type)\` is, and got a \`Symbol\`&quot;, text)
    # The rule that the keyword takes is taken as before.
    @test said(() -&gt; nuts_segment_method(; value_and_gradient=ext_target(), step_size_rule=dual_averaging_rule(Float64))) == &quot;built&quot;
end

@testset &quot;an input of an extension&#39;s own reaches a state that it holds where it is given&quot; begin
    target = ext_target()
    given = reactive_nuts_method(; value_and_gradient=target, record_leaves=true, observers=(gives_limit,),
        inputs=(; limit=0.5))
    # What the held state keeps after a transition is its check of the leaf that was observed last. The
    # limit does not move the trajectory, so a limit below that leaf&#39;s value and one above it tell
    # whether the value that the caller gave reached the state.
    function checked(limit)
        state = reactive_nuts_state(given; EXT_ARGS..., inputs=(; limit))
        run!(state, given)
        n = read!(state, :n_states)
        (; n, size=read!(state, :error_size), sizes=abs.(read!(state, :energy_errors)[2:n + 1]), over=read!(state, :gate_over))
    end
    first_run = checked(0.5)
    @test first_run.n &gt; 1
    @test first_run.size &gt; 0
    @test first_run.size == first_run.sizes[end]
    below, above = checked(first_run.size / 2), checked(2 * first_run.size)
    @test below.size == first_run.size == above.size
    # The state keeps its value under the name of its slot.
    @test below.over == true
    @test above.over == false

    text = try
        reactive_nuts_method(; value_and_gradient=target, observers=(carries_slot,), inputs=(; gate_limit=0.5))
        &quot;&quot;
    catch err
        sprint(showerror, err)
    end
    @test occursin(&quot;\`inputs\` gives an example of \`gate_limit\`, which is the name under which \`gate\` would keep its &quot; *
        &quot;input \`limit\`: a state that the observer \`carries_slot\` holds&quot;, text)
    @test occursin(&quot;Take it in the header under a name of its own, as in \`@kernel carries_slot(limit) = begin ... end\`, &quot; *
        &quot;and pass it there, as in \`gate = gated(; limit)\`&quot;, text)
end

# ---- An input that only an equation of the extension reads -------------------
#
# It is read at entry where that equation&#39;s value is asked for. The form&#39;s own
# entry need not take it, and an entry made for other outputs does. So a value
# given for it is kept among the prototypes, where such an entry finds it.
@kernel scaled(limit) = begin
    doubled = 2 * limit
    observe_initial!() = begin
        leaves_met = 0
    end
    observe_leaf!() = begin
        leaves_met += 1
    end
end

@testset &quot;an input that only an equation reads is taken by the entry that asks for the equation&#39;s value&quot; begin
    method = reactive_nuts_method(; value_and_gradient=ext_target(), observers=(scaled,), inputs=(; limit=0.5))
    q = EXT_ARGS.position
    # Without that output: the value is kept and not refused, and the interpreter gives the equation&#39;s value.
    prototypes = reactive_nuts_prototypes(method; EXT_ARGS..., logdensity=first(ext_gaussian(q, ())), gradient=-q,
        inputs=(; limit=0.25))
    @test prototypes.limit == 0.25
    state = reactive_nuts_state(method; EXT_ARGS..., inputs=(; limit=0.25))
    run!(state, method)
    @test read!(state, :leaves_met) == read!(state, :n_states) &gt; 1
    @test read!(state, :doubled) == 0.5
    # The entry made for the equation&#39;s value takes the input and finds its value among the prototypes.
    # \`valid\` names it whether or not the list of the form&#39;s own entry has it.
    outputs = (nuts_outputs(method)..., :doubled)
    inputs = Tuple(unique!(Symbol[nuts_inputs(method)..., :limit]))
    native = prepare_julia(check_program(resolve_method(method; valid=inputs, outputs)), prototypes; gradient=:eval)
    destinations = map(name -&gt; prototypes[name] isa AbstractArray ? similar(prototypes[name]) : nothing, outputs)
    oracle!(gradient, q, control) = (gradient .= .-q; -dot(q, q) / 2)
    result = NamedTuple{outputs}(transition!(native, destinations, oracle!; inputs=Tuple(NamedTuple{inputs}(prototypes))))
    @test result.n_states &gt; 1
    @test result.doubled == 0.5
    # The JAX entry for those outputs takes it too.
    jax = jax_nuts_source(method; outputs)
    @test occursin(&quot;_rk_added(\\&quot;limit\\&quot;, limit, \\&quot;f\\&quot;, 0, position)&quot;, jax)
    python = get(ENV, &quot;RK_JAX_PYTHON&quot;, &quot;&quot;)
    if isempty(python)
        @test_skip &quot;set RK_JAX_PYTHON to run the emitted module&#39;s entry for an equation of an observer&quot;
    else
        values = emitted_jax(python, jax, (:n_states, :doubled); inputs=(; limit=0.25))
        @test values[&quot;n_states&quot;] &gt; 1
        @test values[&quot;doubled&quot;] == 0.5
    end
end

# ---- A state that an extension holds: the accumulators of the package --------
#
# An extension keeps a running statistic as a state of the method does: it
# holds \`welford\`, \`dual_averaging\` or \`shifted_sums\` and calls its updates.
# The accumulator&#39;s values are fields of the extension&#39;s own, which its text
# assigns; a value that the accumulator only reads is an input in the header.

# Welford&#39;s moments of the positions of the leaves of one transition. \`seen_scatter\` takes its shape from
# \`eye\`, an array that the caller adds, and a state gives it the size of the \`eye\` that the state is given.
# On a chain the tests hold \`welford\` in \`run_moments\`.
@kernel leaf_moments(eye) = begin
    moments = welford(seen_n, seen_centre, seen_scatter; eye)
    observe_initial!(; z) = begin
        seen_n = 0
        seen_centre = zero(z.position)
        seen_scatter = zero(eye)
    end
    observe_leaf!(; z) = begin
        fit!(moments, z.position)
    end
end
# How many leaves are off in energy by more than each of the \`edges\`, and how far the last one is from them.
# The second field is written at a leaf alone, so an entry that returns it makes its start.
@kernel over_edges(edges) = begin
    observe_initial!() = begin
        over = zero(edges)
    end
    observe_leaf!(; energy_error) = begin
        over = over .+ (abs(energy_error) .&gt; edges)
        margin = abs(energy_error) .- edges
    end
end
# The values of an input in order, from a helper with two \`return\`s. The build knows no shape for what \`sort\` returns
# and calls the helper&#39;s value \`result\`, so it takes the example of the input that has this name.
@kernel sort_by!(numbers, by) = begin
    by &gt; 0 &amp;&amp; return sort(numbers)
    return sort(2 .* numbers)
end
@kernel sorts_values(result) = begin
    observe_leaf!(; energy_error) = begin
        ordered = sort_by!(result, energy_error)
    end
end
# No field has the size of \`edges\`: \`gap\` is a name that the helper has to itself.
@kernel sum_gaps!(cuts, by) = begin
    gap = by .- cuts
    return sum(gap)
end
@kernel sums_gaps(edges) = begin
    observe_leaf!(; energy_error) = begin
        gaps = sum_gaps!(edges, energy_error)
    end
end
# A field that has the size of two arrays, and a number of two arrays that need not agree.
@kernel weighs_edges(edges, weights) = begin
    observe_leaf!(; energy_error) = begin
        weighted = weights .* (abs(energy_error) .- edges)
    end
end
@kernel sums_tables(edges, weights) = begin
    observe_leaf!(; energy_error) = begin
        summed = sum(edges) + sum(weights) * energy_error
    end
end
# A table that has to have the size of the position.
@kernel weighs_position(weights) = begin
    observe_leaf!(; z) = begin
        weighed = sum(weights .* z.position)
    end
end
# A table with a column for each coordinate, and an array with an entry for each level of the tree.
@kernel reads_table(table, levels) = begin
    observe_initial!() = begin
        by_level = zero(levels)
    end
    observe_leaf!(; z) = begin
        scores = table * z.position
    end
end
# A text that combines the own axis of a table with that of another array.
@kernel keeps_misfit(table, observed) = begin
    observe_leaf!(; z) = begin
        misfit = observed .- table * z.position
    end
end
# Two arrays whose sizes agree other than by one number: for a number, and for a field.
@kernel adds_tables(table, offsets) = begin
    observe_leaf!(; energy_error) = begin
        shifted = sum(vec(table) .+ offsets) * energy_error
    end
end
@kernel joins_tables(table, offsets) = begin
    observe_leaf!() = begin
        entries_with_offsets = vec(table) .+ offsets
    end
end
# A square table times a vector, both of the caller&#39;s.
@kernel turns_weights(turn, weights) = begin
    observe_leaf!(; energy_error) = begin
        turned = (turn * weights) .* energy_error
    end
end
# An entry for each transition of a segment.
@kernel notes_transitions(n_transitions) = begin
    observe_initial!(; z) = begin
        first_energy = zero(z.energy)
        by_transition = Vector{typeof(first_energy)}(undef, n_transitions)
        by_transition[1] = z.energy
    end
end
# An entry for each direction of a low-rank metric, whose variances are an input of the segment.
@kernel notes_directions(metric_variances) = begin
    observe_initial!() = begin
        by_direction = zero(metric_variances)
    end
    observe_leaf!() = begin
        by_direction = by_direction .+ metric_variances
    end
end
# A field of the squared dimension, and one of as many entries as a given number says.
@kernel keeps_products() = begin
    observe_leaf!(; z) = begin
        products = vec(z.position * transpose(z.position))
    end
end
@kernel counts_rows(rows) = begin
    observe_initial!(; z) = begin
        highest = zero(z.energy)
        by_row = Vector{typeof(highest)}(undef, rows)
        by_row[1] = z.energy
    end
end
# A method of the caller&#39;s own that runs a segment through the segment&#39;s entry, with the table of its observer.
@kernel owns_position(position0) = begin
    position = position0
end
@kernel runs_segment!(s; variates, logdensity, gradient, step_size, inverse_mass, adaptation, control, n_transitions,
        max_depth, divergence_threshold, edges) = begin
    seg = segment(variates, s.position, logdensity, gradient, step_size, inverse_mass, adaptation, control,
        n_transitions, max_depth, divergence_threshold, edges)
    s.position = seg[8]
    return seg
end
# Dual averaging of the leaves&#39; acceptance rates towards \`aim\`. The energy error that a leaf&#39;s point
# passes is the energy at the start of the transition less the leaf&#39;s. NUTS accepts no single leaf: the
# acceptance probability of a leaf is \`exp(min(energy_error, 0))\`, and the transition&#39;s
# \`acceptance_rate\` is the mean of these.
@kernel leaf_averaging(aim, step_size) = begin
    averaging = dual_averaging(pace_mu, pace_m, pace_hbar, pace_log, pace_log_bar; target=aim)
    observe_initial!() = begin
        pace_mu = zero(aim)
        pace_m = 0
        pace_hbar = zero(aim)
        pace_log = zero(aim)
        pace_log_bar = zero(aim)
        restart!(averaging, step_size)
    end
    observe_leaf!(; energy_error) = begin
        rate = exp(min(energy_error, zero(energy_error)))
        fit!(averaging, rate)
        # A value that the accumulator computes is read as a method of the package reads it.
        pace = averaging.step
    end
end
# The same one level down: a state of the developer&#39;s own holds the package&#39;s dual averaging, and the
# observer holds that state and gives it five fields of its own to keep the values in.
@kernel paced_leaves(mu, m, hbar, log_step, log_step_bar; aim) = begin
    averaging = dual_averaging(mu, m, hbar, log_step, log_step_bar; target=aim)
    start!(step_size) = begin
        restart!(averaging, step_size)
    end
    tell!(rate) = begin
        fit!(averaging, rate)
    end
end
@kernel leaf_pacing(aim, step_size) = begin
    pacing = paced_leaves(deep_mu, deep_m, deep_hbar, deep_log, deep_log_bar; aim)
    observe_initial!() = begin
        deep_mu = zero(aim)
        deep_m = 0
        deep_hbar = zero(aim)
        deep_log = zero(aim)
        deep_log_bar = zero(aim)
        start!(pacing, step_size)
    end
    observe_leaf!(; energy_error) = begin
        deep_rate = exp(min(energy_error, zero(energy_error)))
        tell!(pacing, deep_rate)
    end
end
# The sums of the leaves&#39; positions and of their squares, less the start.
# Whoever holds the sums counts their values (\`shifted_sums\`): the observer counts its leaves, here and
# in the observers below that hold the sums.
@kernel leaf_sums() = begin
    sums = shifted_sums(sum_from, sum_total, sum_squares; count=sum_count)
    observe_initial!(; z) = begin
        sum_count = 0
        sum_from = zero(z.position)
        sum_total = zero(z.position)
        sum_squares = zero(z.position)
        start!(sums, z.position)
    end
    observe_leaf!(; z) = begin
        add!(sums, z.position)
        sum_count += 1
    end
end
# \`leaf_sums\` with what the sums compute, read at every leaf after its count: the mean and the spread so far.
@kernel leaf_spread() = begin
    sums = shifted_sums(spread_from, spread_total, spread_squares; count=spread_count)
    observe_initial!(; z) = begin
        spread_count = 0
        spread_from = zero(z.position)
        spread_total = zero(z.position)
        spread_squares = zero(z.position)
        spread_mean = zero(z.position)
        spread_sd = zero(z.position)
        start!(sums, z.position)
    end
    observe_leaf!(; z) = begin
        add!(sums, z.position)
        spread_count += 1
        spread_mean = sums.mean
        spread_sd = sums.sd
    end
end
# \`leaf_sums\` with the sums held twice in the same three fields: every leaf would be added twice.
@kernel sums_twice() = begin
    sums = shifted_sums(twin_from, twin_total, twin_squares; count=twin_count)
    again = shifted_sums(twin_from, twin_total, twin_squares; count=twin_count)
    observe_initial!(; z) = begin
        twin_count = 0
        twin_from = zero(z.position)
        twin_total = zero(z.position)
        twin_squares = zero(z.position)
        start!(sums, z.position)
    end
    observe_leaf!(; z) = begin
        add!(sums, z.position)
        twin_count += 1
        add!(again, z.position)
    end
end
# \`sums_twice\` with a third state between the two. The counts are held twice in the same two fields, and the
# update of the second state is called in the text of the third, which the observer hands the second state: every
# leaf would be counted twice, as there. \`sign_counts\` keeps nothing of its own, so each of its updates writes
# only what the observer gave the state.
@kernel hands_on() = begin
    add_to!(p, x) = begin
        add!(p, x)
    end
end
@kernel counts_twice() = begin
    counts = sign_counts(twice_above, twice_below)
    again = sign_counts(twice_above, twice_below)
    third = hands_on()
    observe_initial!(; z) = begin
        twice_above = zero(z.position)
        twice_below = zero(z.position)
    end
    observe_leaf!(; z) = begin
        add!(counts, z.position)
        add_to!(third, again, z.position)
    end
end
# \`counts_twice\` with two fields of its own for the second state, so that each state writes what no other state
# was given. The first state is handed on as well, after its update was called by its name: that is one state
# whose update runs twice, and its counts are twice those of the second.
@kernel counts_apart() = begin
    counts = sign_counts(apart_above, apart_below)
    again = sign_counts(apart_over, apart_under)
    third = hands_on()
    observe_initial!(; z) = begin
        apart_above = zero(z.position)
        apart_below = zero(z.position)
        apart_over = zero(z.position)
        apart_under = zero(z.position)
    end
    observe_leaf!(; z) = begin
        add!(counts, z.position)
        add_to!(third, counts, z.position)
        add_to!(third, again, z.position)
    end
end
# Two sums less one start. Both states are given \`pair_from\`: the first sets it and the second reads it.
@kernel sums_from_one_start() = begin
    pair_sums = shifted_sums(pair_from, pair_total, pair_squares; count=pair_count)
    pair_more = shifted_sums(pair_from, more_total, more_squares; count=pair_count)
    observe_initial!(; z) = begin
        pair_count = 0
        pair_from = zero(z.position)
        pair_total = zero(z.position)
        pair_squares = zero(z.position)
        more_total = zero(z.position)
        more_squares = zero(z.position)
        start!(pair_sums, z.position)
    end
    observe_leaf!(; z) = begin
        add!(pair_sums, z.position)
        pair_count += 1
        add!(pair_more, z.position)
    end
end
# \`leaf_sums\` with a second state, which has nothing of its own and is given \`sums.delta\`: the last position
# less the start, which the sums keep as their own. Both would write it: the sums at each leaf, and the
# second state where its update clears what it was given.
@kernel sums_cleared_by_another() = begin
    sums = shifted_sums(mark_from, mark_total, mark_squares; count=mark_count)
    other = resets(sums.delta)
    observe_initial!(; z) = begin
        mark_count = 0
        mark_from = zero(z.position)
        mark_total = zero(z.position)
        mark_squares = zero(z.position)
        start!(sums, z.position)
    end
    observe_leaf!(; z) = begin
        add!(sums, z.position)
        mark_count += 1
        clear!(other)
    end
end
# A state that adds the value it is given to watch to the value it is given to keep.
@kernel gathers(watched, kept) = begin
    note!() = begin
        kept = kept .+ watched
    end
end
# The same giving, to a state that only reads \`sums.delta\`: it adds each one to a field of the observer&#39;s own.
# One state writes the value, so this is built, and the second sum is the first.
@kernel sums_read_by_another() = begin
    sums = shifted_sums(read_from, read_total, read_squares; count=read_count)
    other = gathers(sums.delta, read_again)
    observe_initial!(; z) = begin
        read_count = 0
        read_from = zero(z.position)
        read_total = zero(z.position)
        read_squares = zero(z.position)
        read_again = zero(z.position)
        start!(sums, z.position)
    end
    observe_leaf!(; z) = begin
        add!(sums, z.position)
        read_count += 1
        note!(other)
    end
end
# A state that is told a value where its update is called and only reads it: it adds each one to the value
# it was given to keep, and counts them.
@kernel gathers_told(kept) = begin
    start!() = begin
        noted = 0
    end
    note!(watched) = begin
        kept = kept .+ watched
        noted = noted + 1
    end
end
# \`sums_read_by_another\` with \`sums.delta\` told at the call, \`note!(other, sums.delta)\`. The update reads
# what it is told and writes a field of the observer&#39;s own and a count of the state&#39;s own, so this is built.
@kernel sums_told_to_another() = begin
    sums = shifted_sums(heard_from, heard_total, heard_squares; count=heard_count)
    other = gathers_told(heard_again)
    observe_initial!(; z) = begin
        heard_count = 0
        heard_from = zero(z.position)
        heard_total = zero(z.position)
        heard_squares = zero(z.position)
        heard_again = zero(z.position)
        start!(sums, z.position)
        start!(other)
    end
    observe_leaf!(; z) = begin
        add!(sums, z.position)
        heard_count += 1
        note!(other, sums.delta)
    end
end
# \`sums_cleared_by_another\` with the value told at the call: the second state is given nothing where it is
# held, and its update assigns the name it is told (\`clears_told\`), which stands for \`sums.delta\` there.
@kernel sums_cleared_when_told() = begin
    sums = shifted_sums(said_from, said_total, said_squares; count=said_count)
    cleaner = clears_told()
    observe_initial!(; z) = begin
        said_count = 0
        said_from = zero(z.position)
        said_total = zero(z.position)
        said_squares = zero(z.position)
        start!(sums, z.position)
    end
    observe_leaf!(; z) = begin
        add!(sums, z.position)
        said_count += 1
        clear!(cleaner, sums.delta)
    end
end
# The same with the state handed whole: the update assigns a field of the state it is handed. A state that
# is handed whole is not held in a copy across the call, so this write would arrive.
@kernel clears_handed() = begin
    clear!(held) = begin
        held.delta = zero(held.delta)
        cleared = 1
    end
end
@kernel sums_cleared_when_handed() = begin
    sums = shifted_sums(hand_from, hand_total, hand_squares; count=hand_count)
    cleaner = clears_handed()
    observe_initial!(; z) = begin
        hand_count = 0
        hand_from = zero(z.position)
        hand_total = zero(z.position)
        hand_squares = zero(z.position)
        start!(sums, z.position)
    end
    observe_leaf!(; z) = begin
        add!(sums, z.position)
        hand_count += 1
        clear!(cleaner, sums)
    end
end
# An observer that hands itself whole to the update of a state it holds. \`whole.tallied\` in that state&#39;s text
# is the observer&#39;s own field, and the update reads it and writes it.
@kernel reports_back() = begin
    start!() = begin
        told = 0
    end
    report!(whole) = begin
        told = told + 1
        whole.tallied = whole.tallied + 2
    end
end
@kernel hands_whole() = begin
    teller = reports_back()
    observe_initial!() = begin
        tallied = 0
        start!(teller)
    end
    observe_leaf!() = begin
        report!(teller, __self__)
    end
end
# The same way to what is not the held state&#39;s to write: an input in the observer&#39;s header, and a value that
# another state of the observer keeps as its own. And to a value of the method, which the observer does not take.
@kernel overwrites_aim() = begin
    lower!(whole) = begin
        whole.aim = whole.aim / 2
        lowered = 1
    end
end
@kernel hands_header(aim) = begin
    lowers = overwrites_aim()
    observe_leaf!() = begin
        lower!(lowers, __self__)
    end
end
@kernel clears_through_whole() = begin
    clear!(whole) = begin
        whole.sums.delta = zero(whole.sums.delta)
        cleared = 1
    end
end
@kernel sums_cleared_through_whole() = begin
    sums = shifted_sums(far_from, far_total, far_squares; count=far_count)
    cleaner = clears_through_whole()
    observe_initial!(; z) = begin
        far_count = 0
        far_from = zero(z.position)
        far_total = zero(z.position)
        far_squares = zero(z.position)
        start!(sums, z.position)
    end
    observe_leaf!(; z) = begin
        add!(sums, z.position)
        far_count += 1
        clear!(cleaner, __self__)
    end
end
@kernel peeks_through_whole() = begin
    peek!(whole) = begin
        peeked = whole.n_states
    end
end
@kernel hands_to_peek() = begin
    looker = peeks_through_whole()
    observe_leaf!() = begin
        peek!(looker, __self__)
    end
end
# A state whose update adds one to what it is told.
@kernel counts_told() = begin
    count!(x) = begin
        x = x + 1
        counted = 1
    end
end
# Two states that are given nothing where they are held. The update of each is told \`told_turn\`, a field of
# the observer&#39;s own, and assigns the name it is told: the first clears it, the second adds one to it.
@kernel tells_two() = begin
    wiper = clears_told()
    adder = counts_told()
    observe_initial!() = begin
        told_turn = 0
    end
    observe_leaf!() = begin
        told_turn = told_turn + 2
        clear!(wiper, told_turn)
        count!(adder, told_turn)
    end
end
# A state that counts the calls of its update in a value of its own.
@kernel counts_calls() = begin
    start!() = begin
        calls = 0
    end
    call!() = begin
        calls = calls + 1
    end
end
# A routine of this module that is handed a state and calls its update, as a text of the method does
# (\`draw_readers!\`, src/svi_fields.jl).
@kernel call_through!(counter) = begin
    call!(counter)
end
# Two such states in one observer. At every leaf the point calls the update of the first itself and hands
# the second to the routine.
@kernel leaf_calls() = begin
    direct = counts_calls()
    handed = counts_calls()
    observe_initial!() = begin
        start!(direct)
        start!(handed)
    end
    observe_leaf!() = begin
        call!(direct)
        call_through!(handed)
    end
end
# A state that holds one, and an observer that calls the inner state&#39;s update with a dot.
@kernel holds_calls() = begin
    inner = counts_calls()
    open!() = begin
        start!(inner)
    end
end
@kernel calls_with_dot() = begin
    middle = holds_calls()
    observe_initial!() = begin
        open!(middle)
    end
    observe_leaf!() = begin
        call!(middle.inner)
    end
end
# Welford&#39;s moments over a whole run of a chain. A chain keeps an observer&#39;s
# fields, and calls one point once, before its first transition: the start.
@kernel chain_moments(eye) = begin
    moments = welford(chain_n, chain_centre, chain_scatter; eye)
    observe_chain_start!(; position) = begin
        chain_n = 0
        chain_centre = zero(position)
        chain_scatter = zero(eye)
    end
    observe_leaf!(; z) = begin
        fit!(moments, z.position)
    end
end
# How often a chain calls that point, the position that it passes there, and the trees begun since. The count of the
# calls has to outlive a second one, so its own start stands behind a flag, which is \`false\` in a new state.
@kernel counts_starts() = begin
    observe_chain_start!(; position) = begin
        if !started
            started = true
            starts = 0
        end
        starts += 1
        trees_since = 0
        start_position = position
    end
    observe_initial!() = begin
        trees_since += 1
    end
end
# The leaves since the warm-up last restarted: the chain&#39;s start is no restart, and the header names their number.
@kernel leaves_of_epoch(restarts) = begin
    observe_chain_start!() = begin
        seen_restarts = 0
        epoch_leaves = 0
    end
    observe_initial!() = begin
        if seen_restarts != restarts
            seen_restarts = restarts
            epoch_leaves = 0
        end
    end
    observe_leaf!() = begin
        epoch_leaves += 1
    end
end
# Asks the start of a chain for the phase point, which is not made there yet.
@kernel starts_with_state() = begin
    observe_chain_start!(; z) = begin
        first_energy = z.energy
    end
end
# The same moments with their start behind a flag, at the first state of a transition.
@kernel run_moments(eye) = begin
    flagged = welford(run_n, run_centre, run_scatter; eye)
    observe_initial!(; z) = begin
        if !begun
            begun = true
            run_n = 0
            run_centre = zero(z.position)
            run_scatter = zero(eye)
        end
    end
    observe_leaf!(; z) = begin
        fit!(flagged, z.position)
    end
end
# The same leaves as plain sums, and the number of trees that were begun. The sum of the outer products
# starts from such a product, so its shape is that of a vector times a matrix of one row.
@kernel run_sums() = begin
    observe_initial!(; z) = begin
        if !counting
            counting = true
            trees = 0
            plain_n = 0
            plain_sum = zero(z.position)
            plain_outer = zero(z.position * transpose(z.position))
        end
        trees += 1
    end
    observe_leaf!(; z) = begin
        plain_n += 1
        plain_sum = plain_sum .+ z.position
        plain_outer = plain_outer .+ z.position * transpose(z.position)
    end
end
# Fields that are only noted: no text reads \`noted_leaf\`, \`noted_error\`, \`noted_pair\` and \`noted_energy\`, nor \`newest\`
# of the state that the observer holds. \`leaves\` is a count, which each leaf reads.
# \`noted_double\` is an equation: no point writes it, and it is computed when it is read.
@kernel keeps_last() = begin
    keep!(x) = begin
        newest = x
    end
end
@kernel notes_only() = begin
    keeper = keeps_last()
    noted_double = 2 * leaves
    observe_initial!(; z) = begin
        if !noting
            noting = true
            leaves = 0
        end
        noted_energy = z.energy
    end
    observe_leaf!(; z, energy_error) = begin
        leaves += 1
        noted_leaf = leaves
        noted_error = energy_error
        noted_pair = (; twice=2 * leaves, position=z.position)
        keep!(keeper, leaves)
    end
end
# A step-size rule with a field that only notes what the chain told it last.
@kernel notes_acceptance(log_step, told; target) = begin
    step = exp(log_step)
    average = exp(log_step)
    restart!(step_size) = begin
        log_step = log(step_size)
    end
    fit!(acceptance) = begin
        told += 1
        last_told = told
        last_acceptance = acceptance
    end
end
# Gives a state it holds names that its own text never assigns.
@kernel forgets_start(eye) = begin
    moments = welford(lone_n, lone_centre, lone_scatter; eye)
    observe_leaf!(; z) = begin
        fit!(moments, z.position)
    end
end
# An observer that tells a state whose update assigns to what it is told (\`clears_told\`, above) a value the
# point passes.
@kernel hands_position() = begin
    cleaner = clears_told()
    observe_leaf!(; z) = begin
        clear!(cleaner, z.position)
    end
end
# Holds a state without the input that the state reads.
@kernel holds_bare() = begin
    gate = gated()
    observe_leaf!(; energy_error) = begin
        check!(gate, energy_error)
    end
end
# Holds the sums and does not count their values, which the state only reads.
@kernel leaf_sums_uncounted() = begin
    sums = shifted_sums(bare_from, bare_total, bare_squares)
    observe_initial!(; z) = begin
        bare_from = zero(z.position)
        bare_total = zero(z.position)
        bare_squares = zero(z.position)
        start!(sums, z.position)
    end
    observe_leaf!(; z) = begin
        add!(sums, z.position)
    end
end
# A state that assigns and reads its fields through the receiver, \`self.field\`, and in a routine that is
# given the state whole. One field has the spelling of a name of \`constants\`: \`record\`, which every NUTS
# builder fixes. Held as \`passes\` it is the state&#39;s own value \`passes_record\`, a count of the run, and the
# build knows nothing of it. \`plain\` and \`late_plain\` are the same count and the same branch by the name alone.
@kernel add_late!(state) = begin
    state.late += 1
end
@kernel counts_through_self() = begin
    start!() = begin
        record = 0
        plain = 0
        late = 0
        late_plain = 0
    end
    count!() = begin
        self.record = record + 1
        plain = plain + 1
        if self.record &gt; 2
            add_late!(__self__)
        end
        if plain &gt; 2
            late_plain = late_plain + 1
        end
    end
end
# The observer that holds it assigns a field of its own through the receiver as well.
@kernel holds_counter() = begin
    passes = counts_through_self()
    observe_initial!() = begin
        whole_calls = 0
        start!(passes)
    end
    observe_leaf!() = begin
        self.whole_calls = whole_calls + 1
        count!(passes)
    end
end
# A state with a field that one of its equations fixed, which its update assigns through the receiver.
@kernel fixes_mode() = begin
    mode = nothing
    choose!() = begin
        self.mode = 1
    end
end
@kernel holds_fixed() = begin
    fixed = fixes_mode()
    observe_leaf!() = begin
        choose!(fixed)
    end
end

# The warm-up&#39;s leaf recorder, which keeps the leaves that a metric is fitted to, held by an observer. It is
# told less than \`welford\` is. \`fit!(moments, z.position)\` gives the leaf where the update is called, and the
# recorder reads its \`point\` and its \`rows\` as inputs, which are given where it is held. There an observer has
# no \`z\`, so it needs a point of its own to give, and copies the leaf into it. \`two_arrays\` is a kernel whose
# two inputs have the names that the recorder reads of a point and of its rows. Held, it is a record of the
# observer&#39;s own, one entry for the point and one row for each leaf that is kept.
@kernel two_arrays(position, gradient) = begin
    both = position .+ gradient
end
@kernel leaf_ring(blank, thin, capacity) = begin
    seen = two_arrays(seen_q, seen_g)
    ring = two_arrays(ring_q, ring_g)
    recorder = leaf_recorder(ring_size, ring_slot, ring_inner, ring_triggered, ring_written, from_q, total_q, squares_q,
        from_g, total_g, squares_g, ring_above, ring_below; point=seen, rows=ring, thin, capacity, pick=ring_pick,
        online=ring_online)
    observe_initial!(; z) = begin
        seen_q = zero(z.position)
        seen_g = zero(z.gradient)
        ring_q = zero(blank)
        ring_g = zero(blank)
        ring_size = 0
        ring_slot = 1
        ring_inner = 0
        ring_triggered = false
        ring_written = false
        from_q = zero(z.position)
        total_q = zero(z.position)
        squares_q = zero(z.position)
        from_g = zero(z.gradient)
        total_g = zero(z.gradient)
        squares_g = zero(z.gradient)
        ring_above = ifelse.(z.gradient .&gt; 0, 0, 0)
        ring_below = ifelse.(z.gradient .&gt; 0, 0, 0)
        ring_pick = true
        ring_online = false
    end
    observe_leaf!(; z, energy_error) = begin
        seen_q = z.position
        seen_g = z.gradient
        ring_good = energy_error &gt; -1000
        visit!(recorder, ring_good)
    end
end

@testset &quot;a NUTS state refuses an observer&#39;s field of a size that it cannot follow&quot; begin
    message(f) = try
        f()
        &quot;&quot;
    catch err
        sprint(showerror, err)
    end
    target = ext_target()
    # A state follows the dimension, the depth, the \`2^depth\` states of the longest trajectory, an axis of an array
    # that the caller gives, and a fixed number. The build of a method with an extension has its shapes at two
    # examples, and a field whose axis is none of these at the two is refused by its state.
    follows = &quot;A state follows the dimension (5 and 18), the depth (7 and 8), the \`2^depth\` states of the longest &quot; *
        &quot;trajectory (128 and 256), an axis of an array given in \`inputs\`, and a number of entries that the text fixes.&quot;
    refused_state(observer, added, given) = message(() -&gt; begin
        reactive_nuts_state(reactive_nuts_method(; value_and_gradient=target, observers=(observer,), inputs=added);
            EXT_ARGS..., inputs=given)
        &quot;a state was made&quot;
    end)
    squared = refused_state(keeps_products, (;), (;))
    @test occursin(&quot;has an axis of a size that a state cannot follow: 25 entries at the first example that a method is &quot; *
        &quot;built at, and 324 at the second. &quot; * follows, squared)
    # A number that is given is no size of a state either, whatever it is at the example.
    for rows in (3, 5, 7)
        counted = refused_state(counts_rows, (; rows), (; rows))
        @test occursin(&quot;has an axis with as many entries as the input \`rows\` says. A NUTS state takes no size from a &quot; *
            &quot;number that is given in \`inputs\`.&quot;, counted)
    end
    # Ten entries in the text are ten entries in every state.
    fixed = reactive_nuts_method(; value_and_gradient=target, observers=(ten_bins,))
    binned = reactive_nuts_state(fixed; EXT_ARGS...)
    run!(binned, fixed)
    @test size(read!(binned, :bins)) == (10,)
    # A text that fits the first example alone is refused when the method is built.
    alone = message(() -&gt; begin
        reactive_nuts_method(; value_and_gradient=target, observers=(weighs_position,), inputs=(; weights=ones(5)))
        &quot;a method was built&quot;
    end)
    # The refusal shows the equation and the size that the caller gave, and says how the array follows the position.
    @test occursin(&quot;weighed = sum(weights .* &quot;, alone)
    @test occursin(&quot; fits the sizes of the example this NUTS method was built at, and no other. It has 5 coordinates and a &quot; *
        &quot;depth of 7, and \`weights\` has 5 entries in \`inputs\`.&quot;, alone)
    @test occursin(&quot;say so when the method is built, as \`axes=(; weights=(:dimension,))\`&quot;, alone)
    # A length is a name, an integer or a power such as \`2^max_depth\`. Another expression is refused when
    # the text is read, before there is a method.
    @test_throws &quot;expected a reactive field or method argument, got max_depth + 1&quot; macroexpand(@__MODULE__,
        :(@kernel computes_its_length(max_depth) = begin
            observe_initial!(; z) = begin
                worst_level = zero(z.energy)
                by_level = Vector{typeof(worst_level)}(undef, max_depth + 1)
            end
        end))
    # Under a name, the build takes an integer, an input that the text does not assign, a field of one, and a
    # copy of one of these. It refuses every other number when the method is built. A computed number counted
    # as 0 there, which made one entry. Of a number that \`ifelse\` takes, or that the text gives twice, the
    # build took the value it met first.
    unknown_length(observer) = message(() -&gt; begin
        reactive_nuts_method(; value_and_gradient=target, observers=(observer,))
        &quot;a method was built&quot;
    end)
    known_lengths = &quot;The length is an integer, an input as \`max_depth\`, or a power of an input as \`2^max_depth\`.&quot;
    for (observer, declared) in (
            (names_its_length, &quot;\`by_level = Vector{typeof(worst_level)}(undef, levels)\`&quot;),
            (names_its_power, &quot;\`by_leaf = Vector{typeof(worst_level)}(undef, 2 ^ levels)\`&quot;),
            (chooses_its_length, &quot;\`by_choice = Vector{typeof(worst_level)}(undef, levels)\`&quot;),
            (raises_its_length, &quot;\`by_raised = Vector{typeof(worst_level)}(undef, levels)\`&quot;))
        words = unknown_length(observer)
        @test occursin(&quot;$declared: the build has no number of entries for this array. The text gives \`levels\` a value &quot; *
            &quot;that the build does not know.&quot;, words)
        @test occursin(known_lengths, words)
    end
    # The same in a state alone: the index of a loop, which counted as 1, an input that the text assigns, and
    # one of two integers.
    for (state, update, inputs, name) in (
            (counts_its_length, :go!, (; x=2.0, n=3), &quot;i&quot;),
            (changes_its_length, :raise!, (; x=2.0, n=3, wide=true), &quot;n&quot;),
            (changes_its_length, :pick!, (; x=2.0, n=3, wide=true), &quot;levels&quot;))
        words = message(() -&gt; begin
            compile_state_transition(state, update, inputs; outputs=(:taken,))
            &quot;a method was built&quot;
        end)
        @test occursin(&quot;\`rows = Vector{typeof(x)}(undef, $name)\`: the build has no number of entries for this array. &quot; *
            &quot;The text gives \`$name\` a value that the build does not know.&quot;, words)
        @test occursin(known_lengths, words)
    end
    # Every form that is taken gives the array the entries that its length counts.
    for update in (:by_integer!, :by_input!, :by_power!, :by_field!, :by_named_integer!, :by_copy!, :by_copied_field!,
            :by_two_copies!)
        built = compile_state_transition(knows_its_length, update, (; x=2.0, n=3, sizes=(; count=5), wide=true);
            outputs=(:taken,))
        @test only(values(run!(built))) == 4.0
        @test only(values(transition!(prepare_julia(built)))) == 4.0
    end
    # The build tells the inputs of an equation by their places. A name of the equation that stands for a group
    # of two inputs moves the next one, so there the equation says nothing of a length.
    pairs_up = PureKernel(takes_a_pair; have=(:pair, :m), want=:beside)
    trace = R._LengthTrace(R.MethodSource(; inputs=(; a=1, b=2, n=3)), Set([:a, :b, :n]), Dict{Symbol,Vector{Any}}())
    end_of(inputs) = R._equation_end(trace, R._NumberEquation(pairs_up, inputs, 1, 1), (), Any[])
    @test end_of((:a, :n)) === (:n,)
    @test end_of((:a, :b, :n)) === nothing
    # A copy of an input has the input&#39;s value, so the array has the depth&#39;s size, in a state of another depth too.
    copied = reactive_nuts_method(; value_and_gradient=target, observers=(copies_its_length,))
    @test length(read!(reactive_nuts_state(copied; EXT_ARGS...), :by_copy)) == EXT_ARGS.max_depth
end

# The build follows a declared length through the instructions it is given. An instruction that is attached to the
# built graph afterwards, by \`MethodSpec\` or as the \`between\` or the \`synchronize\` of a \`QuorumMethod\`, was not
# among them. Before, it could give the length&#39;s name another value: the array kept the entries of the example and
# the name counted another number, without a word.
@testset &quot;an instruction that is attached to a built method writes a length only as the text writes it&quot; begin
    refused(f) = try
        f()
        &quot;&quot;
    catch err
        err isa ArgumentError ? err.msg : rethrow()
    end
    example = (; x=2.0, n=3, sizes=(; count=5), wide=true)
    built(update) = compile_state_transition(knows_its_length, update, example; outputs=(:taken,))
    unchecked(name) = &quot;gives \`$name\` a value that the build of the method has not checked. &quot;

    # \`rows = Vector{typeof(x)}(undef, n)\`. The graph keeps the declaration, the name that counts its entries, the
    # end that the build found, and every name on the way with the writes of it that the build saw: here the input
    # alone, which no instruction writes. A length that the declaration gives as an integer needs none of this.
    by_input = built(:by_input!)
    graph = by_input.method.graph
    kept = only(graph.lengths)
    n, seen = only(kept.way)
    @test (kept.array, kept.written, kept.counted, kept.found) == (:rows, :(Vector{typeof(x)}(undef, n)), n, (n,))
    @test isempty(seen) &amp;&amp; isnothing(graph.quantities[graph.index[n]].kernel)
    @test isempty(built(:by_integer!).method.graph.lengths)

    # The refusal of \`MethodSpec\`, whole: the instruction, the name, the declaration, the end, and what to write.
    @test refused(() -&gt; MethodSpec(graph, SetValue(n, 2))) == &quot;\`MethodSpec\`: the instruction \`set $n = 2\` &quot; *
        unchecked(n) * &quot;\`rows = Vector{typeof(x)}(undef, n)\` takes its number of entries from \`$n\`. The build &quot; *
        &quot;followed that number through the instructions it was given, to the input \`$n\`, and the array has that many &quot; *
        &quot;entries in every run. An instruction that is attached to the built method may write \`$n\` only as those &quot; *
        &quot;instructions write it, and none of them does. Write the step as a method of the same text and build it &quot; *
        &quot;together with the method, so that the build follows the length through it as well&quot;
    # The value that the name has at the example is refused as any other, and so is a write deep in a body.
    @test occursin(&quot;the instruction \`set $n = 3\` &quot; * unchecked(n), refused(() -&gt; MethodSpec(graph, SetValue(n, 3))))
    other = first(q.name for q in graph.quantities if isnothing(q.kernel) &amp;&amp; q.name !== n)
    deep = Sequence(SetValue(other, 1), Choose(other, Sequence(), Repeat(other, Assign(n, other))))
    @test occursin(&quot;the instruction \`copy $n = $other\` &quot; * unchecked(n), refused(() -&gt; MethodSpec(graph, deep)))
    @test occursin(&quot;the instruction \`repeat $other times, $n = 1, 2, ...\` &quot; * unchecked(n),
        refused(() -&gt; MethodSpec(graph, Repeat(other, Sequence(); index=n))))
    # What the build saw is taken: the method&#39;s own instructions, as they stand after the package&#39;s rewrites, and
    # an instruction that writes no name on the way.
    @test MethodSpec(graph, by_input.method.body).body === by_input.method.body
    @test MethodSpec(graph, Sequence(SetValue(other, 1), Materialize(n))) isa MethodSpec

    # A \`QuorumMethod\` puts its step between rounds and its synchronization through the same door.
    admission = R._centering_admission(Float64)
    quorum(; arguments...) = QuorumMethod(by_input.method, admission; summary=other, verdict=n, phases=(), statuses=(),
        arguments...)
    @test quorum(; between=SetValue(other, 1), between_when=other).between == SetValue(other, 1)
    between = refused(() -&gt; quorum(; between=SetValue(n, 2), between_when=other))
    @test startswith(between, &quot;\`QuorumMethod\`: the step between rounds (\`between\`) has the instruction \`set $n = 2\`, &quot; *
        &quot;which &quot; * unchecked(n) * &quot;\`rows = Vector{typeof(x)}(undef, n)\` takes its number of entries from \`$n\`. &quot;)
    @test endswith(between, &quot;Write the step as a method of the same text and build it together with the round, so &quot; *
        &quot;that the build follows the length through it as well&quot;)
    shares = PureKernel(takes_a_pair; have=(:pair, :m), want=:beside)
    @test quorum(; synchronize=Transition((other,), shares, (other, n)), synchronize_when=other).synchronize isa Transition
    synchronize = refused(() -&gt; quorum(; synchronize=Transition((n,), shares, (other, n)), synchronize_when=other))
    @test startswith(synchronize, &quot;\`QuorumMethod\`: the synchronization (\`synchronize\`) has the instruction &quot; *
        &quot;\`update $n = kernel($other, $n)\`, which &quot; * unchecked(n))
    @test endswith(synchronize, &quot;A synchronization writes what the chains share after a round, and no array of a &quot; *
        &quot;chain takes its length from that: leave \`$n\` out of its outputs&quot;)
    # An unknown name in a step between rounds is refused when the method is made, as \`MethodSpec\` refuses it.
    @test_throws &quot;method names unknown quantity nowhere&quot; quorum(; between=SetValue(:nowhere, 1), between_when=other)

    # A \`between\` that is given as a method is one of the round&#39;s graph. A method of another graph is refused, in
    # words that tell the two graphs apart: here two builds of one text, and a graph with one name more.
    @test quorum(; between=MethodSpec(graph, SetValue(other, 1)), between_when=other).between == SetValue(other, 1)
    again = built(:by_input!).method
    @test refused(() -&gt; quorum(; between=again, between_when=other)) == &quot;\`QuorumMethod\`: \`between\` is a method of &quot; *
        &quot;another graph than the round&#39;s. The step between rounds runs on the state of the round, so the two are &quot; *
        &quot;methods of one graph, built together. The two graphs have the same $(length(graph.quantities)) quantities &quot; *
        &quot;by name and are two builds: a build checks the methods that it is given together, and each build makes a &quot; *
        &quot;graph of its own. Write the step as a method of the same text as the round and build the two together&quot;
    wider = MethodGraph([graph.quantities; Quantity(:one_more)])
    @test occursin(&quot;The graph of the round&#39;s method has $(length(graph.quantities)) quantities and that of the &quot; *
        &quot;method given as \`between\` has $(length(graph.quantities) + 1); only that of \`between\` has \`one_more\`. &quot;,
        refused(() -&gt; quorum(; between=MethodSpec(wider, Sequence()), between_when=other)))

    # \`levels = n\`, and \`2^levels\` entries. The way is the text&#39;s name and then the input, and the text&#39;s own
    # copy is the one write of the name that the build saw. Made by hand it is taken. Every other write of the
    # name is refused, and so is a write of the input behind it.
    by_copy = built(:by_copy!)
    copied = only(by_copy.method.graph.lengths)
    (levels, copies), (input, none) = copied.way
    @test (copied.counted, copied.found) == (levels, (input,)) &amp;&amp; copies == Any[input] &amp;&amp; isempty(none)
    @test MethodSpec(by_copy.method.graph, Assign(levels, input)) isa MethodSpec
    @test occursin(&quot;\`MethodSpec\`: the instruction \`set $levels = 3\` &quot; * unchecked(levels) *
        &quot;\`rows = Vector{typeof(x)}(undef, 2 ^ levels)\` takes its number of entries from \`$levels\`. The build &quot; *
        &quot;followed that number through the instructions it was given, to the input \`$input\`, and the array has that &quot; *
        &quot;many entries in every run. An instruction that is attached to the built method may write \`$levels\` only &quot; *
        &quot;as those instructions write it. &quot;, refused(() -&gt; MethodSpec(by_copy.method.graph, SetValue(levels, 3))))
    @test occursin(&quot;takes its number of entries from \`$levels\`, whose value comes from \`$input\`. &quot;,
        refused(() -&gt; MethodSpec(by_copy.method.graph, SetValue(input, 2))))

    # A graph that is made from the parts of a built one keeps its lengths, so the refusal holds over it: the graph
    # that a JAX module is written from, without the derived values that nothing reads, and the graph that a
    # resolved program&#39;s storage is laid out from, with the compiler&#39;s flags.
    unread, flag = Symbol(&quot;#unread&quot;), Symbol(&quot;#flag&quot;)
    with_unread = MethodGraph([graph.quantities; Quantity(unread, (other, n), shares)]; graph.implicit, graph.seconds,
        graph.layouts, graph.conditions, graph.entry_types, graph.entry_axes, graph.entry_held, graph.lengths,
        graph.unassigned)
    for_jax = R._without_unread_values(MethodSpec(with_unread, by_input.method.body))
    @test for_jax.unassigned === graph.unassigned
    @test for_jax !== with_unread &amp;&amp; !haskey(for_jax.index, unread) &amp;&amp; for_jax.lengths === graph.lengths
    @test occursin(unchecked(n), refused(() -&gt; MethodSpec(for_jax, SetValue(n, 2))))
    storage = R._resolved_storage_graph(R.ResolvedMethod(graph, (), (), R.ResolvedSequence(), (flag,)))
    @test storage !== graph &amp;&amp; haskey(storage.index, flag) &amp;&amp; storage.lengths === graph.lengths
    @test occursin(unchecked(n), refused(() -&gt; MethodSpec(storage, SetValue(n, 2))))
    # A graph that is made by hand, or from the quantities of a built one alone, keeps none and asks nothing.
    @test MethodSpec(MethodGraph(graph.quantities), SetValue(n, 2)) isa MethodSpec
end

@testset &quot;no size of the two examples of a NUTS method is another one, moved by a small number&quot; begin
    added = (; edges=zeros(4), weights=zeros(4), eye=zeros(5, 5), single=zeros(1, 6), rows=3,
        tables=(; counts=zeros(4), more=zeros(4)))
    larger, sizes = R._second_example(added)
    every = collect(keys(sizes))
    # The five of the method, an axis of 4 that two arrays have, those of 5 and 6, and the integer.
    @test length(every) == 5 + 4
    @test isempty(intersect(every, [(first(p) + by) =&gt; (last(p) + by) for p in every for by in (-2, -1, 1, 2)]))
    @test allunique(last(p) - first(p) for p in every)
    # An axis of 5 of the caller&#39;s is no dimension. Axes with one number stay one size, and an axis of 1 stays 1.
    @test sizes[5 =&gt; 18] === :dimension &amp;&amp; size(larger.eye) != (18, 18)
    @test size(larger.edges) == size(larger.weights) != (4,)
    @test size(larger.single, 1) == 1 &amp;&amp; size(larger.single, 2) != 6
    @test sizes[4 =&gt; length(larger.edges)].of == [:edges =&gt; 1, :weights =&gt; 1]
    # Nothing follows an array inside a tuple, and a field that has its size follows no named array in its place.
    @test size(larger.tables.counts) == size(larger.tables.more) &amp;&amp; !haskey(sizes, 4 =&gt; length(larger.tables.counts))
end

@testset &quot;a NUTS state gives an observer&#39;s field the size of the array that the caller gives&quot; begin
    refused(f) = try
        f()
        &quot;&quot;
    catch err
        sprint(showerror, err)
    end
    # One method: the examples of its two arrays have none of the sizes that are given below.
    added = (; eye=Matrix(1.0I, 4, 4), edges=zeros(6))
    build(; kwargs...) = reactive_nuts_method(; value_and_gradient=TARGET, randomness=nuts_randomness(:injected_graph),
        record_leaves=true, kwargs...)
    method = build(observers=(leaf_moments, over_edges), inputs=added)
    outputs = (nuts_outputs(method)..., :seen_n, :seen_centre, :seen_scatter, :over, :margin)
    # One transition for positions of length \`d\`, and \`eye\` and \`edges\` for it.
    function arguments(d, depth, edges)
        position, control = collect(range(0.4, -0.5; length=d)), collect(range(0.8, 1.3; length=d))
        logdensity, gradient = gaussian(position, control)
        key = (collect(range(-0.6, 0.7; length=d)), Bool[isodd(i) for i in 1:depth],
            collect(range(0.05, 0.95; length=(1 &lt;&lt; depth) - 1)), collect(range(0.2, 0.7; length=depth)))
        (; key, position, logdensity, gradient, step_size=0.35, inverse_mass=collect(range(0.8, 1.2; length=d)), control,
            max_depth=depth, divergence_threshold=1000.0), (; eye=Matrix(1.0I, d, d), edges)
    end
    # What the fields have to hold, from the tape of the same transition in plain Julia.
    function from_tape(read, edges)
        n = read(:n_states)
        leaves, errors = read(:leaf_positions)[2:n + 1, :], abs.(read(:energy_errors)[2:n + 1])
        centre = vec(sum(leaves; dims=1)) ./ n
        spread = leaves .- centre&#39;
        (; seen_n=n, seen_centre=centre, seen_scatter=spread&#39; * spread, over=[Float64(count(&gt;(e), errors)) for e in edges],
            margin=errors[end] .- edges)
    end
    # The second method is told what the axes of its arrays follow, and the sizes of its examples say nothing.
    told = build(observers=(leaf_moments, over_edges, reads_table), axes=(; eye=(:dimension, :dimension),
            table=(:own, :dimension), levels=(:max_depth,)),
        inputs=(; eye=ones(1, 1), edges=zeros(6), table=ones(1, 1), levels=ones(1)))
    for (method, fields) in ((method, ()), (told, (:scores, :by_level))),
            (d, depth, edges) in ((3, 6, [1e-3, 1e-2]), (8, 4, [1e-4, 1e-3, 1e-2]))
        wanted = (outputs..., fields...)
        program = resolve_method(method; valid=nuts_inputs(method; outputs=wanted), outputs=wanted)
        args, own = arguments(d, depth, edges)
        table = [i / 10 - j for i in 1:4, j in 1:d]
        isempty(fields) || (own = merge(own, (; table, levels=zeros(depth))))
        state = reactive_nuts_state(method; args..., inputs=own)
        # A new state holds the fields at the sizes of what it was given.
        @test size(read!(state, :over)) == size(edges) &amp;&amp; size(read!(state, :seen_scatter)) == (d, d)
        run!(state, method)
        expected = NamedTuple{wanted}(map(name -&gt; read!(state, name), wanted))
        @test expected.n_states &gt; 2
        for (name, value) in pairs(from_tape(name -&gt; expected[name], edges))
            @test size(expected[name]) == size(value) &amp;&amp; expected[name] ≈ value
        end
        isempty(fields) || @test expected.scores ≈ table * expected.leaf_positions[expected.n_states + 1, :]
        isempty(fields) || @test expected.by_level == zeros(depth)
        same(got) = all(name -&gt; isequal(got[name], expected[name]), wanted)
        values = reactive_nuts_prototypes(method; args..., inputs=own)
        taken = Tuple(map(name -&gt; values[name], nuts_inputs(method; outputs=wanted)))
        @test same(NamedTuple{wanted}(run_resolved(program, taken...)))
        workspace = prepare_julia(check_program(program), values)
        prepared = NamedTuple{wanted}(transition!(workspace, map(name -&gt; destination(values[name]), wanted), nothing;
            inputs=taken))
        check_prepared(prepared, expected)
        # The entry that makes its workspace itself sizes the start of \`margin\` by the argument.
        portable = nuts_transition_kernel(method; outputs=wanted, args..., inputs=own)
        given = merge(args, own)
        @test same(invoke_kernel(portable, map(name -&gt; given[name], portable.have)...))
        d == 3 || continue
        # C++, from a caller whose buffers have the sizes that the state has.
        source = nuts_cpp_source(method; outputs=wanted, args..., inputs=own)
        header = nuts_cpp_header(method; outputs=wanted, args..., inputs=own)
        lines = output_lines(compile_and_run(source, header, one_call(:nuts_transition, portable.have, given, expected)))
        @test lines[(&quot;case&quot;, &quot;1&quot;)] == &quot;status 0&quot;
        foreach(name -&gt; @test(parity(lines, 1, &quot;$name&quot;, expected[name])), wanted)
    end

    # A field that has the size of two arrays asks them to agree. Two arrays that no field follows need not.
    pair = build(observers=(weighs_edges,), inputs=(; edges=zeros(4), weights=zeros(4)))
    args, _ = arguments(3, 5, zeros(2))
    fields = (nuts_outputs(pair)..., :weighted)
    apart, together = (; edges=zeros(2), weights=ones(3)), (; edges=[0.1, 0.2], weights=[2.0, 3.0])
    said = &quot;a value that this NUTS method keeps has the size of axis 1 of \`edges\` and axis 1 of \`weights\`: the examples &quot; *
        &quot;that its builder was given have one number of entries there. The values given here have &quot;
    @test occursin(said * &quot;2 and 3. Give them one size. If no text combines them, give each a size of its own when the &quot; *
        &quot;method is built, as \`axes=(; edges=(:own,), weights=(:own,))\`&quot;,
        refused(() -&gt; reactive_nuts_state(pair; args..., inputs=apart)))
    whole = reactive_nuts_state(pair; args..., inputs=together)
    run!(whole, pair)
    portable = nuts_transition_kernel(pair; outputs=fields, args..., inputs=together)
    call(own) = invoke_kernel(portable, map(name -&gt; merge(args, own)[name], portable.have)...)
    @test call(together).weighted == read!(whole, :weighted) &amp;&amp; size(read!(whole, :weighted)) == (2,)
    @test occursin(said * &quot;different numbers&quot;, refused(() -&gt; call(apart)))
    tables = build(observers=(sums_tables,), inputs=(; edges=zeros(4), weights=zeros(4)))
    free = reactive_nuts_state(tables; args..., inputs=apart)
    run!(free, tables)
    @test read!(free, :summed) != 0

    # An array that \`axes\` names is refused by name at another size, by a state and by the entry.
    args, own = arguments(3, 5, zeros(2))
    whole = merge(own, (; table=ones(2, 3), levels=zeros(5)))
    portable = nuts_transition_kernel(told; outputs=(nuts_outputs(told)..., :seen_scatter, :scores, :by_level), args...,
        inputs=whole)
    call_told(given) = invoke_kernel(portable, map(name -&gt; merge(args, given)[name], portable.have)...)
    @test size(call_told(whole).by_level) == (5,)
    for (bad, words, there) in (((; eye=ones(3, 4)), &quot;axis 2 of the input \`eye\` has as many entries as the position&quot;, &quot;4 there and not 3&quot;),
            ((; table=ones(2, 2)), &quot;axis 2 of the input \`table\` has as many entries as the position&quot;, &quot;2 there and not 3&quot;),
            ((; levels=zeros(4)), &quot;axis 1 of the input \`levels\` has as many entries as \`max_depth\` says&quot;, &quot;4 there and not 5&quot;))
        words *= &quot;, as \`axes\` told the builder of this method. The value given here has &quot;
        @test occursin(words * there, refused(() -&gt; reactive_nuts_state(told; args..., inputs=merge(whole, bad))))
        @test occursin(words * &quot;another number there&quot;, refused(() -&gt; call_told(merge(whole, bad))))
    end
    # So is one that has more entries than the field that kept the one entry of its example.
    narrow = build(observers=(over_edges,), inputs=(; edges=zeros(1)))
    portable_narrow = nuts_transition_kernel(narrow; outputs=(nuts_outputs(narrow)..., :margin), args..., inputs=(; edges=zeros(1)))
    call_narrow(edges) = invoke_kernel(portable_narrow, map(name -&gt; merge(args, (; edges))[name], portable_narrow.have)...)
    @test size(call_narrow([0.1]).margin) == (1,)
    @test occursin(&quot;the field \`margin\` of this NUTS method keeps the size that it had at the examples given to its builder, &quot; *
        &quot;where axis 1 of the input \`edges\` had 1 entry. The value given here has another number there.&quot;,
        refused(() -&gt; call_narrow([0.1, 0.2])))

    # JAX draws for itself and takes the target of the other sets.
    python = get(ENV, &quot;RK_JAX_PYTHON&quot;, &quot;&quot;)
    drawn = reactive_nuts_method(; value_and_gradient=ext_target(), record_leaves=true,
        observers=(leaf_moments, over_edges), inputs=added)
    jax = jax_nuts_source(drawn; outputs)
    single = reactive_nuts_method(; value_and_gradient=ext_target(), float_type=Float32,
        observers=(weighs_edges,), inputs=(; edges=zeros(4), weights=zeros(4)))
    agree = jax_nuts_source(single; outputs=(nuts_outputs(single)..., :weighted))
    single_told = reactive_nuts_method(; value_and_gradient=ext_target(), float_type=Float32,
        observers=(weighs_position, over_edges), inputs=(; weights=ones(1), edges=zeros(1)), axes=(; weights=(:dimension,)))
    fits = jax_nuts_source(single_told; outputs=(nuts_outputs(single_told)..., :weighed, :margin))
    if isempty(python)
        @test_skip &quot;set RK_JAX_PYTHON to run the emitted module with a field of an added array&#39;s size&quot;
    else
        for position in ([0.3, -0.2], [0.3, -0.2, 0.5])
            got = emitted_jax(python, jax, (:n_states, :seen_n); position,
                inputs=(; eye=&quot;jnp.eye($(length(position)))&quot;, edges=&quot;jnp.asarray([1e-3, 1e-2, 1e-1])&quot;))
            @test got[&quot;n_states&quot;] == got[&quot;seen_n&quot;] &gt; 1
            @test max(got[&quot;centre_gap&quot;], got[&quot;scatter_gap&quot;], got[&quot;over_gap&quot;], got[&quot;margin_gap&quot;]) &lt; 1e-12
        end
        replies = packed_jax(python, agree, (;), (&quot;dict(edges=jnp.zeros(2), weights=jnp.zeros(3))&quot;,
            &quot;dict(edges=jnp.zeros(3), weights=jnp.zeros(3))&quot;); given=&quot;edges=jnp.zeros(2), weights=jnp.zeros(2)&quot;)
        @test length(replies) == 2
        @test startswith(replies[1], &quot;refused: &quot; * said * &quot;different numbers&quot;) &amp;&amp; replies[2] == &quot;taken&quot;
        replies = packed_jax(python, fits, (;), (&quot;dict(weights=jnp.ones(3), edges=jnp.zeros(1))&quot;,
            &quot;dict(weights=jnp.ones(2), edges=jnp.zeros(3))&quot;, &quot;dict(weights=jnp.ones(2), edges=jnp.zeros(1))&quot;);
            given=&quot;weights=jnp.ones(2), edges=jnp.zeros(1)&quot;)
        @test length(replies) == 3 &amp;&amp; replies[3] == &quot;taken&quot;
        @test startswith(replies[1], &quot;refused: axis 1 of the input \`weights\` has as many entries as the position&quot;)
        @test startswith(replies[2], &quot;refused: the field \`margin\` of this NUTS method keeps the size&quot;)
    end
end

@testset &quot;\`axes\` says what an added array follows, and a field that keeps the size of an example is refused at another&quot; begin
    message(f) = try
        f()
        &quot;&quot;
    catch err
        sprint(showerror, err)
    end
    built(observer, inputs; axes=(;)) = reactive_nuts_method(; value_and_gradient=ext_target(), record_leaves=true,
        observers=(observer,), inputs, axes)
    # The state after one transition of two coordinates, and the last leaf of its tape.
    function ran(method, inputs)
        state = reactive_nuts_state(method; EXT_ARGS..., inputs)
        run!(state, method)
        last_leaf = read!(state, :n_states) + 1
        state, read!(state, :leaf_positions)[last_leaf, :], read!(state, :energy_errors)[last_leaf]
    end
    # An array of the position&#39;s size, whatever the size of its example.
    for example in (ones(1), ones(5), ones(9))
        state, leaf, _ = ran(built(weighs_position, (; weights=example); axes=(; weights=(:dimension,))), (; weights=[2.0, 3.0]))
        @test read!(state, :weighed) ≈ dot([2.0, 3.0], leaf)
    end
    # Two axes that a text combines have one size, where the examples have one number there.
    misfit = built(keeps_misfit, (; table=zeros(4, 9), observed=zeros(4)); axes=(; table=(:own, :dimension)))
    table = [1.0 2.0; 3.0 4.0; 5.0 6.0]
    state, leaf, _ = ran(misfit, (; table, observed=[1.0, 2.0, 3.0]))
    @test read!(state, :misfit) ≈ [1.0, 2.0, 3.0] .- table * leaf
    @test occursin(&quot;has the size of axis 1 of \`table\` and axis 1 of \`observed\`&quot;,
        message(() -&gt; ran(misfit, (; table, observed=zeros(4)))))
    # They have to agree in the examples too: with 4 rows for 6 numbers no method is built.
    said = message(() -&gt; built(keeps_misfit, (; table=zeros(4, 9), observed=zeros(6)); axes=(; table=(:own, :dimension))))
    @test occursin(&quot; does not fit the sizes of the example this NUTS method is built at. &quot;, said)
    @test occursin(&quot;Two other axes that a text combines have one number of entries in the examples&quot;, said)
    # The build then went by the numbers of the examples, for every axis that \`axes\` calls \`:own\`: also for one that no
    # text combines with the others. The refusal names the arrays and says the way out, which is another example.
    both(edges) = reactive_nuts_method(; value_and_gradient=ext_target(), record_leaves=true, observers=(keeps_misfit, over_edges),
        inputs=(; table=zeros(4, 9), observed=zeros(4), edges), axes=(; table=(:own, :dimension), edges=(:own,)))
    apart = (; table, observed=[1.0, 2.0, 3.0], edges=[0.1, 0.2])
    @test occursin(&quot;has the size of axis 1 of \`table\`, axis 1 of \`observed\` and axis 1 of \`edges\`: the examples that its &quot; *
        &quot;builder was given have one number of entries there. The values given here have 3, 3 and 2. Give them one size. &quot; *
        &quot;\`axes\` says \`:own\` for axis 1 of \`table\` and axis 1 of \`edges\`. A text of this method fits an axis with that word &quot; *
        &quot;only at the number of its example, so the build took the axes that have one number in the examples for one size. &quot; *
        &quot;If no text combines one of these with the others, build the method with an example in which it has another &quot; *
        &quot;number of entries&quot;, message(() -&gt; ran(both(zeros(4)), apart)))
    state, leaf, _ = ran(both(zeros(6)), apart)
    @test size(read!(state, :over)) == (2,) &amp;&amp; read!(state, :misfit) ≈ [1.0, 2.0, 3.0] .- table * leaf
    # An axis of its own is told from the position and from the depth where its example has one of their numbers, 5
    # and 18 or 7 and 8. Without a text that combines it, its number at the example does not count.
    for n in (5, 7)
        alone = built(over_edges, (; edges=zeros(n)); axes=(; edges=(:own,)))
        @test size(read!(first(ran(alone, (; edges=[0.1, 0.2, 0.3]))), :over)) == (3,)
    end
    # With such a text it is the first of its two numbers, and the second is that of no size of the method.
    for n in (5, 18, 7, 8)
        numbered = built(keeps_misfit, (; table=zeros(n, 9), observed=zeros(n)); axes=(; table=(:own, :dimension)))
        state, leaf, _ = ran(numbered, (; table, observed=[1.0, 2.0, 3.0]))
        @test size(read!(state, :misfit)) == (3,) &amp;&amp; read!(state, :misfit) ≈ [1.0, 2.0, 3.0] .- table * leaf
    end
    # A text that combines an axis of its own with the position fits an example of 5 entries there and nothing else.
    said = message(() -&gt; built(weighs_position, (; weights=ones(5)); axes=(; weights=(:own,))))
    @test occursin(&quot; fits the sizes of the example this NUTS method was built at, and no other. It has 5 coordinates and a &quot; *
        &quot;depth of 7, and \`weights\` is given as \`(:own,)\` with 5 entries in \`inputs\`.&quot;, said)
    @test occursin(&quot;say so when the method is built, as \`axes=(; weights=(:dimension,))\`&quot;, said)
    # An example of one entry: the field has one entry in every state, and \`axes\` gives it the array&#39;s size.
    kept = &quot;of this NUTS method keeps the size that it had at the examples given to its builder, where axis &quot;
    narrow = built(over_edges, (; edges=zeros(1)))
    @test size(read!(first(ran(narrow, (; edges=[0.1]))), :over)) == (1,)
    said = message(() -&gt; ran(narrow, (; edges=[0.1, 0.2, 0.3])))
    @test occursin(kept * &quot;1 of the input \`edges\` had 1 entry. The value given here has 3 there. Build the method with &quot; *
        &quot;\`axes=(; edges=(:own,))\`, or with an example that has more entries there&quot;, said)
    wide = built(over_edges, (; edges=zeros(1)); axes=(; edges=(:own,)))
    @test size(read!(first(ran(wide, (; edges=[0.1, 0.2, 0.3]))), :over)) == (3,)
    # So has a field from a value for which the build knows no shape, where that value takes the example of an input.
    sorted = built(sorts_values, (; result=zeros(1)))
    @test size(read!(first(ran(sorted, (; result=[0.1]))), :ordered)) == (1,)
    @test occursin(&quot;the field \`ordered\` &quot; * kept * &quot;1 of the input \`result\` had 1 entry. The value given here has 3 there.&quot;,
        message(() -&gt; ran(sorted, (; result=[0.3, 0.1, 0.2]))))
    sorted = built(sorts_values, (; result=zeros(1)); axes=(; result=(:own,)))
    state, _, off = ran(sorted, (; result=[0.3, 0.1, 0.2]))
    @test read!(state, :ordered) ≈ (off &gt; 0 ? 1 : 2) .* [0.1, 0.2, 0.3]
    # A value that a helper has to itself is told by its name there and the helper&#39;s, and by no name of the build.
    said = message(() -&gt; ran(built(sums_gaps, (; edges=zeros(1))), (; edges=[0.1, 0.2, 0.3])))
    @test occursin(&quot;\`gap\` of \`sum_gaps!\` in&quot; * chopprefix(kept, &quot;of&quot;) * &quot;1 of the input \`edges\` had 1 entry. The value given &quot; *
        &quot;here has 3 there. Build the method with \`axes=(; edges=(:own,))\`, or with an example that has more entries there, &quot; *
        &quot;and the value has the size of the array that a state is given&quot;, said)
    @test !occursin(&#39;#&#39;, said)
    state, _, off = ran(built(sums_gaps, (; edges=zeros(2))), (; edges=[0.1, 0.2, 0.3]))
    @test read!(state, :gaps) ≈ 3 * off - 0.6
    # Beside a text that ties \`:own\` axes the build goes by the numbers of the examples, and \`:own\` for \`edges\` would
    # be one entry again. The refusal names the example alone, and that way out works.
    beside(edges) = reactive_nuts_method(; value_and_gradient=ext_target(), record_leaves=true,
        observers=(keeps_misfit, over_edges), inputs=(; table=zeros(4, 9), observed=zeros(4), edges),
        axes=(; table=(:own, :dimension)))
    three = (; table, observed=[1.0, 2.0, 3.0], edges=[0.1, 0.2, 0.3])
    said = message(() -&gt; ran(beside(zeros(1)), three))
    @test occursin(kept * &quot;1 of the input \`edges\` had 1 entry. The value given here has 3 there. Build the method with &quot; *
        &quot;an example that has more entries there, and the field has the size of the array that a state is given&quot;, said)
    @test !occursin(&quot;edges=(:own,)&quot;, said)
    @test size(read!(first(ran(beside(zeros(2)), three)), :over)) == (3,)
    # \`:own\` for \`edges\` changes nothing there: an axis with one entry in its example is one entry in every state.
    @test occursin(kept * &quot;1 of the input \`edges\` had 1 entry. The value given here has 3 there.&quot;,
        message(() -&gt; ran(both(zeros(1)), three)))
    # Two axes with one number of entries count as one size, so a square table and a vector are multiplied.
    turning = (; turn=[1.0 2.0 0.0; 0.0 1.0 0.5; 3.0 0.0 1.0], weights=[2.0, 0.5, 1.0])
    state, _, off = ran(built(turns_weights, (; turn=zeros(4, 4), weights=zeros(4))), turning)
    @test read!(state, :turned) ≈ turning.turn * turning.weights .* off
    # No field has the size of these two, so nothing is refused.
    state, _, _ = ran(built(sums_tables, (; edges=zeros(1), weights=zeros(1))), (; edges=ones(2), weights=ones(3)))
    @test isfinite(read!(state, :summed))
    # Sizes that agree other than by one number. A number is right for every size, and a field for the example&#39;s.
    given = (; table=[1.0 2.0; 3.0 4.0], offsets=[0.1, 0.2, 0.3, 0.4])
    state, _, off = ran(built(adds_tables, (; table=zeros(2, 3), offsets=zeros(6))), given)
    @test read!(state, :shifted) ≈ sum(vec(given.table) .+ given.offsets) * off
    joins = built(joins_tables, (; table=zeros(2, 3), offsets=zeros(6)))
    @test read!(first(ran(joins, (; table=ones(2, 3), offsets=ones(6)))), :entries_with_offsets) == fill(2.0, 6)
    # The table of \`given\` has 2 rows, as the example has, and 2 columns where the example has 3. So the state stops
    # at axis 2, and the words say which axis and both numbers.
    said = message(() -&gt; ran(joins, given))
    @test occursin(&quot;the field \`entries_with_offsets\` &quot; * kept * &quot;2 of the input \`table\` had 3 entries. The value given here has 2 there. &quot; *
        &quot;Build the method with examples of the sizes that are given here&quot;, said)
    @test !occursin(&quot;(:own&quot;, said)
    # Such a text keeps the sizes of the examples for every array that \`axes\` does not name, so a field from another
    # array keeps its example&#39;s size too. The refusal names both ways out, and \`axes\` gives the field its size back.
    keeps(axes, edges=zeros(4)) = reactive_nuts_method(; value_and_gradient=ext_target(), record_leaves=true,
        observers=(joins_tables, over_edges), inputs=(; table=zeros(2, 3), offsets=zeros(6), edges), axes)
    fits = (; table=ones(2, 3), offsets=ones(6), edges=[0.1, 0.2, 0.3])
    said = message(() -&gt; ran(keeps((;)), fits))
    @test occursin(kept * &quot;1 of the input \`edges\` had 4 entries. The value given here has 3 there. Build the method with &quot; *
        &quot;examples of the sizes that are given here. If no text combines \`edges\` with another array, &quot; *
        &quot;\`axes=(; edges=(:own,))\` does it too, and the field has the size of the array that a state is given&quot;, said)
    state, _, _ = ran(keeps((; edges=(:own,))), fits)
    @test size(read!(state, :over)) == (3,) &amp;&amp; read!(state, :entries_with_offsets) == fill(2.0, 6)
    # An example of one entry is kept there as any other number is, and so is one of two, which refuses a state of
    # three again. So the refusal names the sizes that are given here, which are taken, and no example with more
    # entries. Of the example of an array that \`axes\` calls \`:own\` no size counts, so that way out is the build above.
    said = message(() -&gt; ran(keeps((;), zeros(1)), fits))
    @test occursin(kept * &quot;1 of the input \`edges\` had 1 entry. The value given here has 3 there. Build the method with &quot; *
        &quot;examples of the sizes that are given here. If no text combines \`edges\` with another array, &quot; *
        &quot;\`axes=(; edges=(:own,))\` does it too, and the field has the size of the array that a state is given&quot;, said)
    @test !occursin(&quot;more entries&quot;, said)
    @test occursin(kept * &quot;1 of the input \`edges\` had 2 entries. The value given here has 3 there. Build the method with &quot; *
        &quot;examples of the sizes that are given here&quot;, message(() -&gt; ran(keeps((;), zeros(2)), fits)))
    @test size(read!(first(ran(keeps((;), zeros(3)), fits)), :over)) == (3,)
    # What \`axes\` itself may say.
    takes = &quot;It takes a tuple with one word for each axis: \`:dimension\` for the length of the position, \`:max_depth\` for the &quot; *
        &quot;depth limit, or \`:own\` for a size of the array&#39;s own&quot;
    refusal(inputs, axes) = message(() -&gt; built(weighs_position, inputs; axes))
    for words in (:dimension, (:dimension, :own), (:rows,), (5,))
        said = refusal((; weights=ones(2)), (; weights=words))
        @test occursin(&quot;\`axes\` gives \`$(repr(words))\` for \`weights\`, whose example in \`inputs\` has 1 axis. &quot; * takes, said)
    end
    @test occursin(&quot;\`axes\` names \`wieghts\`, and \`inputs\` gives no example of it&quot;, refusal((; weights=ones(2)), (; wieghts=(:own,))))
    @test occursin(&quot;\`axes\` names \`weights\`, whose example in \`inputs\` is a \`Float64\` and no array&quot;,
        refusal((; weights=1.0), (; weights=(:dimension,))))
    @test occursin(&quot;it is a \`Tuple{Symbol}\`&quot;, refusal((; weights=ones(2)), (:weights,)))
end

# What \`reactive_nuts_method\` builds from for these observers and inputs.
function nuts_build(observers, added)
    pieces = R._nuts_method_pieces(:dynamichmc, :diagonal; pieces=nothing, layers=(), observers, added=keys(added))
    R._NUTSBuild(:diagonal, (example, added) -&gt; R._nuts_source(Float64, :diagonal, false; example, added), pieces, :step!,
        R._nuts_bindings(Float64, :dynamichmc, :diagonal, ext_target(), nuts_randomness()),
        R._nuts_constants(:dynamichmc, :diagonal; record=false, observe=R._listens(pieces),
            zero_turns=R._zero_turns(pieces, :dynamichmc)), (; point=R._POINT), ())
end

@testset &quot;the shapes that a build is asked for at a second example are those of a second build&quot; begin
    # An array sized by the depth, numbers, \`welford\` with a square input, and an input beside a field of two sizes.
    for (observers, added) in ((energy_watch,) =&gt; (;), (error_count, leaf_sums) =&gt; (; limit=0.5),
            (leaf_moments,) =&gt; (; eye=zeros(4, 4)), (over_edges, keeps_products) =&gt; (; edges=zeros(6)))
        build = nuts_build(observers, added)
        larger, _ = R._second_example(added)
        source, first_built = R._nuts_built(build, R._NUTS_EXAMPLE, added)
        _, second_built = R._nuts_built(build, R._NUTS_SECOND, larger)
        asked, built = R._layouts_at(source, build.source(R._NUTS_SECOND, larger)), second_built.graph.layouts
        @test issetequal(keys(asked), keys(built))
        @test isempty([n for n in keys(asked) if !isequal(asked[n], get(built, n, missing))])
        @test !isequal(asked, first_built.graph.layouts)
    end
    # A value of a routine that no equation gives a layout takes the example of an input that has its name, as the
    # \`result\` of a function that the build cannot look into. At another example it takes the input&#39;s other one.
    value = Symbol(&quot;#picked_1_result&quot;)
    given(example) = R.MethodSource(; inputs=(; result=example, x=zeros(length(example))))
    resolved(example; assigned=false) = begin
        source = given(example)
        R._source_slot(source, value)
        source.layouts.spares[value] = :result =&gt; R._given_example(source.layouts, :result)
        assigned &amp;&amp; R._layout_rule!(R._MathLayout([:x], Any[:(transpose(x))], @__MODULE__), source, (:result,), (:x,))
        R._resolve_layouts!(source)
        source
    end
    source, other = resolved(zeros(2)), given(zeros(3))
    @test size(source.layouts.values[value]) == (2,)
    @test isequal(R._layouts_at(source, other)[value], R._compact_exemplar(zeros(3), Base.IdSet{Any}()))
    # The build knows from which input the value has its size, and that it has it from no other one.
    sized_by(name) = first(R._moved_layouts(source, Dict{Symbol,Any}(name =&gt; zeros(3))))
    @test sized_by(:result)[value] == Set((:result,))
    @test !haskey(sized_by(:x), value)
    # Where the input is a transposed vector the value is one too, at both examples. A line that reads it as such a
    # vector, as \`r * y\` does, is refused by that (\`_check_rows\`).
    @test isempty(source.layouts.rows)
    source, other = resolved(transpose(zeros(2))), given(transpose(zeros(3)))
    @test size(source.layouts.values[value]) == size(source.layouts.rows[value]) == (1, 2)
    R._layouts_at(source, other)
    @test size(other.layouts.values[value]) == size(other.layouts.rows[value]) == (1, 3)
    # An equation that gives the input&#39;s name a transposed vector, as \`result = transpose(x)\`, does not make the value one:
    # its example is the input&#39;s, a matrix of one row.
    source = resolved(zeros(1, 2); assigned=true)
    @test haskey(source.layouts.rows, :result) &amp;&amp; !haskey(source.layouts.rows, value)
    @test size(source.layouts.values[value]) == (1, 2)
end

# Values as nuts_lowrank.py reads them: a matrix by its rows, a record by its names.
json_rows(x::AbstractMatrix) = [json_rows(x[i, :]) for i in axes(x, 1)]
json_rows(x::Union{AbstractVector,Tuple,NamedTuple}) = map(json_rows, x)
json_rows(x) = x

@testset &quot;a segment&#39;s own entry sizes an observer&#39;s field by its argument&quot; begin
    transitions, depth = 4, 5
    position, control = [0.3, -0.2, 0.5], [0.8, 1.1, 0.6]
    logdensity, gradient = gaussian(position, control)
    variates = (reshape(collect(range(-0.8, 0.9; length=3transitions)), 3, transitions),
        Bool[isodd(i * j) for i in 1:depth, j in 1:transitions], fill(0.4, (1 &lt;&lt; depth) - 1, transitions),
        fill(0.3, depth, transitions))
    a = (; variates, position, logdensity, gradient, step_size=0.35, inverse_mass=[0.9, 1.2, 0.7],
        adaptation=(; dual_averaging_state(0.35)..., adapting=false), control, n_transitions=transitions,
        max_depth=depth, divergence_threshold=1000.0)
    own = (; edges=[1e-3, 1e-2])
    method = nuts_segment_method(; value_and_gradient=TARGET, observers=(over_edges,), inputs=(; edges=zeros(6)))
    outputs = (nuts_segment_outputs(method)..., :over, :margin)
    program = resolve_method(method; valid=nuts_segment_inputs(method; outputs), outputs)
    values = nuts_segment_prototypes(method; a..., inputs=own)
    taken = Tuple(map(name -&gt; values[name], nuts_segment_inputs(method; outputs)))
    expected = NamedTuple{outputs}(run_resolved(program, taken...))
    @test size(expected.over) == size(expected.margin) == (2,)
    @test expected.over[1] &gt;= expected.over[2] &amp;&amp; 0 &lt; expected.over[1] &lt;= expected.gradient_counts[end]
    same(got) = all(name -&gt; isequal(got[name], expected[name]), outputs)
    workspace = prepare_julia(check_program(program), values)
    prepared = NamedTuple{outputs}(transition!(workspace, map(name -&gt; destination(values[name]), outputs), nothing;
        inputs=taken))
    check_prepared(prepared, expected)
    # The entry, alone and from C++.
    portable = nuts_segment_kernel(method; outputs, a..., inputs=own)
    given = merge(a, own)
    result = invoke_kernel(portable, map(name -&gt; given[name], portable.have)...)
    @test same(result)
    # The builders of a segment and of a single leaf take \`axes\`, and their prototypes refuse another size.
    names = (:variates, :position, :logdensity, :gradient, :step_size, :inverse_mass, :control, :max_depth, :divergence_threshold)
    for (builder, prototypes) in ((nuts_segment_method, (m, inputs) -&gt; nuts_segment_prototypes(m; a..., inputs)),
            (nuts_advance_method, (m, inputs) -&gt; nuts_advance_prototypes(m; a[names]..., inputs)))
        told = builder(; value_and_gradient=TARGET, observers=(weighs_position,), inputs=(; weights=ones(1)),
            axes=(; weights=(:dimension,)))
        @test prototypes(told, (; weights=ones(3))).weights == ones(3)
        @test_throws &quot;axis 1 of the input \`weights\` has as many entries as the position&quot; prototypes(told, (; weights=ones(2)))
    end
    # A field with an entry for each transition: 4 here, where the example of the build has 3.
    noted = nuts_segment_method(; value_and_gradient=TARGET, observers=(notes_transitions,))
    wanted = (nuts_segment_outputs(noted)..., :by_transition)
    listed = nuts_segment_inputs(noted; outputs=wanted)
    starts = nuts_segment_prototypes(noted; a...)
    counted = NamedTuple{wanted}(run_resolved(resolve_method(noted; valid=listed, outputs=wanted),
        map(name -&gt; starts[name], listed)...))
    @test size(counted.by_transition) == (transitions,)
    # And one with an entry for each direction of a low-rank metric: 1 and 3 here, where the example has 2.
    noted = nuts_segment_method(; value_and_gradient=TARGET, metric=:lowrank, observers=(notes_directions,))
    wanted = (nuts_segment_outputs(noted)..., :by_direction)
    listed = nuts_segment_inputs(noted; outputs=wanted)
    program = resolve_method(noted; valid=listed, outputs=wanted)
    for metric_variances in ([1.6], [1.6, 0.7, 1.2])
        k = length(metric_variances)
        starts = nuts_segment_prototypes(noted; a..., metric_directions=[Float64(i == j) for i in 1:3, j in 1:k], metric_variances)
        counted = NamedTuple{wanted}(run_resolved(program, map(name -&gt; starts[name], listed)...))
        @test counted.by_direction ≈ counted.gradient_counts[end] .* metric_variances
    end
    source = nuts_segment_cpp_source(method; outputs, a..., inputs=own)
    header = nuts_segment_cpp_header(method; outputs, a..., inputs=own)
    lines = output_lines(compile_and_run(source, header, one_call(:nuts_segment, portable.have, given, expected)))
    @test lines[(&quot;case&quot;, &quot;1&quot;)] == &quot;status 0&quot;
    for name in outputs
        value = expected[name]
        if value isa NamedTuple
            for field in keys(value)
                @test parity(lines, 1, &quot;$name.$field&quot;, value[field])
            end
        else
            @test parity(lines, 1, &quot;$name&quot;, value)
        end
    end
    # The entry in a method of the caller&#39;s own, which is how a segment reaches JAX with supplied draws.
    called = (; position0=position, (n =&gt; given[n] for n in portable.have if n !== :position)...)
    bound = compile_state_transition(owns_position, runs_segment!, called;
        bindings=(; segment=portable), hints=(; seg=result), outputs=(:seg,))
    @test same(NamedTuple{outputs}(Tuple(transition!(prepare_julia(bound)).seg)))
    python = get(ENV, &quot;RK_JAX_PYTHON&quot;, &quot;&quot;)
    data = (:n_transitions, :max_depth)
    emitted = jax_source(bound; data)
    if isempty(python)
        @test_skip &quot;set RK_JAX_PYTHON to run a segment&#39;s entry with a field of an added array&#39;s size&quot;
    else
        # The script of the low-rank segment, which also compares two modules. Here one module has both names.
        mktempdir() do dir
            foreach(name -&gt; write(joinpath(dir, &quot;$name.py&quot;), emitted), (&quot;bound_lowrank&quot;, &quot;bound_diagonal&quot;))
            case = (; inputs=NamedTuple{bound.program.inputs}(merge(bound.prototypes, called)), expected=(; seg=expected))
            write(joinpath(dir, &quot;values.json&quot;), JSON.json((; data=String.(data), cases=[json_rows(case)], unused=[])))
            @test success(pipeline(\`$python $(joinpath(@__DIR__, &quot;nuts_lowrank.py&quot;)) $dir\`; stdout, stderr))
        end
    end
end

@testset &quot;an observer holds \`dual_averaging\` and \`shifted_sums\` and calls their updates&quot; begin
    aim = 0.8
    method = reactive_nuts_method(; value_and_gradient=ext_target(), record_leaves=true,
        observers=(leaf_averaging, leaf_sums), inputs=(; aim))
    state = reactive_nuts_state(method; EXT_ARGS..., inputs=(; aim))
    run!(state, method)
    n = read!(state, :n_states)
    @test n &gt; 2
    # Dual averaging as the package&#39;s text has it, over the leaves in the order they were made.
    step = EXT_ARGS.step_size
    mu, m, hbar, log_step, log_bar = log(10.0) + log(step), 0, 0.0, log(step), 0.0
    for e in read!(state, :energy_errors)[2:n + 1]
        m += 1
        t = Float64(m)
        hbar += (aim - exp(min(e, 0.0)) - hbar) / (t + 10)
        log_step = mu - sqrt(t) / 0.05 * hbar
        log_bar += t^(-0.75) * (log_step - log_bar)
    end
    @test read!(state, :pace_m) == m == n
    @test read!(state, :pace_mu) ≈ mu
    @test read!(state, :pace_hbar) ≈ hbar
    @test read!(state, :pace_log) ≈ log_step
    @test read!(state, :pace_log_bar) ≈ log_bar
    # A value that the held state computes, under the name of its slot, and as the observer read it at the last leaf.
    @test read!(state, :averaging_step) ≈ exp(log_step)
    @test read!(state, :pace) ≈ exp(log_step)
    # One level down: the observer holds a state of the developer&#39;s own, which holds the package&#39;s dual
    # averaging and is given the observer&#39;s five fields for it. The same transition, so the same values.
    deep = reactive_nuts_method(; value_and_gradient=ext_target(), record_leaves=true,
        observers=(leaf_pacing,), inputs=(; aim))
    below = reactive_nuts_state(deep; EXT_ARGS..., inputs=(; aim))
    run!(below, deep)
    @test read!(below, :deep_m) == m
    @test read!(below, :deep_mu) ≈ mu
    @test read!(below, :deep_hbar) ≈ hbar
    @test read!(below, :deep_log) ≈ log_step
    @test read!(below, :deep_log_bar) ≈ log_bar
    # The sums, less the position at which the transition began.
    moved = read!(state, :leaf_positions)[2:n + 1, :] .- EXT_ARGS.position&#39;
    @test read!(state, :sum_from) == EXT_ARGS.position
    @test read!(state, :sum_total) ≈ vec(sum(moved; dims=1))
    @test read!(state, :sum_squares) ≈ vec(sum(abs2, moved; dims=1))
    @test read!(state, :sum_count) == n
    # What the sums compute with that count: the mean and the corrected standard deviation of the leaves&#39; positions.
    spreading = reactive_nuts_method(; value_and_gradient=ext_target(), record_leaves=true, observers=(leaf_spread,))
    spread = reactive_nuts_state(spreading; EXT_ARGS...)
    run!(spread, spreading)
    leaves = read!(spread, :leaf_positions)[2:n + 1, :]
    middle = vec(sum(leaves; dims=1)) ./ n
    @test read!(spread, :spread_count) == read!(spread, :n_states) == n
    @test read!(spread, :spread_mean) ≈ middle
    @test read!(spread, :spread_sd) ≈ sqrt.(vec(sum(abs2, leaves .- middle&#39;; dims=1)) ./ (n - 1))
    # One doubling makes one leaf. The mean is that leaf&#39;s position, and the standard deviation of one value is NaN.
    single = reactive_nuts_state(spreading; EXT_ARGS..., max_depth=1)
    run!(single, spreading)
    @test read!(single, :spread_count) == 1 &amp;&amp; read!(single, :spread_mean) ≈ read!(single, :leaf_positions)[2, :]
    @test all(isnan, read!(single, :spread_sd))
    # Two states of one observer may be given the same field where one of them writes it and the other reads
    # it. Both sums are less the start that the first state set: with a start of its own, which a new state
    # has as zero, the second would be the sum of the positions themselves.
    shared = reactive_nuts_method(; value_and_gradient=ext_target(), observers=(leaf_sums, sums_from_one_start))
    both = reactive_nuts_state(shared; EXT_ARGS...)
    run!(both, shared)
    @test read!(both, :pair_from) == EXT_ARGS.position
    @test read!(both, :pair_total) == read!(both, :more_total) == read!(both, :sum_total)
    @test any(!iszero, read!(both, :more_total))
    @test read!(both, :sum_count) == read!(both, :pair_count) == n
    # A state that an observer holds is handed to the update of another state, which calls its update
    # (\`hands_on\`). It writes there what it writes where its update is called by its name. The second state counts
    # every leaf once, above zero or below. The first counts every leaf twice: by its name, and where it is handed on.
    apart = reactive_nuts_method(; value_and_gradient=ext_target(), observers=(counts_apart,))
    counted = reactive_nuts_state(apart; EXT_ARGS...)
    run!(counted, apart)
    @test read!(counted, :apart_over) .+ read!(counted, :apart_under) == fill(n, 2)
    @test read!(counted, :apart_above) == 2 .* read!(counted, :apart_over)
    @test read!(counted, :apart_below) == 2 .* read!(counted, :apart_under)
    # A state may be given a value that another state of the same observer keeps as its own, where it only
    # reads it. It adds what the sums added, in the same order, so the two totals are equal to the last digit.
    watching = reactive_nuts_method(; value_and_gradient=ext_target(), observers=(sums_read_by_another,))
    watched = reactive_nuts_state(watching; EXT_ARGS...)
    run!(watched, watching)
    @test read!(watched, :read_again) == read!(watched, :read_total)
    @test read!(watched, :read_total) ≈ read!(both, :sum_total)
    @test any(!iszero, read!(watched, :read_again))
    @test read!(watched, :read_count) == n
    # The same value told where the update is called, \`note!(other, sums.delta)\`: the second state reads it at
    # every leaf, after the sums wrote it, and counts what it was told.
    telling = reactive_nuts_method(; value_and_gradient=ext_target(), observers=(sums_told_to_another,))
    told = reactive_nuts_state(telling; EXT_ARGS...)
    run!(told, telling)
    @test read!(told, :other_noted) == read!(told, :heard_count) == n
    @test read!(told, :heard_again) == read!(told, :heard_total)
    @test read!(told, :heard_total) ≈ read!(both, :sum_total)
    # Two states whose updates are both told one field of the observer&#39;s own, and both assign the name they
    # are told. Such an assignment changes the copy in which the value is held across the call, and the field
    # would keep what the observer&#39;s own text gave it, two for each leaf. So the first of the two updates is
    # refused, as in any other text: the field is the observer&#39;s own, and no check of an extension meets it.
    text = try
        reactive_nuts_method(; value_and_gradient=ext_target(), observers=(tells_two,))
        &quot;&quot;
    catch err
        sprint(showerror, err)
    end
    @test startswith(text, &quot;ArgumentError: \`clear!\` assigns \`x\`, the name of one of its arguments, in \`x = zero(x)\`, and &quot; *
        &quot;nothing else in it reads \`x\` after that&quot;)
    # A routine of the observer&#39;s module that is handed a state at a point calls that state&#39;s update: the
    # state counts as the one does whose update the point calls itself, once for each leaf.
    calling = reactive_nuts_method(; value_and_gradient=ext_target(), observers=(leaf_calls,))
    called = reactive_nuts_state(calling; EXT_ARGS...)
    run!(called, calling)
    @test read!(called, :direct_calls) == n
    @test read!(called, :handed_calls) == n
    # A field through the receiver is the state&#39;s own value, in an assignment and in a condition: what
    # \`self.record\` writes and what a branch on it reads is \`passes_record\`, a count of the leaves, and not
    # the method&#39;s \`record\` of \`constants\`, which is \`true\` here. Each is what the name alone gives.
    whole = reactive_nuts_method(; value_and_gradient=ext_target(), record_leaves=true, observers=(holds_counter,))
    counted = reactive_nuts_state(whole; EXT_ARGS...)
    run!(counted, whole)
    @test read!(counted, :n_states) == n
    @test read!(counted, :passes_record) == read!(counted, :passes_plain) == n
    @test read!(counted, :passes_late) == read!(counted, :passes_late_plain) == n - 2
    @test read!(counted, :whole_calls) == n
    # An observer that hands itself whole to the update of a state it holds: what the update writes through
    # \`whole.tallied\` is the observer&#39;s own field, two for each leaf, beside the state&#39;s own count. Up to
    # 0.1.95 the name was asked of the held state, which does not take it, and the text was refused.
    reporting = reactive_nuts_method(; value_and_gradient=ext_target(), observers=(hands_whole,))
    reported = reactive_nuts_state(reporting; EXT_ARGS...)
    run!(reported, reporting)
    @test read!(reported, :tallied) == 2n
    @test read!(reported, :teller_told) == n
end

# Whether an author can hold the warm-up&#39;s leaf recorder in an observer, as \`welford\` above. Two answers.
@testset &quot;an observer and the warm-up&#39;s leaf recorder&quot; begin
    # Not in the recorder&#39;s mode without rows, as the warm-up holds it. The warm-up fixes \`online\` when it is
    # built, by a name of its \`constants\`, so that only one of the recorder&#39;s two ways is built. An equation of
    # an extension gives a state that it holds names, and no literal, and no name of \`constants\` is open to it.
    @test_throws &quot;makes a held state. Give \`true\` a name first and pass that name as the input&quot; macroexpand(@__MODULE__,
        :(@kernel holds_recorder(rows, thin, capacity, pick) = begin
            seen = two_arrays(seen_q, seen_g)
            recorder = leaf_recorder(; point=seen, rows, thin, capacity, pick, online=true)
            observe_leaf!(; z) = begin
                seen_q = z.position
                seen_g = z.gradient
                visit!(recorder, pick)
            end
        end))
    # With the mode as a value of the run both ways are built, and the observer has rows to give. A row holds a
    # position, so the second axis of \`blank\` is the dimension, and the method is told so (\`axes\`). No other
    # observer in this file gives a state that it holds a record of its own, so whether this one is built is
    # what this set finds out: it prints the answer. A refusal fails nothing here. If it is built, its numbers
    # must be right.
    depth, d = R._NUTS_EXAMPLE.max_depth, R._NUTS_EXAMPLE.dimension
    capacity = EXT_ARGS.max_depth
    outputs = (:ring_size, :from_q, :total_q, :squares_q, :total_g, :ring_above, :ring_below)
    found = try
        method = reactive_nuts_method(; value_and_gradient=ext_target(), record_leaves=true, observers=(leaf_ring,),
            inputs=(; blank=zeros(depth, d), thin=1, capacity=depth), axes=(; blank=(:own, :dimension)))
        state = reactive_nuts_state(method; EXT_ARGS..., inputs=(; blank=zeros(capacity, 2), thin=1, capacity))
        run!(state, method)
        n = read!(state, :n_states)
        (; n, positions=read!(state, :leaf_positions)[2:n + 1, :], kept=NamedTuple{outputs}(map(name -&gt; read!(state, name), outputs)))
    catch err
        err isa InterruptException &amp;&amp; rethrow()
        sprint(showerror, err)
    end
    if found isa String
        println(&quot;an observer that holds \`leaf_recorder\` with rows of its own is not built: &quot;, first(found, 600))
        @test_skip &quot;an observer holds \`leaf_recorder\` with rows of its own&quot;
    else
        println(&quot;an observer that holds \`leaf_recorder\` with rows of its own is built&quot;)
        (; n, positions, kept) = found
        # Every leaf is good, a block is one leaf, and its one leaf is the pick. So the ring holds the last
        # \`capacity\` leaves, or all of them, and the sums are theirs, less the first leaf.
        last_leaves = positions[max(1, n - capacity + 1):n, :]
        from = positions[1, :]
        @test kept.ring_size == size(last_leaves, 1)
        @test kept.from_q == from
        @test kept.total_q ≈ vec(sum(last_leaves .- from&#39;; dims=1))
        @test kept.squares_q ≈ vec(sum(abs2, last_leaves .- from&#39;; dims=1))
        # The gradient is minus the position.
        @test kept.total_g ≈ -kept.total_q
        @test kept.ring_above == vec(sum(last_leaves .&lt; 0; dims=1))
        @test kept.ring_below == vec(sum(last_leaves .&gt; 0; dims=1))
    end
end

@testset &quot;on a chain an observer&#39;s fields are zero in a new state and are kept, and a statistic over a run starts at the chain&#39;s own point&quot; begin
    unit = BlackBoxKernel(:value_and_gradient; native=NativeBinding(ext_gaussian))
    prototype = warmuphmc_prototype(Float64, 2; n_draws=8, n_evaluations=48, recording_target=8, max_tree_depth=3,
        segment_evaluations=8, segment_length=8)
    eye = Matrix(1.0I, 2, 2)
    method = warmuphmc_method(; value_and_gradient=unit, prototype,
        observers=(run_moments, run_sums, chain_moments, counts_starts, leaves_of_epoch, notes_only), inputs=(; eye))
    # Values that no text reads: each is for whoever reads the chain&#39;s state.
    noted = (:noted_leaf, :noted_error, :noted_pair_twice, :noted_pair_position, :noted_energy, :keeper_newest)
    fields = (:begun, :run_n, :run_centre, :run_scatter, :counting, :trees, :plain_n, :plain_sum, :plain_outer,
        :chain_n, :chain_centre, :chain_scatter, :started, :starts, :trees_since, :start_position, :seen_restarts, :epoch_leaves,
        :noting, :leaves, noted...)
    # A chain keeps them between its rounds, also those that nothing in a round reads. Up to 0.1.96 the list had only
    # what a round reads before it writes it, so the emitted module had no value for the others.
    carried = warmuphmc_carried(method)
    @test issubset(fields, carried)
    # A name that an equation gives is no value of the chain.
    @test :noted_double ∉ carried
    # In a new state each is zero, and a flag is \`false\`.
    start = (; key=UInt64(11), position=[0.3, -0.2], inverse_mass=ones(2))
    state = warmuphmc_state(method, prototype; start...)
    @test read!(state, :begun) == false &amp;&amp; read!(state, :counting) == false
    @test all(name -&gt; all(iszero, read!(state, name)), fields)
    @test size(read!(state, :run_scatter)) == (2, 2) &amp;&amp; size(read!(state, :plain_sum)) == (2,)
    # They keep their values from one round and from one transition to the next: the count of leaves
    # never falls, and it passes what one tree of this prototype can hold (2^3).
    counts = Int[]
    for _ in 1:60
        R._run!(state, method.method.body)
        push!(counts, read!(state, :run_n))
    end
    @test issorted(counts) &amp;&amp; counts[end] &gt; 16
    @test read!(state, :trees) &gt; 2
    @test read!(state, :begun) == true
    # Welford&#39;s moments of every leaf of the run, against the same statistic of the plain sums.
    n = read!(state, :plain_n)
    @test counts[end] == n
    centre = read!(state, :plain_sum) ./ n
    @test read!(state, :run_centre) ≈ centre
    @test read!(state, :run_scatter) ≈ read!(state, :plain_outer) .- n .* centre * centre&#39;
    # The chain calls its own point once, with the position that it starts from and before its first tree. So the
    # moments that start there are those that start behind the flag. A later call would have started them again.
    @test read!(state, :starts) == 1 &amp;&amp; read!(state, :start_position) == [0.3, -0.2]
    @test read!(state, :trees_since) == read!(state, :trees)
    for (at_start, flagged) in ((:chain_n, :run_n), (:chain_centre, :run_centre), (:chain_scatter, :run_scatter))
        @test read!(state, at_start) == read!(state, flagged)
    end
    # The call stands once in the method&#39;s text, and neither the point nor its listener has a name there.
    text = method_text(method.method)
    @test count(line -&gt; strip(line) == &quot;update starts = starts + 1&quot;, split(text, &#39;\\n&#39;)) == 1
    @test !occursin(&quot;observe_&quot;, text) &amp;&amp; !occursin(&quot;counts_starts&quot;, text)
    # A chain that goes on from the values another one carries has begun: it is not called again, and it computes
    # what the other one does.
    first_chain, second_chain = warmuphmc_state(method, prototype; start...), warmuphmc_state(method, prototype; start...)
    foreach(_ -&gt; R._run!(first_chain, method.method.body), 1:3)
    R.assign!(second_chain, carried, map(name -&gt; deepcopy(read!(first_chain, name)), carried))
    for chain in (first_chain, second_chain), _ in 1:3
        R._run!(chain, method.method.body)
    end
    @test read!(second_chain, :starts) == 1
    @test all(name -&gt; isequal(read!(first_chain, name), read!(second_chain, name)), carried)
    # Nor is it called at a restart of the warm-up, which this chain has at the end of every window. An observer that
    # begins again there names \`restarts\` in its header.
    restarted = warmuphmc_state(method, merge(prototype, (; variance_cond_target=1.0)); start...)
    foreach(_ -&gt; R._run!(restarted, method.method.body), 1:60)
    @test read!(restarted, :restarts) &gt; 0 &amp;&amp; read!(restarted, :starts) == 1
    @test read!(restarted, :chain_n) == read!(restarted, :plain_n) &gt; read!(restarted, :epoch_leaves) &gt; 0
    @test read!(restarted, :seen_restarts) &gt; 0
    # What is only noted is there as it was noted last.
    @test read!(state, :leaves) == n
    @test read!(state, :noted_leaf) == read!(state, :keeper_newest) == n &amp;&amp; read!(state, :noted_pair_twice) == 2n
    @test read!(state, :noted_double) == 2n
    @test all(name -&gt; all(isfinite, read!(state, name)) &amp;&amp; !all(iszero, read!(state, name)), noted)
    # The fixed-metric chain keeps an observer&#39;s fields in the same way.
    dense_prototype = fixed_dense_prototype(Float64, 2; segment_evaluations=8, warmup=40, n_draws=12, max_tree_depth=3)
    dense = fixed_dense_method(; value_and_gradient=unit, prototype=dense_prototype,
        observers=(run_sums, chain_moments, counts_starts, notes_only), inputs=(; eye))
    @test issubset((:trees, :plain_n, :plain_sum, :plain_outer, :start_position, :noting, :leaves, noted...),
        warmuphmc_carried(dense))
    chain = fixed_dense_state(dense, dense_prototype; key=UInt64(5), sampling_key=UInt64(6), position=[0.25, -0.5])
    @test read!(chain, :counting) == false
    @test all(name -&gt; all(iszero, read!(chain, name)), (:trees, :plain_n, :plain_sum, :plain_outer, :starts, :chain_scatter))
    seen = Int[]
    for _ in 1:20
        run!(chain, dense.method)
        push!(seen, read!(chain, :plain_n))
    end
    @test issorted(seen) &amp;&amp; seen[end] &gt; 8
    @test read!(chain, :trees) &gt; 2 &amp;&amp; read!(chain, :counting) == true
    # It calls the point of its start once too, before its first tree.
    @test read!(chain, :starts) == 1 &amp;&amp; read!(chain, :start_position) == [0.25, -0.5]
    @test read!(chain, :trees_since) == read!(chain, :trees) &amp;&amp; read!(chain, :chain_n) == seen[end]
    @test read!(chain, :chain_centre) ≈ read!(chain, :plain_sum) ./ seen[end]
    # A method that takes examples has no such point: the loop over transitions is its caller&#39;s.
    refused(f) = try
        f()
        &quot;&quot;
    catch err
        sprint(showerror, err)
    end
    for builder in (reactive_nuts_method, nuts_segment_method, nuts_advance_method)
        text = refused(() -&gt; builder(; value_and_gradient=TARGET, observers=(counts_starts,)))
        @test occursin(&quot;the observer \`counts_starts\` defines \`observe_chain_start!\`, which is no point of this method; &quot; *
            &quot;its points are (:observe_initial!, :observe_leaf!)&quot;, text)
    end
    # The point passes the position alone. No momentum is drawn there, so there is no phase point.
    for build in (() -&gt; warmuphmc_method(; value_and_gradient=unit, prototype, observers=(starts_with_state,)),
            () -&gt; fixed_dense_method(; value_and_gradient=unit, prototype=dense_prototype, observers=(starts_with_state,)))
        @test occursin(&quot;the point \`observe_chain_start!\` passes 0 positional values and the keywords (:position,); &quot; *
            &quot;the observer \`starts_with_state\` takes&quot;, refused(build))
    end
    # An observer holds the accumulator that its own text names, also where the builder&#39;s caller put
    # another rule in place of the chain&#39;s \`dual_averaging\`: \`kept_step\` takes two values and has no \`hbar\`.
    kept = warmuphmc_prototype(Float64, 2; n_draws=8, n_evaluations=48, recording_target=8, max_tree_depth=3,
        segment_evaluations=8, segment_length=8, step_size_rule=kept_step, step_size_start=(; log_step=0.0, told=0))
    ruled = warmuphmc_method(; value_and_gradient=unit, prototype=kept, step_size_rule=kept_step,
        observers=(leaf_averaging,), inputs=(; aim=0.8))
    @test :pace_hbar in warmuphmc_carried(ruled)
    # A rule of the caller&#39;s keeps what it notes too, under the name that the chain has for the rule&#39;s values.
    noting = warmuphmc_prototype(Float64, 2; n_draws=8, n_evaluations=48, recording_target=8, max_tree_depth=3,
        segment_evaluations=8, segment_length=8, step_size_rule=notes_acceptance, step_size_start=(; log_step=0.0, told=0))
    pacing = warmuphmc_method(; value_and_gradient=unit, prototype=noting, step_size_rule=notes_acceptance)
    @test issubset((:da_last_told, :da_last_acceptance), warmuphmc_carried(pacing))
    paced = warmuphmc_state(pacing, noting; key=UInt64(11), position=[0.3, -0.2], inverse_mass=ones(2))
    foreach(_ -&gt; R._run!(paced, pacing.method.body), 1:60)
    @test read!(paced, :da_last_told) == read!(paced, :da_told) &gt; 0
    @test 0 &lt; read!(paced, :da_last_acceptance) &lt;= 1
    # The count starts at zero and advances with each leaf. Read it partway through a tree.
    function counted_inside(built, count)
        local state = warmuphmc_state(built, kept; key=UInt64(11), position=[0.3, -0.2], inverse_mass=ones(2))
        for _ in 1:60
            R._run!(state, built.method.body)
            read!(state, :in_transition) &amp;&amp; return read!(state, count), read!(state, :n_states)
        end
        error(&quot;no round ended inside a tree&quot;)
    end
    told, leaves = counted_inside(ruled, :pace_m)
    @test told == leaves &gt; 0
    # The same one level down. The state that the observer holds has \`dual_averaging\` in its own text, and
    # that is the package&#39;s too: \`kept_step\`, which the builder bound under the name, takes two values, and
    # the five that the state gives would not fit it.
    deep = warmuphmc_method(; value_and_gradient=unit, prototype=kept, step_size_rule=kept_step,
        observers=(leaf_pacing,), inputs=(; aim=0.8))
    @test :deep_hbar in warmuphmc_carried(deep)
    @test counted_inside(deep, :deep_m) == (told, leaves)
    # The emitted JAX rounds: the same promise, and the same comparison within JAX.
    source = jax_source(method, carried)
    python = get(ENV, &quot;RK_JAX_PYTHON&quot;, &quot;&quot;)
    if isempty(python)
        @test_skip &quot;set RK_JAX_PYTHON to run the emitted rounds of a chain with an observer that holds \`welford\`&quot;
    else
        values = chain_jax(python, source, R.warmuphmc_state_spec(method, prototype))
        @info &quot;the emitted JAX rounds of a chain with an observer that holds \`welford\` ran&quot; values
        @test values[&quot;new_zero&quot;] == 1
        @test values[&quot;kept&quot;] == 1
        @test values[&quot;least_count&quot;] &gt; 16
        @test values[&quot;least_trees&quot;] &gt; 2
        @test values[&quot;same_count&quot;] == 1
        # The chains call the point of their start once, with the position that they start from.
        @test values[&quot;one_start&quot;] == 1
        @test values[&quot;start_gap&quot;] &lt; 1e-10
        @test values[&quot;noted&quot;] == 1
        @test values[&quot;centre_gap&quot;] &lt; 1e-10
        @test values[&quot;scatter_gap&quot;] &lt; 1e-8
    end
end

@testset &quot;what a state that an extension holds may not write, and what it is not given&quot; begin
    refused(f) = try
        f()
        &quot;&quot;
    catch err
        sprint(showerror, err)
    end
    build(; kwargs...) = reactive_nuts_method(; value_and_gradient=ext_target(), kwargs...)
    eye = Matrix(1.0I, 2, 2)
    # A name that the state was given and that the extension&#39;s text never assigns is no field of it.
    text = refused(() -&gt; build(observers=(forgets_start,), inputs=(; eye)))
    @test occursin(&quot;at the point \`observe_leaf!\` the observer \`forgets_start\` writes \`lone_centre\`, which is not its own&quot;, text)
    @test occursin(&quot;\`lone_centre\` is what \`moments\`, a state that \`forgets_start\` holds, was given to keep a value in, &quot; *
        &quot;and no text of \`forgets_start\` assigns it&quot;, text)
    # A value that a point passes is not the state&#39;s to write, also not through the name of an argument.
    text = refused(() -&gt; build(observers=(hands_position,)))
    @test occursin(r&quot;at the point \`observe_leaf!\` the observer \`hands_position\` writes \`[^\`]+\`, which is not its own&quot;, text)
    # A state is given what it reads where it is held; an extension carries nothing under a slot&#39;s name.
    # Two states that an observer holds do not write the same field of the observer&#39;s. Two of which one
    # writes it and the other reads it are built (\`sums_from_one_start\`, above).
    text = refused(() -&gt; build(observers=(sums_twice,)))
    @test occursin(r&quot;the observer \`sums_twice\` gives \`twin_\\w+\` to two states that it holds, \`sums\` and \`again\`&quot;, text)
    # The same where the update of the second state runs in the text of a third state, which was handed the second
    # (\`counts_twice\`): the refusal names the two states that the observer holds, and not the one between them.
    text = refused(() -&gt; build(observers=(counts_twice,)))
    @test occursin(r&quot;the observer \`counts_twice\` gives \`twice_\\w+\` to two states that it holds, \`counts\` and \`again\`&quot;, text)
    # What an equation of a held state fixed, no update of it assigns, also not through the receiver.
    text = refused(() -&gt; build(observers=(holds_fixed,)))
    @test occursin(&quot;\`mode\` is nothing, fixed when the method is built, and takes a value of the run here; &quot; *
        &quot;give the value of the run another name&quot;, text)
    # Nor does a state write a value that another state of the same observer keeps as its own, however its
    # update came by it. The check of that update refuses, with the words it has for the same write in the
    # text of a rule (\`rule_clears_anothers\`, \`rule_clears_told\`), and it names the state that keeps the
    # value. A second state that only reads the value is built, given it or told it (\`sums_read_by_another\`,
    # \`sums_told_to_another\`, above). First: the observer gave the state the value where it is held.
    text = refused(() -&gt; build(observers=(sums_cleared_by_another,)))
    @test occursin(&quot;the state \`resets\`, which an extension holds, writes \`sums_delta\` in its update \`clear!\`, which is not its own&quot;, text)
    @test occursin(&quot;\`sums_delta\` is neither: \`sums\`, another state that the same text holds, keeps it as its own, as \`sums.delta\`&quot;, text)
    # The update is told the value where it is called, and assigns the name it is told.
    text = refused(() -&gt; build(observers=(sums_cleared_when_told,)))
    @test occursin(&quot;the state \`clears_told\`, which an extension holds, writes \`sums_delta\` in its update \`clear!\`, which is not its own&quot;, text)
    @test occursin(&quot;keeps it as its own, as \`sums.delta\`&quot;, text)
    # The words name the ways by which an update writes a field of the observer&#39;s own, and say what an
    # assignment to the name of an argument does when the method runs.
    @test occursin(&quot;and a field of the extension&#39;s own that the state was given where it is held: one of those which &quot; *
        &quot;the text of \`sums_cleared_when_told\` assigns&quot;, text)
    @test occursin(&quot;An assignment to the name of an argument leaves the caller&#39;s value as it is, and is refused here too. &quot; *
        &quot;Keep the value in a field of the state&#39;s own&quot;, text)
    # The update is handed the state that keeps the value, and assigns a field of it.
    text = refused(() -&gt; build(observers=(sums_cleared_when_handed,)))
    @test occursin(&quot;the state \`clears_handed\`, which an extension holds, writes \`sums_delta\` in its update \`clear!\`, which is not its own&quot;, text)
    # The update is handed the observer whole (\`hands_whole\`, above, is built): it writes what is the
    # observer&#39;s own and no other state&#39;s. The check at the point refuses an input of the header, and the
    # check of the update a value that another state keeps.
    text = refused(() -&gt; build(observers=(hands_header,), inputs=(; aim=0.8)))
    @test occursin(&quot;at the point \`observe_leaf!\` the observer \`hands_header\` writes \`aim\`, which is not its own&quot;, text)
    @test occursin(&quot;\`aim\` is an input in its header: an extension reads that and never assigns it, also not through a &quot; *
        &quot;state that it holds&quot;, text)
    text = refused(() -&gt; build(observers=(sums_cleared_through_whole,)))
    @test occursin(&quot;the state \`clears_through_whole\`, which an extension holds, writes \`sums_delta\` in its update \`clear!\`, &quot; *
        &quot;which is not its own&quot;, text)
    @test occursin(&quot;which an update also writes through the extension handed whole, as in \`whole.field = value\`. &quot; *
        &quot;\`sums_delta\` is neither: \`sums\`, another state that the same text holds, keeps it as its own, as \`sums.delta\`&quot;, text)
    # Nor is a value of the method read so. The name is the observer&#39;s there, and the words name the observer.
    text = refused(() -&gt; build(observers=(hands_to_peek,)))
    @test occursin(&quot;the observer \`hands_to_peek\` names \`n_states\`, which it does not take: \`n_states\` belongs to \`nuts\`&quot;, text)
    # A call with a dot is built in the text of a plain state only, and the refusal says so and what works.
    text = refused(() -&gt; build(observers=(calls_with_dot,)))
    @test occursin(&quot;no update \`call!\` is found here: the call names the state \`inner\` with a dot, and such a call is built &quot; *
        &quot;in the text of a plain state only&quot;, text)
    @test occursin(&quot;give that one an update that makes the call, as in \`step!(x) = call!(inner, x)\`, and call \`step!\` by &quot; *
        &quot;that state&#39;s name&quot;, text)
    text = refused(() -&gt; build(observers=(holds_bare,)))
    @test occursin(&quot;gate has no value for its input limit; pass it, or give it a default: the observer \`holds_bare\` &quot; *
        &quot;gives a state that it holds every value which the state keeps&quot;, text)
    # A count changes while the sums are used, so it is no input of the observer&#39;s header, though the state only reads it.
    text = refused(() -&gt; build(observers=(leaf_sums_uncounted,)))
    @test occursin(&quot;sums has no value for its input count; pass it, or give it a default: the observer &quot; *
        &quot;\`leaf_sums_uncounted\` gives a state that it holds every value which the state keeps&quot;, text)
    @test occursin(&quot;changes while the state is used is a field of the holder&#39;s own. The \`count\` of \`shifted_sums\` is one: &quot; *
        &quot;the holder&#39;s text sets it to 0 where it starts the sums and adds one to it beside each \`add!\`&quot;, text)
end

# ---- What the manual page says and no set above asks ------------------------
#
# Sentences of docs/src/extending.md that say what a text gives, that it is refused, or what is not there.

# The energy error of the last state, as the point passes it.
@kernel last_error() = begin
    observe_leaf!(; energy_error) = begin
        last_seen_error = energy_error
    end
end
# A log density that is \`BEYOND[]\` everywhere but at the start.
const BEYOND = Ref(0.0)
beyond_start(q, control) = (q == EXT_ARGS.position ? -dot(q, q) / 2 : BEYOND[], -q)
# A field that a leaf alone assigns and that nothing reads.
@kernel last_place() = begin
    observe_leaf!(; z) = begin
        last_position = z.position
    end
end
# Adds up the acceptance probabilities of the states that a leapfrog step adds.
@kernel adds_rates(step_size) = begin
    observe_initial!() = begin
        summed_rate = zero(step_size)
    end
    observe_leaf!(; energy_error) = begin
        one_rate = exp(min(energy_error, zero(energy_error)))
        summed_rate += one_rate
    end
end
# Hands the phase point whole to an update, which assigns a field of it.
@kernel stills() = begin
    still!(held) = begin
        held.momentum = zero(held.momentum)
        stilled = 1
    end
end
@kernel stills_point() = begin
    stiller = stills()
    observe_leaf!(; z) = begin
        still!(stiller, z)
    end
end
# The product of a vector with itself, in the two forms that the page has.
@kernel squares_itself(x) = begin
    go!() = begin
        marked = x * x&#39;
        doubled = 2 * (x * transpose(x))
    end
end

@testset &quot;what the manual page says of a text, where no set above asks it&quot; begin
    refused(f) = try
        f()
        &quot;nothing was refused&quot;
    catch err
        sprint(showerror, err)
    end
    build(; kwargs...) = reactive_nuts_method(; value_and_gradient=ext_target(), kwargs...)

    # The energy error at a state whose log density is not finite. One doubling from the start makes one such state.
    # Under every rule a log density that is not finite gives the error \`-Inf\`, and the state counts as rejected.
    unbounded = BlackBoxKernel(:eval; native=NativeBinding(beyond_start))
    for rule in (:dynamichmc, :stan, :blackjax)
        method = reactive_nuts_method(; value_and_gradient=unbounded, rule, observers=(last_error,))
        for value in (NaN, -Inf, Inf)
            BEYOND[] = value
            state = reactive_nuts_state(method; EXT_ARGS..., max_depth=1)
            run!(state, method)
            @test read!(state, :n_states) == 1
            @test read!(state, :last_seen_error) == -Inf
            @test read!(state, :acceptance_rate) == 0.0
        end
    end
    # Over several states the rate is their mean. From the mode of this target a leapfrog step only gains energy,
    # so no state counts as 1; from far out it loses energy too, and there \`min\` decides.
    for rule in (:dynamichmc, :stan, :blackjax)
        method = build(; rule, observers=(adds_rates,))
        for position in ([0.0, 0.0], [3.0, -3.0])
            state = reactive_nuts_state(method; EXT_ARGS..., position)
            run!(state, method)
            @test read!(state, :acceptance_rate) ≈ read!(state, :summed_rate) / read!(state, :n_states)
            iszero(position) &amp;&amp; @test read!(state, :n_states) &gt; 1 &amp;&amp; 0 &lt; read!(state, :acceptance_rate) &lt; 1
        end
    end

    # A list without \`outputs\` is for the method&#39;s own. It serves a field that \`observe_initial!\` starts, and a
    # resolve for one that a leaf alone assigns is refused with its name.
    method = build(observers=(leaf_count, last_place))
    counts, places = (nuts_outputs(method)..., :visited), (nuts_outputs(method)..., :last_position)
    own, listed = nuts_inputs(method), nuts_inputs(method; outputs=places)
    @test :last_position ∉ own &amp;&amp; :last_position in listed
    @test !isempty(resolve_method(method; valid=own, outputs=counts).inputs)
    message = refused(() -&gt; resolve_method(method; valid=own, outputs=places))
    @test occursin(&quot;source last_position&quot;, message)
    @test occursin(&quot;has no entry value&quot;, message)
    @test occursin(&quot;assign it on every path&quot;, message)
    @test :last_position in resolve_method(method; valid=listed, outputs=places).inputs

    # An array input takes an array of as many dimensions, by a state and by the prototypes.
    sized = build(observers=(over_edges,), inputs=(; edges=zeros(6)))
    start = (; logdensity=first(ext_gaussian(EXT_ARGS.position, ())), gradient=-EXT_ARGS.position)
    @test reactive_nuts_prototypes(sized; EXT_ARGS..., start..., inputs=(; edges=[0.1, 0.2])).edges == [0.1, 0.2]
    for edges in (zeros(2, 1), fill(0.1), 0.1), take in (reactive_nuts_state,
            (m; kwargs...) -&gt; reactive_nuts_prototypes(m; start..., kwargs...))
        text = refused(() -&gt; take(sized; EXT_ARGS..., inputs=(; edges)))
        @test occursin(&quot;the input \`edges\` of this method is a \`Vector{Float64}\`&quot;, text)
        @test occursin(&quot;an array takes an array of as many dimensions&quot;, text)
    end

    # The phase point that an update is handed whole is no copy, and every field of it is the method&#39;s.
    @test occursin(&quot;at the point \`observe_leaf!\` the observer \`stills_point\` writes \`momentum\`, which is not its own&quot;,
        refused(() -&gt; build(observers=(stills_point,))))

    x = [1.0, 2.0, 3.0]
    squared = compile_state_transition(squares_itself, :go!, (; x); outputs=(:marked, :doubled))
    for (marked, doubled) in (values(run!(squared)), values(transition!(prepare_julia(squared))))
        @test marked ≈ x * x&#39; &amp;&amp; doubled ≈ 2 * (x * x&#39;)
    end

    # A chain is built at its prototype and holds a field of the squared dimension, which a NUTS state refuses.
    unit = BlackBoxKernel(:value_and_gradient; native=NativeBinding(ext_gaussian))
    prototype = fixed_dense_prototype(Float64, 2; segment_evaluations=8, warmup=40, n_draws=12, max_tree_depth=3)
    dense = fixed_dense_method(; value_and_gradient=unit, prototype, observers=(keeps_products,))
    chain = fixed_dense_state(dense, prototype; key=UInt64(5), sampling_key=UInt64(6), position=[0.25, -0.5])
    foreach(_ -&gt; run!(chain, dense.method), 1:3)
    products = reshape(read!(chain, :products), 2, 2)
    @test any(!iszero, products) &amp;&amp; products[1, 1] * products[2, 2] ≈ products[1, 2]^2

    # What the page says is not there: an export of an accumulator, \`hints\` on a builder that takes observers, and
    # another step-size rule for the fixed-metric chain. And what is there: the names a package writes for a rule.
    exported(name) = Base.isexported(R, name)
    @test !any(exported, (:welford, :dual_averaging, :shifted_sums))
    @test all(exported, (:NUTSRule, :DynamicHMCRule, :StanRule, :BlackJAXRule, :nuts_pieces))
    warm = warmuphmc_prototype(Float64, 2; n_draws=8, n_evaluations=48, recording_target=8, max_tree_depth=3,
        segment_evaluations=8, segment_length=8)
    # The warm-up collects the keywords that it does not know and refuses them in words of its own.
    unknown(name, builder; kwargs...) = (text = refused(() -&gt; builder(; value_and_gradient=unit, kwargs...));
        occursin(&quot;unsupported keyword argument \\&quot;$name\\&quot;&quot;, text) || occursin(&quot;has no keyword \`$name\`&quot;, text))
    for (builder, more) in ((reactive_nuts_method, (;)), (nuts_segment_method, (;)), (nuts_advance_method, (;)),
            (warmuphmc_method, (; prototype=warm)), (fixed_dense_method, (; prototype)))
        @test unknown(&quot;hints&quot;, builder; more..., hints=(;))
        # Asked of its methods, since a call would build one.
        @test :observers in reduce(union, Base.kwarg_decl.(methods(builder)))
    end
    @test unknown(&quot;step_size_rule&quot;, fixed_dense_method; prototype, step_size_rule=kept_step)
end

end # module KernelExtensions
</code></pre></details><details class="kernel-full-source"><summary>The state that holds the NUTS tree, with its tests</summary><a href="/ReactiveKernelMethods.jl/dev/files/test/nuts_tree.jl" download="nuts_tree.jl">Download nuts_tree.jl</a><pre tabindex="0" aria-label="nuts_tree.jl"><code># The NUTS tree that a state of an author&#39;s own holds (src/nuts_tree.jl,
# src/kernel_configured.jl). Runs in the suite (runtests.jl) and alone:
#
#     julia --project test/nuts_tree.jl
#
# With RK_JAX_PYTHON set to a Python that has JAX, the emitted modules are also
# run there.
module HeldNUTSTree
using LinearAlgebra: Diagonal, Symmetric, dot
using Random: Xoshiro
using Test
using ReactiveKernelMethods, ReactiveKernelsJAX
using ReactiveKernelMethods: @kernel, compile_state_transition, nuts_tree
include(&quot;portable_gaussian.jl&quot;)

# The text of the manual page &quot;Adding code to a sampler&quot;.
@kernel scaled_nuts(z, scales, trajectories, visited; step_size, max_depth, key, window) = begin
    tree = nuts(z; step_size, max_depth, key, observe_leaf! = see!)
    see!(; z, energy_error) = begin
        visited += 1
    end
    step!() = begin
        step!(tree)
        states = tree.n_states
        trajectories += 1
        if trajectories == window
            z.inverse_mass = scales .* scales
            trajectories = 0
        end
    end
end

# The tree alone, and every value that it gives to its holder.
@kernel returns_all(z; step_size, max_depth, key) = begin
    tree = nuts(z; step_size, max_depth, key)
    step!() = begin
        step!(tree)
        position, logdensity, gradient, energy = tree.position, tree.logdensity, tree.gradient, tree.energy
        momentum0, n_states, depth = tree.momentum0, tree.n_states, tree.depth
        num_doublings, diverged, turning = tree.num_doublings, tree.diverged, tree.turning
        acceptance_rate = tree.acceptance_rate
        left_position, left_momentum = tree.left_position, tree.left_momentum
        left_logdensity, left_gradient = tree.left_logdensity, tree.left_gradient
        right_position, right_momentum = tree.right_position, tree.right_momentum
        right_logdensity, right_gradient = tree.right_logdensity, tree.right_gradient
    end
end

const RULES, METRICS = (:dynamichmc, :stan, :blackjax), (:diagonal, :dense)
const POSITION, PRECISION = [0.3, -0.2, 0.5], [1.0, 0.25, 4.0]
mass(metric, scales=ones(3)) = metric === :dense ? Matrix(Diagonal(scales)) + 0.1 * [i != j for i in 1:3, j in 1:3] : scales
gaussian_unit(q, control) = (-dot(q, q) / 2, -q)      # a target that reads no control
phase(metric; more...) = (; position=POSITION, inverse_mass=mass(metric), control=PRECISION, more...)
tree(rule, metric; more...) = nuts_tree(; value_and_gradient=TARGET, rule, metric, more...)
given(out, names) = NamedTuple{names}(map(n -&gt; getproperty(out, n), names))
# A compiled program against the interpreter. Both make the same trajectory, and a log density can differ in its last digit:
# the program&#39;s \`dot\` rounds each product and its sum once, and that of BLAS does so on some processors only.
agree(a, b) = a isa Union{AbstractFloat,AbstractArray{&lt;:AbstractFloat}} ? isapprox(a, b; rtol=1e-12) : a == b
agree(a::NamedTuple, b::NamedTuple) = keys(a) == keys(b) &amp;&amp; all(map(agree, values(a), values(b)))

# The same transition by the package&#39;s own method.
function by_itself(method, z, key; step_size, max_depth, threshold=1000)
    state = reactive_nuts_state(method; key, z.position, z.control, step_size, z.inverse_mass, max_depth,
        divergence_threshold=threshold)
    run!(state, method)
    NamedTuple{nuts_outputs(method)}(map(n -&gt; copy(read!(state, n)), nuts_outputs(method)))
end

@testset &quot;a held tree makes the transition of reactive_nuts_method&quot; begin
    @testset &quot;$rule with a $metric metric&quot; for rule in RULES, metric in METRICS
        plain = reactive_nuts_method(; value_and_gradient=TARGET, rule, metric)
        names = nuts_outputs(plain)
        settings = (; step_size=0.3, max_depth=5)
        z = phase(metric)
        method = compile_state_transition(returns_all, :step!, (; z, settings..., key=UInt64(1));
            bindings=(; nuts=tree(rule, metric)), outputs=(:z, names...))
        compiled = prepare_julia(method)
        # Ordinary trees, one that reaches the depth limit and one that diverges.
        for (key, step_size) in ((1, 0.3), (2, 0.9), (3, 0.01), (4, 60.0))
            wanted = by_itself(plain, z, UInt64(key); step_size, max_depth=5)
            seen = run!(method; key=UInt64(key), step_size)
            @test given(seen, names) == wanted
            @test seen.z == (; wanted.position, z.inverse_mass, z.control)
            @test agree(given(transition!(compiled; key=UInt64(key), step_size), names), wanted)
        end
        @test by_itself(plain, z, UInt64(4); step_size=60.0, max_depth=5).diverged
    end
end

@testset &quot;a held tree computes in its float type ($rule)&quot; for rule in RULES
    T = Float32
    z, scales = (; position=T.(POSITION), inverse_mass=ones(T, 3)), T[1.5, 0.7, 0.4]
    settings = (; step_size=T(0.3), max_depth=5)
    method = compile_state_transition(scaled_nuts, :step!,
        (; z, scales, trajectories=0, visited=0, settings..., key=UInt64(1), window=1);
        bindings=(; nuts=nuts_tree(; value_and_gradient=gaussian_unit, rule, float_type=T)), outputs=(:z, :states))
    wanted = by_itself(reactive_nuts_method(; value_and_gradient=gaussian_unit, rule, float_type=T),
        (; z..., control=nothing), UInt64(1); settings..., threshold=T(1000))
    # \`===\` on the elements holds the type as well as the value.
    out = transition!(prepare_julia(method))
    @test all(map(===, out.z.position, wanted.position)) &amp;&amp; all(map(===, out.z.inverse_mass, scales .* scales))
    @test out == run!(method) &amp;&amp; out.states == wanted.n_states
end

# \`visited\` counts over all transitions, \`states\` those of the last one.
@testset &quot;a metric assigned after a window serves the next transition&quot; begin
    @testset &quot;$rule with a $metric metric&quot; for rule in RULES, metric in METRICS
        plain = reactive_nuts_method(; value_and_gradient=TARGET, rule, metric)
        scales = sqrt.(mass(metric, [1.5, 0.7, 0.4]))
        settings = (; step_size=0.4, max_depth=5)
        # With the density and the gradient that belong to the position, and without them.
        logdensity, gradient = gaussian(POSITION, PRECISION)
        @testset &quot;$(keys(z))&quot; for z in (phase(metric), phase(metric; logdensity, gradient))
            method = compile_state_transition(scaled_nuts, :step!,
                (; z, scales, trajectories=0, visited=0, settings..., key=UInt64(1), window=2);
                bindings=(; nuts=tree(rule, metric)), outputs=(:z, :trajectories, :visited, :states))
            compiled = prepare_julia(method)
            for step in (values -&gt; run!(method; values...), values -&gt; transition!(compiled; values...))
                carried, alone = (; z, trajectories=0, visited=0), phase(metric)
                leaves = 0
                for i in 1:5
                    key = UInt64(40 + i)
                    out = step((; carried..., key))
                    wanted = by_itself(plain, alone, key; settings...)
                    leaves += wanted.n_states
                    alone = merge(alone, (; position=wanted.position,
                        inverse_mass=iseven(i) ? scales .* scales : alone.inverse_mass))
                    @test (out.z.position, out.z.inverse_mass) == (alone.position, alone.inverse_mass)
                    @test keys(out.z) == keys(z)
                    haskey(z, :gradient) &amp;&amp;
                        @test agree(out.z.logdensity, wanted.logdensity) &amp;&amp; out.z.gradient == wanted.gradient
                    @test (out.trajectories, out.visited, out.states) == (i % 2, leaves, wanted.n_states)
                    carried = deepcopy((; out.z, out.trajectories, out.visited))
                end
            end
        end
    end
end

@testset &quot;a transition from a known density does not ask for it again&quot; begin
    calls = Ref(0)
    counted(q, control) = (calls[] += 1; gaussian(q, control))
    logdensity, gradient = gaussian(POSITION, PRECISION)
    for (more, first_state) in (((;), 1), ((; logdensity, gradient), 0))
        method = compile_state_transition(returns_all, :step!,
            (; z=phase(:diagonal; more...), step_size=0.3, max_depth=5, key=UInt64(1));
            bindings=(; nuts=nuts_tree(; value_and_gradient=counted)), outputs=(:n_states,))
        compiled = prepare_julia(method)
        for step in (() -&gt; run!(method), () -&gt; transition!(compiled))
            calls[] = 0
            out = step()
            @test calls[] == out.n_states + first_state
        end
    end
end

# A listener takes what an observer takes. Both keep the same three values.
@kernel leaf_facts() = begin
    observe_initial!(; z) = begin
        first_energy, worst, last_index, density = z.energy, zero(z.energy), 0, zero(z.energy)
    end
    observe_leaf!(; z, energy_error, index) = begin
        worst = min(worst, energy_error)
        last_index = index
        density += z.logdensity
    end
end
@kernel tells_facts(z; step_size, max_depth, key) = begin
    tree = nuts(z; step_size, max_depth, key, observe_initial! = start!, observe_leaf! = see!)
    start!(; z) = begin
        first_energy, worst, last_index, density = z.energy, zero(z.energy), 0, zero(z.energy)
    end
    see!(; z, energy_error, index) = begin
        worst = min(worst, energy_error)
        last_index = index
        density += z.logdensity
    end
    step!() = begin
        step!(tree)
    end
end
@testset &quot;a holder&#39;s listener hears what an observer hears ($rule)&quot; for rule in RULES
    facts = (:first_energy, :worst, :last_index, :density)
    watched = reactive_nuts_method(; value_and_gradient=TARGET, rule, observers=(leaf_facts,))
    z = phase(:diagonal)
    method = compile_state_transition(tells_facts, :step!, (; z, step_size=0.5, max_depth=5, key=UInt64(1));
        bindings=(; nuts=tree(rule, :diagonal)), outputs=facts)
    for (key, step_size) in ((8, 0.5), (9, 60.0))
        state = reactive_nuts_state(watched; key=UInt64(key), z.position, z.control, step_size, z.inverse_mass, max_depth=5)
        run!(state, watched)
        @test values(given(run!(method; key=UInt64(key), step_size), facts)) == map(n -&gt; read!(state, n), facts)
    end
end

# Two trees of one state, each with its own rule, metric, limits and threshold. One has no listener.
@kernel two_trees(a, b, seen; step_size, max_depth, key, small_step, few, threshold, second_key) = begin
    here = stan(a; step_size, max_depth, key, observe_leaf! = see!)
    there = jax(b; step_size=small_step, max_depth=few, key=second_key, divergence_threshold=threshold)
    see!(; energy_error) = begin
        seen += 1
    end
    step!() = begin
        step!(here)
        step!(there)
        states, others, stopped = here.n_states, there.n_states, there.diverged
    end
end
# Two trees that move one phase point in turn.
@kernel in_turn(z; step_size, max_depth, key, small_step, second_key) = begin
    coarse = stan(z; step_size, max_depth, key)
    fine = jax(z; step_size=small_step, max_depth, key=second_key)
    step!() = begin
        step!(coarse)
        middle = coarse.position
        step!(fine)
    end
end
@testset &quot;two trees keep their settings apart&quot; begin
    stan, jax = tree(:stan, :diagonal), tree(:blackjax, :dense)
    first_alone = reactive_nuts_method(; value_and_gradient=TARGET, rule=:stan)
    second_alone = reactive_nuts_method(; value_and_gradient=TARGET, rule=:blackjax, metric=:dense)
    a, b = phase(:diagonal), (; position=[0.1, 0.4], inverse_mass=[1.0 0.2; 0.2 0.5], control=[1.0, 3.0])
    method = compile_state_transition(two_trees, :step!, (; a, b, seen=0, step_size=0.3, max_depth=5, key=UInt64(1),
            small_step=0.2, few=2, threshold=1000.0, second_key=UInt64(2));
        bindings=(; stan, jax), outputs=(:a, :b, :seen, :states, :others, :stopped))
    for threshold in (1000.0, 1e-6)
        out = run!(method; threshold)
        one = by_itself(first_alone, a, UInt64(1); step_size=0.3, max_depth=5)
        two = by_itself(second_alone, b, UInt64(2); step_size=0.2, max_depth=2, threshold)
        @test (out.a.position, out.b.position) == (one.position, two.position)
        @test (out.seen, out.states, out.others, out.stopped) == (one.n_states, one.n_states, two.n_states, two.diverged)
    end
    z = phase(:diagonal)
    both = compile_state_transition(in_turn, :step!, (; z, step_size=0.3, max_depth=5, key=UInt64(1), small_step=0.2,
        second_key=UInt64(2)); bindings=(; stan, jax=tree(:blackjax, :diagonal)), outputs=(:z, :middle))
    out = run!(both)
    one = by_itself(first_alone, z, UInt64(1); step_size=0.3, max_depth=5)
    two = by_itself(reactive_nuts_method(; value_and_gradient=TARGET, rule=:blackjax), merge(z, (; one.position)),
        UInt64(2); step_size=0.2, max_depth=5)
    @test (out.middle, out.z.position) == (one.position, two.position)
    # One phase point has one target.
    @test_throws &quot;were made with other targets, metrics or float types&quot; compile_state_transition(in_turn, :step!,
        (; z, step_size=0.3, max_depth=5, key=UInt64(1), small_step=0.2, second_key=UInt64(2));
        bindings=(; stan, jax=nuts_tree(; value_and_gradient=gaussian)), outputs=(:z,))
end

# A phase point that the holder joins from its own inputs, and a holder that another state holds.
@kernel joins_a_point(position, scales; step_size, max_depth, key) = begin
    point = (; position, inverse_mass=scales)
    tree = nuts(point; step_size, max_depth, key)
    step!() = begin
        step!(tree)
        scales = 2 .* scales
    end
end
@kernel counts_states(z; step_size, max_depth, key) = begin
    tree = nuts(z; step_size, max_depth, key)
    count!() = begin
        step!(tree)
        states = tree.n_states
    end
end
@kernel holds_the_holder(z; step_size, max_depth, key) = begin
    part = counts_states(z; step_size, max_depth, key)
    step!() = begin
        count!(part)
        states = part.states
    end
end
@testset &quot;a joined phase point, and a holder that is held&quot; begin
    settings = (; step_size=0.3, max_depth=5, key=UInt64(1))
    nuts = nuts_tree(; value_and_gradient=gaussian_unit)
    z = (; position=POSITION, inverse_mass=ones(3))
    wanted = by_itself(reactive_nuts_method(; value_and_gradient=gaussian_unit), (; z..., control=nothing), UInt64(1);
        step_size=0.3, max_depth=5)
    joined = compile_state_transition(joins_a_point, :step!, (; position=POSITION, scales=ones(3), settings...);
        bindings=(; nuts), outputs=(:position, :scales))
    @test run!(joined) == transition!(prepare_julia(joined)) == (; wanted.position, scales=2 * ones(3))
    held = compile_state_transition(holds_the_holder, :step!, (; z, settings...); bindings=(; nuts), outputs=(:z, :states))
    @test run!(held) == transition!(prepare_julia(held)) ==
        (; z=(; wanted.position, z.inverse_mass), states=wanted.n_states)
end

@kernel reads_inside(z; step_size, max_depth, key) = begin
    tree = nuts(z; step_size, max_depth, key)
    step!() = begin
        step!(tree)
        waiting = tree.pending
    end
end
@kernel assigns_inside(z; step_size, max_depth, key) = begin
    tree = nuts(z; step_size, max_depth, key)
    step!() = begin
        step!(tree)
        tree.n_states = 0
    end
end
@kernel calls_inside(z; step_size, max_depth, key) = begin
    tree = nuts(z; step_size, max_depth, key)
    step!() = begin
        begin_transition!(tree)
    end
end
@kernel moves_the_metric(z; step_size, max_depth, key) = begin
    tree = nuts(z; step_size, max_depth, key, observe_leaf! = see!)
    see!(; energy_error) = begin
        z.inverse_mass = 2 .* z.inverse_mass
    end
    step!() = begin
        step!(tree)
    end
end
# A listener that writes no value of the transition itself, but one from which an equation computes such a value.
@kernel moves_the_step(z, log_step; max_depth, key) = begin
    step_size = exp(log_step)
    tree = nuts(z; step_size, max_depth, key, observe_leaf! = see!)
    see!(; energy_error) = begin
        log_step -= 0.1
    end
    step!() = begin
        step!(tree)
    end
end
@kernel moves_the_scales(position, scales; step_size, max_depth, key) = begin
    variances = scales .* scales
    inverse_mass = 2 .* variances
    point = (; position, inverse_mass)
    tree = nuts(point; step_size, max_depth, key, observe_leaf! = see!)
    see!(; energy_error) = begin
        scales = 1.1 .* scales
    end
    step!() = begin
        step!(tree)
    end
end
# The same equation, a listener that counts, and a new step size after the transition.
@kernel counts_beside(z, log_step, seen; max_depth, key) = begin
    step_size = exp(log_step)
    tree = nuts(z; step_size, max_depth, key, observe_leaf! = see!)
    see!(; energy_error) = begin
        seen += 1
    end
    step!() = begin
        step!(tree)
        log_step -= 0.1
    end
end
@kernel holds_a_counter(n) = begin
    count!() = begin
        n += 1
    end
end
@testset &quot;a listener reaches the transition through no equation&quot; begin
    settings = (; max_depth=5, key=UInt64(1))
    build(text, inputs, outputs) = compile_state_transition(text, :step!, (; inputs..., settings...);
        bindings=(; nuts=nuts_tree(; value_and_gradient=gaussian_unit)), outputs)
    z = (; position=POSITION, inverse_mass=ones(3))
    # The refusal names what the listener writes, and what the transition reads of it.
    @test_throws(&quot;writes \`log_step\`, from which an equation computes \`step_size\`&quot;,
        build(moves_the_step, (; z, log_step=-1.0), (:z,)))
    @test_throws(&quot;writes \`scales\`, from which an equation computes \`inverse_mass\`&quot;,
        build(moves_the_scales, (; position=POSITION, scales=ones(3), step_size=0.3), (:position,)))
    beside = build(counts_beside, (; z, log_step=log(0.3), seen=0), (:z, :log_step, :seen))
    wanted = by_itself(reactive_nuts_method(; value_and_gradient=gaussian_unit), (; z..., control=nothing), UInt64(1);
        step_size=exp(log(0.3)), max_depth=5)
    @test run!(beside) == (; z=(; wanted.position, z.inverse_mass), log_step=log(0.3) - 0.1, seen=wanted.n_states)
end

# A depth limit that the holder&#39;s text names, one from \`constants\`, and one that an equation computes.
@kernel names_the_depth(z; step_size, key) = begin
    deep = 3
    tree = nuts(z; step_size, max_depth=deep, key)
    step!() = begin
        step!(tree)
        states = tree.n_states
    end
end
@kernel names_no_depth(z; step_size, key) = begin
    deep = 0
    tree = nuts(z; step_size, max_depth=deep, key)
    step!() = begin
        step!(tree)
        states = tree.n_states
    end
end
@kernel takes_the_depth(z; step_size, key) = begin
    tree = nuts(z; step_size, max_depth, key)
    step!() = begin
        step!(tree)
        states = tree.n_states
    end
end
@kernel computes_the_depth(z, half; step_size, key) = begin
    deep = 2 * half
    tree = nuts(z; step_size, max_depth=deep, key)
    step!() = begin
        step!(tree)
        states = tree.n_states
    end
end
@testset &quot;a depth limit that is known when the method is built&quot; begin
    z = (; position=POSITION, inverse_mass=ones(3))
    build(text; more...) = compile_state_transition(text, :step!, (; z, step_size=0.01, key=UInt64(1));
        bindings=(; nuts=nuts_tree(; value_and_gradient=gaussian_unit)), outputs=(:z, :states), more...)
    # So small a step reaches the limit.
    wanted = by_itself(reactive_nuts_method(; value_and_gradient=gaussian_unit), (; z..., control=nothing), UInt64(1);
        step_size=0.01, max_depth=3)
    @test wanted.n_states == 7
    for method in (build(names_the_depth), build(takes_the_depth; constants=(; max_depth=3)))
        @test run!(method) == transition!(prepare_julia(method)) == (; z=(; wanted.position, z.inverse_mass), states=7)
    end
    @test_throws &quot;\`tree.max_depth\` must be in 1:62, and the text gives it 0&quot; build(names_no_depth)
    @test_throws &quot;\`tree.max_depth\` must be in 1:62, and \`constants\` gives it 0&quot; build(takes_the_depth;
        constants=(; max_depth=0))
    # Each rule keeps an array with an entry for each depth, whose length the build has to know.
    for rule in RULES
        @test_throws &quot;the build has no number of entries for this array&quot; compile_state_transition(computes_the_depth,
            :step!, (; z, half=1, step_size=0.01, key=UInt64(1)); outputs=(:states,),
            bindings=(; nuts=nuts_tree(; value_and_gradient=gaussian_unit, rule)))
    end
end

# Values of the holder under names that the build could give to a function of the tree or to a value of its phase point.
@kernel takes_a_target(z, tree_target; step_size, max_depth, key) = begin
    tree = nuts(z; step_size, max_depth, key)
    step!() = begin
        step!(tree)
        off = tree.acceptance_rate - tree_target
    end
end
@kernel keeps_a_target(z; step_size, max_depth, key) = begin
    tree = nuts(z; step_size, max_depth, key)
    step!() = begin
        step!(tree)
        tree_target = tree.acceptance_rate
        z_velocity = 2 * tree_target
        tree_depth = 10 * tree.depth
        tree_left_position = 10 .* tree.left_position
        depth, left = tree.depth, tree.left_position
    end
end
@kernel holds_the_target(z; step_size, max_depth, key) = begin
    part = keeps_a_target(z; step_size, max_depth, key)
    step!() = begin
        step!(part)
        rate = part.tree_target
    end
end
@testset &quot;the holder&#39;s names stay its own&quot; begin
    z, settings = (; position=POSITION, inverse_mass=ones(3)), (; step_size=0.9, max_depth=5, key=UInt64(1))
    build(text, more, outputs) = compile_state_transition(text, :step!, (; z, more..., settings...);
        bindings=(; nuts=nuts_tree(; value_and_gradient=gaussian_unit)), outputs)
    wanted = by_itself(reactive_nuts_method(; value_and_gradient=gaussian_unit), (; z..., control=nothing), UInt64(1);
        step_size=0.9, max_depth=5)
    rate, moved = wanted.acceptance_rate, (; wanted.position, z.inverse_mass)
    for (method, out) in (
            build(takes_a_target, (; tree_target=0.8), (:z, :off, :tree_target)) =&gt;
                (; z=moved, off=rate - 0.8, tree_target=0.8),
            build(keeps_a_target, (;), (:z, :tree_target, :z_velocity, :tree_depth, :tree_left_position, :depth, :left)) =&gt;
                (; z=moved, tree_target=rate, z_velocity=2 * rate, tree_depth=10 * wanted.depth,
                    tree_left_position=10 .* wanted.left_position, wanted.depth, left=wanted.left_position),
            build(holds_the_target, (;), (:z, :rate)) =&gt; (; z=moved, rate))
        @test run!(method) == transition!(prepare_julia(method)) == out
    end
    # A field that the phase point does not know comes back as it was.
    weighed = compile_state_transition(returns_all, :step!, (; z=(; z..., weight=2.5), settings...);
        bindings=(; nuts=nuts_tree(; value_and_gradient=gaussian_unit)), outputs=(:z,))
    @test run!(weighed).z == (; moved..., weight=2.5)
    # One that follows from the momentum has no value to come in with.
    for more in ((; energy=1.0), (; velocity=ones(3)))
        @test_throws &quot;\`$(only(keys(more)))\` of the phase point follows from the momentum&quot; compile_state_transition(
            returns_all, :step!, (; z=(; z..., more...), settings...);
            bindings=(; nuts=nuts_tree(; value_and_gradient=gaussian_unit)), outputs=(:z,))
    end
end

struct AnotherRule &lt;: NUTSRule end
@testset &quot;what a held tree refuses&quot; begin
    settings = (; step_size=0.3, max_depth=5, key=UInt64(1))
    build(text, z=phase(:diagonal); nuts=tree(:stan, :diagonal), outputs=(:z,), more...) =
        compile_state_transition(text, :step!, (; z, settings..., more...); bindings=(; nuts), outputs)
    @test_throws &quot;\`tree.pending\` is no value that \`nuts_tree(...)\` gives&quot; build(reads_inside)
    @test_throws &quot;\`tree.n_states\` is a value that \`nuts_tree(...)\` gives to read&quot; build(assigns_inside)
    @test_throws &quot;has no update \`begin_transition!\`&quot; build(calls_inside)
    @test_throws &quot;listens at the point \`observe_leaf!\`, inside a transition, and writes&quot; build(moves_the_metric)
    # A state by itself is no binding, as before.
    @test_throws &quot;\`bindings\` gives \`nuts\` a state&quot; build(returns_all; nuts=holds_a_counter)
    @test_throws &quot;has no \`inverse_mass\`&quot; build(returns_all, (; position=POSITION))
    @test_throws &quot;made for a matrix of Float64&quot; build(returns_all; nuts=tree(:stan, :dense))
    @test_throws &quot;made for a vector of Float32&quot; build(returns_all; nuts=tree(:stan, :diagonal; float_type=Float32))
    @test_throws DimensionMismatch build(returns_all, (; position=POSITION, inverse_mass=ones(2)))
    @test_throws &quot;is a rule type of another package&quot; tree(AnotherRule(), :diagonal)
    @test_throws &quot;takes a key for each transition&quot; tree(:stan, :diagonal; randomness=nuts_randomness(:stream))
    @test_throws &quot;does not take \`metric=:lowrank\` yet&quot; tree(:stan, :lowrank)
    @test_throws &quot;unknown metric&quot; tree(:stan, :round)
    method = build(returns_all)
    @test_throws &quot;max_depth must be in&quot; run!(method; max_depth=0)
end

# The variates of a transition as its key, so that JAX and Julia compute from the same numbers.
function variates(seed, depth)
    rng = Xoshiro(seed)
    (randn(rng, 3), rand(rng, Bool, depth), rand(rng, 2^depth - 1), rand(rng, depth))
end
literal(x::Bool) = x ? &quot;True&quot; : &quot;False&quot;
literal(x::Integer) = &quot;np.int64($x)&quot;
literal(x::AbstractFloat) = &quot;np.float64($(repr(Float64(x))))&quot;
literal(x::AbstractVector) = &quot;np.array([$(join(map(literal, x), &quot;, &quot;))])&quot;
literal(x::AbstractMatrix) = &quot;np.array([$(join(map(literal, eachrow(x)), &quot;, &quot;))])&quot;
literal(x::Union{Tuple,NamedTuple}) = &quot;($(join(map(literal, values(x)), &quot;, &quot;)),)&quot;
returned(x) = literal(x)
returned(x::NamedTuple) = &quot;{$(join((&quot;\\&quot;$k\\&quot;: $(returned(v))&quot; for (k, v) in pairs(x)), &quot;, &quot;))}&quot;
@testset &quot;the emitted JAX module of a holder gives its values&quot; begin
    depth, cases = 4, Any[]
    for rule in RULES, metric in METRICS
        z = phase(metric)
        inputs = (; z, scales=sqrt.(mass(metric, [1.5, 0.7, 0.4])), trajectories=0, visited=0, step_size=0.4,
            max_depth=depth, key=variates(1, depth), window=1)
        method = compile_state_transition(scaled_nuts, :step!, inputs; outputs=(:z, :trajectories, :visited, :states),
            bindings=(; nuts=tree(rule, metric; randomness=nuts_randomness(:injected_graph))))
        push!(cases, (&quot;$(rule)_$metric&quot;, method, deepcopy(run!(method))))
        # The default draws are functions of a JAX module of the package.
        native = compile_state_transition(scaled_nuts, :step!, merge(inputs, (; key=UInt64(1)));
            outputs=(:z, :states), bindings=(; nuts=tree(rule, metric)))
        @test occursin(&quot;def &quot;, jax_source(native))
    end
    python = get(ENV, &quot;RK_JAX_PYTHON&quot;, &quot;&quot;)
    if isempty(python)
        @test_skip &quot;set RK_JAX_PYTHON to run the emitted modules&quot;
    else
        mktempdir() do dir
            open(joinpath(dir, &quot;cases.py&quot;), &quot;w&quot;) do io
                println(io, &quot;import numpy as np\\nCASES = [&quot;)
                for (name, method, out) in cases
                    write(joinpath(dir, &quot;case_$name.py&quot;), jax_source(method))
                    results = join(map(returned, values(out)), &quot;, &quot;)
                    println(io, &quot;    (\\&quot;$name\\&quot;, &quot;, literal(method.inputs), &quot;, (&quot;, results, &quot;), ()),&quot;)
                end
                println(io, &quot;]&quot;)
            end
            # The runner of update_syntax.jl: each module under jit, against the values given here.
            @test success(pipeline(\`$python $(joinpath(@__DIR__, &quot;update_syntax.py&quot;)) $dir\`; stdout, stderr))
        end
    end
end

end
</code></pre></details>`,92)]])}]]);export{i as __pageData,a as default};