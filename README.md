# ReactiveKernelMethods.jl

Reactive methods built from ReactiveKernels computations and explicit sampler
interfaces. The package is being rebuilt for native Julia and JAX, starting
with online adaptive partial centring.

The previous iterative compiler and sampler packages are preserved unchanged
in `backup/2026-11-15/`. They are not loaded by the fresh package.

## Reactive state

A `MethodGraph` contains named source and derived `Quantity` values. A derived
quantity has ordered dependencies and either a `PureKernel` (a prepared RK
specification) or a `BlackBoxKernel` (one implementation per target).
`read!` computes only an invalid requested quantity and its dependencies.
`assign!` publishes a replacement and invalidates its transitive dependents.
Values passed in or read out are read-only; later updates do not overwrite them.

```julia
using ReactiveKernels, ReactiveKernelMethods

@kernel shift(x::Float64, control::Float64) = begin
    shifted = x + control
end
kernel = PureKernel(shift; have=(:x, :control), want=:shifted)
graph = MethodGraph([
    Quantity(:x), Quantity(:control), Quantity(:iterations),
    Quantity(:next, (:x, :control), kernel),
])
method = MethodSpec(graph, Repeat(:iterations, Assign(:x, :next)))
state = MethodState(graph; x=1.0, control=0.5, iterations=4)
run!(state, method)
read!(state, :x) # 3.0
write("method.py", jax_source(method))
```

`Sequence`, `Transition`, `Repeat`, `Choose` and `Publish` describe state updates and
control flow once. Native execution reads that definition; JAX emission lowers
it to explicit value/validity carries and `lax.fori_loop` / `lax.cond`.
Pure numerical code is emitted by ReactiveKernels. A black-box implementation
is imported from its declared Python module.

The generated module's `initialize(**values)` needs every source value. It
computes missing derived shape/dtype prototypes once during setup, then marks
derived caches invalid. Supplying explicit prototypes avoids those setup calls.
For example, pass `next=0.0` with the three sources in the method above.
`jax.jit(module.run)` returns a new state without changing the input state.
`module.bind(name=callable)` replaces a declared black-box implementation before
compilation. Cache structures, shapes and dtypes must remain fixed during a run.

## Centring primitives

`centering_primitives()` provides prepared kernels for the map, inverse,
candidate observations, weighted centred moments, moment merging, losses and
selection. `jax_kernels(centering_primitives())` emits the same kernels as a
standalone Python module; `generated/centering_kernels.py` is checked in.

Controls use `0` for non-centred and `1` for centred. Locations and log scales
must be evaluated in the model frame, in dependency order for a hierarchy.
Selection minimizes finite position–gradient correlations and retains the
current control if every candidate loss is nonfinite. The accumulator counts
trajectory groups separately from observation weights; fewer than three groups
produce an unavailable (`NaN`) loss. No observations are silently filtered.

## Adaptive window method

`adaptive_centering_method` composes the pure model-frame map, inverse,
log-Jacobian and geometry with opaque sampler initialization, transition and
tuning bindings. Native `native_adaptive_nuts(problem_factory)` uses WarmupHMC;
Python's `rkm_blackjax.make_adaptive_nuts(logdensity_factory)` uses BlackJAX.
Both factories take controls and return the sampler-frame target, including the
map's log Jacobian. The bindings own NUTS and linear metric/step-size tuning;
each window starts from the step size and diagonal metric the previous window
ended with (natively, WarmupHMC's own initial search finds the step size under
that metric).

The result is a `QuorumMethod`: one per-chain round of `window_length`
transitions, run in lockstep over a batch of chains. Each chain moves through
its own phases: centring windows, one terminal tuning window, sampling with
adaptation frozen, then completed (or exhausted). Each centring window scores
its retained draws and ends with WarmupHMC's marginal-scale test: in the frame
of the metric the window started with, every coordinate's scale
`sqrt(sd(q) / sd(g))` is computed from the window's positions and gradients,
and the window converges when the largest over the smallest is below
`variance_cond_target` (2, as WarmupHMC). A window that fails selects new
controls and publishes them with the current model point; reactive invalidation
resets the sampler frame. A converged chain keeps its controls, as WarmupHMC
re-selects centring only at windows that restart. As in WarmupHMC, every
sampling round except the one that reaches `n_draws` is tested against the
frozen metric too; a failing round restarts warm-up where the chain is, drops
its retained draws, selects controls from that round's evidence and counts as a
window. A chain that spends `max_windows` (16) windows without completing is
exhausted.

`run!(states, method; min_completed)` runs rounds until `min_completed` chains
are admitted or none is active, then settles the rest. Admission is WarmupHMC's
completion quorum (`completion_warmup_mcmc`), with its defaults: at most 10 %
of the retained draws divergent; a step size at least a tenth of the median of
the siblings that keep draws; and an estimated log mass (mean model-frame log
density plus the sum of log coordinate standard deviations) not more than
25 nats and 4 combined standard errors below the best sibling's. Statuses are
`CENTERING_STATUSES`: `admitted`, `stuck_divergence`, `stuck_stepsize`,
`stuck_low_mass`, `unconverged` (budget spent), `unfinished` (still running at
quorum), plus the transient `running` and `awaiting_reference`. Two details
differ from WarmupHMC: the batch is judged after each lockstep round, each
waiting chain against the statuses at the start of that pass; and the log
mass's standard error comes from batch means (at most 20 batches) instead of
the log density's ESS. The admission kernel is linear in the number of chains.
`jax_source(method)` emits the same loop as `run_quorum(states, min_completed,
thresholds)`, one `jax.lax.while_loop` over `jax.vmap` rounds. Under `vmap` a
finished or left-out chain's lane still computes (and discards) transitions
until the loop stops, so each transition costs as much as the slowest lane's.

`centering_state` builds one chain's native inputs (`schedule=:quorum`, or
`schedule=:fixed` for exactly `max_windows` windows, every chain kept when run
with the thresholds off); `python/rkm_state.py` supplies the corresponding
Python helpers, `quorum_thresholds`, `chain_batch` and `chain_report`.
Cell indices use the 1-based RK convention in both languages. The method
records each chain's window conditions, controls, restarts and separate
divergence totals for warm-up (including terminal tuning) and retained sampling.

`examples/centering_definition.jl` defines a three-coordinate triangular example.
`generated/adaptive_centering.py` is its emitted-once module. The Python sampler
driver is `test/blackjax_sampling.py`; it runs without Julia. Put `python/` and
`generated/` on the Python module search path, as that driver does.

The scorer matches WarmupHMC's `candidate_scoring_losses` on identical weighted
observations. WarmupHMC normally scores good interior trajectory leaves;
BlackJAX exposes only the draw and endpoints. This shared method uses one
retained draw per transition, so it does not reproduce that online leaf stream.
The native and BlackJAX linear tuning algorithms also differ.

## BRM integration

Load BayesianRegressionModels and call `brm_centering_kernels(rk)` on an RKBRMI
model. This extension consumes BRM's public `adaptive_centering_cells` rows.
`centering_kernels(rows)` prepares the same kernels directly from those rows.
Both return `indices`, `map`, `to_model`, `log_jacobian`, `from_model`, and
`geometry`. `invoke_kernel(kernels.map, position, control)` returns the
model-frame point and the log absolute Jacobian; the remaining four kernels plug
into `adaptive_centering_method`.

Metadata is captured once; the numerical map, inverse and hierarchical geometry
are RK kernels. They include correlated, nested, Student-t, known-scale,
bounded-scale, stratified and factor-level cells described by BRM. Coordinates
that BRM does not adapt pass through unchanged. This does not extend the BRM
wrapper's coverage to new model families.

`examples/brm_export.jl` exports a model density, its centring kernels and its
method definition. `examples/brm_sample.py` runs the emitted modules with
BlackJAX on CUDA. By default it runs the quorum schedule (`--schedule quorum`,
`--max-windows 16`, `--min-completed` one less than `--chains`) and writes the
admitted chains' model-frame draws to `draws-<seed>.f64`, the left-out chains'
whole buffers to `left-out-draws-<seed>.f64`, and every chain's status, windows,
restarts, conditions, controls, step size, divergences and log mass to
`runs.json`, with WarmupHMC's runtime-selection caveat when the quorum cut a
chain short. It exits non-zero when a seed's quorum is not met.
`--schedule fixed --max-windows N` runs exactly `N` windows on every chain and
keeps them all.
Install Treebars' Python module from `Treebars.jl/python` (Treebars 0.1.7 or
newer), or put that directory on `PYTHONPATH`. The driver reports density
checking, compilation, per-seed sampling and saving through Treebars, writing
`KB_PROGRESS_FILE` when set. A host callback counts every lane transition
inside the jitted method, against an upper bound, since the quorum may stop
earlier. Compilation and sampling times are recorded
separately, and the executable is reused across seeds. This adds no Julia
dependency to the Python runtime.
On the synthetic panel the fixed schedule met its CUDA criterion (maximum rank
R-hat at most 1.02 for seeds 51 and 52, all coordinates and all four chains)
with eight centering windows and did not with four; `generated/panel/verification.md`
records those runs, the uncentered comparison and the quorum schedule's
acceptance: with the driver's defaults, the quorum met the same bound over the
admitted chains on seeds 51–56 (max rank R-hat 1.005–1.0199, three or four of
four chains admitted, none left out as stuck). The full Cs137 model's map, inverse,
Jacobian, density and gradient agree with the native checkpoint on CUDA; no
Cs137 fit was run. The triangular example is neither of these checks.

`examples/panel_export.jl` preserves the recovered four-term panel's exact data
and priors, asserts its fingerprints, and records both native reference
environments. Prior parameters are runtime inputs with the benchmark's defaults.
Its Python driver uses seeds 51 and 52, four chains, 100-step windows,
400 draws and the quorum schedule (three of four) by default. Initialization
(a shared prior-median start, not Pathfinder), linear tuning and the centring
evidence stream differ from the native reference and are recorded with the
results.

`generated/panel/` contains a frozen export of this exact panel, including its
native checkpoint and reference metadata. Pass it directly to
`examples/brm_sample.py` to run without Julia or a new emission.

Before sampling, run `examples/brm_sample.py <export> <new-output> --check-only`
on CUDA to compare the map, inverse, Jacobian, actual density and gradient with
the native checkpoint.
Use `examples/brm_diagnostics.jl <sampling-output>` to report all-coordinate rank
R-hat, bulk and tail ESS and divergence totals over the admitted chains, and
(reported, not judged) the max R-hat over every chain that retained all its
draws. The uncentered comparison uses `--schedule fixed --max-windows 0
--initial-control 0`; its terminal linear tuning still runs.

The Julia exporters accept `--native-only` to check the original density,
map, inverse, Jacobian and four directional gradients without JAX emission.
They record Treebars phases in `export.progress` (or `KB_PROGRESS_FILE` when
set) and save `native-check.json` before emission starts.
The ReactiveKernels dependency includes captured-metadata emission and indexed
tuple-write support. Native checks alone do not establish BRM parity on JAX.

The original Cs137 centring-control comparison is unavailable: the retained
native posterior contains draws and a report, but no controls or checkpoint.
The user accepted recording this historical comparison as unavailable; it has
not passed. Independent map, density, gradient and GPU checks remain required.

## Verification

After resolving the environment, run:

```sh
julia --startup-file=no --project=test test/runtests.jl
julia --startup-file=no --project=test test/native_sampling.jl
kb-jax-python test/jax_parity.py
kb-jax-python test/adaptive_parity.py
kb-jax-python test/blackjax_sampling.py
julia --startup-file=no --project=test test/brm_centering.jl
kb-jax-python test/brm_centering.py
julia --startup-file=no --project=test test/brm_export.jl
julia --startup-file=no --project=test test/brm_diagnostics.jl
julia --startup-file=no --project=test test/panel_export.jl
kb-jax-python test/progress_sampling.py
```

The native tests write the method fixture used by the Python agreement test.
The fleet's canonical resolver supplies unregistered dependencies. Heavy runs
use the fleet compute token; GPU runs also require its GPU slot.

Bindings were checked with BlackJAX 1.7.1 and JAX 0.12.0.1. The incremental
BlackJAX adapter uses the public `window_adaptation.base` interface, which
BlackJAX has deprecated; migrating it requires a replacement incremental API.
