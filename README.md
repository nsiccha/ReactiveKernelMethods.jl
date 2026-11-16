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

`adaptive_centering_method` composes the pure model-frame map, inverse and
geometry with opaque sampler initialization and transition bindings. Native
`native_adaptive_nuts(problem_factory)` uses WarmupHMC; Python's
`rkm_blackjax.make_adaptive_nuts(logdensity_factory)` uses BlackJAX. Both
factories take controls and return the sampler-frame target, including the
map's log Jacobian. The bindings own NUTS and linear metric/step-size tuning.

Each centring window scores retained draws, then publishes the new controls
with the current model point. Reactive invalidation resets the sampler frame
and score accumulator. A terminal window tunes the final frame before sampling
freezes adaptation and records model-frame draws. `centering_state` builds
the native inputs; `python/rkm_state.py` supplies the corresponding Python helper.
Cell indices use the 1-based RK convention in both languages.
The method records separate per-chain divergence totals for warm-up (including
terminal tuning) and retained sampling.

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
Both return `indices`, `map`, `to_model`, `from_model`, and `geometry`.
`invoke_kernel(kernels.map, position, control)` returns the model-frame point
and the log absolute Jacobian; the remaining three kernels plug into
`adaptive_centering_method`.

Metadata is captured once; the numerical map, inverse and hierarchical geometry
are RK kernels. They include correlated, nested, Student-t, known-scale,
bounded-scale, stratified and factor-level cells described by BRM. Coordinates
that BRM does not adapt pass through unchanged. This does not extend the BRM
wrapper's coverage to new model families.

`examples/brm_export.jl` exports a model density, its centring kernels and its
method definition. `examples/brm_sample.py` runs the emitted modules with
BlackJAX on CUDA and records model-frame draws and per-window controls.
Install Treebars' Python module from `Treebars.jl/python` (Treebars 0.1.7 or
newer), or put that directory on `PYTHONPATH`. The driver reports density
checking, compilation, per-seed sampling and saving through Treebars, writing
`KB_PROGRESS_FILE` when set. A host callback counts every chain transition
inside the jitted method. Compilation and sampling times are recorded
separately, and the executable is reused across seeds. This adds no Julia
dependency to the Python runtime.
The synthetic-panel CUDA criterion (maximum rank R-hat at most 1.02 for seeds
51 and 52, all coordinates and all four chains) is met with eight centering
windows and was not met with four; `generated/panel/verification.md` records
both runs and the uncentered comparison. The full Cs137 model's map, inverse,
Jacobian, density and gradient agree with the native checkpoint on CUDA; no
Cs137 fit was run. The triangular example is neither of these checks.

`examples/panel_export.jl` preserves the recovered four-term panel's exact data
and priors, asserts its fingerprints, and records both native reference
environments. Prior parameters are runtime inputs with the benchmark's defaults.
Its Python driver uses seeds 51 and 52, four chains, eight 100-step centering
windows and 400 draws by default. The schedule has a fixed length and records
all chains: it has no convergence check and does not implement the native
completion quorum, so a chain that needs a longer warm-up spoils the result.
Initialization, linear tuning and the centring evidence stream also
differ from the native reference and are recorded with the results.

`generated/panel/` contains a frozen export of this exact panel, including its
native checkpoint and reference metadata. Pass it directly to
`examples/brm_sample.py` to run without Julia or a new emission.

Before sampling, run `examples/brm_sample.py <export> <new-output> --check-only`
on CUDA to compare the map, inverse, Jacobian, actual density and gradient with
the native checkpoint.
Use `examples/brm_diagnostics.jl <sampling-output>` to report all-coordinate rank
R-hat, bulk and tail ESS, and divergence totals. The uncentered comparison uses
`--windows 0 --initial-control 0`; its terminal linear tuning still runs.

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
