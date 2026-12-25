# BRM's minibatch SVI on a GPU

Historical design note. Current entry points are documented in the README.

## 1. Interface

BRM's `src/nlme_svi_device.jl` calls `runner(advance, problem, run, controls)`,
which RKM's BRM extension returns from `BRM.brm_svi_device_runner(::Val{:gpu})`.
The runner puts its state on the device, calls `advance(step!, synchronize!)`
once, and returns the device identity with elapsed setup, compilation, device
computation, host draw generation, upload and download times.

- **`step!(n, phase)`** advances exactly `n` iterations in `:exploring`,
  `:settling` or `:polishing`.
- **At its return, `run.trace` and `run.iteration` are current**, one ELBO per
  iteration. The device returns compact iterate histories with the ELBOs when
  stationarity checks are active. `synchronize!(:state)` reads back everything a
  checkpoint holds (raw factors, Adam moments, sampling counts, the random
  stream, entropy, the polishing average) before a transition, save, snapshot
  or return. BRM owns windows, phase transitions, stopping, checkpoints and the
  final draws, and may change host state between calls.
- **`problem`** carries the RKPPL partition (`partition`, `bound_data(source)`),
  the factor buckets, `kernels` (BRM's shared RK kernels), the packed `point`,
  `globals`, `units`, `touched[i]`, `owner`, `levels`, `observation_units`, and
  the centring, field and prior plans.

The fixed-hyper sampler is `BRM.brm_fixed_hyper_sample(::Val{:gpu}, sampler,
problem, rng) -> (; draws, device=:gpu, backend, device_name)`. `problem.free`
and `problem.fixed` are one-based packed indices, and `problem.point` is the
complete anchor (`point[free] == position`). The device fills the free
coordinates, differentiates in them, and returns host columns of free draws.
RKM's `warmuphmc_method` on the projected target is the sampler.

## 2. One source for the numerics

RKM consumes BRM through an optional extension. The shared numerical unit is
ReactiveKernels' `@kernel`: BRM writes the per-iteration numerics once
(`_BRM_SVI_KERNEL_DEFINITIONS`, `src/nlme_svi_kernels.jl`), runs them natively,
and exposes them as `problem.kernels`. RKM binds them as `PureKernel`s in a
method (state, loops, branches) emitted to native Julia and JAX.

BRM candidate `83335b2a` exposes the global, dense and structured station
updates, centring and coupling kernels. The structured step updates the mean,
log diagonal scale and low-rank loading with Adam, applies the trust bound
using the old factor, and carries each station's moments and clipping count.
BRM retains the stationarity test, phase decisions and final posterior draws.

The RKPPL partition export provides `global_log_density(point, **partition)`
and `unit_log_density(point, label, **partition)`. RKM scatters the global
and selected station coordinates into the packed model point, applies that
station's centring transform when active, and differentiates with JAX. Tests
can bind analytic Gaussian global and station terms to the same method.

For a new observation window, BRM omits the authored factors replaced by
the previous window's Gaussian. The device reads the frozen global mean
and geometry once per fit. Returning stations share a bucket only when
their saved factors and coupling maps have compatible shapes. A new
station keeps its authored prior.

For each returning station the runner maps the draw to packed coordinates
for the likelihood, then into the previous window's learned coordinates
for its Gaussian. Both maps contribute their log Jacobians. BRM's kernels
provide the conditional mean shift and gradients in that frame. JAX
propagates those gradients through the two maps. A resume restores this
same prior even if the current iterate has moved.

Every batch holds at least one unit (BRM validates `batch_size >= 1`, and the
clip reads `maximum(weights)`). A unit may have no local coordinates or no
touched globals and still contribute its term; an empty bucket slot is a
separate no-op case.

## 3. Device state and randomness

- **Globals** hold `μ, ρ (D)`, `Β (D, r)`, Adam moments `m, v` and count `t`.
  Each moment vector has length `2D + D r` in exploration. The first
  whitened step adds `r` zero entries if the checkpoint lacks them.
  BRM projects the mean gradient after the site updates, before clipping.
  One Adam update covers the original and projected coordinates. BRM then
  bounds the joint coefficients and maps them back through the original
  loading matrix. The host retains all entries on sync and resume.
- **Pilot shapes** (measured by the BRM handler with native BRM 0.2.375, kk = 60,
  n = 3, N = 149 units, B = 32 per batch, global rank 0; every unit is dense
  under the default limit 64, so one bucket per model suffices):

  | model | D | unit d | touched | packed |
  | --- | --- | --- | --- | --- |
  | baseline | 6 | 62 | all 6 | 9,244 |
  | clustered | 190 | 4 | all 190 | 786 |

  The default curvature design is orthogonal: each visited station is
  evaluated at d antithetic pairs whose whitened draws are the columns of
  `E = √d Q`, so an update costs 2 × 62 × 32 = 3,968 station gradients for the
  baseline (2.910 s per update natively). The clustered model adds
  LinearCoupling's auxiliary baseline, one more call per station: 288 per
  update (0.684 s). The device takes that call only in an iteration whose
  coupling rate is positive; while a fit explores with `coupling_warmup` the
  rate is zero. On the device the station terms are one call: an outer
  `jax.lax.map` over the batch's stations around an inner `jax.vmap` over a
  station's 2d design points. The BRM handler measured it on the full-size
  baseline on the RTX: all 3,968 gradients in one call with 142 MB of compiled
  buffers. A flat vmap over all 3,968 points compiled to 4.42 GB, and even the
  half-width version exhausted a shared allocation. Each lane returns its local and global gradients. The orthogonal step uses
  a symmetric eigendecomposition for the positive part and trust radius.

  A station has 334 to 351 training rows (52,126 in all, 114 stations at 351),
  so padding its observations to 351 adds 173 rows (0.33%). The baseline's
  native optimizer took 93.11 s for 32 updates after warm-up, on one CPU at
  load 68.
- **Station state.** Group stations by local dimension, factor type and rank,
  and compatible centring and coupling shapes. The final axis indexes
  stations. Dense stations carry both the precision and its root. Structured
  stations carry the diagonal log scales and loading matrix. An absent slot
  has zero weight and cannot change the station. Global values and gradients
  are combined in the original batch order across buckets for one global update.
- **Randomness: the native Julia stream** (agreed with the BRM handler
  2026-11-22, replacing an earlier keyed-device plan with `jax_seed`). Each
  iteration's draws are independent of the factors' state, so the host draws
  them from `run.rng` in native order with BRM's
  `problem.iteration_draws(run, c, phase, n; rng)`:
  - each iteration's `batch` (`indices`, `multiplicities`, `weights`; uniform
    without replacement, or work sampling with merged duplicates);
  - `epsilon` (D) and `eta` (r);
  - `field` (the ordered union of external readers and their normals for
    the shared states and selected units, when fields are packed),
  - `units` (raw normals for an orthogonal dense design, or a vector for a pair),
  - `reoptimization` (all additional designs for each eligible unit, even
    when the device rejects an early trial).

  For `unit_reoptimize=k`, the device starts from the coupled mean and
  precision root of each nonempty dense unit on the orthogonal design.
  A copy takes up to `k` steps with BRM's `newton_factor`. Each trial uses
  the next design at the same global draw. BRM's `newton_accept` keeps
  ties and stops the search at the first failed or worse trial. The last
  accepted global gradient, including its centring derivative, feeds the
  global update and reader sites. All local updates, coupling, control
  gradients and the ELBO use the original evaluation. Masked slots take
  no trials. Structured and empty units consume no extra designs.

  For `field_states=:units`, the JAX export includes only the selected
  partition events. BRM's Vecchia conditionals replace the joint field prior.
  The host groups compact plans by padded term, state and pattern counts.
  For each field the device solves each selected geometry once at the global
  draw. It draws the readers from their pre-update factors, including linear
  coupling. Each selected owner substitutes its own design and reuses the
  other draws for both signs and every Newton trial. Only owned terms enter
  the ELBO and global derivatives. Local derivatives also include terms
  in other units that use the selected unit as a parent. Shared states
  belong to owner zero. No unit needs a copy of the full field.

  In a new window on the fitted support, `field_geometry` preserves the
  layout while `fields` is empty. Export only the retained events and apply
  the carried Gaussian. The field prior contributes no additional terms.

  With `LearnedCentering(; fields=true)`, BRM supplies an ordered list
  of visits for each selected unit. The device reads one conditional row
  per distinct pattern and channel used by the batch. It propagates BRM's
  spatial and temporal derivatives through the solve and the channel
  transform. A parent read only for its scale needs just the log standard
  deviation derivative. Rows read only by neighbours need values alone.

  Each sign and Newton trial uses the same joint draw. The selected unit's
  term provides the ELBO and shared gradient. Other visits contribute their
  weighted local and control gradients and a separate Newton objective.
  Count positive external owners on both signs of each evaluated design,
  including a rejected trial. Shared owner zero contributes no station calls.

  On a carried window the field map still supplies the observation inputs.
  Apply the saved Gaussian before that map and keep the field controls fixed.
  The two field Jacobians cancel. A negative reader names an absent station.
  Shift its saved draw once and include the slope in the shared gradient.
  Collapsed sparse globals and legacy in-place re-optimization require
  the native runner.

  Ordinary reader sites use one flat precision and pull array per fit,
  indexed by the original units' entry offsets. A visit uses the reader's
  unweighted pair gradient, including its centring derivative. The device
  processes the supplied indices in order. Work sampling has already merged
  repeated draws into a single visit. Sites replace the corresponding
  minibatch gradients and leave the ELBO unchanged. Checkpoints store both
  arrays, the seen flags and both running totals, preserving their rounding.

  The device turns normals into designs with BRM's `unit_design` kernel. Then:
  - **Prefetch:** later chunks are drawn from a copy of the stream, and the
    advanced stream is committed only together with a completed block.
  - **Controls:** the step sizes and switches come from
    `problem.iteration_controls(run, c, phase, it)`.
  - **Parity:** a GPU fit follows the CPU fit's own trajectory to rounding, and
    resume and any partition of `step!` calls keep the stream by construction.
  - **Cost:** about 0.94 MiB of normals per baseline update, counted in the
    timings.

## 4. Verification

- `test/brm_svi_iteration.jl` feeds the same batches and draws to native BRM,
  the resolved Julia method, compiled Julia and emitted JAX. It covers both
  global families, dense and structured stations, zero-dimensional stations,
  full and partial coupled rows, histories and polishing averages. The field
  tests check padded plans, channel factors and both sets of state scores
  against BRM's native calculation. They also compare two-channel sweep
  derivatives with finite differences and test neighbour objectives on
  accepted, rejected and skipped Newton trials.
- `test/brm_gpu_svi.jl` compares native and public CUDA checkpoints at each
  Julia callback after resuming a CPU fit. `test/brm_gpu_fixed_hyper.jl`
  compares the density of each retained draw against native BRM for projected
  and all-free sampling. Set `RKM_GPU_TESTS` to run the GPU checks.
- The BRM integration lane compares full ODL optimizer checkpoints, including
  the next RNG words, and reports synchronized computation separately from
  compilation and cold end-to-end wall time.
