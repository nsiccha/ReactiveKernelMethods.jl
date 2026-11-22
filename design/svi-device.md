# BRM's minibatch SVI on a GPU (todo 04c5low)

Design of RKM's side of `brm_svi_fit(rk; device=:gpu)` and the GPU fixed-hyper
sampler. BRM's design row is
`BayesianRegressionModels:snag.brm-svi-fit-has-7217e954/decisions/2026-11-21T21-41-49-518-1pg70pk`
(the user's pick: a GPU run only on an explicit request). A Julia call drives
the JAX program in-process through PythonCall, in an RKM package extension
triggered by BayesianRegressionModels and PythonCall
(`ReactiveKernelMethods/decisions/2026-11-21T22-36-08-841-011cv1y`, under the
user's no-preference answer on `1d7tphb`).

## 1. Interface (BRM candidate `10bba24`)

BRM's `src/nlme_svi_device.jl` calls `runner(advance, problem, run, controls)`,
which RKM's BRM extension returns from `BRM.brm_svi_device_runner(::Val{:gpu})`.
The runner puts its state on the device, calls `advance(step!, synchronize!)`
once, and returns `(; device=:gpu, backend, device_name)`.
- **`step!(n, phase)`** advances exactly `n` iterations in `:exploring`,
  `:settling` or `:polishing`.
- **At its return, `run.trace` and `run.iteration` are current**, one ELBO per
  iteration. `synchronize!(:histories)` also reads back the iterate histories
  for the stationarity check, and `synchronize!(:state)` everything a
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

BRM is public and RKM private, so BRM cannot depend on RKM. The shared unit is
ReactiveKernels' `@kernel`: BRM writes the per-iteration numerics once
(`_BRM_SVI_KERNEL_DEFINITIONS`, `src/nlme_svi_kernels.jl`), runs them natively,
and exposes them as `problem.kernels`. RKM binds them as `PureKernel`s in a
method (state, loops, branches) emitted to native Julia and JAX.

| | |
| --- | --- |
| Emit to JAX at `10bba24` | `global_draw`, `antithetic_pair`, `work_weight`, `global_gradient`, `global_step_scale`, `batch_clip`, `clip_gradient` (reads Adam's previous `v`), `sd_shrink`, `precision_root`, `adam` (t's bias corrections passed in) |
| Native only at `10bba24` | `mean_trust`, `curvature_axis`, `pair_stack`, `orthogonal_stack`, `dense_update`; their JAX emission needs RK's QR, norm and triangular-solve spellings (`ReactiveKernels` decision `1w92jg8`, snag `emit-the-reduced-6d1088d9`) |
| Later | centring, coupling, structured (root) units, sites and the collapsed sparse globals |

The global and unit term values and gradients come from the RKPPL partition
export (`ReactiveKernels:snag.export-an-rkppl-79ce2cc3/decisions/2026-11-21T22-06-22-090-11q9z93`,
resolved by the user to the owner's judgment at 22:32, not yet implemented).
Its module gives `global_log_density(u, **q)` and `unit_log_density(point,
label, **q)` at a full packed point. A batch slot sets the globals and the
unit's coordinates into `problem.point`, takes `value_and_grad`, and reads `gz`
at `units[i]` and `gg` at `touched[i]`. Until it lands, the method binds both
terms as black boxes, and analytic Gaussian terms stand in for them in tests.

Every batch holds at least one unit (BRM validates `batch_size >= 1`, and the
clip reads `maximum(weights)`). A unit may have no local coordinates or no
touched globals and still contribute its term; an empty bucket slot is a
separate no-op case.

## 3. Device state and randomness

Shapes are fixed per fit.
- **Globals:** `μ, ρ (D)`, `Β (D, r)`, Adam `m, v (2D + D r)`, `t`.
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
  update (0.684 s). On the device the station terms are one call: an outer
  `jax.lax.map` over the batch's stations around an inner `jax.vmap` over a
  station's 2d design points. The BRM handler measured it on the full-size
  baseline on the RTX: all 3,968 gradients in one call with 142 MB of compiled
  buffers. A flat vmap over all 3,968 points compiled to 4.42 GB, and even the
  half-width version exhausted a shared allocation. Only each lane's station
  coordinates and touched globals leave the gradient. The orthogonal step also needs a symmetric
  eigendecomposition (the positive part and the trust radius).

  A station has 334 to 351 training rows (52,126 in all, 114 stations at 351),
  so padding its observations to 351 adds 173 rows (0.33%). The baseline's
  native optimizer took 93.11 s for 32 updates after warm-up, on one CPU at
  load 68.
- **Dense units:** grouped into buckets by true factor size, so padding never
  enters a unit's trust radius, eigenvalue cap or orthogonal design. Per
  bucket, `M (n_b, d_b)` and `U (n_b, d_b, d_b)`, the lower Cholesky of the
  precision; `Λ = U Uᵀ` is derived. A batch slot holding no unit is masked.
- **Touched globals:** `touched (N, t_max)` with a mask. The batch's `w` is a
  scatter-add of the units' global gradients.
- **Randomness: the native Julia stream** (agreed with the BRM handler
  2026-11-22, replacing an earlier keyed-device plan with `jax_seed`). Each
  iteration's draws are independent of the factors' state, so the host draws
  them from `run.rng` in native order with BRM's
  `problem.iteration_draws(run, c, phase, n; rng)`:
  - each iteration's `batch` (`indices`, `multiplicities`, `weights`; uniform
    without replacement, or work sampling with merged duplicates);
  - `epsilon` (D) and `eta` (r);
  - `units` (raw normals for an orthogonal dense design, or a vector for a pair);
  - `reoptimization` and `field` draws, where they apply.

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

1. **Parity with BRM's native iteration** (`_brm_svi_iteration!`), with
   injected inputs: the same batch, ε, η and unit draws feed both, and the
   factors, moments and ELBO must agree on analytic Gaussian fixtures. It
   starts with the global half and adds the unit step when its kernel lands.
2. **Native against JAX**, through the emitted method, as for the warm-up.
3. **On the GPU:** both pilot declarations, including an unequal-length
   station batch. Report compilation, steady-state iteration time and total
   fit time against a native run at the same revision, with convergence
   reported separately.
