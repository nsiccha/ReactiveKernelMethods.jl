# WarmupHMC's warm-up as an RKM method, emitted to JAX

Historical design note, 21 November 2026. Current APIs are documented in the
README. This note maps the authored warm-up to its reference implementation.

## 1. The algorithm being translated

Reference: WarmupHMC 0.3.14 (`04137e8`), `src/adaptive_warmup_mcmc.jl`
(`init_state`, `run_outer_iteration!`, `_finish_outer_iteration!`),
`src/WrappedLogDensityProblems.jl` (`record!` with `LimitedRecorder2`),
`src/MatrixExpressions.jl` (`update_loss!(::Diagonal, …)`), and DynamicHMC
3.6 `src/stepsize.jl`. Defaults are WarmupHMC's.

Per chain, after initialization:

1. **Step size.** `find_initial_stepsize(InitialStepsizeSearch(), A)` from
   ε = 0.1 with one momentum draw, doubling or halving until the one-step log
   acceptance ratio crosses log 0.8 (at most 400 steps). Dual averaging
   (`DualAveraging(δ=0.8, γ=0.05, κ=0.75, t₀=10)`) starts from it.
2. **Epochs and windows.** An epoch starts at initialization and at every
   restart. Its first `stepsize_adaptation_limit - 1` (49) transitions adapt
   the step size; transition 50 sets it to the averaged value; every later
   transition is retained as a draw. A window ends when its gradient
   evaluations reach `n_evaluations` (1000, doubling at every window end) or
   when the epoch holds `n_draws` draws. Windows do not reset the epoch.
3. **Halo.** Every leaf of every trajectory passes through a recorder: one
   good leaf (not the initial point, energy error above log 0.01) is chosen
   uniformly per block of `thin` leaf visits into a ring of `recording_target`
   (1000) columns, `thin = max(1, n_evaluations ÷ recording_target)`.
4. **Window end.** With the window's budget spent, the restart condition is the
   ratio of the largest to the smallest per-coordinate scale
   `sqrt(sd(q)/sd(g))` of the halo in the active metric's frame;
   `restart = condition ≥ variance_cond_target` (2).
5. **Finishing a window.** A window that reached `n_draws` ends the run unless
   the divergence gate (more than `max_divergent_fraction`, 0.5, of the
   retained draws divergent; at most twice per run) restarts it. Otherwise the
   budget doubles; a restart drops the retained draws, restarts dual averaging
   from the averaged step size, refits the diagonal metric from the halo
   (`sqrt(sd(q)/sd(g))` per coordinate, keeping a coordinate's scale when its
   evidence is unusable) and empties the halo.

Not translated in this build, and stated as such in `reactivekernelmethods-use`:
the `:pathfinder` and `:adaptive` (Householder) metric candidates (diagonal
only), opt-in step-size halving (`divergence_tolerance`, off by default),
`_check_current_point` (a debugging check that raises; JAX cannot raise),
and progress labels.

## 2. Lockstep batches with per-lane windows

The emitted method is a `QuorumMethod`. One round is `segment_length`
transitions of every chain, vmapped; admission runs between rounds, as in
`run_fits`. Each lane carries its own epoch, window budget, counters, halo and
step-size state, so its windows end at its own transitions.

- **Window-end work is O(d).** Under `vmap` every branch is evaluated for every
  lane at every transition, so nothing at a window end may cost O(halo × d).
  The halo therefore carries running sums of its columns' positions and
  gradients, shifted by the epoch's first recorded column; overwriting a ring
  slot subtracts the old column and adds the new one. The condition and the
  refit read those sums. Ring writes store an unconditionally selected column
  (O(d) per leaf), never a branch-selected matrix.
- **Streaming.** A round's draws go to the trace buffer of capacity
  `segment_length`, tagged with the epoch at round start. A restart begins a
  new epoch with `stepsize_adaptation_limit` draw-free transitions, so with
  `segment_length ≤ stepsize_adaptation_limit` no round's buffer mixes epochs.
  The state constructor enforces it.
- **The score's blocks.** A chain sums its retained draws up in 16 equal
  blocks of its `n_draws` (`_stream_block_update`): every coordinate's mean
  and sum of squared deviations per block, its range, and the same for the
  log density. It does so once per round, at the round's end, from the
  round's buffer, because a sum updated where a draw is recorded would be
  selected whole at every evaluation. A restart during the round empties the
  blocks. Score, error and ceiling are read from the blocks (`_block_score`),
  so a chain can be judged again at every pass without its draws.
- **Finished lanes** keep computing until the loop stops; their state is
  frozen by the phase test. So is a lane whose chain the quorum left out
  while it ran (`stopped`); `run_fits` gives that lane to the next chain.
- **Window ends.** A chain carries its step size at its last two window
  ends, after any restart (`window_step`, `previous_window_step`). The
  quorum's early stop compares the larger of the two with the siblings'
  median.
- **Large arrays are written outside every branch.** Under `vmap` a branch's
  outputs are selected whole. The text writes a halo row and a retained
  draw's column in the branch where its rule says so, and the method names
  the ring and the draws in `stored_outside`: the branch then notes an index
  and an entry, and one store follows the outermost branch
  (`src/stored_outside.jl`). Kernels compute whole
  vectors: a loop over coordinates emits a JAX loop of `d` iterations, and
  every branch runs at every evaluation.
- **The round's loops stay on the device.** The lane runner passes the
  round's evaluation count unbatched (a per-lane loop bound turns the loop
  into a per-lane while loop that selects every carried array per
  iteration) and compiles the round with XLA command buffers for loops and
  conditionals, so the host does not test each loop condition. On the
  pretest model (d = 1,205, 80–160 lanes) an evaluation then costs about as
  much as the vmapped gradient alone. The module's own round does the same
  for its batch: the method names `segment_evaluations` as a `common`
  quantity of its `QuorumMethod`, the emitted `_run_batch` reads it from the
  first chain and gives it to every chain as a value that is not mapped, and
  `begin_quorum` refuses a batch whose chains differ in it.
- **Online halo (`halo=:online`).** WarmupHMC's ring holds the last
  `recording_target` picks: two `recording_target × d` matrices per chain.
  The online halo picks the same leaves and adds each block's pick to running
  sums when the block closes; the sums cover the current window and restart
  at every window end. Since `thin` makes a window pick about
  `recording_target` leaves, the two differ only when a window picks more or
  fewer. It is the default at fixed centring (snag
  `warmuphmc-lane-h-0f4ab27f`: the ring's 47 MB per lane at d = 3,075 held a
  216-lane batch off an 8 GB card); `centering=:adapt` keeps the ring, whose
  rows it moves into the new frame.

## 3. NUTS with a leaf hook

`reactive_nuts_method` keeps one formulation. A construction-time constant
`observe` makes its tree call two methods supplied by a composed state:
`observe_initial!()` at the start point and `observe_leaf!()` after every
leapfrog step (with `energy_error`, `point.position`, `point.gradient`). The DynamicHMC stopping rule
is used; its leaves and turning decisions already match `DynamicHMC.sample_tree`
given the same momentum and directions (`test/dhmc_replay/`). The proposal
choice uses progressive sampling, so draws match DynamicHMC in distribution,
not draw for draw.

## 4. Emission

The warm-up round composes `_euclidean_phasepoint`, `_nuts_tree` and the
warm-up state in one `kernel_method`. Its JAX module is emitted through the
resolver (`resolve_method`, `src/resolved_jax.jl`), whose control flow carries
no run-time validity flags. The module keeps the quorum interface `run_fits`
uses (`initialize`, `READERS`, `WRITERS`, `begin_quorum`, `round_quorum`,
`judge_quorum`).

## 5. Initialization

WarmupHMC's default `init` is Pathfinder from a `Uniform(-2, 2)` start
(`maxiters=100`). In JAX this is `pathfinder_start_method`, emitted beside the
warm-up and run per chain before it. The chain starts at
the selected draw, and the diagonal of Pathfinder's covariance gives the first
metric. The method itself also accepts an explicit
`(position, inverse_mass)` start, like WarmupHMC's `NamedTuple` `init`.

## 6. Increments

A. The method above for targets without adapted centring (fixed controls),
   native and JAX, with component parity against DynamicHMC and WarmupHMC and
   distribution parity over seeds; `export_brm_method(...; kind=:warmuphmc)`
   for BRM models with or without cells; `run_fits` support; Pathfinder start.
B. Centring with WarmupHMC's online leaf scoring (`record_nonlinear!`,
   `:all_good_leaves` for BRM's candidate-scoring plan), selection at restarts
   and transport of the halo and the current point, with rollback on a
   nonfinite transport. Built in 0.1.12 as planned here, from WarmupHMC 0.3.14's
   source:
   - **Evidence.** With a `CandidateScoringPlan`, `:linear_pool` is effectively
     `:all_good_leaves`. A trajectory's leaves are stored (`NUTSLeaves`) and,
     at its end, every good leaf (dH > log 0.01, not the start) of a valid
     doubling (positive leaf weight) adds its candidates' `(Δlog|J|, qₜ, gₜ)`
     to per-cell, per-candidate weighted moments with unit weight; the
     trajectory increments `groups` once. Moments are additive, so the
     evaluation-stepped tree needs no leaf storage: each doubling's good
     leaves go to a pending accumulator, merged into the trajectory's when the
     doubling is valid and dropped when it is not. Per-evaluation work stays
     O(cells × 11); the accumulators reuse `_score_leaf`'s 11 × 8 layout.
     From 0.1.91 a frame with a block of more than one cell scores a leaf
     with the block's own gradient (`_centering_block_gradient`), as BRM's
     frame does, so that no other cell's control enters a cell's score.
     From 0.1.93 a frame with HSGP cells scores a cell on its scale floor
     (spectral log scale at or below -110) with scale 1 and location 0 for
     every candidate (`_centering_floor_leaf`), as BRM's frames do: a cell
     that stays on the floor has equal losses and keeps the first candidate.
   - **Selection** (`find_reparametrization!` with a recorder,
     `optimize!(ir, recorder.online)`): per pair, the minimal finite weighted
     position-gradient correlation once `groups > 2`, else the current
     control. A `CandidateScoringPlan` keeps its per-pair choice, so
     `_arbitrate_blocks!` leaves it alone. Then `_synchronize_scoring!`,
     `_validated_transport!` (halo rows and the current point into the new
     frame, rolled back when any transported value is nonfinite) and
     `reset!(recorder)`, all before `_select_transformation!` refits the
     metric from the transported halo.
   - **Placement.** Transporting the ring is O(recording_target × d), which
     under `vmap` must not sit in the per-evaluation branches. A restarting
     window with cells sets a pending flag and the chain stops evaluating for
     the rest of its round; the lane runner then runs one vmapped transport
     executable over the lanes with the flag set (masked), between rounds.
   - **Online halo.** It has no rows to transport, so `halo=:online` refuses
     centring cells until a frame-change rule for its sums is chosen.
   - **Transport by differentiating the frame maps.** A moved halo row's
     gradient is the new frame's own gradient at the moved position. As in
     WarmupHMC (`_jointly_transport_halo!`, `src/Reparametrizations.jl`) it
     comes from the stored gradient and the two maps. With
     `S(x) = from_model(to_model(x, c1).model, c0)` it is the gradient in `x`
     of the one number `lj1(x) - lj0(S(x)) + dot(g_old, S(x))`, with `g_old`
     fixed. The rule stands once, as `_centering_transport` in
     `src/centering.jl`, formed from the frame's two kernels when the method
     is built. ReactiveKernels differentiates it
     (`ad_value_and_gradient_kernel`): natively with the backend the caller
     names as `ad_backend`, in emitted JAX with `jax.value_and_grad`. The trial
     frames of the whole-chain comparison of level walks use the same rule.
     At the current point the step between rounds calls the target to check
     the proposed frame. With `advance!` or `advance_streaming!` the
     interpreter's `_between!` makes one call on acceptance or rejection.
     The compiled Julia step returning the carried values and the JAX
     `between` emitted in both 0.1.96 and 0.1.97 make one call on rejection
     and two on acceptance. On acceptance they evaluate the target again
     after assigning the new control and position, to return the current
     log density and gradient.
     Through 0.1.96 the method also evaluated the target at every moved row.
     This added up to 1,000 evaluations per change with the default
     `recording_target`, and up to 2,000 per group of walks in the trial
     frames, none of them counted in `evaluations`.
     The moved rows only feed the metric refit, as WarmupHMC empties the halo
     after it, so their sums are formed without overwriting the ring, and a
     rejection leaves everything as it was.
     C++, C and wasm do not emit this warm-up today. An emission would need
     ReactiveKernels' portable runtime, which gives the derivative a static
     Enzyme entry and so needs the Enzyme plugin at build time. ReactiveKernels
     refuses a derivative in JavaScript.
   - **Verification.** The oracle replays the method's transitions through
     WarmupHMC's own window code with `nonlinear_adapt = true` on a one-cell
     funnel: controls, the metric refit from the moved halo, step sizes,
     windows, draws and moved start points agree. The native-vs-JAX replay
     stops at the round of the first transport: over a whole run on a
     nonlinear target the compilers' rounding differences become different
     trajectories.
C. WarmupHMC's completion quorum as of 0.3.53, in the lockstep pass
   (`_admit`, `src/quorum.jl`): the block jackknife's error on 16 and 8 blocks,
   the ceiling for a chain without an error, scores judged again at every
   pass, and the early stop of a chain whose step size collapsed while it
   still runs. The README's section "Quorum" lists what differs from WarmupHMC.
D. Four rules that WarmupHMC gained after 0.3.14, built in 0.1.93 from
   WarmupHMC 0.3.54. The files named first are WarmupHMC's, and the line
   numbers are those of 0.3.54.
   - **One-sided limit of the diagonal scale** (0.3.20).
     `update_loss!(::Diagonal, …; tail_limits)`, `src/MatrixExpressions.jl`
     lines 489 to 519. Where the halo's gradients of a coordinate all lie on
     one side of zero, the refit takes `sqrt(2) / |mean(g)|` when that is
     smaller than `sqrt(sd(q)/sd(g))`. Here it is `_diagonal_scale` in
     `src/adaptation.jl`, which the refit at a restart calls
     (`_halo_refit_value`, `src/warmuphmc.jl`). WarmupHMC reads the signs from
     the halo's rows. The online halo holds no rows, so both halos keep two
     counts per coordinate, `halo_above_g` and `halo_below_g` (`sign_counts`,
     `src/adaptation.jl`); a leaf that takes a row of the ring gives the old
     row's counts back.
   - **Rising log-density gate** (0.3.31). `_log_density_rise` (line 1528) and
     `_rising_gate!` (line 1550), `src/adaptive_warmup_mcmc.jl`. Read at the
     window that reaches `n_draws`, when the divergence gate does not restart
     and the chain returns four draws or more. WarmupHMC computes the rise from
     the log densities of the retained draws. The chain keeps their sum over
     the first half and over the second half instead (`rise_first`,
     `rise_second`), and `_log_density_rise` in `src/adaptation.jl` takes the
     two means. The gate is in `finish_window!` (`src/warmuphmc.jl`), counted
     in `rising_restarts`; where WarmupHMC warns after the second restart, the
     state says `still_rising`.
   - **Round-trip check of a centring update** (0.3.19). `_roundtrip_failure`
     (line 1929), `_pool_roundtrip_rejection` and `_checked_centering_point`
     (lines 1940 to 1986), `src/Reparametrizations.jl`. An update is refused
     when the model coordinates of a halo row or of the current point do not
     come back from the new frame within `sqrt(eps)`, absolutely or relative to
     the larger of the two values. Here it is `_roundtrip_holds` in
     `src/adaptation.jl`, read for every moved row and for the point where the
     halo is transported (`src/warmuphmc.jl`); a refusal counts in
     `centering_rejections` and leaves everything as it was, like a nonfinite
     transport.
   - **Centring part of the restart test** (0.3.44, as 0.3.54 runs it).
     `_centering_restart` (line 1849) and `_centering_loss_gap` (line 1872),
     `src/adaptive_warmup_mcmc.jl`. A window whose scales fit restarts anyway
     when the control of a pair scores worse than the pair's best candidate by
     more than `centering_restart_gap`. Here it is `_centering_loss_gap` in
     `src/centering.jl`, read from the window's online scores at the window's
     end in `finish_window!` and counted in `centering_restarts`. WarmupHMC
     leaves the test out for a `WindowSelectionPlan`; the method has no such
     plan.

   The whole-chain check of level walks (0.3.46) is not part of this increment.
   It is with the level frames, in `src/cdar_selection.jl`.

## 7. Acceptance

- Exact component parity: initial step-size search, dual averaging sequence,
  window budgets and boundaries for a fixed transition record, halo selection
  and ring, restart condition, diagonal refit, divergence gate.
- Native Julia against emitted JAX on CPU and CUDA, both precisions.
- Distribution parity against `adaptive_warmup_mcmc(...; init=(; position,
  squared_scale), max_reflections=0, nonlinear_adapt=false)` over seeds:
  windows, restarts, final step size and metric, evaluations, posterior moments.
- A measured batched GPU run on a BRM fixture (the synthetic pretest
  model, d = 1,205, no cells).
