# Reactive NUTS: one formulation, two emissions

Revision 3, 2026-11-20. The construction and execution interfaces below
describe the integrated candidate. Section 6 gives its acceptance criteria.

## 0. Authority, goal and scope

The user picked, on decision `0d83rcl` (2026-11-19 23:58): *"Build the
formulation and both emissions, proven against BlackJAX and DynamicHMC and
benchmarked; switch no method yet"*. Their comment, verbatim:

> GO. Parallelize as much agentic and compute work as possible. I think another
> follow up will be the ability to "somehow generally precompile" this, such
> that eg whmc could at some point include our new reactive NUTS, and it would
> only have to "pay" for the switched out gradient, not for "everthing else".
> You may need to recruit several frontier agents to come up with a good,
> general solution. The eventual goal would be to add more samplers through
> this method, eg MH, Riemannian HMC (as prototyped initially in RHMC and RK
> IIRC), and more. With the eventual pay off being that we'll be able to emit
> Jax and base Julia code/algorithms (that hopefully eventually will maybe be
> compatible with Reactant).

Earlier wording that shaped this design (feedback #2 on `0d83rcl`, and the
user's message of 2026-11-19 23:38): NUTS formulated "in the reactive RKM way"
and transpiled "down to a jax kernel that's equivalent to the BlackJax Kernel";
"One Reactive NUTS formulation, two emissions: JAX NUTS (like Blackjax meets
DHMC meets WHMC) and 'most efficient Julia NUTS'", the latter something "that
doesn't allocate, doesn't do more work than needed, that's fully compatible
with WHMC, and handily beats DHMC and AHMC".

**In scope (four increments).**

1. A while-loop instruction and an emission-time validity resolver in RKM.
2. NUTS as a reactive method.
3. Its JAX emission, proven against BlackJAX.
4. Its Julia emission, proven against DynamicHMC and benchmarked.

**Not in scope now** (each is a later decision of the user's): switching any
RKM method to the new kernels; WarmupHMC's tuners as reactive methods; the
general precompile mechanism; wiring the kernel into WarmupHMC (public, while
this repository is private); more samplers; Reactant.

**Constraints.**

- Keep reactive automatic invalidation (guiding point `rkm-fresh-start`). Do
  not route the hot loop around the reactive layer; compile the layer away.
- Nothing from `backup/2026-11-15/` is revived. Its receipts are reference
  numbers only.
- No Reactant target and no Reactant-specific lowering
  (`reactant-pause`, `reactant-default-lowering`). The default Julia lowering
  should be code Reactant could later handle: fixed shapes, explicit state, no
  recursion.
- AdvancedHMC may be loaded in a scratch benchmark environment as a comparator
  only (decision `00qayzt`). Every other TuringLang package stays out.
- The design must generalise: Metropolis–Hastings and Riemannian HMC are the
  named next samplers. Nothing here may be NUTS-specific in the method
  language, the resolver or the emitters.

## 1. Package responsibilities and starting point

ReactiveKernels (RK) owns the pure calculation at a given set of inputs.
An RK graph can react to a replacement input by invalidating its cached
dependents. Each kernel still describes a value as a function of its inputs.
ReactiveKernelMethods (RKM) uses RK's planning, preparation and target
emission for these kernels. RKM describes **when** a method publishes new
values, which cached results survive that publication, and which branch or
iteration sees them. Its resolver and buffer lifetime analysis belong here.

For a leapfrog step, the model supplies a pure value-and-gradient at a
position. RKM publishes the next position, which invalidates that result.
If a trajectory endpoint is restored with its saved gradient, RKM can
publish both atomically and reuse it. A model package such as RKPPL can
continue to supply the same RK graph independently of the sampler. A
missing operation on a pure graph is an RK upstream issue. An operation
whose meaning depends on earlier method writes belongs to RKM.

The initial design used RKM 0.1.5 as its baseline.

| File at baseline | Existing behavior | Limit for this work |
|---|---|---|
| `src/state.jl` | `Quantity`, `MethodGraph`, `MethodState` with `read!` / `assign!` and run-time validity bits | Values are a `Vector{Any}`; every read checks a flag |
| `src/program.jl` | Instructions `Materialize`, `Assign`, `Transition`, `Sequence`, `Repeat`, `Publish`, `SetValue`, `Choose`; interpreter `run!` | No while loop |
| `src/jax.jl` | JAX emission of the instruction tree | State is `(values, valid)`; every read is `lax.cond(valid[i], keep, compute)` (`src/jax.jl:206`) |
| `src/bindings.jl` | `PureKernel` (an RK kernel), `BlackBoxKernel` (one implementation per target) | — |
| `python/rkm_blackjax.py` | The only BlackJAX binding | — |

Measured on JAX 0.12.0.1: `jax.vmap` of such a read contains no `cond`; the
recipe's operations run unconditionally and `select_n` picks the result. With
chains batched, a gradient read through the baseline emitter would therefore be
computed on every read, valid or not.

Earlier measurement of the same lever natively (brief `v3reac` of
ReactiveKernels:hmc, 2026-08-26, 8-dimensional Gaussian, trivial gradient):
run-time reactive NUTS about 0.49 million gradient evaluations per second;
the same sampler with its leaf compiled to a straight-line schedule about
2.70 million; AdvancedHMC about 1.13 million; DynamicHMC about 0.96 million.

## 2. The method language: additions

- **`While(condition::Symbol, body)`.** Runs `body` while the Boolean quantity
  `condition` reads true. The condition is read before every iteration,
  including the first. Interpreter: a plain loop. JAX: `lax.while_loop`.
  Julia emission: `while`.
- **Method fragments.** Julia functions build ordinary instruction sequences.
  For example, `_nuts_subtree` includes the sequence returned by
  `_nuts_leapfrog`. The resolver sees the assembled instruction tree.
- **Indexed storage.** A read or replacement names the array axis and index
  origin. A checkpoint update publishes a matrix with one row replaced.
  Julia can write just that row in an exclusively owned buffer. JAX lowers
  the same operation to an indexed update. RK computes the numerical values
  written to checkpoint and leaf arrays.

## 3. The resolver: validity decided at emission time

The opt-in entry is `resolve_method(method; valid, outputs)`. Both arguments
are ordered tuples of quantity names. The entry value for each name in
`valid` is the exact stored value, including any explicitly assigned derived
quantity. Every source must be present. Unlisted derived quantities are
invalid. Shape/dtype prototypes needed for tracing or workspace construction
are separate from these values. Resolution never calls the target to discover
a shape. One invocation runs the method and then reads each requested output
in order. The result is that ordered tuple. The general `MethodState` API
continues to expose runtime validity and snapshots.

### 3.1 Rules

- Resolve dependencies in interpreter order on the executing path, and call a
  recipe only on its first invalid read. Explicit `Materialize` is observable,
  even if the value is subsequently dead. A transition executes exactly once.
  Snapshot all inputs of a parallel assignment before overwriting any output.
  Invalidate the union of transitive dependents and establish all outputs
  together, including published overrides of derived quantities.
- Joins and loop heads may have different validity on their incoming edges.
  Keep the paths distinct to the first demand, overwrite, or point where they
  agree. A resolver can specialize paths or peel a loop entry. It can reject
  an unresolved case with a quantity and program point. Speculatively
  materializing an invalid recipe, dropping a valid override and recomputing
  it, and moving a throwing or effectful call across a condition all change
  semantics. A runtime cache flag would defeat the resolved interface.
- `Repeat` reads its count once, has a zero-trip path, and publishes the index
  before each iteration, even when an index-dependent cache exists.
  `While` runs its test region on entry and after each body. Both the first
  body and the false exit see the values materialized by the test.
- Liveness includes explicit and implicit reads, recipe dependencies, and
  observable outputs. Code generation may discard dead *storage*, while
  preserving required calls and their order. Handle old-value aliases
  separately from quantity-name liveness.

### 3.2 Shared interface for the resolver and emitters

The field names, order and node types live in `src/resolved_program.jl`.
`ResolvedMethod(graph, inputs, outputs, body)` names all entry values in
positional order. The interpreter for the resolved program is
`run_resolved(program, args...) -> tuple`. Named quantities in the body
denote the current binding of the name. The IR owns no runtime validity state.

- `ResolvedCompute` evaluates the graph quantity's recipe using current
  dependencies. `ResolvedCall` executes a transition. Both can return arrays
  that alias inputs or temporary storage. The emitter owns retention.
- `ResolvedPublish` copies several values simultaneously (including cycles).
  One destination represents `Assign`. `ResolvedConst` handles `SetValue`.
- `ResolvedIf.merged` lists live values yielded by the arms, in the same
  order on either edge. Each arm can read live enclosing values.
- `ResolvedWhile.test` is a sequence returning its condition via the named
  slot. `carried` in both loop types lists the values modified in the loop
  and needed across iterations or on exit. Read-only enclosing values may
  be captured. The count or condition keeps its original scalar type.
- Include all necessary loop and branch live-outs for a straightforward
  tuple-carry JAX emitter. Native buffer planning may conservatively use
  private destinations and scratch temporaries. A dead *name* alone never
  authorizes mutation of its old storage. For instance, `q` may be shared
  by the caller, both trajectory endpoints and the current proposal.
- A counted loop can need a recipe on the first iteration only. For
  example, the warm-up methods initialize sampler state lazily and then
  publish its replacement alongside the new key on every step.
  `ResolvedPeelRepeat` captures the count and executes its `empty`
  region on zero trips. A positive count runs `first` at index 1, threads
  `carried` through `body` at indices 2 through the saved count, then
  runs `finish`. Both paths yield `merged`. This preserves the order of
  calls on entry and the exact validity of each exit.

### 3.3 Checks that come with it

- Equivalence with `run!` on the package's real methods and on randomly
  generated small methods (values equal, exactly).
- A report per method: how many `Compute` nodes of each black-box kernel sit
  inside each loop and inside a data-dependent `If`. For the JAX target a
  black-box recipe inside a data-dependent `If` is a warning, because batched
  execution computes both arms.
- Opt-in per method. Existing methods and their checked-in Python stay
  byte-identical until they are migrated on purpose.

## 4. NUTS as a reactive method

One algorithm in BlackJAX's iterative structure, with a stopping-rule switch.

### 4.1 Quantities

Sources (assigned by the method or supplied by the caller):

- target: `control` (whatever the density depends on besides the position);
- kernel settings: `step_size`, `inverse_mass` (diagonal or dense),
  `max_depth`, `divergence_threshold` (1000);
- chain state: `position` with its `logdensity` and `gradient` (valid if the
  caller supplies them, recomputed on first read if not);
- per transition: `momentum0`, `energy0`;
- trajectory: left and right end bundles `(q, p, ℓ, g)`, `momentum_sum`,
  `n_states`;
- the active leaf bundle `(q, p)` during integration;
- proposals: the transition's `(q, ℓ, g, energy, weight, sum_log_accept)` and
  the current subtree's;
- checkpoints: matrices `depth × d` (section 4.4);
- counters and flags: `depth`, `leaf_index`, `direction`, `diverged`,
  `turning`;
- randomness: a `key` (or stream position).

Derived (recipes; invalidated automatically):

- `(logdensity, gradient)` from `(q, control)`: the gradient binding;
- `velocity = M⁻¹ p` from `(p, inverse_mass)`;
- `kinetic = ½ p·velocity`; `energy = kinetic − logdensity`;
- `energy_error = energy0 − energy` (NaN counts as −∞);
- `leaf_weight = energy_error`; `leaf_log_accept = min(energy_error, 0)`;
- `leaf_diverged = energy_error < −divergence_threshold`.

The leaf's `q`, `gradient` and `energy_error` are ordinary named quantities.
A method that wants per-leaf evidence (WarmupHMC's centring and metric
adaptation) reads them inside the leaf loop.

### 4.2 Structure

```
transition:
  momentum0 ← draw; energy0 ← energy at (position, momentum0)
  left = right = (position, momentum0, ℓ, g); proposal = position; weight = 0
  While depth < max_depth and not diverged and not turning:
    direction ← draw
    active ← (direction > 0 ? right : left)            # restores q, p, ℓ, g together
    subtree(2^depth leaves)                            # 4.3
    proposal ← subtree failed ? keep : biased choice   # 4.5
    merge trajectory and subtree
    turning ← subtree_turning OR full_span_turning     # 4.4
    depth ← depth + 1
subtree(n):
  While leaf_index < n and not leaf_diverged and not subtree_turning:
    leapfrog                                           # 4.3
    read energy_error, leaf_diverged
    subtree proposal ← progressive choice              # 4.5
    update momentum_sum, checkpoints; subtree_turning ← rule(…)
    leaf_index ← leaf_index + 1
```

### 4.3 Leapfrog, and what the resolver makes of it

Method text: three assignments.

```
p ← p + (ε·dir/2)·gradient
q ← q + (ε·dir)·velocity
p ← p + (ε·dir/2)·gradient
```

Resolved: the first read of `gradient` is valid (loop invariant); assigning
`p` invalidates `velocity`, which is computed for the second line; assigning
`q` invalidates `(logdensity, gradient)`, which are computed once for the
third line. One gradient per leaf, by construction.

For structured metrics the method may keep `M⁻¹p` and `M⁻¹g` as assigned
quantities updated by linearity, so that a leaf costs one metric product (the
trick of WarmupHMC's `TrajectoryEnergy`). For diagonal metrics this does not
matter. First version: diagonal and dense, direct products.

**Arithmetic order matters for the oracles.** Exact reference forms:

- BlackJAX (`mcmc/integrators.py`, velocity Verlet, coefficients 0.5, 1, 0.5):
  `p + (dir·ε) * 0.5 * g`; velocity is `jax.grad` of
  `0.5 * dot(M⁻¹ p, p)`; `q + (dir·ε) * 1.0 * velocity`; then
  `value_and_grad(logdensity)(q)`; then the second momentum update. Energy is
  `−logdensity + 0.5 * dot(M⁻¹ p, p)`.
- DynamicHMC 3.6 (`src/hamiltonian.jl`): `pₘ = p + ϵ/2 * ∇ℓ`;
  `q′ = q + ϵ * (M⁻¹ pₘ)`; `p′ = pₘ + ϵ/2 * ∇ℓ′`; kinetic energy
  `dot(p, M⁻¹ p) / 2`; backward steps use a negative `ϵ`. WarmupHMC's
  `TrajectoryEnergy` differs from this by rounding, so the replay oracle uses
  plain `GaussianKineticEnergy`.

### 4.4 Stopping rules

Both rules call `turning(v_left, v_right, ρ)` on a span with end velocities
`v = M⁻¹p` and momentum sum `ρ`.

| | BlackJAX / NumPyro | DynamicHMC / Stan (default) |
|---|---|---|
| `ρ` used | `ρ − (p_left + p_right)/2` | `ρ` |
| Test | `v_left·ρ ≤ 0 or v_right·ρ ≤ 0` | `v_left·ρ < 0 or v_right·ρ < 0` |
| Spans checked inside a subtree | every completed sub-subtree ending at the current leaf | the same, plus two spans across the middle of each such sub-subtree |
| Spans checked at a doubling | the whole merged trajectory | the same, plus two spans across the join |

**Checkpoints (BlackJAX's scheme, `mcmc/termination.py`).** Leaves of the
current subtree are numbered `n = 0, 1, …`. Two matrices hold, per level, the
momentum and the running momentum sum at the first leaf of a pending
sub-subtree.

- `idx_max = popcount(n >> 1)`; `trailing = number of trailing one bits of n`;
  `idx_min = idx_max − trailing + 1`.
- At even `n`: store `(p_n, sum_n)` at row `idx_max`.
- At odd `n`: for `i = idx_max` down to `idx_min`, the sub-subtree from the
  checkpoint leaf to `n` has `ρ = sum_n − sum_ckpt[i] + p_ckpt[i]`; check it
  against `p_ckpt[i]` and `p_n`. Row `idx_max` is the pair, each lower row
  doubles the span.

**The two extra spans (new here; to be proven by the replay oracle).** A
sub-subtree of `2^j` leaves ending at leaf `n` splits after leaf `m − 1`, with
`m = n + 1 − 2^(j−1)`. Every leaf `m ≥ 1` is the first leaf of the right half
of exactly one such merge, at level `tz(m)` (trailing zero bits of `m`), and
that level's slot is free again before its next use. So at each leaf `m ≥ 1`
store `(p_{m−1}, p_m, sum_{m−1})` in row `tz(m)` of three more `depth × d`
matrices. When the merge of size `2^j` completes at leaf `n` (row
`i = idx_max − (j − 1)` of the checkpoint loop), with `a` the checkpoint leaf:

- left half plus first leaf of the right half:
  `turning(v(p_a), v(p_m), (sum_{m−1} − sum_ckpt[i] + p_ckpt[i]) + p_m)`;
- last leaf of the left half plus the right half:
  `turning(v(p_{m−1}), v(p_n), p_{m−1} + (sum_n − sum_{m−1}))`.

These are DynamicHMC's `combine_turn_statistics` checks
(`x.ρ + y.p₋` and `x.p₊ + y.ρ`). The pair is symmetric under reversing the
span, so backward subtrees need no special case; the replay oracle must
confirm that. At a doubling the same two checks apply to the old trajectory and
the new subtree, which needs the subtree's first-leaf momentum.

A subtree stops at the first leaf where a leaf diverges or any check fires;
both libraries then discard the subtree's proposal but count its leaves in the
acceptance statistic.

### 4.5 Choosing the draw

As BlackJAX (`mcmc/proposal.py`, `mcmc/trajectory.py`):

- Inside a subtree, leaf by leaf: the first leaf is taken; a later leaf
  replaces the subtree's proposal with probability
  `expit(w_leaf − W_subtree_so_far)`; weights and accept sums combine with
  `logaddexp`.
- At a doubling: if the subtree diverged or turned, keep the old proposal and
  add only the accept sum. Otherwise switch with probability
  `min(1, exp(W_subtree − W_old))`.
- Statistics: `acceptance_rate = exp(sum_log_accept) / n_states` over every
  visited leaf; `n_states` counts leapfrog steps.

The leaf marginals are the ones WarmupHMC's `leaf_weights!` computes for
DynamicHMC (multinomial inside a subtree, biased progressive at a doubling).
The draw is not bit-identical to DynamicHMC's for the same random numbers.

### 4.6 Randomness

A per-target binding with three modes:

- **BlackJAX key discipline (JAX).** `k_momentum, k_tree = split(key, 2)`.
  Doubling `s`: `direction_key, subtree_key, choice_key =
  split(fold_in(k_tree, s), 3)`; direction is `bernoulli(direction_key)`;
  leaf `i` of the subtree uses `fold_in(subtree_key, i)` for its choice;
  momentum uses the same transform as BlackJAX: inverse mass A = L·Lᵀ
  gives p = L⁻ᵀ z for standard normal z; a diagonal A uses z / √A. Following this exactly is what makes
  draw-for-draw equality possible. A kernel assembled by hand from BlackJAX's
  own parts already reproduced `blackjax.nuts.build_kernel()` on one key
  (the sweep script in the evidence bundle of brief `8mv7po`).
- **Injected.** The caller passes the momentum, the direction bits and one
  uniform per choice. Used to compare interpreter, JAX and Julia on identical
  numbers, and for the DynamicHMC replay.
- **Native RNG** for production use in Julia.

## 5. The two emissions

### 5.1 JAX

- A generated module exposes `transition(*ordered_inputs)` and the tuples
  `INPUTS` and `OUTPUTS`. For NUTS, `bind_nuts` supplies the entry
  `step(key, position, logdensity, gradient, step_size, inverse_mass, control)`.
  It returns the retained state and trajectory diagnostics as a dictionary.
  The reference adapter packs those values into the BlackJAX state and info
  types. A caller can batch the step with `jax.vmap`.
- `Loop` → `lax.while_loop` or `lax.fori_loop` with a tuple of the carried
  quantities; `If` → `lax.cond` over the merged quantities; pure kernels are
  emitted by ReactiveKernels (`jax_source`), black boxes are imported.
- Precision follows the position's dtype, as the existing binding does.
- A vmapped while runs until the last active chain stops. Carry selects
  preserve finished lanes after a batched body. Measure these padded lanes
  separately from scalar gradient sites and logical leaves. Nested loops
  may pad on different lanes at different doublings. Compare evaluated work
  against BlackJAX at the same batch width and with the same keys and inputs.
- Evidence accumulators stay on the device. No host callbacks in the loop.

### 5.2 Julia

- `prepare_julia(program, prototypes; gradient=:eval)` creates the driver and
  workspace-owned storage. Inspect the generated loops with
  `julia_expr(workspace)`. For repeated calls, prepare a named input template
  once and pack new entry values with `resolved_inputs(template, updates)`.
  Run `transition!(workspace, destinations, oracle!; inputs=args)`.
- Treat all inputs and previously published values as borrowed. RK prepared
  nonallocating kernels can return an input or a buffer reused by the next
  call. Consume a temporary immediately or copy it into the private
  destination before that preparation is used again. Multi-output calls,
  parallel copies and overlapping row writes preserve all old RHS values.
  A slot swap or in-place row update needs exclusive ownership. Write final
  arrays into caller-provided destinations with explicit lifetime semantics.
- The driver calls `ℓ = oracle!(g, q, control)`. It can use different concrete
  oracles with the same prepared workspace. A separate precompilation study
  will measure the cost of changing the oracle in a fresh Julia process.
- The native allocation check measures the complete warm transition with a
  destination-filling oracle, both stopping policies, both metric shapes and
  leaf recording on and off. See `benchmark/nuts/workspace.jl`.

## 6. Oracles and acceptance

| Increment | Check | Reference |
|---|---|---|
| 1 | Resolved program equals `run!` exactly; emitted JAX has no validity flags for resolved quantities | the interpreter |
| 2 | The method runs through the interpreter; distribution checks on a Gaussian and a funnel | exact moments |
| 3 | BlackJAX rule: same position, step count, doublings, flags and acceptance rate as `blackjax.nuts.build_kernel()` for the same key; Float32 and Float64; CPU and CUDA; vmapped | BlackJAX 1.7.1 |
| 3 | One joint value/gradient evaluation per scalar leaf; no gradient speculatively evaluated by a cache or branch select. Report logical leaves, padded vmapped work, time per gradient and compile time on the exact panel | BlackJAX on the same panel |
| 4 | DynamicHMC rule, injected momentum and directions: same leaf sequence (positions and gradients in evaluation order), step count, depth, termination kind and acceptance rate | `DynamicHMC.sample_tree(…; p, directions)` with a target wrapper that records every evaluation |
| 4 | Leaf probabilities equal `leaf_weights!` | WarmupHMC |
| 4 | Interpreter, JAX and Julia agree on injected randomness | each other |
| 4 | `@allocated == 0` | — |
| 4 | Gradient evaluations per second with the same gradient function | DynamicHMC and AdvancedHMC, on an 8-dimensional Gaussian (ε = 0.25) and a 5-dimensional AR(1) with ρ = 0.5 (ε = 0.3), unit metric, depth 10, and on the exact panel |

Notes:

- `DynamicHMC.Directions` is a `UInt32`; bit `k` (lowest first) is the
  direction of doubling `k`, set meaning forward.
- Equality with the references is exact for discrete outcomes. For positions
  report whether it is bitwise; if a rounding difference appears, find the
  arithmetic-order cause before accepting a tolerance.
- The speed claim told to the user: about a factor of two over DynamicHMC and
  AdvancedHMC when the gradient is trivial (earlier receipts: 1.42 and 1.33
  million gradient evaluations per second against 2.27 for the earlier RK
  sampler and 2.65 for NUTS.jl on the AR(1) test); parity in gradient count
  when the gradient dominates.
- Stopping-rule behaviour on the Stan looping test is in brief `8mv7po`.

## 7. Work packages

Ready now, independent of each other and of the design review:

- **A. BlackJAX parity harness** (`test/`, Python): reference outputs of
  `blackjax.nuts.build_kernel()` for a fixed set of keys, targets, step sizes
  and metrics (all `NUTSInfo` fields), the key-discipline helper of 4.6, and a
  tool that counts gradient evaluations and `select`s in a compiled function.
- **B. DynamicHMC replay harness** (`test/`, Julia): the recording target
  wrapper, runs of `sample_tree` with given `p` and `directions`, stored leaf
  sequences and statistics, and `leaf_weights!` reference values.
- **C. Benchmark harness** (scratch environment with DynamicHMC and
  AdvancedHMC, never a dependency): the two trivial-gradient targets and the
  panel, same gradient function for every sampler, gradient evaluations per
  second and allocations, baseline numbers for the two comparators.

After the design review:

- **D. Resolver and `While`** (sections 2 and 3). Critical path.
- **E. NUTS formulation** (section 4) on the interpreter. Needs only `While`
  from D.
- **F. JAX emitter** and **G. Julia emitter** over the resolved program
  (section 3.2). Parallel to each other once 3.2 is frozen.

Design review in parallel with A to C, by independent reviewers:

1. the resolver's rules and the resolved program: soundness, and whether they
   carry Metropolis–Hastings and Riemannian HMC (an implicit integrator is a
   fixed-point `While`; a position-dependent metric is a quantity derived from
   `q`);
2. the Julia emission: buffer discipline, the gradient boundary, what the
   later precompile work will need from it;
3. the JAX emission: batched control flow, what stays cheap under `vmap`.

## 8. Choices in the integrated implementation

The resolver infers the loop carries. For a cold legacy warm-up entry where
the validity of a demanded quantity still depends on the incoming path, it
reports the quantity and program point during resolution. The runtime
interpreter continues to support these entries.

The method constructor fixes the stopping rule, diagonal or dense metric,
Float32 or Float64 scalar kernels, and optional leaf recording. Position,
cached target values, controls, step size and inverse mass are entry values.
The compilation mechanism for future samplers remains a separate decision.

## 9. Sources read for this draft

- BlackJAX 1.7.1 and NumPyro 0.22.0 as installed in `kb-jax-cuda-python` on
  gordito; DynamicHMC 3.6.0 in gordito's Julia depot; WarmupHMC `912e1ec`.
- Briefs `pxc2m8`, `cfmb5o`, `8mv7po` of this lane; brief `v3reac` of
  ReactiveKernels:hmc; receipt
  `backup/2026-11-15/benchmark/receipts/nuts-g7-v1.toml`.
