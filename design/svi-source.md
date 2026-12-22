# The GPU SVI numerics as RKM source: inventory and design

Working note for moving the numerics of `python/rkm_svi.py`,
`python/rkm_svi_sweep.py` and `python/rkm_svi_fields.py` into method source in
`src/`, so that JAX, native Julia and later targets are generated from one
text. Read at RKM 0.1.85 and ReactiveKernels 0.2.236 (RKM pins 0.2.196). Each
ported piece updates the tables below.

`design/svi-device.md` describes the interface between BRM and the device
runner, the device state and the random stream. None of that changes.

## 1. Today

One SVI iteration on the device has three authors:

- BRM owns the equations of each step as kernels (`problem.kernels`).
- `src/minibatch_svi.jl` composes them into the optimizer step of one station
  bucket. It is a Julia function that pushes about 85 `step!` entries. It is RKM
  source, but not in the style of `src/hamiltonian.jl`.
- The three Python files do everything around that step by hand: the station
  and global terms with their derivatives, centering, the prior carried from a
  previous window, Newton copies, the coupling update, reader sites, the
  combination of station buckets, packed fields and learned field centering.
  They hold 103 function definitions in 1,154 lines.

The native binding of the method's station and global terms is an error stub
(`_svi_device_only` in `ext/brm_gpu_svi.jl`), so the method runs under JAX
only. BRM's CPU path is separate hand-written Julia.

## 2. Inventory

A definition is **host** when it places data on the device, binds compiled
code to device data or calls `jax.jit`. Everything that is traced into the
compiled program is **numerics**. Inner functions are listed with the function
that contains them. Line numbers are those of RKM 0.1.84 and 0.1.85.

### Host: stays in Python (13 definitions, about 110 lines)

| Definition | Lines | What it does |
| --- | --- | --- |
| `Block` (`__init__`, `__call__`, `lower`) | `rkm_svi.py` 16–27 | A compiled block with its device data as first argument |
| `Lowered` (`__init__`, `as_text`, `compile`) | 29–39 | The lowered form of a block, for inspection and ahead-of-time compilation |
| `_centering_values` | 51–58 | Converts the numbers of the centering plan to arrays |
| `prepare` | 238–244 | Runs the model's data preparation once and puts the result on the device |
| `bind`, with `build` and the outer `block` | 247–274 | Collects the device values of one bucket and compiles its block |
| `bind_buckets` (outer function) | 569–577, 684 | Collects the device values of all buckets and compiles the combined block |
| `_port` | 42–45 | Picks a named model value while tracing. It disappears with the centering piece: in source it is a field read |

### Numerics: moves into source (90 definitions, about 1,040 lines)

| # | Piece | Definitions | Lines |
| --- | --- | --- | --- |
| 1 | Reader sites | `_visit_sites` with `reader`, `entry` | `rkm_svi.py` 537–566 |
| 2 | Newton copies of dense station factors | `_newton_copies` with `finite`, `reoptimize`, `average`, `station`, `proceed`, `trial` | 188–235 |
| 3 | Coupling update | `update_loading` | 379–405 |
| 4 | The iteration around the optimizer step | `block`, `one`, `scatter`, `blend`, `skipped`, `selected` (inside `_build`) | 407–533 |
| 5 | Combination of station buckets | `block`, `one`, `field_for` (inside `bind_buckets`) | 578–682 |
| 6 | Centering transform and its inverse | `_centering` with `control`, `control_tangent`, `frame`, `select`, `transform`, `cell`, `row` | 61–152 |
| 7 | Gaussian prior carried from a previous window | `_carried_density` with `term`, `density`, `tangent` | 155–185 |
| 8 | Station and global terms with their gradients | `_build` with `global_density`, three `global_vg`, `unit_density`, `likelihood`, `per_draw`, `station_terms`, `station`, `baseline`, `evaluate` | 277–378 |
| 9 | Packed fields | all 24 definitions of `rkm_svi_fields.py`: `_correlation` (`covariance`), `_pattern`, `_lengths` (`row`, `contract`), `_whiten`, `piece` (`term`, `channel`, `subtract`, `scores`, `accumulate`, `back`), `_length`, `_law` (`transform`, `solve`, `empty`), `_readers` (`one`, `slot`), `prepare`, `contribution` | 1–215 |
| 10 | Learned field centering (the neighbour sweep) | all 22 definitions of `rkm_svi_sweep.py`: `_rows` (`channel`, `solve`, `row`, `slopes`, `direction`, `selected`, `entry`), `_joint_point` (`read`), `prepare` (`shift`), `_map`, `apply_field_map`, `_prior`, `_reverse`, `shared_term`, `station` (`other`, `evaluate`, `visit`, `add`) | 1–255 |

Definitions per piece: 3, 7, 1, 6, 3, 8, 4, 12, 24, 22.

## 3. What the source has to say, and what exists

Counts are occurrences in the three files.

| Need | Used for | RKM today | ReactiveKernels today |
| --- | --- | --- | --- |
| **A. Value and gradient of a scalar kernel** with respect to several of its inputs, inside a loop or a map. The kernel contains the model's density, a loop with a carried array and kernels with authored derivatives. (`jax.value_and_grad`: 5) | Station terms, global term, coupling baseline, neighbour terms | Missing. A target supplies its own gradient through a binding | `ad_value_and_gradient_kernel`: one active input and one scalar output. In JAX and C++ the active input is a scalar or a vector |
| **B. Value and directional derivative of a kernel** (forward mode), and a Jacobian as that derivative over the unit directions. (`jax.jvp`, `jax.linearize`, `jax.jacfwd`: 1 each) | Slopes of the conditional rows of a field with respect to its length scales; Jacobian of the correlation factor | Missing | Missing inside a kernel. `prepare_ad_pushforward` exists for a host call in native Julia |
| **C. A kernel with an authored derivative.** (`jax.custom_jvp`: 2) | The centering control, a logistic differentiated by its value so that a saved infinite logit gives zero; the carried prior, which uses BRM's gradient | No form in method source | `scalar_derivative_rule` and `derivative_rule` |
| **D. A map over an axis** of a kernel or of an update, nested, with the choice between all cells at once and one cell at a time. (`jax.vmap`: 40, `jax.lax.map`: 7) | Design points of a station (at once), stations (one at a time: 142 MB against 4.42 GB in `design/svi-device.md`), cells, rows, patterns | `MappedKernel`: a pure kernel over the last axis, always at once, and not lowered to one kernel (`src/resolved_kernel.jl` line 65). A loop gives one at a time | `plate`, with both layouts |
| **E. Reads and writes at index arrays:** gather; set, where a masked or out-of-range entry is dropped; accumulation at repeated indices. (`.at[].set`: 17, `.at[].add`: 19) | State of the stations of a batch, sparse gradients, field scores | Three masked-set helpers in `src/minibatch_svi.jl`, which the Julia emitter recognises by name (`src/julia_math.jl` line 358); `v[i] = x` and `A[:, j] = x` in updates | A loop with indexed writes is generated one write at a time unless the writes are independent. No accumulation as one operation |
| **F. Branches and loops on data:** a branch that skips work, a selection, a bounded `while`, a loop over a range read from data. (`lax.cond`: 9, `while_loop`: 1, `fori_loop`: 3, `jnp.where`: 34) | Empty buckets, Newton trials, ragged site entries, neighbour visits | Present: `if`, `while`, `for i in a:b`, `break`, early `return`, `ifelse` | Present |
| **G. A loop with inputs and outputs per iteration.** (`lax.scan`: 6) | The iterations of a block with their ELBO and history rows; short recurrences in the fields | Present: counted loops with indexed row reads and writes | Present (`scan`) |
| **H. Structure fixed at construction:** optional parts, and a fixed list of parts with different shapes. (47 lines test `is None`, 5 call `hasattr`; Python loops over buckets, families, instances and fields) | Centering, coupling, sites, fields, re-optimisation on or off; station buckets; centering families | Present for optional parts (Boolean construction constants) and for records. Missing: a loop over a fixed tuple of records with different shapes | Not applicable |
| **I. Linear algebra and small array functions** as kernel operations: Cholesky factor, triangular solve, lower triangle, diagonal, identity, sorted search, index of the maximum. (9) | Coupling update, field solves | Recognises `cholesky`, `logdet` and `\` by matching kernel source (`src/bindings.jl` lines 136–171) | Present for Cholesky, triangular solves, sorted search and `argmax`; the rest to be checked per piece |
| **J. The model as a target of the method:** its global and per-station log densities with gradients, and its constrained values, natively and in JAX | Pieces 6 and 8 | Target bindings exist (`target` in `src/hamiltonian.jl`). For SVI the native binding is an error stub and Python calls the emitted model module directly | BRM's native path uses the partition sampler of ReactiveKernelsPPL |

Every derivative in the three files is first order.

## 4. Design

1. **The text.** Each piece is one state with update methods in the style of
   `src/hamiltonian.jl`, over BRM's kernels. The station state, the global
   factor, a bucket and a field are records with named fields. Today 36 lines
   read a tuple by position (`state[0][10]`, `rows[0][-1]`, `out[12]`). These
   reads go away.

   Conventions of the text, the same in every piece:

   - A method has a `!` only when it changes state. A method that returns
     values is a pure method without one.
   - BRM's kernels are used by name and bound where the method is built, as
     `_replica_pair` in `src/replica_exchange.jl` does. A state lists a
     callable as an argument only when it passes it on.
   - Where a BRM kernel returns several numbers without names, RKM names them
     once, where it wraps the kernel. No text reads a result by position.
   - The last axis of an array is the slot of a batch or the station. Indices
     start at 1, and 0 means none (a padding slot, no owner). A list that BRM
     pads with a valid index and a mask is passed on as BRM builds it: the
     text reads through the masked slot and adds nothing there.
   - A method is short enough to read as its steps. A long computation is
     split into named pure kernels along its mathematical parts.
   - Tables that are fixed when the method is built (a centering plan, the
     carried priors of a bucket) are held by a kernel with pure methods.
     Another kernel calls such a method with that kernel first:
     `recentered(centering, point, controls, frame; station, to_model)`.
   - The density of a station is written once (`station_density` in
     `src/svi_station_terms.jl`). Each derivative of it is built from that one
     method and names its active inputs.
2. **Derivatives are asked for, not written again.** Where the Python calls
   `jax.value_and_grad`, `jax.jvp`, `jax.linearize` or `jax.jacfwd`, the source
   names the kernel and the inputs, and the generator differentiates: Enzyme in
   native Julia, the same JAX calls in JAX. Where the Python composes BRM's
   hand-derived kernels (`_reverse`, `_prior`, `piece`), the source composes
   the same kernels. This keeps every number the same. Neither form is
   replaced by the other in this work.

   The spelling is ReactiveKernels' own: a derived kernel built next to the
   kernel it differentiates, and called in the method like any kernel. With
   several active inputs the slope is a record with one field per input.

   ```julia
   spring_slope = ad_value_and_gradient_kernel(spring, AutoEnzyme(); active=(:a, :b, :s), want=:energy)
   # in a method:
   energy, slope = spring_slope(a, b, s)      # slope.a, slope.b, slope.s
   ```

   The forward derivatives (need B) are asked for as members of the same
   family. A kernel with an authored derivative (need C) uses
   ReactiveKernels' `scalar_derivative_rule` and `derivative_rule` unchanged.
3. **The model is a target.** Its densities enter the method as bindings that
   supply value and gradient, as the target of HMC does. The reverse
   derivative of need A uses that gradient.
4. **A pure map is a comprehension** over the slices of an axis. It makes new
   values, so its cells are independent by construction.

   ```julia
   terms = [projection(X[:, j, k], W[:, k]) for j in axes(X, 2), k in axes(X, 3)]
   values = [t.value for t in terms]
   ```

   The choice between all cells at once and one cell at a time is given where
   the method is built, not in the equations.
5. **Work on state that exists is a `for` loop over the slots of a batch.**
   Each slot reads and writes its own entries, as BRM's native code writes it.

   ```julia
   for k in eachindex(group)
       selected[k] || continue
       g = group[k]
       count[g] += 1
       mean[:, g] += (value[:, k] .- mean[:, g]) ./ count[g]
   end
   ```

   By default the loop runs one slot after another on every target, which is
   right for any batch. Where the method is built, the caller can say that the
   slots of a loop may run together. The generator then emits one gather, the
   body for all slots at once and one masked write. That statement promises
   that the selected entries of the batch are distinct. For a sum into
   repeated entries (`total[bin[k]] += value[k]`) it hands the order of the
   additions to the device. A sum over slots is written after the loop, on
   the per-slot results. No helper only moves data: the three scatter helpers
   and the special case in `src/julia_math.jl` are removed with this.
6. **`src/minibatch_svi.jl` joins the same text.** A ported piece that meets
   one of its `step!` entries rewrites that entry as an equation in the
   same increment, with a same-bits check.
7. **Nothing is added to RKM's emitters.** A piece that needs A, B, D or the
   accumulation of E waits for the generator. Its need is filed with a small
   public reproducer on ReactiveKernelMethods:single-route (lowering) or
   ReactiveKernels:method-emission (generation).
8. **The source is ordinary array code.** It manages no buffers. Running
   without allocations is an optional preparation on top of it, by
   ReactiveKernels' non-allocating pass (the user, 22 December: "I'd have
   thought that the allocation freeness comes as a separate, optional path,
   using rks nonallocating version/pass? Isn't that fully optional?"). Step 7
   measures that preparation; it changes no equation.
9. **Structure that is fixed when the method is built is an ordinary loop**
   over a list: the terms of a prior, the factors of a field, the groups of
   stations. The build unrolls it. The stations are grouped by the size of
   their coordinates because a device wants arrays of one shape; each group
   is a part with state of its own shape, and the iteration loops over the
   groups (`for group in groups`), as `bind_buckets` does in Python today.
   The text of one group is the text for stations of any size, so a later
   generator that lays out ragged stations itself only removes that loop.

## 5. Order

| Step | Pieces | Needs beyond today |
| --- | --- | --- |
| 0 | Throughput of the shipped program on one GPU, on a synthetic public model | none |
| 1 | Reader sites (1) | none: sequential loops and single-entry writes |
| 2 | Coupling update (3), Newton copies (2) | for 3 a read at a vector of indices (`x[rows]`), a front-end change; for 2 a loop over stations in place of a map |
| 3 | The iteration (4) and the buckets (5), with the rewrite of `src/minibatch_svi.jl` | A, D; slot loops that run together (E); H with parts that are state |
| 4 | Centering (6), carried prior (7), station and global terms (8) | A, C, D, J |
| 5 | Packed fields (9) | B, D, accumulation (E) |
| 6 | Learned field centering (10) | A with four inputs, B, D, accumulation (E) |
| 7 | Native Julia from the same text, with its warm allocations | J natively, Enzyme through the generated code |

Steps 1 and 2 leave `src/minibatch_svi.jl` alone. Step 3 rewrites it and
starts from the change of ReactiveKernelMethods:refactor.burn-20261222 to that
file once it has landed.

## 6. Checks for each piece

- The reference interpreter (`run_resolved`) against the hand-written Python
  on a small CPU problem. `test/brm_svi_iteration.jl` already compares the
  Python with BRM's native step for sites, Newton trials, buckets, field
  scores and sweep rows.
- Generated JAX against the hand-written module: equal bits, or the
  difference explained. An accumulation at repeated indices is the expected
  case, because the order of a device scatter is not specified.
- The hand-written Python of the piece is deleted in the same commit.
- One throughput measurement on one GPU.
