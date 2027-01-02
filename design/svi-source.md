# The GPU SVI numerics as RKM source: inventory and design

Working note for moving the numerics of `python/rkm_svi.py`,
`python/rkm_svi_sweep.py` and `python/rkm_svi_fields.py` into method source in
`src/`, so that JAX, native Julia and later targets are generated from one
text. Read at RKM 0.1.85 and ReactiveKernels 0.2.236 (RKM pinned 0.2.196). Since
22 December the branch is based on the pin of ReactiveKernels 0.2.242. Each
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

### Which hand-written composition each piece replaces

The scan of BRM's inference parts (22 December, its copy 4, "One SVI
iteration") lists what exists only as hand-written Python, with no Julia
source that generates it. Each merged increment deletes the Python of its
rows, so the count of this table goes down with every increment. It stood
at 13 and stands at 10: the reader-site visits, the Newton re-optimization
loop and the coupling update are generated from `src/svi_sites.jl`,
`src/svi_newton_copies.jl` and `src/svi_coupling.jl`.

| Composition, as the scan names it | Lines | Piece | Lane |
| --- | --- | --- | --- |
| Reader-site visits (deleted; `src/svi_sites.jl`) | `rkm_svi.py` 537–566 | 1 | svi-source |
| The Newton re-optimization loop (deleted; `src/svi_newton_copies.jl`) | 188–235 | 2 | station-updates |
| The coupling update (deleted; `src/svi_coupling.jl`) | 372–405 | 3 (379–405; lines 372–378 are the baseline of piece 8) | station-updates |
| The polishing averages | 460–475 | 4 | svi-source |
| The iterate records | 477–494 | 4 | svi-source |
| The finite check | 495–509 | 4 | svi-source |
| The schedule across shape classes | 578–682 | 5 | svi-source |
| Learned centering in the station term | 61–152 | 6 | terms |
| The streaming carry | 155–185 | 7 | terms |
| The packed field term | `rkm_svi_fields.py` 6–104 | 9 | fields |
| The field readers | 135–171 | 9 | fields |
| The conditional row with derivatives | `rkm_svi_sweep.py` 22–75 | 10 | fields |
| The learned field map | 78–255 | 10 | fields |

Piece 8 (the station and global terms with their gradients, `rkm_svi.py`
277–378) has no row: the scan counts it with the iteration itself, which
exists three times (BRM's native loop, `src/minibatch_svi.jl`, and
`rkm_svi.py` 407–512 and 569–684, which are pieces 4 and 5).

## 3. What the source has to say, and what exists

Counts are occurrences in the three files.

| Need | Used for | RKM today | ReactiveKernels today |
| --- | --- | --- | --- |
| **A. Value and gradient of a scalar kernel** with respect to several of its inputs, inside a loop or a map. The kernel contains the model's density, a loop with a carried array and kernels with authored derivatives. (`jax.value_and_grad`: 5) | Station terms, global term, coupling baseline, neighbour terms | Missing. A target supplies its own gradient through a binding | `ad_value_and_gradient_kernel`: one active input and one scalar output. In JAX and C++ the active input is a scalar or a vector |
| **B. Value and directional derivative of a kernel** (forward mode), and a Jacobian as that derivative over the unit directions. (`jax.jvp`, `jax.linearize`, `jax.jacfwd`: 1 each) | Slopes of the conditional rows of a field with respect to its length scales; Jacobian of the correlation factor | Missing | Missing inside a kernel. `prepare_ad_pushforward` exists for a host call in native Julia |
| **C. A kernel with an authored derivative.** (`jax.custom_jvp`: 2) | The centering control, a logistic differentiated by its value so that a saved infinite logit gives zero; the carried prior, which uses BRM's gradient | No form in method source | `scalar_derivative_rule` and `derivative_rule` |
| **D. A map over an axis** of a kernel or of an update, nested, with the choice between all cells at once and one cell at a time. (`jax.vmap`: 40, `jax.lax.map`: 7) | Design points of a station (at once), stations (one at a time: 142 MB against 4.42 GB in `design/svi-device.md`), cells, rows, patterns | `MappedKernel`: a pure kernel over the last axis, always at once, and not lowered to one kernel (`src/resolved_kernel.jl` line 65). A loop gives one at a time | `plate`, with both layouts |
| **E. Reads and writes at index arrays:** gather; set, where a masked or out-of-range entry is dropped; accumulation at repeated indices. (`.at[].set`: 17, `.at[].add`: 19) | State of the stations of a batch, sparse gradients, field scores | Three masked-set helpers in `src/minibatch_svi.jl`, which the Julia emitter recognises by name (`src/julia_math.jl` line 358); `v[i] = x` and `A[:, j] = x` in updates | A loop with indexed writes is generated one write at a time unless the writes are independent. No accumulation as one operation |
| **F. Branches and loops on data:** a branch that skips work, a selection, a bounded `while`, a loop over a range read from data. (`lax.cond`: 10, `while_loop`: 1, `fori_loop`: 3, `jnp.where`: 34) | Empty buckets, Newton trials, ragged site entries, neighbour visits | Present: `if`, `while`, `for i in a:b`, `break`, early `return`, `ifelse` | Present |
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
   family. The two authored derivatives of today's Python (need C: the
   centering control and the carried prior) are BRM's to write: BRM defines
   `centering_control` and `carried_density` with their slopes, as it defines
   every other equation of the step, and the text calls them (decided on
   22 December). RKM's text holds no authored derivative.

   BRM 0.3.146 is that work (read on 22 December, before
   it landed in BRM): `carried_density(point, coupled, prior)` has the value
   of the Python step for step and the two slopes of the Python's rule, in
   reverse mode, which is the only mode the station density is
   differentiated in. Its `prior` is the arrays of one unit, so the text
   reads them out per station. BRM sets the shifted rows where the Python
   adds at them; the two agree while the coupled rows of a unit are
   distinct, which the host guarantees today (`_svi_carried` pads nothing).
   `_brm_svi_spectral_slope` is always 1, because the floored scale is
   `e^F + s`; it is not a term of the text.
3. **The model is a target.** Its densities enter the method as bindings that
   supply value and gradient, as the target of HMC does. The reverse
   derivative of need A uses that gradient.

   The model is four names, bound when the method is built (ReactiveKernelMethods,
   23 December, on ReactiveKernels' answer of 03:08). No derivative kernel is
   built through them:

   ```julia
   density, slope = station_logdensity_slope(joint, owner)  # one station's log density, its slope in the joint point
   density, slope = global_logdensity_slope(joint)          # the same for the globals
   values = model_values(joint)                             # the constrained values that centering reads
   slope = model_values_slope(joint, weights)               # the slope in the joint point of sum(weights .* values)
   ```

   Today the host supplies them: in JAX from the model's module
   (`jax.value_and_grad` of `unit_log_density`, `jax.vjp` of the values). When
   ReactiveKernelsPPL gives the model as kernels, the first
   two are derivative kernels of those kernels and the text does not change.

   A term around the model writes the chain rule out in three steps. The
   station term is the case:

   ```julia
   # 1. What the text does before the model: the point the model is asked at,
   #    and what the text adds to the model's density.
   (; joint, added) = station_point(globals, point, station, logits, values, unit)
   # 2. The model.
   density, direction = station_logdensity_slope(joint, owner)
   # 3. The chain rule. `station_pull` is dot(joint, direction) + added as one
   #    kernel, with `direction` held fixed; its slope in the inputs is
   #    (∂joint/∂x)' direction + ∂added/∂x.
   pulled, slope = station_pull_slope(globals, point, station, logits, values, unit, direction)
   value = density + added
   through_values = model_values_slope(base, slope.values)   # the globals also move the values
   ```

   `unit` holds the arrays of the station's carried prior. It is read from the
   tables before step 1 and is an input of both, because BRM's rule for the
   density of that prior takes it as data.

   A derivative takes numbers and arrays, and no names. So a table that it
   reads holds none: the names by which a text picks a value of the model are
   in a table of their own, which the build gives under `constants` alone
   (`plan` and `names` of `_stations`).

   Where the text only writes entries of the joint point (the global term,
   the mapped values of a field), step 3 is a read of `direction` at those
   entries.
4. **A pure map is a comprehension** over the slices of an axis. It makes new
   values, so its cells are independent by construction.

   ```julia
   terms = [projection(X[:, j, k], W[:, k]) for j in axes(X, 2), k in axes(X, 3)]
   values = [t.value for t in terms]
   ```

   The choice between all cells at once and one cell at a time never changes
   a result, so it is not part of the text. It is a choice of the transform
   or the generator for one target, in ReactiveKernels
   (decided on 22 December); by default a
   comprehension runs all slices at once. The port needs that choice per
   map: today's device program maps the design points of a station at once
   and the stations one at a time, which takes 142 MB where all at once
   takes 4.42 GB (`design/svi-device.md`). The `slots` keyword of
   `compile_state_transition` that was proposed for it is withdrawn.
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

   The loop runs one slot after another on every target, which is right for
   any batch: a unit that is repeated in a batch sees its own earlier update.
   The author writes nothing about whether the slots may run together
   (decided on 23 December; it replaces the rule of 22 December that the text
   says so at the loop). A statement in the text would be a promise about the
   data, and a wrong promise would change results on the device without an
   error. The build is to work it out: it can read from the loop which
   entries each round touches, run together the rounds that touch distinct
   entries, and keep the order where it matters. Until it does, the device
   runs the slots in order, which is right and may be slower. A comment at a
   loop of the texts that says its passes may run together records why that
   will be safe; it changes nothing that is built. For a sum into repeated
   entries (`total[bin[k]] += value[k]`) running together hands the order of
   the additions to the device. A sum over slots is written after the loop,
   on the per-slot results. No helper only moves data: the three scatter
   helpers and the special case in `src/julia_math.jl` are removed with this.
6. **`src/minibatch_svi.jl` joins the same text.** A ported piece that meets
   one of its `step!` entries rewrites that entry as an equation in the
   same increment, with a check that the equation gives the entry's values
   within a stated tolerance (point 21).
7. **Nothing is added to RKM's emitters.** A piece that needs A, B, D or the
   accumulation of E waits for the generator. Its need is filed with a small
   public reproducer, for the lowering in this package or for the
   generation in ReactiveKernels.

   A need has up to three parts. The front end (the text of a method becomes
   a scheduled program) is written with this port, one construct
   per commit with its toy as the test on the reference interpreter, and
   read by another author of the front end before it lands, on top of the
   authoring bundle (RKM 0.1.91). The hand-over (the scheduled
   program becomes ReactiveKernels' structured form) is the work on the one
   route from a method to a ReactiveKernels kernel, with the storage for
   slices of rank-3 arrays. Generation is ReactiveKernels'.

   | Front-end construct | Toy | Written by |
   | --- | --- | --- |
   | A read at a vector of indices (`x[rows]`) | that lane's own | station-updates |
   | A write at a vector of indices (`point[entries] = values`, `point[entries] -= shift`) | `_placed` | station-updates |
   | A comprehension inside an update | that lane's own, from its filing of need D | terms |
   | Pure methods of a kernel | that lane's own, from its filing | terms |
   | A binding that returns a record | that lane's own | fields |
   | A binding passed on to a pure kernel | that lane's own | fields |
   | A write to a slice whose right-hand side is computed in the same statement (`mean[:, g] += (value[:, k] .- mean[:, g]) ./ count[g]`) | `_group_means` | fields |
   | A loop over a list of parts that is fixed when the method is built | `ensemble` | svi-source |
   | A state built inside an update and stepped by a called update (`c = cell(x, w); double!(c); total = c.scaled`) | `single` | svi-source |

   Written by 22 December, each with its toy in `test/update_syntax.jl`: the
   read and the write at a vector of indices (station-updates), the
   comprehension and the first half of the pure methods (terms), the three
   constructs of the fields lane. They were written on one base in three
   lanes. Applied one after another they meet in two places. In
   `_layout_expr` of `src/source_layout.jl` the read at a vector of indices
   and the slice write both give the layout of an indexed read; the first
   covers the second (a colon keeps its axis, an integer drops it, a vector
   of indices brings its own). In `test/update_syntax.jl` the toys are added
   at the same places and all stay. The series is put on
   the authoring bundle (RKM 0.1.91) in the order
   station-updates, terms, fields once the bundle has landed, and the test
   file runs once on the whole series.

   The last row is what the split form of the Newton copies needs: one
   station's copy as a state of its own, built in the loop and stepped by a
   called update. Today a state built inside an update gets no layout. Until
   it does, the copies are one loop with the `while` in its body
   (`src/svi_newton_copies.jl`).

   The comprehension is written against today's `MappedKernel`: one call of
   a kernel mapped over the last axis, with whole values or last-axis slices
   as inputs. Two things follow for the text. A map over two axes is not a
   front-end change (`MappedKernel` holds a `PureKernel`), so the stations
   stay the loop whose slots may run together and only the design points of
   one station are a comprehension. And the mapped kernel cannot be a
   derived kernel until ReactiveKernels returns the derivative as a kernel
   with named results; the station terms wait for that. The loop over a
   list of parts is written on the authoring
   bundle once it has landed, because the bundle already holds a state
   inside another state.

   Need J (a binding that supplies its own slope) is not ours: the
   declaration is the front end's and the derivative
   through the open call is ReactiveKernels'. The native stub of the SVI
   terms stays until both exist.
8. **The source is ordinary array code.** It manages no buffers. Running
   without allocations is an optional preparation on top of it, by
   ReactiveKernels' non-allocating pass, a separate path that a caller may
   leave out. Step 7
   measures that preparation; it changes no equation.
9. **Structure that is fixed when the method is built is an ordinary loop**
   over a list: the terms of a prior, the factors of a field, the groups of
   stations. The build unrolls it. The stations are grouped by the size of
   their coordinates because a device wants arrays of one shape; each group
   is a part with state of its own shape, and the iteration loops over the
   groups (`for group in groups`), as `bind_buckets` does in Python today.
   The text of one group is the text for stations of any size, so a later
   generator that lays out ragged stations itself only removes that loop.
10. **Everything an iteration does is a step of the method.** The
    re-optimization loop, the coupling update, the polishing averages, the
    iterate records and the finiteness flags are steps of the iteration
    (pieces 2, 3 and 4), not code around it.
11. **The phase is a value the iteration reads.** Today one program is
    compiled per block length, `history`, `polish` and `whiten`
    (`ext/brm_gpu_svi.jl` line 423), so the phase is a switch at build time.
    In the text the phase is a named value and the parts that depend on it
    are plain `if`s. A build may fix the value, which gives today's programs
    and throughput, or leave it an input, which gives one program for all
    phases. The text is the same in both.
12. **State has its final shape from the first iteration.** The global Adam
    moments have length n + r from the start; today they change length once,
    from n to n + r, and `_svi_moments` in `ext/brm_gpu_svi.jl` pads them.
    A trace that grows (the ELBO, the list of windows) is kept by the
    caller; a decision that reads it reads a bounded tail, and that tail is
    a value of fixed length. The stopping decisions themselves are BRM's
    driver today and are not in the three Python files, so they are outside
    the ten pieces; the state of piece 4 leaves room for the tails.
13. **The batch is an input, in the caller's order.** No text sorts a batch
    or removes repeats. Units have different numbers of entries (the ranges
    `offsets` of the reader sites). That a uniform batch is today the
    `collect` of a `Set{Int}`, so that its order is a hash order, is in
    BRM's draw of the batch and outside this port.
14. **A non-finite update is refused before anything changes.** The source
    states BRM's native rule (`_brm_svi_check_finite`, BRM `src/nlme_svi.jl`
    lines 1260–1288 at `869b9e32`, called at line 1429): the value and the gradients of
    the global term and of each station's term are tested before a factor
    changes. If one is not finite, the iteration changes nothing, the later
    iterations of the block change nothing, and the result names the term
    (global or station, value or gradient). Today's device program differs:
    it performs the update, tests the updated values (`rkm_svi.py` 495–509)
    and returns one flag per iteration; the host then raises an error and
    drops the whole block, its iterations before the bad one included
    (`ext/brm_gpu_svi.jl` lines 435–438), and no test covers it. For a run
    in which every term is finite the two rules compute the same update. Whether
    an update can be non-finite when every term is finite is read when piece
    4 is written; if it can, the test of the updated values stays as a
    second flag. The test comes with piece 4: an iteration with a non-finite
    gradient on the tiny fixture leaves every state value as it was (a
    value that is only kept, so compared exactly) and reports the term. The branch costs GPU time once per
    iteration; it is measured with that piece.
15. **The drivers map and compile through one helper.** RKM's drivers map
    over chains and compile every generated function through
    `python/rkm_checks.py`, and a test fails on any other `jax.vmap` or
    `jax.jit` under `python/` (`test/jax_checks.py`, since 22
    December). `rkm_svi.py`, `rkm_svi_fields.py` and `rkm_svi_sweep.py` are
    its stated exception while this port rewrites them. When the rewritten
    drivers land, their map and compile sites go through that helper and the
    three names leave the exception list in `test/jax_checks.py`. Every
    module of a fit, the model's too, is exported with
    `runtime_checks = :checkify`. A mapped SVI branch that runs
    a checked call is the case the helper exists for.
16. **How a text calls what it does not define.** Something that is the
    same for the whole build is called by its name, and the name is bound
    when the method is built: BRM's kernels, the model's densities, the
    pieces that another piece calls. A derivative is built from a kernel in
    which these names are filled in; the four names of the model are the
    exception (design point 3). Something that differs between the
    parts of a list fixed at build, such as a field's authored map, is held
    by its part and passed as an argument from the loop over the list. A
    derivative takes numbers and tables, and whoever calls it passes them:
    the kernels that call the slope of `station_density` are methods of the
    state that holds the model's tables. A text calls a method of another
    state with that state as first argument, as the iteration calls `step!`
    of the coupling update. A part that is absent is `nothing`, and a text
    asks `isnothing(part)`.
17. **The iteration holds the loop over the slots of a batch**
    (`src/svi_iteration.jl`). The terms run one station at a time, and the
    design points of one station run together. A slot that holds no station
    of the group is skipped. A group holds `stations` (`mean`, `entropy`,
    `logits`, and `root` and `precision` or `log_scale` and `loading`),
    `control`, `optimizer`, `coupling`, `average` and `bucket`, and the index
    of a station is its index within the group. The other pieces read these
    names.
18. **A loop lives in a method of a state; a kernel outside a state holds
    equations only.** RKM's `@kernel` takes a kernel whose name ends in `!`
    and a kernel with methods itself, and hands every other kernel to
    ReactiveKernels' `@kernel`. That one takes input names, assignments and
    `return`, and refuses a `for` statement. A method of a state also gets
    the names bound at build; a kernel outside a state does not. So a loop,
    a branch on a constant of the build and a call of a bound name stand in
    a method of a state or in a routine with `!`. A kernel that a derivative
    goes through is built by ReactiveKernels, so it holds equations only, and
    its bound names are filled in when the method is built
    (`KernelSpec(definition; bindings)`).
19. **The station term has one name in all texts.** It is a method of the
    state of a group's stations:
    `station_term(globals, point, station, logits; sections=nothing, mapped=nothing)`
    gives `value` and `slope` with `slope.point`, `slope.globals`,
    `slope.logits`, and `slope.mapped` with learned field centering. Another
    text calls it with that state first. A map over entries of which some
    are padding is written as a loop in order that skips a padding entry, as
    the Python does: the check is agreement within the stated tolerance
    (point 21), and a padding entry that is not finite must not reach the
    slopes of the valid ones.
20. **The fit is a state, and the iteration and the block are its methods**
    (`_svi_fit` in `src/svi_iteration.jl`; the spelling was decided with
    the front end on 23 December). An equation
    declares each part: the groups, the state of each group's stations in
    the model (`targets`), the reader sites, and with fields the readers and
    one state per field. A record that arrives as an input has fields and no
    methods, so a group has methods only because an equation declares it.
    The global factor is the fit's field `factor`. What is fixed for one
    group and differs between groups is a constant of its bucket
    (`bucket.structured`), not a constant of the build. The fit hands the
    parts that a group's methods call (`target`, and with fields `packed`,
    `readers`, `sweeps`) to those methods. A group's `point_term` is where
    the texts meet: the station term of the terms' text, what a packed field
    adds, or the sweep's term around the station term. `station_terms` maps
    it over the points of a design, for the group's own terms and for the
    Newton copies. The layout of the model's joint point (`owners`, `base`,
    `global_entries`, `station_entries`) is the table `model` of the terms'
    text; every text reads it from there. The fit holds no equation over
    several groups: such a quantity is a stored value that a statement
    updates (decided on 23 December).
    What a part is, as decided with the front end on
    23 December for the six things this text needs beyond the nine
    constructs (all taken): an input of a part names a quantity of its
    holder, so entry n of the fit's list `stations` is the `stations` of
    group n and no copy, and a caller of `iteration!` names the fit's lists
    as outputs. A part, or a list of parts, is an argument of a method or of
    a routine and is handed on, always the same part; it is not assigned to
    another name in an update, stored in a record or returned. An entry of a
    list of parts is that part at an index written as a number. A part may
    be there or not by a choice of the build. A method without `!` owns the
    names it assigns, one set for each call, and may call a routine with `!`
    that writes only into a name of the caller's own. In a loop over a list
    of parts, a name that the body assigns first belongs to one pass of the
    body. `src/svi_iteration.jl` ends with these rules and the construct
    whose commit carries each.
21. **Equal digits are no condition** (decided on 23 December). The port
    is checked against BRM's native iteration within a stated tolerance. No
    check of the port asks for equal bits of a computed number, neither
    against the hand-written Python nor between two builds of one text
    (points 6, 14 and 19 and section 6 state the tolerance). Exact
    comparison stays for a value that is only copied (an upload and its
    download, a refused block that leaves the host's state untouched), for
    counts, and where it saves a run: a program whose generated text is
    unchanged need not run again. The landing text carries the time of one iteration
    on the GPU beside the hand-written Python on the same data, and the time
    of a first call (generate, trace, compile, first execution).
22. **Indices**, for every piece. A generated module takes and returns
    Julia's indices, which count from one, as its text is written. The
    Python driver counts from zero in every index that it reads an array
    with itself. The two meet in two places only, and the driver converts
    there: it adds one to an index that it hands to a generated module
    (`rows` of the coupling step), and it takes one from an index that a
    generated module hands to one of its functions (the slot that the
    Newton copies give `station_terms`). An array of indices that only
    generated code reads is stored in Julia's indices and handed over as it
    is (the reader sites' `offsets`, `coordinate`, `position` and `slot`,
    the coupling's `columns`). The host uploads each array in the form of
    its reader. A generated module is called by the names of its inputs
    and results (`by_name` in `python/rkm_svi.py`), never by position.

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
starts from the refactoring of that file of 22 December once it has
landed.

## 6. Checks for each piece

- The reference interpreter (`run_resolved`) against the hand-written Python
  on a small CPU problem. `test/brm_svi_iteration.jl` already compares the
  Python with BRM's native step for sites, Newton trials, buckets, field
  scores and sweep rows.
- Generated JAX against the hand-written module: agreement within a stated
  tolerance that rounding explains, 2e-11 in `test/brm_svi_iteration.jl`.
  An accumulation at repeated indices is the expected source of a
  difference, because the order of a device scatter is not specified.
- Across targets (the reference interpreter, native Julia, JAX) the
  comparison is to the same tolerance. BRM holds its 99 SVI and Vecchia
  kernel equations equal in the same way: natively, as a kernel graph and
  in JAX to 1e-12 (BRM `test/nlme_svi_device_kernels.jl` lines 341–371).
- The hand-written Python of the piece is deleted in the same commit.
- `test/brm_svi_iteration.jl` needs no GPU. With CPU JAX its 3,463 checks
  take about 23 minutes of one CPU. With `RKM_SVI_STATE_BITS` naming a file
  it appends one digest per result (803 lines). The file is a record: it
  can show that a piece changed no arithmetic, where every line stays
  equal. No check reads it, and equal lines are no condition.
- One throughput measurement on one GPU.
