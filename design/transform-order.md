# The order of the transforms, from a method's text to running code

This page describes ReactiveKernelMethods 0.1.101 with ReactiveKernels 0.2.461.
When adding or moving a step, explain why it belongs at that point in the order.

## The whole way in one view

```text
text (@kernel)
  │ 1. build                    _kernel_bodies / _kernel_entry, method_graph
  ▼
MethodSpec ───────────────► interpreter (run!), older JAX text (jax_source of a MethodSpec)
  │ 2. rewrite before scheduling   _before_copies, _choose_producers   (compiled transitions only)
  │ 3. schedule                    resolve_method
  ▼
ResolvedMethod ───────────► run_resolved, check_program
  ├─ 4. native Julia            prepare_julia
  ├─ 5. JAX                     jax_source
  └─ 6. ReactiveKernels' form   _resolved_procedure
          ├─ resolved_kernel    update_in_place ► KernelSpec ► C++, WebAssembly, prepare
          └─ resolved_procedure
                │ cut_at, run_together, batched     (optional)
                │ update_in_place
                └─ prepare_device or another consumer
```

Three rules decide most of the order:

- **What asks about the text comes before what rewrites the text.** A check
  that names the author's line needs the instructions as they were written.
- **What holds for every target comes before `ResolvedMethod`, and what only
  one target does comes after it.** One scheduled program serves all of them.
- **Where a value is stored is decided last.** Every earlier step works on
  values, and may change which names share an array.

## 1. Text to `MethodSpec`

`compile_state_transition` (`src/kernel_transition.jl`) and the builders of the
shipped samplers all end in one of two functions of `src/kernel_methods.jl`:
`_kernel_bodies` for the methods of states, and `_kernel_entry` for one free
update. In `_kernel_bodies`:

| | Step | Function | Why here |
| :-- | :-- | :-- | :-- |
| a | Join the method tables of the states, then add the listeners and layers of extensions | `_extend_table`, `_bind_tables!` | An update that is an input of a state may be a point or a layer of an extension, so the table must hold those first. |
| b | Attach phase points, then defaults and equations, state by state | `_attach_kernel!`, `equations` | A text is expanded against the quantities it reads. `_note_places!` marks the end of the equations, before the first quantity of a method. |
| c | Expand each entry into instructions | `_kernel_expand`, `_kernel_invoke` | |
| d | Checks of the texts | `_check_named`, `_check_added`, `_check_guarded` | They speak of what the author wrote. Every later step renames, joins or moves instructions. |
| e | Put the numbers fixed at build in front, then check what is returned | `env.prologue`, `_check_returned` | |
| f | Name the outputs; make a record one value | `_pack!`, `_member_outputs!` | The next steps have to know what the caller reads. |
| g | Leave out what nothing reads, name what is asked for, and read a tuple that is written in parts as its parts | `_check_left_out!`, `_ask_names!`, `_join_parts!` | In this order: each takes the bodies of the one before. |
| h | Move the stores of the arrays in `stored_outside` behind their outermost branch | `_store_outside!` | After (g). It asks what reads an array after its write, and must ask that of the reads the method really makes. |
| i | Merge copies and rename | `_merge_copies!`, `_extension_fields!` | Last, because it changes names. The new names go to the outputs in the same step. |

`_kernel_entry` has steps c, d (`_check_named`), e, f, g and i. It has no states to
join and no `stored_outside`. A free update is built twice: `_requested_fields`
builds it once to see which fields it reads, and ReactiveKernels' planner then
picks producers for those fields only.

`method_graph` (`src/authoring.jl`) closes the build. It finds the layout of
every quantity, checks the lengths of banks, and keeps in `conditions` the sizes
and types that decided a branch. Every target tests those at its entry.

## 2. Two rewrites before the schedule

Both are in `src/kernel_records.jl`, called by `_sampler_transition`
(`src/sampler_transition.jl`):

1. `_before_copies` computes a derived field before a record copy, where the
   original computes it anyway.
2. `_choose_producers` takes a field from its second producer (`@recipe`) where
   the joint result would be overwritten before its other parts are read.

- **Why before the schedule:** the scheduler places a computation at the first
  read that needs it. These two add or change what is read, so afterwards the
  places would be wrong.
- **Why the copies first:** `_before_copies` adds reads, and the choice of a
  producer depends on which reads follow.
- **Not every method gets them.** Code that calls `resolve_method` itself does
  not: NUTS with its segment, step-size search and one-step entry, the warm-up
  and every other `QuorumMethod`, and the minibatch SVI. A second producer in
  such a method is never chosen, and a stale field is computed after the copy,
  from the copied sources. The results are the same and the work may not be.
- **The shipped methods lose nothing by it.** Only the phase point of Riemannian
  HMC has a second producer, and it goes through `_sampler_transition`. NUTS, and
  the warm-ups with it, copy records, but only between the phase point and plain
  values: the two ends, the candidate and the proposal have no equations
  (`generated/samplers/methods/nuts.txt`). A copy into a plain value asks for the
  field itself (`_schedule!` of `CopyFields`), and a plain source is left alone by
  `_before_copies`, so the added read changes nothing. A piece added to NUTS that
  copies a whole phase point, as HMC's `z0 = copy(z)` does, would be the first
  that could gain.
- **One check goes with them:**
  `_sampler_transition` also checks the types of returned values
  (`_check_returned_types`), which those methods do not get either.

## 3. `resolve_method`: the schedule

`_resolve_program` (`src/resolve_method.jl`) runs these in a loop:

| | Step | Function | Why here |
| :-- | :-- | :-- | :-- |
| a | Place every read behind a valid producer. First without copies, then with copies alone, then with cache flags at run time (`cache_mode = :auto`) | `_resolve_invocation` | A later way is tried only where the one before leaves a read without a valid producer. Flags come last: they are tested at run time. |
| b | Add a placeholder for each value that a branch or loop carries before it exists | `_stored`, `_reserve_layouts` | Needs the finished schedule: only that says what is carried. |
| c | Read a value inside the branch that sets it, where a placeholder would keep the example's size | `_nest_reads` | Needs (b), which finds such placeholders. It schedules anew. Left out where flags are used. |
| d | Drop what nothing reads | `_resolve_liveness` | After the last step that adds instructions. |
| e | Look for a computation repeated on purpose that no path needs, and schedule anew without it | `_unneeded_repeats` | Needs the finished program: it follows the Booleans of all paths. |

The type checks of `_sampler_transition` come after this, because they ask about
the instructions that are really run.

**A guard (`only_saves_work`) is still a branch in the program.** Each target
chooses how to handle a guard that only saves work.

| Target | Guard | Where |
| :-- | :-- | :-- |
| Interpreters, native Julia | tested | |
| JAX of a scheduled program | unfolded | `_run_guarded` in `_resolved_jax_body` |
| `resolved_procedure`, including `prepare_device` and cuts | unfolded | `_run_guarded` in `_resolved_procedure` |
| `resolved_kernel` for native code, C, C++ and WebAssembly | tested | `_procedure_step!` keeps the branch and its condition |
| JAX from `resolved_kernel` | first arm for a dynamic condition | the printer reads `mark=:only_saves_work` |

Every target keeps a test around an opaque model call or an update that
would force such a call. Classify guards from the inside out. The scheduler
can copy a later model call into both arms of an inner guard. After unfolding
that guard, only the copy in the first arm counts for the outer test.

## 4. Native Julia

`_prepare_julia` (`src/julia.jl`):

1. **Number types** (`_check_number_types`).
2. **Cache flags become quantities** (`_resolved_storage_graph`), so that the rest
   treats a flag as any other value.
3. **Needless copies go** (`_without_needless_copies`, `src/forward_copies.jl`), with
   liveness after each round. Before (4): a copy into a declared input that
   nothing reads any more must not count as a write to it.
4. **Declared data is not written** (`_refuse_assigned_data`). The same reading
   gives the inputs that are only read, whose arrays may be lent.
5. **The body is written** (`_julia_code!`).
6. **Questions about lent arrays go where the answer is known**
   (`_julia_lent_only!`, `src/julia_lent.jl`). It reads the finished code, so it
   cannot come earlier.
7. **Entry checks**, with the `conditions` of the build.
8. **Names share storage** (`_bank_spans`, `_julia_bank_storage`,
   `src/julia_banks.jl`). After the body, because writing it decides which slots
   a name needs.
9. **`gradient =` must name a call.** After the body, when all calls were seen.

## 5. JAX

**A scheduled program:** `_resolved_jax_body` (`src/resolved_jax.jl`).

1. Unfold the guards (`_run_guarded`). First, because every later question
   (what is written, what is static) is about the statements that will run.
2. Declared data, number types, and cache flags as quantities.
3. Which integers are static, which values are fixed for a run, and which names
   are the data itself (`_jax_static_integers`, `_jax_run_fixed`,
   `_jax_data_aliases`). All three need the list of writes, `_jax_program_writes`.
4. Checks at the entry, then the body. ReactiveKernels prints each kernel.
5. `prepare_data` (`_jax_prepare_data!`), which the body's reads decide.

**A quorum method with `carried`** (`src/resolved_quorum.jl`) schedules a round,
a summary and, when present, a step between rounds. It prints each as above.
**An unscheduled method** (`_jax_module`, `src/jax.jl`) skips sections 2 and 3.
It keeps a validity flag for each quantity at run time.

Both quorum modules use `_emit_quorum_batch` and `_emit_quorum_driver` in
`src/jax.jl`. Each chain runs a round with the same values of the quantities
declared common. The unscheduled module refreshes the flag for the step between
rounds. If any chain requests the step, the batch maps it and selects the
requested results. Synchronization needs every chain ready. Admission sees
the synchronized summaries.

The warm-up counts evaluations in a round. A chain can begin its next tree
while another still follows its first one (`src/warmuphmc.jl`, `evaluation!`).
The fit driver in `python/rkm_lanes.py` maps the single-chain round itself,
then collects the lanes that need transport. Both drivers wait at round
boundaries. Mapping a complete NUTS transition on its own has no such
evaluation budget.

## 6. ReactiveKernels' structured form

`_resolved_procedure` (`src/resolved_procedure.jl`):

1. Choose the outputs.
2. For `resolved_procedure`, unfold eligible guards. For `resolved_kernel`,
   keep both arms and the predicate equations. Then make cache flags quantities.
3. Number types, with the flags' own examples joined in.
4. Names (`_procedure_names`), then joint results that are read only through
   their fields become those fields (`_split_joints!`), which needs the names.
5. One step for each instruction (`_procedure_steps`). The closed kernel
   marks eligible branches using the same inside-out test as `_run_guarded`.
   The steps begin with a check for each size that decided a branch
   (`_procedure_conditions`).
6. Types of all names (`_procedure_types!`), which needs the finished steps.

The form is by value and says nothing about storage. What follows belongs to
ReactiveKernels, and its order is fixed:

| | Step | Why here |
| :-- | :-- | :-- |
| a | `cut_at` | First. It refuses a call inside a loop whose passes are `independent`, and (b) and (c) make such loops. |
| b | `run_together` | After the cut, for that reason. |
| c | `batched` | After the cut, for that reason. A call that it makes `at_once` for all items stands outside such a loop. |
| d | `update_in_place` | Last. A cut or a batch changes which names share an array, so all three above refuse a form that already says so. |
| e | A printer, `KernelSpec`, or the device | |

ReactiveKernels tests every order against its targets
(`packages/ReactiveKernels/test/procedure_table.txt`).

**One kernel** (`resolved_kernel`, `src/resolved_kernel.jl`): refuses a black box that
nothing answers, then (d), then `KernelSpec`. `cpp_source`, `cpp_header` and the
WebAssembly entries print that kernel.

**A device** (`prepare_device`, `src/prepare_device.jl`):

1. Check the names in `shared` and `keep`.
2. Split `bindings` into kernels that are inlined and functions that are called
   (`_device_answers`). Before the conversion, which takes the kernels.
3. Lower the method with `resolved_procedure`. When the caller supplies a
   target name alone, such as `gradient=:eval`, cut the procedure at that call.
   Choose a phase name distinct from both inputs and assigned temporaries.
4. Apply `update_in_place` to the resulting procedure. Cutting it first lets
   the storage pass see which values must survive until the next launch.
5. Prepare the device method. For an ordinary method, `_device_storage` can
   measure one chain. For a cut, ReactiveKernels sizes it with the native
   target on one chain. Keep each returned gradient alive even if the target
   reuses the same array on its next call.

The cut method takes its state as separate inputs and results. The host
supplies the waiting chains' answers between launches. See the NUTS segment
in `test/device/nuts_advance.jl`.

## Where a new transform goes

- **It changes what a method computes or reads, for every target:** section 2, before
  `resolve_method`. Then decide about the methods that call `resolve_method`
  themselves.
- **It moves or removes instructions, for every target:** section 3, before
  `_resolve_liveness`.
- **Only some targets want it:** a function from `ResolvedMethod` to
  `ResolvedMethod`, called first by those targets, as `_run_guarded` is.
- **It is about calls, chains or arrays and not about samplers:**
  ReactiveKernels' form, so that every printer gets it.
