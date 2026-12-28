# Portable method emission: compiler prototype

The whole fixed-metric NUTS transition lowers to one ReactiveKernels (RK)
recipe, runs natively, and emits to portable C++17 and, through RK's
maintainer driver, to plain C11. RK 0.1.523 added the seven portable
translations NUTS needed (snag `portable-c-scala-40b8158e`), and RK 0.1.533
fixed the last two translator defects (snag `portable-c-if-ar-4082ee78`: a
local assigned in both arms of an `if`, and an owned workspace receiving a
borrowed vector). Evidence is compile, ABI and deterministic synthetic parity
only: no sampler, chain or fit was run on emitted code.

## Lowering and consumer interface

`resolved_kernel(program, prototypes; bindings, outputs, output_names)` rebuilds the resolved
control schedule as one structured RK recipe. Calls reuse the original
`PureKernel` graph and its HAVE/WANT cut, so the readable sampler equations are
not written again for the C target.

- ReactiveKernels writes C++ in a package of its own. From 0.1.99 a process
  that asks for C++ loads it first, with `using ReactiveKernelsCpp`. Without it
  each function below stops before any work and names that package.
- Entry ports are named after their quantities. Several selected outputs
  return as one named tuple. RK 0.1.522's record ABI therefore exposes
  `int name(const name_inputs*, name_outputs*)` with fields `rk_<input>` and
  `rk_result.rk_<state>`, one per `output_names` entry (default: the
  outputs). A `SamplerTransition` passes its public output names, so a free
  update's exported locals are `rk_<output>` too, never internal slots.
  `cpp_header(program, prototypes; ...)` returns the C
  declarations. Compile C callers against that header; do not flatten state.
- Indexed storage lowers to explicit checks: a vector entry, or a matrix
  row/column (NUTS checkpoint banks, a segment's trace). An index outside the
  axis is `ArgumentError`, status 1. A replacement of the wrong length is
  `DimensionMismatch`, also status 1. An array whose writes replace it with its
  own updated value is written in place, however else the program reads it: an
  input is copied once at entry, and a computed array once where it is
  assigned. A call's output that may share the array's storage, such as a view
  of it or a record holding it, is copied once at that call, and only when it
  is read after a later write. Each write copies the array only when a
  publication assigns the array, or publishes it under another name that is
  read after a later write.
- Runtime-cache flags become `false` entry values. Placeholders are zero-valued
  and are always written before they are read.
- `MappedKernel` still refuses emission.
- Opaque operations require explicit `PureKernel` bindings by binding name.
  Construction never invokes native or JAX callbacks.

`nuts_cpp_source(method; prototypes...)` and `nuts_cpp_header` emit one
transition. The entry takes `key`, `position`, `logdensity`, `gradient`,
`step_size`, `inverse_mass`, `control`, `max_depth` and `divergence_threshold`.
It builds every workspace (checkpoint banks, tapes) inside the call, as
`jax_nuts_source`'s `pack_inputs` does, and checks shapes first. The method must
be closed over RK graphs: a `PureKernel` target and
`nuts_randomness(:injected_graph)`. The latter reads the supplied
`(momentum, directions, leaf uniforms, doubling uniforms)` tuple exactly like
`:injected`, but as `PureKernel`s rather than native functions.

`nuts_segment_cpp_source(method; prototypes...)` and `nuts_segment_cpp_header`
emit `int nuts_segment(const nuts_segment_inputs*, nuts_segment_outputs*)`
for a `nuts_segment_method`: `n_transitions` transitions of the diagonal-metric
transition in one call, with the step size adapted between transitions by a
replaceable `PureKernel` rule. The first rule is `dual_averaging_rule()`, the
dual averaging of `warmuphmc_method`, whose state `dual_averaging_state(step;
...)` builds. It counts no transitions: it adapts while the state's
`adapting` flag holds, and the caller ends adaptation on its own evidence by
copying `adaptation.averaged_step_size` into the step size and clearing the
flag. The entry takes the state (`position`, `logdensity`,
`gradient`, `step_size`, `adaptation`), `inverse_mass`, `control`,
`n_transitions`, `max_depth`, `divergence_threshold` and `variates`: four
tapes with one column per transition, standard normals (`d` rows), doubling
directions (at least `max_depth` rows), leaf uniforms (at least
2^`max_depth` − 1 rows) and doubling uniforms (at least `max_depth` rows).
Transition t's momentum is `normals[:, t] ./ sqrt.(inverse_mass)`. It returns
`positions` and their `gradients` (each `d` × n), `logdensities`, `acceptance_rates`, `depths`,
`gradient_counts`, `divergences` and the state to continue from. Called
again from that state with the tapes' next columns, it continues the run
exactly.

`nuts_step_size_search_cpp_source(method; prototypes...)` and
`nuts_step_size_search_cpp_header` emit
`int nuts_step_size_search(const nuts_step_size_search_inputs*, nuts_step_size_search_outputs*)`
for a `nuts_step_size_search_method`: `warmuphmc_method`'s initial step-size
search, which is DynamicHMC's `InitialStepsizeSearch` with
`local_log_acceptance_ratio`. From `position` (with its `logdensity` and
`gradient`) and a momentum of standard `normals` scaled by `inverse_mass`,
it takes one leapfrog step per trial step size, doubling or halving from
`initial_step_size` until the log acceptance ratio crosses `log_threshold`,
at most `max_iterations` trials after the first (DynamicHMC: 0.1, log 0.8,
400). It returns `step_size`, the rule's starting state `adaptation` (from
`settings`, `dual_averaging_settings(...)`), `crossed` and
`search_iterations`; a segment starts from them.

`nuts_variates_cpp_source()` and `nuts_variates_cpp_header()` emit
`int nuts_variates(const nuts_variates_inputs*, nuts_variates_outputs*)`, the
generator of the segment's tapes: from an `Int64` `seed`, `first_transition`,
`n_transitions`, `dimension` and `max_depth` it fills the four tapes of the
segment's `variates` in their layout, one column per transition. It uses
ReactiveKernels' counter-based Threefry2x32-20 draws (RK 0.1.542 and later): tape k of
transition t reads the key `random_fold(random_fold(seed, k), t)` at counters
0, 1, …, so a transition's columns depend only on the seed and its number and
a run is the same whatever calls it is split into. Transition 0's normals
are the search's momentum; sampling transitions count from 1. Use one seed
per chain. A negative count or first transition, a dimension below 1 or a
depth limit outside 0 to 62 is status 1; a buffer too small is status 6.
Uniforms and directions agree with native Julia bit for bit in every build.
Normals agree to rounding (1e-14 relative): C and C++ compilers fuse
multiply-adds on FMA targets (arm64, x86-64 with `-march=native`) unless
built with `-ffp-contract=off`, and AS 241's tails call `log` and `sqrt`.

The producer path is emitted portable C++17, then LLVM, then the RK-owned
`benchmark/cpp_export/export.py`/LLVM-CBE driver. The final package contains
compiled C and its license/provenance records. Installed binary use loads no
Julia, Python, Stan or compiler.

## Evidence for 0.1.46 at RK 0.1.553 (`cb85d7d9589e02db48f67fb18518a0e30660def1`)

The checks of the browser module and its driver ran with Julia 1.10.12 on
the Linux x86_64 build host, on commit `6215a4b`'s tree, in one session whose environment
develops this checkout, RK `cb85d7d9` (0.1.553) and BayesianRegressionModels
`686dfa72` (0.2.504). The session ran:

- `segment_cbe.jl`, which includes `test/nuts_segment.jl`;
- `segment_wasm.jl`;
- `nuts_cbe.jl`, which includes `test/nuts_cpp.jl`;
- `test/reader.jl`.

The run started on `55da152` with `segment_wasm.jl` as a working change.
That change's first version stopped at its first build (`tool` not
imported). The fixed file, committed as `6215a4b`, ran in the same session;
the other scripts do not include it. The toolchain:

- static Enzyme: clang++ and opt from LLVM 21.1.8, with a clean build of
  libEnzyme `cb5597b1` (`RKM_ENZYME_PLUGIN`), a descendant of `bd648461`,
  which wasm32 needs;
- wasm32: wasi-sdk 34;
- Node 26.14.0.

| Check | Result |
| --- | --- |
| `segment_cbe.jl` | 2,986/2,986 in 24 testsets. Both rules and the AD target's DynamicHMC segment print the C++ build's 661 lines byte for byte. The search prints its 128 lines and the generator its 31. Every `kernel.h` equals the emitted header |
| `segment_wasm.jl` | 19/19. **Driver:** `runResumable` over the synthetic resumable entry makes 3 calls in Node, and each call's outputs equal native Julia's. Stopping between calls and resuming from the returned outputs ends as the whole run does. The module (65,060 bytes) imports nothing and exports the two entries, `memory`, `rk_wasm_alloc` and `rk_wasm_free`. **Entries:** each wasm32 module prints its native C++ build's lines. The DynamicHMC segment (661 lines) is 425,840 bytes; BlackJAX's (661) is 421,263; the AD target's DynamicHMC segment (661) is 439,418, the first wasm32 build whose target gradient static Enzyme takes. The step-size search (128 lines) is 203,419 bytes and the variate generator (31) is 189,829 |
| `nuts_cbe.jl` | 1,904/1,904 in 19 testsets. Every Gaussian and AD variant's C program prints its C++ build's lines byte for byte |
| `test/reader.jl` | 10/10, its Python half included (`RK_JAX_PYTHON` set; Treebars' `python` directory found by the test itself) |

The counts above are historical results; the full session logs and build bundles
are not distributed in this repository.

## Evidence at RK 0.1.553 (`cb85d7d9589e02db48f67fb18518a0e30660def1`)

The checks ran with Julia 1.10.12 on the Linux x86_64 build host, at commit `cecffef`, in one
fresh process whose environment develops this checkout and RK `cb85d7d9`
(0.1.553): every file of `test/runtests.jl` once, `test/nuts_cpp.jl` and
`test/nuts_segment.jl` through the two plain-C scripts that include them.
13,398 of 13,399 tests pass. The one failure is `test/reader.jl`'s Python
half: `reader.py` imports `treebars`, which Python finds only when
Treebars.jl's `python` directory is on `PYTHONPATH` (`No module named
'treebars'`); with that directory on `PYTHONPATH`, `reader.jl` passes 10/10
at the same commit. The Gaussian checks give the results of the RK 0.1.543
run (its table below), with one more check per compiled transition variant
(253 each): that only the AD target's source calls Enzyme.

The AD target (`test/ad_target.jl`, a product of Student-t densities whose
gradient `ad_value_and_gradient_kernel` takes) is compiled through static
Enzyme: clang++ and opt from LLVM 21.1.8 with the libEnzyme `a17a6bea`
plugin that ReactiveKernels 0.1.553's acceptance used (`RKM_ENZYME_PLUGIN`).

| Check | Result |
| --- | --- |
| `test/nuts_cpp.jl`, AD target, native | 59/59 for each of DynamicHMC diagonal and BlackJAX dense: the 57 checks of a Gaussian variant plus the model's two failures through the portable entry (an index out of range, `BoundsError`; the log of a negative number, `DomainError`). The value and gradient equal the closed form within 1e-14 and 1e-13 relative (6/6) |
| `test/nuts_cpp.jl`, AD target, compiled | 255/255 per variant. Every case returns status 0, counts and flags equal native exactly, floats agree within 1e-12 relative. The model's index out of range returns status 3 and the log of a negative number status 4, with the output record and every buffer unchanged |
| `test/nuts_segment.jl`, AD target | 577/577 per rule: the portable entry run natively equals the resolved segment bitwise; compiled, every case as one call and as two calls continued in C returns status 0, floats agree within 1e-12 relative, and the split run equals the whole byte for byte |
| `nuts_cbe.jl` | Each Gaussian variant's C program prints the C++ build's 251 lines byte for byte, each AD variant's its 253. Every `kernel.h` equals `nuts_cpp_header`. The AD target's `kernel.c` builds with a C compiler alone and needs only `calloc exp free log log1p malloc memset realloc __stack_chk_fail trunc`: no Enzyme and no C++ runtime |
| `segment_cbe.jl` | Both rules and the AD target's DynamicHMC segment print the C++ build's 661 lines byte for byte; the search its 128 and the generator its 31. Every `kernel.h` equals the emitted header. The AD segment's `kernel.c` needs only `calloc exp free log log1p malloc memset pow realloc sqrt __stack_chk_fail trunc` |

The counts above are historical results; the full session logs and build bundles
are not distributed in this repository.

## Evidence at RK 0.1.543 (`69747e4e799c9de2ba9f6c40134819e81a76cee6`)

The tests ran with Julia 1.10.12 on the second Linux x86_64 host, at commit `b1c6ffb`, in one
fresh process whose environment develops this checkout and RK main
`69747e4e` (0.1.543), with no override. The full `test/runtests.jl` passes:
102 testsets, 11,574 tests. The plain-C scripts need the LLVM 22 that
llvm-cbe was built against, which was installed on the build host, so they ran there, at
commit `747e962` (the same code). The memory probe gave the same bytes on
both hosts.

| Check | Result |
| --- | --- |
| `test/resolved_kernel.jl` | 103/103 (56 + 34 + 2 + 11; the last 11: compiled C11 record/storage caller, status 1 and 6, outputs unchanged on failure) |
| `test/nuts_cpp.jl`, native | 57/57 for each of DynamicHMC/BlackJAX × diagonal/dense: 12 synthetic cases (d = 1, 3, 5; depth limits 0, 1, 4, 7) where the lowered recipe and the portable entry equal `run_resolved` bitwise and graph randomness equals `:injected`, plus the 9 entry shape errors |
| `test/nuts_cpp.jl`, compiled | 252/252 per variant. Every call returns status 0. Statuses, counts, flags and lengths equal native exactly; floats agree within 1e-12 relative, at d = 1 too (native `dot` and `m * v` call BLAS where RK sums in index order, and the C library's `exp` rounds differently from Julia's in the last bit for about 1% of arguments). The 9 shape errors return status 1 and the 2 short output buffers status 6, with the output record and every buffer unchanged |
| `test/nuts_segment.jl`, native | 71/71 for each of DynamicHMC/BlackJAX (diagonal metric): 12 cases (d = 1, 3, 5; depth limits 0, 1, 4, 7; n = 0, 1, 2, 5, 8, the runs of 2 and 8 with adaptation already ended) where the segment, its trace's positions and gradients included, equals the single transition run once per column followed by dual averaging written in Julia, bitwise; a run split into two calls equals the whole; and the portable entry run natively equals both. Plus the entry's shape errors |
| `test/nuts_segment.jl`, compiled | 578/578 per rule. A C11 host calls the emitted C++ once per case, then as two calls, the second continuing in C from the first's returned state and the tapes' later columns. Statuses, counts and flags equal native exactly; floats agree within 1e-12 relative; the split run equals the whole byte for byte. Shape errors return status 1, short buffers status 6, with every output unchanged |
| `test/nuts_segment.jl`, search | Native 34/34: 8 cases (d = 1, 3, 5; doubling from 1e-4 and 0.1, halving from 20; two searches stopped before crossing) where the resolved search and its portable entry run natively equal DynamicHMC's search written out in Julia bitwise, plus 8 entry errors. Compiled 129/129: every case status 0 with outputs equal to native within 1e-12 relative, every error status 1 with the output record unchanged |
| `test/nuts_segment.jl`, variates | Native 20/20: 5 cases (seeds 20261206, −7, 11 and `typemax(Int64)`; first transitions 0 to 5; 0 to 4 transitions; d = 1 to 4; depth limits 0 to 5) equal the four tapes drawn with RK's `random_fold`, `random_normal`, `random_bool` and `random_uniform`, bitwise; a run split at a later transition equals the whole's columns; other seeds, transitions and tapes give other draws; the segment runs on them; and 5 argument errors. Compiled 31/31: every case status 0, directions and uniforms bitwise, normals within 1e-12 relative; each argument error status 1 and a short buffer status 6, outputs unchanged |
| `segment_cbe.jl` | For both rules, `kernel.h` is byte-identical to `nuts_segment_cpp_header`. `kernel.c` builds with a C compiler alone and needs only `calloc exp free log1p malloc memset pow sqrt __stack_chk_fail`. The C program prints the C++ build's 661 lines byte for byte. The search's `kernel.c` needs only `calloc free log malloc sqrt __stack_chk_fail` and prints the C++ build's 128 lines byte for byte; the generator's needs only `calloc free log malloc __stack_chk_fail` and prints the C++ build's 31 lines byte for byte |
| `nuts_cbe.jl` | For all four variants, `export.py` (LLVM 21, Enzyme plugin `8778f07b`, llvm-cbe `0ed9e679`) gives a `kernel.h` byte-identical to `nuts_cpp_header`. A C compiler alone (`-std=c11`) builds `kernel.c`, which needs only `calloc exp free log1p malloc __stack_chk_fail`. The C program prints the C++ build's 251 lines byte for byte |

The counts above are historical results. The full run logs and superseded build
bundles are not distributed in this repository.

**Memory.** A `malloc`/`free` wrapper (`-Wl,--wrap=malloc -Wl,--wrap=free`;
the transition probes' C++ builds import no other allocator) measures one
call's peak live heap. llvm-cbe's `kernel.c` also calls `calloc` (LLVM folds
a `malloc` and `memset` into it), so the segment probe below wraps it too. Before RK 0.1.536 the portable runtime released an entry's arrays only
at return, so a call held about 40 position-length vectors per visited leaf
(RK snag `portable-c-loop-240ca0ed`). RK 0.1.536 frees each loop iteration's
dead arrays. The probe below sets a step size of 1e-3 on a standard Gaussian,
so the tree never turns and reaches `max_depth` with 2^`max_depth` − 1 new
states. Peak bytes of the DynamicHMC diagonal transition:

| d | RK | depth 1 | 4 | 7 | 10 |
| --- | --- | ---: | ---: | ---: | ---: |
| 5 | 0.1.535 | 3,416 | 25,360 | 237,536 | 2,255,320 |
| 5 | 0.1.536 | 3,080 | 5,808 | 7,248 | 8,688 |
| 100 | 0.1.535 | 49,776 | 400,800 | 3,961,536 | 38,866,800 |
| 100 | 0.1.536 | 44,880 | 92,448 | 121,248 | 150,048 |
| 5 | 0.1.536, in place | 3,080 | 5,144 | 5,864 | 6,584 |
| 100 | 0.1.536, in place | 44,880 | 78,864 | 93,264 | 107,664 |

From depth 4 on, each extra level adds exactly 12 position-length vectors
under DynamicHMC and 8 under BlackJAX, diagonal and dense alike, so peak
memory is linear in depth, not in leaves. Writing the checkpoint banks in
place (the rows "in place", DynamicHMC diagonal) halves that to 6 vectors per
level and removes 15% of the allocations; outputs are byte-identical. Every call returns status 0 and
leaves no live allocation. On the twelve deterministic cases (DynamicHMC
diagonal) the peak at depth 3 falls by more than half (d = 5: 16,344 to
7,248 bytes), with identical outputs. Allocation counts are unchanged, 34
(BlackJAX diagonal) to 40 per leaf: reusing freed storage is RK's parked
follow-up. Probe sources and
outputs are in `rk536-loopfree-20261205/depth/` (sweep) and `probe/` (twelve
cases); the RK 0.1.535 probe is `rk535-alloc-probe-20261205/`, the in-place
sweep `segment-20261205/depth-transition/`.

A segment's peak does not grow with n beyond one copy of its outputs. With
d = 100, depth limit 6 and a step size of 1e-3 (every tree full, 63
gradients per transition), one call's peak at RK 0.1.543, with `calloc`
wrapped as well and the caller's output buffers static, is:

| rule | n = 1 | 10 | 100 | 400 |
| --- | ---: | ---: | ---: | ---: |
| DynamicHMC | 76,577 | 95,354 | 242,324 | 732,224 |
| BlackJAX | 66,865 | 84,826 | 231,796 | 721,696 |

From n = 100 on, each transition adds exactly 1,633 bytes under both rules:
one copy of its output (the position and gradient columns, four 8-byte
entries, the divergence flag). The entry fills its own trace and copies it
into the caller's buffers once at return. At RK 0.1.536, before `gradients`
joined the trace, each transition cost 2,499 bytes, three copies of its 833
bytes of output. RK 0.1.543 removed the other two: the copy the program
wrote in place, and the record ABI's staging of the result. The tree
workspace stays fixed. Every call returns status 0 and leaves no live
allocation. The figures above are historical measurements; the full allocation-probe
bundle is not distributed in this repository.

## Initialization and warm-up dependency plan

The 3 December user decisions `0on8v0h` and `09evgbt` distinguish two tasks.
Standalone CPU pre-init may advance alongside its RKM version. Nested GPU
initialization remains experimental until its exact and approximate methods
have adequate convergence and cost. Nothing here authorizes freezing the
nested experiment as a production initializer.

1. The initialization and warm-up are PreWarmupHMC's
   (BatchedNUTS:initialization:package), consumed here, never ported. Its
   first stage is L-BFGS to the MALA level, adopted for EpiNow2 on
   BatchedNUTS:initialization's decision `17oesxb`, with the two entries
   `first_start` and `first_step`. Its warm-up entries are
   `online_*`, with the grouped `online_group` and `online_coordinate`. Since
   PreWarmupHMC 0.1.42 a group takes and returns its own chains only, and the
   `online_absorb` of 0.1.9 to 0.1.41 is gone.
2. This directory emits those entries unchanged, in two forms. Browser
   modules use wasm32 with `wasm_sources` and `runResumable`. An R package
   uses plain C with `resumable_c` (the next section). Data, chain count and
   settings are run-time inputs; `bulk` and `levels` became inputs in
   PreWarmupHMC 0.1.10. Use only deterministic emission and ABI checks in
   this lane.
3. Keep the existing authored `warmuphmc_method` and its warm-up state machine
   available as compiler inputs. They are not the initialization and warm-up
   emitted here: that is PreWarmupHMC's (item 1).
4. The transition and the segment read supplied variates
   (`nuts_randomness(:injected_graph)`); `nuts_variates` draws those tapes
   from a seed with ReactiveKernels' counter-based Threefry2x32-20 (the
   counter-based random interface). No RNG runs during emission, and
   no RNG or NUTS exists here apart from RK's draws. State/checkpoint
   acceptance remains open.
5. The evidence reported here covers deterministic synthetic emission and ABI
   checks. It does not establish completed-chain or fitted-model acceptance of
   the R adapter. Model-specific generated bundles take the publication scope
   of the model and data they embed and are not included with this package.

## Resumable plain-C driver (`resumable_c.jl`)

`resumable_c(entries; prefix, barrier)` writes a driver in plain C for
several record-ABI entries emitted together. It works from the entries' C
headers alone. It is the C counterpart of `runResumable`, for a host such as
an R package's `.Call` that drives a run one call at a time. It returns
ReactiveKernels' status codes and never aborts. It keeps no global state. A
failed call leaves the caller's record as it was, so the caller can resume or
stop. It holds no sampler arithmetic: every number comes from the entries.
The comment at the top of the file is the contract: the record, memory,
failure and the functions.

PreWarmupHMC's entries use it twice:

- `rkr_first` over `first_start` and `first_step`.
  `rkr_first_run(d, rkr_first_first_step, stop, each, ctx, &calls)` steps the
  first stage until `finished`, and `stop` can end it between calls.
- `rkr_online` over `online_inputs`, `online_start`, `online_group` and
  `online_coordinate` (PreWarmupHMC 0.1.42 or later), with
  `barrier = (; group = :online_group, coordinate = :online_coordinate, E.groups.per_chain...)`
  for `E = online_entries(...; groups = true)`.
  `rkr_online_barrier(d, masks, groups, chains)` runs one barrier of a grouped
  warm-up, all or nothing. The driver cuts each group's chains out of the
  arrays `per_chain` names and writes the returned blocks back to their
  places.

`resumable_c_check.jl` checks the driver's own logic on hand-written entries:
a C compiler, no package, about ten seconds. Five groupings of 8 chains equal
the one-call step at every barrier, and each refusal leaves the record as it
was, under the address and undefined-behaviour sanitizers.

### Evidence: a toy model on PreWarmupHMC 0.1.42, 17 December 2026

This is the evidence for the driver as it now stands. The model is a
7-coordinate `@rkppl` toy emitted from PreWarmupHMC 0.1.42 (`dfb5e1ac1`),
ReactiveKernels 0.1.681 and ReactiveKernelsPPL 0.1.406. Its entries are the
ones in a browser module built from the same emission.

**Build:**

- `export.py --cbe` turned `online_start`, `online_step`, `online_group` and
  `online_coordinate` into one C file.
- gcc compiled that file and the driver into one shared library. The driver
  was compiled with `-Wall -Wextra -Werror`.

**Runs.** Four whole runs of 8 chains started from the same record and ran
to `finished`:

- one through the driver's `online_step` call: 40 calls and 893 kept draws;
- three through its barrier, the chains in 1, 2 and 8 groups, after one
  `online_coordinate` call.

**Results:**

- Each barrier run makes 40 calls, the same as the step run.
- Its kept draws and its end state are the step run's, bit for bit.
- After every call but one, the record agrees with the step run's on every
  state field and report, bit for bit.
- The exception is the call that ends learning. There the step returns once
  in phase 2, while the coordinator moves on to phase 3 within the same call.
  The next call brings the two back into agreement.
- Native PreWarmupHMC's step and grouped runs differ at that call and nowhere
  else, so the check requires exactly that.
- Against native Julia, every kept draw has the same chain, round, step count
  and divergence flag. Coordinates differ by at most 8.2e-8.
- Each run takes about 1 s on the Linux x86_64 build host.

The full run log and the emitted model-specific C are not distributed in this
repository.

### Evidence: EpiNow2's R-port model, 10 December 2026

This evidence is of the driver for PreWarmupHMC 0.1.9 (RKM `34f8c84`), whose
barrier folded a group's outputs in with `online_absorb`. The bundle of that
day had a third first-stage entry, `first_points`, which is measured below.
Neither PreWarmupHMC nor this repository defines an entry of that name, then
or now: the first stage's entries are `first_start` and `first_step`.

These are deterministic emission and ABI checks only. No chain ran to its end
and no fit ran. The full run log and emitted model-specific C bundle are not
distributed in this repository.

**Inputs:**

- **Model:** EpiNow2 `d20b8d5a` (`inst/dev/rk/generated/primary.jl` last
  changed in `ae12be83`), program `epinow2` bound to the reference group
  `od_halfnormal_matern32`. It has d = 12, and its cell `eta` is declared
  `coupled = true`. The model's `data` record (98 fields, 23 of them derived)
  is an entry input.
- **Packages:** PreWarmupHMC 0.1.9 (`e74be64`), RKM 0.1.55 with this branch,
  RK 0.1.619 (`a3c38e586`) and RKPPL 0.1.395.
- **Toolchain:** static Enzyme plugin `528cc75e`, clang and opt 21.1.8,
  llvm-cbe `c99405ea`, and R 4.5.2's `R CMD SHLIB` with gcc 15.2.0.
- **Host:** Linux x86_64.

**Build.** The eight entries were emitted from case A8's preparation into one
C++ translation unit with `cpp_source(...; runtime = :portable)`. `export.py`
turned that into C. `resumable_c` wrote the two drivers, `vendor.py` vendored
them, and `R CMD SHLIB` built the library.

- The library needs only `libc.so.6`. It defines no C++ symbol, and its
  undefined symbols are libc's allocator and libm's functions.
- gcc printed one note, an ABI note about 128-byte alignment in an llvm-cbe
  helper. There were no warnings.
- Windows has not been built or run. RK snag `vendored-c-llp64-151db65a`
  (fixed 9 December, decision `07xglgv`) made llvm-cbe select native 128-bit
  types with `__SIZEOF_INT128__`, and this C has that header. Two checks
  back it:
  - `clang --target=x86_64-w64-windows-gnu -fsyntax-only
    -Werror=implicit-function-declaration` (MinGW, LLP64) passes for
    `rk_sampler_kernel.c` and both drivers.
  - The same check fails with 20 errors when the header's old selection,
    `defined(__GNUC__) && defined(__LP64__)`, is put back.

| File | Bytes | Lines |
| --- | --- | --- |
| C++ of the 8 entries (`rk_sampler.cpp`) | 9,566,797 | 107,456 |
| C (`rk_sampler_kernel.c`) | 57,800,477 | 1,000,920 |
| its header | 161,706 | |
| `rkr_online_driver.c` / `.h` | 200,364 / 129,798 | |
| `rkr_first_driver.c` / `.h` | 69,307 / 44,569 | |
| shared library (`-O2`) | 26,559,568 | |
| the model's own `src/rk_kernel.c`, for comparison | 17,148,931 | 366,708 |

**Size against source.**

- The C++ is in proportion. Lines per entry: `first_start` 11,516,
  `first_step` 21,923, `first_points` 688, `online_inputs` 1,899,
  `online_start` 11,916, `online_group` 21,192, `online_absorb` 2,891 and
  `online_coordinate` 35,428. For comparison, the FlatPPL browser module
  (RK 0.1.591) has `online_start` 12,043 and `online_step` 37,854.
- The C is not in proportion. Enzyme's reverse-mode code is 82% of it
  (47,231,254 B). The model's gradient appears five times, about 9.4 MB each,
  once in every entry that evaluates the model, because entries share a
  translation unit but no code. That is RK snag `cpp-entries-in-o-9d548cce`.

**Times.** These are on the Linux x86_64 build host at load about 36 on 32 CPUs, with one CPU.
The first call of each includes compiling.

- Preparing case A8's native entries took 1,006 s, and its first-stage
  entries 182 s.
- C++ emission per entry: `first_start` 136 s, `first_step` 97 s,
  `first_points` 0.3 s, `online_inputs` 10 s, `online_start` 21 s,
  `online_group` 90 s, `online_absorb` 3 s and `online_coordinate` 186 s.
- Export took 88 s and `R CMD SHLIB` 194 s.

**Per-call parity with native, from native states.** One binary served four
cases. Each case was compared with native entries prepared for it:

- **A:** PreWarmupHMC's defaults for the model (`default_settings`: target
  0.95 for the coupled cell, `max_depth` 10).
- **B:** target 0.9, `max_depth` 8, segment 3, 32 rounds a batch, cap 2000 and
  window 4000.
- Each at 8 chains (two groups of 4) and at 1 chain.

Per case the C was called from native's inputs for:

- `first_start`, then every `first_step` call (64 rounds each) to the first
  stage's end, then `first_points`;
- `online_inputs` and `online_start`;
- every `online_coordinate`, `online_group` and `online_absorb` call of the
  first 40 barriers of a native grouped run.

| | A8 | A1 | B8 | B1 |
| --- | --- | --- | --- | --- |
| statuses, counts, flags, lengths | all match except `online_group` | all match except `online_group` | all match | all match |
| `online_group` calls with another leapfrog count | 20 of 78 | 8 of 39 | 0 of 78 | 0 of 39 |
| bitwise in every call | `first_points`, `online_inputs`, `online_absorb` | same | same | same |
| `online_coordinate` calls bitwise | 34 of 40 | 36 of 40 | 33 of 40 | 37 of 40 |
| worst relative float difference, `online_coordinate` | 5.3e-6 (`PR`) | ≤ 1e-12 | 1.5e-12 | ≤ 1e-12 |
| worst relative float difference, `online_group` with equal counts | | | 2.9e-6 (`NGX`) | 2.5e-7 (`GX`) |
| worst relative float difference, `first_step` | 1.0e-11 (`W`) | 1.1e-5 (`shift`) | 1.0e-11 | 1.1e-5 |

**Why the C differs from native.** The model evaluates nearly, not exactly,
alike. At the 320 points the A8 run visited, the C's log density differs from
native by at most 4.6e-15 relative and its gradient by at most 2.4e-13.
199 of 320 log densities and 855 of 3,840 gradient entries are bitwise equal.
The emitted C calls glibc's `exp`, `log`, `log1p`, `expm1`, `pow`, `erfc`,
`lgamma`, `tgamma` and `tan`, where native calls Julia's own. Libm as the
cause is a reading of the symbols, not isolated further.

These last-bit differences grow along a call:

- **Group counts:** `cdriver/sensitivity.jl` replays native `online_group`
  from the same inputs with every start position `R`, or every start gradient
  `G`, moved by one unit in the last place. Native's own counts change about
  as often as the C build's differ:

  | case | native, `R` +1 ULP | native, `G` +1 ULP | C build | replay (control) |
  | --- | --- | --- | --- | --- |
  | A8 | 17 calls, 29 chains | 12 calls, 16 chains | 17 calls, 27 chains | 0 |
  | A1 | 5, 5 | 2, 2 | 7, 7 | 0 |
  | B8 | 0 | 0 | 0 | 0 |

- **First stage at 1 lane:** one `first_step` call from the same state, with
  more and more rounds. Statuses and counts are equal throughout.

  | rounds | 1 | 2 | 8 | 16 | 32 | 64 |
  | --- | --- | --- | --- | --- | --- | --- |
  | `W` relative difference | 0 (bitwise) | 3e-14 | 5e-14 | 7e-13 | 2e-9 | 3e-6 |

  Moving native's input `W` by 1 ULP changes its 64-round output by only
  2e-14. So this is not sensitivity to the start state. It is the
  per-evaluation difference accumulating over the rounds.

So floats match within 1e-12 only for short calls. Matching them in long
calls would need the same libm on both sides.

**Refusals.** Each refusal below left every output buffer unchanged.

- Status 1 (input shape):
  - `online_coordinate` and `first_step` with 7 seeds for 8 chains or lanes;
  - `online_group` with 9 seeds.
- Status 3: `online_absorb` with a part of d − 1 rows.
- Status 2: `online_start` with d + 1 coordinates.
- Status 6 (output capacity): a short `kept_X` (`online_coordinate`), `NX`
  (`online_group`), `W` (`first_step`) and `WX` (`online_start`).
- Not refused: `online_group` with 7 seeds for 8 chains returns 0 and runs a
  7-chain group, where native refuses. The group kernel takes its chain count
  from `length(seeds)` (PreWarmupHMC snag `online-group-see-9b64ca70`). Every
  read stays in bounds.

**Drivers.** They ran in a child process, against the same entries called
directly, bit for bit.

- `rkr_online`: `online_start`, `online_coordinate`, then 6 barriers at two
  groups, all equal.
  - A grouping that is not a partition returns 1, and the record is
    unchanged.
  - 7 seeds return 3 at the absorb, and the record is unchanged.
  - A barrier after either refusal equals the direct one.
- `rkr_first` at 2 rounds a call: `rkr_first_run` stopped by its `stop`
  callback after 3 calls, then resumed for 2, equals 5 direct `first_step`
  calls. `first_points` equals the direct call.

Before commit `34f8c84` the driver's first call of an entry passed null
buffers of capacity 0. ReactiveKernels reads those as a size query, so the
entry returned 0 having written nothing.

## Evidence: wasm32 on the Eigen default at RK 0.2.92, 18 December 2026

`segment_wasm.jl` ran with Julia 1.10.12 on the Linux x86_64 build host, on
commit `6159400`, in an environment of its own. That environment develops
this checkout, RK `2bc3ce5b` (0.2.92) and `test/Project.toml`'s Enzyme and
SpecialFunctions revisions. The toolchain was clang++, opt and wasm-ld 21,
wasi-sdk 34, Node 26.14.0, libEnzyme `5e01a16f`, and on `RKM_ISYSTEM` an
Eigen_jll 5.0.1 artifact's `include/eigen3` and Boost's headers.
`test/nuts_segment.jl`'s testsets passed, and so did 25/25 under Node:

- **Driver:** the module (65,732 bytes) imports nothing. Its 3 calls equal
  native Julia's, and stopping and resuming work as before.
- **Entries:** each wasm32 module prints its native C++ build's lines:
  - DynamicHMC's segment, 661 lines, 441,776 bytes;
  - BlackJAX's, 661 lines, 437,971 bytes;
  - the AD target's, 661 lines, 444,150 bytes;
  - the low-rank DynamicHMC segment, 648 lines, 429,149 bytes;
  - the step-size search, 128 lines, 206,700 bytes;
  - the variate generator, 31 lines, 191,734 bytes.
- **Eigen:** of these, only the low-rank segment calls Eigen. Its source
  includes `<Eigen/Core>`, and its `kernel.o` needs `operator new`, which
  `operator-new.o` defines. Its objects, linked alone as a library module
  that exports `nuts_segment` (162,232 bytes), import nothing.
- **Control:** the same source with `#undef EIGEN_NO_DEBUG` also needs
  `__assert_fail`, and its module imports `clock_time_get`, `fd_close`,
  `fd_seek` and `fd_write` from `wasi_snapshot_preview1`. `wasm_link`
  refused it.

The run of `7550177` (19/19) built no entry that calls Eigen; `6159400` adds
the low-rank segment and the control.

## Running the checks

1. Resolve an environment that develops this checkout with the RK revision
   in `test/Project.toml`'s `[sources]`.
2. In one fresh process, run `test/resolved_kernel.jl`,
   `benchmark/c_emission/nuts_cbe.jl` (which includes `test/nuts_cpp.jl` and
   `test/nuts_cpp_enzyme.jl`) and `benchmark/c_emission/segment_cbe.jl` (which
   includes `test/nuts_segment.jl` and `test/nuts_segment_enzyme.jl`).
   `test/runtests.jl` includes the five test files; only the two scripts need
   the LLVM/Enzyme/CBE toolchain, whose variables `cbe_bundle.jl` documents.
   llvm-cbe needs the LLVM it was built against:
   the 6 December build used LLVM 22 on its build host.
3. `benchmark/c_emission/segment_wasm.jl` (which includes the same two segment
   test files) builds the wasm32 entries and a browser module
   of a synthetic resumable entry, and runs them in Node; `wasm_bundle.jl` documents its
   toolchain variables (wasi-sdk 34, LLVM 21, an Enzyme plugin at
   `bd648461` or later, Node, and Eigen's headers on `RKM_ISYSTEM`). It needs
   ReactiveKernels 0.2.92 or later, whose `export.py` makes a module that
   calls Eigen, the wasm target's default matrix-vector backend, import
   nothing. The RK revision in `test/Project.toml`'s `[sources]` is later
   than that, so the environment of step 1 has it.

Do not silence the rejection guard or replace failed calls with handwritten
sampler arithmetic.
