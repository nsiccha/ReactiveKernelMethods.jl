# The precompile workload for a first NUTS: what each part costs and saves

`src/precompile.jl` holds a precompile workload that goes through a first NUTS
on a small closed target. These runs sized it. Each built the package image on
strato2, an 8-core AMD EPYC-Milan virtual machine, pinned to one core, with
Julia 1.10.12 and `JULIA_NUM_PRECOMPILE_TASKS=1`, on 23 December 2026. Other
jobs ran on the host throughout: its load average was 6 to 13. Every first use
is a fresh process after the image was built.

| Run | What it built | Load average |
| :-- | :-- | :-- |
| 1 | The image before, and an instrumented workload with every candidate part | 6 to 11 |
| 2 | The image before, with the core parts, and with every part that works | 5 to 13 |
| 3 | The final block with its build rule: a checkout without a preference, then the preference `true` | 5 to 10 |
| 5 | Nothing. It read both images of run 3: the consumer check, the README's install route, and what other packages' methods drop | 7 to 10 |
| 6 | Both images again, from the source with the repair of the calls other packages' methods drop | 10 to 13 |

## The parts

Seconds inside the workload are from run 1. The CPU seconds a part adds to the
build are those seconds times what its set added per workload second in run 2
(2.09 for the core, 2.42 for the two further parts): building the image costs
more than running the workload, because Julia also writes the compiled code
out. A part is in when it saves a user more in two sessions than it costs once.

| Part | In the workload, s | Added to the build, CPU s | Saved at a first use, s | In |
| :-- | --: | --: | --: | :-- |
| NUTS under DynamicHMC's rule: method, program, driver, one transition | 27.8 | 58 | 13.7 (18.3 to 4.6) | yes |
| The same under BlackJAX's rule | 2.3 | 5 | not timed on its own | yes |
| The JAX text of NUTS, diagonal metric | 45.5 | 95 | 67.1 (68.8 to 1.7) | yes |
| The JAX text of NUTS, dense metric | 0.8 | 2 | 0.8 (1.2 to 0.3) | yes |
| An adapting segment: method, program, driver, first segment | 6.3 | 15 | 12.6 (14.6 to 2.0) | yes |
| The warm-up method and its JAX text | 71.9 | 174 | 111.9 (115.9 to 4.0) | yes |
| `nuts_segment_kernel` | fails | | 9.6 to 12.2 remain | no |

- **Where the line is.** The second stopping rule and the dense metric cost
  what they save in two sessions, about 5 and 2 CPU seconds. They are in
  because both are public choices and together they are 2 % of the build.
- **`nuts_segment_kernel` cannot be in a workload.** A kernel made from a
  method evaluates into a module of its own, and Julia refuses that while it
  builds an image (`run1/parts.txt` has the message).
- The saving of the segment and of the warm-up method is counted from the
  image that already holds the core parts.

## The build, the image and loading the package

| Image | Build, CPU s | Build, wall s | Image file | `using ReactiveKernelMethods` |
| :-- | --: | --: | --: | --: |
| Without the NUTS workload (run 3) | 97 | 102 | 66 MB | 1.7 s (1.69 to 1.96) |
| With the core parts (run 2) | 257 | 295 | 140 MB | 2.1 to 2.7 s |
| With every part (run 3) | 428 | 451 | 209 MB | 2.6 s (2.40 to 2.64) |

Loading is the median of five fresh processes for each image, taken in turn.

- **One build of an installed package costs 428 CPU seconds**, 331 more than
  without the workload. A depot pays it once for each version of the package
  and of its dependencies, for every project that uses that version: a package
  named by `url` and `rev` in a project's `[sources]` is installed, so every
  dependant in a shared depot loads the same image.
- **Loading the package** takes 0.8 s longer in every session, also in one
  that never samples. The core parts account for about 0.5 s of that and the
  segment with the warm-up method for the rest (run 2: 2.1 to 2.7 s with the
  core, 8 to 13 other jobs on the host).
- **The core alone is not the better line.** It costs 257 CPU seconds and
  saves the first NUTS and its text, but it leaves a first segment at 14.6 s
  and the warm-up method with its text at 116 s. The two further parts cost
  189 CPU seconds and about 0.3 s of loading (run 2) and save 12.6 s and 112 s.
- **Both images stay in the depot.** Julia names the image file after the
  preferences it was built with: `yf98d_150tF` without the workload and
  `yf98d_dEwOi` with it. After both builds each loaded again without a
  rebuild, in 2.1 s and 2.9 s (`run3/host.txt`).
- **The workload leaves nothing behind in the image.** `_NUTS_VARIATES` is
  empty after it, `_ADVANCE_EXAMPLES` has no entry in either image, and no
  variable of the workload is a global of the module (`run3/host.txt`).

## Where the workload runs

This is the rule up to 0.1.96. From 0.1.97 an installed package builds the
Julia sampler and no JAX text, `true` builds both, and an unpacked copy without
`.git` builds neither ("Precompilation" in the README of the package).

The package's preference `nuts_workload` decides: `true` runs the NUTS block,
`false` leaves it out. Where no environment sets it, an installed package runs
the block and a git checkout does not, so that editing the source does not cost
the long build after every change. `Pkg.develop` of the package counts as a
checkout.

The runs of this directory are older than that preference. They switched the
block with PrecompileTools' `precompile_workload`, which the block read then
(`jobs/`), and which at `false` also switches off the small workload for a
first compiled driver. None of them built with `false`: "without the NUTS
workload" is a checkout with no preference set, which has the small workload.

| Where | `nuts_workload` | `.git` beside `src` | NUTS workload |
| :-- | :-- | :-- | :-- |
| A lane's worktree, a GitHub runner's checkout, `Pkg.develop` | unset | yes | off |
| The root, test and documentation projects of the repository | `false` | either | off |
| A package named by `url` and `rev`, or from a registry | unset | no | on |
| `test/precompile_consumer/runtests.jl` | `true` | yes | on |

- `test/precompile_consumer/runtests.jl` is the one check that builds with
  the workload on. It tests the rule (the preference `true` gives the image
  with the workload, a checkout without a preference the one without), that a
  first NUTS then compiles fewer than 100 functions of this package (18 in run
  5, 1022 with the image of a checkout), and that a downstream image reuses
  the NUTS driver. With both images in the depot it takes 54 s on one core:
  8 s for the rule and 30 s for the downstream image (measured on the source
  of the next commit). Without them it builds the image with the workload
  first, 428 CPU seconds more.
- An installed tree has no `.git` beside `src`: the copy of the package that
  `Pkg.add(url=...)` put into a fresh depot had none
  (`run6/readme_route.log`).
- The landing gate's resolve of the package as a consumer has it runs with
  `JULIA_PKG_PRECOMPILE_AUTO=0` and builds no image.

## A first use, stage by stage

Seconds in a fresh process, from `benchmark/nuts/startup_native.jl` and
`benchmark/nuts/emit_jax.jl`. "Before" for the two JAX texts is the run of the
same morning on the same host (`../speed-0.1.91`). "Checkout" is the image a
git checkout builds, in the same job as the final block.

| Stage | Before (run 2) | Core parts (run 2) | Every part (run 2) | Final block (run 3) | Checkout (run 3) |
| :-- | --: | --: | --: | --: | --: |
| `using ReactiveKernelMethods` | 1.97 | 2.41 | 2.66 | 2.56 | 1.59 |
| NUTS method | 9.75 | 2.28 | 2.02 | 1.48 | 8.12 |
| Its resolved program | 4.20 | 0.12 | 0.12 | 0.09 | 3.88 |
| Its compiled driver | 2.13 | 0.43 | 0.29 | 0.26 | 1.66 |
| First transition | 2.21 | 1.73 | 1.37 | 1.26 | 2.14 |
| Segment method | 12.57 | 5.66 | 1.42 | 1.43 | |
| Its resolved program | 4.46 | 1.78 | 0.24 | 0.25 | |
| Its compiled driver | 4.27 | 4.07 | 0.31 | 0.31 | |
| First segment | 3.26 | 3.08 | 0.03 | 0.03 | |
| `nuts_segment_kernel` | 15.87 | 11.66 | 12.25 | 11.74 | |
| First segment through that kernel | 2.50 | 1.93 | 2.31 | 1.80 | |
| JAX text of NUTS, diagonal | 68.8 | 1.69 | 2.71 | 1.94 | |
| JAX text of NUTS, dense | 1.17 | 0.34 | 0.33 | 0.31 | |
| Warm-up method | 12.3 | 9.32 | 1.99 | 1.46 | |
| JAX text of the warm-up module | 95.7 | 106.56 | 1.98 | 1.52 | |

## Where the 69 seconds of a first JAX text went

`benchmark/nuts/trace_first_use.jl` sums the compiler's own timers by the owner
of each method (run 1, the image before; the timers overlap and slow the run,
so the columns do not add up to the wall time of 72.1 s).

| Compiled code | Inference, s | Code generation, s | Functions |
| :-- | --: | --: | --: |
| This package | 1.2 | 8.0 | 378 |
| ReactiveKernels | 9.5 | 11.4 | 309 |
| ReactiveKernels, for a type of this package | 0.0 | 1.4 | 12 |
| Base and other packages, for a type of ReactiveKernels | 6.4 | 17.7 | 430 |
| Base and other packages, for a type of this package | 1.4 | 5.8 | 401 |
| Base and other packages, for neither | 7.5 | 2.4 | 397 |
| All | 26.0 | 46.7 | 1927 |

Two thirds of the time is ReactiveKernels' printer and Base code compiled for
ReactiveKernels' types, which no type of this package takes part in. This
package's workload does keep that code: with it the same first text compiles
163 functions in 2.6 s. A workload in ReactiveKernels that prints one program
would save that part for every package that prints.

## What loading another package does to a first use

A package that defines a method of a Base function for its own type makes
Julia drop every compiled function that called that function on a value of
unknown type, and every function that calls one of those. JSON 1.14 does so
with `foreach` and `lastindex`. `benchmark/nuts/emit_jax.jl` loaded JSON before
the first text until this work; it now loads it after its last stage.

| With the workload (run 3) | JSON loaded after | JSON loaded first |
| :-- | --: | --: |
| JAX text of NUTS, diagonal | 1.94 s | 14.74 s |
| JAX text of the warm-up module | 1.52 s | 26.40 s |

Loading JSON dropped 1308 compiled functions from the image with the
workload: 1211 of ReactiveKernels, 7 of this package, 90 of Base and other
packages (`run3/on_trace_jax_nuts_json.log`). Four functions made the matched
call themselves: a closure of `_jax_program_writes` in this package, and
`_jax_plan!`, `_jax_dense_constructor` and `_jax_write_target!` in
ReactiveKernels' JAX printer.

## What other packages' methods drop from the image, and the repair

`test/image_invalidation.jl` loads the image alone, reads the compiled callers
of every function, defines 15 methods of the shapes that JSON, SparseArrays,
StaticArrays, LLVM, CategoricalArrays, DataStructures, OrderedCollections and
RuntimeGeneratedFunctions define, each for a type of its own, and follows the
callers from every call such a method matches. "Own" is a call this package
makes itself or reaches through Base and the standard libraries alone.
"Through other packages" is a call of this package into a function that is
dropped by way of another package's function. Each column sums over the 15
methods.

| Image | Functions of this package dropped | Own calls | In functions | Calls through other packages |
| :-- | --: | --: | --: | --: |
| A checkout's, before the repair (run 5) | 571 | 45 | 17 | 132 |
| With the workload, before (run 5) | 2521 | 66 | 25 | 856 |
| A checkout's, after (run 6) | 373 | 3 | 2 | 117 |
| With the workload, after (run 6) | 1922 | 3 | 2 | 809 |

- **Run 6 built the repair without its last two places.** The three calls it
  still found are a third call in `_src_math` (`Tuple` of a generator, in
  `src/authoring.jl`) and one in `_lower_return!` (`src/kernel_syntax.jl`)
  that the repair had made visible: once its second argument was a
  `Vector{Any}`, the call of `zip` matched few enough methods for the compiler
  to record it. Both are repaired in the commit and have not been built. The
  test failed in run 6 for these two and for nothing else, and it has not run
  on the source of the commit.
- **The compiler's record agrees with the reading:** in both images and for
  every method it names no function of this package that the callers did not
  lead to (`not_reached=0`). The record alone would not do. It names each
  dropped function once, under the first call that reached it, and leaves out
  what an earlier method already dropped.
- **What remains is ReactiveKernels'.** The calls through other packages in
  the image with the workload go into `_kernel_source_function` (285),
  `_recipe_source_names` (192), `_kernel_synthesize_inverse_edges!` (160),
  `_kernel_eval_definition` (30), `compose` (6), `_constructor_source` (5) and
  `KernelSpec` (2) of ReactiveKernels 0.2.242, and into `Dict`, `collect`,
  `get!` and `iterate` of Base where those are dropped by way of another
  package's function (129). `run6/invalidation_on.log` names the functions of
  ReactiveKernels and of Treebars that make the matched calls.
- **Loading JSON after the package** dropped 1308 compiled functions before
  the repair, 7 of them this package's, and 1299 after it, none of them this
  package's (`run3/` and `run6/on_trace_jax_nuts_json.log`). ReactiveKernels
  loses 1211 either way, so a first JAX text with JSON loaded first is where
  it was: 16.9 s for NUTS and 27.3 s for the warm-up module in run 6.
- **The same programs and texts.** `test/sampler_programs.jl` passes on both
  sources (39 pass, 1 known broken), and the three emitted modules have the
  same sha256 (`run5/` and `run6/texts.sha256`).
- **The builders,** least of five in a warm session
  (`benchmark/nuts/time_builders.jl`), before and after: a NUTS method 0.051
  and 0.054 s, its program 0.055 and 0.072 s, its JAX text 0.019 and 0.031 s,
  a warm-up method 0.100 and 0.117 s, its JAX text 0.28 and 0.38 s. The five
  span a factor of two inside each run, and the second run had more jobs
  beside it (load over five minutes 10.5 against 8.4). A second text in the
  session that emits the modules took 0.105 and 0.108 s for NUTS and 0.37 and
  0.32 s for the warm-up module. These runs cannot tell a change of a third
  from the host.
- **A first use on the repaired source** (run 6, load 10 to 13): `using` 2.5 to 3.4 s,
  then a NUTS method to its first transition 3.5 s, a segment 2.3 s, the JAX
  text 2.2 s, the warm-up method with its text 3.2 s. The build took 444 CPU
  seconds with the workload and 103 without, and the image is 202 MB.

### On 0.1.93 with ReactiveKernels 0.2.267 (run 7)

The runs above are of 0.1.91 on ReactiveKernels `540f2f5`. Run 7 is the
repair on the stack of 0.1.93, in a checkout's image (the NUTS block off, the
small workload on), on strato2 with one core.

| Tree | Build | Image | Functions dropped | Calls of this package's own | Calls through other packages |
|---|---|---|---|---|---|
| `a447980`: the stack at `85fd2d9` and the repair | 75 CPU s | 64,215,360 bytes | 39 | 1 | 8 |
| `d468098`: with `_uncopied_inputs(graph::MethodGraph, …)` | 78 CPU s | 64,184,000 bytes | 6 | 0 | 8 |
| `1c984a0`: merged with the stack at `e638001` | 85 CPU s | 64,068,096 bytes | 6 | 0 | 8 |

- The one call was in `_uncopied_inputs` of the scheduler. It zips the
  dependencies of two quantities, and the checker reached it with a graph of
  unknown type. The 8 calls go into `KernelSpec` and `update_in_place` of
  ReactiveKernels.
- On `a447980` six test files ran in one process after the probe, with the
  emitted JAX modules run under Python: `julia.jl`, `resolve_method.jl`,
  `resolved_jax.jl`, `update_syntax.jl`, `kernel_methods.jl` and
  `sampler_programs.jl`. 10,653 assertions pass, 9 are marked broken and 1
  fails. The failure names the two stored texts of the one-step NUTS
  (`nuts_advance.txt`), which the stack had not recorded again at `85fd2d9`.
- At `e638001` the stack has recorded them again, without this repair. On
  `1c984a0`, `test/sampler_programs.jl` passes against them without Python:
  43 pass, and the part that needs Python is skipped.
- Which changed lines the six files execute was not measured.
- The image with the NUTS workload was not built on this tree.

## Files

- `run1/parts.txt`: seconds inside the workload, part by part.
  `run1/precompile_with_marks.jl` is the instrumented file it ran.
- `run1/*_nuts.txt`, `*_segment.txt`, `*_emit.txt`: the stages of a first use.
  `run1/*_trace_*.tsv`: the compiler's timers by owner.
- `run2/`: the same after each of the three builds, `run2/host.txt` with the
  wall and CPU seconds of each step, and the two files it built
  (`precompile_core.jl`, `precompile_all.jl`: the block without the build rule).
  `*_json` is a trace that loads JSON after the package and says what that
  drops; `all_emit_json_first.txt` loads JSON before the first text.
- `run3/`: `host.txt` with the wall and CPU seconds of each step and what
  each image says of itself, `load.txt`, the stages of a first use with the
  workload (`on_*`) and with a checkout's image (`off_nuts.log`), and the
  trace that loads JSON after the package.
- `run5/`: the consumer check on both images of run 3, in an earlier form
  that also timed a first NUTS without the workload, and the first install
  route of the README, which did not resolve on this branch alone: the
  package's default branch had moved to 0.1.92 and needs ReactiveKernels
  0.2.261, where this branch still names the pin of 0.1.91.
- `run5/invalidation_*.log`, `run6/invalidation_*.log`: what the 15 methods
  drop from each image before and after the repair, call by call.
  `builders.*`, `texts.sha256`, `sampler_programs.txt`: the builders' times,
  the hashes of the emitted modules and the test of the tracked programs.
  `src.sha256` is the source each run built; run 6's differs from the commit
  in `src/authoring.jl` and `src/kernel_syntax.jl`, by the last two places.
- `run6/`: besides, the stages of a first use on the repaired source, the
  trace that loads JSON after the package, and the consumer check, which
  fails in its part that runs `test/image_invalidation.jl` for the two places
  named above.
- `run6/readme_route.log`: the same route on the README as it reads once
  merged with 0.1.92. The six dependencies and the package resolve at the
  revisions the README names. The error at its end is the check's own, in
  the line that prints the installed tree's version.
- `run7/round_*`: the probe and the six test files on `a447980`.
- `run7/probe_*`: the probe alone on `d468098`.
- `run7/confirm_*`: the probe and `test/sampler_programs.jl` on `1c984a0`.
- `jobs/`: the job scripts, `round_tests.jl`, which runs test files in one
  process, and `make_precompile.py`, which wrote the block for a chosen set
  of parts.

Each run is `kb-acquire-compute-token --anywhere --host strato2 -- bash
<job script> <environment> ...` from the repository root, with an environment
that has this checkout, JSON and the packages `benchmark/nuts` names.
