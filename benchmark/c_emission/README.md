# Portable method emission: compiler prototype

This private development branch is **not a supported sampler export** and is
not ready to land. The whole fixed-metric NUTS transition lowers to one
ReactiveKernels (RK) recipe and runs natively. RK 0.1.523 added the seven
portable translations NUTS needed (snag `portable-c-scala-40b8158e`). C++
emission now stops on one RK translator defect, a local assigned in both arms
of an `if` (snag `portable-c-if-ar-4082ee78`, with a co-reported owned/borrowed
vector assignment). No sampler, chain or fit was run.

## Lowering and consumer interface

`resolved_kernel(program, prototypes; bindings, outputs)` rebuilds the resolved
control schedule as one structured RK recipe. Calls reuse the original
`PureKernel` graph and its HAVE/WANT cut, so the readable sampler equations are
not written again for the C target.

- Entry ports are named after their quantities. Several selected outputs
  return as one named tuple. RK 0.1.522's record ABI therefore exposes
  `int name(const name_inputs*, name_outputs*)` with fields `rk_<input>` and
  `rk_result.rk_<state>`. `cpp_header(program, prototypes; ...)` returns the C
  declarations. Compile C callers against that header; do not flatten state.
- Indexed storage lowers to explicit checks and call-owned copies: a vector
  entry, or a matrix row/column (NUTS checkpoint banks). An index outside the
  axis is `ArgumentError`, status 1. A replacement of the wrong length is
  `DimensionMismatch`, also status 1.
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

The producer path is emitted portable C++17, then LLVM, then the RK-owned
`benchmark/cpp_export/export.py`/LLVM-CBE driver. The final package contains
compiled C and its license/provenance records. Installed binary use loads no
Julia, Python, Stan or compiler.

## Evidence at RK 0.1.525 (`487b9f8e3b412a42cf49d557b933d1f3698227d6`)

All runs used Julia 1.10.12 on gordito, in one session whose environment
develops this worktree and an exact clone of RK `487b9f8e` (main, which
contains 0.1.523's translations).

| Check | Result |
| --- | --- |
| `mutation.jl`, `capabilities.jl`, `smoke.jl` | Swap `[12,21,12,21,12]`; all 8 capabilities emit; smoke 11/11 |
| `test/resolved_kernel.jl` | 56 + 34 + 2 + 11 pass (the last 11: compiled C11 record/storage caller, status 1 and 6, outputs unchanged on failure) |
| `test/nuts_cpp.jl`, native | 57/57 for each of DynamicHMC/BlackJAX × diagonal/dense: 12 synthetic cases (d = 1, 3, 5; depth limits 0, 1, 4, 7) where the lowered recipe and the portable entry equal `run_resolved` bitwise and graph randomness equals `:injected`, plus the 9 entry shape errors |
| `test/nuts_cpp.jl`, compiled | Emission stops: `CppEmissionError: unresolved name '#old_far#58'` (RK snag `portable-c-if-ar-4082ee78`) |

**Discovery with the RK defects routed around (session-only overrides, not
committed).** Pre-declaring each `if`'s merged quantities and copying
published arrays shows nothing else is missing:

- `test/nuts_cpp.jl` compiled: 252/252 per variant. Every call returns status 0. Counts, flags and lengths equal native. d = 1 is bitwise. At d = 3 and 5 the worst relative difference is 6.3e-15: native `dot` and `m * v` call BLAS, RK sums in index order. The 9 shape errors return status 1 and the 2 short output buffers status 6, with the output record and every buffer unchanged.
- `nuts_cbe.jl`: for all four variants, `export.py` (LLVM 21, Enzyme plugin `8778f07b`, llvm-cbe `0ed9e679`) gives a `kernel.h` byte-identical to `nuts_cpp_header`. `gcc -std=c11` builds `kernel.c`, which needs only `calloc exp free log1p malloc __stack_chk_fail`. The C program prints the C++ build's 251 lines byte for byte.

Evidence is retained on gordito under
`/home/niko/scratch/kb-agent-artifacts/ReactiveKernelMethods-c-sampler/rk525-probe-20261205/`
(probe overrides, the generated body that exposed the defect, per-variant
hosts, outputs, headers and CBE manifests, and the environment). The RK-only
reproductions are in `rk525-arm-local-20261205/` and
`rk525-view-owned-20261205/` beside it.

## Remaining compiler blocker

RK snag `portable-c-if-ar-4082ee78`:

- RK drops the dead entry value of `old_far`/`old_near`. The generated body
  then first assigns them in both arms of `if forward … else … end` and reads
  them after it. The portable C++ backend does not declare such a local for the
  read: `unresolved name`. An RK-only `@kernel` reproduces it.
- Co-report: a workspace the entry allocates (`zeros`, an owned
  `rk_cpp::array`) that later receives the caller's `position` or a supplied
  momentum (a borrowed `rk_cpp::view`) does not compile (`no viable overloaded
  '='`, 12 sites per variant).

The sampler and the lowering were **not** rewritten around either. Once RK
fixes them, the committed `test/nuts_cpp.jl` and `nuts_cbe.jl` should pass as
in the discovery run above.

## Initialization and warm-up dependency plan

The 3 December user decisions `0on8v0h` and `09evgbt` distinguish two tasks.
Standalone CPU pre-init may advance alongside its RKM version. Nested GPU
initialization remains experimental until its exact and approximate methods
have adequate convergence and cost. Nothing here authorizes freezing the
nested experiment as a production initializer.

1. Consume the RKM pre-init from BatchedNUTS:initialization:package (working
   name PreWarmupHMC) rather than porting its algorithm independently.
   On 4 December its RKM L-BFGS step existed only on that package's unlanded
   lane branch. The rest of the pre-init is held on its start lane's approach
   decision. This branch does not build on either.
2. Once that step lands, emit it with this same compiler. Keep all controls
   and dimensions as runtime inputs. Use only deterministic synthetic
   emission/ABI checks in this lane.
3. Keep the existing authored `warmuphmc_method` and its warm-up state machine
   available as compiler inputs. They are not evidence that the newer
   BatchedNUTS initialization/warm-up is selected or finished; that needs an
   approved, settled formulation from its experiment owner.
4. Randomness is closed through `nuts_randomness(:injected_graph)`. No RNG
   runs during emission, and no independent C RNG or NUTS exists. The
   production random source and state/checkpoint acceptance remain open.
5. Any sampler execution beyond the synthetic compiler scope requires the
   user's choice. EpiNow2:rk owns its R adapter. Publishing private generated
   source is not authorized. The parent acceptance remains open.

## Resume

Use the existing lane and todo `1o4b6fv`. When snag `portable-c-if-ar-4082ee78`
lands:

1. Re-resolve the environment with RK at the landed commit.
2. In a fresh session, run `test/resolved_kernel.jl`, `test/nuts_cpp.jl` and
   `benchmark/c_emission/nuts_cbe.jl` (its toolchain variables are documented
   in the script). The compiled and plain-C testsets must pass without any
   override.
3. Then make the candidate: version and changelog, RK compat floor and
   `[sources]` revisions, the mapped consumer skill, `test/runtests.jl`, and a
   `nominee=user` landing decision.

Do not silence the rejection guard or replace failed calls with handwritten
sampler arithmetic.
