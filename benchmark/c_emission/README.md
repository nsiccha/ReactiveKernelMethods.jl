# Portable method emission: compiler prototype

This private development branch is **not a supported sampler export** and is
not ready to land. The whole fixed-metric NUTS transition now lowers to one
ReactiveKernels (RK) recipe and runs natively. C++ emission of that recipe
waits on seven RK portable translations (snag `portable-c-scala-40b8158e`).
No sampler, chain or fit was run.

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

## Evidence at RK 0.1.522 (`228ae6abd93d1ae81dab2492bc4af2ee994f17d1`)

All runs used Julia 1.10.12 on gordito, in one session whose environment
develops this worktree and an exact clone of RK `228ae6ab`.

| Check | Result |
| --- | --- |
| `mutation.jl`, `capabilities.jl`, `smoke.jl` | Swap `[12,21,12,21,12]`; all 8 capabilities emit, including tuple/matrix/aggregate; smoke 11/11 |
| `test/resolved_kernel.jl`, earlier testsets | 56 + 34 + 2 pass |
| `test/resolved_kernel.jl`, record ABI and indexed storage | 11/11. A C11 caller sees named fields, a bank output reusing its input buffer, status 1 for rows 2 and −1, and status 6 for a short row buffer. Every output is unchanged on failure. |
| `test/nuts_cpp.jl`, native | 200/200. For DynamicHMC/BlackJAX × diagonal/dense, 12 synthetic Gaussian cases each, depth limits 0, 1, 4, 7 and d = 1, 3, 5. The lowered recipe and the portable entry equal `run_resolved` bitwise. Graph randomness equals the `:injected` bindings. Entry shape errors throw. Tree depths 0–3 were reached. |
| `test/nuts_cpp.jl`, compiled | Stops at the first missing RK translation (`CppEmissionError` for `<<`) |
| Plain C of the storage program | `export.py`, LLVM 21, Enzyme plugin `8778f07b`, llvm-cbe `0ed9e679`. `kernel.h` is byte-identical to `cpp_header`. `kernel.c` compiles with `gcc -std=c11` and has no C++ runtime symbols. The same C caller prints identical lines. |

The evidence is retained on gordito under
`/home/niko/scratch/kb-agent-artifacts/ReactiveKernelMethods-c-sampler/rk522-c7ed9e5-20261204/`:
the environment and resolver program, probes, session log, and the CBE bundle
(`kernel.c` sha256 `712995192205794f…`).

## Remaining compiler blocker

RK's portable C++ backend does not yet translate these calls used by the
authored NUTS kernels and the synthetic target:

- `dot` (vectors): U-turn criterion, kinetic energy and target;
- `1 << depth`: subtree tape offset in `_nuts_graph_doubling`;
- `oftype(x, -Inf)`: energy error and the log-acceptance accumulator;
- `div` and `isodd`: merge bookkeeping;
- `LogExpFunctions.logaddexp`: log weights;
- `vec(transpose(p) * M)`: BlackJAX dense kinetic gradient only.

These are reported to RK as snag `portable-c-scala-40b8158e`, with a public
RK-only reproduction. The sampler arithmetic was **not** rewritten around
them. Native `dot` may use BLAS with a different summation order than an
emitted loop, so bitwise native/C parity of dot-dependent outputs depends on
the order RK documents.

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

Use the existing lane and todo `1o4b6fv`. When snag `portable-c-scala-40b8158e`
lands:

1. Adopt the new RK version through the maintained resolver.
2. Rerun `test/nuts_cpp.jl` and `test/resolved_kernel.jl` in a fresh session.
3. Export one NUTS transition per rule/metric through `export.py`. Link the
   generated C caller from `test/nuts_cpp.jl` against `kernel.c` with a C
   compiler only, and compare its lines.
4. Add error-path checks for the NUTS entry: status 1 for each shape guard,
   with outputs unchanged, and status 6 for a short output buffer.

Do not silence the rejection guard or replace failed calls with handwritten
sampler arithmetic. Only a passing concrete candidate should update the
consumer skill, bump the version and RK compat floor, and request landing.
