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

## Evidence at RK 0.1.535 (`51c7f28d36311ceea8b3b01c733d68722144a86a`)

All runs used Julia 1.10.12 on gordito, in one fresh process whose
environment develops this worktree and an exact clone of RK main `51c7f28d`
(0.1.535, which contains 0.1.533's fix). No override.

| Check | Result |
| --- | --- |
| `test/resolved_kernel.jl` | 103/103 (56 + 34 + 2 + 11; the last 11: compiled C11 record/storage caller, status 1 and 6, outputs unchanged on failure) |
| `test/nuts_cpp.jl`, native | 57/57 for each of DynamicHMC/BlackJAX × diagonal/dense: 12 synthetic cases (d = 1, 3, 5; depth limits 0, 1, 4, 7) where the lowered recipe and the portable entry equal `run_resolved` bitwise and graph randomness equals `:injected`, plus the 9 entry shape errors |
| `test/nuts_cpp.jl`, compiled | 252/252 per variant. Every call returns status 0. Statuses, counts, flags and lengths equal native exactly; floats are bitwise at d = 1 and within 1e-12 relative otherwise (native `dot` and `m * v` call BLAS, RK sums in index order). The 9 shape errors return status 1 and the 2 short output buffers status 6, with the output record and every buffer unchanged |
| `nuts_cbe.jl` | For all four variants, `export.py` (LLVM 21, Enzyme plugin `8778f07b`, llvm-cbe `0ed9e679`) gives a `kernel.h` byte-identical to `nuts_cpp_header`. A C compiler alone (`-std=c11`) builds `kernel.c`, which needs only `calloc exp free log1p malloc __stack_chk_fail`. The C program prints the C++ build's 251 lines byte for byte |

The run log, environment, per-variant plain-C bundles and their SHA-256 sums
are retained on gordito under
`/home/niko/scratch/kb-agent-artifacts/ReactiveKernelMethods-c-sampler/rk535-landed-20261205/`.
The RK 0.1.525 discovery run that routed around the two defects is beside it
in `rk525-probe-20261205/`; the landed run reproduces its results without
the overrides.

**Memory.** Counting `malloc`/`free` around the same twelve compiled cases
shows about 41 allocations and about 40 position-length vectors per visited
leaf, all held until the call returns: RK's portable runtime releases an
entry's arrays only at return. An RK-only `@kernel` loop shows the same
growth (RK snag `portable-c-loop-240ca0ed`; probe in
`rk535-alloc-probe-20261205/` beside the run above).

## Initialization and warm-up dependency plan

The 3 December user decisions `0on8v0h` and `09evgbt` distinguish two tasks.
Standalone CPU pre-init may advance alongside its RKM version. Nested GPU
initialization remains experimental until its exact and approximate methods
have adequate convergence and cost. Nothing here authorizes freezing the
nested experiment as a production initializer.

1. Consume the RKM pre-init from BatchedNUTS:initialization:package (working
   name PreWarmupHMC) rather than porting its algorithm independently.
   On 5 December its RKM L-BFGS step still existed only on that package's
   unlanded lane branch. The rest of the pre-init is held on its start lane's
   approach decision. This branch does not build on either.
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

## Running the checks

1. Resolve an environment that develops this checkout with the RK revision
   in `test/Project.toml`'s `[sources]`.
2. In one fresh process, run `test/resolved_kernel.jl` and
   `benchmark/c_emission/nuts_cbe.jl` (which includes `test/nuts_cpp.jl`; its
   toolchain variables are documented in the script). `test/runtests.jl`
   includes both test files; only `nuts_cbe.jl` needs the LLVM/Enzyme/CBE
   toolchain.

Do not silence the rejection guard or replace failed calls with handwritten
sampler arithmetic.
