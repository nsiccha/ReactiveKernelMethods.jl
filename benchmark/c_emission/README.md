# Portable method emission: blocked prototype

This private development branch is **not a supported sampler export** and is
not ready to land. It retains a compiler prototype, minimal upstream
reproductions, and the acceptance cases to resume after the compiler repairs.
No sampler, chain or fit was run.

## Lowering and intended consumer interface

`resolved_kernel(program, prototypes; bindings, outputs)` rebuilds the resolved
control schedule as one structured ReactiveKernels recipe. Calls reuse the
original `PureKernel` graph and its HAVE/WANT cut. This preserves the readable
sampler equations instead of writing NUTS again for the C target.

`cpp_source(program, prototypes; bindings, outputs, name)` passes that graph to
`ReactiveKernels.cpp_source(runtime=:portable)`. A `SamplerTransition` supplies
its own program and prototypes. Input order is `program.inputs`; prototypes
provide types, not fixed vector lengths or numerical configuration. Selecting
one output cannot substitute for exporting complete sampler state.

Opaque operations require explicit `PureKernel` bindings by binding name.
Construction does not invoke native or JAX callbacks. A compiled model's joint
value/gradient operation must eventually enter through this graph boundary or
a compiler-supported external ABI. The latter is not implemented here.
`MappedKernel` and indexed storage deliberately refuse emission for now; their
axis, origin, alias and failure semantics must be preserved before enabling
them. In particular a matrix checkpoint bank is not silently flattened here.

The final producer path remains emitted portable C++17, LLVM, then the RK-owned
`benchmark/cpp_export/export.py`/LLVM-CBE driver. The final package will contain
compiled C and its license/provenance records. Installed binary use must not
load Julia, Python, Stan or a compiler. This branch has only reached a bounded
C++ compile/ABI check; it has **not** validated exported plain C or an R package.

## Reproduced compiler blockers

Checked with Julia 1.10.12 and RK 0.1.502 (`779b214db9`).

| Reproduction | Result | RK snag |
| --- | --- | --- |
| Child kernel after a loop mutates scalar inputs | Native returns old inputs; inline expression is correct | `structured-child-ad0024eb` |
| `x .+ delta` on a vector | `_native_broadcasted` has no C++ translation | `portable-cpp-aut-312148ff` |
| Tuple result, tuple input, matrix input, multiple WANTs | Current portable ABI refuses each | `portable-cpp-agg-1d5a0923` |
| Reject a negative repeat count with `throw(ArgumentError(...))` | Error constructor has no C++ translation | `portable-cpp-exp-35d170bd` |

`mutation.jl` is the small native wrong-value reproduction. For counts 0:4,
the inline swap returns `[12,21,12,21,12]`, while the child call returns
`[12,12,12,12,12]`. This blocks semantic acceptance before C emission.
`capabilities.jl` prints the other refusals and a positive scalar result from
vector inputs. A local tuple carry can emit; tuple *ABI* support is the gap.

`test/resolved_kernel.jl` is the pending acceptance script, intentionally not
included by `test/runtests.jl` while this private draft is held. Its first
testset currently reports 8 pass, 2 fail and 1 error: the stale inputs and the
unsupported negative-count guard. Later testsets were not reached. Do not
interpret their presence as validation. In particular do not run its while
cases until the child-call semantics are repaired.

`smoke.jl` exercises only a straight-line, closed scalar log call. Its 11
checks passed: C++17 compilation with exceptions disabled, four native/C ABI
values, domain status 4 with unchanged output, and emitted bytes unchanged by
prototype values. This does not accept structured control flow, vector
mutation, aggregate state, RNG, NUTS, initialization or warm-up.

## Initialization and warm-up dependency plan

The 3 December user decisions `0on8v0h` and `09evgbt` distinguish two tasks:
standalone CPU pre-init may advance alongside its RKM version; nested GPU
initialization remains experimental until its exact and approximate methods
have adequate convergence and cost. There is no authorization here to freeze
the nested experiment as a production initializer.

1. Consume the RKM pre-init from BatchedNUTS:initialization:package, working
   package name PreWarmupHMC, rather than porting its algorithm independently.
   Its approved plan `1ngjs6m` uses RKPPL cells, prohibits d-by-d matrices and
   sampling comparisons. Todo `1etkftz` owns the package. At the 3 December
   15:55 update, plain Julia steps 1/2 were reported and RKM step 3 was next.
   Its current parity criterion is the same step from the same state, round
   by round; identical starts did not reliably imply identical lane ends.
2. Make its authored RKM step use this same compiler once the RK blockers are
   repaired. Retain all controls and dimensions as runtime inputs. Use only
   deterministic synthetic emission/ABI checks in this lane.
3. Keep the existing authored `warmuphmc_method` and its warm-up state machine
   available as compiler inputs, not as evidence that the requested newer
   BatchedNUTS initialization/warm-up is selected or finished. The latter
   needs an approved, settled formulation from its experiment owner.
4. Close randomness through the existing supplied-randomness contract. Native
   `nuts_randomness(:injected)` currently wraps native functions, so graph
   closure is still needed. Do not execute RNG during emission or write an
   independent C RNG/NUTS implementation. Full production random-source and
   state/checkpoint acceptance remain open.
5. After compiler fixes, validate complete state, error atomicity and ordinary
   C rebuilds before requesting a landing decision. Any sampler execution
   beyond the current synthetic compiler scope requires the user's choice.
   EpiNow2:rk owns its R adapter; publishing private generated source is not
   authorized. The parent acceptance remains open throughout.

## Resume

Use the existing lane and todo `1o4b6fv`. Adopt delivered compiler fixes through
the maintained resolver, then rerun the minimal reproductions first. Do not
silence the rejection guard or replace failed broadcasts/child calls with
handwritten sampler arithmetic. Continue indexed and mapped lowering against
the supported RK layout contract; close model/randomness bindings; then run
the pending acceptance script in a fresh session. Only a passing concrete
candidate should update the consumer skill, bump the version and request
landing. A private checkpoint commit is not that candidate.
