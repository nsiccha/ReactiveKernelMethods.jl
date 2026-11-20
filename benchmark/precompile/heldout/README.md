# Switching models in a precompiled NUTS consumer

The private `RKMSamplerConsumer` fixture trains its emitted Julia driver on an
8-coordinate Gaussian. Each invocation of this benchmark loads its package image
in a fresh Julia process, then defines either a different precision-Gaussian type
or a 56-coordinate BRM panel backed by reverse-mode Enzyme. The panel has 360
observations, 12 groups, four group coefficients, and 48 fixed centering controls.
Both models call the same downstream `step` that ran in the package workload.

## Measured model switch

On Julia 1.10.12, the image trained with the panel dependencies loaded served
the existing sampler entry to a previously unseen BRM/Enzyme target. Binding
took 4.8 ms and the first 15-leaf NUTS transition took 7.8 ms. Model
construction and the initial value/gradient took 129 s together. The complete
first use from the start of the Julia script took 143 s.

| Image and held-out model | Bound bind + first transition | Direct first transition | Total first use, bound / direct | Warm thousand gradients/s, bound / direct | Warm heap B/leaf, both |
| --- | ---: | ---: | ---: | ---: | ---: |
| Sampler image, 8D Gaussian | 7.6 ms | 703 ms | 2.82 / 3.00 s | 2,046 / 2,363 | 0 |
| Sampler image, 56D panel with dependencies loaded afterward | 858 ms | 822 ms | 213 / 206 s | 53.6 / 52.8 | 27,296 |
| Panel deployment image, same 56D panel | 12.6 ms | 613 ms | 143 / 146 s | 51.2 / 49.5 | 27,296 |

Each first-use entry is one untraced fresh process. Warm rates are medians of
12 batches per arm on logical CPU 13 of a shared Ryzen 9 9950X. Within the
same deployment-image batch, bound/direct time per panel gradient had a median
of 1.025 and a range of 0.773–1.259. Each arm evaluated 17,952 gradients in
1,536 panel transitions. The deployment image added 16.3 MiB of native code and
19,833 bytes of serialized Julia data to the existing sampler package image.

Separate fresh-process compiler traces saw one new sampler entry for the
bound panel when its dependencies loaded after training. Training with those
dependencies already loaded reduced this count to zero. Both cases compiled
one leaf method for the new panel callable. The bound Gaussian in the minimal
image compiled one leaf method. The direct Gaussian control compiled a sampler
entry.

Both panel arms reproduced the stored density and all 56 gradient coordinates
with zero error. Across 32 keys the bound and direct paths matched every one
of the 19 sampler outputs. The separate inexpensive-target matrix matched all
19 outputs with recording disabled and all 23 with recording enabled across
16 configurations. Every matrix transition used 15 target calls for 15 leaves
and allocated zero warmed bytes.

The model-facing signature in the panel run was
`(dst::Vector{Float64}, q::Vector{Float64}, control::Float64) -> Float64`.
The callback copies the AD gradient into `dst`. The bound handle retains the
model across garbage collection. The compiled consumer takes a
`ReactiveKernelMethods._BoundJuliaOracle`. Its dispatched leaf uses
`_OracleFrame{Float64,Tuple{Vector{Float64},Vector{Float64},Float64}}` and
returns `nothing`.

The runs used RKM `372accd12f6666127586f15783b8c3bf58b48461`, RK
`da66d2e9893203b5e2ec17c417eba3ad953a5fed`, BRM 0.2.340 and Enzyme 0.13.221.
Phase timings, exact dependency pins, warm batches, matrix results and
compiler trace counts are in the [measurement receipt](receipt.json).

## Reproduce

Use a resolved copy of the [RKM test project](../../../test/Project.toml) with
the private RKM candidate and its pinned ReactiveKernels revision. From the RKM
root, develop the [consumer fixture](../../../test/precompile_consumer/RKMSamplerConsumer)
into that environment. Use the same Julia, CPU target and compiler options for
the image build and every measurement.

```bash
julia --startup-file=no -t1 --project="$bench_env" -e '
    using Pkg
    Pkg.develop(path=abspath("test/precompile_consumer/RKMSamplerConsumer"))
    Pkg.precompile("RKMSamplerConsumer"; strict=true)'
julia --startup-file=no -t1 --project="$bench_env" -e '
    using TOML, LinearAlgebra, SHA, JSON, ReactiveKernelMethods, RKMSamplerConsumer
    include("benchmark/precompile/heldout/panel.jl")'
for model in gaussian panel; do
    for arm in bound direct; do
        julia --startup-file=no -t1 --project="$bench_env" \
            benchmark/precompile/heldout/measure.jl "$model" "$arm" "$model-$arm.json"
    done
done
```

Each JSON separates dependency loading, model construction, the first model
value and gradient, workspace preparation, binding and the first cached
transition. Total first use starts at the first line of the script. The two
arms run in separate processes for first use and in alternating order within
each process for warm throughput. Both use a single Julia thread and BLAS
thread. Consecutive keys replay from the same cached start at maximum depth 4.
The warm clock includes the complete transition and gradient. Snapshotting,
output comparisons, and garbage collection between batches are outside it.

The model callback fills a caller-supplied gradient vector and returns the log
density. The BRM adapter copies the gradient returned by `logdensity_and_gradient`
into that destination. After first use, an independent reconstruction checks the
stored native panel checkpoint, all 56 gradient components, and the fully
centered benchmark start. The benchmark compares every returned sampler field
for 32 keys, counts target calls against visited leaves, and checks both
cached input arrays after all replays. Two handles with different precisions
are retained across a full garbage collection and called through the sampler
with their respective fresh caches.

The panel uses Float64, a diagonal metric, the DynamicHMC stopping rule,
cached entry state and leaf recording disabled. Run `matrix.jl result.json`
in the same environment for the bound Gaussian check at both precisions,
both metric layouts, both stopping rules and both recording settings.

For a compiler trace, rerun either arm in another process with
`--trace-compile=stderr` and redirect stderr to a file. Between the
`HELDOUT_FIRST_TRANSITION_BEGIN` and `HELDOUT_FIRST_TRANSITION_END` markers,
count entries starting with `precompile(Tuple{typeof(RKMSamplerConsumer.step),`
to identify compilation of the consumer entry. The direct arm supplies a
positive control for the trace.


The `gaussian-panel-deps` model runs the inexpensive Gaussian after loading
the same packages as the panel. This isolates package loading from the cost
of preparing a particular BRM model. The optional [PanelSamplerWorkload](PanelSamplerWorkload/src/PanelSamplerWorkload.jl)
imports that stack at image build time, then trains the same Gaussian stand-in.
Develop it into the same private environment and precompile it. To measure
the resulting image, pass `panel-image` as the fourth argument to `measure.jl`.
The actual panel model and its AD problem are created only at run time.

```bash
julia --startup-file=no -t1 --project="$bench_env" -e '
    using Pkg
    Pkg.develop(path=abspath("benchmark/precompile/heldout/PanelSamplerWorkload"); preserve=Pkg.PRESERVE_ALL)
    Pkg.precompile("PanelSamplerWorkload"; strict=true)'
for arm in bound direct; do
    julia --startup-file=no -t1 --project="$bench_env" \
        benchmark/precompile/heldout/measure.jl panel "$arm" "panel-image-$arm.json" panel-image
done
julia --startup-file=no -t1 --project="$bench_env" benchmark/precompile/heldout/matrix.jl matrix.json
```
