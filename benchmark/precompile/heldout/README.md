# Switching models in a precompiled NUTS consumer

The private `RKMSamplerConsumer` fixture trains its emitted Julia driver on an
8-coordinate Gaussian. Each invocation of this benchmark loads its package image
in a fresh Julia process, then defines either a different precision-Gaussian type
or a 56-coordinate BRM panel backed by reverse-mode Enzyme. The panel has 360
observations, 12 groups, four group coefficients, and 48 fixed centering controls.
Both models call the same downstream `step` that ran in the package workload.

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
