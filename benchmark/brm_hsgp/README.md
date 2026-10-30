# Motorcycle HSGP through the authored HMC loop

This measures the exact BRM motorcycle HSGP density from ReactiveKernels'
[`benchmark/brm_hsgp`](https://github.com/nsiccha/ReactiveKernels.jl/tree/main/benchmark/brm_hsgp)
through this repository's authored multinomial HMC loop. The model, its
posterior bundle and the isolated evaluation comparison stay in
ReactiveKernels; its README describes the target, coordinates and data.

The checked-in receipts were measured while ReactiveKernels still had the
sampler code and a Reactant path: their Reactant fields come from that removed
path, and [HMC.md](HMC.md) is the historical analysis of them. The current
script measures the native path only.

## Native HMC

`hmc.jl` uses the shared `sampler_transpiler/hmc_benchmark.jl` helper, also used
by the Eight Schools HMC timing driver. It prepares the existing multinomial
HMC `@kernel` through `prepare_transpiled` and calls prepared Enzyme gradients.

Prepare ReactiveKernels' `benchmark/brm_hsgp` environment and download the
posterior bundle as its README describes, then develop this repository into
that environment and run the script from there:

```sh
julia --startup-file=no --project=RK/benchmark/brm_hsgp \
  -e 'using Pkg; Pkg.develop(path="RKM")'
BRM_BUNDLE=BUNDLE_DIR HMC_OUTPUT=native-hmc.toml \
  JULIA_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 taskset -c 6 \
  julia --startup-file=no --project=RK/benchmark/brm_hsgp RKM/benchmark/brm_hsgp/hmc.jl
```

Here `RK` is a ReactiveKernels checkout and `RKM` this one. The script loads
the model from the ReactiveKernels checkout the environment resolves and
records both repositories' revisions.

Defaults are matched batches of 4, 100, and 1,000 transitions, 16 leapfrog
steps per transition, step size 0.03, and nine timed rounds. `HMC_BATCHES`,
`HMC_STEPS`, `HMC_STEPSIZE`, `HMC_ROUNDS`, and `HMC_FRAMES` override these.
Both noncentered and selected-partial frames start at column 5,000 of their
supplied posterior bundle. Each frame uses a fixed diagonal mass: inverse
coordinate variance over its 10,000 supplied draws. This is
posterior-informed benchmark setup, not timed adaptation.

Data-only design work is partially evaluated once. The density retains `(q,c)`
inputs and prepares AD with only `q` active; the sampler holds `c` fixed in its
callback context for the entire run. Changing this context requires preparing
a new sampler. Thus HMC measures fixed-frame sampling, whereas the isolated
evaluation comparison exposes centeredness at every executable call.

Receipts separate model/AD preparation, first native gradient, HMC preparation,
first batch execution, and raw warmed batch times. Compilation garbage is collected once, then additional untimed warmup
runs for at least one second and three batches; timed rounds include normal
GC costs. RNG construction and
finite-density checks are outside timing. The
prepared interface's state copies and output snapshots remain inside timing.
Timed rounds start from the same initial position with distinct seeds. Four
continued batches additionally check finite, moving execution.

These runs retain only final positions and do not measure adaptation, history
storage, ESS, or effective samples per second. Equal transition/leapfrog work
supports a throughput comparison; it does not establish equal mixing.
