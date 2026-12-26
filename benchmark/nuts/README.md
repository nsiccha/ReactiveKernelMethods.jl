# Fixed-tuning NUTS benchmarks

All Julia samplers call the same value-and-gradient function in the same process.
Each call is counted, including work outside the leapfrog steps. Each sampler carries its
evaluated state from one transition to the next. The receipts report elapsed wall time,
Julia heap allocations, actual gradient calls, reported integration steps and divergences
for every batch. These are transition-cost measurements with fixed tuning.

| Target | Gradient | Start | Metric |
| --- | --- | --- | --- |
| 8D standard Gaussian | Analytic | Zero | Unit diagonal |
| 5D stationary AR(1) | Analytic, with unit marginal variance and correlation 0.5 | Zero | Unit diagonal |
| 56D synthetic BRM panel | Native BRM and Enzyme, or JAX AD of the emitted density plus centering Jacobian | Frozen data-informed point, in fully centered coordinates | Unit diagonal |

The panel has 12 groups and 360 observations. Both drivers check its value and every
gradient coordinate against the stored native checkpoint. The timed panel start comes from
four-coefficient regressions fitted separately to each group, weighted by the inverse
observation variances. In model coordinates the population coefficients are
`[0, 1, 0.5, -0.3]`, the group scales are `[100, 0.5, 0.5, 0.5]` and the standardized
effects are the fitted coefficients minus the population coefficients, divided by the
group scales. The export’s inverse centering map at all 48 controls equal to one gives the
56 frozen sampler coordinates. Both drivers check the density there. The shared settings file
specifies step sizes, depth, seeds, untimed transitions and batch lengths. Each repeat
restarts from the target's fixed point. The Julia arms run each seed in rotating order. Initialization, the first compilation batch and the first eight
transitions of each repeat are outside the timer. The indexed Julia comparison runs a full
garbage collection after those eight transitions so an arm starts with the previous arm's
garbage cleared. Allocation totals include the target and the sampler. Each Julia batch also
records the time spent in garbage collection inside the timer.

## Reproduce the Julia comparison

Use a scratch copy of the RKM test project with the two comparator packages added there.
For a fleet checkout using the repository resolver, run the following from the RKM root
under a compute token, with the shared Julia depot. Supply a fresh scratch directory.

```bash
bench_project=$(mktemp -d)
sed '/^\[deps\]$/a AdvancedHMC = "0bf59076-c3b1-5ca4-86bd-e02cd72cde3d"\nDynamicHMC = "bbc10e6e-7c05-544b-b16e-64fede858acb"' \
    test/Project.toml > "$bench_project/Project.toml"
source ~/github/nsiccha/Claude/lib-repos.sh
source ~/github/nsiccha/Claude/lib-resolve.sh
resolve_script "$bench_project" ReactiveKernelMethods "$PWD" > "$bench_project/resolve.jl"
JULIA_PKG_PRECOMPILE_AUTO=0 julia --startup-file=no -t1 --project="$bench_project" "$bench_project/resolve.jl"
julia --startup-file=no --compiled-modules=no -t1 --project="$bench_project" \
    benchmark/nuts/references.jl "$bench_project/native.json"
```

To time a Julia candidate alongside the two references, pass its adapter path as the
second argument after the output filename. In the adapter, extend
`initialize(::Val{:Candidate}, rng, target, q, step_size)` to return a transition function
and its initial evaluated state. The function returns the next state, integration step
count and divergence flag. Define `chain_position(state)` for its state type. The driver includes the adapter and measures all three arms
with the same target, settings and seeds. A candidate with an in-place gradient can
benchmark its sampler core separately. The shared out-of-place target includes the cost
of returning a fresh gradient for each cheap-target call.

To compare a change to a previous native driver, use a checkout of the
baseline with the same dependency pins. This runs both native drivers and
both external samplers in one process on the analytic targets. The driver
checks gradient counts, integration steps and divergences against the
baseline seed by seed. The optional final argument sets the timed transitions
per seed for a longer run.

```bash
baseline=$(mktemp -d)
git archive 556f4ca8f46bad6338cdabcc92461924941178f4 src | tar -x -C "$baseline"
julia --startup-file=no -t1 --project="$bench_project" benchmark/nuts/compare_native.jl \
    "$baseline" "$bench_project/analytic.json"
python3 benchmark/nuts/summary.py "$bench_project/analytic.json"
```

## Inference with the panel's adapted tuning

`inference.jl` reports sampling time and effective sample sizes for the panel. For each
seed the driver calls WarmupHMC's `completion_warmup_mcmc` and records the whole call
as warm-up time. By default it requests four independent chains with 400 retained
draws each and requires at least three to pass the sampler's admission checks
(`min_completed=3`). The [recorded run](receipts/README.md#inference-on-the-panel-with-its-adapted-tuning)
met this quorum with three admitted chains per seed.

The completion sampler adapts private copies of the density. To recover the centering,
the driver replays only the admitted chains, one at a time, outside both the warm-up
and sampling timers. Each replay calls `adaptive_warmup_mcmc` with a fresh
`adaptive_centering_problem(rk, base, backend; block_means=false)` wrapper and the same random stream
(`Xoshiro(1000seed + i)`, where `i` is the original chain index). The driver stops unless the
replayed draws (`posterior_position`) exactly match the admitted draws. It reads the
centering from the wrapper and the metric, step size and last position from the replay
result. Each arm receives the diagonal of the inverse mass matrix for a diagonal
metric and the dense matrix for a low-rank or reflected metric.

RKM's native NUTS with the DynamicHMC rule, DynamicHMC and AdvancedHMC then each sample
2,000 draws per admitted chain from that position. They share the chain's fixed-centering
density, its value-and-gradient function, its inverse mass and its step size. Before the timed
batches, two transitions per chain are replayed through DynamicHMC and the native driver
with the same momentum, directions and uniforms, and AdvancedHMC takes one leapfrog step
from the same phase point. The run stops unless all three visit the same positions.
Twenty untimed transitions precede each timed batch. The arm order rotates by chain and
seed, and a timing of the gradient alone follows each batch. The timer includes storing
the draws. The receipt records wall time and the CPU time of the Julia thread, which
excludes time descheduled on a shared host. Rank R-hat and bulk and tail effective sample
sizes use every model coordinate and the model's log density, after mapping each chain's
draws back to the frame all chains share. A final profile of each arm counts the samples
taken inside the value-and-gradient call.

The warm-up visits points far from the posterior, so resolve the comparator environment
with the ecosystem's Enzyme line. With registered Enzyme 0.13.221 a warm-up left the
shared density returning nonfinite gradient entries for the four population coefficients
at every later point, while a newly built density was finite at the same points. Enzyme's
dogfood line repairs a reverse BLAS rule that keeps a NaN in an overwritten output's
shadow (`blas_overwritten_output`). Add the exact overlay to the resolve above, with a
clean checkout of the commit BRM's `test/setup_env.jl` pins:

```bash
enzyme=$(mktemp -d)
git clone --no-checkout https://github.com/nsiccha/Enzyme.jl.git "$enzyme"
git -C "$enzyme" checkout --detach b80617bad0ceec1325b5d1bedbc9aabf74bf0093
export RESOLVE_ACCEPTANCE=1
resolve_script "$bench_project" ReactiveKernelMethods "$PWD" \
    "Enzyme=$enzyme=b80617bad0ceec1325b5d1bedbc9aabf74bf0093" > "$bench_project/resolve.jl"
julia --startup-file=no -t1 --project="$bench_project" "$bench_project/resolve.jl"
julia --startup-file=no -t1 --project="$bench_project" benchmark/nuts/inference.jl "$bench_project/inference.json"
(cd benchmark/nuts && python3 inference_summary.py "$bench_project/inference.json")
```

The summary pools the chains of a seed and gives medians with 95% Bayesian bootstrap
intervals across seeds. Ratios are paired by seed.

## Reproduce the JAX panel comparison

```bash
modules=$(mktemp -d)
julia --project=. examples/emit_nuts.jl "$modules"
export PYTHONPATH="$PWD/python:$PWD/test:$modules"
python3 test/blackjax_oracle.py --backend cpu --candidate reactive_nuts_candidate:kernel
python3 benchmark/nuts/panel_jax.py blackjax-panel.json
python3 benchmark/nuts/panel_jax.py candidate-panel.json --factory reactive_nuts_candidate:nuts
python3 benchmark/nuts/panel_work.py panel-work.json
```

The oracle compares a diagonal metric bit for bit. With a dense metric it
compares counts and flags exactly and floats to rounding (`ROUNDING` in the
script), because the generated sampler makes one product with the metric for
the drift where BlackJAX sums two halved ones. On the CPU that gave no
difference in any of the oracle's dense transitions.

The following command checks CUDA agreement in the same way, with GPU autotuning
disabled for both BlackJAX and the generated sampler in the same process.

```bash
XLA_FLAGS=--xla_gpu_autotune_level=0 python3 test/blackjax_oracle.py --backend cuda --candidate reactive_nuts_candidate:kernel
```

With default autotuning, fresh compilations of BlackJAX itself selected
different floating-point reductions and produced different low bits in an
energy or acceptance diagnostic. The timing commands use the device defaults.

That flag is enough for the oracle's analytic targets. The panel's gradient
still differs in its last bits between calls of one compiled function, in about
30 of its 56 coordinates and by at most 1.2e-10 on entries up to 2.7e5. Adding
`--xla_gpu_deterministic_ops=true` makes it repeat bit for bit, also across
fresh processes. Use both flags for a bitwise CUDA comparison on such a model.

The two `panel_jax.py` commands measure a single-chain Float64 executable on the selected JAX device.
The factory accepts the same density, step size, inverse mass and maximum number of
doublings as `blackjax.nuts`. It supplies `init(position)` and `step(key, state)`.
The state exposes `position`; the info exposes `num_integration_steps` and `is_divergent`.
Use the same JAX interpreter and device for both calls. For a GPU timing on the fleet,
use its CUDA interpreter under an exclusive GPU compute token.

For a same-process comparison, append `--pair candidate_module:nuts candidate-panel.json`
to the BlackJAX command with the candidate on `PYTHONPATH`. This alternates which arm runs
first for each seed. Use separate fresh processes for the cold compilation numbers.

The JAX receipt separates tracing and lowering from backend compilation of the single
step, then times its first synchronized execution. Persistent compilation caching is disabled. Each timed batch calls that executable
with prepared keys, carries its state forward and synchronizes all outputs before
stopping the timer. Divide elapsed seconds by total integration steps for seconds per
step. BlackJAX's default velocity Verlet evaluates one gradient per integration step
after initialization. For a candidate, verify its gradient count before interpreting
this ratio as time per gradient.

`panel_work.py` instruments the reverse pass on the same panel in a separate
run. It counts scalar and batched gradient evaluations from four states after
warm-up, including work done for lanes whose logical trajectories have ended.
The timing executable uses the ordinary target.

Run `python3 benchmark/nuts/summary.py <receipt.json>` for the median batch throughput,
its 95% Bayesian bootstrap interval across repeats and pooled work and allocation counts.
For a three-arm Julia receipt it also reports both candidate/reference throughput ratios,
paired by seed. For JAX, pass the candidate receipt first and the matching BlackJAX receipt
second to report the same paired comparison. A ratio above one favors the candidate.

## Speed, profile and start-up of the emitted kernels

These drivers time the emitted kernels beside DynamicHMC, AdvancedHMC and BlackJAX and
say where the time goes. Their receipts of 23 December 2026 (RKM 0.1.91) and the tables
are in `receipts/speed-0.1.91`. Run each on one pinned core with one Julia thread; the
environment needs ReactiveKernelMethods, DynamicHMC, AdvancedHMC, LogDensityProblems and
Profile.

```bash
# Native NUTS on the 8-dimensional Gaussian, the AR(1) target and a 50-dimensional
# Gaussian: the installed package, DynamicHMC, AdvancedHMC and any source tree given as
# Name=<directory holding src/>, in turn seed by seed. Thread CPU time; a partial receipt
# is kept after every target. Name=<tree>=<adapter.jl> loads that tree with another
# adapter than candidate.jl, to measure what an adapter costs.
julia -t1 --project=<env> benchmark/nuts/speed_native.jl native.json 20000 V0189=<tree>
python3 benchmark/nuts/speed_summary.py native.json

# Line profile of the emitted driver on a chain at the harness's settings, 50 dimensions.
# PROFILE_GIVEN_ONLY=1 leaves the installed package out when trees are given. After each
# profile the driver prints the allocations and the time per gradient evaluation for three
# ways of handing over the target: plain functions, a closure that boxes its result, and
# a target that fills the given vector.
julia -t1 --project=<env> benchmark/nuts/profile_native.jl profile V0189=<tree>
python3 benchmark/nuts/profile_summary.py --table profile/*_chain.tsv

# Seconds from process start to a second transition, stage by stage. One case per
# process: nuts, segment, dynamichmc or advancedhmc.
julia -t1 --project=<env> benchmark/nuts/startup_native.jl nuts

# What a first use compiles, summed by the package that owns the compiled method: type
# inference and native code generation of a first JAX text of NUTS (`jax_nuts`), of a
# first transition (`nuts`) or of the warm-up module's text (`warmup_text`). One case
# per process. The timers slow the run down: read the shares.
julia -t1 --project=<env> benchmark/nuts/trace_first_use.jl jax_nuts trace.tsv

# Seconds to build a NUTS method, its program and its JAX text, and a warm-up method with
# its JAX text, in a session that has built each once (the least of five), with a hash
# of each text: for telling whether a change of the builders slows them or changes a text.
julia -t1 --project=<env> benchmark/nuts/time_builders.jl

# JAX: emit the modules (with the seconds each text took), then one transition of 512
# chains in 100 dimensions at depth 8 against BlackJAX, a first warm-up call, and the
# panel with a dense metric. The warm-up has two arms of its own, each in a fresh process:
# `rkm` is `round_quorum` of the module, the round as the module's own operations run it;
# `rkm-lanes` is the round as a fit pays for it, the chain's `run` of the module written
# with `runtime_checks = :checkify`, mapped and compiled as `python/rkm_lanes.py` does.
julia --project=. benchmark/nuts/emit_jax.jl "$modules"
python3 benchmark/nuts/batched_jax.py batched.json --metric dense \
    --factory blackjax:nuts --factory reactive_nuts_candidate:nuts
python3 benchmark/nuts/warmup_round_jax.py warmup_rkm.json --arm rkm --modules "$modules"
python3 benchmark/nuts/warmup_round_jax.py warmup_rkm_lanes.json --arm rkm-lanes --modules "$modules"
python3 benchmark/nuts/warmup_round_jax.py warmup_blackjax.json --arm blackjax
python3 benchmark/nuts/panel_jax.py blackjax.json --metric dense \
    --pair reactive_nuts_candidate:nuts candidate.json
python3 benchmark/nuts/jax_summary.py <directory of receipts>

# Where the trace and compile time of the emitted warm-up round is. The first reads the
# module's text: every `jax.lax.cond` and loop with the values it carries. The second traces
# the round and counts the equations that each function of the module made. The third times
# the round as emitted and with rewrites of its text (a branch as one selection per result,
# each chain running its own count of evaluations again, no runtime check), compares
# their results, and with `--checkify <directory of the module
# written with runtime_checks = :checkify>` maps the chain's `run` as the fit drivers do.
# With `--alternate N` every variant's round runs N more times in turn: on a host under
# load, read the least of those. The last two print a result's table and size the kernels
# of an optimized program. A runtime check's rule for a batch changed in ReactiveKernels
# 0.2.284 (the chains' flags are stored before they are reduced to one, which keeps the
# GPU compiler from joining the check with what computes them): `checkbarrier` gives a
# module emitted before that version the later rule, `checkfused` gives a later module
# the earlier one, and the script refuses the one that does not apply.
python3 benchmark/nuts/warmup_round_branches.py "$modules/warmup.py"
python3 benchmark/nuts/warmup_round_parts.py "$modules" . parts.json
python3 benchmark/nuts/warmup_round_variants.py "$modules" . work variants.json \
    --variants emitted,own,nochecks --checkify "$modules" --calls --alternate 5 --blackjax --optimized hlo
python3 benchmark/nuts/warmup_round_table.py variants.json
python3 benchmark/nuts/hlo_kernels.py hlo/emitted.hlo.txt
```

`profile_native.jl` writes the emitted function's text to a file and loads it from there,
so that the profiler names its lines. `profile_summary.py` assigns each line to a kind of
work by its text; `--check <driver.jl>` prints that assignment for a driver's text.
