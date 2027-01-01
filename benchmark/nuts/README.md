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

### The published comparison

The newest published comparison is [`receipts/speed-0.1.91`](receipts/speed-0.1.91/README.md).
It measured RKM 0.1.91 (`08256d8`) with ReactiveKernels 0.2.242 (`540f2f5`), DynamicHMC 3.6.2
and AdvancedHMC 0.8.8 on Julia 1.10.12. Its drivers and receipts are in commit `f54c8f6a`.
The older comparisons in [the receipts](receipts/README.md) each name their own commits.

Run this from a clone of RKM with Julia 1.10. It writes the environment with those versions
to a scratch directory. The packages under `github` are not in the registry at these
commits, and Julia 1.10 does not read `[sources]`, so each is named here.

```bash
published=$(mktemp -d)
git archive f54c8f6a | tar -x -C "$published"
cat > "$published/environment.jl" <<'JULIA'
using Pkg
github(name, rev) = PackageSpec(url="https://github.com/nsiccha/$name.jl.git", rev=rev)
Pkg.add([
    github("ReactiveKernelMethods", "08256d8b8330322e6f6e5ad21ab2497fd444b37d"),
    github("ReactiveKernels", "540f2f5480588f2c5fc93d566059f3c89d2d6291"),
    github("OutputSignatures", "3c8788e3aaed0a7b2ad2c73181e5af6bbb4e0b3b"),
    github("SpecialFunctions", "34ca7f6c7fd3698bd5db1642f9435124ea8996a1"),
    github("MutatingFunctions", "31ea1909c532e862aa33282159eb37fec378ee9e"),
    github("LogExpFunctions", "e6105c2f6238776e6e78883deea2820479eb267b"),
    github("Treebars", "36a242687ea8c7634c3d89431e7c5b2aba017191"),
    PackageSpec(name="DynamicHMC", version="3.6.2"),
    PackageSpec(name="AdvancedHMC", version="0.8.8"),
    PackageSpec(name="LogDensityProblems"), PackageSpec(name="JSON"),
    PackageSpec(name="PrecompileTools"), PackageSpec(name="RuntimeGeneratedFunctions")])
JULIA
mkdir "$published/env"
julia --startup-file=no --project="$published/env" "$published/environment.jl"
```

The native comparison then runs from that directory:

```bash
cd "$published"
julia --startup-file=no -t1 --project=env benchmark/nuts/speed_native.jl native.json 20000
```

The receipt's arms `V0189` and `Tip` are the source trees of `90a471a` and `dca1fbd`, given
as `Name=<tree>`. The receipt does not record the versions of the other registered packages.

### The comparison on a current commit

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

On 28 December 2026 this resolved with the pins for ReactiveKernels 0.2.417, to AdvancedHMC
0.8.8, DynamicHMC 3.6.2 and WarmupHMC 0.3.63. It is for a current commit only:

- The resolver takes a package that the test project does not pin from today's checkouts, and
  those can need newer versions than an older commit pins. At `08256d8` it is refused, because
  today's StanBlocks needs a newer ReactiveKernels. Use the steps above for that commit.
- At RKM 0.1.92 and 0.1.93 it was refused on 23 December 2026. WarmupHMC 0.3.54, which the test
  project needs, required DocStringExtensions 0.10.2, and no AdvancedHMC up to 0.9.2 accepts
  that. WarmupHMC 0.3.55 dropped the requirement.

To time a Julia candidate alongside the two references, pass its adapter path as the
second argument after the output filename. In the adapter, extend
`initialize(::Val{:Candidate}, rng, target, q, step_size)` to return a transition function
and its initial evaluated state. The function returns the next state, integration step
count and divergence flag. Define `chain_position(state)` for its state type. The driver includes the adapter and measures all three arms
with the same target, settings and seeds. A candidate with an in-place gradient can
benchmark its sampler core separately. The shared out-of-place target includes the cost
of returning a fresh gradient for each cheap-target call.

To compare a change to a previous native driver, use a checkout of a
baseline that takes the environment's ReactiveKernels: its source is loaded
beside the installed package. This runs both native drivers and
both external samplers in one process on the analytic targets. The driver
checks gradient counts, integration steps and divergences against the
baseline seed by seed. The optional final argument sets the timed transitions
per seed for a longer run.

```bash
baseline=$(mktemp -d)
git archive <baseline commit> src | tar -x -C "$baseline"
julia --startup-file=no -t1 --project="$bench_project" benchmark/nuts/compare_native.jl \
    "$baseline" "$bench_project/analytic.json"
python3 benchmark/nuts/summary.py "$bench_project/analytic.json"
```

The [published run of this driver](receipts/README.md#dynamichmc-turning-checks-for-two-singleton-spans)
had the baseline `556f4ca`. That is RKM 0.1.8, which needs ReactiveKernels 0.1.334 and does not
go with today's pins.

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

The warm-up visits points far from the posterior, so the comparator environment needs the
ecosystem's Enzyme line. With registered Enzyme 0.13.221 a warm-up left the
shared density returning nonfinite gradient entries for the four population coefficients
at every later point, while a newly built density was finite at the same points. Enzyme's
dogfood line repairs a reverse BLAS rule that keeps a NaN in an overwritten output's
shadow (`blas_overwritten_output`). `test/Project.toml` pins a commit of that line which has
the repair, so the environment of
[the comparison on a current commit](#the-comparison-on-a-current-commit) needs no overlay:

```bash
julia --startup-file=no -t1 --project="$bench_project" benchmark/nuts/inference.jl "$bench_project/inference.json"
(cd benchmark/nuts && python3 inference_summary.py "$bench_project/inference.json")
```

The recorded run used RKM 0.1.10 (`0445abb`) and Enzyme's dogfood line at `b80617b`.

The summary pools the chains of a seed and gives medians with 95% Bayesian bootstrap
intervals across seeds. Ratios are paired by seed.

## Reproduce the JAX panel comparison

Use the [checkout environment](../../README.md#install) with ReactiveKernelsJAX.
The timing script `emit_jax.jl` also imports JSON. Use an environment with
both, such as the resolved test project, for that script.

```bash
modules=$(mktemp -d)
julia --project=.local-env examples/emit_nuts.jl "$modules"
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
environment needs ReactiveKernelMethods, DynamicHMC, AdvancedHMC, LogDensityProblems, JSON
and Profile. An arm given as `Name=<tree>` needs PrecompileTools and
RuntimeGeneratedFunctions as well. [The published comparison](#the-published-comparison)
says how to get the environment of those receipts.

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
julia --project=test benchmark/nuts/emit_jax.jl "$modules"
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

## Time a round with adaptive centring

Run from the repository root with Julia 1.10 on x86-64 Linux and a Python environment
with JAX. The two commits isolate the change to the between-round step and the reuse of
the target evaluation. Prepare both modules on the CPU.

```bash
set -euo pipefail
export OPENBLAS_NUM_THREADS=1
pair=$(mktemp -d)
for rev in 423a5ac45 ea1ae26c6; do
    mkdir "$pair/$rev"
    git archive "$rev" | tar -x -C "$pair/$rev"
    julia --startup-file=no -t1 "$pair/$rev/test/environment.jl" "$pair/$rev/env"
    julia --startup-file=no -t1 --project="$pair/$rev/env" benchmark/nuts/emit_centring.jl "$pair/$rev/out"
done
old="$pair/423a5ac45/out"
new="$pair/ea1ae26c6/out"
JAX_PLATFORMS=cpu python3 benchmark/nuts/centring_round.py "$old" "$new" "$pair/check.json" \
    --platform cpu --chains 4 --distinct 8 --repetitions 1
```

In the same shell, with an idle GPU and a CUDA build of JAX, run

```bash
python3 benchmark/nuts/centring_round.py "$old" "$new" "$pair/centring.json" \
    --platform gpu --chains 256 --distinct 64 --repetitions 20
```

The driver selects a round with nonempty halos. It repeats quiet chains to fill a batch,
then replaces its last chain with one requesting a change. Check `work` in the JSON for
accepted and rejected moves, halo sizes and evaluations per lane, including unfinished trees.
The driver checks both versions before timing. Counts, flags, validity and stream keys must
match exactly. The largest finite difference divided by `max(1, abs(old))` must be at most
`1e-7`. NaNs and each sign of infinity must match in place. The timings separate lowering,
compilation and first calls from repeated rounds with identical starting states.
