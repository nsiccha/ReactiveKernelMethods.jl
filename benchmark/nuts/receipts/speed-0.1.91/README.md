# Speed, profile and start-up of the emitted kernels, RKM 0.1.91

Measured on 23 December 2026 on RKM 0.1.91 (`08256d8`, the tree of `a02551b`) with
ReactiveKernels 0.2.242 (`540f2f5`), DynamicHMC 3.6.2, AdvancedHMC 0.8.8, Julia 1.10.12,
JAX 0.12.1 and BlackJAX 1.7.1. `V0189` is RKM 0.1.89 (`90a471a`) and `Tip` the join repair
`dca1fbd`, both loaded from their source trees beside the installed package (`Candidate`).
Every run had one pinned core, one Julia thread and serial BLAS. Both hosts carried other
work, so the ratios are paired, by seed or by call; times of different hosts do not compare.
Absolute paths in the receipts were replaced by `<worktree>` and `<env>`.

The drivers are described in `benchmark/nuts/README.md`; `jobs/` holds the scripts that ran
them.

## `strato2`: AMD EPYC-Milan, 8 threads, load 7 to 12

`native.json`, `native.md`: 9 seeds of 20,000 transitions. Microseconds per transition;
ratios are gradient evaluations per second, paired by seed, with 95 % intervals.

| Target | DynamicHMC | AdvancedHMC | 0.1.89 | 0.1.91 | 0.1.91 / DynamicHMC | 0.1.91 / AdvancedHMC | 0.1.91 / 0.1.89 |
| :-- | --: | --: | --: | --: | --: | --: | --: |
| Gaussian, 8 dimensions | 9.36 | 7.18 | 4.56 | 6.02 | 1.53 [1.50, 1.57] | 1.08 [0.96, 1.21] | 0.76 [0.68, 0.76] |
| AR(1), 5 dimensions | 6.77 | 5.35 | 3.42 | 4.29 | 1.57 [1.24, 1.62] | 1.13 [1.07, 1.20] | 0.76 [0.63, 0.86] |
| Gaussian, 50 dimensions | 20.90 | 17.57 | 11.46 | 13.10 | 1.61 [1.50, 1.70] | 1.25 [1.20, 1.31] | 0.89 [0.85, 0.96] |

`startup-native.txt`: seconds from process start, stage by stage, each case in a fresh
process.

| Stage | RKM NUTS | RKM adaptive segment | DynamicHMC | AdvancedHMC |
| :-- | --: | --: | --: | --: |
| Load the package | 1.8 | 1.6 | 0.6 | 0.3 |
| Build the method | 8.3 | 12.1 | 0.4 | 0.7 |
| `resolve_method` | 3.7 | 5.1 | | |
| `prepare_julia` | 1.6 | 4.6 | | |
| First transition (segment) | 2.2 | 3.1 | 0.6 | 0.4 |
| Process start to the end of the first | 17.6 | 26.6 | 1.6 | 1.4 |

`emit.json`: seconds to generate the JAX text in one fresh Julia process. The first NUTS
module took 68.8 s, the second 1.2 s, the warm-up module 95.7 s and again 0.43 s.

`jax-cpu/`: one XLA thread, float64. `batched_*.json` is one transition of 512 chains in
100 dimensions with every tree at depth 8; both arms ended at the same positions to the
last bit. `cold_*.json` is a fresh process to a first call, `warmup_*.json` a first
warm-up call, `panel_*.json` one chain on the 56-dimensional panel model.

| Receipt | BlackJAX | RKM | RKM / BlackJAX |
| :-- | --: | --: | --: |
| Batched, diagonal metric, ms per call | 182 [156, 199] | 146 [133, 152] | time 0.81 [0.74, 0.89] |
| Batched, dense metric, ms per call | 480 [466, 521] | 554 [519, 619] | time 1.23 [0.99, 1.32] |
| Panel, diagonal metric, µs per leapfrog step | 27.7 [25.1, 35.1] | 35.7 [32.5, 40.1] | steps per second 0.79 [0.75, 0.88] |
| Panel, dense metric, µs per leapfrog step | 23.5 [19.9, 29.1] | 38.9 [30.8, 44.0] | steps per second 0.67 [0.46, 0.73] |
| NUTS, compile, s (diagonal, dense) | 2.23, 2.57 | 2.25, 2.84 | |
| Warm-up, compile, s | 2.83 | 8.42 | |

## `strato2`, second run, load 7 to 13: the comparison's adapter, and three versions profiled

`adapter/native.json`, `adapter/native.md`. Until this day `benchmark/nuts/candidate.jl`
handed the target to the emitted kernel through a closure that assigned to `value` and
`gradient`, two variables of its enclosing function. Julia boxed both: every gradient
evaluation put one number on the heap and the closure's result had no known type.
DynamicHMC and AdvancedHMC do not pass through this adapter. The native speed table of
the first run above and that of `gordito/repair` below were measured through it. The
profiles were not: their driver hands the target over through plain functions.

In this run `Candidate` is the installed 0.1.91 through the adapter as it was
(`git show a02551b:benchmark/nuts/candidate.jl`). `Fixed0191` and `FixedTip` are the
source trees of 0.1.91 and of `dca1fbd` through the adapter as it is now. 9 seeds of
20,000 transitions, all arms in one process.

```bash
OUT=speed-out/adapter PROFILE_TREES='V0189=<tree of 0.1.89> Tip=<tree of dca1fbd>' \
TREES='Fixed0191=<tree of 0.1.91>=<adapter> FixedTip=<tree of dca1fbd>=<adapter>' \
    bash jobs/job_repair.sh <env> "paired profile"
```

| Target | DynamicHMC | AdvancedHMC | 0.1.91, old adapter | 0.1.91 | `dca1fbd` |
| :-- | --: | --: | --: | --: | --: |
| Gaussian, 8 dimensions, µs per transition | 12.98 | 10.31 | 6.40 | 5.18 | 4.85 |
| AR(1), 5 dimensions, µs per transition | 8.59 | 6.90 | 5.30 | 4.17 | 3.45 |
| Gaussian, 50 dimensions, µs per transition | 35.06 | 33.39 | 15.69 | 14.24 | 13.26 |
| Allocations per transition (same order of targets) | 251.3, 197.3, 258.0 | 166.0, 138.6, 170.0 | 29.3, 23.3, 30.0 | 14.6, 11.6, 15.0 | 14.6, 11.6, 15.0 |

Gradient evaluations per second as ratios, paired by seed, with 95 % intervals. All but
the first column use the adapter as it is now.

| Target | Corrected / old adapter | 0.1.91 / DynamicHMC | 0.1.91 / AdvancedHMC | `dca1fbd` / 0.1.91 | `dca1fbd` / DynamicHMC | `dca1fbd` / AdvancedHMC |
| :-- | --: | --: | --: | --: | --: | --: |
| Gaussian, 8 dimensions | 1.28 [1.11, 1.43] | 2.51 [2.35, 2.74] | 1.87 [1.71, 2.01] | 1.06 [0.96, 1.20] | 2.79 [2.42, 2.93] | 1.99 [1.81, 2.11] |
| AR(1), 5 dimensions | 1.48 [1.17, 1.60] | 2.17 [1.95, 2.39] | 1.55 [1.33, 1.66] | 1.14 [1.05, 1.35] | 2.56 [2.27, 2.73] | 1.72 [1.61, 2.02] |
| Gaussian, 50 dimensions | 1.10 [1.03, 1.22] | 2.50 [2.31, 2.59] | 2.17 [2.11, 2.28] | 1.03 [1.00, 1.16] | 2.64 [2.50, 2.72] | 2.29 [2.21, 2.45] |

- The old adapter cost 89 [45, 143], 146 [60, 194] and 97 [26, 200] ns per gradient
  evaluation. What is left is one allocation per gradient evaluation: the target's new
  gradient vector, which all three samplers pay for.
- Through the old adapter 0.1.91 stood at 2.03, 1.60 and 2.20 against DynamicHMC in this
  run, and at 1.53, 1.57 and 1.61 in the first run at a lower load. The reference samplers
  allocate 11 to 17 times as often and lose more on a busy machine, so the ratio to them
  depends on the load. The first column does not: both arms are the same sampler.
- One prepared transition with a destination-filling target allocates 0 bytes in the
  installed 0.1.91, in its source tree and in `dca1fbd`, under both rules. The `Bytes`
  columns of `native.md` of the first run and of `gordito/repair/native.md` (1,136 to
  3,312) were measured through a call that did not know the types of the inputs; they are
  the benchmark's copies of the inputs, not the transition's. `speed_native.jl` now
  measures through a typed call.
- That transition's fastest time under DynamicHMC's rule: 9.06 µs (installed 0.1.91),
  9.24 µs (its source tree), 7.67 µs (`dca1fbd`); under BlackJAX's rule 6.71, 6.67 and
  6.61 µs. Loading a version from its source tree does not change its speed.

`adapter/profile/*.tsv`, `adapter/profile_chain.log`: the line profile of the three
versions on the chain at the harness's settings, 50 dimensions, and the allocation count.
Nanoseconds per gradient evaluation (share). 0.1.91 was profiled while the load was
highest (its chain took 20.1 µs per transition there, 14.2 in the paired run), so compare
shares between the columns, not nanoseconds.

| Kind of work | V0189 | Candidate | Tip |
|---|---:|---:|---:|
| gradient call (the target, and the copy of its gradient into the workspace) | 242 (26 %) | 222 (17 %) | 215 (25 %) |
| turn tests: velocities, sums and dot products | 247 (27 %) | 419 (31 %) | 189 (22 %) |
| **stores and copies** | 150 (16 %) | 243 (18 %) | 171 (20 %) |
| turn tests: reading and storing the runs that wait | 126 (14 %) | 209 (16 %) | 145 (17 %) |
| copies of states (the tree's ends, candidate, proposal, results) | 23 (3 %) | 34 (3 %) | 26 (3 %) |
| **rest** | 288 (31 %) | 456 (34 %) | 272 (32 %) |
| random numbers | 32 (3 %) | 46 (3 %) | 29 (3 %) |
| leapfrog and energy arithmetic | 180 (19 %) | 267 (20 %) | 167 (20 %) |
| weights and choosing the candidate | 44 (5 %) | 64 (5 %) | 39 (5 %) |
| loop control, counters and scalars | 13 (1 %) | 20 (1 %) | 11 (1 %) |
| outside the emitted function (the loop around it, key, inputs) | 19 (2 %) | 59 (4 %) | 26 (3 %) |
| **all, ns per gradient evaluation** | 926 | 1340 | 848 |

The same chain with the target handed over in three ways, fastest of 5 rounds of 20,000
transitions, ns per gradient evaluation (allocations per gradient evaluation):

| Version | Plain functions (1) | The boxing closure (2) | Destination-filling target (0) |
| :-- | --: | --: | --: |
| 0.1.89 | 867 | 870 | 689 |
| 0.1.91 | 1061 | 1146 | 795 |
| `dca1fbd` | 918 | 913 | 667 |

This smaller check finds the closure's cost for 0.1.91 (86 ns) and none for the other
two versions. The paired run above is the evidence for the size; the disagreement is not
explained.

## `gordito`: AMD Ryzen 9 9950X, 32 threads, load 42 to 47

`repair/native.json`, `repair/native.md`: the join repair beside 0.1.89, 0.1.91 and the
reference samplers in one process, 9 seeds of 20,000 transitions.

| Target | DynamicHMC | AdvancedHMC | 0.1.89 | 0.1.91 | `dca1fbd` | `dca1fbd` / 0.1.89 | 0.1.91 / 0.1.89 |
| :-- | --: | --: | --: | --: | --: | --: | --: |
| Gaussian, 8 dimensions | 19.72 | 14.69 | 5.95 | 6.96 | 5.76 | 1.06 [0.88, 1.20] | 0.87 [0.81, 0.93] |
| AR(1), 5 dimensions | 15.19 | 9.92 | 4.70 | 5.54 | 4.86 | 0.95 [0.86, 1.05] | 0.86 [0.76, 0.89] |
| Gaussian, 50 dimensions | 63.26 | 49.30 | 14.63 | 16.09 | 14.63 | 0.95 [0.89, 1.03] | 0.94 [0.76, 1.24] |

`profile/*_chain.tsv`: samples per line of the emitted driver on a chain at the harness's
settings, 50 dimensions, 15 gradient evaluations per transition. Nanoseconds per gradient
evaluation (share), from `profile_summary.py --table`.

| Kind of work | V0189 | Candidate |
|---|---:|---:|
| gradient call (the target, and the copy of its gradient into the workspace) | 269 (38 %) | 286 (35 %) |
| turn tests: velocities, sums and dot products | 141 (20 %) | 179 (22 %) |
| **stores and copies** | 109 (16 %) | 147 (18 %) |
| turn tests: reading and storing the runs that wait | 92 (13 %) | 124 (15 %) |
| copies of states (the tree's ends, candidate, proposal, results) | 17 (2 %) | 23 (3 %) |
| **rest** | 186 (26 %) | 207 (25 %) |
| random numbers | 19 (3 %) | 19 (2 %) |
| leapfrog and energy arithmetic | 117 (17 %) | 128 (16 %) |
| weights and choosing the candidate | 32 (5 %) | 33 (4 %) |
| loop control, counters and scalars | 8 (1 %) | 10 (1 %) |
| outside the emitted function (the loop around it, key, inputs) | 10 (1 %) | 18 (2 %) |
| **all, ns per gradient evaluation** | 706 | 819 |

`jax-gpu/*.json`: the JAX arms on the card (NVIDIA GeForce RTX 5060 Ti, 8 GB), alone in
the exclusive timing slot, while the host's load was 49 to 62. One transition of 512
chains in 100 dimensions at depth 8 (130,560 leapfrog steps per call), Float64, 2 rounds
of 20 calls, ms per call with 95 % intervals. Both arms return the same values to the
last bit.

| Receipt | BlackJAX | RKM | RKM / BlackJAX time, paired by call |
| :-- | --: | --: | --: |
| Diagonal metric, default autotuning | 24.13 [23.82, 24.96] | 23.53 [23.29, 24.00] | 0.98 [0.95, 0.98] |
| Dense metric, default autotuning | 82.02 [80.02, 85.33] | 67.91 [66.93, 69.03] | 0.83 [0.80, 0.85] |
| Diagonal metric, `--xla_gpu_autotune_level=0` | 25.02 [24.20, 25.83] | 23.17 [22.77, 23.84] | 0.95 [0.93, 0.97] |
| Dense metric, `--xla_gpu_autotune_level=0` | 85.29 [79.91, 87.47] | 71.40 [68.62, 74.85] | 0.85 [0.84, 0.86] |

A fresh process to a first call, seconds:

| Stage | BlackJAX | RKM |
| :-- | --: | --: |
| NUTS, compile (diagonal, dense) | 2.47, 73.39 | 2.56, 56.36 |
| NUTS, first call (diagonal, dense) | 0.035, 0.155 | 0.036, 0.097 |
| Warm-up, trace and lower | 0.44 | 1.84 |
| Warm-up, compile | 5.19 | 28.73 |
| Warm-up, first call (gradient evaluations) | 0.724 (208,102) | 0.427 (127,212) |

- The harness's own timing (`panel_jax.py`) sets no XLA option, so it runs with default
  autotuning. Switching autotuning off changes neither arm by more than 5 %.
- The fixed dense bundles and the judging also set
  `xla_gpu_exclude_nondeterministic_ops` (`python/rkm_jax.py`, `compiler_options`). That
  setting was not timed here.
- The two warm-up calls do different work, so their times are not a ratio. Before its
  first call the RKM arm spent 62 s on the module, the 512 states and the start of the
  round; that stage builds the states one chain at a time and compiles a function of its
  own, in this driver's way.
- The single-chain panel on the card was not reached: the lane's 600 s ended first.

## Not measured

The single-chain panel on the GPU, the GPU arms with the determinism options, the BRM
panel with Enzyme, the steady speed of a warm-up, and each native version in a process of
its own.
