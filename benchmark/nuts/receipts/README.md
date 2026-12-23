# NUTS timing receipts

The CPU runs used a shared AMD Ryzen 9 9950X host. Each timing comparison
used nine batches with matched seeds. The intervals below describe variation
across those batches on this machine.

## Inference on the panel with its adapted tuning

RKM 0.1.10 at `0445abb` ran with ReactiveKernels 0.1.347 (`193c998`),
BayesianRegressionModels 0.2.344, WarmupHMC 0.3.14, DynamicHMC 3.6.2, AdvancedHMC 0.8.8
and Enzyme's dogfood line at `b80617b` with libEnzyme `5639cd2f`, on one Julia and BLAS
thread while the host carried a load of about 40. For each of the seeds 51 to 59,
the driver requested four chains with a quorum of three. WarmupHMC's completion sampler
started all four for seed 51 and excluded chain 3 as stuck. For seeds 52 to 59 it
started only three. Each seed contributed three admitted chains. With each chain's
centering, metric and step size fixed, every arm sampled 2,000 draws per chain with the same
value-and-gradient function. 24 chains ended with a diagonal metric and 3 with WarmupHMC's
reflected metric, passed as a dense inverse mass matrix. Step sizes were 0.26 to 0.50 and
the mean centering 0.64 to 0.99. On 54 replayed transitions RKM's native driver and
DynamicHMC visited the same positions to a relative 3.8e-13, and AdvancedHMC's first
leapfrog step matched to 8.9e-16.

The values are medians over the nine seeds with 95% Bayesian bootstrap intervals. A seed
pools its three chains, 6,000 draws per arm. Effective sample sizes cover the 56 model
coordinates and the log density.

| | RKM | DynamicHMC | AdvancedHMC |
|---|---:|---:|---:|
| Gradients per draw | 10.6 [8.6, 12.5] | 10.6 [8.6, 12.6] | 14.7 [10.8, 20.2] |
| CPU µs per gradient | 21.7 [21.4, 22.3] | 23.6 [23.2, 25.1] | 22.6 [21.9, 23.7] |
| Minimum bulk ESS | 2,620 [1,190, 3,660] | 2,710 [1,310, 3,850] | 3,240 [1,740, 3,910] |
| Minimum bulk ESS per CPU second | 1,840 [890, 3,560] | 1,490 [910, 3,060] | 1,310 [600, 2,600] |
| Median bulk ESS per CPU second | 4,240 [2,850, 5,730] | 3,960 [2,680, 5,090] | 2,630 [2,050, 4,300] |
| Profile samples inside the gradient | 96% | 83% | 88% |
| Largest rank R-hat | 1.004 | 1.004 | 1.004 |
| Divergences in 54,000 draws | 0 | 0 | 0 |

| Paired by seed | RKM / DynamicHMC | RKM / AdvancedHMC |
|---|---:|---:|
| Gradients per CPU second | 1.08 [1.04, 1.16] | 1.04 [0.98, 1.13] |
| Draws per gradient | 1.00 [1.00, 1.01] | 1.41 [1.22, 1.60] |
| Minimum bulk ESS per CPU second | 1.04 [0.95, 1.19] | 1.37 [1.01, 1.51] |
| Median bulk ESS per CPU second | 1.07 [1.02, 1.16] | 1.42 [1.31, 1.74] |

The gradient alone took 17 to 19 µs of CPU time and allocated 27,296 bytes. The full
completion call took 3.1 CPU seconds [2.1, 4.2] per seed, excluding replay. The three
admitted chains, with 400 retained draws each, accounted for 46,700 gradients
[31,100, 67,400]. Including warm-up, reaching a minimum bulk ESS of 1,000 took
3.87, 3.88 and 4.12 CPU seconds with RKM, DynamicHMC and AdvancedHMC, respectively.
In a new process, model construction and the first gradient took 214 seconds, and
the first warm-up with the compilation of the three samplers 159 seconds.
Pooled posterior means of the arms and of WarmupHMC's own draws differed by at most 3.7
standard errors over 513 comparisons per pair. [Receipt](inference/panel.json) ·
[Reproduction instructions](../README.md#inference-with-the-panels-adapted-tuning)

## Complete native transition

With ReactiveKernels `da66d2e` (0.1.334), all 16 combinations of Julia
Float32/Float64, diagonal/dense metric, stopping rule and recording mode
allocated zero bytes after warming. Each transition evaluated its
destination-filling Gaussian oracle 15 times for 15 leaves. All 19 summary
outputs, or all 23 outputs with recording, matched the interpreter exactly.
The dense fixture has nonzero off-diagonal entries. Preparation and first
call are measured separately in the [raw output](rk334/workspace.txt).
Run `julia --project=. benchmark/nuts/workspace.jl` to repeat the check.

## DynamicHMC turning checks for two singleton spans

When both children contain one state, the full-span and both cross-span tests
have identical endpoints and momentum sums. Candidate `7e4f9bc` evaluated
the common criterion once. Baseline `9090d7b` evaluated it three times.
The four-arm comparison used the same out-of-place gradient, nine matched
seeds, 20,000 transitions per seed and arm, and one Julia and BLAS thread on
logical CPU 15. Rates count actual gradient calls. Intervals are paired 95%
Bayesian-bootstrap intervals for the median throughput ratio.

| Target | Candidate, million calls/s | Candidate / native baseline | Candidate / DynamicHMC | Candidate / AdvancedHMC |
|---|---:|---:|---:|---:|
| 8D Gaussian | 2.99 | 1.11 [1.01, 1.17] | 1.98 [1.66, 2.06] | 1.45 [1.30, 1.55] |
| 5D AR(1) | 2.89 | 1.10 [1.04, 1.19] | 2.13 [1.85, 2.29] | 1.41 [1.30, 1.51] |

Both native drivers made exactly one gradient call per leaf and agreed on
the work for every seed. All four arms had zero divergences. To reproduce,
use `9090d7b` as the baseline in the four-arm comparison and pass `20000`
as the final argument. [Raw measurements](singleton-joins/long.json) ·
[Comparison instructions](../README.md#reproduce-the-julia-comparison)

## Short-vector publication on the 0.1.8 sampler

The four arms used the same out-of-place gradient on logical CPU 15 with
one Julia thread and one BLAS thread. The native baseline was `556f4ca`,
the candidate was `55b6502`, and both used ReactiveKernels 0.1.334.
The rates are actual gradient calls per second. Each ratio is the median
of nine within-seed ratios with its 95% Bayesian bootstrap interval.

| Target | Transitions per seed | Candidate, million calls/s | Candidate / native baseline | Candidate / DynamicHMC | Candidate / AdvancedHMC |
|---|---:|---:|---:|---:|---:|
| 8D Gaussian | 2,000 | 2.44 | 1.12 [0.75, 1.15] | 2.06 [1.51, 2.57] | 1.43 [0.95, 1.69] |
| 5D AR(1) | 2,000 | 2.80 | 1.14 [1.05, 1.29] | 1.75 [1.59, 1.92] | 1.42 [0.99, 1.84] |
| 8D Gaussian | 20,000 | 2.49 | 1.10 [1.00, 1.13] | 1.84 [1.60, 1.99] | 1.24 [1.16, 1.38] |
| 5D AR(1) | 20,000 | 3.12 | 1.07 [0.96, 1.15] | 1.77 [1.59, 1.94] | 1.26 [1.19, 1.38] |

All four arms had zero divergences. The two native drivers recorded identical
gradient-call and integration-step counts for every seed. Over the longer batches
the candidate made 2,634,140 calls on the Gaussian and 2,094,720 on AR(1),
one call per leaf. Both longer candidate-to-baseline intervals include 1
(the unrounded Gaussian lower limit is 0.997). The twofold target against
AdvancedHMC remains open on both problems. The timing receipts include all
seeds, reference counts and sampler allocations with the allocating gradient.
[2,000-transition batches](short-vectors/standard.json) · [Long batches](short-vectors/long.json) · [Reproduction instructions](../README.md#reproduce-the-julia-comparison)

## Matched native timing on the final dependency pin

RKM `3bdfef0` with RK `da66d2e`, DynamicHMC 3.6.2 and AdvancedHMC 0.8.8
ran on logical CPU 15 with the same out-of-place gradient. Ratios are paired
by seed and measure actual gradient evaluations per second. Times are median
microseconds per transition. Brackets give 95% Bayesian bootstrap intervals.

| Target | RKM µs | DynamicHMC µs | AdvancedHMC µs | RKM / DynamicHMC throughput | RKM / AdvancedHMC throughput |
|---|---:|---:|---:|---:|---:|
| 8D Gaussian | 5.07 | 10.84 | 8.49 | 2.36 [1.78, 2.51] | 1.63 [1.43, 1.88] |
| 5D AR(1) | 5.47 | 7.41 | 5.99 | 1.35 [1.21, 1.49] | 1.01 [0.95, 1.08] |
| 56D BRM panel | 318.25 | 338.89 | 443.54 | 0.99 [0.97, 1.13] | 1.03 [0.93, 1.16] |

Each arm completed 18,000 transitions on each cheap target and 1,152 on the
panel with zero divergences. On the panel RKM, DynamicHMC and AdvancedHMC
made 24,424, 24,776 and 32,040 target calls respectively. RKM made one
call per integration step. The panel's density and all 56 gradient coordinates
matched the stored checkpoint exactly. [Final native timing samples](rk334/julia.json)

## Earlier indexed native comparison on RK 0.1.333

RKM `f3bd46a04d09226625b69745f1e82e285feb4ccd` used ReactiveKernels 0.1.333 at `453b61cbb5de98ff4e71f0bfe89957a20e5a287f`, Julia 1.10.12, DynamicHMC 3.6.2 and AdvancedHMC 0.8.8. All three arms ran on logical CPU 15 with one Julia thread, one BLAS thread and Float64 values. The panel used BayesianRegressionModels 0.2.340 and Enzyme 0.13.221. Its density and all 56 gradient coordinates matched the native checkpoint exactly.

Throughput is the median of nine batches in thousands of **actual gradient calls per second**. Ratios are medians of the nine within-seed ratios. Brackets give 95% Bayesian bootstrap intervals for those medians. Each arm ran 18,000 transitions per toy and 1,152 on the panel, with zero divergences.

| Target | Candidate | DynamicHMC | AdvancedHMC | Candidate / DynamicHMC | Candidate / AdvancedHMC |
| --- | ---: | ---: | ---: | ---: | ---: |
| Gaussian | 2,924 | 1,188 | 1,774 | 2.25 [1.76, 2.51] | 1.61 [1.38, 1.87] |
| AR(1) | 3,421 | 2,138 | 2,972 | 1.52 [1.32, 1.71] | 1.13 [0.80, 1.38] |
| BRM panel | 67.6 | 61.6 | 62.4 | 1.07 [0.97, 1.24] | 1.08 [0.97, 1.19] |

Mean Julia heap allocations per transition include the shared gradient function. The candidate recorded two allocations per analytic gradient plus two allocations per timed batch. One of the two per gradient was the adapter's and not the gradient function's: `candidate.jl` boxed two variables until 23 December 2026, which also cost the candidate time in every comparison of this file ([measured](speed-0.1.91/README.md)). Its Gaussian, AR(1) and panel bytes per transition were 2,106, 1,309 and 579,053, respectively. The raw gradients and integration steps are stored separately. On the panel the candidate counted 24,424 calls, DynamicHMC 24,776 and AdvancedHMC 32,040. AdvancedHMC made one extra target call per transition beyond its 30,888 integration steps. [Native samples](indexed/julia.json)

| Target | Candidate | DynamicHMC | AdvancedHMC |
| --- | ---: | ---: | ---: |
| Gaussian | 29.3 | 251.2 | 165.8 |
| AR(1) | 23.4 | 195.6 | 138.7 |
| BRM panel | 4,197.9 | 4,586.7 | 5,751.2 |

## Indexed JAX panel comparison

The emitted program and BlackJAX 1.7.1 took exactly the same number of steps for each seed on each device. Each arm completed 1,152 scalar transitions, 19,912 integration steps and zero divergences. A separate target-call probe on four warmed chains with 7, 31, 15 and 15 steps measured 68 calls for scalar execution in each implementation. Batching all four with `vmap` measured 124 calls in each. The table reports steady single-chain time per step, including dispatch and synchronization, with the paired candidate/BlackJAX throughput ratio. The CPU token allowed a single CPU of execution on a shared host.

| Device and run order | Candidate | BlackJAX | Paired throughput ratio [95% interval] |
| --- | ---: | ---: | ---: |
| CPU 31, separate processes | 23.55 µs | 21.20 µs | 0.890 [0.812, 0.934] |
| CPU 15, alternating by seed in one process | 31.71 µs | 26.15 µs | 0.870 [0.684, 0.954] |
| RTX 5060 Ti, exclusive, separate processes | 5.582 ms | 5.626 ms | 1.01 [0.999, 1.03] |

Both arms in the alternating CPU run used 97.4% as much process CPU time as timed wall time. The exclusive GPU reservation ran from 00:41:21 to 00:45:46 UTC on 2026-11-20. Both receipts record GPU sharing disabled. The independent GPU smoke lane had no active lock at the start and its grants log stayed byte-identical until the end. These timings used JAX `0.12.0.1.dev20261116+a67d713e1`, jaxlib 0.12.0.1 and Float64. The maximum absolute checkpoint gradient discrepancy was 5.82e-11 on CPU. On CUDA it was 8.73e-11 in the BlackJAX process and 1.16e-10 in the candidate's: the panel gradient's last bits differ from call to call there unless `--xla_gpu_deterministic_ops=true` is set, as described in the benchmark README.

The CUDA runs of 20 November 2026 were clients of a shared NVIDIA MPS daemon, which could return wrong values while another GPU run was active. The timing run held the card alone. The BlackJAX oracle, the injected-trajectory replay, the standard sampler checks and the target-call counts were repeated on 21 November 2026 without MPS, with the same results.

Fresh-process startup times below measure the first transition after sampler initialization and with persistent compilation caching disabled.

| Device | Arm | Trace and lower | Backend compile | First synchronized execution |
| --- | --- | ---: | ---: | ---: |
| CPU | Candidate | 0.587 s | 1.733 s | 1.02 ms |
| CPU | BlackJAX | 1.257 s | 1.812 s | 1.25 ms |
| CUDA | Candidate | 0.643 s | 4.207 s | 49.76 ms |
| CUDA | BlackJAX | 1.206 s | 3.876 s | 48.61 ms |

The indexed diagonal Float64 module was emitted at `3d2d8e5`. The benchmark factory and both Python binding files were byte-identical at the native tip `f3bd46a`. The subsequent narrow-index change at `696442f` produced byte-identical panel StableHLO on CPU (`a810b74b107ad0a490babafa10b4a6247b0aa84495fd1413537bda954bf2411a`) and CUDA (`310daba83a1a609bf22eb4a044b6ddd8e6f46d28a3fa0226e2db7432ad7bb1b1`).

## Source revisions

| Files | RKM source revision | Emitted diagonal Float64 module SHA-256 |
| --- | --- | --- |
| `early/{blackjax,candidate-jax}-cpu.json` | `a033cc8c58b39c8c28b60083baf780fca70fc5e3` | `7ebbf91d4028ad26b739e8dddf3828acf21f399d75beeab7d27e34ca790a7b85` |
| `{blackjax,candidate-jax}-cpu.json` | `89081302457a794cdf252af906f0ff2c3ce5b25d` | `cc13d08889bc0e10838df39dab82c67a1e2b0e1e755b26b90bce28ba6e59b282` |
| `indexed/{blackjax,candidate-jax}-{cpu,cpu-alternating,cuda}.json` | `3d2d8e56151ffc5e9bf6069305b43c4fe389802d` | `ea06a62c026218e59883a5a53319cd71a9f97d4ed3cb8767e77a445226ad882c` |

`julia-references.json` compares the two native reference samplers on the three targets. The panel receipt includes its package versions and export digest.

`early/julia-621762a.json` is the three-arm native comparison before indexed storage and caller-side allocation changes. It used RKM `621762a6739670ca68fd71469245eaa37067800e` with ReactiveKernels 0.1.332 at `660b37e2918e9b522dd38f2b5c02379e76e2d97e`. These first Julia runs carried the shared heap between arms, including outstanding garbage from setup.
