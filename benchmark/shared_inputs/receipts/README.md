# Receipt of the round's seconds with equal arrays passed once

`round_seconds.jsonl` holds the lines that
`benchmark/shared_inputs/round_seconds.py <export> <store> 8 4 60 y` printed on
26 December 2026, in its one run so far. The export is the one that
`examples/panel_export.jl` writes: four terms, 360 observations, 56
coordinates. The batch is 8 fits of it on 4 lanes, 4 chains a fit, 256
evaluations a round; the outcome `y` is shifted for each fit.

**Passing equal arrays once showed no gain in time on this model.** Seconds a
round, as `run_lanes` reports them, in the order of the runs:

| Run | Arm | To the end of the first round | Timed rounds | Median | Least |
|---:|:---|---:|---:|---:|---:|
| 0 | once | 66.156 | 57 | 0.9341 | 0.65203 |
| 1 | stacked | 28.187 | 57 | 0.7565 | 0.64817 |
| 2 | stacked | 0.758 | 59 | 0.72145 | 0.65067 |
| 3 | once | 0.779 | 59 | 0.78772 | 0.65464 |

A run's line in the file lists the 59 rounds after its first. Of an arm's
first run the first two of them are not timed, as the script says.

| Arm | Rounds | Median | Least |
|:---|---:|---:|---:|
| once: an equal array is passed once, the runner as it is | 116 | 0.853685 | 0.65203 |
| stacked: every array has a row for each fit | 116 | 0.730915 | 0.64817 |

The ratio of the medians, stacked over once, is 0.856. Above 1 would be a gain.

- **The least round is the same:** 0.648 to 0.655 s in all four runs.
- **The medians show no gain.** Each run of `once` has a higher median than
  each run of `stacked`. The two runs of `once` differ by more than the two
  arms do, 0.934 and 0.788 s; those of `stacked` gave 0.757 and 0.721 s. A
  round's seconds hold the host's part too (the reads for the quorum, the
  admission, the writing of draws), and the host was under load.
- **What the fits shared is small:** one of the model's two prepared arrays,
  the one of indices, 8,640 bytes, with the inputs
  `_ppl_pw_y_resp_lane_order`, `_ppl_pw_y_resp_lanes_1`,
  `_ppl_pw_y_resp_lanes_2` and `g_level`. The other array, 25,952 bytes a fit,
  holds the outcome and the covariates and is stacked in both arms.
- **The first round** took 66.2 s in the first run of `once` and 28.2 s in the
  first run of `stacked`. Each compiles its round, and the first run of all
  starts the device as well; the lines do not say how the 66.2 s divide. An
  arm's second run takes its kept round: 0.758 and 0.779 s.

The conditions:

- **Host:** `gordito`, a shared AMD Ryzen 9 9950X with 32 threads on 16 cores.
  Its 1-minute load was 57 at the start of the four runs and 75 at their end,
  387 s later, and the run had a quota of 4 CPUs.
- **Card:** an NVIDIA GeForce RTX 5060 Ti with 8 GB. No other compute process
  was on it in any of the 419 samples taken while the run held it, one every
  3 s. JAX ran without preallocation, in a share of 2 GB.
- **Versions:** ReactiveKernelMethods 0.1.96 at `6e93266`; ReactiveKernels
  0.2.267; BayesianRegressionModels 0.3.153; ReactiveKernelsPPL 0.2.138;
  WarmupHMC 0.3.60; Enzyme 0.13.222; Julia 1.10.12 for the export; Python
  3.14.4 with JAX 0.12.2.dev20261224+cd740566d, jaxlib 0.12.2+nsiccha.zeta2
  and NumPy 2.5.5, started with `JAX_PLATFORMS=cuda,cpu`.

Not measured: a model whose shared arrays are large, more fits or lanes than
these, and the device's part of a round alone.
