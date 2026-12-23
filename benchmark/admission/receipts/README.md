# Admission timing receipts

`Float64.jsonl` holds the lines that `benchmark/admission/admit_time.jl`
printed with its default arguments (one fit per batch, 20 calls, `Float64`) on
23 December 2026. `ADMISSION_DEVICE = "cpu"` in `python/rkm_lanes.py` rests on
them.

A call is what `settle_quorums` pays once per round: the inputs go from the
host to the device, the program runs, the verdicts come back. The medians of
20 calls in milliseconds, after a first call that compiles:

| Chains | Card, healthy | Card, collapsed | CPU, healthy | CPU, collapsed | Card over CPU |
|---:|---:|---:|---:|---:|---:|
| 4 | 2.00 | 4.33 | 0.39 | 0.36 | 5.2 and 12 |
| 64 | 10.98 | 10.90 | 1.06 | 0.38 | 10 and 29 |
| 1,024 | 58.5 | 71.9 | 3.38 | 4.09 | 17 and 18 |

By the fastest of the 20 calls the CPU is 3 to 24 times faster. The first call
took 2.4 to 2.9 s on the card and 2.1 to 2.3 s on the CPU. In every set the
step-size verdicts left out the chains the script expects: two in `collapsed`,
none in `healthy`.

The conditions:

- **Host:** `gordito`, a shared AMD Ryzen 9 9950X with 32 threads on 16 cores.
  Its 1-minute load was 37 to 39 during the 106 s of the timing, and the run
  had a quota of 4 CPUs.
- **Card:** an NVIDIA GeForce RTX 5060 Ti with 8 GB, held by this run alone,
  without preallocation.
- **Versions:** ReactiveKernelMethods at `014affe`, the candidate of 0.1.93,
  where `ADMISSION_DEVICE` was still `None`; ReactiveKernels 0.2.261
  (`0a10060`); MutatingFunctions 0.1.12 (`79aec33`); Julia 1.10.12; Python
  3.14.4 with JAX 0.12.1 (`nsiccha/jax@d8e9d3c`), jaxlib 0.12.1 and NumPy
  2.5.5, started with `JAX_PLATFORMS=cuda,cpu`.

Not measured: a batch of more than one fit, and `Float32`.
