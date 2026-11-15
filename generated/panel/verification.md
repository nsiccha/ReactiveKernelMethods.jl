# Panel verification

The first CUDA sampling run on 2026-11-15 **failed acceptance**. The criterion
is maximum rank R-hat at most 1.02 for both fixed seeds 51 and 52, across all
56 coordinates and all four chains, with 400 retained draws per chain.

| Schedule | Seed | Max rank R-hat | Min bulk ESS | Min tail ESS | Sampling divergences |
|---|---:|---:|---:|---:|---:|
| Four 100-step centering windows, then 100-step terminal tuning | 51 | 1.5942273 | 6.8225 | 11.0306 | 0 |
| Same | 52 | 1.0094047 | 1677.0865 | 810.3364 | 0 |

Warmup divergences by chain were `[51, 41, 42, 54]` and `[37, 49, 46, 35]`.
All diagnostics were finite. In seed 51, the fourth chain was still drifting
during retained sampling; zero sampling divergences did not establish
convergence. All chains and coordinates remain in the diagnostics.

The uncentered comparison (`--windows 0 --initial-control 0`) failed during
JAX tracing before sampling: the recording kernel tried to index an empty
control-history buffer. Commit `160a45a` guards that operation by the static
buffer shape and regenerates the method. Verification passed 118 native
assertions and the CUDA suite, including zero windows, zero draws, batched
JIT and two actual BlackJAX regression seeds.

The next experiment, selected after inspecting the failure, uses eight
100-step online centering windows followed by 100 terminal tuning steps.
Both seeds, all chains and coordinates, 400 retained draws, and the 1.02
criterion are unchanged. No controls from the first run are reused. Results
are pending. The original uncentered comparison retains its 100-step linear
tuning schedule, so it is not an equal-compute comparison.

## Provenance

The first run used implementation `d7b41a4`, JAX/jaxlib 0.12.0.1 and
BlackJAX 1.7.1 on CUDA. The model, centering map, data and checkpoint have not
changed. Original method SHA256:
`2ec48ef355c8ae020fad5e2e26459004f56472a2146f9badf54609c4dcf84df1`.

Draw hashes (raw float64 in draw × chain × coordinate order):

- Seed 51: `61f56add2dcb9051ad99058907c284501f7326af2cf69b871d4756c15896173d`.
- Seed 52: `d15ec0d18df94a732e4e778e4cd58b1fe120878e2388a7716a804f248f6160b0`.

The private KB evidence bundle preserves both seeds' draws and controls,
full diagnostics and provenance, the original emitted panel and logs:
`dcbf98fad6f71ebf93c3c2b44a918b13d0160e375392de93a77c21b12bd21243.zip`.
KB brief `19joqso` links it; implementation experiment `0oepk8a` records the
next schedule before its run. The main runner exited 1 after completing the
adapted seeds and encountering the uncentered tracing error. The independent
Julia diagnostics job exited 0.

Native reference environments, initialization and completion differ from
this JAX run, as recorded in `reference.json` and the root README. Neither
the passing seed nor the separate native/CUDA checkpoint agreement establishes
overall sampling acceptance.
