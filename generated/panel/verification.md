# Panel verification

The criterion is maximum rank R-hat at most 1.02 for both fixed seeds 51 and
52, across all 56 coordinates and all four chains, with 400 retained draws per
chain. It was fixed before any JAX panel result existed.

**Result: met with eight online centering windows (2026-11-16); not met with
four (2026-11-15).** The eight-window schedule was chosen after inspecting the
four-window failure, so it is a tuned schedule, not an independent validation.
Both runs are kept below.

| Schedule | Seed | Max rank R-hat | Min bulk ESS | Min tail ESS | Sampling divergences | Criterion |
|---|---:|---:|---:|---:|---:|---|
| Eight 100-step centering windows, then 100-step terminal tuning | 51 | 1.011 | 437 | 467 | 0 | met |
| Same | 52 | 1.007 | 1660 | 901 | 0 | met |
| Four 100-step centering windows, then 100-step terminal tuning | 51 | 1.594 | 6.8 | 11 | 0 | **not met** |
| Same | 52 | 1.009 | 1677 | 810 | 0 | met |
| Uncentered comparison: no windows, control 0, 100-step terminal tuning | 51 | 2.829 | 4.7 | 11 | 8 | not applied |
| Same | 52 | 2.450 | 5.0 | 11 | 1 | not applied |

All diagnostics were finite. Every chain and coordinate is in every row; none
was dropped.

## Eight windows (accepted schedule)

Warm-up divergences by chain were `[60, 53, 54, 109]` for seed 51 and
`[42, 56, 54, 53]` for seed 52, out of 900 warm-up transitions per chain.
Sampling took 3,807 s for seed 51 and 533 s for seed 52 on CUDA, after 29 s of
compilation.

The fourth chain of seed 51 is the one that failed with four windows. With
eight windows its retained draws agree with the other three chains, but it
still ends on different controls: 11 of its 48 cells are below 0.8 (minimum
0), while every cell of the other seven chains is at least 0.9. Its bulk ESS
is what makes seed 51's minimum (437) lower than seed 52's (1660). Controls
are chosen per chain, so differing controls do not by themselves indicate a
problem; the model-frame draws are what the criterion checks.

## Four windows (first run, failed)

Warm-up divergences by chain were `[51, 41, 42, 54]` and `[37, 49, 46, 35]`.
In seed 51 the fourth chain was still drifting during retained sampling; zero
sampling divergences did not establish convergence.

In that run the uncentered comparison failed during JAX tracing before
sampling: the recording kernel indexed an empty control-history buffer. The
fix guards that operation by the static buffer shape and regenerates the
method. It passed 118 native assertions and the CUDA suite, including zero
windows, zero draws, batched JIT and two BlackJAX regression seeds.

## Uncentered comparison

`--windows 0 --initial-control 0` keeps every cell non-centered and runs only
the 100-step terminal tuning. It warms up for 100 transitions per chain
against 900 for the eight-window schedule, so it is not an equal-compute
comparison and supports no speed claim. Sampling divergences by chain were
`[2, 4, 2, 0]` and `[0, 0, 1, 0]`.

## What this does and does not establish

- The emitted method reaches the criterion on this panel with eight windows
  on both fixed seeds.
- It does not establish that eight windows suffice for other seeds or models.
  The schedule has a fixed length and keeps all chains: there is no
  convergence check and no completion quorum, so a chain that needs longer
  than the schedule spoils the result, as seed 51 showed with four windows.
- Native reference environments, initialization and completion differ from
  these JAX runs, as recorded in `reference.json` and the root README. The
  native wrapper's reference values (max R-hat 1.015 and 1.011 at BRM 0.2.312)
  were produced with Pathfinder initialization and a three-of-four completion
  quorum.

## Provenance

All runs: JAX/jaxlib 0.12.0.1, BlackJAX 1.7.1, Treebars Python writer 0.1.0,
device `cuda:0`. Before sampling, each run compared the emitted map, inverse,
Jacobian, density and gradient with the native checkpoint (maximum gradient
error 8.7e-11 and 1.2e-10 in the second run).

The model, centering map, data and checkpoint are identical in both runs. Only
the method module differs, by the empty-buffer guard:

- First run: method SHA256
  `2ec48ef355c8ae020fad5e2e26459004f56472a2146f9badf54609c4dcf84df1`.
- Second run: method SHA256
  `3a18b4ea30eb28118930e50124062c5f853d27f0df16811ae76e5d5cf9356d18`, the
  `method.py` in this folder.

The second run used the driver at the commit before this record (driver SHA256
`7cb589a4947b28e94d555fcba7572ee6a9edacea05f7ca3d67f222214e5feb92`) with an
explicit `--windows 8`. This commit changes only the driver's default from 4
to 8, so the default invocation now is the accepted schedule.

Draw hashes (raw float64 in draw × chain × coordinate order):

| Run | Seed 51 | Seed 52 |
|---|---|---|
| Eight windows | `a6154be1b483fd8c2a0ac59c08f67d9bdaec076ab07b27f860a020cca7fbd569` | `9f6dac28b5243d4606ff64e6c19415cf66977336237449c3dd80293431a6301a` |
| Four windows | `61f56add2dcb9051ad99058907c284501f7326af2cf69b871d4756c15896173d` | `d15ec0d18df94a732e4e778e4cd58b1fe120878e2388a7716a804f248f6160b0` |
| Uncentered | `ae699cd3e342348072b0a1470140298c792e7d779fb33cdc2eea00fe04a4c942` | `dc4ef6716496ed66e3eaf9ea112370af786c1ccc04239577bdb41a57340a899d` |

Two private KB evidence bundles preserve the draws, controls, full
diagnostics, provenance, emitted modules and logs:

- Second run (eight windows and the uncentered comparison):
  `74bcd8c8f3efd5eb1f0064f9684f2f44cb48b7d5120e9efefe132bac532ecc81.zip`.
- First run (four windows):
  `dcbf98fad6f71ebf93c3c2b44a918b13d0160e375392de93a77c21b12bd21243.zip`.

The second run's wrapper exited 0 with both variants exiting 0; the
independent Julia diagnostics job exited 0. The first run's wrapper exited 1
after completing the adapted seeds and meeting the uncentered tracing error.
