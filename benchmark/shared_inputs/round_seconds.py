"""Time a round of `run_lanes` with equal prepared arrays passed once, and with a row for each fit.

Usage: python round_seconds.py <warmuphmc export> <new output folder> [fits=8] [lanes=4] [rounds=60] [vary=y]
(PYTHONPATH must hold the package's ``python`` directory and the ``python``
directory of Treebars.jl, which `rkm_bundle` reads `rkm_fits` through.)

The export is one of `export_brm_method(...; kind=:warmuphmc)` with its inputs
in `export.json`. A model with several index arrays is the case to measure:
`examples/panel_export.jl <folder>` writes one (four terms, 360 observations,
56 coordinates, six arrays of indices and covariates).

The batch is `fits` fits of that export on `lanes` lanes. Every fit has the
export's inputs; the input named by `vary` is shifted by 0.01 for each fit, as
the fits of one model to many data sets differ in their outcome. The export's
model keeps its prepared numbers in one array for each type, and the runner
shares or stacks such an array whole. So the fits share every array of
indices, and the covariates are stacked with the outcome that is shifted. The
two arms are one process, one bundle object and the same jobs, keys and starts:

- `once`: the runner as it is. A prepared array that is equal in every fit is
  passed to the compiled round once (`rkm_lanes.shared_leaves`).
- `stacked`: every prepared array has a row for each fit, as before that rule.

Each run does `rounds` rounds from the start of the batch and is then stopped;
it does not run the fits to their end. A round is timed from the end of the
one before it to its own end, as `run_lanes` reports it: the device's round,
the reads for the quorum, the admission and the writing of draws. The host's
part of a round is the same work in both arms, so the ratio of the two arms'
seconds is nearer to 1 than the ratio of the device's seconds alone. A run's
first round is not among its timed rounds: it is in the seconds from the call
to that round's end, with the compilation of the round, the judge and the
admission. Of an arm's first run the two rounds after it are left out as
well, for what else is compiled at its first use. The arms run in the order
once, stacked, stacked, once; an arm's second run takes its kept round, so the
two runs' seconds to the end of the first round differ by what the
compilation cost.

Prints one JSON line for each run and one with the two arms beside each other:
the median and the least seconds a round, and the ratio of the medians,
stacked over once. Above 1, passing equal arrays once is faster. The first line
names the inputs that the fits share.

`receipts/` beside this script holds the lines of its one run so far, with
the conditions and what they show: no gain on that model.
"""
import sys

sys.dont_write_bytecode = True

import json
from pathlib import Path
import time
from unittest.mock import patch

import jax

jax.config.update("jax_enable_x64", True)
import numpy as np

from rkm_bundle import FitJob, WarmupHMCBundle
import rkm_lanes
from rkm_storage import Store


class Stopped(Exception):
    """Ends a run after its last timed round."""


def main(directory, output, fits=8, lanes=4, rounds=60, vary="y"):
    directory, output = Path(directory), Path(output)
    bundle = WarmupHMCBundle(directory, init="start")
    inputs = bundle.metadata["inputs"]
    if vary not in inputs:
        raise SystemExit(f"the export has no input {vary!r}; its inputs are {sorted(inputs)}")
    jobs = [FitJob(f"fit{i}", dict(inputs, **{vary: (np.asarray(inputs[vary], float) + 0.01 * i).tolist()}),
                   seed=1000 + i) for i in range(fits)]
    prepared = {job.fit_id: bundle.prepare(job.inputs) for job in jobs}
    initials = {job.fit_id: bundle.initial_values(job, prepared[job.fit_id]) for job in jobs}
    keys = {job.fit_id: jax.random.split(jax.random.key(job.seed), bundle.chains) for job in jobs}
    trees = list(prepared.values())
    leaves = jax.tree.leaves(trees[0])
    shared = rkm_lanes.shared_leaves(trees)
    print(json.dumps(dict(
        backend=jax.default_backend(), devices=[str(d) for d in jax.devices()], jax=jax.__version__,
        export=directory.name, coordinates=len(bundle.coordinates), fits=fits, chains=bundle.chains, lanes=lanes,
        rounds=rounds, evaluations_per_round=int(bundle.segment_evaluations), varied=vary,
        prepared_arrays=len(leaves), shared_arrays=int(sum(shared)),
        shared_inputs=rkm_lanes.shared_inputs(trees[0], shared),
        shared_bytes=int(sum(leaf.nbytes for once, leaf in zip(shared, leaves) if once)),
        bytes_per_fit_of_the_others=int(sum(leaf.nbytes for once, leaf in zip(shared, leaves) if not once)))),
        flush=True)
    if not any(shared):
        raise SystemExit("no prepared array is equal in every fit: the two arms would be one program")
    if all(shared):
        raise SystemExit(f"every prepared array is equal in every fit, so shifting {vary!r} by 0.01 changed nothing, "
                         "as with an input of integers: vary an input of reals")

    def run(arm, index):
        stamps = [time.perf_counter()]

        def on_round(count, settled, busy):
            stamps.append(time.perf_counter())
            if count == rounds:
                raise Stopped

        try:
            rkm_lanes.run_lanes(bundle, jobs, prepared, initials, keys, lanes=lanes,
                                segment_draws=bundle.segment_length, store=Store(output / f"{index}-{arm}"),
                                on_round=on_round)
        except Stopped:
            pass
        else:
            raise SystemExit(f"the batch ended before round {rounds}: time fewer rounds or more fits")
        seconds = np.diff(stamps)
        return dict(arm=arm, run=index, to_the_end_of_the_first_round=round(float(seconds[0]), 3),
                    rounds=[round(float(s), 5) for s in seconds[1:]])

    def stacked_everywhere(trees):
        return (False,) * len(jax.tree.leaves(trees[0]))

    timed = {"once": [], "stacked": []}
    for index, arm in enumerate(("once", "stacked", "stacked", "once")):
        if arm == "stacked":
            with patch("rkm_lanes.shared_leaves", stacked_everywhere):
                record = run(arm, index)
        else:
            record = run(arm, index)
        # Of an arm's first run, leave out the two rounds after the first.
        kept = record["rounds"][0 if timed[arm] else 2:]
        timed[arm].extend(kept)
        print(json.dumps(dict(record, median=round(float(np.median(kept)), 5), least=round(float(np.min(kept)), 5))),
              flush=True)
    if len(bundle.executables) != 2:
        raise SystemExit(f"the two arms kept {len(bundle.executables)} compiled rounds, not 2")
    summary = {arm: dict(rounds=len(seconds), median=float(np.median(seconds)), least=float(np.min(seconds)))
               for arm, seconds in timed.items()}
    print(json.dumps(dict(summary, stacked_over_once=round(summary["stacked"]["median"] / summary["once"]["median"], 3))),
          flush=True)


if __name__ == "__main__":
    arguments = sys.argv[1:]
    if not 2 <= len(arguments) <= 6:
        raise SystemExit(__doc__)
    numbers = [int(v) for v in arguments[2:5]]
    main(arguments[0], arguments[1], *numbers, *arguments[5:6])
