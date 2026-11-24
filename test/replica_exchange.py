"""Exercise the public cold-chain trace, quorum, model-frame exchange and failed calibration.

Run with a Gaussian warmuphmc_bundle.jl export, same-precision write_replica_exchange
modules and a new output directory. For adaptive maps pass --centering and an export
from warmuphmc_bundle.jl DIR replica-centring instead.
"""
import json
from pathlib import Path
import shutil
import sys

import jax
jax.config.update("jax_enable_x64", True)
import jax.numpy as jnp
import numpy as np

from rkm_bundle import FitJob
from rkm_fits import admitted_draws, run_fits
from rkm_replica import ReplicaExchangeBundle

MODEL = """
import jax.numpy as jnp
def prepare_data(separation):
    return dict(separation=jnp.asarray(separation))
def log_prior(q, **data):
    return -jnp.vdot(q, q) / 2
def log_jacobian(q, **data):
    return jnp.zeros((), q.dtype)
def log_likelihood(q, separation):
    v = q[0] * separation
    return jnp.logaddexp(v, -v) - jnp.log(2.)
def log_density(q, **data):
    return log_prior(q) + log_likelihood(q, **data)
"""


def check(gaussian, methods, output):
    fixture = output / "mixture"
    fixture.mkdir(parents=True)
    for name in ("export.json", "method.py"):
        shutil.copyfile(gaussian / name, fixture / name)
    (fixture / "model.py").write_text(MODEL)
    bundle = ReplicaExchangeBundle(fixture, methods=methods, temperatures=[0, .25, .65, 1],
        chains=3, min_completed=3, init="start", steps=5, draws=1200)
    for bad in ([0, 0, 1], [0, .5], [0, np.nan, 1], [0, 1, .9, 1]):
        with np.testing.assert_raises_regex(ValueError, "strictly"):
            ReplicaExchangeBundle(fixture, methods=methods, temperatures=bad)
    dtype = bundle.dtype
    # Detailed balance with distinct, non-unit Jacobians at the two endpoints.
    pair = jax.jit(bundle.pair.bind(likelihood=lambda q: -(q[0]**2-4)**2,
        to_model=lambda q,c: (q*jnp.exp(c), c[0]), from_model=lambda q,c: q*jnp.exp(-c)).transition)
    c1, c2 = jnp.array([np.log(.5)], dtype), jnp.array([np.log(2.)], dtype)
    for left, right, u, want in ((-2.,.5,.5,(2.,-.5,True,0.)), (0.,1.,.5,(0.,1.,False,-16.)),
                                  (0.,1.,0.,(4.,0.,True,-16.))):
        actual = pair(jnp.array([left], dtype),jnp.array([right], dtype),c1,c2,dtype.type(0),dtype.type(1),dtype.type(u))
        np.testing.assert_allclose([actual[0][0],actual[1][0],actual[2],actual[3]],want,atol=1e-6)
    job = FitJob("mixture", {"separation": 3.}, seed=31871)
    run = output / "run"
    ledger = run_fits(bundle, [job], run, batch_size=1, segment_draws=bundle.segment_length, lanes=12)
    attempt = ledger["attempts"][job.fit_id]
    assert attempt["status"] == "complete", attempt
    fit = json.loads((run / attempt["group"] / "manifest.json").read_text())["fits"][job.fit_id]
    draws = admitted_draws(run, job.fit_id)["draws"]
    assert len(draws) == bundle.draws * 3
    resumed = run_fits(bundle, [job], run, batch_size=1, segment_draws=bundle.segment_length,
                       lanes=12, resume=True)
    assert resumed["attempts"] == ledger["attempts"]
    changed = ReplicaExchangeBundle(fixture, methods=methods, temperatures=[0, .2, .65, 1],
        chains=3, min_completed=3, init="start", steps=5, draws=1200)
    with np.testing.assert_raises_regex(ValueError, "identity mismatch"):
        run_fits(changed, [job], run, batch_size=1, segment_draws=bundle.segment_length,
                 lanes=12, resume=True)
    assert draws.dtype == dtype
    # p(q1) = (N(-3,1) + N(3,1))/2; the remaining coordinates are iid N(0,1).
    assert abs((draws[:,0] > 0).mean() - .5) < .10
    assert abs(np.mean(draws[:,0]**2) - 10.) < 1.0
    np.testing.assert_allclose(draws[:,1:].var(axis=0), 1, atol=.17)
    for chain in fit["outcomes"]:
        summary = chain["replica_exchange"]
        assert summary["pair_attempts"] == [600,600,600]
        assert min(summary["pair_accepts"]) > 0 and sum(summary["round_trips"]) > 0
        assert summary["gradient_evaluations_per_temperature"] == bundle.draws * 6
    print("Mixture cold draws", draws.shape, "positive fraction", (draws[:,0] > 0).mean(),
          "second moment", np.mean(draws[:,0]**2), "R-hat", attempt["diagnostics"]["max_rhat"])


def check_failure(gaussian, methods, output):
    # A constant prior has no step-size crossing at beta zero. Force the search
    # limit low so the test reaches the ladder failure through a genuine warm-up.
    fixture = output / "flat-prior"
    fixture.mkdir(parents=True)
    shutil.copyfile(gaussian / "method.py", fixture / "method.py")
    metadata = json.loads((gaussian / "export.json").read_text())
    for field in metadata["state_spec"]:
        if field["name"] == "max_search_iterations":
            field["value"] = 6
    (fixture / "export.json").write_text(json.dumps(metadata))
    (fixture / "model.py").write_text(MODEL.replace("return -jnp.vdot(q, q) / 2",
        "return jnp.zeros((), q.dtype)").replace("return jnp.logaddexp(v, -v) - jnp.log(2.)",
        "return -jnp.vdot(q, q) / 2"))
    bundle = ReplicaExchangeBundle(fixture, methods=methods, temperatures=[0, .5, 1], chains=2,
        min_completed=1, init="start", draws=16)
    ledger = run_fits(bundle, [FitJob("flat", {"separation": 0.}, seed=123)], output / "failed-fit",
                      batch_size=1, segment_draws=bundle.segment_length, lanes=3)
    group = ledger["attempts"]["flat"]["group"]
    fit = json.loads((output / "failed-fit" / group / "manifest.json").read_text())["fits"]["flat"]
    assert fit["traces"] == []
    assert all(c["status"] == "unconverged" and c["retained_draws"] == 0 for c in fit["outcomes"])
    assert all(c["warmup"]["phase"][0] == bundle.module.PHASES[4] for c in fit["outcomes"])


def check_centering(export, methods, output):
    bundle = ReplicaExchangeBundle(export, methods=methods, temperatures=[0, .2, 1], chains=3,
        min_completed=3, init="start", steps=6, draws=512)
    job = FitJob("funnel", dict(y=1.5, sigma=.05), seed=203)
    ledger = run_fits(bundle, [job], output, batch_size=1, segment_draws=bundle.segment_length, lanes=9)
    group = ledger["attempts"][job.fit_id]["group"]
    fit = json.loads((output / group / "manifest.json").read_text())["fits"][job.fit_id]
    from rkm_storage import Store
    store = Store(output / group)
    different = False
    for chain in fit["outcomes"]:
        controls = np.asarray(chain["warmup"]["control"])
        different |= np.any(controls != controls[0])
    assert different
    for ref in fit["traces"]:
        block = store.read_arrays(ref)
        for c, n in enumerate(block["count"]):
            positions = block["draws"][c,:,:n].T
            expected = jax.vmap(lambda x: bundle.model.log_density(x, **job.inputs))(positions)
            np.testing.assert_allclose(block["log_density"][c,:n], expected, atol=1e-6, rtol=1e-6)
    assert fit["traces"]
    print("Centring controls differ within ladders; every stored density matches its model-frame draw.")


if __name__ == "__main__":
    if sys.argv[1] == "--centering":
        check_centering(*map(Path, sys.argv[2:]))
    else:
        paths = tuple(map(Path, sys.argv[1:]))
        check(*paths)
        check_failure(*paths)
