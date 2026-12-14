# Emitted synthetic panel

This is the exact four-term BRM panel emitted by `examples/panel_export.jl`.
The data, priors, native checkpoint, source fingerprint and native benchmark
environments are recorded in `export.json` and `reference.json`.

The modules run without Julia. From the repository root, in a Python environment
with CUDA JAX, BlackJAX and Treebars installed:

```sh
python examples/brm_sample.py generated/panel runs/panel-quorum
python examples/brm_sample.py generated/panel runs/panel-plain --schedule fixed --max-windows 0 --initial-control 0
```

Each command checks the native map, inverse, Jacobian, density and gradient
before sampling. The default is the quorum schedule: every chain warms up in
100-step centring windows until WarmupHMC's convergence test passes (at most
16), and the run stops once three of the four chains have 400 draws and pass
WarmupHMC's admission checks, for both fixed seeds 51 and 52 (pass `--seeds`
for others). `--schedule fixed --max-windows 8` reproduces the earlier fixed
schedule's length, which met the mixing criterion with eight windows and not
with four, now with warm-started tuning. The driver records every chain's
status, centering controls, window conditions and divergence counts.
See the root README for the differences from the native benchmark and for
diagnostics. Generate future exports into a new directory; these files preserve
the emitted modules without requiring another Julia session. The recording
kernel was regenerated after the first run to support empty histories under
JAX tracing. The original module and results are retained with the
[verification record](verification.md).

`definition_sha256` in `reference.json` is the hash of `examples/panel_export.jl`
at commit `9071402`. That file's likelihood line has since been respelled as
`y .~ Normal.(mu, se)` for BayesianRegressionModels 0.3, so the current file has
another hash.
