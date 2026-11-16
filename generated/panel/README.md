# Emitted synthetic panel

This is the exact four-term BRM panel emitted by `examples/panel_export.jl`.
The data, priors, native checkpoint, source fingerprint and native benchmark
environments are recorded in `export.json` and `reference.json`.

The modules run without Julia. From the repository root, in a Python environment
with CUDA JAX, BlackJAX and Treebars installed:

```sh
python examples/brm_sample.py generated/panel runs/panel-adapted
python examples/brm_sample.py generated/panel runs/panel-plain --windows 0 --initial-control 0
```

Each command checks the native map, inverse, Jacobian, density and gradient
before sampling. The defaults are eight 100-step centering windows, all four
chains, 400 draws and both fixed seeds 51 and 52; that schedule met the mixing
criterion, and four windows (`--windows 4`) did not. The driver records
centering controls and divergence counts.
See the root README for the differences from the native benchmark and for
diagnostics. Generate future exports into a new directory; these files preserve
the emitted modules without requiring another Julia session. The recording
kernel was regenerated after the first run to support empty histories under
JAX tracing. The original module and results are retained with the
[verification record](verification.md).
