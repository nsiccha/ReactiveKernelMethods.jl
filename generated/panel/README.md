# Emitted synthetic panel

This is the four-term BRM panel of `examples/panel_export.jl`: its emitted
model (`model.py`), its centring map (`centering.py`), and the data, priors,
native checkpoint, source fingerprint and native benchmark environments in
`export.json` and `reference.json`.

The NUTS benchmark reads these files (`benchmark/nuts/panel.jl`,
`benchmark/nuts/panel_jax.py`): it checks the map, density and gradient against
the native checkpoint and then times the density. The directory holds no
sampling method. To sample the panel, export it with
`examples/panel_export.jl <new-output-dir>` and load the result with
`WarmupHMCBundle`. Generate future exports into a new directory.

`definition_sha256` in `reference.json` is the hash of `examples/panel_export.jl`
at commit `9071402`. That file's likelihood line has since been respelled as
`y .~ Normal.(mu, se)` for BayesianRegressionModels 0.3, so the current file has
another hash.
