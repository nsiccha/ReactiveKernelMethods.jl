# Third-party notices

ReactiveKernelMethods is licensed under the MIT license in `LICENSE`.
Its sampler equations and reference tests draw on the implementations below.
The retained upstream notices apply to material derived from those projects;
the package license does not replace their terms.

| Project | Material and relationship | License |
| --- | --- | --- |
| [DynamicHMC.jl](https://github.com/tpapp/DynamicHMC.jl) | NUTS turning and proposal rules, initial step-size search and dual averaging; re-expressed as reactive Julia kernels and checked by replay tests. | [MIT, Tamas K. Papp](LICENSES/DynamicHMC.txt) |
| [WarmupHMC.jl](https://github.com/nsiccha/WarmupHMC.jl) | Evaluation-budget warm-up, recorded-leaf metric adaptation, centering and completion rules; re-expressed in the authored warm-up and compared with the native implementation. | [MIT, Nikolas Siccha and contributors](LICENSES/WarmupHMC.txt) |
| [BlackJAX](https://github.com/blackjax-devs/blackjax) | NUTS turning and proposal rules, Stan windows, dual averaging, dense covariance regularization and reference replay tests. Python adapters call the separately installed BlackJAX package. The reactive Julia implementation and its generated outputs are modified formulations, not upstream BlackJAX files. | [Apache 2.0, The Blackjax developers](LICENSES/BlackJAX.txt) |
| [Stan](https://github.com/stan-dev/stan) | Historical step-size and window-adaptation references, including the retired sampler implementation in repository history. The design of the bulk and tail effective sample size of `src/diagnostics.jl`, with the lower bound on the sum of the autocorrelations (`stan/analyze/mcmc/ess.hpp`); its source was read and nothing is held to its numbers. | [BSD 3-Clause, Stan Developers and their Assignees](LICENSES/Stan.txt) |
| [nuts-rs](https://github.com/pymc-devs/nuts-rs) | The historical diagonal-adaptation oracle was transcribed from revision `97be9ab88cfaadfafd9e5f4409a3b1d5af62805a`, with fixed-size test storage and receipt generation. It is preserved in repository history, not the current runtime. | [MIT, Adrian Seyboldt](LICENSES/nuts-rs.txt) |
| [PreWarmupHMC.jl](https://github.com/nsiccha/PreWarmupHMC.jl) | The effective sample size, split R-hat, Pareto smoothing and normal quantile of `src/diagnostics.jl` and `src/psis.jl` were moved from it under new names, and the reference values of `test/diagnostics_reference.jl` and `test/psis_reference.jl` were recorded by it. Each follows one of the projects below step by step, so that the results agree with that project's to rounding; the effective sample size follows MCMCDiagnosticTools since 0.1.96, and NumPyro before. | [MIT, The PreWarmupHMC authors](LICENSES/PreWarmupHMC.txt) |
| [MCMCDiagnosticTools.jl](https://github.com/TuringLang/MCMCDiagnosticTools.jl) 0.3.20 | The bulk and tail effective sample size and the rank-normalized split R-hat (`ess`, `ess_rhat`, `rhat` in `src/ess_rhat.jl`), followed by `src/diagnostics.jl` step by step, with every lag summed where its default ends at lag 250. The reference values in `test/diagnostics_reference_values.jl` and `test/diagnostics_reference_values_more.jl` are its output, recorded by `make_library_reference.jl` and `make_library_reference_more.jl` in `test/diagnostics_reference/`. Two answers of `src/diagnostics.jl` are not its own, and the README names them. | [MIT, Brian J Smith, the Turing team and contributors](LICENSES/MCMCDiagnosticTools.txt) |
| [NumPyro](https://github.com/pyro-ppl/numpyro) 0.22 | The split R-hat (`split_gelman_rubin`), followed by `src/diagnostics.jl` on rank-normalized draws. Its `effective_sample_size` was followed through 0.1.95. The reference values in `test/diagnostics_reference.jl` are its output. | [Apache 2.0, Contributors to the Pyro project](LICENSES/Apache-2.0.txt) |
| [arviz-stats](https://github.com/arviz-devs/arviz-stats) 1.3 | Pareto-smoothed importance sampling: the tail length, the generalized Pareto fit and the smoothing (`_get_ps_tails`, `_gpdfit`, `psislw`), followed by `src/psis.jl`. The reference values in `test/psis_reference.jl` and `test/psis_ties_reference.jl` are its output; the second file says how weights of equal ratios are ordered. Its `ess` and `rhat` give the second column of `test/diagnostics_reference_values.jl`, recorded by `test/diagnostics_reference/arviz_column.py`, which the package is not held to. | [Apache 2.0](LICENSES/Apache-2.0.txt) |
| [SciPy](https://github.com/scipy/scipy) 1.18 | `stats.rankdata` with average ranks, followed by `average_ranks` in `src/diagnostics.jl`. | [BSD 3-Clause, Enthought, Inc. and SciPy Developers](LICENSES/SciPy.txt) |
| [NumPy](https://github.com/numpy/numpy) 2.5 | `quantile` with linear interpolation, as its `_lerp` interpolates, followed by `linear_quantile` in `src/diagnostics.jl`. | [BSD 3-Clause, NumPy Developers](LICENSES/NumPy.txt) |

The diagnostics' algorithms themselves are those of their papers: the
rank-normalized split R-hat and effective sample size (Vehtari, Gelman,
Simpson, Carpenter and Bürkner 2021), Pareto-smoothed importance sampling
(Vehtari, Simpson, Gelman, Yao and Gabry 2024) with the generalized Pareto fit
of Zhang and Stephens (2009), and the normal quantile of Wichura (1988,
algorithm AS 241).

The historical `nutpie_diag_oracle.rs` refers to **nuts-rs**, the sampler used
by nutpie; its source and license above are the ones for that transcription.
The historical C++ oracle calls separately installed `walnutpie` headers.
Those headers and third-party binary libraries are not bundled here.

The synthetic panel data are generated by `examples/panel_export.jl`; the
other stored receipts contain synthetic numerical checks and benchmark
measurements. The package does not distribute the external study model or
study data used by the former study-specific export launcher.

Dependencies installed by Julia or Python retain their own licenses. Portable
C/C++ or WebAssembly bundles can additionally contain code supplied by
ReactiveKernels and its compiler toolchain; retain the license/provenance
records produced by that exporter when distributing those bundles.
