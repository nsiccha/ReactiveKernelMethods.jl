
### ar1: gradient alone 23 ns, load [10.79, 7.93, 6.83]

| Arm | µs per transition | Gradients per transition | ns per gradient | ns per gradient beyond the gradient | Allocations per transition | CPU / wall |
|---|---:|---:|---:|---:|---:|---:|
| DynamicHMC | 8.59 [7.59, 9.69] | 11.63 | 739 [651, 834] | 717 | 197.3 | 0.836 |
| AdvancedHMC | 6.90 [6.04, 7.49] | 13.15 | 524 [461, 568] | 501 | 138.6 | 0.768 |
| Fixed0191 | 4.17 [3.46, 4.37] | 11.64 | 358 [297, 376] | 335 | 11.6 | 0.838 |
| FixedTip | 3.45 [3.23, 3.64] | 11.64 | 295 [278, 312] | 272 | 11.6 | 0.814 |
| Candidate | 5.30 [4.88, 6.06] | 11.64 | 457 [418, 520] | 434 | 23.3 | 0.717 |

| Gradients per second, paired by seed | Ratio [95% interval] |
|---|---:|
| Fixed0191 / DynamicHMC | 2.17 [1.95, 2.39] |
| Fixed0191 / AdvancedHMC | 1.55 [1.33, 1.66] |
| FixedTip / DynamicHMC | 2.56 [2.27, 2.73] |
| FixedTip / AdvancedHMC | 1.72 [1.61, 2.02] |
| Candidate / DynamicHMC | 1.60 [1.47, 1.62] |
| Candidate / AdvancedHMC | 1.10 [1.02, 1.18] |
| FixedTip / Fixed0191 | 1.14 [1.05, 1.35] |
| Candidate / Fixed0191 | 0.68 [0.63, 0.86] |
| Candidate / FixedTip | 0.60 [0.59, 0.71] |

### gaussian: gradient alone 37 ns, load [9.62, 7.34, 6.59]

| Arm | µs per transition | Gradients per transition | ns per gradient | ns per gradient beyond the gradient | Allocations per transition | CPU / wall |
|---|---:|---:|---:|---:|---:|---:|
| DynamicHMC | 12.98 [12.66, 13.57] | 14.64 | 887 [866, 927] | 850 | 251.3 | 0.802 |
| AdvancedHMC | 10.31 [9.35, 10.73] | 15.63 | 659 [598, 686] | 622 | 166.0 | 0.820 |
| Fixed0191 | 5.18 [4.82, 5.75] | 14.63 | 354 [329, 393] | 316 | 14.6 | 0.887 |
| FixedTip | 4.85 [4.36, 5.40] | 14.63 | 332 [298, 369] | 295 | 14.6 | 0.673 |
| Candidate | 6.40 [5.91, 7.28] | 14.63 | 437 [404, 497] | 400 | 29.3 | 0.790 |

| Gradients per second, paired by seed | Ratio [95% interval] |
|---|---:|
| Fixed0191 / DynamicHMC | 2.51 [2.35, 2.74] |
| Fixed0191 / AdvancedHMC | 1.87 [1.71, 2.01] |
| FixedTip / DynamicHMC | 2.79 [2.42, 2.93] |
| FixedTip / AdvancedHMC | 1.99 [1.81, 2.11] |
| Candidate / DynamicHMC | 2.03 [1.84, 2.18] |
| Candidate / AdvancedHMC | 1.40 [1.34, 1.69] |
| FixedTip / Fixed0191 | 1.06 [0.96, 1.20] |
| Candidate / Fixed0191 | 0.78 [0.70, 0.90] |
| Candidate / FixedTip | 0.76 [0.67, 0.87] |

### gaussian50: gradient alone 158 ns, load [13.32, 9.22, 7.34]

| Arm | µs per transition | Gradients per transition | ns per gradient | ns per gradient beyond the gradient | Allocations per transition | CPU / wall |
|---|---:|---:|---:|---:|---:|---:|
| DynamicHMC | 35.06 [34.44, 36.76] | 15.00 | 2337 [2296, 2451] | 2180 | 258.0 | 0.733 |
| AdvancedHMC | 33.39 [31.53, 35.02] | 16.00 | 2087 [1971, 2189] | 1929 | 170.0 | 0.803 |
| Fixed0191 | 14.24 [13.77, 14.93] | 15.00 | 949 [918, 995] | 792 | 15.0 | 0.673 |
| FixedTip | 13.26 [12.84, 14.18] | 15.00 | 884 [856, 945] | 727 | 15.0 | 0.693 |
| Candidate | 15.69 [14.96, 16.55] | 15.00 | 1046 [997, 1103] | 888 | 30.0 | 0.638 |

| Gradients per second, paired by seed | Ratio [95% interval] |
|---|---:|
| Fixed0191 / DynamicHMC | 2.50 [2.31, 2.59] |
| Fixed0191 / AdvancedHMC | 2.17 [2.11, 2.28] |
| FixedTip / DynamicHMC | 2.64 [2.50, 2.72] |
| FixedTip / AdvancedHMC | 2.29 [2.21, 2.45] |
| Candidate / DynamicHMC | 2.20 [2.09, 2.36] |
| Candidate / AdvancedHMC | 1.99 [1.84, 2.05] |
| FixedTip / Fixed0191 | 1.03 [1.00, 1.16] |
| Candidate / Fixed0191 | 0.91 [0.82, 0.97] |
| Candidate / FixedTip | 0.84 [0.80, 0.89] |

### One prepared transition, 50 dimensions, destination-filling gradient

| Tree | Rule | Outputs | Leaves | Fastest µs | Median µs | Mean CPU µs | Bytes | prepare_julia s | First call s |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Candidate | dynamichmc | 5 | 15 | 9.06 | 9.38 | 10.83 | 0 | 0.1 | 3.1 |
| Candidate | blackjax | 5 | 15 | 6.71 | 6.99 | 8.76 | 0 | 0.8 | 2.1 |
| Candidate | dynamichmc | 19 | 15 | 9.63 | 9.92 | 11.79 | 0 | 0.2 | 3.4 |
| Candidate | blackjax | 19 | 15 | 6.65 | 6.97 | 7.69 | 0 | 0.1 | 2.0 |
| Fixed0191 | dynamichmc | 5 | 15 | 9.24 | 9.56 | 10.14 | 0 | 0.1 | 2.6 |
| Fixed0191 | blackjax | 5 | 15 | 6.67 | 6.96 | 7.27 | 0 | 0.1 | 1.8 |
| Fixed0191 | dynamichmc | 19 | 15 | 9.50 | 9.93 | 11.33 | 0 | 0.1 | 2.6 |
| Fixed0191 | blackjax | 19 | 15 | 6.99 | 7.24 | 8.15 | 0 | 0.0 | 2.0 |
| FixedTip | dynamichmc | 5 | 15 | 7.67 | 7.92 | 8.86 | 0 | 0.1 | 2.4 |
| FixedTip | blackjax | 5 | 15 | 6.61 | 6.87 | 7.68 | 0 | 0.1 | 1.4 |
| FixedTip | dynamichmc | 19 | 15 | 8.50 | 8.93 | 10.48 | 0 | 0.1 | 3.1 |
| FixedTip | blackjax | 19 | 15 | 6.99 | 7.20 | 7.68 | 0 | 0.1 | 2.0 |
