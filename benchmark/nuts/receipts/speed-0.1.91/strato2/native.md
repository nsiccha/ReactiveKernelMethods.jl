
### ar1: gradient alone 29 ns, load [7.29, 7.77, 6.87]

| Arm | µs per transition | Gradients per transition | ns per gradient | ns per gradient beyond the gradient | Allocations per transition | CPU / wall |
|---|---:|---:|---:|---:|---:|---:|
| DynamicHMC | 6.77 [6.33, 6.96] | 11.63 | 583 [546, 598] | 553 | 197.3 | 0.890 |
| AdvancedHMC | 5.35 [5.12, 5.83] | 13.15 | 406 [390, 444] | 377 | 138.6 | 0.952 |
| V0189 | 3.42 [3.14, 3.62] | 11.64 | 294 [271, 310] | 265 | 23.3 | 0.969 |
| Candidate | 4.29 [4.14, 4.99] | 11.64 | 368 [355, 431] | 339 | 23.3 | 0.954 |

| Gradients per second, paired by seed | Ratio [95% interval] |
|---|---:|
| V0189 / DynamicHMC | 1.97 [1.82, 2.15] |
| V0189 / AdvancedHMC | 1.40 [1.30, 1.62] |
| Candidate / DynamicHMC | 1.57 [1.24, 1.62] |
| Candidate / AdvancedHMC | 1.13 [1.07, 1.20] |
| Candidate / V0189 | 0.76 [0.63, 0.86] |

### gaussian: gradient alone 29 ns, load [7.24, 7.8, 6.87]

| Arm | µs per transition | Gradients per transition | ns per gradient | ns per gradient beyond the gradient | Allocations per transition | CPU / wall |
|---|---:|---:|---:|---:|---:|---:|
| DynamicHMC | 9.36 [9.05, 9.77] | 14.64 | 640 [618, 667] | 611 | 251.3 | 0.987 |
| AdvancedHMC | 7.18 [6.71, 7.63] | 15.63 | 459 [429, 488] | 430 | 166.0 | 0.984 |
| V0189 | 4.56 [4.49, 4.88] | 14.63 | 312 [307, 333] | 282 | 29.3 | 0.931 |
| Candidate | 6.02 [5.91, 6.85] | 14.63 | 411 [404, 468] | 382 | 29.3 | 0.921 |

| Gradients per second, paired by seed | Ratio [95% interval] |
|---|---:|
| V0189 / DynamicHMC | 2.06 [1.92, 2.14] |
| V0189 / AdvancedHMC | 1.44 [1.38, 1.59] |
| Candidate / DynamicHMC | 1.53 [1.50, 1.57] |
| Candidate / AdvancedHMC | 1.08 [0.96, 1.21] |
| Candidate / V0189 | 0.76 [0.68, 0.76] |

### gaussian50: gradient alone 78 ns, load [7.71, 7.83, 6.91]

| Arm | µs per transition | Gradients per transition | ns per gradient | ns per gradient beyond the gradient | Allocations per transition | CPU / wall |
|---|---:|---:|---:|---:|---:|---:|
| DynamicHMC | 20.90 [19.58, 23.40] | 15.00 | 1393 [1306, 1560] | 1315 | 258.0 | 0.971 |
| AdvancedHMC | 17.57 [16.76, 19.22] | 16.00 | 1098 [1048, 1201] | 1020 | 170.0 | 0.975 |
| V0189 | 11.46 [11.18, 12.64] | 15.00 | 764 [745, 843] | 686 | 30.0 | 0.970 |
| Candidate | 13.10 [12.57, 14.40] | 15.00 | 873 [838, 960] | 795 | 30.0 | 0.967 |

| Gradients per second, paired by seed | Ratio [95% interval] |
|---|---:|
| V0189 / DynamicHMC | 1.76 [1.71, 2.01] |
| V0189 / AdvancedHMC | 1.46 [1.37, 1.48] |
| Candidate / DynamicHMC | 1.61 [1.50, 1.70] |
| Candidate / AdvancedHMC | 1.25 [1.20, 1.31] |
| Candidate / V0189 | 0.89 [0.85, 0.96] |

### One prepared transition, 50 dimensions, destination-filling gradient

| Tree | Rule | Outputs | Leaves | Fastest µs | Median µs | Mean CPU µs | Bytes | prepare_julia s | First call s |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Candidate | dynamichmc | 5 | 15 | 8.75 | 9.05 | 9.36 | 3312 | 0.1 | 1.9 |
| Candidate | blackjax | 5 | 15 | 6.75 | 7.03 | 7.49 | 1200 | 0.4 | 1.2 |
| Candidate | dynamichmc | 19 | 15 | 9.58 | 10.20 | 11.18 | 3424 | 0.1 | 2.5 |
| Candidate | blackjax | 19 | 15 | 6.84 | 7.12 | 7.41 | 1312 | 0.1 | 1.4 |
| V0189 | dynamichmc | 5 | 15 | 8.43 | 8.89 | 9.39 | 1200 | 0.1 | 1.6 |
| V0189 | blackjax | 5 | 15 | 7.42 | 7.70 | 8.15 | 1136 | 0.2 | 1.7 |
| V0189 | dynamichmc | 19 | 15 | 8.30 | 8.58 | 10.22 | 1312 | 0.1 | 1.6 |
| V0189 | blackjax | 19 | 15 | 7.36 | 7.71 | 9.27 | 1248 | 0.0 | 1.4 |
