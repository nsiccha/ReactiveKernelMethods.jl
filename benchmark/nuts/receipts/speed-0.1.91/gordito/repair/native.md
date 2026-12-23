
### ar1: gradient alone 50 ns, load [45.83, 43.58, 42.46]

| Arm | µs per transition | Gradients per transition | ns per gradient | ns per gradient beyond the gradient | Allocations per transition | CPU / wall |
|---|---:|---:|---:|---:|---:|---:|
| DynamicHMC | 15.19 [13.28, 16.83] | 11.63 | 1299 [1145, 1448] | 1249 | 197.3 | 0.737 |
| AdvancedHMC | 9.92 [9.52, 10.57] | 13.15 | 756 [724, 806] | 706 | 138.6 | 0.708 |
| V0189 | 4.70 [4.20, 5.07] | 11.64 | 403 [362, 437] | 353 | 23.3 | 0.695 |
| Tip | 4.86 [4.60, 5.17] | 11.64 | 418 [394, 444] | 367 | 23.3 | 0.854 |
| Candidate | 5.54 [5.31, 6.22] | 11.64 | 476 [455, 534] | 426 | 23.3 | 0.791 |

| Gradients per second, paired by seed | Ratio [95% interval] |
|---|---:|
| V0189 / DynamicHMC | 3.16 [2.87, 3.83] |
| V0189 / AdvancedHMC | 1.88 [1.81, 2.15] |
| Tip / DynamicHMC | 3.13 [2.62, 3.92] |
| Tip / AdvancedHMC | 1.85 [1.72, 1.99] |
| Candidate / DynamicHMC | 2.67 [2.56, 2.90] |
| Candidate / AdvancedHMC | 1.62 [1.53, 1.66] |
| Tip / V0189 | 0.95 [0.86, 1.05] |
| Candidate / V0189 | 0.86 [0.76, 0.89] |
| Candidate / Tip | 0.85 [0.81, 0.94] |

### gaussian: gradient alone 71 ns, load [43.02, 42.91, 42.19]

| Arm | µs per transition | Gradients per transition | ns per gradient | ns per gradient beyond the gradient | Allocations per transition | CPU / wall |
|---|---:|---:|---:|---:|---:|---:|
| DynamicHMC | 19.72 [19.05, 21.02] | 14.64 | 1347 [1301, 1435] | 1276 | 251.3 | 0.812 |
| AdvancedHMC | 14.69 [14.35, 15.93] | 15.63 | 940 [917, 1018] | 870 | 166.0 | 0.809 |
| V0189 | 5.95 [5.71, 6.31] | 14.63 | 406 [390, 431] | 336 | 29.3 | 0.687 |
| Tip | 5.76 [5.21, 6.60] | 14.63 | 393 [355, 451] | 323 | 29.3 | 0.798 |
| Candidate | 6.96 [6.61, 7.05] | 14.63 | 476 [452, 482] | 405 | 29.3 | 0.755 |

| Gradients per second, paired by seed | Ratio [95% interval] |
|---|---:|
| V0189 / DynamicHMC | 3.32 [3.04, 3.73] |
| V0189 / AdvancedHMC | 2.31 [2.18, 2.58] |
| Tip / DynamicHMC | 3.56 [3.12, 3.73] |
| Tip / AdvancedHMC | 2.39 [2.27, 2.72] |
| Candidate / DynamicHMC | 2.93 [2.73, 3.13] |
| Candidate / AdvancedHMC | 2.00 [1.89, 2.14] |
| Tip / V0189 | 1.06 [0.88, 1.20] |
| Candidate / V0189 | 0.87 [0.81, 0.93] |
| Candidate / Tip | 0.85 [0.74, 1.00] |

### gaussian50: gradient alone 298 ns, load [46.73, 44.44, 42.88]

| Arm | µs per transition | Gradients per transition | ns per gradient | ns per gradient beyond the gradient | Allocations per transition | CPU / wall |
|---|---:|---:|---:|---:|---:|---:|
| DynamicHMC | 63.26 [61.96, 66.07] | 15.00 | 4217 [4130, 4404] | 3919 | 258.0 | 0.779 |
| AdvancedHMC | 49.30 [44.57, 53.90] | 16.00 | 3081 [2785, 3369] | 2784 | 170.0 | 0.660 |
| V0189 | 14.63 [13.91, 18.95] | 15.00 | 976 [927, 1263] | 678 | 30.0 | 0.733 |
| Tip | 14.63 [13.46, 16.47] | 15.00 | 975 [897, 1098] | 678 | 30.0 | 0.649 |
| Candidate | 16.09 [15.42, 18.14] | 15.00 | 1072 [1028, 1210] | 775 | 30.0 | 0.781 |

| Gradients per second, paired by seed | Ratio [95% interval] |
|---|---:|
| V0189 / DynamicHMC | 4.39 [3.37, 4.79] |
| V0189 / AdvancedHMC | 3.06 [2.52, 3.45] |
| Tip / DynamicHMC | 4.43 [3.48, 4.78] |
| Tip / AdvancedHMC | 3.07 [2.35, 3.22] |
| Candidate / DynamicHMC | 3.85 [3.51, 4.18] |
| Candidate / AdvancedHMC | 2.76 [2.37, 3.26] |
| Tip / V0189 | 0.95 [0.89, 1.03] |
| Candidate / V0189 | 0.94 [0.76, 1.24] |
| Candidate / Tip | 0.91 [0.80, 1.06] |

### One prepared transition, 50 dimensions, destination-filling gradient

| Tree | Rule | Outputs | Leaves | Fastest µs | Median µs | Mean CPU µs | Bytes | prepare_julia s | First call s |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Candidate | dynamichmc | 5 | 15 | 6.48 | 9.93 | 10.47 | 3312 | 0.3 | 4.1 |
| Candidate | blackjax | 5 | 15 | 6.00 | 8.21 | 8.25 | 1200 | 0.8 | 2.6 |
| Candidate | dynamichmc | 19 | 15 | 6.78 | 9.74 | 10.23 | 3424 | 0.2 | 5.2 |
| Candidate | blackjax | 19 | 15 | 4.96 | 7.45 | 7.62 | 1312 | 0.1 | 2.7 |
| Tip | dynamichmc | 5 | 15 | 7.00 | 8.24 | 8.44 | 2544 | 0.2 | 3.5 |
| Tip | blackjax | 5 | 15 | 4.89 | 7.18 | 7.39 | 1200 | 0.2 | 3.6 |
| Tip | dynamichmc | 19 | 15 | 6.09 | 8.39 | 8.67 | 2656 | 0.3 | 4.6 |
| Tip | blackjax | 19 | 15 | 5.04 | 8.35 | 10.03 | 1312 | 0.2 | 2.6 |
| V0189 | dynamichmc | 5 | 15 | 5.95 | 8.83 | 8.67 | 1200 | 0.2 | 1.9 |
| V0189 | blackjax | 5 | 15 | 5.34 | 7.25 | 7.18 | 1136 | 0.3 | 2.4 |
| V0189 | dynamichmc | 19 | 15 | 6.13 | 9.28 | 9.49 | 1312 | 0.1 | 2.4 |
| V0189 | blackjax | 19 | 15 | 5.76 | 8.03 | 8.50 | 1248 | 0.1 | 2.8 |
