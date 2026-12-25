# A second record of `ess` and `rhat` of MCMCDiagnosticTools 0.3.20, with Julia 1.10.12 and its
# Statistics 1.10.0, recorded on 2026-12-24 in 64-bit arithmetic, on a processor that Julia names
# `znver3`. Written by test/diagnostics_reference/make_library_reference_more.jl, which says what
# each field is. The draws are made by `reference_draws` of test/diagnostics_reference.jl.
#
# `DIAGNOSTICS_LONG_CHAIN`: one chain of 2000 draws, with the seven numbers of
# test/diagnostics_reference_values.jl.
const DIAGNOSTICS_LONG_CHAIN = [
    (name = "one long chain", chains = 1, draws = 2000, coordinates = [
     (kind = :slower, seed = 1901, bulk = 8.113351552385321, tail = 20.351956467495135,
      rhat = 1.1156333663339044, bulk_all = 7.742203126329022, tail_all = 13.749606680732995,
      basic = 7.866103446871041, basic_whole = 8.936128917920103),
     (kind = :slower, seed = 1902, bulk = 15.656027075873617, tail = 38.81945878289642,
      rhat = 1.077261929371848, bulk_all = 15.656027075873617, tail_all = 25.060220951058508,
      basic = 15.690939992814148, basic_whole = 17.51784096064944),
    ]),
]

# `DIAGNOSTICS_TAIL_AT_A_DRAW`: where the 95% quantile of all draws is one of them and the `quantile` of
# Julia 1.10 falls just below it.
# `tail` is the library's tail ESS, and `upper_library` and `lower_library` are its ESS of the values for the
# two indicators that it makes: `tail` is the smaller of them. `upper` and `lower` are its ESS of the values
# for the indicators as the definition has them, with the draw at the 95% position marked. The tail ESS of
# src/diagnostics.jl is the smaller of those two, and is not the library's `tail` where `marked` is one
# below `at_draw`.
const DIAGNOSTICS_TAIL_AT_A_DRAW = [
    (name = "upper tail, 41 draws", chains = 1, draws = 41, coordinates = [
     (kind = :normal, seed = 1806, draw = 1.9204597510397434, quantile = 1.920459751039742,
      marked = 38, at_draw = 39, bulk = 40.85601226582878, tail = 27.413848631239937,
      rhat = 0.9807591516014526, basic = 34.17919035336841, basic_whole = 29.431666802151664,
      lower = 51.00671140939597, upper = 51.00671140939597,
      lower_library = 51.00671140939597, upper_library = 27.413848631239937),
     (kind = :normal, seed = 1812, draw = 2.4246639334596694, quantile = 2.4246639334596636,
      marked = 38, at_draw = 39, bulk = 31.399602020291265, tail = 43.38430173292555,
      rhat = 0.9751697481262257, basic = 32.19822566875493, basic_whole = 32.51315369813535,
      lower = 53.703470031545734, upper = 24.15766052129689,
      lower_library = 53.703470031545734, upper_library = 43.38430173292555),
    ]),
    (name = "upper tail, 61 draws", chains = 1, draws = 61, coordinates = [
     (kind = :normal, seed = 1826, draw = 1.2593920887447894, quantile = 1.2593920887447891,
      marked = 57, at_draw = 58, bulk = 53.66112694547719, tail = 59.14056809905316,
      rhat = 0.9950126684396786, basic = 53.81312719397126, basic_whole = 49.36962330130159,
      lower = 76.58771745965207, upper = 68.06974981046245,
      lower_library = 76.58771745965207, upper_library = 59.14056809905316),
     (kind = :normal, seed = 1831, draw = 1.403958891518414, quantile = 1.4039588915184134,
      marked = 57, at_draw = 58, bulk = 85.02905686518237, tail = 68.5734040101406,
      rhat = 1.0075515770302819, basic = 93.5674276347732, basic_whole = 88.61853385171443,
      lower = 72.96223639038745, upper = 60.12439530062197,
      lower_library = 72.96223639038745, upper_library = 68.5734040101406),
    ]),
    (name = "upper tail, 561 draws", chains = 3, draws = 187, coordinates = [
     (kind = :normal, seed = 1843, draw = 1.5617092163302004, quantile = 1.561709216330199,
      marked = 532, at_draw = 533, bulk = 540.9297776803879, tail = 540.2323331099911,
      rhat = 1.0028398312671134, basic = 541.7888822351587, basic_whole = 541.976673991668,
      lower = 579.2427466676838, upper = 558.4055522782414,
      lower_library = 579.2427466676838, upper_library = 540.2323331099911),
     (kind = :normal, seed = 1852, draw = 1.6273723733611405, quantile = 1.6273723733611403,
      marked = 532, at_draw = 533, bulk = 385.62902734365724, tail = 568.3697709224765,
      rhat = 1.0001142724728083, basic = 391.76926887692645, basic_whole = 359.72654936104453,
      lower = 631.9469166947569, upper = 554.4031699622988,
      lower_library = 631.9469166947569, upper_library = 568.3697709224765),
    ]),
]
