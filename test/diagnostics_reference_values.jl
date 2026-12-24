# Reference values for the ESS and R-hat of src/diagnostics.jl: `ess` and `rhat` of MCMCDiagnosticTools 0.3.20,
# recorded on 2026-12-24 with Julia 1.10.12 in 64-bit arithmetic, on a processor that Julia names
# `znver3`. For one coordinate of `chains` chains of `draws` draws, as an array `x` of draws by chains
# by one parameter:
#
#   bulk        = ess(x; kind = :bulk)             bulk_all = ess(x; kind = :bulk, maxlag = draws)
#   tail        = ess(x; kind = :tail)             tail_all = ess(x; kind = :tail, maxlag = draws)
#   rhat        = rhat(x; kind = :rank)
#   basic       = ess(x; kind = :basic)
#   basic_whole = ess(x; kind = :basic, split_chains = 1, maxlag = draws)
#
# `bulk`, `tail`, `rhat` and `basic` are the library's defaults: each chain in two, and lags to 250 at most.
# The library has a last lag of its own besides: the length of a chain as it is summed, less 4
# (`ess_rhat.jl:482`). So the two with `_all` lift the 250 to `draws ÷ 2 - 4`, and `basic_whole`, which is of
# the values themselves on the chains as given, has lags to `draws - 4`. With 10 or 11 draws a chain that last
# lag is 1: the sum has the first autocorrelation and no pair after it.
# NaN is the library's answer where it gives none: with each chain in two that is fewer than 10 draws a chain,
# and it is a coordinate that never changes. For such a coordinate `basic` and `basic_whole` can depend on the
# processor: where the mean of the draws is not exact, as for the sixty copies of 0.3 of the case `still`, the
# order of its additions decides whether the draws equal it.
# The draws of every case are made by `reference_draws` of test/diagnostics_reference.jl.
#
# ArviZ's column for the same draws, `DIAGNOSTICS_ARVIZ`: arviz-stats 1.3.3 with numpy 2.5.5 and scipy
# 1.18.1 under Python 3.14.4, recorded on 2026-12-24. For one coordinate as an array `x` of
# chains by draws, with `chain_axis=0` and `draw_axis=1`:
#
#   bulk = array_stats.ess(x, method="bulk")          mean     = array_stats.ess(x, method="mean")
#   tail = array_stats.ess(x, method="tail", prob=(0.05, 0.95))
#   rhat = array_stats.rhat(x, method="rank")         identity = array_stats.ess(x, method="identity")
#
# `mean` is ArviZ's ESS of the values with each chain cut in two, as the library's `basic` is, and `identity`
# the same on the chains as given, as the library's `basic_whole` is. A string in place of a number is the class
# of ArviZ's refusal. The text of src/diagnostics.jl is held to the library's numbers, `DIAGNOSTICS_LIBRARY`;
# ArviZ's stand beside them.
const DIAGNOSTICS_LIBRARY = [
    (name = "independent", chains = 4, draws = 100, coordinates = [
     (kind = :normal, seed = 101, bulk = 407.01897617795726, tail = 341.6129958567503,
      rhat = 1.0010078053753213, bulk_all = 407.01897617795726, tail_all = 341.6129958567503,
      basic = 409.99133255342326, basic_whole = 402.29808838417),
     (kind = :normal, seed = 102, bulk = 410.243370429158, tail = 374.0192224379442,
      rhat = 0.9972752101648824, bulk_all = 410.243370429158, tail_all = 374.0192224379442,
      basic = 410.64414003397974, basic_whole = 405.4892217204933),
     (kind = :normal, seed = 103, bulk = 282.58507344568, tail = 356.5082236515974,
      rhat = 1.0113796005659412, bulk_all = 282.58507344568, tail_all = 356.5082236515974,
      basic = 286.15485935280367, basic_whole = 282.90709063144965),
    ]),
    (name = "autocorrelated", chains = 4, draws = 257, coordinates = [
     (kind = :short_memory, seed = 201, bulk = 263.05684098203403, tail = 621.7740889346397,
      rhat = 1.008057314070023, bulk_all = 263.05684098203403, tail_all = 621.7740889346397,
      basic = 262.9779482897844, basic_whole = 262.96882759051135),
     (kind = :long_memory, seed = 202, bulk = 14.105600606448993, tail = 35.44562970518291,
      rhat = 1.202563159436126, bulk_all = 14.105600606448993, tail_all = 35.44562970518291,
      basic = 14.530723579739485, basic_whole = 17.812828833325003),
    ]),
    (name = "disagreeing", chains = 4, draws = 60, coordinates = [
     (kind = :shifted, seed = 301, bulk = 14.064648695427096, tail = 141.24748692924382,
      rhat = 1.2547519360255786, bulk_all = 14.064648695427096, tail_all = 141.24748692924382,
      basic = 13.957152723848875, basic_whole = 5.9546818648900635),
     (kind = :shifted, seed = 302, bulk = 12.8430509904868, tail = 50.356942115094014,
      rhat = 1.2665917201466892, bulk_all = 12.8430509904868, tail_all = 50.356942115094014,
      basic = 12.576125934552486, basic_whole = 5.42908875776501),
    ]),
    (name = "ties", chains = 4, draws = 80, coordinates = [
     (kind = :tied, seed = 401, bulk = 340.023499694054, tail = 261.70902846967556,
      rhat = 1.0002175133718023, bulk_all = 340.023499694054, tail_all = 261.70902846967556,
      basic = 340.4807886532183, basic_whole = 328.74208636645255),
     (kind = :tied, seed = 402, bulk = 254.1680908490164, tail = 250.34382450657483,
      rhat = 1.0053551333920823, bulk_all = 254.1680908490164, tail_all = 250.34382450657483,
      basic = 252.30413257344986, basic_whole = 240.96714919598926),
    ]),
    (name = "one chain", chains = 1, draws = 50, coordinates = [
     (kind = :drifting, seed = 501, bulk = 4.9110472361943005, tail = 31.57097154403099,
      rhat = 1.2041751182919267, bulk_all = 4.9110472361943005, tail_all = 31.57097154403099,
      basic = 5.1024358264490015, basic_whole = 21.528705733743674),
     (kind = :normal, seed = 502, bulk = 57.44993419997429, tail = 62.536699941280084,
      rhat = 0.9955491620705269, bulk_all = 57.44993419997429, tail_all = 62.536699941280084,
      basic = 55.98459085269217, basic_whole = 55.29983706286418),
    ]),
    (name = "shortest", chains = 3, draws = 8, coordinates = [
     (kind = :normal, seed = 601, bulk = NaN, tail = NaN,
      rhat = 1.1172067906500054, bulk_all = NaN, tail_all = NaN,
      basic = NaN, basic_whole = 17.547551761850855),
     (kind = :normal, seed = 602, bulk = NaN, tail = NaN,
      rhat = 0.9792182192071964, bulk_all = NaN, tail_all = NaN,
      basic = NaN, basic_whole = 23.427733090187704),
    ]),
    (name = "odd", chains = 5, draws = 9, coordinates = [
     (kind = :normal, seed = 701, bulk = NaN, tail = NaN,
      rhat = 1.0138543590263827, bulk_all = NaN, tail_all = NaN,
      basic = NaN, basic_whole = 44.94032980422635),
    ]),
    (name = "constant", chains = 4, draws = 40, coordinates = [
     (kind = :constant, seed = 801, bulk = NaN, tail = NaN,
      rhat = NaN, bulk_all = NaN, tail_all = NaN,
      basic = NaN, basic_whole = NaN),
     (kind = :normal, seed = 802, bulk = 147.89112527560383, tail = 145.74913297905712,
      rhat = 1.0220933511797157, bulk_all = 147.89112527560383, tail_all = 145.74913297905712,
      basic = 143.63609515505385, basic_whole = 139.7946067496939),
    ]),
    (name = "heavy tails", chains = 4, draws = 200, coordinates = [
     (kind = :heavy, seed = 901, bulk = 559.9264359848602, tail = 685.9186280035408,
      rhat = 1.0051036946866754, bulk_all = 559.9264359848602, tail_all = 685.9186280035408,
      basic = 812.2561781192877, basic_whole = 805.1740935137265),
     (kind = :heavy, seed = 902, bulk = 710.6522890630448, tail = 603.6862990408545,
      rhat = 1.0008451628765187, bulk_all = 710.6522890630448, tail_all = 603.6862990408545,
      basic = 816.6865538737401, basic_whole = 808.3312729527582),
    ]),
    (name = "moving mean", chains = 4, draws = 100, coordinates = [
     (kind = :moving, seed = 1001, bulk = 22.068785123371345, tail = 339.8601276690946,
      rhat = 1.1405938569278011, bulk_all = 22.068785123371345, tail_all = 339.8601276690946,
      basic = 21.969870795893208, basic_whole = 69.9809391391673),
     (kind = :moving, seed = 1002, bulk = 20.333422725904203, tail = 110.12749792096194,
      rhat = 1.1554920293364794, bulk_all = 20.333422725904203, tail_all = 110.12749792096194,
      basic = 20.28414549853489, basic_whole = 52.5258928609385),
    ]),
    (name = "back and forth", chains = 4, draws = 20, coordinates = [
     (kind = :alternating, seed = 1101, bulk = 152.24719895935547, tail = 99.67186218211651,
      rhat = 1.086359029653847, bulk_all = 152.24719895935547, tail_all = 99.67186218211651,
      basic = 152.24719895935547, basic_whole = 152.24719895935547),
     (kind = :alternating, seed = 1102, bulk = 152.24719895935547, tail = 99.67186218211651,
      rhat = 0.9658416430181823, bulk_all = 152.24719895935547, tail_all = 99.67186218211651,
      basic = 152.24719895935547, basic_whole = 152.24719895935547),
    ]),
    (name = "slow", chains = 4, draws = 2000, coordinates = [
     (kind = :slower, seed = 1201, bulk = 42.84022576474651, tail = 128.14034198344928,
      rhat = 1.1307946067389572, bulk_all = 25.56837792297443, tail_all = 128.14034198344928,
      basic = 42.711351598626806, basic_whole = 33.47116957762495),
     (kind = :slowest, seed = 1202, bulk = 24.922175839504174, tail = 87.79406429786063,
      rhat = 1.3241225991079777, bulk_all = 10.930951815130353, tail_all = 61.11174990481315,
      basic = 24.178355949870845, basic_whole = 6.868470615023197),
    ]),
    (name = "tail at a draw", chains = 3, draws = 27, coordinates = [
     (kind = :normal, seed = 1301, bulk = 147.58337900985748, tail = 69.06838294448909,
      rhat = 0.9875697766025694, bulk_all = 147.58337900985748, tail_all = 69.06838294448909,
      basic = 147.58337900985748, basic_whole = 153.349364762757),
     (kind = :normal, seed = 1302, bulk = 89.76030722920882, tail = 79.63484848484818,
      rhat = 1.0532307386304873, bulk_all = 89.76030722920882, tail_all = 79.63484848484818,
      basic = 92.94338846819451, basic_whole = 50.92976611837999),
    ]),
    (name = "ten", chains = 4, draws = 10, coordinates = [
     (kind = :normal, seed = 1401, bulk = 42.71226261702044, tail = 20.618556701030926,
      rhat = 1.0994445609444787, bulk_all = 42.71226261702044, tail_all = 20.618556701030926,
      basic = 41.103538518092066, basic_whole = 41.298066894293456),
     (kind = :normal, seed = 1402, bulk = 64.08239965311849, tail = 64.08239965311849,
      rhat = 1.0040531088619955, bulk_all = 64.08239965311849, tail_all = 64.08239965311849,
      basic = 64.08239965311849, basic_whole = 37.423617224291434),
    ]),
    (name = "eleven", chains = 4, draws = 11, coordinates = [
     (kind = :normal, seed = 1501, bulk = 46.91535430571393, tail = 46.57534246575342,
      rhat = 1.0795890895129838, bulk_all = 46.91535430571393, tail_all = 46.57534246575342,
      basic = 49.801439327062155, basic_whole = 71.72007211015467),
     (kind = :normal, seed = 1502, bulk = 38.70007039662793, tail = 31.562500000000004,
      rhat = 1.0953239880364993, bulk_all = 38.70007039662793, tail_all = 31.562500000000004,
      basic = 38.53631785061626, basic_whole = 24.117608725920707),
    ]),
    (name = "period five", chains = 4, draws = 100, coordinates = [
     (kind = :five_tight, seed = 1601, bulk = 630.3431008696333, tail = 463.9454481725775,
      rhat = 0.991442594483373, bulk_all = 630.3431008696333, tail_all = 463.9454481725775,
      basic = 1040.823996531185, basic_whole = 1040.823996531185),
     (kind = :five_loose, seed = 1602, bulk = 582.3430485225705, tail = 459.98880143846304,
      rhat = 0.9957702293116717, bulk_all = 582.3430485225705, tail_all = 459.98880143846304,
      basic = 929.8497043378873, basic_whole = 837.0712480168945),
    ]),
    (name = "still", chains = 4, draws = 60, coordinates = [
     (kind = :still, seed = 1701, bulk = NaN, tail = NaN,
      rhat = NaN, bulk_all = NaN, tail_all = NaN,
      basic = 8.661743964158303, basic_whole = 4.148518525752458),
    ]),
]
const DIAGNOSTICS_ARVIZ = [
    (name = "independent", chains = 4, draws = 100, coordinates = [
     (kind = :normal, seed = 101, bulk = 407.0189761779575, tail = 341.6129958567503, rhat = 1.0010078053753213, mean = 409.99133255342326, identity = 402.29808838417),
     (kind = :normal, seed = 102, bulk = 410.2433704291582, tail = 374.0192224379442, rhat = 0.9972752101648824, mean = 410.6441400339797, identity = 405.48922172049333),
     (kind = :normal, seed = 103, bulk = 282.5850734456799, tail = 356.50822365159723, rhat = 1.0113796005659412, mean = 286.15485935280384, identity = 282.9070906314495),
    ]),
    (name = "autocorrelated", chains = 4, draws = 257, coordinates = [
     (kind = :short_memory, seed = 201, bulk = 263.0927807473969, tail = 621.7740889346397, rhat = 1.0080606596046064, mean = 262.9779482897843, identity = 262.96882759051135),
     (kind = :long_memory, seed = 202, bulk = 14.09544223893235, tail = 35.445629705182924, rhat = 1.2027670817631064, mean = 14.530723579739503, identity = 17.812828833325),
    ]),
    (name = "disagreeing", chains = 4, draws = 60, coordinates = [
     (kind = :shifted, seed = 301, bulk = 14.06464869542709, tail = 141.24748692924376, rhat = 1.2547519360255788, mean = 13.957152723848877, identity = 5.954681864890064),
     (kind = :shifted, seed = 302, bulk = 12.843050990486791, tail = 50.35694211509394, rhat = 1.2665917201466894, mean = 12.576125934552483, identity = 5.429088757765006),
    ]),
    (name = "ties", chains = 4, draws = 80, coordinates = [
     (kind = :tied, seed = 401, bulk = 340.023499694054, tail = 261.70902846967545, rhat = 1.0002175133718025, mean = 340.480788653218, identity = 328.74208636645267),
     (kind = :tied, seed = 402, bulk = 254.16809084901658, tail = 250.3438245065748, rhat = 1.0053551333920823, mean = 252.30413257344975, identity = 240.96714919598935),
    ]),
    (name = "one chain", chains = 1, draws = 50, coordinates = [
     (kind = :drifting, seed = 501, bulk = 4.550079101627622, tail = 31.57097154403098, rhat = NaN, mean = 4.729365734954758, identity = 21.528705733743667),
     (kind = :normal, seed = 502, bulk = 57.44993419997428, tail = 62.53669994128008, rhat = NaN, mean = 55.98459085269214, identity = 55.299837062864206),
    ]),
    (name = "shortest", chains = 3, draws = 8, coordinates = [
     (kind = :normal, seed = 601, bulk = 33.12506980107854, tail = 33.12506980107854, rhat = 1.1172067906500054, mean = 33.12506980107854, identity = 17.547551761850862),
     (kind = :normal, seed = 602, bulk = 33.12506980107854, tail = 33.12506980107854, rhat = 0.9792182192071965, mean = 33.12506980107854, identity = 23.427733090187694),
    ]),
    (name = "odd", chains = 5, draws = 9, coordinates = [
     (kind = :normal, seed = 701, bulk = 64.08239965311849, tail = 64.08239965311849, rhat = 1.0139593179003954, mean = 64.08239965311849, identity = 44.94032980422633),
    ]),
    (name = "constant", chains = 4, draws = 40, coordinates = [
     (kind = :constant, seed = 801, bulk = 160.0, tail = 160.0, rhat = NaN, mean = 160.0, identity = 160.0),
     (kind = :normal, seed = 802, bulk = 147.89112527560377, tail = 145.74913297905712, rhat = 1.0220933511797157, mean = 143.63609515505388, identity = 139.7946067496939),
    ]),
    (name = "heavy tails", chains = 4, draws = 200, coordinates = [
     (kind = :heavy, seed = 901, bulk = 559.9264359848601, tail = 685.9186280035406, rhat = 1.0051036946866754, mean = 812.2561781192876, identity = 805.1740935137268),
     (kind = :heavy, seed = 902, bulk = 710.6522890630448, tail = 603.6862990408541, rhat = 1.0008451628765187, mean = 816.6865538737401, identity = 808.3312729527582),
    ]),
    (name = "moving mean", chains = 4, draws = 100, coordinates = [
     (kind = :moving, seed = 1001, bulk = 22.068785123371335, tail = 339.8601276690948, rhat = 1.1405938569278011, mean = 21.969870795893204, identity = 69.98093913916725),
     (kind = :moving, seed = 1002, bulk = 20.33342272590418, tail = 110.12749792096206, rhat = 1.1554920293364797, mean = 20.2841454985349, identity = 52.525892860938406),
    ]),
    (name = "back and forth", chains = 4, draws = 20, coordinates = [
     (kind = :alternating, seed = 1101, bulk = 152.24719895935547, tail = 99.67186218211647, rhat = 1.086359029653847, mean = 152.24719895935547, identity = 152.24719895935547),
     (kind = :alternating, seed = 1102, bulk = 152.24719895935547, tail = 99.67186218211651, rhat = 0.9658416430181823, mean = 152.24719895935547, identity = 152.24719895935547),
    ]),
    (name = "slow", chains = 4, draws = 2000, coordinates = [
     (kind = :slower, seed = 1201, bulk = 25.568377922974456, tail = 128.1403419834493, rhat = 1.1307946067389572, mean = 25.084295571299513, identity = 33.47116957762466),
     (kind = :slowest, seed = 1202, bulk = 10.93095181513023, tail = 61.11174990481321, rhat = 1.3241225991079777, mean = 10.456714930501175, identity = 6.868470615023201),
    ]),
    (name = "tail at a draw", chains = 3, draws = 27, coordinates = [
     (kind = :normal, seed = 1301, bulk = 147.58337900985745, tail = 69.06838294448914, rhat = 0.9843517195140393, mean = 147.58337900985745, identity = 153.3493647627569),
     (kind = :normal, seed = 1302, bulk = 89.63129614394593, tail = 79.63484848484838, rhat = 1.057965450239668, mean = 92.94338846819451, identity = 50.929766118380044),
    ]),
    (name = "ten", chains = 4, draws = 10, coordinates = [
     (kind = :normal, seed = 1401, bulk = 42.695671938594174, tail = 19.70443349753694, rhat = 1.0994445609444785, mean = 41.022701296765625, identity = 41.29806689429346),
     (kind = :normal, seed = 1402, bulk = 64.08239965311849, tail = 64.08239965311849, rhat = 1.0040531088619953, mean = 64.08239965311849, identity = 37.423617224291476),
    ]),
    (name = "eleven", chains = 4, draws = 11, coordinates = [
     (kind = :normal, seed = 1501, bulk = 42.738648770205856, tail = 46.575342465753444, rhat = 1.077760052454464, mean = 46.04758958793002, identity = 71.72007211015467),
     (kind = :normal, seed = 1502, bulk = 39.94828670563647, tail = 31.562499999999993, rhat = 1.0910154605520757, mean = 39.74607749039668, identity = 20.584808119537076),
    ]),
    (name = "period five", chains = 4, draws = 100, coordinates = [
     (kind = :five_tight, seed = 1601, bulk = 630.3431008696335, tail = 463.9454481725773, rhat = 0.9914425944833731, mean = 1040.823996531185, identity = 1040.823996531185),
     (kind = :five_loose, seed = 1602, bulk = 582.3430485225709, tail = 459.98880143846304, rhat = 0.9957702293116717, mean = 929.8497043378864, identity = 837.0712480168987),
    ]),
    (name = "still", chains = 4, draws = 60, coordinates = [
     (kind = :still, seed = 1701, bulk = 240.0, tail = 240.0, rhat = NaN, mean = 240.0, identity = 240.0),
    ]),
]
