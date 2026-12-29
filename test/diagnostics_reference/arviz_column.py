"""ArviZ's column for the same draws: arviz-stats' bulk ESS, tail ESS and rank R-hat of every line of draws.tsv,
and its ESS of the mean and of the values themselves.

    python3 arviz_column.py OUT

A second process beside make_library_reference.jl, which wrote OUT/draws.tsv and
OUT/diagnostics_library_reference.jl. It needs numpy and arviz-stats 1.3.3, as python/rkm_diagnostics.py of
ReactiveKernelMethods calls them, and it stops if the version is another one. It writes two files into OUT and
nothing anywhere else:

    arviz_column.tsv                 a line a coordinate: the case, the kind, the seed, then bulk, tail, rhat, mean
                                     and identity
    diagnostics_reference_values.jl  the library's literals as they are, with ArviZ's versions and calls added to
                                     the header and ArviZ's column added as a second constant, DIAGNOSTICS_ARVIZ

Where ArviZ gives no number the field is nan (NaN in the literals); where it refuses the input the field is the
class of the refusal (a string in the literals).
"""
import platform
import sys
from datetime import date
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path

sys.dont_write_bytecode = True

import numpy as np
from arviz_stats.base import array_stats

found = version("arviz-stats")
if found != "1.3.3":
    sys.exit(f"arviz-stats is {found} here, and the values are to be those of 1.3.3")
if len(sys.argv) != 2:
    sys.exit("usage: python3 arviz_column.py OUT")
out = Path(sys.argv[1])
try:
    scipy = version("scipy")
except PackageNotFoundError:
    scipy = "absent"

# `mean` is ArviZ's ESS of the values with each chain cut in two, and `identity` the same on the chains as given.
COLUMNS = (
    ("bulk", array_stats.ess, {"method": "bulk"}),
    ("tail", array_stats.ess, {"method": "tail", "prob": (0.05, 0.95)}),
    ("rhat", array_stats.rhat, {"method": "rank"}),
    ("mean", array_stats.ess, {"method": "mean"}),
    ("identity", array_stats.ess, {"method": "identity"}),
)


def number(function, ary, **kwargs):
    try:
        return float(function(ary, chain_axis=0, draw_axis=1, **kwargs))
    except Exception as refusal:  # noqa: BLE001 - the refusal is the answer to record
        return type(refusal).__name__


def julia(x):
    """A value as a Julia literal."""
    if isinstance(x, str):
        return f'"{x}"'
    if x != x:
        return "NaN"
    if x in (float("inf"), float("-inf")):
        return "Inf" if x > 0 else "-Inf"
    return repr(x)


rows = []
with open(out / "draws.tsv", encoding="utf-8") as lines:
    for line in lines:
        name, kind, seed, chains, draws, values = line.rstrip("\n").split("\t")
        ary = np.array([float(x) for x in values.split(" ")]).reshape(int(chains), int(draws))
        rows.append((name, kind, seed, chains, draws, [number(f, ary, **kwargs) for _, f, kwargs in COLUMNS]))

library = (out / "diagnostics_library_reference.jl").read_text(encoding="utf-8").split("\n")
held = sum(row.lstrip().startswith("(kind = ") for row in library)
if held != len(rows):
    sys.exit(f"draws.tsv has {len(rows)} coordinates and the library's literals have {held}: not one run's files")

with open(out / "arviz_column.tsv", "w", encoding="utf-8") as io:
    print(f"# arviz-stats {found}, numpy {np.__version__}, scipy {scipy}, Python {platform.python_version()}: "
          "case, kind, seed, " + ", ".join(c for c, _, _ in COLUMNS), file=io)
    for name, kind, seed, _, _, values in rows:
        print(name, kind, seed, *(repr(v) if isinstance(v, float) else v for v in values), sep="\t", file=io)

header = [
    "",
    f"ArviZ's column for the same draws, `DIAGNOSTICS_ARVIZ`: arviz-stats {found} with numpy {np.__version__} and scipy",
    f"{scipy} under Python {platform.python_version()}, recorded on {date.today().isoformat()}. For one coordinate as an array `x` of",
    "chains by draws, with `chain_axis=0` and `draw_axis=1`:",
    "",
    '  bulk = array_stats.ess(x, method="bulk")          mean     = array_stats.ess(x, method="mean")',
    '  tail = array_stats.ess(x, method="tail", prob=(0.05, 0.95))',
    '  rhat = array_stats.rhat(x, method="rank")         identity = array_stats.ess(x, method="identity")',
    "",
    "`mean` is ArviZ's ESS of the values with each chain cut in two, as the library's `basic` is, and `identity`",
    "the same on the chains as given, as the library's `basic_whole` is. A string in place of a number is the class",
    "of ArviZ's refusal. The text of src/diagnostics.jl is held to the library's numbers, `DIAGNOSTICS_LIBRARY`;",
    "ArviZ's stand beside them.",
]
first = next(i for i, row in enumerate(library) if not row.startswith("#"))
with open(out / "diagnostics_reference_values.jl", "w", encoding="utf-8") as io:
    for row in library[:first]:
        print(row, file=io)
    for row in header:
        print(("# " + row).rstrip(), file=io)
    for row in library[first:]:
        if row:
            print(row, file=io)
    print("const DIAGNOSTICS_ARVIZ = [", file=io)
    case = None
    for name, kind, seed, chains, draws, values in rows:
        if name != case:
            if case is not None:
                print("    ]),", file=io)
            case = name
            print(f'    (name = "{name}", chains = {chains}, draws = {draws}, coordinates = [', file=io)
        fields = ", ".join(f"{c} = {julia(v)}" for (c, _, _), v in zip(COLUMNS, values))
        print(f"     (kind = :{kind}, seed = {seed}, {fields}),", file=io)
    print("    ]),", file=io)
    print("]", file=io)

print(f"arviz-stats {found}, numpy {np.__version__}, scipy {scipy}, Python {platform.python_version()}: "
      f"{len(rows)} coordinates")
print("wrote", out / "arviz_column.tsv", "and", out / "diagnostics_reference_values.jl")
