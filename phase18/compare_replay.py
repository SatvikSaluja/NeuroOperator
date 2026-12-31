"""Compare an isolated resume against committed score tables, not timing logs."""

from pathlib import Path
import sys, hashlib
import pandas as pd

p = Path("phase18")
q = Path(sys.argv[1]) / "phase18"


def digest(f):
    with f.open("rb") as g:
        return hashlib.file_digest(g, "sha256").hexdigest()


if not (q / "neural_fresh_scores.csv").is_file() or q.resolve() == p.resolve():
    raise ValueError("Expected a separate archive containing phase18 scores")
matches = 0
numeric = 0
for t in sorted(q.glob("*.csv")):
    current = p / t.name
    if digest(t) != digest(current):
        a, b = (pd.read_csv(x) for x in [t, current])
        pd.testing.assert_frame_equal(a, b, atol=1e-6, rtol=0)
        numeric += 1
        print(t.name, "matches within absolute tolerance 1e-6")
    else:
        matches += 1
print(matches, "identical CSV files,", numeric, "additional numeric matches")
print(
    "Remaining files created outside replay:",
    sorted(x.name for x in p.glob("*.csv") if not (q / x.name).exists()),
)
