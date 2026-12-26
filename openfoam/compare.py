import csv
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
name = sys.argv[1]
new = json.loads((HERE / "out" / f"{name}.json").read_text())
own = {r["shape"]: r for r in csv.DictReader(open(HERE.parent / "results" / "own_solver.csv"))}[new["shape"]]
stored = {r["name"]: r for r in csv.DictReader(open(HERE.parent / "results" / "openfoam.csv"))}.get(name)
bad = 0
print(f"{'':22s}{'this run':>10s}{'stored':>10s}{'own solver':>12s}")
for key, limit in (("thrust_coefficient", 0.012), ("thrust_per_flow", 0.006), ("exit_mach", 0.02)):
    a, b, c = new[key], float(stored[key]) if stored else new[key], float(own[key])
    ok = abs(a / b - 1) < limit and abs(a / c - 1) < limit
    bad += not ok
    print(f"{key:22s}{a:10.4f}{b:10.4f}{c:12.4f}  {'ok' if ok else 'DIFFERENT'}")
sys.exit(1 if bad else 0)
