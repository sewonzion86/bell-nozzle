import argparse
import csv
import struct
import subprocess
import tempfile
from pathlib import Path

import numpy as np

from contour import NAMES, SHAPES, THROAT, wall
from grid import first_guess, middle, nodes
from nozzle import GAMMA, pressure_ratio, thrust_coefficient

HERE = Path(__file__).resolve().parent


def program():
    exe, source = HERE / "solver" / "nozzle2d", HERE / "solver" / "nozzle2d.c"
    if not exe.exists() or exe.stat().st_mtime < source.stat().st_mtime:
        subprocess.run(["gcc", "-O3", "-march=native", "-ffast-math", "-fno-finite-math-only", "-o", exe, source, "-lm"], check=True)
    return exe


def solve(shape, fine=1.0, steps=5000, courant=0.4):
    x, r = nodes(shape, fine)
    t, p, ux, ur = first_guess(middle(x), middle(r), wall(shape))
    start = np.stack([p / t, ux, ur, p], axis=2)
    with tempfile.TemporaryDirectory() as folder:
        a, b = Path(folder) / "in", Path(folder) / "out"
        a.write_bytes(struct.pack("ii", x.shape[1] - 1, x.shape[0] - 1) + (x / 1000).tobytes() + (r / 1000).tobytes() + start.tobytes())
        run = subprocess.run([program(), a, b, str(courant), str(steps)], capture_output=True, text=True)
        if run.returncode:
            raise RuntimeError(run.stderr)
        w = np.fromfile(b).reshape(start.shape)
    return {"x": x, "r": r, "density": w[..., 0], "ux": w[..., 1], "ur": w[..., 2], "pressure": w[..., 3], "change": float(run.stdout.split()[-1])}


def mach_number(s):
    return np.hypot(s["ux"], s["ur"]) / np.sqrt(GAMMA * s["pressure"] / s["density"])


def summary(s):
    r, m = s["r"][:, -1] / 1000, mach_number(s)[:, -1]
    ring, throat = np.pi * (r[1:] ** 2 - r[:-1] ** 2), np.pi * (THROAT / 1000) ** 2
    rho, u, p = (s[k][:, -1] for k in ("density", "ux", "pressure"))
    flow = rho * u * ring
    ideal = np.sqrt(GAMMA) * (2 / (GAMMA + 1)) ** ((GAMMA + 1) / 2 / (GAMMA - 1)) * throat
    thrust = float((flow * u + p * ring).sum() / throat)
    share = float(flow.sum() / ideal)
    best = thrust_coefficient((r[-1] * 1000 / THROAT) ** 2)
    return {
        "thrust_coefficient": thrust,
        "against_theory": thrust / best,
        "flow_share": share,
        "thrust_per_flow": thrust / share / best,
        "exit_mach": float((m * flow).sum() / flow.sum()),
        "exit_mach_axis": float(m[0]),
        "exit_mach_wall": float(m[-1]),
        "exit_total_pressure": float((p / pressure_ratio(m) * flow).sum() / flow.sum()),
    }


if __name__ == "__main__":
    a = argparse.ArgumentParser(description="Flow through the three nozzle shapes")
    a.add_argument("--fine", type=float, default=1.0)
    a.add_argument("--steps", type=int, default=6000)
    a.add_argument("--save", action="store_true")
    o = a.parse_args()
    rows = []
    for shape in SHAPES:
        s = solve(shape, o.fine, o.steps)
        rows.append({"shape": shape, "cells": s["pressure"].size, **summary(s)})
        q = rows[-1]
        print(f"{NAMES[shape]:22s} thrust coefficient {q['thrust_coefficient']:.4f} = {100 * q['against_theory']:.1f}% of theory, flow {100 * q['flow_share']:.1f}%, thrust per kilogram {100 * q['thrust_per_flow']:.1f}%, last change {s['change']:.0e}")
        if o.save:
            np.savez_compressed(HERE / "results" / f"flow_{shape}.npz", **{k: v.astype("f4") for k, v in s.items() if k != "change"})
    if o.save:
        with open(HERE / "results" / "own_solver.csv", "w", newline="") as f:
            w = csv.DictWriter(f, rows[0])
            w.writeheader()
            w.writerows({k: f"{v:.5f}" if isinstance(v, float) else v for k, v in q.items()} for q in rows)
