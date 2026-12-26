import base64
import gzip
import json
import re
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from contour import EXIT, THROAT
from make_case import P0, T0
from nozzle import GAMMA, R, describe, mach, mass_flow, pressure_ratio, thrust_coefficient
from start_field import centres


def read(path, vector=False):
    text = path.read_text()
    body = text[text.index("internalField"):]
    n = int(re.search(r"\n(\d+)\n\(", body).group(1))
    start = body.index("(", body.index(f"\n{n}\n")) + 1
    if vector:
        return np.array(re.findall(r"\(([-+0-9.eE]+) ([-+0-9.eE]+) ([-+0-9.eE]+)\)", body[start:])[:n], float)
    return np.array(body[start:].split()[:n], float)


def ordered(values, columns, rows):
    out, k = [], 0
    for n in columns:
        out.append(values[k:k + n * rows].reshape(rows, n, *values.shape[1:]))
        k += n * rows
    return np.concatenate(out, axis=1)


def snapshot(case, time, info):
    folder = case / time
    get = lambda f, v=False: ordered(read(folder / f, v), info["columns"], info["rows"])
    p, t, u = get("p"), get("T"), get("U", True)
    speed = np.linalg.norm(u, axis=2)
    return p, t, u, speed / np.sqrt(GAMMA * R * t)


def crossing(x, m):
    k = np.nonzero((m[:-1] >= 1) & (m[1:] < 1))[0]
    if not len(k):
        return None
    k = k[-1]
    return float(x[k] + (m[k] - 1) / (m[k] - m[k + 1]) * (x[k + 1] - x[k]))


def numbers(p, t, u, m, x, info):
    rows = info["rows"]
    edge = np.arange(rows + 1) / rows * EXIT / 1000
    area = np.pi * (edge[1:] ** 2 - edge[:-1] ** 2)
    pe, te, ue, me = p[:, -1], t[:, -1], u[:, -1, 0], m[:, -1]
    flow = pe / (R * te) * ue * area
    throat = np.pi * (THROAT / 1000) ** 2
    total = pe / pressure_ratio(me)
    out = {
        "mass_flow": float(flow.sum()),
        "flow_against_theory": float(flow.sum() / mass_flow(P0, T0, throat)),
        "exit_mach": float((me * flow).sum() / flow.sum()),
        "exit_total_pressure": float((total * flow).sum() / flow.sum() / P0),
        "thrust_coefficient": float(((flow * ue + (pe - info["back"] * P0) * area).sum()) / (P0 * throat)),
        "exit_mach_axis": float(me[0]),
        "exit_mach_wall": float(me[-1]),
        "exit_pressure_mean": float((pe * area).sum() / area.sum() / P0),
    }
    if info["back"]:
        s = [crossing(x[j], m[j]) for j in range(rows)]
        ring = (np.arange(rows) + 0.5)
        good = [k for k in range(rows) if s[k] is not None]
        out["shock_axis_mm"], out["shock_wall_mm"] = s[0], s[-1]
        out["shock_mean_mm"] = float(np.average([s[k] for k in good], weights=ring[good])) if good else None
    return out


def main(name):
    case = HERE / "runs" / name
    info = json.loads((case / "case.json").read_text())
    c = ordered(centres(case), info["columns"], info["rows"]) * 1000
    times = sorted((d.name for d in case.iterdir() if re.fullmatch(r"[0-9.]+(e-?[0-9]+)?", d.name) and float(d.name) > 0), key=float)
    history = [{"time_ms": 1000 * float(time), **numbers(*snapshot(case, time, info), c[:, :, 0], info)} for time in times]
    p, t, u, m = snapshot(case, times[-1], info)
    out = {**info, **history[-1], "cells": int(p.size), "history": history}
    ratio = (EXIT / THROAT) ** 2
    out["thrust_against_theory"] = out["thrust_coefficient"] / thrust_coefficient(ratio, info["back"]) if not info["back"] else None
    folder = HERE / "out"
    folder.mkdir(exist_ok=True)
    (folder / f"{name}.json").write_text(json.dumps(out, indent=1))
    pack = np.stack([c[:, :, 0], np.hypot(c[:, :, 1], c[:, :, 2]), m, np.log10(p / P0), t / T0, u[:, :, 1] / 1000]).astype("<f2")
    np.save(folder / f"{name}.npy", pack)
    print(json.dumps({k: v for k, v in out.items() if k != "history"}))
    for h in history:
        print("history", name, " ".join(f"{k}={v:.5g}" for k, v in h.items() if v is not None))
    text = base64.b64encode(gzip.compress(pack.tobytes(), 9)).decode()
    parts = [text[i:i + 6000] for i in range(0, len(text), 6000)]
    print("PACK", name, *pack.shape, len(parts))
    for i, q in enumerate(parts):
        print("PART", name, i, q)
    print("JSON", name, base64.b64encode(json.dumps(out).encode()).decode())


if __name__ == "__main__":
    main(sys.argv[1])
