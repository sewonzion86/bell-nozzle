import base64
import gzip
import json
import re
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from flow import mach_number, summary
from grid import nodes
from make_case import P0, T0
from nozzle import R


def read(path, vector=False):
    body = path.read_text()
    body = body[body.index("internalField"):]
    head = re.search(r"\n(\d+)\s*\n\(", body)
    n, body = int(head.group(1)), body[head.end():]
    if vector:
        return np.array(re.findall(r"\(([-+0-9.eE]+) ([-+0-9.eE]+) ([-+0-9.eE]+)\)", body)[:n], float)
    return np.array(body.split()[:n], float)


def by_row(values, columns, rows):
    out, k = [], 0
    for n in columns:
        out.append(values[k:k + n * rows].reshape(rows, n, *values.shape[1:]))
        k += n * rows
    return np.concatenate(out, axis=1)


def snapshot(case, time, info):
    p, t = (by_row(read(case / time / f), info["columns"], info["rows"]) for f in ("p", "T"))
    u = by_row(read(case / time / "U", True), info["columns"], info["rows"]) / np.sqrt(R * T0)
    x, r = nodes(info["shape"], info["fine"])
    return {"x": x, "r": r, "pressure": p / P0, "density": p / P0 * T0 / t, "ux": u[..., 0], "ur": u[..., 1]}


def main(name):
    case = HERE / "runs" / name
    info = json.loads((case / "case.json").read_text())
    times = sorted((d.name for d in case.iterdir() if d.name.isdigit() and d.name != "0"), key=int)
    out = [{"step": int(t), **summary(snapshot(case, t, info))} for t in times]
    for q in out:
        print("history", name, " ".join(f"{k}={v:.5g}" for k, v in q.items()))
    s = snapshot(case, times[-1], info)
    folder = HERE / "out"
    folder.mkdir(exist_ok=True)
    late = out[len(out) // 2:]
    mean = {k: float(np.mean([q[k] for q in late])) for k in late[0] if k != "step"}
    swing = (max(q["thrust_coefficient"] for q in late) - min(q["thrust_coefficient"] for q in late)) / 2 / mean["thrust_coefficient"]
    result = {**info, "cells": int(s["pressure"].size), **mean, "swing": float(swing)}
    (folder / f"{name}.json").write_text(json.dumps(result, indent=1))
    np.savez_compressed(folder / f"{name}.npz", **{k: v.astype("f4") for k, v in s.items()})
    pack = np.stack([mach_number(s), np.log10(s["pressure"])]).astype("<f2")
    text = base64.b64encode(gzip.compress(pack.tobytes(), 9)).decode()
    print("JSON", name, json.dumps(result))
    print("PACK", name, *pack.shape)
    for i in range(0, len(text), 6000):
        print("PART", name, i // 6000, text[i:i + 6000])


if __name__ == "__main__":
    main(sys.argv[1])
