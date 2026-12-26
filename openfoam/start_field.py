import json
import re
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from contour import radius
from make_case import P0, T0
from nozzle import GAMMA, R, along, pressure_ratio, temperature_ratio

FASTEST = 3.0


def listing(path):
    text = path.read_text()
    text = text[text.index("// * * *"):] if "// * * *" in text else text
    n = re.search(r"\n(\d+)\s*\n?\(", text)
    return int(n.group(1)), text[n.end():]


def centres(case):
    mesh = case / "constant" / "polyMesh"
    n, body = listing(mesh / "points")
    points = np.array(re.findall(r"\(([-+0-9.eE]+) ([-+0-9.eE]+) ([-+0-9.eE]+)\)", body)[:n], float)
    n, body = listing(mesh / "faces")
    faces = [np.array(f.split(), int) for f in re.findall(r"\d+\(([0-9 ]+)\)", body)[:n]]
    pairs = []
    for name in ("owner", "neighbour"):
        n, body = listing(mesh / name)
        cells = np.array(body[:body.index(")")].split()[:n], int)
        for c, f in zip(cells, faces):
            pairs.append(np.c_[np.full(len(f), c), f])
    pairs = np.unique(np.vstack(pairs), axis=0)
    count = np.bincount(pairs[:, 0])
    return np.array([np.bincount(pairs[:, 0], points[pairs[:, 1], k]) / count for k in range(3)]).T


def replace(path, kind, lines):
    text = path.read_text()
    block = f"internalField nonuniform List<{kind}>\n{len(lines)}\n(\n" + "\n".join(lines) + "\n);"
    path.write_text(re.sub(r"internalField uniform [^;]*;", lambda _: block, text, count=1))


def main(name):
    case = HERE / "runs" / name
    info = json.loads((case / "case.json").read_text())
    c = 1000 * centres(case)
    x, height = c[:, 0], np.hypot(c[:, 1], c[:, 2])
    grid = np.linspace(x.min() - 1, x.max() + 1, 4000)
    r = np.maximum(radius(info["shape"], grid), 19.0)
    throat = 0.0
    m, p, t = along(grid, r, throat, info["back"] or None)
    m = np.minimum(m, FASTEST)
    if not info["back"]:
        p, t = pressure_ratio(m), temperature_ratio(m)
    slope = np.arctan(np.interp(x, grid, np.gradient(r, grid)))
    turn = slope * height / np.interp(x, grid, r)
    temperature = T0 * np.interp(x, grid, t)
    speed = np.interp(x, grid, m) * np.sqrt(GAMMA * R * temperature)
    replace(case / "0" / "p", "scalar", ["%.6g" % v for v in P0 * np.interp(x, grid, p)])
    replace(case / "0" / "T", "scalar", ["%.6g" % v for v in temperature])
    replace(case / "0" / "U", "vector", ["(%.6g %.6g 0)" % v for v in zip(speed * np.cos(turn), speed * np.sin(turn))])
    print(f"start field written for {len(x)} cells")


if __name__ == "__main__":
    main(sys.argv[1])
