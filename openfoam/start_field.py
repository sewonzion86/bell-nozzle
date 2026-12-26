import json
import re
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from contour import radius
from make_case import P0, T0
from nozzle import GAMMA, R, along


def centres(case):
    text = (case / "0" / "C").read_text()
    body = text[text.index("internalField"):]
    n = int(re.search(r"\n(\d+)\n\(", body).group(1))
    rows = re.findall(r"\(([-+0-9.eE]+) ([-+0-9.eE]+) ([-+0-9.eE]+)\)", body)[:n]
    return np.array(rows, float)


def replace(path, kind, lines):
    text = path.read_text()
    block = f"internalField nonuniform List<{kind}>\n{len(lines)}\n(\n" + "\n".join(lines) + "\n);"
    path.write_text(re.sub(r"internalField uniform [^;]*;", lambda _: block, text, count=1))


def main(name):
    case = HERE / "runs" / name
    info = json.loads((case / "case.json").read_text())
    x = 1000 * centres(case)[:, 0]
    grid = np.linspace(x.min() - 1, x.max() + 1, 4000)
    r = np.maximum(radius(info["shape"], grid), 19.0)
    throat = 0.0
    m, p, t = along(grid, r, throat, info["back"] or None)
    temperature = T0 * np.interp(x, grid, t)
    speed = np.interp(x, grid, m) * np.sqrt(GAMMA * R * temperature)
    replace(case / "0" / "p", "scalar", ["%.6g" % v for v in P0 * np.interp(x, grid, p)])
    replace(case / "0" / "T", "scalar", ["%.6g" % v for v in temperature])
    replace(case / "0" / "U", "vector", ["(%.6g 0 0)" % v for v in speed])
    print(f"start field written for {len(x)} cells")


if __name__ == "__main__":
    main(sys.argv[1])
