import re
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from contour import wall
from grid import blocks, first_guess, middle, nodes
from make_case import P0, T0
from nozzle import R


def in_file_order(values, columns):
    out, k = [], 0
    for n in columns:
        out.append(values[:, k:k + n].reshape(-1, *values.shape[2:]))
        k += n
    return np.concatenate(out)


def replace(path, kind, lines):
    block = f"internalField nonuniform List<{kind}>\n{len(lines)}\n(\n" + "\n".join(lines) + "\n);"
    path.write_text(re.sub(r"internalField uniform [^;]*;", lambda _: block, path.read_text(), count=1))


def main(name, shape, fine):
    case = HERE / "runs" / name
    x, r = nodes(shape, fine)
    t, p, ux, ur = first_guess(middle(x), middle(r), wall(shape))
    columns = [b["n"] for b in blocks(shape, fine)[0]]
    t, p, ux, ur = (in_file_order(v, columns) for v in (t, p, ux, ur))
    scale = np.sqrt(R * T0)
    replace(case / "0" / "p", "scalar", ["%.6g" % v for v in P0 * p])
    replace(case / "0" / "T", "scalar", ["%.6g" % v for v in T0 * t])
    replace(case / "0" / "U", "vector", ["(%.6g %.6g 0)" % v for v in zip(scale * ux, scale * ur)])


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2], float(sys.argv[3]))
