import csv
import math
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
THROAT, EXIT = 19.0, 117.43
PARABOLA = {"length": 350.52, "corner": (65.583, 56.860), "chamber": 42.59, "cone": 30.0, "arc": 1.5 * THROAT, "inlet": -73.43}


def cad_wall(path=HERE / "cad" / "cad-nozzle-inner-wall.csv"):
    rows = [(float(r["x_mm"]), float(r["r_mm"])) for r in csv.DictReader(open(path))]
    return np.array(rows)


def parabola(n=201):
    t = np.linspace(0, 1, n)
    qx, qy = PARABOLA["corner"]
    return np.c_[2 * t * (1 - t) * qx + t ** 2 * PARABOLA["length"], (1 - t) ** 2 * THROAT + 2 * t * (1 - t) * qy + t ** 2 * EXIT]


def parts(shape):
    if shape == "parabola":
        a, arc = math.radians(PARABOLA["cone"]), PARABOLA["arc"]
        s = np.linspace(-a, 0, 41)
        bend = np.c_[arc * np.sin(s), THROAT + arc * (1 - np.cos(s))]
        start = bend[0, 0] - (PARABOLA["chamber"] - bend[0, 1]) / math.tan(a)
        bell = parabola()
        return {
            "chamber": np.array([[PARABOLA["inlet"], PARABOLA["chamber"]], [start, PARABOLA["chamber"]]]),
            "cone": np.array([[start, PARABOLA["chamber"]], bend[0]]),
            "throat": bend,
            "bell": bell,
        }
    from scipy.interpolate import CubicSpline
    w = cad_wall()
    corner = int(np.argmax(w[:, 1] < THROAT + 0.01)) + 1
    s = np.r_[0, np.cumsum(np.hypot(*np.diff(w[corner:], axis=0).T))]
    fine = np.linspace(0, s[-1], 301)
    bell = np.c_[CubicSpline(s, w[corner:, 0])(fine), CubicSpline(s, w[corner:, 1])(fine)]
    return {"chamber": w[:2], "cone": w[1:3], "throat": w[2:4], "bell": bell}


def wall(shape):
    p = parts(shape)
    return np.vstack([p["chamber"], p["cone"][1:], p["throat"][1:], p["bell"][1:]])


def radius(shape, x):
    w = wall(shape)
    return np.interp(x, w[:, 0], w[:, 1])


def angle(shape):
    b = parts(shape)["bell"]
    d = np.diff(b, axis=0)
    return np.degrees(np.arctan2(d[:, 1], d[:, 0]))


if __name__ == "__main__":
    for shape in ("parabola", "cad"):
        b, a = parts(shape)["bell"], angle(shape)
        print(f"{shape:9s} throat {b[0, 1]:.1f} mm, exit {b[-1, 1]:.2f} mm, area ratio {(b[-1, 1] / THROAT) ** 2:.1f}, bell length {b[-1, 0] - b[0, 0]:.1f} mm, wall angle {a[0]:.1f} to {a[-1]:.1f} degrees")
