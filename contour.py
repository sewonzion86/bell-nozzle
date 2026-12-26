import csv
import math
from pathlib import Path

import numpy as np
from scipy.interpolate import CubicSpline

HERE = Path(__file__).resolve().parent
THROAT, EXIT = 19.0, 117.43
CHAMBER, CONE, BEND, INLET = 42.59, 30.0, 1.5 * THROAT, 25.0
BELLS = {"short": (227.99, 41.0, 14.0), "long": (350.52, 30.0, 12.0)}
SHAPES = ("drawn", "rounded", "short", "long")
NAMES = {"drawn": "drawn by eye", "rounded": "same bell, round throat", "short": "parabola, same length", "long": "parabola, 350 mm"}


def parabola(length, start, end, n=201):
    a, b = math.tan(math.radians(start)), math.tan(math.radians(end))
    x = (EXIT - THROAT - length * b) / (a - b)
    if not 0 < x < length:
        raise ValueError("no parabola has these angles at this length")
    t = np.linspace(0, 1, n)
    return np.c_[2 * t * (1 - t) * x + t ** 2 * length, (1 - t) ** 2 * THROAT + 2 * t * (1 - t) * (THROAT + x * a) + t ** 2 * EXIT]


def with_round_throat(bell):
    a = math.radians(CONE)
    s = np.linspace(-a, 0, 41)
    bend = np.c_[BEND * np.sin(s), THROAT + BEND * (1 - np.cos(s))]
    start = bend[0, 0] - (CHAMBER - bend[0, 1]) / math.tan(a)
    return {
        "chamber": np.array([[start - INLET, CHAMBER], [start, CHAMBER]]),
        "cone": np.array([[start, CHAMBER], bend[0]]),
        "throat": bend,
        "bell": bell,
    }


def drawn(path=HERE / "cad" / "cad-nozzle-inner-wall.csv"):
    w = np.array([(float(r["x_mm"]), float(r["r_mm"])) for r in csv.DictReader(open(path))])
    corner = int(np.nonzero(np.isclose(w[:, 1], THROAT))[0][-1])
    s = np.r_[0, np.cumsum(np.hypot(*np.diff(w[corner:], axis=0).T))]
    fine = np.linspace(0, s[-1], 301)
    bell = np.c_[CubicSpline(s, w[corner:, 0])(fine), CubicSpline(s, w[corner:, 1])(fine)]
    chamber = w[:2].copy()
    chamber[0, 0] = chamber[1, 0] - INLET
    return {"chamber": chamber, "cone": w[1:3], "throat": w[2:4], "bell": bell}


def parts(shape):
    if shape == "drawn":
        return drawn()
    if shape == "rounded":
        return with_round_throat(drawn()["bell"])
    return with_round_throat(parabola(*(BELLS[shape] if isinstance(shape, str) else shape)))


def wall(shape):
    p = parts(shape)
    return np.vstack([p["chamber"], p["cone"][1:], p["throat"][1:], p["bell"][1:]])


def angles(shape):
    d = np.diff(parts(shape)["bell"], axis=0)
    a = np.degrees(np.arctan2(d[:, 1], d[:, 0]))
    return float(a[0]), float(a[-1])


if __name__ == "__main__":
    for shape in SHAPES:
        b, (first, last) = parts(shape)["bell"], angles(shape)
        print(f"{NAMES[shape]:22s} throat {b[0, 1]:.1f} mm, exit {b[-1, 1]:.1f} mm, area ratio {(b[-1, 1] / THROAT) ** 2:.1f}, length {b[-1, 0] - b[0, 0]:.0f} mm, wall angle {first:.0f} to {last:.0f} degrees")
