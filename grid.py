import math

import numpy as np

from contour import parts
from nozzle import GAMMA, pressure_ratio, mach, temperature_ratio

SIZES = ((2.4, 1.4), (1.4, 0.55), (0.55, 0.45), (0.45, 1.0), (1.0, 2.4))
FAN = {"drawn": (10.6, 36.0), "rounded": (10.6, 36.0), "short": (13.0, 26.0), "long": (15.0, 24.0)}
FASTEST = 3.0


def blocks(shape, fine=1.0):
    p, (split, axis) = parts(shape), FAN.get(shape, FAN["short"]) if isinstance(shape, str) else FAN["short"]
    k = int(np.searchsorted(p["bell"][:, 0], split))
    walls = [p["chamber"], p["cone"], p["throat"], p["bell"][:k + 1], p["bell"][k:]]
    ends = [w[0, 0] for w in walls] + [walls[-1][-1, 0]]
    ends[4] = axis
    out = []
    for i, (w, (a, b)) in enumerate(zip(walls, SIZES)):
        length = float(np.hypot(*np.diff(w, axis=0).T).sum())
        out.append({"wall": w, "axis": (ends[i], ends[i + 1]), "n": max(3, round(fine * length * math.log(b / a) / (b - a))), "grade": b / a})
    return out, round(40 * fine)


def spread(line, n, grade):
    s = np.r_[0, np.cumsum(np.hypot(*np.diff(line, axis=0).T))]
    f = np.r_[0, np.cumsum(grade ** (np.arange(n) / (n - 1)))]
    f /= f[-1]
    return np.c_[np.interp(f, s / s[-1], line[:, 0]), np.interp(f, s / s[-1], line[:, 1])], f


def nodes(shape, fine=1.0):
    parts_x, parts_r = [], []
    all_blocks, rows = blocks(shape, fine)
    up = np.linspace(0, 1, rows + 1)[:, None]
    for i, b in enumerate(all_blocks):
        w, f = spread(b["wall"], b["n"], b["grade"])
        a = b["axis"][0] + (b["axis"][1] - b["axis"][0]) * f
        first = 1 if i else 0
        parts_x.append((a + (w[:, 0] - a) * up)[:, first:])
        parts_r.append((w[:, 1] * up)[:, first:])
    return np.hstack(parts_x), np.hstack(parts_r)


def middle(v):
    return 0.25 * (v[1:, 1:] + v[:-1, 1:] + v[1:, :-1] + v[:-1, :-1])


def first_guess(x, r, wall):
    grid = np.linspace(wall[0, 0], wall[-1, 0], 4000)
    height = np.interp(grid, wall[:, 0], wall[:, 1])
    ratio = np.maximum((height / height.min()) ** 2, 1)
    m = np.array([min(mach(q, p > 0), FASTEST) for q, p in zip(ratio[::8], grid[::8])])
    m = np.interp(x, grid[::8], m)
    turn = np.arctan(np.interp(x, grid, np.gradient(height, grid))) * r / np.interp(x, grid, height)
    t, p = temperature_ratio(m), pressure_ratio(m)
    speed = m * np.sqrt(GAMMA * t)
    return t, p, speed * np.cos(turn), speed * np.sin(turn)
