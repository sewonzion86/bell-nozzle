import argparse
import math

import numpy as np
from scipy.optimize import brentq

from contour import EXIT, THROAT, parabola

GAMMA, R = 1.4, 287.0


def temperature_ratio(m):
    return 1 / (1 + (GAMMA - 1) / 2 * m * m)


def pressure_ratio(m):
    return temperature_ratio(m) ** (GAMMA / (GAMMA - 1))


def area_ratio(m):
    return (2 / (GAMMA + 1) / temperature_ratio(m)) ** ((GAMMA + 1) / 2 / (GAMMA - 1)) / m


def mach(ratio, supersonic):
    if ratio <= 1 + 1e-12:
        return 1.0
    return brentq(lambda m: area_ratio(m) - ratio, 1, 60) if supersonic else brentq(lambda m: area_ratio(m) - ratio, 1e-6, 1)


def shock(m):
    after = math.sqrt((1 + (GAMMA - 1) / 2 * m * m) / (GAMMA * m * m - (GAMMA - 1) / 2))
    static = 1 + 2 * GAMMA / (GAMMA + 1) * (m * m - 1)
    total = static * pressure_ratio(m) / pressure_ratio(after)
    return after, static, total


def exit_pressure_with_shock(at, exit_ratio):
    _, _, total = shock(mach(at, True))
    return total * pressure_ratio(mach(exit_ratio * total, False))


def limits(exit_ratio):
    m = mach(exit_ratio, True)
    return {
        "choked": pressure_ratio(mach(exit_ratio, False)),
        "shock_at_exit": pressure_ratio(m) * shock(m)[1],
        "design": pressure_ratio(m),
    }


def describe(back, exit_ratio):
    edge = limits(exit_ratio)
    if back >= edge["choked"]:
        return "subsonic everywhere", None
    if back > edge["shock_at_exit"]:
        return "shock inside the nozzle", brentq(lambda a: exit_pressure_with_shock(a, exit_ratio) - back, 1 + 1e-9, exit_ratio)
    if back > 1.02 * edge["design"]:
        return "full flow, shocks outside the nozzle", None
    if back < 0.98 * edge["design"]:
        return "full flow, the jet expands outside", None
    return "full flow, pressures match", None


def thrust_coefficient(exit_ratio, back=0.0):
    m = mach(exit_ratio, True)
    momentum = GAMMA * m * m * pressure_ratio(m) * exit_ratio
    return momentum + (pressure_ratio(m) - back) * exit_ratio


def mass_flow(p0, t0, throat_area):
    return p0 * throat_area * math.sqrt(GAMMA / R / t0) * (2 / (GAMMA + 1)) ** ((GAMMA + 1) / 2 / (GAMMA - 1))


def state(ratio, supersonic, total=1.0):
    m = mach(ratio, supersonic)
    return m, total * pressure_ratio(m), temperature_ratio(m)


def along(x, r, throat_x, back=None):
    exit_ratio = (r[-1] / THROAT) ** 2
    _, at = describe(back, exit_ratio) if back else (None, None)
    total = shock(mach(at, True))[2] if at else 1.0
    rows = []
    for xi, ri in zip(x, r):
        ratio = max((ri / THROAT) ** 2, 1.0)
        if xi <= throat_x:
            rows.append(state(ratio, False))
        elif at and ratio > at:
            rows.append(state(ratio * total, False, total))
        else:
            rows.append(state(ratio, True))
    return np.array(rows).T


if __name__ == "__main__":
    a = argparse.ArgumentParser(description="What a nozzle does at a given back pressure")
    a.add_argument("back", type=float, nargs="*", default=[0.9999, 0.40, 0.20, 0.10, 0.05, 0.01, 0.001], help="back pressure divided by the total pressure")
    a.add_argument("--area", type=float, default=(EXIT / THROAT) ** 2, help="exit area divided by throat area")
    o = a.parse_args()
    edge = limits(o.area)
    print(f"area ratio {o.area:.2f}, exit Mach number {mach(o.area, True):.2f}, vacuum thrust coefficient {thrust_coefficient(o.area):.4f}")
    print(f"throat reaches Mach 1 below {edge['choked']:.5f}, shock at the exit at {edge['shock_at_exit']:.4f}, design pressure {edge['design']:.6f}")
    bell = parabola(2001)
    for b in o.back:
        text, at = describe(b, o.area)
        where = f", area ratio {at:.1f}, Mach {mach(at, True):.2f} before the shock" + (f", {np.interp(math.sqrt(at) * THROAT, bell[:, 1], bell[:, 0]):.0f} mm behind the throat" if abs(o.area - (EXIT / THROAT) ** 2) < 0.01 else "") if at else ""
        print(f"  {b:<8g} {text}{where}")
