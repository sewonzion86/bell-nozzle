import csv
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from contour import BELLS
from flow import solve, summary

HERE = Path(__file__).resolve().parent
LENGTH = BELLS["short"][0]
STARTS, ENDS = (29, 32, 35, 38, 41, 44, 47), (5, 8, 11, 14, 17, 20)


def one(pair):
    q = summary(solve((LENGTH, *pair), fine=0.75, steps=4000))
    return {"start_angle": pair[0], "end_angle": pair[1], "thrust_coefficient": q["thrust_coefficient"], "against_theory": q["against_theory"]}


def main():
    pairs = [(a, b) for a in STARTS for b in ENDS]
    with ProcessPoolExecutor(2) as pool:
        rows = list(pool.map(one, pairs))
    with open(HERE / "results" / "wall_angles.csv", "w", newline="") as f:
        w = csv.DictWriter(f, rows[0])
        w.writeheader()
        w.writerows({k: f"{v:.5f}" if isinstance(v, float) else v for k, v in r.items()} for r in rows)
    best = max(rows, key=lambda r: r["thrust_coefficient"])
    print(f"{len(rows)} shapes of {LENGTH:.0f} mm, best angles {best['start_angle']} and {best['end_angle']} degrees with {100 * best['against_theory']:.1f}% of theory")


if __name__ == "__main__":
    main()
