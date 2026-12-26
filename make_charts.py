import csv
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from contour import NAMES, SHAPES, wall
from flow import mach_number
from grid import middle

HERE = Path(__file__).resolve().parent
INK, BLUE, COPPER, GREY, SOFT, GRID = "#1B2530", "#1B5E9B", "#C4561B", "#8A949D", "#5B6670", "#E3E7EA"
plt.rcParams.update({
    "font.family": ["Fira Sans", "DejaVu Sans"], "font.size": 12, "text.color": INK, "axes.labelcolor": INK, "axes.edgecolor": GREY,
    "xtick.color": SOFT, "ytick.color": SOFT, "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.color": GRID, "axes.axisbelow": True,
})


def table(name):
    return list(csv.DictReader(open(HERE / "results" / name)))


def load(shape, folder="flow"):
    s = dict(np.load(HERE / "results" / f"{folder}_{shape}.npz"))
    return {k: v.astype(float) for k, v in s.items()}


def closed(s, values):
    x, r = middle(s["x"]), middle(s["r"])
    x, r, v = (np.vstack([a[:1], a, a[-1:]]) for a in (x, r, values))
    r[0] = 0
    r[-1], x[-1] = 0.5 * (s["r"][-1, 1:] + s["r"][-1, :-1]), 0.5 * (s["x"][-1, 1:] + s["x"][-1, :-1])
    return x, r, v


def mach_pictures():
    own = {r["shape"]: r for r in table("c_solver.csv")}
    fig, axes = plt.subplots(2, 2, figsize=(13, 9.6), sharex=True, sharey=True)
    levels = np.linspace(0, 7, 57)
    for ax, shape in zip(axes.ravel(), SHAPES):
        x, r, m = closed(load(shape), mach_number(load(shape)))
        for sign in (1, -1):
            c = ax.contourf(x, sign * r, m, levels=levels, cmap="turbo", extend="max")
            w = wall(shape)
            ax.fill_between(w[:, 0], sign * w[:, 1], sign * (w[:, 1] + 5), color=INK, lw=0)
        ax.set_aspect("equal")
        ax.grid(False)
        for s in ax.spines.values():
            s.set_visible(False)
        ax.set_xticks([])
        ax.set_yticks([])
        ax.set_title(f"{NAMES[shape][0].upper() + NAMES[shape][1:]}", fontsize=15, fontweight="medium", loc="left", pad=8)
        ax.text(1.0, 1.02, f"{100 * float(own[shape]['against_theory']):.1f}% of the ideal thrust", transform=ax.transAxes, ha="right", va="bottom", fontsize=13, color=COPPER)
    axes[0, 0].set_xlim(-70, 358)
    axes[0, 0].set_ylim(-128, 128)
    fig.subplots_adjust(left=0.02, right=0.98, top=0.94, bottom=0.1, wspace=0.05, hspace=0.12)
    bar = fig.colorbar(c, cax=fig.add_axes([0.3, 0.055, 0.4, 0.018]), orientation="horizontal", ticks=range(8))
    bar.outline.set_visible(False)
    bar.set_label("Mach number")
    fig.savefig(HERE / "images" / "mach.png", dpi=130)
    plt.close(fig)


def losses():
    own = {r["shape"]: {k: float(v) for k, v in r.items() if k != "shape"} for r in table("c_solver.csv")}
    fig, ax = plt.subplots(figsize=(10, 3.9))
    for i, shape in enumerate(SHAPES[::-1]):
        q = own[shape]
        got = 100 * q["against_theory"]
        flow = 100 * (1 - q["flow_share"])
        rest = 100 - got - flow
        ax.barh(i, got, color=BLUE, height=0.62)
        ax.barh(i, flow, left=got, color=COPPER, height=0.62)
        ax.barh(i, rest, left=got + flow, color="#D9DEE2", height=0.62)
        ax.text(got - 0.4, i, f"{got:.1f}%", ha="right", va="center", color="white", fontweight="medium")
        if flow > 2:
            ax.text(got + flow / 2, i, f"{flow:.1f}%", ha="center", va="center", color="white", fontweight="medium")
        ax.text(got + flow + rest / 2, i, f"{rest:.1f}%", ha="center", va="center", color=INK, fontsize=10.5)
    ax.set_yticks(range(4), [NAMES[s][0].upper() + NAMES[s][1:] for s in SHAPES[::-1]], color=INK)
    ax.set_xlim(75, 100)
    ax.set_xlabel("Share of the ideal thrust (%), axis starts at 75")
    ax.grid(axis="y", visible=False)
    for name, color, x in (("thrust", BLUE, 0.0), ("less gas through the throat", COPPER, 0.14), ("shape of the bell", "#D9DEE2", 0.49)):
        ax.add_patch(plt.Rectangle((x, 1.06), 0.018, 0.05, color=color, transform=ax.transAxes, clip_on=False))
        ax.text(x + 0.026, 1.085, name, transform=ax.transAxes, va="center", fontsize=11.5)
    fig.tight_layout()
    fig.savefig(HERE / "images" / "losses.png", dpi=150)
    plt.close(fig)


def angle_map():
    rows = table("wall_angles.csv")
    a, b = (np.unique([float(r[k]) for r in rows]) for k in ("start_angle", "end_angle"))
    z = np.array([100 * float(r["against_theory"]) for r in rows]).reshape(len(a), len(b)).T
    fig, ax = plt.subplots(figsize=(8.4, 5))
    c = ax.contourf(a, b, z, levels=np.arange(95.7, 96.41, 0.05), cmap="Blues")
    ax.contour(a, b, z, levels=np.arange(95.7, 96.41, 0.1), colors="white", linewidths=0.8)
    k = np.unravel_index(z.argmax(), z.shape)
    ax.plot(a[k[1]], b[k[0]], "o", color="white", ms=9)
    ax.annotate(f"best: {a[k[1]]:.0f}° and {b[k[0]]:.0f}°", (a[k[1]], b[k[0]]), (0, 11), textcoords="offset points", ha="center", color="white", fontweight="medium", fontsize=13)
    ax.set_xlabel("Wall angle behind the throat (degrees)")
    ax.set_ylabel("Wall angle at the exit (degrees)")
    ax.grid(False)
    bar = fig.colorbar(c, ax=ax, ticks=np.arange(95.7, 96.41, 0.1), format="%.1f")
    bar.outline.set_visible(False)
    bar.set_label("Thrust, % of the ideal")
    fig.tight_layout()
    fig.savefig(HERE / "images" / "wall_angles.png", dpi=150)
    plt.close(fig)


def two_programs():
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.6))
    for shape, color in (("drawn", COPPER), ("short", BLUE)):
        s, f = load(shape), load(shape, "openfoam")
        x = middle(s["x"])
        axes[0].plot(x[0], mach_number(s)[0], color=color, lw=2.2)
        axes[0].plot(x[0][::7], f["mach"][0][::7], "o", ms=5, mfc="white", mec=color, mew=1.4)
        axes[1].semilogy(x[-1], s["pressure"][-1], color=color, lw=2.2)
        axes[1].semilogy(x[-1][::7], f["pressure"][-1][::7], "o", ms=5, mfc="white", mec=color, mew=1.4)
    axes[0].set_ylabel("Mach number on the axis")
    axes[1].set_ylabel("Pressure at the wall / total pressure")
    for ax in axes:
        ax.set_xlabel("Distance from the throat (mm)")
        ax.set_xlim(-50, 230)
    axes[0].text(78, 5.35, "drawn by eye", color=COPPER, fontweight="medium", ha="center")
    axes[0].text(195, 4.6, "parabola,\nsame length", color=BLUE, fontweight="medium", ha="center")
    axes[1].plot([], [], color=SOFT, lw=2.2, label="solver in C")
    axes[1].plot([], [], "o", ms=5, mfc="white", mec=SOFT, mew=1.4, label="OpenFOAM")
    axes[1].legend(frameon=False, loc="upper right")
    fig.tight_layout()
    fig.savefig(HERE / "images" / "two_programs.png", dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    mach_pictures()
    losses()
    angle_map()
    if (HERE / "results" / "openfoam_drawn.npz").exists():
        two_programs()
