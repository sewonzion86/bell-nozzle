import math
import re
import sys
from pathlib import Path

import numpy as np
import pytest

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE / "openfoam"))

import contour
import make_case
import nozzle


def test_table_values_of_compressible_flow():
    assert nozzle.area_ratio(5) == pytest.approx(25.0, abs=0.01)
    assert nozzle.pressure_ratio(2) == pytest.approx(0.1278, abs=1e-4)
    after, static, total = nozzle.shock(2)
    assert (after, static, total) == pytest.approx((0.5774, 4.5, 0.7209), abs=1e-4)


def test_mach_number_inverts_the_area_ratio():
    for m in (0.1, 0.6, 1.5, 3, 5.5):
        assert nozzle.mach(nozzle.area_ratio(m), m > 1) == pytest.approx(m, rel=1e-6)


def test_shock_moves_back_when_the_back_pressure_falls():
    ratio = (contour.EXIT / contour.THROAT) ** 2
    places = [nozzle.describe(b, ratio)[1] for b in (0.4, 0.2, 0.1, 0.05)]
    assert places == sorted(places)
    for b, at in zip((0.4, 0.2, 0.1, 0.05), places):
        assert nozzle.exit_pressure_with_shock(at, ratio) == pytest.approx(b, rel=1e-6)


def test_every_back_pressure_has_the_right_name():
    ratio = (contour.EXIT / contour.THROAT) ** 2
    names = [nozzle.describe(b, ratio)[0] for b in (0.99999, 0.3, 0.01, nozzle.limits(ratio)["design"], 0.0002)]
    assert names == ["subsonic everywhere", "shock inside the nozzle", "full flow, shocks outside the nozzle", "full flow, pressures match", "full flow, the jet expands outside"]


def test_parabola_passes_through_the_points_of_the_curve_file():
    points = np.array([[float(v) for v in re.findall(r"[-0-9.]+", line)[:2]] for line in open(HERE / "cad" / "bell-curve-mm.sldcrv") if line.strip()])
    bell = contour.parabola(2001)
    assert np.abs(np.interp(points[:, 0], bell[:, 0], bell[:, 1]) - points[:, 1]).max() < 0.02


def test_wall_angles_of_both_shapes():
    good, drawn = contour.angle("parabola"), contour.angle("cad")
    assert (good[0], good[-1]) == pytest.approx((30, 12), abs=0.3)
    assert drawn[0] > 60 and drawn[-1] < 1


@pytest.mark.parametrize("shape", ["parabola", "cad"])
def test_mesh_file_is_complete(shape):
    blocks, axis, rows = make_case.layout(shape, 1)
    text = make_case.mesh_file(blocks, axis, rows)
    assert text.count("hex (") == 5 and text.count("{") == text.count("}")
    ends = [tuple(b["wall"][0]) for b in blocks] + [tuple(blocks[-1]["wall"][-1])]
    assert all(q[0] > p[0] for p, q in zip(ends, ends[1:]))
    assert ends[-1][1] == pytest.approx(contour.EXIT, abs=0.01)
    assert min(r for b in blocks for _, r in b["wall"]) >= contour.THROAT - 0.01
