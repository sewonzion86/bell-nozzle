import re
import shutil
import sys
from pathlib import Path

import numpy as np
import pytest

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE / "openfoam"))

import contour
import flow
import grid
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


def test_every_back_pressure_has_the_right_name():
    ratio = (contour.EXIT / contour.THROAT) ** 2
    names = [nozzle.describe(b, ratio)[0] for b in (0.99999, 0.3, 0.01, nozzle.limits(ratio)["design"], 0.0002)]
    assert names == ["subsonic everywhere", "shock inside the nozzle", "full flow, shocks outside the nozzle", "full flow, pressures match", "full flow, the jet expands outside"]


def test_long_bell_passes_through_the_points_of_the_curve_file():
    points = np.array([[float(v) for v in re.findall(r"[-0-9.]+", line)[:2]] for line in open(HERE / "cad" / "bell-curve-mm.sldcrv") if line.strip()])
    bell = contour.parabola(*contour.BELLS["long"], n=2001)
    assert np.abs(np.interp(points[:, 0], bell[:, 0], bell[:, 1]) - points[:, 1]).max() < 0.1


def test_wall_angles():
    assert contour.angles("long") == pytest.approx((30, 12), abs=0.4)
    assert contour.angles("short") == pytest.approx((41, 14), abs=0.6)
    first, last = contour.angles("drawn")
    assert first > 60 and last < 1


@pytest.mark.parametrize("shape", contour.SHAPES)
def test_mesh_is_sound_and_the_openfoam_file_is_complete(shape):
    x, r = grid.nodes(shape)
    area = 0.5 * ((x[1:, 1:] - x[:-1, :-1]) * (r[1:, :-1] - r[:-1, 1:]) - (x[1:, :-1] - x[:-1, 1:]) * (r[1:, 1:] - r[:-1, :-1]))
    assert area.min() > 0
    assert r[-1].min() == pytest.approx(contour.THROAT, abs=0.01)
    text = make_case.mesh_file(shape, 1)
    assert text.count("hex (") == 5 and text.count("{") == text.count("}")


@pytest.mark.skipif(not shutil.which("gcc"), reason="no C compiler")
def test_solver_keeps_mass_and_comes_close_to_theory():
    s = flow.solve("long", fine=0.6, steps=2500)
    q = flow.summary(s)
    assert s["change"] < 1e-6
    assert q["flow_share"] == pytest.approx(0.994, abs=0.004)
    assert q["against_theory"] == pytest.approx(0.984, abs=0.006)
