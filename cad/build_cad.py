import math
import sys
from pathlib import Path

import gmsh
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from contour import parts

WALL = 1.5
SHAPE = "short"


def offset(line, distance):
    d = np.gradient(line, axis=0)
    n = np.c_[-d[:, 1], d[:, 0]] / np.linalg.norm(d, axis=1)[:, None]
    return line + distance * n


def build(name="bell-nozzle"):
    p = parts(SHAPE)
    bell = p["bell"][::10]
    inner = [p["chamber"], np.array([p["chamber"][-1], p["throat"][0]]), p["throat"][::5], bell]
    chamber = p["chamber"] + [0, WALL]
    arc, outer = offset(p["throat"][::5], WALL), offset(bell, WALL)
    outer = outer[outer[:, 0] > arc[-1, 0] + 1.0]
    gmsh.initialize()
    gmsh.option.setNumber("General.Terminal", 0)
    occ = gmsh.model.occ
    made = {}

    def point(q):
        key = (round(float(q[0]), 6), round(float(q[1]), 6))
        if key not in made:
            made[key] = occ.addPoint(key[0], key[1], 0)
        return made[key]

    def curve(line):
        tags = [point(q) for q in line]
        return occ.addLine(*tags) if len(tags) == 2 else occ.addSpline(tags)

    lines = [curve(q) for q in inner]
    lines.append(curve(np.array([bell[-1], outer[-1]])))
    lines.append(curve(outer[::-1]))
    lines.append(curve(np.array([outer[0], arc[-1]])))
    lines.append(curve(arc[::-1]))
    lines.append(curve(np.array([arc[0], chamber[-1]])))
    lines.append(curve(chamber[::-1]))
    lines.append(curve(np.array([chamber[0], p["chamber"][0]])))
    face = occ.addPlaneSurface([occ.addCurveLoop(lines)])
    solid = occ.revolve([(2, face)], 0, 0, 0, 1, 0, 0, 2 * math.pi)
    occ.remove([(2, face)])
    occ.synchronize()
    volume = sum(occ.getMass(3, t) for d, t in solid if d == 3)
    gmsh.write(str(HERE / f"{name}.step"))
    gmsh.option.setNumber("Mesh.MeshSizeMax", 9)
    gmsh.option.setNumber("Mesh.MeshSizeFromCurvature", 36)
    gmsh.option.setNumber("Mesh.Binary", 1)
    gmsh.model.mesh.generate(2)
    gmsh.write(str(HERE / f"{name}.stl"))
    gmsh.finalize()
    return volume


if __name__ == "__main__":
    print(f"nozzle wall {WALL} mm, volume {build() / 1000:.1f} cm3")
