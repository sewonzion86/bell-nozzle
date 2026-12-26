import json
import math
import shutil
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from contour import parts
from nozzle import GAMMA, R

P0, T0, HALF = 1e6, 800.0, math.radians(2.5)
TOP = 'FoamFile\n{{\n    version 2.0;\n    format ascii;\n    class {};\n    object {};\n}}\n'
STATIONS = {
    "parabola": {"fan": 15.0, "axis": 24.0, "inlet": None},
    "cad": {"fan": 10.6, "axis": 36.0, "inlet": -70.0},
}


def spacing(length, first, last):
    if abs(first - last) < 1e-9:
        return max(2, round(length / first)), 1.0
    n = max(3, round(length * math.log(last / first) / (last - first)))
    return n, last / first


def layout(shape, fine):
    p, s = parts(shape), STATIONS[shape]
    chamber, bell = p["chamber"].copy(), p["bell"]
    if s["inlet"] is not None:
        chamber[0, 0] = s["inlet"]
    split = int(np.searchsorted(bell[:, 0], s["fan"]))
    walls = [chamber, p["cone"], p["throat"], bell[:split + 1], bell[split:]]
    axis = [chamber[0, 0], chamber[1, 0], p["throat"][0, 0], 0.0, s["axis"], bell[-1, 0]]
    sizes = [(2.4, 1.4), (1.4, 0.55), (0.55, 0.45), (0.45, 1.0), (1.0, 2.4)]
    blocks = []
    for w, (a, b) in zip(walls, sizes):
        length = float(np.hypot(*np.diff(w, axis=0).T).sum())
        n, grade = spacing(length, a / fine, b / fine)
        blocks.append({"wall": w, "n": n, "grade": grade})
    return blocks, axis, round(40 * fine)


def mesh_file(blocks, axis, rows):
    ends = [b["wall"][0] for b in blocks] + [blocks[-1]["wall"][-1]]
    points, count = [], len(ends)
    for x in axis:
        points.append((x, 0.0, 0.0))
    for sign in (-1, 1):
        for x, r in ends:
            points.append((x, r * math.cos(HALF), sign * r * math.sin(HALF)))
    a, b, f = (lambda i: i), (lambda i: count + i), (lambda i: 2 * count + i)
    cells, edges, faces = [], [], {"inlet": [], "outlet": [], "wall": [], "back": [], "front": [], "axis": []}
    for i, block in enumerate(blocks):
        j = i + 1
        cells.append(f"    hex ({a(i)} {a(j)} {b(j)} {b(i)} {a(i)} {a(j)} {f(j)} {f(i)}) ({block['n']} {rows} 1) simpleGrading ({block['grade']:.6f} 1 1)")
        for node, sign in ((b, -1), (f, 1)):
            inner = block["wall"][1:-1]
            if len(inner):
                line = " ".join(f"({x:.10f} {r * math.cos(HALF):.10f} {sign * r * math.sin(HALF):.10f})" for x, r in inner)
                edges.append(f"    polyLine {node(i)} {node(j)} ({line})")
        faces["wall"].append((b(i), f(i), f(j), b(j)))
        faces["back"].append((a(i), b(i), b(j), a(j)))
        faces["front"].append((a(i), a(j), f(j), f(i)))
        faces["axis"].append((a(i), a(j), a(j), a(i)))
    last = len(blocks)
    faces["inlet"].append((a(0), a(0), f(0), b(0)))
    faces["outlet"].append((a(last), b(last), f(last), a(last)))
    kind = {"inlet": "patch", "outlet": "patch", "wall": "wall", "back": "wedge", "front": "wedge", "axis": "empty"}
    patches = "\n".join(f"    {k}\n    {{\n        type {kind[k]};\n        faces\n        (\n" + "\n".join("            (%d %d %d %d)" % q for q in v) + "\n        );\n    }" for k, v in faces.items())
    vertices = "\n".join("    (%.10f %.10f %.10f)" % p for p in points)
    return TOP.format("dictionary", "blockMeshDict") + f"convertToMeters 0.001;\nvertices\n(\n{vertices}\n);\nblocks\n(\n" + "\n".join(cells) + "\n);\nedges\n(\n" + "\n".join(edges) + f"\n);\nboundary\n(\n{patches}\n);\nmergePatchPairs ();\n"


def field(kind, name, dimensions, value, patches):
    body = "\n".join(f"    {k} {{ {v} }}" for k, v in patches.items())
    return TOP.format(kind, name) + f"dimensions {dimensions};\ninternalField uniform {value};\nboundaryField\n{{\n{body}\n}}\n"


def write(name, shape, back, fine, end):
    case = HERE / "runs" / name
    shutil.rmtree(case, ignore_errors=True)
    for folder in ("0", "constant", "system"):
        (case / folder).mkdir(parents=True)
    blocks, axis, rows = layout(shape, fine)
    (case / "system" / "blockMeshDict").write_text(mesh_file(blocks, axis, rows))
    sides = {"back": "type wedge;", "front": "type wedge;", "axis": "type empty;"}
    out = f"type fixedValue; value uniform {back * P0:g};" if back else "type zeroGradient;"
    (case / "0" / "p").write_text(field("volScalarField", "p", "[1 -1 -2 0 0 0 0]", P0, {"inlet": f"type totalPressure; rho none; psi thermo:psi; gamma {GAMMA}; p0 uniform {P0:g}; value uniform {P0:g};", "outlet": out, "wall": "type zeroGradient;", **sides}))
    (case / "0" / "T").write_text(field("volScalarField", "T", "[0 0 0 1 0 0 0]", T0, {"inlet": f"type totalTemperature; psi thermo:psi; gamma {GAMMA}; T0 uniform {T0:g}; value uniform {T0:g};", "outlet": f"type inletOutlet; inletValue uniform {T0:g}; value uniform {T0:g};" if back else "type zeroGradient;", "wall": "type zeroGradient;", **sides}))
    (case / "0" / "U").write_text(field("volVectorField", "U", "[0 1 -1 0 0 0 0]", "(0 0 0)", {"inlet": "type pressureInletOutletVelocity; value uniform (0 0 0);", "outlet": "type pressureInletOutletVelocity; value uniform (0 0 0);" if back else "type zeroGradient;", "wall": "type slip;", **sides}))
    cp = GAMMA * R / (GAMMA - 1)
    (case / "constant" / "thermophysicalProperties").write_text(TOP.format("dictionary", "thermophysicalProperties") + f"""thermoType
{{
    type hePsiThermo;
    mixture pureMixture;
    transport const;
    thermo hConst;
    equationOfState perfectGas;
    specie specie;
    energy sensibleInternalEnergy;
}}
mixture
{{
    specie {{ molWeight {8314.462618 / R:.6f}; }}
    thermodynamics {{ Cp {cp:g}; Hf 0; }}
    transport {{ mu 0; Pr 1; }}
}}
""")
    (case / "constant" / "turbulenceProperties").write_text(TOP.format("dictionary", "turbulenceProperties") + "simulationType laminar;\n")
    (case / "system" / "fvSchemes").write_text(TOP.format("dictionary", "fvSchemes") + """fluxScheme Kurganov;
ddtSchemes { default Euler; }
gradSchemes { default Gauss linear; }
divSchemes { default none; div(tauMC) Gauss linear; }
laplacianSchemes { default Gauss linear corrected; }
interpolationSchemes { default linear; reconstruct(rho) vanLeer; reconstruct(U) vanLeerV; reconstruct(T) vanLeer; }
snGradSchemes { default corrected; }
""")
    (case / "system" / "fvSolution").write_text(TOP.format("dictionary", "fvSolution") + """solvers
{
    "(rho|rhoU|rhoE)" { solver diagonal; }
    U { solver smoothSolver; smoother GaussSeidel; nSweeps 2; tolerance 1e-09; relTol 0.01; }
    h { $U; tolerance 1e-10; relTol 0; }
    e { $U; tolerance 1e-10; relTol 0; }
}
""")
    (case / "system" / "controlDict").write_text(TOP.format("dictionary", "controlDict") + f"""application rhoCentralFoam;
startFrom startTime;
startTime 0;
stopAt endTime;
endTime {end:g};
deltaT 1e-9;
writeControl adjustableRunTime;
writeInterval {end / 5:g};
purgeWrite 0;
writeFormat ascii;
writePrecision 12;
timeFormat general;
timePrecision 8;
runTimeModifiable no;
adjustTimeStep yes;
maxCo 0.4;
maxDeltaT 1e-6;
""")
    (case / "system" / "decomposeParDict").write_text(TOP.format("dictionary", "decomposeParDict") + "numberOfSubdomains 4;\nmethod simple;\nsimpleCoeffs { n (4 1 1); delta 0.001; }\n")
    (case / "case.json").write_text(json.dumps({"name": name, "shape": shape, "back": back, "fine": fine, "end": end, "columns": [b["n"] for b in blocks], "rows": rows}))
    print(f"{name}: {shape}, back pressure {back:g} p0, {rows * sum(b['n'] for b in blocks)} cells, {end * 1000:g} ms")


if __name__ == "__main__":
    name, shape, back, fine, end = sys.argv[1:6]
    write(name, shape, float(back), float(fine), float(end))
