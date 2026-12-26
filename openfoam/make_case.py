import json
import math
import shutil
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from contour import NAMES
from grid import blocks
from nozzle import GAMMA, R

P0, T0, HALF = 1e6, 800.0, math.radians(2.5)
TOP = 'FoamFile\n{{\n    version 2.0;\n    format ascii;\n    class {};\n    object {};\n}}\n'
SIDES = {"back": "type wedge;", "front": "type wedge;", "axis": "type empty;"}


def mesh_file(shape, fine):
    parts, rows = blocks(shape, fine)
    ends = [b["wall"][0] for b in parts] + [parts[-1]["wall"][-1]]
    axis = [b["axis"][0] for b in parts] + [parts[-1]["axis"][1]]
    count = len(ends)
    points = [(x, 0.0, 0.0) for x in axis]
    points += [(x, r * math.cos(HALF), sign * r * math.sin(HALF)) for sign in (-1, 1) for x, r in ends]
    cells, edges, faces = [], [], {"inlet": [], "outlet": [], "wall": [], "back": [], "front": [], "axis": []}
    for i, part in enumerate(parts):
        a, b, f = (i, i + 1), (count + i, count + i + 1), (2 * count + i, 2 * count + i + 1)
        cells.append(f"    hex ({a[0]} {a[1]} {b[1]} {b[0]} {a[0]} {a[1]} {f[1]} {f[0]}) ({part['n']} {rows} 1) simpleGrading ({part['grade']:.6f} 1 1)")
        for (p, q), sign in ((b, -1), (f, 1)):
            inner = part["wall"][1:-1]
            if len(inner):
                line = " ".join(f"({x:.10f} {r * math.cos(HALF):.10f} {sign * r * math.sin(HALF):.10f})" for x, r in inner)
                edges.append(f"    polyLine {p} {q} ({line})")
        faces["wall"].append((b[0], f[0], f[1], b[1]))
        faces["back"].append((a[0], b[0], b[1], a[1]))
        faces["front"].append((a[0], a[1], f[1], f[0]))
        faces["axis"].append((a[0], a[1], a[1], a[0]))
    last = count - 1
    faces["inlet"].append((0, 0, 2 * count, count))
    faces["outlet"].append((last, count + last, 2 * count + last, last))
    kind = {"inlet": "patch", "outlet": "patch", "wall": "wall", "back": "wedge", "front": "wedge", "axis": "empty"}
    patches = "\n".join(f"    {k}\n    {{\n        type {kind[k]};\n        faces\n        (\n" + "\n".join("            (%d %d %d %d)" % q for q in v) + "\n        );\n    }" for k, v in faces.items())
    vertices = "\n".join("    (%.10f %.10f %.10f)" % p for p in points)
    return TOP.format("dictionary", "blockMeshDict") + f"convertToMeters 0.001;\nvertices\n(\n{vertices}\n);\nblocks\n(\n" + "\n".join(cells) + "\n);\nedges\n(\n" + "\n".join(edges) + f"\n);\nboundary\n(\n{patches}\n);\nmergePatchPairs ();\n"


def field(kind, name, dimensions, value, patches):
    body = "\n".join(f"    {k} {{ {v} }}" for k, v in {**patches, **SIDES}.items())
    return TOP.format(kind, name) + f"dimensions {dimensions};\ninternalField uniform {value};\nboundaryField\n{{\n{body}\n}}\n"


FILES = {
    "constant/turbulenceProperties": "simulationType laminar;\n",
    "constant/thermophysicalProperties": f"""thermoType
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
    thermodynamics {{ Cp {GAMMA * R / (GAMMA - 1):g}; Hf 0; }}
    transport {{ mu 0; Pr 1; }}
}}
""",
    "system/fvSchemes": """fluxScheme Kurganov;
ddtSchemes { default localEuler; }
gradSchemes { default Gauss linear; }
divSchemes { default none; div(tauMC) Gauss linear; }
laplacianSchemes { default Gauss linear corrected; }
interpolationSchemes { default linear; reconstruct(rho) vanLeer; reconstruct(U) vanLeerV; reconstruct(T) vanLeer; }
snGradSchemes { default corrected; }
""",
    "system/fvSolution": """solvers
{
    "(rho|rhoU|rhoE)" { solver diagonal; }
    U { solver smoothSolver; smoother GaussSeidel; nSweeps 2; tolerance 1e-09; relTol 0.01; }
    e { $U; tolerance 1e-10; relTol 0; }
}
""",
    "system/controlDict": """application rhoCentralFoam;
startFrom startTime;
startTime 0;
stopAt endTime;
endTime STEPS;
deltaT 1;
writeControl timeStep;
writeInterval EVERY;
purgeWrite 0;
writeFormat ascii;
writePrecision 12;
timeFormat general;
timePrecision 8;
runTimeModifiable no;
adjustTimeStep no;
maxCo 0.2;
maxDeltaT 1e-4;
rDeltaTSmoothingCoeff 0.1;
""",
    "system/decomposeParDict": "numberOfSubdomains 4;\nmethod simple;\nsimpleCoeffs { n (4 1 1); delta 0.001; }\n",
}


def write(name, shape, fine, steps):
    case = HERE / "runs" / name
    shutil.rmtree(case, ignore_errors=True)
    for folder in ("0", "constant", "system"):
        (case / folder).mkdir(parents=True)
    for path, text in FILES.items():
        (case / path).write_text(TOP.format("dictionary", Path(path).name) + text.replace("STEPS", str(steps)).replace("EVERY", str(steps // 20)))
    (case / "system" / "blockMeshDict").write_text(mesh_file(shape, fine))
    end = {"outlet": "type zeroGradient;", "wall": "type zeroGradient;"}
    (case / "0" / "p").write_text(field("volScalarField", "p", "[1 -1 -2 0 0 0 0]", P0, {"inlet": f"type totalPressure; rho none; psi thermo:psi; gamma {GAMMA}; p0 uniform {P0:g}; value uniform {P0:g};", **end}))
    (case / "0" / "T").write_text(field("volScalarField", "T", "[0 0 0 1 0 0 0]", T0, {"inlet": f"type totalTemperature; psi thermo:psi; gamma {GAMMA}; T0 uniform {T0:g}; value uniform {T0:g};", **end}))
    (case / "0" / "U").write_text(field("volVectorField", "U", "[0 1 -1 0 0 0 0]", "(0 0 0)", {"inlet": "type pressureInletOutletVelocity; value uniform (0 0 0);", "outlet": "type zeroGradient;", "wall": "type slip;"}))
    parts, rows = blocks(shape, fine)
    (case / "case.json").write_text(json.dumps({"name": name, "shape": shape, "fine": fine, "steps": steps, "columns": [b["n"] for b in parts], "rows": rows}))
    print(f"{name}: {NAMES[shape]}, {rows * sum(b['n'] for b in parts)} cells, {steps} steps")


if __name__ == "__main__":
    name, shape, fine, steps = sys.argv[1:5]
    write(name, shape, float(fine), int(steps))
