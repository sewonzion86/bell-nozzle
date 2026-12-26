# Bell nozzle: what a wall drawn by eye costs

[![tests](https://github.com/sewonzion86/bell-nozzle/actions/workflows/tests.yml/badge.svg)](https://github.com/sewonzion86/bell-nozzle/actions/workflows/tests.yml) [![OpenFOAM v1912](https://github.com/sewonzion86/bell-nozzle/actions/workflows/openfoam.yml/badge.svg)](https://github.com/sewonzion86/bell-nozzle/actions/workflows/openfoam.yml)

My first rocket nozzle in SolidWorks has the right throat (19 mm radius) and the right exit (117 mm radius), but I drew the wall between them by eye. Here I calculate what that costs, and how much of it a better wall brings back at the same length.

![Mach number in the four nozzles](images/mach.png)

## What came out

| Wall | Share of the ideal thrust | Gas through the throat | Thrust per kilogram of gas |
|---|---|---|---|
| Drawn by eye | 85.8% | 90.0% | 95.3% |
| Same bell, round throat | 94.8% | 99.4% | 95.4% |
| Parabola of the same length (228 mm) | 96.4% | 99.4% | 97.0% |
| Longer parabola (350 mm) | 98.4% | 99.4% | 99.0% |

The ideal is the thrust in vacuum of a perfect nozzle with the same throat and exit, from one-dimensional theory.

![Where the thrust goes](images/losses.png)

1. **The sharp corner in front of the throat costs the most.** The gas cannot turn that fast, so it squeezes itself through a smaller opening than the throat, and 10% less gets through. A round throat brings back 9% of the thrust.
2. **The bell opens too fast.** The wall starts at more than 60° and ends almost straight. Right behind the throat, where the gas could push the most, the wall feels only a quarter of the pressure that the parabola feels. The pressure comes back near the exit, where the wall is parallel to the flight direction and cannot use it.
3. **Every sensible parabola is good.** I tried 42 combinations of wall angles at the same length. All of them reach 95.7 to 96.3%. The best one starts at 41° and ends at 14°.
4. **Length buys the rest.** The 350 mm bell gains another 2%, but it is half as long again.

![Thrust for 42 combinations of wall angles](images/wall_angles.png)

## Can the numbers be trusted?

I calculated the flow twice: with OpenFOAM, and with a small solver in C that was written for this project. The two programs share only the wall and the grid.

| Thrust coefficient | Solver in C | OpenFOAM | Difference |
|---|---|---|---|
| Drawn by eye | 1.476 | 1.466 | 0.6% |
| Same bell, round throat | 1.630 | 1.628 | 0.1% |
| Parabola, same length | 1.658 | 1.656 | 0.1% |
| Longer parabola | 1.691 | 1.691 | below 0.1% |

On a grid with 2.25 times as many cells the solver in C changes by at most 0.2%, and OpenFOAM by at most 0.4%. The OpenFOAM values swing by about half a percent around the mean, so I give the mean of the second half of each run.

![Mach number on the axis and pressure on the wall from both programs](images/two_programs.png)

## Run it

```
pip install -r requirements.txt
python flow.py
python design_study.py
python nozzle.py 0.4 0.01 0.001
python -m pytest
```

You need a C compiler (`gcc`). `flow.py` takes about a minute. OpenFOAM v1912: `./openfoam/run.sh short short 1 40000`.

## Files

| File | What it does |
|---|---|
| `contour.py` | The four walls: my CAD part and the parabolas |
| `nozzle.py` | One-dimensional theory: Mach number, thrust, and what happens at each back pressure |
| `solver/nozzle2d.c`, `flow.py` | Flow solver for round nozzles, about 200 lines of C, and the script that runs it |
| `grid.py` | The grid for both programs |
| `design_study.py` | The 42 combinations of wall angles |
| `openfoam/` | Writes, runs and evaluates the OpenFOAM cases |
| `cad/cd-nozzle.SLDPRT` | My first nozzle in SolidWorks |
| `cad/bell-curve-mm.sldcrv` | Curve of the longer parabola for SolidWorks. My first file had inches instead of millimetres |
| `cad/bell-nozzle.step`, `.stl` | The improved nozzle with a 1.5 mm wall, made by `cad/build_cad.py` |

GitHub runs the tests on every push, and OpenFOAM whenever a wall or the set-up changes.

## Where this came from

The SolidWorks part and the curve are my original files. My earlier set-ups for OpenFOAM 14, a cone nozzle at different back pressures, are not part of this repository. The solver, the theory module and the OpenFOAM v1912 set-up were written new for this repository.

## Limits

- The gas is dry air without friction. Friction would cost roughly another 1 to 2%.
- The nozzle is meant for vacuum. With 10 bar in front, the gas leaves at only 0.01 bar. On the ground the flow would leave the wall long before the exit, and none of these results would hold.
- Nothing has been built or measured.

Sewon Zion S, B.E. Aeronautical Engineering. More projects: [github.com/sewonzion86](https://github.com/sewonzion86)
