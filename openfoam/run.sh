#!/bin/bash
set -e
source "${FOAM_BASHRC:-/usr/share/openfoam/etc/bashrc}" > /dev/null 2>&1 || true
cd "$(dirname "$(readlink -f "$0")")"
NAME=${1:-full} SHAPE=${2:-parabola} BACK=${3:-0} FINE=${4:-1} END=${5:-0.004}
python3 make_case.py "$NAME" "$SHAPE" "$BACK" "$FINE" "$END"
cd "runs/$NAME"
blockMesh > log.blockMesh 2>&1
checkMesh > log.checkMesh 2>&1
postProcess -func writeCellCentres -time 0 > log.centres 2>&1
python3 ../../start_field.py "$NAME"
rm -f 0/C 0/Cx 0/Cy 0/Cz
decomposePar > log.decomposePar 2>&1
mpirun --allow-run-as-root -np 4 rhoCentralFoam -parallel > log.rhoCentralFoam 2>&1
reconstructPar > log.reconstructPar 2>&1
postProcess -func writeCellCentres -time 0 > log.centres 2>&1
python3 ../../results.py "$NAME"
