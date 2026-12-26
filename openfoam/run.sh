#!/bin/bash
set -e
source "${FOAM_BASHRC:-/usr/share/openfoam/etc/bashrc}" > /dev/null 2>&1 || true
cd "$(dirname "$(readlink -f "$0")")"
NAME=${1:-short} SHAPE=${2:-short} FINE=${3:-1} STEPS=${4:-40000}
python3 make_case.py "$NAME" "$SHAPE" "$FINE" "$STEPS"
python3 start_field.py "$NAME" "$SHAPE" "$FINE"
cd "runs/$NAME"
blockMesh > log.blockMesh 2>&1
checkMesh > log.checkMesh 2>&1
decomposePar > log.decomposePar 2>&1
mpirun --allow-run-as-root -np 4 rhoCentralFoam -parallel > log.rhoCentralFoam 2>&1
reconstructPar > log.reconstructPar 2>&1
python3 ../../results.py "$NAME"
