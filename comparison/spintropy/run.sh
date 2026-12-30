#!/bin/sh
# Run comparison cases in Spintropy and compare the three sides. On request only: no test and no other
# script calls this.
#
#     comparison/spintropy/run.sh [--matched] [case ...]        (default: all five, full size)
#
# --matched puts the magnetogyric ratios of Spinach 2.13 (gammas_spinach.json) into Spintropy's isotope
# table in memory; the results are then tagged "matched". Spintropy is expected in an environment of its
# own, .venv in this folder, or the interpreter named by SPINTROPY_PYTHON (see README.md). The Spinach and
# Spynach sides are the runs stored in comparison/runs/<case>-numba; they are not rerun.
set -eu
cd "$(dirname "$0")"
PY="${SPINTROPY_PYTHON:-.venv/bin/python}"
export SPINTROPY_CACHE="$PWD/cache" MPLBACKEND=Agg
RUNNER=run_spintropy.py TAG=""
if [ "${1:-}" = "--matched" ]; then
    RUNNER=run_matched.py TAG=matched
    shift
fi
CASES="${*:-noesy_strychnine zulf_pf6_1d maz_noesy_2 li_exchange_equilibrium product_quadratures_2}"
for c in $CASES; do
    rm -rf "$SPINTROPY_CACHE" && mkdir -p "$SPINTROPY_CACHE" # Spintropy's caches are off by default; this keeps it so
    log="runs/$c${TAG:+-$TAG}.log"
    mkdir -p runs
    "$PY" "$RUNNER" "$c" ${TAG:+--tag "$TAG"} >"$log" 2>&1 || {
        echo "$c failed, see comparison/spintropy/$log"
        exit 1
    }
    echo "$c done"
done
cd ../..
PYTHONPATH=src "${SPYNACH_PYTHON:-.venv-mac/bin/python}" comparison/spintropy/compare.py ${TAG:+--tag "$TAG"} >/dev/null
echo "wrote comparison/spintropy/summary${TAG:+-$TAG}.md"
