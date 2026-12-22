#!/bin/bash
# Build the Cython extensions in place in a darmonpoints source tree and run its doctests, importing that tree and not
# an editable install. Never run this on a checkout that running jobs import.
# Usage: doctest_tree.sh <tree> <label> [NPROC] [extra sage -t options...]
# Environment: RESULTS_DIR (logs, default <tree>/build/logs), BUILD_PYTHONPATH (build only: the Cython that built Sage).
# Exit code: 0 if the build and all doctests pass, 3 if the build or the import fails, otherwise that of sage -t.
set -u
TREE=$(cd "$1" && pwd) || exit 2; LABEL=$2; NPROC=${3:-8}; shift 3 2>/dev/null || shift $#
HERE=${RESULTS_DIR:-$TREE/build/logs}; NOEDIT=$(cd "$(dirname "$0")" && pwd)/no_editable
mkdir -p "$HERE" || exit 2
HERE=$(cd "$HERE" && pwd)
cd "$TREE" || exit 2
echo "== build_ext --inplace $(date)"
CYTHON_FORCE_REGEN=1 PYTHONPATH="${BUILD_PYTHONPATH:-}" python setup.py build_ext --inplace --force > "$HERE/build_ext_$LABEL.log" 2>&1
rc=$?; echo "build exit $rc"; tail -3 "$HERE/build_ext_$LABEL.log"
[ $rc -eq 0 ] || exit 3
export PYTHONPATH="$NOEDIT:$TREE${PYTHONPATH:+:$PYTHONPATH}"
python -c "
import darmonpoints, sys
print('imported', darmonpoints.__file__)
sys.exit(not darmonpoints.__file__.startswith('$TREE/'))
" || { echo "darmonpoints does not import from $TREE"; exit 3; }
echo "== sage -t $(date)"
sage -t -p "$NPROC" "$@" --logfile="$HERE/doctest_$LABEL.log" "$TREE/darmonpoints"
rc=$?; echo "sage -t exit $rc"
exit $rc
