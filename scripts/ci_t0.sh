#!/bin/bash
# Local CI, tier T0: build, doctests, unit tests, golden T0, interface freeze of the checkout containing this script.
# Run it on a compute node, in tmux, never on a checkout that running jobs import:
#     bash scripts/ci_t0.sh
# Environment (all optional):
#   DARMONPOINTS_CYTHON_PATH  directory with the Cython that built Sage (3.0.12)
#   GOLDEN_LC_TREE            level-computations checkout (golden T0 and interface freeze)
#   CI_LOG_DIR                logs go to $CI_LOG_DIR/<commit>_<date>/
#   CI_COMMIT                 commit id to record (nodes without git: read from .git)
#   CI_NPROC                  cores (default 8)
#   CI_CONDA_ENV              conda environment to activate if `sage` is not on PATH (default sage)
# Exit code: 0 if every step passes, 1 if a step fails, 2 on a setup error.
set -u
TREE=$(cd "$(dirname "$0")/.." && pwd)
CYTHON=${DARMONPOINTS_CYTHON_PATH:-/home/ggonzalo/DarmonVonk/tools/cython-3.0.12}
LC=${GOLDEN_LC_TREE:-/home/ggonzalo/DarmonVonk/wt/lc-rewrite}
LOGBASE=${CI_LOG_DIR:-/home/ggonzalo/DarmonVonk/darmonpoints_rework_plan/stage1/ci}
NPROC=${CI_NPROC:-8}
die() { echo "ci_t0: $*" >&2; exit 2; }

[ -d "$CYTHON/Cython" ] || die "no Cython in '$CYTHON': set DARMONPOINTS_CYTHON_PATH to a directory with the Cython that built Sage (pip install --no-deps --target <dir> Cython==3.0.12)"
[ -d "$LC" ] || die "no level-computations checkout at '$LC': set GOLDEN_LC_TREE"
if ! command -v sage >/dev/null; then
    [ -x "$HOME/miniforge3/bin/conda" ] || die "sage not on PATH"
    eval "$("$HOME/miniforge3/bin/conda" shell.bash hook)"
    conda activate "${CI_CONDA_ENV:-sage}" || die "cannot activate the conda environment"
fi
command -v sage >/dev/null || die "sage not on PATH"

# Refuse to rebuild the checkout behind an editable install: other jobs import it
installed=$(cd / && python -c "
import importlib.util as u
s = u.find_spec('darmonpoints')
print(s.origin if s and s.origin else '')" 2>/dev/null)
case "$installed" in
    "$TREE"/darmonpoints/*) die "$TREE is the installed (editable) darmonpoints; use another checkout" ;;
esac

# Commit id, also without git (worktrees: .git is a file pointing to the git directory)
commit_id() {
    command -v git >/dev/null && git -C "$TREE" rev-parse --short HEAD 2>/dev/null && return
    local gd=$TREE/.git common head ref
    [ -f "$gd" ] && gd=$(sed -n 's/^gitdir: //p' "$gd")
    common=$gd
    [ -f "$gd/commondir" ] && common=$(cd "$gd" && cd "$(cat commondir)" && pwd)
    head=$(cat "$gd/HEAD" 2>/dev/null)
    case "$head" in
        "ref: "*) ref=${head#ref: }
            head=$(cat "$common/$ref" 2>/dev/null || awk -v r="$ref" '$2 == r {print $1}' "$common/packed-refs") ;;
    esac
    echo "${head:0:7}"
}
COMMIT=${CI_COMMIT:-$(commit_id)}; COMMIT=${COMMIT:-unknown}
mkdir -p "$LOGBASE" || die "cannot create $LOGBASE"
RUN=$(cd "$LOGBASE" && pwd)/${COMMIT}_$(date +%Y%m%d_%H%M%S)
mkdir -p "$RUN/golden" || die "cannot create $RUN"
exec > >(tee "$RUN/ci_t0.log") 2>&1
echo "host $(hostname), tree $TREE, commit $COMMIT, lc $LC, start $(date)"

FAILED=()
step() {  # step <name> <command...>
    local name=$1; shift
    echo "=== $name $(date)"
    "$@" || FAILED+=("$name")
}
finish() {
    echo "end $(date); failed steps: ${FAILED[*]:-none}"
    local rc=0; [ ${#FAILED[@]} -eq 0 ] || rc=1
    echo "exit $rc"; exit $rc
}

export DARMONPOINTS_FORBID_MAGMA=1 DARMONPOINTS_NUM_THREADS=$NPROC
echo "=== build_and_doctests $(date)"
RESULTS_DIR="$RUN" BUILD_PYTHONPATH="$CYTHON" bash "$TREE/scripts/doctest_tree.sh" "$TREE" ci "$NPROC"
rc=$?
if [ $rc -ne 0 ]; then
    FAILED+=(build_and_doctests)
    [ $rc -eq 3 ] && finish  # nothing to test without a build
fi

export PYTHONPATH="$TREE/scripts/no_editable:$TREE:$LC" GOLDEN_LC_TREE=$LC COMPAT_REQUIRE_LC=1 GOLDEN_COMMIT=$COMMIT
cd "$TREE" || die "cannot cd to $TREE"
for file in darmonpoints/tests/test_*.py; do
    [ -f "$file" ] && mod=$(basename "$file" .py) && step "unit_$mod" python -m unittest "darmonpoints.tests.$mod"
done
for dir in darmonpoints/tests/*/; do
    pkg=$(basename "$dir")
    case $pkg in golden|compat) continue ;; esac
    [ -f "$dir/__init__.py" ] && step "unit_$pkg" python -m unittest discover -s "${dir%/}" -t .
done
step golden_t0 python darmonpoints/tests/golden/run_golden.py --tier T0 --out "$RUN/golden"
step compat_freeze python -m unittest darmonpoints.tests.compat.test_interface_freeze
finish
