r"""
What code wrote a file: git commit, versions, headers.

Successor of ``level_computations.provenance`` and of the header of :mod:`darmonpoints.groups.store`. The commit
is read from ``.git`` directly (also in worktrees), because some nodes have no ``git`` binary; whether the
checkout has uncommitted changes is only known when there is one.

Nothing is cached here (there is no module state). ``level_computations.provenance`` records the code a process
was *started* with: a long job which needs that takes a :class:`CodeSnapshot` when it starts and passes it on,
so that commits made while it runs are not recorded.

EXAMPLES::

    sage: from darmonpoints.core.provenance import make_header, read_header
    sage: h = make_header(seed=3, backend="pari")
    sage: list(h)
    ['created', 'darmonpoints_commit', 'sage_version', 'magma_version', 'seed', 'backend']
    sage: h["seed"], h["backend"], h["magma_version"]
    (3, 'pari', None)
    sage: read_header({"magma_version": "2.28"})["backend"]
    'magma'
"""

import datetime
import os
import platform
import subprocess
from pathlib import Path

__all__ = ["CodeSnapshot", "git_commit", "checkout", "code_version", "versions", "make_header", "read_header"]

_PACKAGE_DIR = Path(__file__).resolve().parents[1]


def _find_git(start):
    # (root of the checkout, its git directory) for the checkout containing ``start``, or None
    for root in [start, *start.parents]:
        dot_git = root / ".git"
        if dot_git.is_dir():
            return root, dot_git
        if dot_git.is_file():  # a worktree: "gitdir: <path>"
            text = dot_git.read_text().strip()
            if text.startswith("gitdir:"):
                path = Path(text.split(":", 1)[1].strip())
                return root, path if path.is_absolute() else (root / path).resolve()
    return None


def _common_dir(git_dir):
    # the directory holding the refs (the main .git for a worktree)
    common = git_dir / "commondir"
    if common.is_file():
        path = Path(common.read_text().strip())
        return path if path.is_absolute() else (git_dir / path).resolve()
    return git_dir


def _resolve_ref(common, git_dir, ref):
    for base in (git_dir, common):
        loose = base / ref
        if loose.is_file():
            return loose.read_text().strip()
    packed = common / "packed-refs"
    if packed.is_file():
        for line in packed.read_text().splitlines():
            if line and not line.startswith(("#", "^")):
                sha, _, name = line.partition(" ")
                if name.strip() == ref:
                    return sha
    return None


def checkout(path=None):
    r"""
    ``{"commit", "branch", "dirty"}`` of the git checkout containing ``path`` (default: the darmonpoints
    package). The values are None when unknown.

    EXAMPLES::

        sage: from darmonpoints.core.provenance import checkout
        sage: checkout("/")
        {'branch': None, 'commit': None, 'dirty': None}
    """
    start = _PACKAGE_DIR if path is None else Path(path).resolve()
    commit = branch = dirty = None
    found = _find_git(start)
    if found is not None and (found[1] / "HEAD").is_file():
        root, git_dir = found
        head = (git_dir / "HEAD").read_text().strip()
        if head.startswith("ref:"):
            ref = head.split(":", 1)[1].strip()
            branch = ref.removeprefix("refs/heads/")
            commit = _resolve_ref(_common_dir(git_dir), git_dir, ref)
        else:
            commit = head
        try:
            out = subprocess.run(["git", "-C", str(root), "status", "--porcelain", "--untracked-files=no"],
                                 capture_output=True, text=True, timeout=30)
            if out.returncode == 0:
                dirty = bool(out.stdout.strip())
        except (OSError, subprocess.SubprocessError):
            pass
    return {"commit": commit, "branch": branch, "dirty": dirty}


class CodeSnapshot:
    r"""
    The state of the checkout containing ``path`` (default: the darmonpoints package), read once, when the object
    is made.

    EXAMPLES::

        sage: from darmonpoints.core.provenance import CodeSnapshot, make_header
        sage: snapshot = CodeSnapshot()
        sage: make_header(snapshot=snapshot)["darmonpoints_commit"] == snapshot.commit
        True
        sage: sorted(CodeSnapshot("/").code_version("x"))
        ['branch', 'commit', 'dirty', 'repository', 'written']
    """

    def __init__(self, path=None):
        self._info = checkout(path)

    @property
    def commit(self):
        return self._info["commit"]

    def code_version(self, repository):
        r"""
        The record of :func:`code_version`: the state at the time of the snapshot, ``written`` now.
        """
        info = dict(self._info)
        info["repository"] = repository
        info["written"] = datetime.datetime.now().isoformat(timespec="seconds")
        return info


def git_commit(path=None):
    r"""
    The commit of the checkout containing ``path`` (default: the darmonpoints package), or None.

    EXAMPLES::

        sage: from darmonpoints.core.provenance import git_commit
        sage: git_commit("/") is None
        True
    """
    return checkout(path)["commit"]


def code_version(root, repository):
    r"""
    ``{"commit", "branch", "dirty", "repository", "written"}`` for the checkout at ``root``, as it is now (see
    :class:`CodeSnapshot` for the code a process was started with).

    EXAMPLES::

        sage: from darmonpoints.core.provenance import code_version
        sage: sorted(code_version("/", "x"))
        ['branch', 'commit', 'dirty', 'repository', 'written']
    """
    return CodeSnapshot(root).code_version(repository)


def versions():
    r"""
    The versions of Python, Sage, PARI and darmonpoints.

    EXAMPLES::

        sage: from darmonpoints.core.provenance import versions
        sage: sorted(versions())
        ['darmonpoints', 'pari', 'python', 'sage']
    """
    from importlib.metadata import PackageNotFoundError, version

    from sage.libs.pari import pari
    from sage.version import version as sage_version

    try:
        dp = version("darmonpoints")
    except PackageNotFoundError:
        dp = None
    return {
        "python": platform.python_version(),
        "sage": sage_version,
        "pari": ".".join(str(c) for c in pari.version()),
        "darmonpoints": dp,
    }


def make_header(seed=None, backend=None, magma_version=None, snapshot=None):
    r"""
    The header of a stored file, with the keys of the group store (schema 1 and 2). ``magma_version`` is only
    given by callers holding a started Magma session. With ``snapshot`` (a :class:`CodeSnapshot`) its commit is
    recorded, else the current one (as ``store.make_header`` does).
    """
    from sage.version import version as sage_version

    return {
        "created": datetime.datetime.now().isoformat(timespec="seconds"),
        "darmonpoints_commit": git_commit() if snapshot is None else snapshot.commit,
        "sage_version": sage_version,
        "magma_version": magma_version,
        "seed": None if seed is None else int(seed),
        "backend": backend,
    }


def read_header(header):
    r"""
    A header of any schema version with all the keys; ``backend`` of an old file is "magma" (they were all
    computed with Magma).
    """
    ans = {key: header.get(key) for key in
           ("created", "darmonpoints_commit", "sage_version", "magma_version", "seed", "backend")}
    if ans["backend"] is None:
        ans["backend"] = "magma"
    return ans
