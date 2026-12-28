"""Helpers of the store tests (WP 2c part iii): copies of stored entries in temporary roots, with a mutation."""
import contextlib
import copy
import gzip
import json
import os
import tempfile

from sage.all import QQ, ZZ, matrix

from ._helpers import STORE, require_store


def read(rel):
    from darmonpoints.groups import store as gstore

    require_store()
    return gstore.read_json(os.path.join(STORE, rel))


def sarith_rel(level):
    return "sarith/%s_%s_%s/PSL2.json.gz" % level


def sarith_data(level):
    return read(sarith_rel(level))


def write(root, rel, data):
    path = os.path.join(root, rel)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with gzip.open(path, "wt", encoding="utf-8") as f:
        f.write(json.dumps(data))
    return path


@contextlib.contextmanager
def root_with(level, data=None, rel=None, fuchsian=None):
    """A temporary root holding ``data`` (default: the stored entry of ``level``) at ``rel`` and the Fuchsian files of the
    stored entry (``fuchsian``: a map ``{path in the root: path in the store}`` adding or replacing some)."""
    stored = sarith_data(level)
    files = {stored["files"][k]: stored["files"][k] for k in ("Gn", "Gpn")}
    files.update(fuchsian or {})
    with tempfile.TemporaryDirectory() as tmp:
        for dst, src in files.items():
            if src is not None:
                write(tmp, dst, read(src))
        write(tmp, rel or sarith_rel(level), stored if data is None else data)
        yield tmp


def mutated(level, fn):
    data = copy.deepcopy(sarith_data(level))
    fn(data)
    return data


def rationals(M):
    return [str(x) for x in M.list()]


def conjugated(splitting, S):
    """The splitting dictionary conjugated by the exact matrix ``S`` (in QQ)."""
    out = dict(splitting)
    S = matrix(QQ, 2, 2, S)
    for key in ("I", "J"):
        M = matrix(QQ, 2, 2, [QQ(x) for x in splitting[key]])
        out[key] = rationals(S * M * ~S)
    return out


def negated_J(splitting):
    out = dict(splitting)
    out["J"] = [str(-QQ(x)) for x in splitting["J"]]
    return out


def shifted(splitting, key, i, amount):
    out = dict(splitting)
    out[key] = list(splitting[key])
    out[key][i] = str(QQ(out[key][i]) + amount)
    return out
