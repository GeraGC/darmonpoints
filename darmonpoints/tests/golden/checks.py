"""Check functions of the golden corpus (kind "check"): each raises on failure and returns a small info dict."""
from __future__ import annotations

import functools
import json
import os
import tempfile
from pathlib import Path

from darmonpoints.tests.golden.rules import MIN_DIGITS

HERE = Path(__file__).resolve().parent
REFS = HERE / "refs"
DVK_DATABASE = Path(os.environ.get("GOLDEN_DVK_DATABASE", Path.home() / "DarmonVonk/dvk-database"))


def ref(name):
    return json.loads((REFS / name).read_text())


# ---- stored-data checks (dvk-database check_export) ------------------------------------------------------------
@functools.lru_cache(maxsize=None)
def _export_result(level):
    import argparse
    import importlib.util
    import sys
    sys.path.insert(0, str(DVK_DATABASE))
    spec = importlib.util.spec_from_file_location("dvk_check_export", DVK_DATABASE / "tests/check_export.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    mod.REPO = Path(tempfile.mkdtemp(prefix="golden_check_export_"))     # results/ goes here, not into dvk-database
    data = DVK_DATABASE / "build/data"
    catalog = json.loads((data / "catalog.json").read_text())
    precision = catalog["kinds"]["jvalues"]["levels"][level]["precision"]
    return mod.check_level(argparse.Namespace(level=level, precision=precision, data=str(data)))


def check_export_counts(levels):
    """T1-01/02: counts, certificate statuses and failures of check_export equal the frozen ones (rule 1)."""
    info = {}
    for level in levels:
        r = _export_result(level)
        f = ref(f"check_export_{level}.json")
        for key in ("level", "precision", "n_points", "stats", "certificate_status", "n_failures"):
            assert r[key] == f[key], f"{level}: {key}: {r[key]} != frozen {f[key]}"
        assert not r["failures"], f"{level}: failures {list(r['failures'])}"
        info[level] = r["n_points"]
    return info


def check_export_part(levels, what):
    """T1-03..05: one slice of the same run: snippet (rule 1 + 6 on the stored J), lindep digits, in-field."""
    info = {}
    for level in levels:
        r = _export_result(level)
        if what == "snippet":
            assert r["stats"]["snippet_checked"] == r["n_points"], f"{level}: snippet_checked"
            bad = {k: v for k, v in r["n_failures"].items() if k.startswith("snippet")}
        elif what == "lindep":
            bad = {k: v for k, v in r["n_failures"].items() if "ff" in k or "lindep" in k}
            gaps = {k: v for k, v in r["precision_minus_cancelled_digits"].items()
                    if int(k.split(":")[1]) not in (0, -1)}
            assert not gaps, f"{level}: lindep cancels fewer digits than the precision: {gaps}"
        elif what == "in_field":
            bad = {k: v for k, v in r["n_failures"].items() if k.startswith("in_field")}
        assert not any(bad.values()), f"{level}: {bad}"
        info[level] = {"snippet": r["stats"].get("snippet_checked"), "in_field": r["stats"].get("in_field_checked")}
    return info


# ---- Darmon points recomputed without Magma -------------------------------------------------------------------
def dp_recompute(reference, curve, group, discs, signs, prec, embeddings=None, ref_files=None):
    """T1-11..13, T1-17: dp_points (Magma forbidden) against a frozen reference (golden/refs/dp/<reference>),
    modulo the homology class of the cycle (exact, root of unity, or q_E^k x root of unity; rule 6 for the digits)."""
    from darmonpoints.tests.golden import cases
    new = cases.dp_points(curve, tuple(group), list(discs), list(signs), prec, embeddings=embeddings)
    refs = {}
    for s in signs:
        sfx = "+1" if s == 1 else "-1"
        raw = json.loads((REFS / "dp" / reference / (ref_files % sfx)).read_text())
        if "modes" in raw:      # fused_765 regress file: one point, the legacy-mode J (identical to the new modes)
            a = json.loads(raw["args"].replace("'", '"')) if isinstance(raw["args"], str) else raw["args"]
            raw = {"points": {str(a["disc"]): {str(a["emb"]): {"J": raw["modes"]["legacy"]["J"]}}}}
        refs[str(s)] = raw
    return cases.compare_dp_points(new, refs, curve, group[0], tag=reference, min_digits=max(MIN_DIGITS, prec - 8))


def dp_frozen_pair(lo, hi, curve, p, discs):
    """T1-14: the frozen references at two precisions ((dir, file pattern) each) agree up to the lower one (rule 6)."""
    from darmonpoints.tests.golden import cases
    info = {}
    for s in ("+1", "-1"):
        a = json.loads((REFS / "dp" / lo[0] / (lo[1] % s)).read_text())["points"]
        b = json.loads((REFS / "dp" / hi[0] / (hi[1] % s)).read_text())["points"]
        key = s.replace("+", "")
        new = {key: {d: {i: {"J": e["J"]} for i, e in a[d].items()} for d in discs}}
        info[s] = cases.compare_dp_points(new, {key: {"points": b}}, curve, p, tag=f"pair:{lo[0]}:{hi[0]}")
    return info


def periods_cell_E_check(prec=60):
    """Synthetic reference of cell E: Per_E^s(c) = q_E^(-phi_E^s(c)) (frozen exponents of route3 step1)."""
    from darmonpoints.tests.golden import cases
    r = cases.periods_cell_E(prec=prec)
    exp = ref("cell_E_5_6_1_30a1.json")["k"]
    assert r["kernel_rank"] == 2
    for key, k in exp.items():
        assert r[key]["k"] == str(k), f"{key}: exponent {r[key]['k']} != {k}"
        assert r[key]["log_digits"] >= prec - 5, f"{key}: log agrees to {r[key]['log_digits']} digits only"
    return r


def dv_algdep_point(freeze_to=None):
    """T1-16: doctest V1 with its output frozen: J of the DV point p=5, D=13, level (1, 3), prec 60, parity '+', and the
    number field of its recognition (stdout polynomial 7*x^2 - 11*x + 7, disc -75). Compared with J directly (rule 5: no inversion; rule 6); the field polynomial exactly (rule 1)."""
    from darmonpoints.darmonvonk import darmon_vonk_point
    from darmonpoints.tests.golden import cases
    from darmonpoints.tests.golden.rules import agree_to_min_precision
    ent = darmon_vonk_point(5, 1, 3, 13, 60, parity="+", recognize_point="algdep")[0]
    J, field = ent[0], str(ent[7])
    cur = {"J": cases.padic_json(J), "field": field, "recognized_polynomial_stdout": "7*x^2 - 11*x + 7"}
    if freeze_to:
        Path(freeze_to).write_text(json.dumps(cur, indent=1))
        return {"frozen": freeze_to}
    exp = ref("T1-16_dv_algdep.json")
    assert field == exp["field"], f"{field} != frozen {exp['field']}"
    Jr = cases.padic_from_json(exp["J"], J.parent())
    # rule 5: no inversion outside Hecke cases; rule 6: min precision with a floor on the compared digits
    n = agree_to_min_precision(J, Jr, margin=2, what="T1-16 J")
    return {"digits": int(n)}


def darmon_point_78a1():
    """T1-18: doctest D2 (78a1, p = 13, D = 5, prec 20): P = +- P0 + torsion, P0 = (22, 48 a - 11)."""
    from sage.all import EllipticCurve
    from darmonpoints.darmonpoints import darmon_point
    P = darmon_point(13, EllipticCurve("78a1"), 5, 20, use_magma=False, progress_bar=False)
    E = P.curve()
    a = E.base_ring().gen()
    P0 = E(22, 48 * a - 11)
    assert any(P == s * P0 + T for s in (1, -1) for T in E.torsion_points()), str(P)
    return {"point": str(P)}


def darmon_point_35a1():
    """T1-15: doctest D1: Stark-Heegner point p = 7, D = 41, prec 20 of 35a1 is -70*alpha + 449."""
    from sage.all import EllipticCurve
    from darmonpoints.darmonpoints import darmon_point
    P = darmon_point(7, EllipticCurve("35a1"), 41, 20, cohomological=False, use_magma=False, use_ps_dists=True,
                     progress_bar=False)[0]
    assert str(P) == "-70*alpha + 449", str(P)
    return {"point": str(P)}


def certificates_stored_cell(level="5_6_1", cell="8_53", precision=700, parities=("p", "m", "e", "o", "n")):
    """T1-07 (re-pointed): the stored certificate comparison files of 5_6_1 (8, 53) at P700 (datasets/certificates). The
    level-computations test_certificates.StoredDataTests needs the P200 lindep files of this cell, which no longer exist
    anywhere (lindeps_before_d81fc5c was removed in the 2026-12-03 history cleanup); the P700 files of the same cell are
    the nearest existing data with recognition and certificate files. Every comparison must agree (no conflict), the
    value parities p, m, e, o must be certified by lindep and in-field together with their method list, and the in-field
    files must exist next to them."""
    from sage.all import load
    root = Path(os.environ.get("DVK_READ_FROM", Path.home() / "DarmonVonk/datasets"))
    info = {}
    for par in parities:
        path = root / "certificates" / level / cell / "0" / f"1_{par}_{precision}.sobj"
        assert path.exists(), f"missing certificate file {path}"
        contents = load(path.as_posix())
        gd = contents.pop("generic_data")
        assert contents, f"{path}: no comparison entries"
        statuses = sorted({c["status"] for c in contents.values()})
        assert "conflict" not in statuses, f"{path}: conflict {statuses}"
        assert statuses == ["agree"], f"{path}: statuses {statuses}"
        assert set(gd["methods"]) >= {"lindep", "algdep", "in_field", "lindep_support"}, gd["methods"]
        for key, comparison in contents.items():
            methods = {c["method"].split("/")[0] for c in comparison["certificates"]}
            if par in ("p", "m", "e", "o"):
                assert {"lindep", "in_field"} <= methods, f"{path} {key}: methods {methods}"
            assert comparison["groups"] and len(comparison["groups"]) == 1, f"{path} {key}: groups {comparison['groups']}"
        if par in ("p", "m", "e", "o", "n"):
            assert (root / "in_field" / level / cell / "0" / f"1_{par}_{precision}.sobj").exists(), f"missing in_field {par}"
        info[par] = {"entries": len(contents), "status": statuses}
    return info


def corpus_consistency():
    """T0-22: every reference file of every corpus tier exists with its recorded sha256; every item records provenance
    and an eps_cy entry; rule 4 stays active with an (empty) observed set: any recorded eps_cy^k must lie in the allowed
    set; rule 7 (no exact lindep comparison of pre-d81fc5c files): items that declare 'exact_lindep' must carry a commit
    date. Items with data_gap declared are listed (and fail in the T1 run, never skip)."""
    import hashlib
    from darmonpoints.tests.golden.rules import RuleViolation, lindep_exact_allowed
    observed = []
    n_refs = 0
    for tier in ("t0", "t1", "t2"):
        for item in json.loads((HERE / f"corpus_{tier}.json").read_text()):
            for r in item.get("reference", []):
                p = Path(r["path"]).expanduser()
                p = p if p.is_absolute() else HERE / p
                assert p.exists(), f"{item['id']}: missing reference {r['path']}"
                assert hashlib.sha256(p.read_bytes()).hexdigest() == r["sha256"], f"{item['id']}: sha256 differs for {r['path']}"
                n_refs += 1
            assert item.get("provenance", {}).get("darmonpoints"), f"{item['id']}: no provenance"
            eps = item.get("eps_cy")
            if eps and eps.get("recorded") is not None:
                observed.append((item["id"], eps["recorded"]))
                if eps["recorded"] not in eps["allowed"]:
                    raise RuleViolation(f"{item['id']}: eps_cy^{eps['recorded']} outside the allowed set {eps['allowed']}")
            if item.get("exact_lindep") and not lindep_exact_allowed(item.get("lindep_provenance")):
                raise RuleViolation(f"{item['id']}: exact lindep comparison without post-d81fc5c provenance (rule 7)")
    return {"references": n_refs, "eps_cy_observed": observed}


def schottky_period_vs_naive(prec=20):
    """T0-06: the doctest of SchottkyGroup.period (3-adic, genus 2) at a precision where the improvement iteration of
    _u_function matters: period(i, j) agrees with period_naive(i, j) to ``prec`` digits. Without ``improve`` the
    agreement drops to 6 digits at prec 20 (mutation tested); the doctest at prec 10 and the finder-selected docstring
    did not exercise this path."""
    from sage.all import Qp, matrix
    from darmonpoints.schottky import SchottkyGroup
    K = Qp(3, 300)
    G = SchottkyGroup(K, (matrix(K, 2, 2, [-5, 32, -8, 35]), matrix(K, 2, 2, [-13, 80, -8, 43])))
    vals = {}
    for i, j in ((0, 0), (0, 1), (1, 1)):
        v = (G.period_naive(i, j, prec) - G.period(i, j, prec)).valuation()
        assert v >= prec, f"period({i},{j}) differs from period_naive to {v} < {prec} digits"
        vals[f"{i}{j}"] = int(v)
    return vals
