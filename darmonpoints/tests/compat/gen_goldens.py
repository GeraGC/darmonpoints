"""Regenerate frozen_interface.json (signatures of the frozen API) and goldens.json (the bit-for-bit conventions) from
the CURRENT tree. Run it only on a tree known to be the reference (the baseline pre-rewrite, 5557b08), never to make a
failing test pass. Needs Sage; the lc parts need level_computations / data_management on sys.path and the datasets.

    sage -python gen_goldens.py <census.json>
"""
import hashlib, importlib, inspect, json, os, sys
import sage.all  # noqa: F401
from sage.all import ZZ, Qp, QQ, PolynomialRing

HERE = os.path.dirname(os.path.abspath(__file__))

def sig(obj):
    try:
        return str(inspect.signature(obj))
    except (TypeError, ValueError):
        return None

def classify(o):
    return "module" if inspect.ismodule(o) else "class" if inspect.isclass(o) else "callable" if callable(o) else "value"

def frozen_interface(census_path):
    symbols = json.load(open(census_path))["symbols"]
    out = {}
    for full in sorted(symbols):
        parts = full.split(".")
        if len(parts) < 3 or parts[-1].startswith("__"):
            continue
        mod, name = ".".join(parts[:-1]), parts[-1]
        try:
            o = getattr(importlib.import_module(mod), name)
        except (ImportError, AttributeError):
            out[full] = {"kind": "missing_in_baseline", "research_private": name.startswith("_"), "signature": None}
            continue
        if inspect.ismodule(o):
            continue
        kind = classify(o)
        out[full] = {"kind": kind, "research_private": name.startswith("_"),
                     "signature": sig(o) if kind in ("class", "callable") else None}
    return out

# members of the objects that lc and the investigations use through the S-arithmetic group
MEMBERS = {
    "darmonpoints.sarithgroup.BigArithGroup_class": ["__init__", "large_group", "prime", "base_ring_local_embedding", "small_group", "embed", "get_embedding", "embedding_precision"],
    "darmonpoints.arithgroup.ArithGroup_rationalquaternion": ["__init__", "_is_in_order", "_get_O_basis", "element_of_norm", "enumerate_elements", "get_hecke_reps", "get_hecke_data", "embed_order"],
    "darmonpoints.arithgroup_generic.ArithGroup_generic": ["_is_in_order", "_get_O_basis", "enumerate_elements", "get_hecke_reps", "get_hecke_data"],
    # instance-method surface lc calls on cocycle objects (0g review fix)
    "darmonpoints.darmonvonk.OverconvergentDVCocycle": ["improve", "_evaluate_at_cycle"],
    "darmonpoints.cohomology_abstract.CohomologyElement": ["pair_with_cycle"],
    "darmonpoints.cohomology_abstract.CohomologyGroup": ["group"],
    "darmonpoints.cohomology_arithmetic.CohArbitrary": ["apply_hecke_operator"],
}

def members():
    out = {}
    for cls, names in MEMBERS.items():
        mod, cn = cls.rsplit(".", 1)
        C = getattr(importlib.import_module(mod), cn)
        for n in names:
            m = inspect.getattr_static(C, n, None)
            if m is None:
                out[f"{cls}.{n}"] = None
                continue
            cm = type(m).__name__ == "CachedMethod"
            f = getattr(getattr(C, n), "f") if cm else getattr(m, "__func__", m)  # CachedMethodCaller keeps the function in .f
            out[f"{cls}.{n}"] = {"signature": sig(f), "cached_method": cm}
    return out

def c1_goldens():
    x = PolynomialRing(QQ, "x").gen()
    out = {}
    for p in (5, 7, 11):
        from sage.all import GF
        delta = next(a for a in range(2, p) if not GF(p)(a).is_square())
        K = Qp(p, 30).extension((x * x - delta).change_ring(Qp(p, 30)), names="g")
        from darmonpoints.util import our_sqrt, our_nroot
        rec = {"delta": int(delta)}
        for D in (5, 8, 53, 77, 12, 21):
            try:
                r = our_sqrt(K(4 * D), return_all=True)
            except ValueError:
                r = []
            rec[f"sqrt4D_{D}"] = [[str(c.add_bigoh(12)) for c in s.polynomial().list()] for s in r]
        rec["sqrt_delta"] = [[str(c.add_bigoh(12)) for c in s.polynomial().list()] for s in our_sqrt(K(delta), return_all=True)]
        rec["first_sqrt_delta"] = [str(c.add_bigoh(12)) for c in our_sqrt(K(delta)).polynomial().list()]
        n = 3 if p != 7 else 3
        try:
            rt = our_nroot(K(1), n, return_all=True)
        except ValueError:
            rt = []
        rec["cuberoots_of_1"] = [[str(c.add_bigoh(12)) for c in s.polynomial().list()] for s in rt]
        out[str(p)] = rec
    return out

def lc_goldens():
    import data_management as dm
    from level_computations import embedding_labels as el
    data = el.precomputed_data()
    out = {"precomputed_sha256": data["sha256"], "tables": {}}
    keys = [k for k in data["EMB"] if k.startswith("EMB_6_5_")]
    keys = sorted(keys, key=lambda k: int(k.split("_")[-1]))[:3] + sorted([k for k in data["EMB"] if k.startswith("EMB_10_7_")], key=lambda k: int(k.split("_")[-1]))[:2]
    gp = el.gp_session()
    for k in keys:
        _, B, N, D = k.split("_")
        t = el.embedding_table(int(B), int(N), int(D), gp=gp, data=data)
        out["tables"][k] = {"labels": [[list(S), c] for S, c in t["labels"]],
                            "embeddings_sha256": hashlib.sha256(json.dumps(t["embeddings"]).encode()).hexdigest(),
                            "checks_ok": bool(all(v is True or (isinstance(v, dict) and all(v.values())) for v in t["checks"].values())) if isinstance(t["checks"], dict) else None}
    return out

if __name__ == "__main__":
    import darmonpoints
    gold = {"tree": os.path.dirname(darmonpoints.__file__), "C1": c1_goldens()}
    try:
        gold["lc"] = lc_goldens()
    except Exception as e:  # report, do not hide
        gold["lc"] = None
        print("lc goldens NOT generated:", repr(e))
    json.dump({"symbols": frozen_interface(sys.argv[1]), "members": members()}, open(os.path.join(HERE, "frozen_interface.json"), "w"), indent=1)
    json.dump(gold, open(os.path.join(HERE, "goldens.json"), "w"), indent=1)
    print("ok", len(frozen_interface(sys.argv[1])))
