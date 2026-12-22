"""Case drivers of the golden corpus that recompute stored quantities (T1 / T2), Magma-free.

Every function here is self-contained (no investigations/ scripts) and imports level-computations modules lazily:
the group is read from the JSON store (``arith_group_store``), never built with Magma. They are the executable
counterparts of the one-off scripts that produced the frozen references (``darmon_points.py`` and
``route3_periods.py step1`` of investigations/l_analytic_part; see provenance in the corpus JSON).
"""
from __future__ import annotations

import time


def padic_json(x):
    """Coordinates of x in the basis 1, g (lift and absolute precision), valuation, defining polynomial."""
    Cp = x.parent()
    coeffs = list(x.polynomial().list()) if Cp.degree() > 1 else [x]
    coeffs += [Cp.base_ring()(0)] * (Cp.degree() - len(coeffs))
    return {"coords": [{"lift": str(c.lift()), "prec": str(c.precision_absolute())} for c in coeffs],
            "valuation": str(x.valuation()), "precision_absolute": str(x.precision_absolute()),
            "modulus": str(Cp.defining_polynomial(exact=True)) if Cp.degree() > 1 else "x", "p": int(Cp.prime())}


def padic_from_json(d, Cp=None):
    """Inverse of padic_json (Cp: the field Qp[g]/(modulus) to rebuild in; built if None)."""
    from sage.all import QQ, Qp
    p = d["p"]
    precs = [int(c["prec"]) for c in d["coords"] if c["prec"] != "+Infinity"]
    N = max(precs) + 10
    if Cp is None:
        f = QQ["x"](d["modulus"])
        Cp = Qp(p, N).extension(f, names="g") if f.degree() > 1 else Qp(p, N)
    base = Cp.base_ring()
    g = Cp.gen()
    return sum((Cp(base(QQ(c["lift"]), absprec=int(c["prec"]))) * g ** j
                for j, c in enumerate(d["coords"]) if c["prec"] != "+Infinity"), Cp(0))


def load_stored_group(p, D, N):
    """The stored S-arithmetic group (no Magma: any attempt to use it raises)."""
    import arith_group_store as ags
    import dvk_wrappers as dvkw
    G = ags.load_arith_group(p, D, N, magma=None)
    if G is None:
        raise ValueError(f"no stored S-arithmetic group for {(p, D, N)}")
    dvkw.check_eichler_orders(G, p, D, N)
    return G


def _embeddings(D_B, N, d):
    import data_management as dm
    return [str(e) for e in dm.retrieve_data("EMB", dm.embeddings_id(D_B, N, d))["embeddings"]]


def no_magma_hecke_reps(G):
    """The stored groups carry a lazy Magma, and get_hecke_reps defaults to use_magma=True (element_of_norm through
    Magma's ElementOfNorm). Force the long-enumeration path of element_of_norm on both groups of the BigArithGroup.
    (Baseline behaviour: without this the cycle smoothing and the homology kernel raise MagmaForbiddenError.)"""
    for H in [x for x in (G.Gn, getattr(G, "Gpn", None)) if x is not None]:
        H.get_hecke_reps = (lambda l, use_magma=True, g0=None, progress=False, _o=H.get_hecke_reps:
                            _o(l, use_magma=False, g0=g0, progress=progress))


def dp_points(curve, group, discs, signs, prec, embeddings=None, use_magma_hecke=False):
    """Quaternionic Darmon points J of the weight-2 newform of ``curve`` on the stored group, per sign, discriminant
    and cycle embedding; layout of the frozen references (dp_optimization/reference/*/*.json): result[sign][disc][emb]
    = {J: padic_json, nn, ell, known_multiple, working_prec}. Magma is forbidden for the whole call."""
    import arith_group_store as ags
    from sage.all import QQ, ZZ, EllipticCurve, sage_eval
    from sage.rings.padics.precision_error import PrecisionError
    from darmonpoints.cohomology_arithmetic import (ArithCoh, get_cocycle_from_elliptic_curve,
                                                    get_overconvergent_class_quaternionic)
    from darmonpoints.darmonpoints import construct_homology_cycle
    from darmonpoints.integrals import integrate_H1
    p, D_B, N = group
    E = EllipticCurve(curve)
    out = {}
    with ags.magma_forbidden():
        G = load_stored_group(p, D_B, N)
        Coh = ArithCoh(G)
        if not use_magma_hecke:
            no_magma_hecke_reps(G)
        cycles = {}
        for s in signs:
            phiE = get_cocycle_from_elliptic_curve(Coh, E, sign=s, use_magma=False)
            Phi = get_overconvergent_class_quaternionic(p, phiE, G, prec, s, E.ap(p), progress_bar=False,
                                                        Ename=curve)
            res = out.setdefault(str(s), {})
            for d in discs:
                vecs = _embeddings(D_B, N, d)
                for i in (embeddings if embeddings is not None else range(len(vecs))):
                    t0 = time.time()
                    if (d, i) not in cycles:
                        mu = 2 * G.Gn.B(sage_eval(vecs[i])) - (d % 2)
                        wprec = max(2 * prec + 10, 30)
                        while True:
                            try:
                                cycles[(d, i)] = construct_homology_cycle(
                                    p, G, d, wprec, lambda q: Coh.hecke_matrix(q).minpoly(),
                                    elliptic_curve=E, quadratic_embedding=mu) + (wprec,)
                                break
                            except PrecisionError:
                                wprec *= 2
                    cycle, nn, ell, wprec = cycles[(d, i)]
                    J = integrate_H1(G, cycle, Phi, 1, prec=wprec, twist=True, progress_bar=False)
                    eis = -ZZ(E.reduction(ell).count_points())
                    km = ZZ(nn * eis)
                    while km % p == 0:
                        km = ZZ(km / p)
                    res.setdefault(str(d), {})[str(i)] = {
                        "J": padic_json(J), "nn": str(nn), "ell": int(ell), "known_multiple": int(km),
                        "working_prec": int(wprec), "seconds": round(time.time() - t0, 1)}
    return out


# ---------------------------------------------------------------------------------------------------------------
# comparison of Darmon points modulo the homology class of the cycle
# ---------------------------------------------------------------------------------------------------------------
def classify_dp_point(a, b, E, tol=3):
    """Compare two values J of the same Darmon point computed from (possibly different) homologous cycles.
    Different smoothing elements change J by q_E^k times a root of unity (idea (l), dp_optimization/dp_jcompare.py).
    Returns {class: exact | zeta | qE_zeta | different, k, zeta_order, digits}, compared up to min(precision) (rule 6)."""
    from sage.all import ZZ, divisors
    from darmonpoints.tests.golden.rules import agree_abs
    n = agree_abs(a, b)
    N = min(a.precision_absolute(), b.precision_absolute())
    if n >= N:
        return {"class": "exact", "k": 0, "zeta_order": 1, "digits": int(N)}
    p = ZZ(a.parent().prime())
    q = E.tate_curve(p).parameter(prec=N + 30)
    r = a / b
    vq = q.valuation()
    k, rem = divmod(r.valuation(), vq) if vq else (0, 1)
    if rem != 0:
        return {"class": "different", "digits": int(n)}
    u = r / a.parent()(q) ** k if k else r
    f = a.parent().degree()
    for m in divisors(p ** f - 1):
        if agree_abs(u ** m, a.parent()(1)) >= N - tol:
            return {"class": "qE_zeta" if k else "zeta", "k": int(k), "zeta_order": int(m), "digits": int(N - tol)}
    return {"class": "different", "digits": int(n)}


def compare_dp_points(new, ref_by_sign, curve, p, allowed=("exact", "zeta", "qE_zeta")):
    """``new``: output of dp_points; ``ref_by_sign``: {"1": ref json (reference file layout), "-1": ...}. Every point
    present in ``new`` must exist in the reference and be classified in ``allowed``. Returns counts + max q_E power."""
    from sage.all import EllipticCurve
    E = EllipticCurve(curve)
    counts, worst, n = {}, 0, 0
    for s, bydisc in new.items():
        ref = ref_by_sign[s]["points"]
        for d, byemb in bydisc.items():
            for i, ent in byemb.items():
                a = padic_from_json(ent["J"])
                b = padic_from_json(ref[d][i]["J"], a.parent())
                c = classify_dp_point(a, b, E)
                counts[c["class"]] = counts.get(c["class"], 0) + 1
                worst = max(worst, abs(c.get("k", 0)))
                n += 1
                if c["class"] not in allowed:
                    raise AssertionError(f"sign {s} disc {d} emb {i}: {c}")
                for key in ("nn", "ell", "known_multiple"):
                    if key in ref[d][i] and str(ref[d][i][key]) != str(ent.get(key, ref[d][i][key])):
                        raise AssertionError(f"sign {s} disc {d} emb {i}: {key} differs {ent.get(key)} vs {ref[d][i][key]}")
    return {"points": n, "classes": counts, "max_abs_k": worst}


# ---------------------------------------------------------------------------------------------------------------
# cell E (periods): Per_E^s(c) = q_E^(-phi_E^s(c)) up to a root of unity (Greenberg-Stevens), 5_6_1, 30a1
# ---------------------------------------------------------------------------------------------------------------
def periods_cell_E(level=(5, 6, 1), curve="30a1", ell=7, prec=60):
    """Stored group, Phi_E^s lifted as in darmon_point, kernel of the Mayer-Vietoris map filtered by T_ell - a_ell,
    Per_E^s(c) = x-int_{xi1} Phi / x-int_{xi2} Phi (xi2 with twist=True, as findcurve). Returns {s_c: k} with
    Per = q_E^k * (root of unity) to ``prec`` digits (investigations/l_analytic_part/scripts/route3_periods.py step1)."""
    import arith_group_store as ags
    from sage.all import QQ, ZZ, EllipticCurve, Qq
    from sage.rings.padics.precision_error import PrecisionError
    from darmonpoints.cohomology_arithmetic import (ArithCoh, get_cocycle_from_elliptic_curve,
                                                    get_overconvergent_class_quaternionic)
    from darmonpoints.homology import get_homology_kernel, inverse_shapiro, lattice_homology_cycle
    from darmonpoints.integrals import integrate_H1
    p, D, N = (ZZ(x) for x in level)
    E = EllipticCurve(curve)
    a_ell = ZZ(E.ap(ell))
    a_p = ZZ(E.ap(p))
    q = E.tate_curve(p).parameter(prec=prec + 20)
    out = {}
    with ags.magma_forbidden():
        G = load_stored_group(p, D, N)
        no_magma_hecke_reps(G)
        Coh = ArithCoh(G)
        ker = get_homology_kernel(G, hecke_data=[(ell, QQ["x"]([-a_ell, 1]))])
        xls = [inverse_shapiro(G, o) for o in ker]
        out["kernel_rank"] = len(ker)
        for s in (1, -1):
            phi = get_cocycle_from_elliptic_curve(Coh, E, sign=s)
            Phi = get_overconvergent_class_quaternionic(p, phi, G, prec, s, a_p, progress_bar=False, Ename=curve)
            for k, xl in enumerate(xls):
                wprec = max(2 * prec + 10, 100)
                while True:
                    try:
                        xi1, xi2 = lattice_homology_cycle(G.prime(), G.Gn, G.wp(), xl, wprec)
                        break
                    except PrecisionError:
                        wprec *= 2
                I1 = integrate_H1(G, xi1, Phi, 1, prec=wprec, twist=False, progress_bar=False)
                I2 = integrate_H1(G, xi2, Phi, 1, prec=wprec, twist=True, progress_bar=False)
                per = (I1 / I2)
                per = per.add_bigoh(prec + per.valuation())
                Cp = per.parent()
                qC = Cp(QQ(q.lift())).add_bigoh(q.precision_absolute()) if Cp.degree() == 1 else Cp(q)
                kq = QQ(per.valuation()) / q.valuation()
                L = per.log(p_branch=0) - kq * qC.log(p_branch=0)
                dig = int(L.precision_absolute()) if L.is_zero() else int(L.valuation())
                out[f"s{s:+d}_c{k}"] = {"k": str(kq), "log_digits": dig, "precision": int(per.precision_absolute())}
    return out
