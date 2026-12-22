"""Generate corpus_t0.json / corpus_t1.json / corpus_t2.json (run once, commit the output; python3, no Sage needed).
Items follow audit/G1_golden_corpus.md section 4; the ids are those of G1.  Hashes are those of the files used."""
import hashlib
import json
import os
from pathlib import Path

HERE = Path(__file__).resolve().parent
INV = Path.home() / "DarmonVonk/investigations"
DATASETS = Path.home() / "DarmonVonk/datasets"
BASE = {"darmonpoints": "5557b08 (tag pre-rewrite)", "level_computations": "3dadff3", "datasets": "f4fe87ed"}
EPS_NA = {"allowed": [0, 24, -24], "recorded": None,
          "note": "no PARI-built group in this item (stored Magma-built group on both sides): no eps_cy factor expected. "
                  "Director decision 2026-12-22: rule 4 stays active with an empty observed set until a PARI-built 7_6_5 "
                  "reference is frozen (after WP 0c makes PARI groups storable); T0-22 checks every recorded value."}


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def origin(rel):
    """Host / date / precision of a frozen reference (review fix: per-reference provenance)."""
    if rel.startswith("refs/check_export_"):
        return "counts copied from dvk-database tests/check_export.py on build/data (datasets f4fe87ed), precision = catalog precision of the level; frozen 2026-12-22 (WP 0a)"
    if rel.startswith("refs/dp/regress_main"):
        return "fused_765 regress JSON of the darmonpoints dp-fused-765 branch (2026-12-17, Magma-era group, P160, single point), copied unchanged"
    if rel.startswith("refs/dp/expected_classes"):
        return "baseline recompute 5557b08 (Magma forbidden, a13, 2026-12-22, WP 0a review fix): per point class / k / zeta order / compared precision N / digits; 561_p20 and 561_p60 re-frozen 2026-12-22 (s0/t1-12-refreeze): reps from datasets/arith_groups_v2 (stored PARI reps, WP 0c), 32 points changed zeta_order 1 -> 2 (ratio -1), old class kept per point under 'replaces'"
    if rel.startswith("refs/dp/"):
        prec = rel.split("_p")[-1].split("/")[0] if "_p" in rel else "?"
        return f"dp_optimization reference/{rel.split('/')[2]} (Magma-era darmon_points.py runs, P{prec}), copied unchanged"
    if rel.startswith("refs/T1-16"):
        return "frozen on the baseline 5557b08 (a13, 2026-12-22, logs/freeze16b.log), precision 60, darmon_vonk_point(5,1,3,13,60,'+')"
    if rel.startswith("refs/cell_E"):
        return "route3 step1 5_6_1 P60 (frozen_from_run 2026-12-01 a04, Magma used then), exponents reproduced Magma-free on the baseline 2026-12-22"
    return None


def refs(*paths):
    out = []
    for p in paths:
        p = Path(p)
        if not p.is_absolute():
            p = HERE / p
        try:
            rel = str(p.relative_to(HERE))
        except ValueError:
            rel = str(p).replace(str(Path.home()), "~")
        out.append({"path": rel, "sha256": sha(p), "origin": origin(rel)})
    return out


def dpref(case, name):
    return refs(HERE / "refs/dp" / case / name)


K0 = "darmonpoints.tests.golden.checks:"
T0 = [
    dict(id="T0-01", title="stored group (5,6,1): round trip, rebuild without Magma", rule="E", kind="unittest",
         lc_modules=["tests.test_arith_group_store"], reference=refs("../../../../../level-computations-dev/tests/data") if False else [],
         source="level-computations tests/data/arith_groups (fixture)"),
    dict(id="T0-02", title="H^1 of 5_6_1: 2 in spec(T13), -4 in spec(T7)", rule="E", kind="doctest",
         module="darmonpoints.cohomology_abstract", line=55, source="doctest H1"),
    dict(id="T0-03", title="Hecke T_l Shapiro vs non-Shapiro (5,1,11), l in 2,3,7; M2 M3 = M3 M2", rule="E", kind="doctest",
         module="darmonpoints.cohomology_arithmetic", line=683, source="doctest H3"),
    dict(id="T0-04", title="quadratic fields embed in B (local embedding booleans)", rule="E", kind="doctest",
         module="darmonpoints.quatorder", line=863, source="doctest A5"),
    dict(id="T0-05", title="quadratic_field_embeds_in_quaternion_algebra", rule="E", kind="doctest",
         module="darmonpoints.util", line=2901, source="doctest A5"),
    dict(id="T0-06", title="Schottky period (u_function / improve path) vs period_naive agree to 20 digits", rule="M(p^prec)", kind="check",
         func=K0 + "schottky_period_vs_naive", params={"prec": 20}, timeout_s=300, source="doctest P1 (SchottkyGroup.period) at prec 20"),
    dict(id="T0-07", title="parity identities Jp = Jeven J0/Jodd, Jm, Jn on synthetic values", rule="E", kind="unittest",
         lc_tests=["tests.test_parity_n.SyntheticTests"], source="test_parity_n (synthetic part)"),
    dict(id="T0-08", title="lift-free field isomorphism and generic_data record (the Jp/Jq formulas are pinned by T0-07 and T1-10, not here)", rule="E", kind="unittest",
         lc_tests=["tests.test_lift_free.TestFieldIsomorphism", "tests.test_lift_free.TestGenericDataRecord"],
         source="test_lift_free (identities)"),
    dict(id="T0-09", title="Hecke killers on commuting matrices (minpoly, killers, heights)", rule="E", kind="unittest",
         lc_modules=["tests.test_hecke_killers"], source="test_hecke_killers"),
    dict(id="T0-10", title="Q_25 synthetic algebraic numbers: roots of unity, power polys, Newton valuations", rule="E",
         kind="unittest", lc_modules=["tests.test_util", "tests.test_intersections"], source="test_util, test_intersections"),
    dict(id="T0-11", title="B1 field convention (p = 3,5,7,13)", rule="E", kind="unittest",
         lc_modules=["tests.test_field_convention"], source="test_field_convention"),
    dict(id="T0-12", title="conjectural field of Dcy 140, 92/588", rule="R", kind="unittest",
         lc_modules=["tests.test_conjectural_field"], source="test_conjectural_field"),
    dict(id="T0-13", title="non-fundamental discriminants (synthetic)", rule="E", kind="unittest",
         lc_modules=["tests.test_non_fundamental"], source="test_non_fundamental"),
    dict(id="T0-14", title="per-discriminant cycle scaling", rule="E", kind="unittest",
         lc_modules=["tests.test_jcomputation_scaling"], source="test_jcomputation_scaling"),
    dict(id="T0-15", title="lindep unit coefficient rules", rule="E", kind="unittest",
         lc_modules=["tests.test_lindep_units"], source="test_lindep_units"),
    dict(id="T0-16", title="certificate status labels, support and stage, error records", rule="E", kind="unittest",
         lc_modules=["tests.test_certificate_reports"], source="test_certificate_reports (no-data part)"),
    dict(id="T0-17", title="Hecke provenance writes, partial store (tmp)", rule="E", kind="unittest",
         lc_modules=["tests.test_hecke_provenance"], source="test_hecke_provenance"),
    dict(id="T0-18", title="Hecke polynomial action on cocycles: identity and linearity", rule="E", kind="doctest",
         module="darmonpoints.cohomology_arithmetic", line=870, source="doctest H4"),
    dict(id="T0-19", title="Hecke action on 1-chains keeps cycles closed; polynomial action linear", rule="E", kind="doctest",
         targets=[{"module": "darmonpoints.homology", "line": 487}, {"module": "darmonpoints.homology", "line": 562}],
         source="doctests V3, V4"),
    dict(id="T0-20", title="embedding labels (gp only)", rule="E", kind="unittest",
         lc_modules=["tests.test_embedding_labels"], source="test_embedding_labels"),
    dict(id="T0-21", title="the 7 comparison rules (unit tests of rules.py)", rule="all", kind="unittest",
         lc_modules=[], dp_modules=["darmonpoints.tests.golden.test_rules"], source="new (this WP)"),
    dict(id="T0-23", title="mutation tests of the harness: DP sign flip / last digits / lowered precision, failing unittest, hung item with grandchild",
         rule="all", kind="unittest", lc_modules=[], dp_modules=["darmonpoints.tests.golden.test_mutations"], source="new (review fix)"),
    dict(id="T0-22", title="corpus self-consistency: reference sha256, provenance, eps_cy recorded values in the allowed set (rule 4), rule 7 provenance",
         rule="4, 7", kind="check", func="darmonpoints.tests.golden.checks:corpus_consistency", params={}, source="new (review fix)"),
]
for it in T0:
    it.update(tier="T0", magma_free=True, eps_cy=None, provenance=BASE, reference=it.get("reference", []))

K = "darmonpoints.tests.golden.checks:"
LEVELS = ["7_6_5", "3_10_1", "3_10_7", "3_14_5", "5_14_3", "5_6_1", "5_6_7"]
OTHER = LEVELS[1:]
d = lambda case, pat: dict(reference=dpref(case, pat % "+1") + dpref(case, pat % "-1"))
T1 = [
    dict(id="T1-01", title="check_export counts at 7_6_5 P500 (960 points)", rule="E (counts)", kind="check",
         func=K + "check_export_counts", params={"levels": ["7_6_5"]}, timeout_s=600, reference=refs("refs/check_export_7_6_5.json")),
    dict(id="T1-02", title="check_export counts for the other six levels", rule="E (counts)", kind="check",
         func=K + "check_export_counts", params={"levels": OTHER}, timeout_s=1800,
         reference=refs(*[f"refs/check_export_{l}.json" for l in OTHER])),
    dict(id="T1-03", title="snippet round trip (exported snippet = stored J, same valuation and precision)", rule="E, M(p^N)",
         kind="check", func=K + "check_export_part", params={"levels": LEVELS, "what": "snippet"}, timeout_s=1800, reference=[]),
    dict(id="T1-04", title="lindep ff cancels the certified root to the relative precision", rule="M(p^N)",
         kind="check", func=K + "check_export_part", params={"levels": LEVELS, "what": "lindep"}, timeout_s=1800, reference=[]),
    dict(id="T1-05", title="in-field x = beta/gamma in NumberField(H)", rule="R", kind="check",
         func=K + "check_export_part", params={"levels": LEVELS, "what": "in_field"}, timeout_s=1800, reference=[]),
    dict(id="T1-06", title="recognition (5_6_1, Dco 8, Dcy 92)", rule="E records, R", kind="unittest",
         lc_modules=["tests.test_recognition"], forbid_skips=True, timeout_s=1200, reference=[]),
    dict(id="T1-07", title="certificates: stored comparison files of 5_6_1 (8,53) P700 (re-pointed from P200)", rule="E, R", kind="check",
         func=K + "certificates_stored_cell", params={}, timeout_s=600, reference=[],
         source="level-computations tests/test_certificates.py StoredDataTests, re-pointed",
         repoint_note="Review fix 2026-12-22: the lc test reads the WORK roots (PhD_tests/Level_computations), needs the P200 J values "
                      "(present), P200 algdeps (present) and the P200 lindep files of 5_6_1 (8,53), which exist nowhere (lindeps/ holds "
                      "only P700; lindeps_before_d81fc5c was removed in the 2026-12-03 history cleanup). The 18 other tests of the "
                      "module are not in the corpus any more except through T0-16; the item now checks the stored P700 certificate files "
                      "of the same cell (all comparisons agree, lindep + in-field present, in-field files exist). Stored data is never "
                      "regenerated."),
    dict(id="T1-08", title="parity n (5_6_1 (53,12) P700): Jn database values", rule="E, U", kind="unittest",
         lc_modules=["tests.test_parity_n"], forbid_skips=True, timeout_s=1200, reference=[]),
    dict(id="T1-09", title="lift-free stored spot checks (4 pairs)", rule="U (rule 3: Jp, Jq)", kind="unittest",
         lc_modules=["tests.test_lift_free"], forbid_skips=True, timeout_s=1200, reference=[]),
    dict(id="T1-10", title="lift-free database values", rule="E", kind="unittest",
         lc_modules=["tests.test_lift_free_db", "tests.test_certificate_reports"], forbid_skips=True, timeout_s=1200, reference=[]),
    dict(id="T1-11", title="DP points 30a1 on 3_10_1, discs 53, 77, signs +-1, P100, Magma forbidden", rule="M(p^N), cycle class",
         kind="check", func=K + "dp_recompute",
         params={"reference": "3101_p100", "curve": "30a1", "group": [3, 10, 1], "discs": [53, 77], "signs": [1, -1],
                 "prec": 100, "ref_files": "30a1_3_10_1_P100ref_s%s.json"}, timeout_s=3600,
         cell="A", **d("3101_p100", "30a1_3_10_1_P100ref_s%s.json")),
    dict(id="T1-12", title="DP points 30a1 on 5_6_1, discs 53, 77, 93, P20 and P60", rule="M(p^N), cycle class", kind="check",
         checks=[{"func": K + "dp_recompute", "params": {"reference": c, "curve": "30a1", "group": [5, 6, 1],
                                                         "discs": [53, 77, 93], "signs": [1, -1], "prec": pr,
                                                         "ref_files": f"30a1_5_6_1_P{pr}ref_s%s.json"}}
                 for c, pr in (("561_p20", 20), ("561_p60", 60))], timeout_s=3600, cell="A",
         reference=dpref("561_p20", "30a1_5_6_1_P20ref_s+1.json") + dpref("561_p20", "30a1_5_6_1_P20ref_s-1.json")
         + dpref("561_p60", "30a1_5_6_1_P60ref_s+1.json") + dpref("561_p60", "30a1_5_6_1_P60ref_s-1.json")),
    dict(id="T1-13", title="DP point 210e1 on 7_6_5, disc 24, emb 0, sign +1, P60 (the full set costs ~2 h)", rule="M(p^N), cycle class",
         kind="check", func=K + "dp_recompute",
         params={"reference": "765_p60", "curve": "210e1", "group": [7, 6, 5], "discs": [24], "signs": [1], "prec": 60,
                 "embeddings": [0], "ref_files": "210e1_7_6_5_P60ref_s%s.json"}, timeout_s=7200, cell="A",
         reference=dpref("765_p60", "210e1_7_6_5_P60ref_s+1.json")),
    dict(id="T1-14", title="frozen DP references agree across precisions (P60 vs P100 at 3_10_1 and 5_6_1)", rule="M(p^min prec)",
         kind="check", checks=[
             {"func": K + "dp_frozen_pair", "params": {"lo": ["3101_p60", "30a1_3_10_1_P60ref_s%s.json"], "hi": ["3101_p100", "30a1_3_10_1_P100ref_s%s.json"], "curve": "30a1", "p": 3, "discs": ["53", "77"]}},
             {"func": K + "dp_frozen_pair", "params": {"lo": ["561_p60", "30a1_5_6_1_P60ref_s%s.json"], "hi": ["561_p100", "30a1_5_6_1_P100ref_s%s.json"], "curve": "30a1", "p": 5, "discs": ["53", "77", "93"]}}],
         timeout_s=600, cell="A",
         reference=dpref("3101_p60", "30a1_3_10_1_P60ref_s+1.json") + dpref("3101_p100", "30a1_3_10_1_P100ref_s+1.json")
         + dpref("561_p60", "30a1_5_6_1_P60ref_s+1.json") + dpref("561_p100", "30a1_5_6_1_P100ref_s+1.json")),
    dict(id="T1-15", title="doctest D1: darmon_point(7, 35a1, 41, 20, cohomological=False) = -70*alpha + 449", rule="R",
         kind="check", func=K + "darmon_point_35a1", params={}, timeout_s=1200, reference=[], cell="A"),
    dict(id="T1-16", title="doctest V1: DV value p=5, D=13, level 1,3, prec 60, algdep (full polynomial frozen)", rule="R (up to sign)",
         kind="check", func=K + "dv_algdep_point", params={}, timeout_s=1800, cell="B", reference=refs("refs/T1-16_dv_algdep.json")),
    dict(id="T1-17", title="fused regress: 30a1 5_6_1 D53 P160 and 210e1 7_6_5 D24 P160 (emb 0, s=+1)", rule="M(p^N), cycle class",
         kind="check", checks=[
             {"func": K + "dp_recompute", "params": {"reference": "regress_main", "curve": "30a1", "group": [5, 6, 1], "discs": [53], "signs": [1], "prec": 160, "embeddings": [0], "ref_files": "regress_30a1_5_6_1_D53_e0_s%s_P160.json"}},
             {"func": K + "dp_recompute", "params": {"reference": "regress_main", "curve": "210e1", "group": [7, 6, 5], "discs": [24], "signs": [1], "prec": 160, "embeddings": [0], "ref_files": "regress_210e1_7_6_5_D24_e0_s%s_P160.json"}}],
         timeout_s=7200, cell="A", reference=dpref("regress_main", "regress_30a1_5_6_1_D53_e0_s+1_P160.json") + dpref("regress_main", "regress_210e1_7_6_5_D24_e0_s+1_P160.json")),
    dict(id="T1-18", title="doctest D2: darmon_point(13, 78a1, 5, 20) = +-P0 + torsion", rule="T", kind="check",
         func=K + "darmon_point_78a1", params={}, timeout_s=3600, cell="A/I", reference=[]),
    dict(id="SYN-E-01", title="cell E (periods) at 5_6_1: Per_E^s(c) = q_E^(-phi_E^s(c)) to 60 digits, 30a1, P60", rule="R (up to root of unity)",
         kind="check", func=K + "periods_cell_E_check", params={"prec": 60}, timeout_s=1800, cell="E",
         reference=refs("refs/cell_E_5_6_1_30a1.json"),
         source="investigations/l_analytic_part/results/route3/step1_5_6_1_P60.json (Greenberg-Stevens, idea (l) Route 3 step 1)"),
]
EXPECTED = "refs/dp/expected_classes.json"
for it in T1:
    if it["id"] in ("T1-11", "T1-12", "T1-13", "T1-14", "T1-17"):
        it["reference"] = it["reference"] + refs(EXPECTED)
for it in T1:
    it.update(tier="T1", provenance=BASE, magma_free=True)
    it.setdefault("eps_cy", EPS_NA)

T2 = [
    dict(id="T2-01", title="5_6_1 (53,12) P700: Jn stored values and recognition 1_n_700", rule="M(p^N), R", kind="unittest",
         lc_tests=["tests.test_parity_n.StoredJnTests"], forbid_skips=True, timeout_s=3600, cost="runs now (~1 min)",
         reference=[]),
    dict(id="T2-02", title="5_6_1 (53,12) P700: J0 (in_field_T) and certificates 1_q_700, 1_m_700", rule="R, U", kind="listed",
         cost="~5 min (read-only checks on datasets/in_field_T and certificates; needs a small loader, not written)"),
    dict(id="T2-03", title="5_6_1 Hecke cell (77,53): equivariant Hecke-translated J", rule="M(p^N); inversion allowed (rule 5)",
         kind="listed", cost="read: minutes; recompute: hours and Magma (HeckeComputation); needs WP 0b"),
    dict(id="T2-04", title="7_6_5 P500 full point set: counts and recognized values", rule="E counts, R", kind="check",
         func=K + "check_export_counts", params={"levels": ["7_6_5"]}, timeout_s=3600, cost="~10 s (same as T1-01; recognized values: listed)",
         reference=refs("refs/check_export_7_6_5.json")),
    dict(id="T2-05", title="3_10_1 P700 DP points, 3 arms, s = +-1", rule="M(p^N), S", kind="listed",
         cost="~2-3 h on 8 cores (dp_points at P700; stored P700 files 1-2 digits short, rule 6)"),
    dict(id="T2-06", title="3_10_1 (53,77) 30a1: J with s = +1/-1 at P100", rule="S", kind="listed",
         cost="= T1-11 (already a T1 item)"),
    dict(id="T2-07", title="5_6_7 (77,93) P700 vs P500 chain (pilot), lift-free pair", rule="U (rule 3)", kind="unittest",
         lc_tests=["tests.test_lift_free.TestStoredSpotChecks"], forbid_skips=True, timeout_s=3600, cost="runs now (~10 s)",
         reference=[]),
    dict(id="T2-08", title="5_14_3 (13,12) P200 vs P500 lift-free pair", rule="U (rule 3)", kind="listed",
         cost="covered by T2-07 / T1-09 (same TestStoredSpotChecks, 4 pairs)"),
    dict(id="T2-09", title="Route-1 pilot: T_l - a_l(30a1) kills kappa at P700 (3_10_1)", rule="M(p^N)", kind="listed",
         cost="~5 min read of investigations/l_analytic_part/results/route1_m1_3_10_1 (loader not written)"),
    dict(id="T2-10", title="Atkin-Lehner killer pilots (5_6_7 T, 7_6_5 1+W2): recognized values are units", rule="U", kind="listed",
         cost="source path not found in G1 (unverified); needs the author"),
]
T2 += [dict(id=f"T2-{c}", title=f"scenario cell {c}: no reference exists", rule="-", kind="listed",
            cost="missing; Stage 6 is test-first (director decision 2026-12-22): the reference is written there, not frozen from the baseline")
       for c in ("D", "G", "H")]
for it in T2:
    it.update(tier="T2", provenance=BASE, magma_free=True, eps_cy=None)

for name, items in (("t0", T0), ("t1", T1), ("t2", T2)):
    (HERE / f"corpus_{name}.json").write_text(json.dumps(items, indent=1) + "\n")
print(len(T0), len(T1), len(T2))
