# darmonpoints.sgroups (L2, WP 2c)

S-arithmetic groups: the Bruhat-Tits tree, the object `BigArithGroup` that glues `Gn` (level `N`) and `Gpn` (level `pN`)
through a `p`-adic splitting, and the amalgam `Gn *_{Gpn} Gn~`. Old modules stay unchanged (oracle: `sarithgroup.py`);
nothing old calls this package yet (Stage 5 `compat/`). New modules import only Sage, cypari2 and the new packages
(`core`, `groups`, `sgroups`); `groups` never imports `sgroups`. No Magma. Exception: `sgroups.store` imports
`groups.store` (its `Store` extends it), which imports the old `util`.

**Part i.** The group built from stored parts. **Part ii.** The from-scratch constructor
`BigArithGroup.from_orders` (and the keyword-compatible factory `make_big_arith_group`), the search for `wp` and for the BT
representatives (the old algorithms and draws: the same `set_random_seed` gives the same lists), the Hecke representatives
(`groups/hecke_reps.py`: `get_hecke_reps` / `get_hecke_data` / `get_hecke_ti` of every arithmetic group), the Hecke helpers of
`sgroups.hecke`, and the stored Hecke representatives (`install_stored_hecke_reps`).

**Part iii (this state).** `sgroups.store` (checks in the private `_validate`): `load` / `Store.load_sarith` always return the
new object; nothing is switched for old callers (`groups.store.load_group`, `Store.load` still return the old classes).
`validate_sarithgroup` (also run by `from_parts`) raises `StoredGroupMismatch` with a message that starts with the field;
`check_stored_splitting` checks the stored splitting in exact arithmetic (relations to the recorded precision, order and
Iwahori conditions, agreement with `checks`, and, with a reference, `congruence`, the only check that sees a changed
embedding: it is run by `verify(G, reference_path=...)`, not by `load`). The agreement check is vacuous on files whose two
copies are byte identical (all stored ones), and no digits of a stored splitting are pinned in the tests. `save` writes the
same payload as was read; groups built from scratch can be saved only on top of Fuchsian files that exist (or with loaded
Fuchsian groups), otherwise `NotImplementedError`. For `D = 1`, `local_splitting` returns the exact matrices of the old
matrix groups (also above the shared precision, where the old code crashes).

**Part ii in one paragraph.** `from_orders(p, D, N)`: `D = 1` gives `MatrixGroup(N)`, `MatrixGroup(pN)`; `D > 1` gives the
Fuchsian groups of an Eichler order of level `N` and of its intersection with an Eichler order of level `p`
(`GnBasis` / `GpnBasis`: given bases, checked). The first splitting is `qalg.splitting.local_splitting` for the order of `Gpn`;
every higher precision is its **strict** Hensel lift (a stored level keeps the non-strict one: `7_6_5`, see part i).
`wp`: `qalg.search.normalizer_element_of_norm` (in a forked child: an interrupt never reaches the process), then
`search_elements_of_norm`, then the random enumeration `Gn.wp_candidates`. Number fields: `NotImplementedError` (not covered).
`p = 2` with `D > 1`: `NotImplementedError` (no splitting); `D = 1` works at `p = 2`.

**Hecke (part ii; `l | N` changed in part iii).** `T_l` for `l` prime to `D N`. For `l | N`, `l` prime to `D`, the old
behaviour (author decision 12): `l` representatives, those of `U_l` (same as the old ones; same characteristic polynomial as
`hecke.orbit_reps_U`). For ramified `l | D` the old loop does not end: `ValueError` at once, pointing to the `U_l` / `W_l`
representatives (`hecke.atkin_lehner_rep`). `ValueError` also when `l | N` and the first element of norm `l` normalises the
order (one coset only: the old loop did not end; over number fields too). On `M_2(QQ)`, `atkin_lehner_rep` raises `ValueError`
(`MatrixGroup.element_of_norm` gives `diag(l, 1)` only).
`get_hecke_reps` is a callable object with `set_cache` / `clear_cache` (`lc hecke_killers.install_hecke_reps` works verbatim).
`hecke.abelianization_hecke_matrix` (superseded by `coh.hecke`) is the matrix of `T_l` on the free part of `G^ab`.
`l = -oo` gives `(wp,)` through the hook `G._wp_hook` that `_attach_to_groups` sets. Old defect, ported: the embedding test of
`get_hecke_ti` for `l = None` never rejects (both branches of the `if` accept the candidate).

| module | successor of | contract |
|---|---|---|
| `bt_tree` | `sarithgroup.BTEdge`; the part of Sage's `BruhatTitsTree` that `BigArithGroup` uses | `Edge(reverse, gamma)` (iterates `reverse, gamma`; immutable, hashable, equal by value: the old class compared by identity); `BruhatTitsTree(p)`: `edge`, `vertex`, `opposite`, `origin`, `target`, `edges_leaving_origin`, `leaving_edges`, `entering_edges`, attributes `p` and `_p`. Pure Python on integers, p = 2 accepted. Normal forms are Sage's: the matrices are equal to Sage's `BruhatTitsTree` (the tests compare, p = 2, 3, 5, 7, 11, integer and p-adic input at precision 10..40). A singular matrix raises `NotImplementedError("matrix must be invertible")` (a zero matrix gave another error in Sage) |
| `bigarith` | `sarithgroup.BigArithGroup_class` over QQ (the members listed in INTERFACE_FREEZE section 2 and the Stage 3 members: `.BT`, `get_gis`, `get_gitildes`, `do_tilde`, `local_splitting`) | `BigArithGroup.from_parts(record, Gn, Gpn, validate=True)`; plain Python, per-object dictionary caches. `embed` / `get_embedding` / `embedding_precision` keep the old semantics (one precision shared by `Gn` and `Gpn`, raised only by `get_embedding`; below the current precision the cached splitting is used and the scalars are converted at the requested one). `_attach_to_groups` assigns `embed`, `get_embedding`, `embedding_precision`, `get_Up_reps` to `Gn` and `Gpn` (documented wart of the interface). `set_wp` keeps the old three tests and codes. `check_orders` (reduced discriminants `DN`, `DNp`, Z-index of the orders `p`, the splitting sends `Gn`, `Gpn` to the Eichler orders of level `p^v`, `p^(v+1)`). p = 2: `NotImplementedError` |
| `store` | the S-arithmetic functions of `groups/store.py` (`export_sarithgroup`, `import_sarithgroup`, `validate_sarithgroup`, `sarithgroup_invariants`, `verify_stored_group`, `save_group`), lc `load_arith_group` / `save_arith_group` | `load`, `save`, `export`, `verify`, `validate_sarithgroup`, `sarithgroup_invariants`, `check_stored_splitting`, `congruence`, `Store.load_sarith` / `save_sarith` |
| `amalgam` | `get_amalgam_reps`, `reduce_in_amalgam`, `coset_reps`, `get_coset_ti`, `_reduce_fast`, `_reduce_in_amalgam` | the old local reduction at precision 10, recursive as old (`RecursionError` becomes `RuntimeError` on the fast path only) |
| `hecke` | `get_Up_reps`; lc `hecke_killers` pure helpers; `get_Up_reps_local` | `up_reps(G)`, `up_reps_local`, `same_coset`, `check_coset_reps`, `normalises`, `norm_elements`, `atkin_lehner_rep`, `orbit_reps_U`, `elements_of_norm_p`, `install_stored_hecke_reps`, `validate_hecke_reps`, `hecke_lift_matrix`, `abelianization_hecke_matrix`; re-exports `hecke_reps`, `hecke_data`, `hecke_ti` of `groups.hecke_reps` |

**Old defects found (ported, not fixed; tests pin them; details in `PLAN/stage2/2c/REPORT.md`).** (a) `_reduce_fast` unpacks
a 3-tuple from `next(..., (False, None))`: it raises `ValueError` whenever no twisted representative improves the second step
(seen on long words of the S-arithmetic group; the word path works) or runs away until `RecursionError`; (b)
`reduce_in_amalgam(check=True)` without `return_word` reads the word before it is assigned (`UnboundLocalError`); (c) `set_wp`
does not look at the reduced norm: `wp = p` (norm `p^2`) is accepted; (d) `embed` at a precision above the shared one
recomputes the Hensel lift at every call and never raises the shared precision; (e) the stored `7_6_5` splitting is a
Hensel lift only modulo `7^199`.
