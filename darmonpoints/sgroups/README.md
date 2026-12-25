# darmonpoints.sgroups (L2, WP 2c)

S-arithmetic groups: the Bruhat-Tits tree, the object `BigArithGroup` that glues `Gn` (level `N`) and `Gpn` (level `pN`)
through a `p`-adic splitting, and the amalgam `Gn *_{Gpn} Gn~`. Old modules stay unchanged (oracle: `sarithgroup.py`);
nothing old calls this package yet (Stage 5 `compat/`). New modules import only Sage, cypari2 and the new packages
(`core`, `groups`, `sgroups`); `groups` never imports `sgroups`. No Magma.

**Part i (this state).** The group built from stored parts. The from-scratch constructor, the search for `wp` and the BT
representatives, the Hecke representatives and `sgroups.store` are parts ii and iii.

| module | successor of | contract |
|---|---|---|
| `bt_tree` | `sarithgroup.BTEdge`; the part of Sage's `BruhatTitsTree` that `BigArithGroup` uses | `Edge(reverse, gamma)` (iterates `reverse, gamma`; immutable, hashable, equal by value: the old class compared by identity); `BruhatTitsTree(p)`: `edge`, `vertex`, `opposite`, `origin`, `target`, `edges_leaving_origin`, `leaving_edges`, `entering_edges`, attributes `p` and `_p`. Pure Python on integers, p = 2 accepted. Normal forms are Sage's: the matrices are equal to Sage's `BruhatTitsTree` (the tests compare, p = 2, 3, 5, 7, 11, integer and p-adic input at precision 10..40). A singular matrix raises `NotImplementedError("matrix must be invertible")` (a zero matrix gave another error in Sage) |
| `bigarith` | `sarithgroup.BigArithGroup_class` over QQ (the members listed in INTERFACE_FREEZE section 2 and the Stage 3 members: `.BT`, `get_gis`, `get_gitildes`, `do_tilde`, `local_splitting`) | `BigArithGroup.from_parts(record, Gn, Gpn, validate=True)`; plain Python, per-object dictionary caches. `embed` / `get_embedding` / `embedding_precision` keep the old semantics (one precision shared by `Gn` and `Gpn`, raised only by `get_embedding`; below the current precision the cached splitting is used and the scalars are converted at the requested one). `_attach_to_groups` assigns `embed`, `get_embedding`, `embedding_precision`, `get_Up_reps` to `Gn` and `Gpn` (documented wart of the interface). `set_wp` keeps the old three tests and codes. `check_orders` (reduced discriminants `DN`, `DNp`, Z-index of the orders `p`, the splitting sends `Gn`, `Gpn` to the Eichler orders of level `p^v`, `p^(v+1)`). p = 2: `NotImplementedError` |
| `amalgam` | `get_amalgam_reps`, `reduce_in_amalgam`, `coset_reps`, `get_coset_ti`, `_reduce_fast`, `_reduce_in_amalgam` | the old local reduction at precision 10, recursive as old (`RecursionError` becomes `RuntimeError` on the fast path only) |
| `hecke` | `get_Up_reps` | `up_reps(G)` (part ii adds the Hecke representatives) |

**Old defects found (ported, not fixed; tests pin them; details in `PLAN/stage2/2c/REPORT.md`).** (a) `_reduce_fast` unpacks
a 3-tuple from `next(..., (False, None))`: it raises `ValueError` whenever no twisted representative improves the second step
(seen on long words of the S-arithmetic group; the word path works) or runs away until `RecursionError`; (b)
`reduce_in_amalgam(check=True)` without `return_word` reads the word before it is assigned (`UnboundLocalError`); (c) `set_wp`
does not look at the reduced norm: `wp = p` (norm `p^2`) is accepted; (d) `embed` at a precision above the shared one
recomputes the Hensel lift at every call and never raises the shared precision; (e) the stored `7_6_5` splitting is a
Hensel lift only modulo `7^199`.
