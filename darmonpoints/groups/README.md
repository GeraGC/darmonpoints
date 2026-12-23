# darmonpoints.groups (L2)

Arithmetic groups: elements, words, relations, planar hyperbolic geometry. Old modules stay unchanged (oracle);
nothing old calls this package yet (Stage 5 `compat/`). `store.py` (WP 0c) is the store of groups; WP 2a1 added the
four modules below. New modules import only Sage, cypari2 and the new packages (`core`, `padic`, `fields`).
`groups/__init__.py` imports none of them (old code imports `groups.store`).

| module | successor of | contract |
|---|---|---|
| `words` | `util.enumerate_words`, `cantor_diagonal`, `translate_into_twosided_list`, `multiply_out`, `tietze_to_syllables`, `syllables_to_tietze`, `get_weight_vector`, `reduce_word_tietze`, `reduce_word`; `schottky.reduce_word` / `invert_word` (as `reduce_word_paired` / `invert_word_paired`: **not** duplicates of util's, they act on tuples where `2k`, `2k+1` are inverse letters) | identical value, type and exception class (signatures and defaults kept); stack-based free reductions. One deviation: `enumerate_words` (with `max_length`) and `cantor_diagonal` stop on exhaustion, the old generators raised `RuntimeError` |
| `element` | `arithgroup_element.ArithGroupElement` (all methods; `_act_on_` is `act`, `_richcmp_` is `__lt__`/..., `_eq_` is `__eq__`/`__ne__`, `_repr_` is `__repr__`, `_mul_` is `__mul__`, plus `__pow__`, `parent()`, `identity(parent)`; `is_trivial_in_abelianization` by lattice membership) | same representations as old after every operation (`g * h` discards words, `~g` keeps both, `g**n` as Sage's powering did, `conjugate_by` concatenates where old does); same values, hashes, exception classes; only `GroupElement` objects are built, so an OLD group can be the parent. The module set `_no_matrix_action` is gone: `act(x, failed=set())` takes the memo from its caller |
| `relations` | `get_relation_words`, `get_relation_matrix`, `check_word`, `_calculate_relation`, `calculate_weight_zero_word`, `decompose_into_commutators` of `ArithGroup_generic`; `kleinian.simplify_presentation` | identical results; `check_word` raises `WordCheckError` (an `AssertionError`); `weight_in_relation_lattice` decides triviality in the abelianization (a free group has only weight 0 trivial); `RelationLattice` holds the relation matrix and its lattice once (every function takes it in place of the parent; reusing it removes the per-call rebuild that the old cached group methods avoided); `simplify_presentation(ngens, rels, method="tietze" or "gap")`: "gap" equals the old function, "tietze" is own code whose private function also returns a log of Tietze moves, replayed by the tests |
| `hyperbolic` | `arithgroup.hyperbolic_distance`, `geodesic_circle`, `is_in_open_interval`, `perturb_point_on_arc`, `intersect_geodesic_arcs`, `sorted_ideal_endpoints`, `moebius_transform`, `angle_sign` | a port: same signatures, numerics, `eps` defaults (`10^-10`), return types (`None`, `Infinity`); planar only (3D geometry is 2b) |

## Parent protocol (what `GroupElement` and `relations` need from a group object)

| attribute | used for |
|---|---|
| `F`, `base_field()` | scalar part (`_scalar_part`), norm checks (`check=True`) |
| `B` | `B.one()`: the identity and the start of products (the algebra, or the matrix ring for matrix groups) |
| `discriminant` | only for `check=True` over `QQ` (`1` for matrix groups); not needed otherwise |
| `_grouptype` | a `"P"` in it makes the group projective (equality and hash up to base-field units, no ordering) |
| `gens()`, `gen(i)`, `Ugens` | generators (only their `quaternion_rep` is read), the list of their quaternions |
| `get_word_rep(q)` | the word problem (lazy `word_rep`) |
| `get_relation_words()` | relators (relation matrix, abelianization, weight zero words) |
| `_is_in_order(q)` | `check=True` |
| `embed(q, prec)`, `embedding_precision()` | optional: only S-arithmetic groups `Gn`, `Gpn` (assigned by `BigArithGroup`); `embed`, `matrix`, p-adic action |
| `get_archimedean_embedding(prec)` | optional: action on complex numbers |

`g * x` for a non-element `x` is not defined (`NotImplemented`): use `g.act(x)`.

## Old defects found (ported, not fixed)
See `PLAN/stage2/2a1/REPORT.md` for the list with the tests that pin them.

## WP 2a3: `matrix` and `schema` (the matrix groups and the data layer of the store)

| module | successor of | contract |
|---|---|---|
| `matrix` | `arithgroup.ArithGroup_rationalmatrix`, `arithgroup_generic.ArithGroup_matrix_generic` (cusps, `_compute_padic_splitting`) | `MatrixGroup(level, grouptype=...)`: the same generators in the same order, relation words, `minus_one_long`, word problem (Sage `FareySymbol`), `mat_list` (same random call sequence under the same seed), `wp_candidates` (the old random sequence), `embed_order` (`use_magma=True` selects the reduced-forms branch), `element_of_norm`, `non_positive_unit`. Elements are `GroupElement`; actions are left actions (`g.act(x)`). The cusp algorithms are module functions taking the `P1List` object (`find_matrix_from_cusp(cusp, P, reduction_table)`, `compute_cusp_stabiliser(cusp_matrix, P)`, `cusp_reduction_table(P, lift_to_sl2=None)`); a number-field level needs `lift_to_sl2` and a `P1NFList` (nobody's WP), `get_P1List` raises `NotImplementedError` for it. Standalone class: the block "to move to groups.base" (`base_ring`, `quaternion_algebra`, `one`, `__call__`, `relation_matrix`/`get_relation_matrix`, `check_word`, `enumerate_elements`) is what `groups.base` will provide |
| `schema` | `store.{encode_*/decode_* (p-adic part), make_header, payload, _check_kind, _ideal_generator, export_arithgroup, export_sarithgroup, validate_arithgroup, arithgroup_invariants}` | `read_record(data)` gives a frozen `FuchsianRecord` / `SArithRecord` (decoded exact objects; `to_data()` gives back the data, schema 1 and 2, keys in the order of the file); `fuchsian_data(G)`, `sarith_data(S)` export any object with the attributes below; `validate_fuchsian(G or record)`; `fuchsian_invariants(G)`. No import of `store.py`, no Magma. `validate_sarithgroup` / `sarithgroup_invariants` are WP 2c (`sgroups.store`) |
| `store` (additions) | `level_computations.arith_group_store` | `Store(roots, write_root=None, order_basis=None).{find, load, verify, save}` and `Store.first_difference`; the functions of `store.py` are unchanged |

**Attribute contract of `schema`** (the names of the old classes; WP 2a2 `from_store` and WP 2c `sgroups.store` implement it).
`fuchsian_data(G)`: `B`, `discriminant`, `level`, `_grouptype`, `_get_O_basis()`, `_stored_Omax_basis`, `order_discriminant()`,
`Ugens`, `Uside`, `F_unit_offset`, `ngquats`, `gquats` (`gquats[0]` a placeholder), `findex`, `fdargs`, `_fundamental_domain`,
`minus_one_long`, `translate` (`translate[0]` a placeholder), `_relation_words`, `_prec_inf`, `_splitting_at_infinity(prec)`
returning `(_, I, J, K)`; optional `_compute_presentation`, `_backend`, `_stored_data`. `validate_fuchsian(G)` also needs `O` and
`_is_in_order(q)`. `sarith_data(S)`: `F`, `use_shapiro()`, `large_group()`/`Gn`, `small_group()`, `p`, `discriminant`, `level`,
`wp()`, `get_BT_reps()`, and `Gpn._stored_padic_splitting` or `_prec` and `local_splitting(prec)`. `fuchsian_invariants(G)`:
`gens()`, `B`, `get_word_rep(q)`, `get_relation_matrix()`. `schema._AttributeGroup(record)` is a plain object with exactly these
attributes (the reference adapter used by the tests).

Old defects of the matrix groups ported as they are: `quaternion_to_matrix` returns a vector (it zips the *rows* of the matrix
with the four matrix units); `find_fundom_rep` and `mat_list` do not terminate on some inputs (the comparison `Re > 0.5` is done
at 53 bits for higher precision points; points of the unit circle rounded to norm < 1 are sent to norm > 1 and back);
`G(0)` raises `AttributeError` (no `zero()`); `PSL2` keeps `-1` as a non-trivial element, so the abelian invariants are those of
`Gamma_0(N)` containing `-1`. See `PLAN/stage2/2a3/REPORT.md`.
