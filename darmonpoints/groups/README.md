# darmonpoints.groups (L2)

Arithmetic groups: elements, words, relations, planar hyperbolic geometry, the base class `ArithGroup` and the Fuchsian groups of quaternion algebras. Old modules stay unchanged (oracle);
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

## `kleinian/` (WP 2b)

Successor of `kleinian.py` (Page's `NormalizedBasis` / `Presentation` in Python) and of the PARI branch of
`ArithGroup_nf_kleinian`. Pure Python on `gmpy2.mpfr` (quaternion arithmetic stays 4-tuples of `mpfr`; Cython or Rust
for the hot loops is open decision 2, not done), Sage for the algebra, PARI (`qfminim`, `lfun`) through cypari2, GAP only
through `groups.relations.simplify_presentation(method="gap")`. No old module is imported. **No Magma**; no comparison
with Page's Magma code was made. `groups/__init__.py` does not import the package.

| module | successor of | contract |
|---|---|---|
| `kleinian.geometry.context` | `kleinian._Ctx` | `Context(pr)`: digits, bits `int(3.3219..pr) + 10`, epsilons; **never touches the global gmpy2 precision**. Every public function taking a context (or an object holding one: `Embedding`, `isometric_sphere`) runs in a local gmpy2 context of `ctx.bits` bits and restores the ambient precision, also after an exception. Functions with neither (`quat.*`, `volume_ball`, `radius_ball`, private helpers) use the caller's. Results do not depend on the ambient precision. |
| `geometry.quat` | `kleinian.qadd` ... `zero_to_p` (17 functions) | bit for bit; `action` and `zero_to_p` are **left** actions (`action(mmul(m, n), w) = action(m, action(n, w))` up to rounding and the clamp of points leaving the ball) |
| `geometry.spheres` | `Sphere`, `Circle`, `plane_basis` ... `same_circle` | bit for bit; `spheres_intersection` reads the Sage quaternions `g` of the two spheres (parabolic pairs) |
| `geometry.intervals` | `merge_intervals` ... `point_in_interval` | bit for bit |
| `geometry.exterior` | `is_in_exterior_domain` ... `exterior_domain` | bit for bit; `(F, FE, IE)` lists modified in place |
| `geometry.volumes` | `compute_zetas` ... `radius_ball` | bit for bit; independent checks: Lobachevsky function against mpmath `clsin`, Humbert's volume of `PSL2(O_K)` |
| `geometry.upper` | `util.JtoP`, `util.act_H3` (as `jtop`, `act_h3`) | identical; the `assert` of `act_H3` is an explicit `AssertionError` (unreachable: a sum of squares) |
| `kleinian.order` | `KleinianOrderData`, `_Embedding`, `cmatrix_to_ball`, `isometric_sphere`, `reduce_point`, `reduce_element`, `ArithGroup_nf_kleinian._kleinian_order_data` (as `order_data`) | identical. MAP names these in `group`; they live in `order` (so that `basis` does not import `group`) and `group` re-exports them. `order_data(B, basis, contains, level, QA, O_mat, center)` is the old method as a function (PARI maximal order when `QA` is given, the `F.gen()^e * o` basis of `M_2(O_F)` when not) |
| `kleinian.basis` | `_definite_gram` ... `presentation` | identical faces, edges, volumes, generators, relators for the same seed (`seed=None`: Sage's `getrandbits`, imported at call time as before). `max_time` raises `core.errors.Timeout` (old `KleinianTimeout`); `log=` replaces Sage's global `verbose` |
| `kleinian.group.KleinianGroup` | `ArithGroup_nf_kleinian` (+ Kleinian side of `ArithGroup_nf_generic`) | plain class satisfying the parent protocol; elements are `GroupElement`; word problem = the old `get_word_rep` loop (first improving face), **not** `reduce_element`; default simplification `method="gap"` (`simplify_method="tietze"` available); `timeout=` works (the old constructor swallowed it) and raises `Timeout` with the old group message. The members that are not Kleinian-specific are in one block marked `BASE-CLASS BLOCK` (moving them to `groups.base` is a deletion) |

Old defects found (ported, not fixed; tests pin them): see `PLAN/stage2/2b/REPORT.md`.

## WP 2a2 part i: `base`, `fuchsian` (layout A)

| module | successor of | contract |
|---|---|---|
| `base` | `arithgroup_generic.ArithGroup_generic` (the members listed in the module docstring) | `ArithGroup`: plain Python class, `element_class = GroupElement`. Owns **one `RelationLattice` per group object** (`relation_lattice()`, built on the first use, `_lattice_builds` counts builds) and the memo **`failed_actions`** that `GroupElement.act` reads from its parent. Relation words are stored as a tuple of tuples; `get_relation_words()` returns a fresh list of lists; assigning `_relation_words` drops the lattice. `relation_matrix()` (alias `get_relation_matrix()`), `check_word`, `calculate_weight_zero_word`, `decompose_into_commutators`, `is_trivial_in_abelianization(g)` use the cached lattice. `__call__` = the old `_element_constructor_` (`G(0)` and `G(free module element)` raise `NotImplementedError`). `enumerate_elements(random=, max_length=)` keeps the old Sage-RNG stream. Order data (`_is_in_order`, `_denominator`, `_denominator_valuation`, `_quaternion_to_list`, `_get_basis_invmat` from the inverse matrix of the stored basis, as the old code: equal to `Order.contains` / `Order.denominator` of `_order`, which the tests compare; `_get_O_basis`; `order_discriminant`) |
| `fuchsian` | `arithgroup.ArithGroup_fuchsian_generic`, `ArithGroup_rationalquaternion` (layout A), `afuch.pyx` (the `afuch*` functions), `mixed_extension.get_word_rep_fast` | `FuchsianGroup.from_data(data, validate=True)` builds a stored group (schema 1 and 2) without Magma; `get_word_rep` is the angular word problem (compiled `_worda.pyx`: `az0`, `twopi` are C `float`, as old), `find_fundom_rep` (= `reduce_to_fundom`), `mat_list`, the domain tests (`domain.FundamentalDomain`), `_splitting_at_infinity(prec)` = the stored matrices for every `prec <= 1000` and `PrecisionError` above. Layout B (PARI-built groups): part ii below |
| `fuchsian._afuch` | `afuch.pyx` lines 60-248 | the 22 `afuch*` functions, same C source (`darmonpoints/fdom/fdom.c`, no file-scope variable) |

Parent protocol additions (all provided by `ArithGroup`): `relation_lattice()`, `failed_actions`, `relation_matrix()`,
`quaternion_algebra()`, `one()`, `__call__`. **Layouts.** Layout A (stored): `gquats`, `findex`, `fdargs`, `translate`,
`translate_inv`, `minus_one_long`, `ngquats`, stored domain, splitting at 1000 bits. Layout B (built by afuch): see part ii below.
Correspondence with the "to move to groups.base" blocks of 2a3 / 2b: `base_ring`, `quaternion_algebra`, `one`,
`__call__`, `relation_matrix`, `check_word`, `enumerate_elements`, `_is_in_order`, `_quaternion_to_list`,
`get_relation_words`, `gens`, `gen` exist in `ArithGroup` under the same names, with the behaviour of the old class.

**Old defects found (part i; tests in `tests/groups/test_wordproblem_a.py`, `test_fuchsian_a.py`).** (a) the VERY RARE
loop of `get_word_rep_fast` does not advance at `ii + ji == 0` and never returns (it is reached on stored groups: long
products); the new loop advances; (b) VERY RARE applies the twisted matrix to a stale `z0` (ported); (c) the word problem
ignores its `P` argument (ported); (d) no check that `delta` is in the order and has norm one (new: `NotInOrderError`);
(e) `find_fundom_rep(return_alternative=True)` of a point already in the domain raises `IndexError` (ported);
(f) the interior point of every stored domain is the 53-bit `0.9 i` (no centre is stored; ported);
(g) the angular word problem needs working precision: for entries beyond about `2^400` the 800-bit `x, y` lose the
angle and the algorithm does not terminate (old and new).

## WP 2a2 part ii: layout B, `NFArithGroup`, `NFQuaternionGroup`, the arithmetic of `ArithGroup`

| module / member | successor of | contract |
|---|---|---|
| `FuchsianGroup.from_order(order, level=None, grouptype="PSL2", compute_presentation=True, bitprec=128, word_prec=800, seed=None)` | `ArithGroup_rationalquaternion(D, N, magma=None)` and `_init_geometric_data_pari` | **layout B**: from a `qalg.orders.Order` (the algebra and the order are the arguments; `level` default `order.level`). Rickards' algorithm (`_afuch.group_data`) gives `Ugens` (+ the generator `-1`, `minus_one_long`), `_relation_words` (`-1` appended where the product is `-1`, unless the type is projective), `gquats`/`embgquats` (side pairings, 1000 bits), the vertices (`_fundamental_domain`, 1000 bits) and the centre `_fundom_center`; no `findex`/`fdargs`/`translate`. `get_word_rep` = `afuchword` (+ the word of `-1` if the product differs from `delta`, then `reduce_word_tietze`); `RuntimeError` if `delta` is not in the order; no norm check (an element of another norm gives what `afuchword` gives, possibly never returns). `find_fundom_rep` = the greedy descent to the centre (`max_iters` and `v0` ignored, the bound is 1000, as old); `mat_list`, the domain tests and `get_embgquats_twisted` are shared with layout A. `compute_presentation=False` gives the arithmetic only (`_init_geometric_data(bitprec, seed)` computes the rest). Afuch makes random choices (the signs of the generators): they use PARI's global generator unless `seed=` is given |
| `FuchsianGroup._splitting_at_infinity(prec)` (layout B) | `ArithGroup_fuchsian_generic._splitting_at_infinity` | **stateful, as old**: computed by `qalg.arch` when `prec > _prec_inf` (then `_prec_inf`, the four matrices, `F_into_RR`, `rimg` are replaced), returned as it is otherwise; the answer is cached per `prec`, so a precision asked once keeps the matrices it first received. Layout A: the stored matrices for `prec <= 1000`, `PrecisionError` above |
| `FuchsianGroup.fix_sign`, `unit_negative_at_split_place` | `_fix_sign`, `_unit_negative_at_split_place` | the sign of the reduced norm at the split place (the sign of `N` over `QQ`; positive over a larger totally real field); the PARI search (`qalg.search.search_elements_of_norm`); cached per group |
| `ArithGroup.element_of_norm`, `non_positive_unit`, `wp_candidates`, `compute_quadratic_embedding`, `embed_order` | `ArithGroup_rationalquaternion.*`, `ArithGroup_generic.generate_wp_candidates` | `element_of_norm(N, use_magma=True, return_all=False, radius=-1, max_elements=-1, force_sign=None)`: `use_magma=True` is the PARI search (also for stored groups, which the old code sent to Magma), `use_magma=False` the enumeration over the group's `Z`-basis (`SearchExhaustedError`, a `RuntimeError`, when nothing is found within `radius`). Caches keyed on **all** arguments (the old key was `(N, return_all, max_elements)`). `embed_order` binds the result of `qalg.embeddings.embed_order` to a group element and writes the old commentary lines to `outfile` (the `gamma_psi` line prints the group element). **p = 2:** `embed_order` raises `NotImplementedError` (the `p`-adic square roots in extensions of `QQ_2` are not implemented, PLAN D2) |
| `base.NFArithGroup`, `fuchsian.NFQuaternionGroup` | `ArithGroup_nf_generic`, `ArithGroup_nf_fuchsian` | the arithmetic over a number field: `_quaternion_to_list` (four elements of `F`: the old convention), `_is_in_order` (integrality of the `Z`-coordinates), `element_of_norm` (the old `phi1`/`phi2` shortcut first, then the PARI search, then `fix_sign`), `element_of_prime_norm`, `non_positive_unit`, `compute_quadratic_embedding` (into the maximal order), `embed_order` (`F_to_Qp=`). **Interface for `KleinianGroup` (WP 2a4):** the attributes `F`, `B`, `QA`, `_order`, `_grouptype`, `level` (an ideal), `a`, `b`, `abtuple`, `_elements_of_prime_norm`, the methods above, and the hooks `fix_sign(x, N)`, `unit_negative_at_split_place()` (a Fuchsian group defines them) and `get_embedding(prec)` (assigned by `BigArithGroup`). `NFQuaternionGroup.from_order(order, level, ...)` |
| `_afuch.group_data(QA, M, bitprec)`, `_afuch.word_problem(QA, X, x)` | `QuaternionAlgebraPari.fuchsian_group_data`, `word_problem` | the base-point retry loop included |
| `_worda.word_rep_angular` | `get_word_rep_fast` | the loop calls `sig_check()` and `PyErr_CheckSignals()`: an alarm (cysignals or a Python handler), SIGINT or a timeout stops a non-terminating input (old defect 7) |

**Old defects found (part ii; tests in `tests/groups/test_fuchsian_b.py`, `test_nf.py`, `test_base_ii.py`).** (a) the cache of
`element_of_norm` / `non_positive_unit` ignores some arguments (`use_magma`, `radius`, `force_sign`): a second call returns the
first answer (new: keyed on all arguments); (b) the NF `element_of_norm` shortcut returns the generator of one prime above
`(N)`, whose norm can be a proper divisor of `N` (ported); (c) the old `compute_quadratic_embedding` never returns for an
order that does not contain the maximal order of `QQ(sqrt D)` (new: `NoSuchElementError` with a certificate); (d) `afuchword`
loops forever on some elements of the order of norm other than 1 (old and new; no check, ported); (e) the public
`find_fundom_rep` of layout B ignores `max_iters` (ported); (f) `compute_presentation=False` groups ask for the splitting at the
first precision requested, which then fixes `_prec_inf` (ported); (g) the number-field `embed_order` raises `TypeError` for some `D` (`D = -1` and `D = -r - 3` over `QQ(sqrt 5)`: `w` of
`O_K` is not of degree 1 over `F`); (h) `embed_order` over `QQ` never succeeds at a prime `p` ramified in `K` (old and new
alike; the table of every tested `(p, D, group)` is in the section "WP 2a4 part i" below). The error depends on `p`, on `D` and on the group: `AssertionError` or `TypeError` from `our_algdep` (whose ramified
branch never completes), or `NotImplementedError` from the `p`-adic extension; at `p = 2` the new function raises the named
`NotImplementedError`, the old one an `AssertionError` or `NotImplementedError` (`test_base_ii.TestEmbedOrderRamified`);
(i) `our_algdep` can return a reducible multiple of the minimal polynomial for `z` of non-zero valuation (only the
`tau_psi` comment line of `embed_order` uses it; `test_base_ii.TestAlgdepOracle`).


## WP 2a4 part i: store wiring, common base class, small fixes

**Store wiring (opt-in; defaults unchanged until 2c / Stage 5).** `store.import_arithgroup(data, magma=None, validate=True,
group_class="legacy")`: `"new"` returns `FuchsianGroup.from_store(data, validate=validate)` (`magma` accepted, ignored), any
other value is a `ValueError`; the default is still exactly the old class. `FuchsianGroup.from_store(data_or_record,
validate=True, check_invariants=False, expected_order_basis=None, word_prec=800)` reads a dict (schema 1 or 2) or a
`schema.FuchsianRecord`; it runs `schema.validate_fuchsian` iff `validate` or `expected_order_basis is not None` (a requested
order check is never dropped), and with `check_invariants` also requires `schema.fuchsian_invariants(G) == data["checks"]`
(missing `checks` is a mismatch); `from_data(validate=True)` validates the same way (no more function-level import of `store`).
`store.export_arithgroup` also accepts a layout-A `FuchsianGroup` (through `schema.fuchsian_data`); layout B,
`NFQuaternionGroup`, `MatrixGroup`, `KleinianGroup` keep the `NotImplementedError`. New entry points (the successors of the
Fuchsian half of lc's `load_arith_group`): `Store.load_fuchsian(D, M, grouptype="PSL2", check_orders=True)` and
`Store.load_parts(p, D, N, grouptype="PSL2", check_orders=True)`, which returns `(SArithRecord, Gn, Gpn)` with the two new groups
(levels `N` and `pN`) and is what 2c builds on (`store.load_fuchsian_new`, `store.load_parts_new` take the search roots).
`load_group`, `Store.load`, `verify_stored_group`, `save_group` are unchanged: the old `BigArithGroup` and lc need the old
`Gn`/`Gpn` (the new class has no `_compute_padic_splitting`, `abelianization`; since 2c part ii it has `get_hecke_reps` (a callable object with `set_cache` / `clear_cache`), `get_hecke_data`, `get_hecke_ti`, in `groups/hecke_reps.py`;
2c must supply them before the defaults can switch). Tests: `test_store_wiring.py`.

**Base classes.** `MatrixGroup(ArithGroup)`: the block "to move to groups.base" is deleted; `__call__` (an own element is
returned as it is, `G(0)` raises `AttributeError`), `_get_O_basis`, `order_discriminant`, `_is_in_order`,
`_quaternion_to_list` are overrides; `_get_basis_invmat`, `_basis_order`, `compute_quadratic_embedding` raise
`NotImplementedError` (the old class gives `AttributeError` there). `KleinianGroup(NFArithGroup)`: the base-class block is
deleted; `KleinianGroup.from_order(order, level=None, grouptype="PSL2", **kw)` builds the group of a `qalg.orders.Order` (the
arithmetic needs `QA` and `_order`; the qalg algebra cannot represent `M_2(F)`, so `from_order` is for division algebras). A
group built from an explicit `basis` has no qalg data: `non_positive_unit` and the `phi1`/`phi2` shortcut of `element_of_norm`
work, `compute_quadratic_embedding`, `embed_order`, `element_of_prime_norm` and the search of `element_of_norm` raise
`NotImplementedError` (the old code embeds into `M_2(F)` with `_matrix_embedding`: part ii ports it for Bianchi groups).
`KleinianGroup.fix_sign(x, N)` is the identity. Relation words are read through the base class: `get_relation_words()` is a
copy and `_relation_words` a tuple of tuples (an old test that compared the private attribute with a list now calls the
method). Tests: `test_matrix_base.py`, `test_kleinian_base.py`.

**`core.errors.SplittingError(TypeError)`** is raised by `qalg.splitting.lift_splitting` (and passed on by
`schema.decode_padic_splitting`) for matrices so far from a splitting that the residuals of the relations have negative
valuation (the old `util.lift_padic_splitting` let a bare `TypeError` escape): `test_splitting_error.py`.

**`kleinian.basis.short_vectors`.** A segmentation fault of PARI's `qfminim` seen in long test runs came from PARI's state
after a computation interrupted by a cysignals alarm (the test helper `with_alarm` now only interrupts in a child
process), not from the form; no form is known to crash a fresh process. Product code that uses such an alarm
(`qalg.search.normalizer_element_of_norm`, as the old `quatorder` one) still has this hazard. As a precaution the Gram
matrix (the
decimal strings PARI would receive) is tested for positive definiteness by exact `LDL^T` pivots over `QQ`; if all pivots are
positive `qfminim` runs in-process as before, otherwise in a forked child (`[]` if the child raises or is killed by a signal).
No result changes. `test_short_vectors_guard.py`.

**Old defect (h), the error classes of `embed_order` at a prime `p` ramified in `K = QQ(sqrt D)`** (groups: Gn and Gpn of the
BigArithGroups of `test_base_ii.BIGS`; precision 20; every row is pinned by `test_embed_order_table.py`, which also separates
Sage's generic `NotImplementedError` (`create_object`, "Extensions by general polynomials not yet supported") from the named
ones). Codes: AE-algdep / TE-algdep = `AssertionError` / `TypeError` inside `our_algdep` (its ramified branch never completes);
NIE-sage = Sage's generic `NotImplementedError`; NIE-sqrt2 = the named `NotImplementedError` of `our_sqrt` ("square roots for
p = 2 are ..."); NIE-order = the `NotImplementedError` of `compute_quadratic_embedding` ("Only the maximal order of ..."); AE-sqrt =
`AssertionError` in `our_sqrt` (old, `p = 2`); VE-noembed / NSE-noembed = `F(sqrt D)` does not embed in the algebra at all (old
`ValueError`, new `NoSuchElementError`: old defect (c)); these rows are not about ramification.

| p | group (p, D, N) | D | old `Gn` | new `Gn` | old `Gpn` | new `Gpn` |
|---|---|---|---|---|---|---|
| 2 | 2, 15, 1 | 2 | AE-algdep | NIE-sqrt2 | AE-algdep | NIE-sqrt2 |
| 2 | 2, 15, 1 | 3 | NIE-sage | NIE-sage | NIE-sage | NIE-sage |
| 2 | 2, 15, 1 | 6 | VE-noembed | NSE-noembed | VE-noembed | NSE-noembed |
| 2 | 2, 15, 1 | 7 | VE-noembed | NSE-noembed | VE-noembed | NSE-noembed |
| 2 | 2, 15, 1 | 8 | AE-algdep | NIE-sqrt2 | AE-algdep | NIE-sqrt2 |
| 2 | 2, 15, 1 | 10 | VE-noembed | NSE-noembed | VE-noembed | NSE-noembed |
| 2 | 2, 15, 1 | 11 | VE-noembed | NSE-noembed | VE-noembed | NSE-noembed |
| 2 | 2, 15, 1 | 12 | NIE-sage | NIE-sage | NIE-sage | NIE-sage |
| 2 | 2, 15, 1 | 14 | VE-noembed | NSE-noembed | VE-noembed | NSE-noembed |
| 2 | 2, 15, 1 | 15 | NIE-sage | NIE-sage | NIE-sage | NIE-sage |
| 2 | 2, 15, 1 | 24 | VE-noembed | NSE-noembed | VE-noembed | NSE-noembed |
| 2 | 2, 15, 1 | 60 | NIE-sage | NIE-sage | NIE-sage | NIE-sage |
| 2 | 2, 21, 1 | 2 | VE-noembed | NSE-noembed | VE-noembed | NSE-noembed |
| 2 | 2, 21, 1 | 3 | NIE-sage | NIE-sage | NIE-sage | NIE-sage |
| 2 | 2, 21, 1 | 6 | AE-sqrt | NIE-sqrt2 | AE-sqrt | NIE-sqrt2 |
| 2 | 2, 21, 1 | 7 | VE-noembed | NSE-noembed | VE-noembed | NSE-noembed |
| 2 | 2, 21, 1 | 8 | VE-noembed | NSE-noembed | VE-noembed | NSE-noembed |
| 2 | 2, 21, 1 | 10 | VE-noembed | NSE-noembed | VE-noembed | NSE-noembed |
| 2 | 2, 21, 1 | 11 | VE-noembed | NSE-noembed | VE-noembed | NSE-noembed |
| 2 | 2, 21, 1 | 12 | NIE-sage | NIE-sage | NIE-sage | NIE-sage |
| 2 | 2, 21, 1 | 14 | AE-sqrt | NIE-sqrt2 | AE-sqrt | NIE-sqrt2 |
| 2 | 2, 21, 1 | 15 | VE-noembed | NSE-noembed | VE-noembed | NSE-noembed |
| 2 | 2, 21, 1 | 24 | AE-sqrt | NIE-sqrt2 | AE-sqrt | NIE-sqrt2 |
| 2 | 2, 21, 1 | 60 | VE-noembed | NSE-noembed | VE-noembed | NSE-noembed |
| 3 | 3, 10, 1 | 3 | AE-algdep | AE-algdep | AE-algdep | AE-algdep |
| 3 | 3, 10, 1 | 6 | VE-noembed | NSE-noembed | VE-noembed | NSE-noembed |
| 3 | 3, 10, 1 | 12 | AE-algdep | AE-algdep | AE-algdep | AE-algdep |
| 3 | 3, 10, 1 | 15 | TE-algdep | TE-algdep | AE-algdep | AE-algdep |
| 3 | 3, 10, 1 | 21 | VE-noembed | NSE-noembed | VE-noembed | NSE-noembed |
| 3 | 3, 10, 1 | 24 | VE-noembed | NSE-noembed | VE-noembed | NSE-noembed |
| 3 | 3, 10, 1 | 30 | AE-algdep | AE-algdep | AE-algdep | AE-algdep |
| 3 | 3, 10, 1 | 60 | TE-algdep | TE-algdep | AE-algdep | AE-algdep |
| 5 | 5, 6, 1 | 5 | NIE-sage | NIE-sage | NIE-sage | NIE-sage |
| 5 | 5, 6, 1 | 10 | VE-noembed | NSE-noembed | VE-noembed | NSE-noembed |
| 5 | 5, 6, 1 | 15 | TE-algdep | TE-algdep | AE-algdep | AE-algdep |
| 5 | 5, 6, 1 | 20 | NIE-order | NIE-order | NIE-order | NIE-order |
| 5 | 5, 6, 1 | 30 | TE-algdep | TE-algdep | AE-algdep | AE-algdep |
| 5 | 5, 6, 1 | 35 | TE-algdep | TE-algdep | AE-algdep | AE-algdep |
| 5 | 5, 6, 1 | 60 | TE-algdep | TE-algdep | AE-algdep | AE-algdep |
| 7 | 7, 6, 5 | 7 | VE-noembed | NSE-noembed | VE-noembed | NSE-noembed |
| 7 | 7, 6, 5 | 14 | TE-algdep | TE-algdep | AE-algdep | AE-algdep |
| 7 | 7, 6, 5 | 21 | NIE-sage | NIE-sage | NIE-sage | NIE-sage |
| 7 | 7, 6, 5 | 28 | VE-noembed | NSE-noembed | VE-noembed | NSE-noembed |
| 7 | 7, 6, 5 | 35 | TE-algdep | TE-algdep | AE-algdep | AE-algdep |
| 7 | 7, 6, 5 | 56 | TE-algdep | TE-algdep | AE-algdep | AE-algdep |

## WP 2a4 part ii: `matrix_nf/` (Bianchi matrix groups and `P1NF`)

`matrix_nf/p1nf.py` is the projective line `P^1(O_F/N)` over the ring of integers of a number field (old `my_p1list_nf.py`):
`P1NF` (old `P1NFList`), `P1NFSymbol` (old `MyMSymbol`), `p1nf_list`, `lift_to_sl2_Ok`, `make_coprime`, `psi`,
`normalize_tuple`, `is_coprime_ideals`, `is_zero_ideal`. A faithful port: same list, same order of the representatives (they enter
the cusp tables), same normal forms, same errors. `matrix_nf/group.py` is `BianchiMatrixGroup(KleinianGroup)`: `Gamma_0(N)` of
`M_2(F)` as the Kleinian group of the order of `_order_basis` (the old `_get_O_basis` branch `invariants() == (1, 1)`), with
`matrix_to_quaternion`, `quaternion_to_matrix`, `matrix_basis`, `element_of_norm` (`diag(N, 1)`), `non_positive_unit`,
`wp_candidates`, `compute_quadratic_embedding` / `_matrix_embedding` (the override that `embed_order` of the base class needs),
`local_splitting`, and the cusp methods, which call the module functions of `groups.matrix` with a `P1NF`. The group built by
`BianchiMatrixGroup(F, level, seed=s)` has the same `Ugens`, relation words, order basis, fundamental domain data and word
problem as the old `ArithGroup_nf_matrix` under the same seed (`test_matrix_nf.TestBuild`).

Which old class provides which member (`ArithGroup_nf_matrix.__mro__` = `nf_matrix, nf_kleinian, nf_generic, matrix_generic,
generic`, printed from the oracle; the first class that defines a member wins):

| member(s) | old provider | new |
|---|---|---|
| `matrix_to_quaternion`, `quaternion_to_matrix`, `matrix_basis`, `element_of_norm`, `non_positive_unit`, `generate_wp_candidates` | `nf_matrix` (shadow `matrix_generic` and `nf_generic`) | `BianchiMatrixGroup` (`wp_candidates`) |
| `_init_geometric_data`, `get_word_rep`, `_kleinianmatrix`, `fundamental_domain`, `_fix_sign` | `nf_kleinian` | `KleinianGroup` |
| `_is_in_order`, `_quaternion_to_list`, `embed_order`, `element_of_prime_norm`, `_repr_` | `nf_generic` | base class |
| `compute_quadratic_embedding`, `_matrix_embedding` | `nf_generic` | `BianchiMatrixGroup` (the base class has no matrix algebra) |
| `_compute_padic_splitting`, `get_P1List`, `cusp_reduction_table`, `find_matrix_from_cusp`, `compute_cusp_stabiliser` | `matrix_generic` | `BianchiMatrixGroup` (`local_splitting`; module functions of `groups.matrix`) |
| `gens`, `gen`, `one`, `get_relation_words`, `get_relation_matrix`, `enumerate_elements`, `order_discriminant`, `_get_O_basis`, `_get_basis_invmat`, `abelianization`, `get_hecke_*` | `generic` | base class (`abelianization`, `get_hecke_*`: later WPs) |

Named deviations (everything else is compared with the old code, value, type and exception):

- the old global `_level_cache` is gone: the data of a level is cached in a dictionary the caller owns (`P1NF` keeps one);
- `P1NF.lift_to_sl2_Ok(i)` raises `NotImplementedError` (the old method called a method its symbol class does not have: it always
  raised `AttributeError`); use `lift_to_sl2_Ok(N, c, d)`;
- `P1NFSymbol` can be unpacked (`c, d = symbol`; the old `MyMSymbol` only had `tuple()`): the old `find_matrix_from_cusp` of a
  number field unpacks the result of `normalize` and therefore always raised `TypeError`, so it never worked for a Bianchi group.
  `groups.matrix.find_matrix_from_cusp` is unchanged (the 2a3 test pins its `TypeError` for the old symbols); the group method
  works through the new symbol class. The tests compare with the old code with the unpacking shimmed in the test only;
- `cusp_reduction_table` prints no progress; the old bare `assert`s of `element_of_norm`, `wp_candidates` and
  `compute_quadratic_embedding` are `MatrixGroupError` / `EmbeddingError` (both `AssertionError`), the Heegner failure of
  `_matrix_embedding` is `NoSuchElementError` (a `ValueError`, as the old one; same message); `_position` formats its error message
  for a tuple argument (the old formatting raised `TypeError` there);
- `non_positive_unit(radius=-1)` accepts and ignores `radius` (the base class has it).

Old defects found (ported, not fixed): the list of `P^1(O/N)` for the unit ideal is `[(0 : 1), (1 : 0)]` (two names of the one
point; `psi` is 1); for a level with a non-principal prime factor (class number > 1) the list has repeated symbols and the normal
form of a pair can be outside the list; the construction of the list fails with `ZeroDivisionError` for some levels with
non-principal divisors (`Q(sqrt -23)`, level 6); `lift_to_sl2_Ok` accepts Python `int` or field elements, a Sage `Integer` fails
inside the ideal arithmetic when the level's generator is not an integer; a Bianchi group over a field whose ring of integers is
not `Z[w]` is wrong (Kleinian defect 3); for a non-principal level the order basis is the one of the first reduced generator, and
`_matrix_embedding` raises `NotImplementedError("The level must be principal")`.
