# darmonpoints.qalg (L2, WP 1d)

Quaternion algebras over `QQ` and number fields, their orders, local splittings, searches and embeddings: the
successor of `quatorder.py` (whole, except `fuchsian_group_data` / `word_problem`, which belong to
`groups.fuchsian`), of the order/splitting/search/embedding parts of the group classes and of `limits.py`'s
embedding functions. Old modules stay unchanged (oracle); nothing old calls this package in Stage 1.

| module | successor of | contract |
|---|---|---|
| `_pari_alg` | `afuch.pyx` alg* helpers (fdom.c), `fdom/eichler.gp` = `quatorder._GP_EICHLER` | equal outputs (tests); cypari2 calls only, no GP name defined; the nrd filter is an anonymous closure kept by its caller |
| `algebra` | `QuaternionAlgebraPari` conversions, `util.conjugate_quaternion_over_base` | equal given the same PARI generator state; `alginit` is **seeded** (it is random: the maximal order basis depends on the generator) |
| `orders` | `maximal_order_matrix`, `order_basis`, `order_matrix_from_basis`, `is_in_order`, `eichler_order_matrix`, `intersect_orders`; `_get_basis_invmat`, `_is_in_order`, `_denominator*`, `_quaternion_to_list` | `Order` = matrix (integral, or rational for orders not inside PARI's maximal order) + algebra; Eichler orders equal to the old ones for the same generator state; **seeded** (`seed` recorded on the order); `algeichlerbasis` behind a PARI >= 2.19 check |
| `arch` | `split_real_place_index`, `real_places`, `splitting_at_infinity`, `_majorant_gram`; `get_archimedean_embedding`, `_splitting_at_infinity` (PARI branch) | equal |
| `splitting` | `_initial_padic_splitting`, `_zp_span_basis`, `local_splitting`, `_stable_line_matrix`, `local_embedding_function`; `util.lift_padic_splitting`; `_matrix_algebra_padic_splitting`, matrix groups' `_compute_padic_splitting` | bit for bit (digits and precision); `PrecisionError` where the old code over-claimed (see below) |
| `search` | `short_vectors` ... `element_of_norm`, `search_elements_of_norm`, `_trace_slice`, `_solve_norm_equation`, `_totally_positive_associate`, `normalizer_element_of_norm`; `enumerate_elements` | `strategy="lattice"` gives the old elements; norm certificates; ramified route; give-ups are `SearchExhaustedError` (a `RuntimeError`) |
| `embeddings` | `element_with_minpoly`, `embeds_quadratic_field`, `_element_with_minpoly_by_principalization`; PARI branch of `compute_quadratic_embedding` / `embed_order` (rationalquaternion); `limits.find_optimal_embeddings`, `find_tau0_and_gtau`, `compute_tau0`, `order_and_unit`, `is_represented_by_unit`, `_find_initial_embedding_list`, `_explode_embedding_list`, `find_lambda`, `factorize_matrix` | equal where an element exists; local obstructions first, raised as `NoSuchElementError` with a certificate |
| `invariants` | `util.quaternion_algebra_invariants_from_ramification` (PARI route), `matrix_is_hyperbolic`, `quadratic_field_embeds_in_quaternion_algebra`, `covolume` | equal for the same generator state (seeded) |

Settings: `core.config.Settings().qalg` (`QalgSettings`): `qfminim_prec` (200), `growth` (1.5),
`max_enlargements` (40), `search_max_enlargements` (30), `initial_count`/`max_count` (2000/500000), `cvp_scale_bits`
(40), `cvp_max_count` (20000), `rnfisnorm_flag` (100), `principalization_*` (50, 12, 60), `normalizer_timeout` (60),
`seed` (1). Errors: `core.errors.NoSuchElementError` (a `ValueError`, with `.certificate`),
`SearchExhaustedError` (a `RuntimeError`), `PrecisionError`.

## Certificates (D15)
- `embeddings.embedding_obstruction(order, t, n)`: integrality; `P | D` split in `F(sqrt d)`; a ramified real place
  with `d > 0`; at `P^e || N` (Eichler level): inert needs `e <= 2m`, ramified `e <= 2m + 1` (`P^m` the local
  conductor of `Z[x]`; the vertices of the Bruhat-Tits tree fixed by `Z_P[x]` are those within `m` of a vertex,
  an edge or a line). Checked independently by `check_embedding_certificate` (no `x` in `O / l^k O` with the right
  trace and norm). Over `QQ`, indefinite, Eichler: the conditions are also sufficient.
- `search.norm_obstruction(order, N, exact)`: `N = 0`, `N` not integral, signs at ramified real places that no
  unit fixes. A norm sharing a prime with `D N` is never an obstruction (local surjectivity; WP 0f).

## Ramified primes without Magma
`search.element_of_norm(order, l)` for a prime `l | D` searches in the two-sided ideal `P = {x : l | nrd(x)}` (the
radical of the trace form modulo `l`, index `l^2`); the element found has norm `±l`, is a local uniformizer at `l`
and a unit elsewhere, hence normalizes the order.

## Old defects found (old modules unchanged)
- `alginit` (and so `QuaternionAlgebraPari`, `quaternion_algebra_invariants_from_ramification`), `eichler_order_matrix`
  and `afuchfindoneelt` depend on PARI's global random state; over number fields `eichler_order_matrix` also depends
  on which Sage ideal data were already cached (Sage computes them with the same generator).
- `util.lift_padic_splitting`: (a) at `p = 2` it can return matrices whose relations hold to one digit less than
  claimed (new: `PrecisionError`); (b) Sage's `solve_right` on the underdetermined Newton system can pick a
  correction of negative valuation although integral ones exist, so the "lift" is not congruent to its input to
  the input's precision (stored 7_6_5 splitting: correct modulo `7^200`, lifted result congruent only modulo
  `7^199`). Default kept bit for bit; `lift_splitting(..., strict=True)` raises `PrecisionError` instead.
- `util.lift_padic_splitting` with an input entry of valuation `-m`: the relations of the result over
  `Qp(p, prec)` hold only modulo `p^(prec - m)` (over-claim; new: `PrecisionError`, tested at p = 2, 3, 5, 7).
- `QuaternionAlgebraPari.local_splitting` accepts `prec < e` and returns matrices whose digits cannot certify the
  level-`p^e` condition (also possible with `prec >= e` when the order basis costs digits, e.g. denominators). New
  `local_splitting`: `PrecisionError` for `prec < e` and whenever the images of the order basis are not known
  integral and upper triangular modulo `p^e` from the returned digits (review 2026-12-23).
  An order that the certified images show not to lie in the stored maximal order at `p` (the old code returns
  its splitting unchecked) raises `core.errors.OrderMismatchError` (a `ValueError`; verify-fix round
  2026-12-23). An order inside the maximal order at `p` for which no unique stable line modulo `p^e` exists still
  raises the old `RuntimeError` of `stable_line_matrix` (same cases as the old code, tested).
- `_initial_padic_splitting` raises "not split" (`RuntimeError`) also for a split algebra known to too few
  digits. New `initial_padic_splitting`: `ValueError` only when the Hilbert symbol is `-1` and decided by the
  known digits (relative precision >= 1, >= 3 at `p = 2`), `PrecisionError` otherwise.
- `element_with_minpoly`: non-existent elements were searched for 82-473 s (crash before f68515a); `d = 0` raised
  `ValueError` in division algebras (new: `t/2`).
- `limits._explode_embedding_list` tests `gtau1` instead of `gtau2` in one branch (ported unchanged, documented).
- `ArithGroup_generic.enumerate_elements` raises `StopIteration` inside a generator (a `RuntimeError` since
  Python 3.7); `enumerate_products` returns instead, and its random words use a seeded generator.
