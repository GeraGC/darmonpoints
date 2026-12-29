# darmonpoints.coh (L3, WP 3a)

H^1, H_1, cocycles, the abelianization, divisors and 1-chains of a finitely presented group with coefficients. Successor of
`cohomology_abstract.py`, `homology_abstract.py`, `darmonvonk._word_terms`, `representations.TrivialAction/MatrixAction`, `divisors.py`, `homology.OneChains` (without Hecke operators) and
`find_bounding_cycle`.
Old modules are unchanged (oracle). Imports: Sage, `core.errors`, `padic.points`, `groups.element/words/relations`.

A group `G` needs: `gens()`, `gen(i)`, `get_relation_words()`, `G(x)`, `G.one()`, elements with `word_rep`,
`quaternion_rep`, `*`, `**`.

## Coefficient module protocol (`coh.actions.CoefficientModule`; duck typing is allowed, no import of `coh` needed)

| member | meaning |
|---|---|
| `composable` (bool) | must be declared. `False`: value = sum of terms with composed prefixes; `True`: Horner |
| `exact`, `finite_free` (bool) | both true: H^1, H_1, `fox_gradient`, value-based hashes |
| `zero()`, `coerce(x)` | `coerce` raises `TypeError`/`ValueError`; no silent reduction |
| `act(g, v)` | LEFT action of the group element `g`; `*` is never used as an action |
| `is_zero(v)` | used by `check_cocycle_property` and `== 0` |
| `copy(v)` (optional) | a copy sharing no mutable data; without it `coh` deep-copies (parent and base ring kept), which needs a deep-copyable value |
| `to_work(v)`, `act_work(g, w)`, `reduce_work(w)`, `from_work(w)` | composable modules only (all four; the kernel does no `hasattr` probing). Defaults in the base class: identity, `act`, identity, identity |
| `base_ring()`, `rank()`, `to_vector(v)`, `from_vector(list)`, `basis()`, `action_matrix(g)` | finite free only; `act(g, v) = action_matrix(g) * v`; a homomorphism, checked on the relators |

`H^1` and `H_1` (`space`, `gen`, `Cocycle.vector` / `is_zero`) need a base ring `ZZ` or a field; other exact rings
(`Zmod(4)`) raise `NotImplementedError` there, while evaluation and `fox_gradient` work over them.

Values use `+`, `-`, unary `-`, `int * v`. Classes: `TrivialModule`, `MatrixModule(R, n, matrix_of)`,
`ActionModule(V, act)` (not composable, not exact).
`MatrixModule` is composable only over an exact ring; `TrivialModule` always (no matrix is applied). A composable Horner step is `val + act_work(g, ans)`, then
`reduce_work`; `left_act_by` is applied by `act_work` with no further reduction, then `from_work` once.

## Value of a cocycle

`Phi(w) = sum_k s_k h_k . c(g_{i_k})` with `(i_k, h_k, s_k) = word_terms(G, w)`. Declare `composable = False` for any
inexact module whose iterated action loses precision (divisors: up to several digits, see `test_evaluation_order`).

## Precision guarantee

Exact modules: all results exact. Inexact modules: `coh` performs only the module's `act` (`act_work`, the module's own
`reduce_work`), `+` and `-` (through `actions.add_values`: a value with `raw_add` is added without capping); it never
calls `add_bigoh`, `lift`, `lift_to_precision` or reduces. The precision of a result is that of the old code on the same
input.

## State, equality, pickling

* `CohomologyGroup` and `HomologyGroup` SNAPSHOT generators and relators at construction.
* Caches are per object (`space`, `gen`; `MatrixModule` matrices keyed by element); `clear_cache()` empties them;
  pickling drops them.
* `ab_to_G` accepts a class from any object with the same presentation and module, and raises `TypeError` for a
  different one.
* Known old behaviour, ported: stored and D = 1 presentations have a generator equal to +-1 whose only relator is
  `[k,k]`, so `G^ab` has an extra `Z/2` (free rank and `dim H^1(ZZ)` unaffected).
* Known old behaviour, ported: `is_zero` of zero `OCVn` and meromorphic values is `False` (those classes define only the
  Python 2 `__nonzero__`), so `== 0` and `check_cocycle_property` with the default test answer `False` on them.
* Groups and homology objects compare by identity. `Cocycle` / `HomologyClass` compare value lists (`== 0`: all zero);
  hash from the values only (inexact: from their number).
* `Cocycle["key"]` is a per-object attribute dictionary: ignored by arithmetic, `==`, hash; kept by pickle.
* `space()` and `gen(i)` are built with the old sequence of Sage operations (identical bases, hence signs). With torsion,
  `gen(i)` for `i < dimension()` returns torsion generators (ported as is).

## Divisors (`coh.divisors`)

A point is (residue, absolute precision). **Cap only at the edges** (author decision 2026-12-29):

* inside computations (construction, `act`, `apply_map`, `restrict`, `raw_add`, cocycle evaluation, chains,
  `zero_degree_equivalent`, `pair_with`) every point keeps its own precision and points are merged only when residue and
  precision agree, as the old keys on extensions of `Q_p` did (the old `Q_p` keys also merged different precisions and
  some different points; not reproduced);
* a divisor reports ONE `working_precision()`, the minimum over its inexact points, also over points that cancelled;
* `==`, `is_zero`, `intersects` and the user's `+`, `-` cap the more precise side to that precision first
  (`capped()`). So `==` is not transitive across precisions and the hash uses only the degree and the exact points.
  `is_empty()` is the raw test (the old `is_zero`). Code that sums divisors inside a computation must use `raw_add` (or
  `actions.add_values`), not `+`.

A map changes precisions, so the discs of cancelled points are kept beside the divisor (invisible to iteration and the
degree); `act`, `apply_map` map them too and their images bound the working precision of the result; `restrict` never
raises it. `act` raises `core.errors.PrecisionError` when the denominator is an inexact zero (it is not known whether the
point, or a point of a cancelled disc, goes to infinity; the old class chose infinity, a value that may be wrong). A
denominator that is an exact zero still gives infinity.

As in the old code, two points with the same residue and precision cancel exactly, and an evaluation does not see them,
although the true points may differ beyond that precision: `working_precision()` records it.

## Chains (`coh.chains`)

`OneChains(G, V, emb=None)`; `V` a `Divisors` (action `v.act(g.matrix())`, at the group's embedding precision as old
`g * v`; with `emb`: `v.act(emb(g.quaternion_rep, prec))`, `prec` the field's cap) or a coefficient module
(`V.act`). `zero_degree_equivalent` needs `V.an_element` (divisors) and raises `core.errors.InconsistentElementError`
when the result is not of degree zero (old: printed warning). `factor_into_generators` raises `AssertionError` on
negative syllables as the old method. A chain keeps a zero value given for a new element (old), is unhashable, and
its sums are raw. `a == b` means that `a - b` has no value left, except values present on both sides that are equal at
their common precision (same group and module objects, else `TypeError`). Pickles hold `(g, D)` pairs.
