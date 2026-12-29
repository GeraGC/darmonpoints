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
`reduce_work`), `+` and `-`; it never calls `add_bigoh`, `lift`, `lift_to_precision` or reduces. The precision of a
result is that of the old code on the same input.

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

A point is (residue, absolute precision), a deliberate choice of value identity; a `Divisor` has ONE working precision
(the minimum over its inexact points, also over points that cancelled), to which every inexact point is capped on
construction; two divisors are capped to the smaller precision before `+`, `-`, `==`, `intersects`. Exact points
(exact zero, infinity, rationals) have their own keys. `==` is therefore not transitive across precisions and the hash
uses only the degree and the exact points. `3+O(5^5)` and `3+O(5^20)` are one point `3+O(5^5)` (the old `Q_p` keys
merged them too; old `Q_{p^2}` keys kept them apart). `pair_with` does not cap first (each difference has the smaller
precision anyway; merging first would claim more digits).

A map changes precisions, so the discs of cancelled points are kept beside the divisor (invisible to `==`, iteration and
the degree); `act`, `apply_map` map them too and their images bound the working precision of the result; `restrict`
never raises it. `act` raises `core.errors.PrecisionError` when the denominator is an inexact zero (it is not known
whether the point, or a point of a cancelled disc, goes to infinity; the old class chose infinity). A denominator that
is an exact zero still gives infinity.

**Known consequences of the rule (WP 3a report; open decision for the author).**

* Capping compounds along the syllable decomposition of long words: in `zero_degree_equivalent` the working precision
  can fall far below the smallest precision of any old value (old 13-15 digits, new 0-4 on random words of length
  30-40 at precision 20); when an intermediate precision is too low for the next action, `PrecisionError` is raised
  (one stored 3_14_5 case). A result that is returned is correct modulo its `working_precision()`, which may be small:
  check it.
* On Darmon-Vonk computations of the stored levels the final value `J0` loses one digit in a few cases (and `J+` with
  it in most of them).
* Points that agree at the common precision are identified: an evaluation of a divisor in which they cancel claims the
  full precision.

## Chains (`coh.chains`)

`OneChains(G, V, emb=None)`; `V` a `Divisors` (action `v.act(emb(g.quaternion_rep, prec))`) or a coefficient module
(`V.act`). `zero_degree_equivalent` needs `V.an_element` (divisors) and raises `core.errors.InconsistentElementError`
when the result is not of degree zero (old: printed warning). `factor_into_generators` raises `AssertionError` on
negative syllables as the old method. A chain keeps a zero value given for a new element (old), is unhashable, and `==`
is `(a - b).is_zero()` for the same group and module objects (else `TypeError`). Pickles hold `(g, D)` pairs.
