# darmonpoints.series (L4, WP 3b): tree-local series

One series type, `SeriesElement`, with views (`kind`) and expansions in charts. Successor of `ocmodule.OCVn` (moments,
DP), and from WP 3b part ii of `meromorphic.MeromorphicFunctionsElement` (principal units, DV, thetas) and
`theta_additive.LogSeries` (logarithms). The old modules stay importable and unchanged: they are the oracle.

Status: **part i** (this file describes it): `buffers`, `charts`, `module` (moments kind, `ActionCache`, `CacheKeys`,
pickling, the coefficient-module protocol), `moments`. Part ii adds `mer` and the kinds `log`, `dlog`, `mer`; part iii
`convert` (the TH1 §4.2 dictionary) and `tree`.

## Modules

| module | contents |
|---|---|
| `buffers` | `KernelLayout(K)` (`dK`, `t0`, `t1` of `Q_p` or an unramified quadratic field), `to_point_buffer` / `from_point_buffer`, `series_to_coefficient_buffer` / `coefficient_buffer_to_series` (the stride/modulus adapter between `TruncatedSeries.to_flat` and the kernels), `moment_column` / `from_moment_column` |
| `charts` | `ChartDomain` (balls in, balls out, `oo` flag), `Chart(name, matrix, domain, edge_class)`, `standard_charts` (`e0`, `ebar`), `vertex_chart` (not implemented), `transition`, `act_matrix`, `entry_key` / `matrix_key` |
| `module` | `SeriesModule(K, p, prec, kind, chart=None, weight=None, embed=None, cache=None)`, `SeriesElement`, `ActionCache`, `CacheKeys` |
| `moments` | `MomentModule(p, depth, embed=None, cache=None, chart=None)`, `MomentVector` (= `SeriesElement`), `residue`, `matrix_residues`, `check_admissible`, `sigma0_action`, `accumulate_scaled_products`; `filtered_matrix`, `unfiltered_matrix_of`, `act_on_moments` |

## Contracts

- **Precision.** Valuations and precisions in units of the uniformizer of `K` (`= p` for every field here). A moment
  vector of depth `n + 1` has moment `m` known modulo `p^(n - m)` at most (the filtration); every element records its
  certified precision per coefficient (`precisions()`), and every public function states its guarantee in its
  docstring. Inputs known to fewer digits than a function needs raise `core.errors.PrecisionError`; an inexact zero is
  never treated as an exact zero; buffers never pad unknown digits with zeros, and a series known modulo `t^k` with
  `k < prec` (a Sage power series with `O(t^k)`, a shorter `TruncatedSeries`) raises `PrecisionError` instead of
  being padded with exact zeros (review 3bii); given coefficients of index `>= prec` that contradict the tail bound
  raise `ValueError`. Other Sage ring elements (Laurent series and polynomials, lazy series, p-adic numbers) and
  matrices raise `TypeError` in the series and moments constructors: iterating them gives coefficients without their
  positions or `t`-adic precision, and Sage's Laurent series drop leading coefficients that are zero only to their
  precision (verify of the 3bii review fixes). Sage power series over extension fields of `Q_p` drop trailing
  coefficients that are zero only to their precision when truncated (`R([1, 5, O(5^3)]).add_bigoh(3)` stores an
  exact zero at `t^2`); such a series is read as Sage stores it, so pass a list or a `TruncatedSeries` to keep them.
- **Actions are left actions** (S2_COMMON). `SeriesModule.act(g, v)` / `SeriesElement.act(g)`: `g` a 2x2 matrix, or a
  group element mapped by the module's `embed`. Moments: push-forward along `z -> (az + b)/(cz + d)` (the old `OCVn`
  convention, `x.list() = (a, b, c, d)`), certified for admissible matrices (`d` a unit, `p | c`, `det != 0`), between
  charts by `P1 g P0^-1` (computed as `P1 g adj(P0)`, then divided by `p^v`, `v = v_p(d)` of either sign (`v < 0`
  when `p` is in a denominator of `g`), the only scaling that can make `d` a unit, as for `ebar`: review 3bi and its
  verify; fixed-modulus (`ZpFM`) and floating-point entries are first made precision-tracking, so the `v` digits lost
  by the division are counted (3bi follow-up); in the chart `e0` alone the old rule, no scaling).
  `right_act(v, g)` is the left action of the adjugate (the old `r_act_by`); nothing uses `*` or a side flag.
- **Charts.** The chart variable of `x` is `P x`; the value of a function series at `x` is `F(P x)`; `transition(c0, c1)
  = P0 adj(P1)` (`t0 = P0 P1^-1 t1`), `act_matrix(g, c0, c1) = P0 adj(P1 g)` (the old `get_action_data`). Standard
  charts for unramified `K`: `e0` (`P = 1`, domain `v(x) >= 0`, edge class `E0`) and `ebar` (`P = (0 1; p 0)`, domain
  `v(x) <= -1` and `oo`, edge class `E1`); the derivation is in the docstring of `charts`. Ramified `K`: no standard
  chart (`NotImplementedError`); the kinds `mer`/`log`/`dlog` work with a chart given explicitly (their tails depend on
  `e`; lift-tested over `Q_p(sqrt p)`, `p = 2, 3, 5`, with the identity chart).
- **Equality and hash.** Charts, domains, layouts, modules: by value (matrix entries with their precisions; modules also
  by `embed`: the same object, `==`, or bound methods of one function with equal owners; review 3bi). Elements: same module and chart, coefficients equal to the smaller precision
  (`equal_to_precision`); not transitive, so `hash(element) = hash(module)`. Tests compare `precisions()` explicitly.
  Kinds `mer`/`log`/`dlog`: an exact polynomial (`exact_poly=True`) never equals a series with a tail bound; tails of
  two series are not compared.
- **Caches.** No global cache and no `UniqueRepresentation`. A module owns an `ActionCache` (`maxsize`, LRU, `clear()`,
  `hits`/`misses`), or shares one passed as `cache=`; keys contain kind, field data, `p`, `prec`, source and target
  charts and every matrix entry with its precision. Caches are not pickled.
- **Immutability.** Inputs are copied (matrices before `set_immutable`, lists); returned matrices are immutable; elements,
  charts, domains and layouts are immutable.
- **No timeouts, no alarms, no threads of our own.** No function takes a timeout. Kernel calls take a
  `padic.kernels.threads.KernelContext` (default `KernelContext.from_settings()`); results never depend on its thread
  count. No module-level mutable state (checked by `tests/series/test_pickle_state.NoHiddenState`).
- **Imports.** Only Sage, the standard library and the new packages (`core`, `padic`); never the old modules (checked
  with a stub package, `tests/series/test_independence`). `padic.integers` itself loads the old compiled
  `darmonpoints.moments` (WP 1b1, not ours).
- **p = 2.** The pure arithmetic (layouts, buffers, charts, moment matrices, actions, Sigma0) accepts `p = 2` and is
  tested by name; nothing is claimed about the DP/DV pipelines at `p = 2` (author open decision 3).

## The coefficient-module protocol (3a `coh.actions.CoefficientModule`, duck typing)

`composable` (`True` for moments, `False` for `log`/`dlog`/`mer`), `finite_free` (`True` for moments), `clear_cache()`, `exact = False` (all kinds), `zero()`, `coerce(x)`
(`TypeError`/`ValueError`, no silent reduction), `act(g, v)`, `is_zero(v)`, values with `+ - int*`, `right_act(v, g)`;
finite free (moments): `base_ring()` (`Z/p^n`), `rank()`, `to_vector`, `from_vector`, `basis()`, `action_matrix(g)`;
the work hooks of 3a correction C4 (moments): `to_work(v)` (the integer column, full filtration precision and the module's chart required),
`act_work(g, w)` (filtered `action_matrix(g) * w`, no reduction; `g` admissible), `reduce_work(w)` (entries modulo
`p^n`, as the old Horner of `cohomology_abstract`), `from_work(w)` (the element, once; full filtration precision).

## Old behaviour and deviations (part i)

| old (`ocmodule.py`) | new |
|---|---|
| `OCVn` is a `UniqueRepresentation` (process-global) with `_cache_powers` / `_cache_powers_filtered` dictionaries cleared by hand | plain objects equal by value; `ActionCache` per module, `module.cache.clear()` |
| `acting_matrix` / `_get_powers` read p-adic entries through their lift (digits beyond the precision used) | `PrecisionError` for entries known modulo less than `p^n` |
| non-integer rational entries take the unfiltered path even for `M == depth` | always the filtered matrix for `M == depth` (equal modulo the filtration) |
| `_acted_upon_` accepts any matrix with `d` a unit (also `p` not dividing `c`, or `det = 0`): digits not determined by the filtration | `act` requires an admissible matrix (`ValueError`); `action_matrix` keeps the old matrix semantics |
| `moment(i)` claims precision `n` for every moment; `_cmp_` / `==` compare all digits modulo `p^n` | moment `m` certified modulo `p^(n-m)`; equality modulo the filtration |
| `__nonzero__` never called in Python 3: `bool(zero)` is `True` | `__bool__` correct |
| `2 * v` raises `AttributeError` (the int goes through `_acted_upon_`) | `int * v` works |
| `reduce_mod` modifies the element in place | returns a new element |
| `valuation` takes the valuations of all residues modulo `p^n` | `filtration_valuation` convention (nonzero moments modulo the filtration; `n` if none) |
| `base_ring()` is `ZpCA(p, n)`; `moments()` returns residues | `base_ring()` is `Z/p^n`; `moments()` returns `Z_p` elements with certified precisions; `list()` the residues |
| `matrix_rep`, `__setitem__`, `_div_` | dropped (immutable elements; `_div_` raised for every input tested) |
| `evaluate_at_poly` stops at moment `n` and claims precision `n`, so `deg P > n` gives an over-claimed value (review 3bi) | the moments of index `> n` are unknown integers: their terms `O(p^0) P_i` bound the certified precision by `v(P_i)` (same representative) |
