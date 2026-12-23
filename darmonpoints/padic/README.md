# darmonpoints.padic (L1, WP 1b1 part)

No module here has module-level mutable state; caches live in objects (`PointKeys`, `Frobenius`, `OKCoordinates`).
Errors: `core.errors.PrecisionError` when a result is not determined by the digits of the inputs,
`core.errors.FieldMismatchError` (field model), `ValueError` for "no root" (as before), `NotImplementedError` /
`TypeError` outside the domain. Precisions and valuations are in units of the uniformizer of the parent.

| module | successor of | contract |
|---|---|---|
| `roots` | util `our_sqrt` :1177, `our_cuberoot` :1251, `our_nroot` :1309, `polynomial_roots` :756, `solve_quadratic` :1140 | `polynomial_roots` is **certified** since WP 1b3 (below; the old behaviour is `polynomial_roots_legacy`, bit for bit). **C1 bit for bit**: same roots, same order (`return_all`), same digits, for inputs known to the precision cap with `p ∤ n` in fields with e = 1. Honest precision otherwise (below). Ramified fields with `p | n`: all roots by Hensel's lemma (truncations modulo pi^(2 e v_p(n) + 1)), in the lexicographic order of their pi-adic digits (new convention, no old counterpart). e = 1, `p | n`: the C1 enumeration modulo p^2; `return_all` raises `PrecisionError` rather than return an incomplete list. |
| `field_model` | lc `field_convention.py` (all), `lift_free.embed_sqrt`, `util.padic_field_maps` / `field_automorphisms`, `class_fields.padic_embeddings` / `embed` | **bit for bit** with lc on every stored (p, field, cap, D); B1 = `Q_p[x]/(x^2 - delta)`, sign of sqrt(D) = `our_sqrt(K(4D))/2`. `FieldMismatchError` is `core.errors.FieldMismatchError`. |
| `points` | divisors `_hash` :37, util `is_infinity` :106 | `point_key(x, N)`: class of x mod pi^N (N chosen by the caller, `PrecisionError` if x is known to less); congruent points share keys, others differ; exact tuples (no hash collisions); field part = exact defining polynomials (not the cap). |
| `affinoid` | util :201, :210, :263, :299, :367, :817, :1490 | value-equal with the old functions whenever the digits decide; `PrecisionError` where the old ones returned precision artefacts. |
| `extensions` | mixed_extension.pyx `QuadExtElement` :120, `QuadExt` :253; util `_frobenius` :2291 | `QuadExt` (Python class): bit for bit with the old arithmetic; Eisenstein only; working `sqrt` (both halves `(a ± sqrt N)/2` tried by valuation parity, the other one when `our_sqrt` lacks digits at p = 2; an inexact-zero pi-coordinate `O(p^N)` gives the root at its honest precision, `a` known modulo `p^(2N - v(a) + 1 - 2 v_p(2))`, `PrecisionError` only when undetermined; a zero to both precisions gives the zero ball `O(pi^ceil(M/2))`, `M = min(2 N_a, 2 N_b + 1)`, no coordinate claimed exact). `Frobenius(K)` object (no module cache), `frobenius(u)` bit for bit. |
| `truncated` (WP 1b3) | theta_additive `log_principal` :73, `exp_small` :107, `principal_part_log` :133; integrals `log_pseries` :169 (→ `log_series`); meromorphic `evalpoly` :45; util `list_powers` :358, `_series_revert` :383 (→ `series_revert`) | `log_principal`, `exp_small`, `principal_part_log`, `log_series`: **bit for bit** for inputs known to the precision cap; otherwise the certified precision (below), agreeing with the old value to the smaller precision. `evalpoly`, `list_powers`, `series_revert` (Sage objects): the old code, bit for bit (Sage's precision tracking; `evalpoly` raises `ValueError` instead of `AssertionError` for `v(x) < 0`). `TruncatedSeries`: truncated power series with one certified absolute precision per coefficient (structural exact zeros), sum, product, inverse, derivative, integral, dlog, log, exp, compose, revert, evaluation (with an optional tail bound), flat integer buffers (`to_flat` / `from_flat`, coordinates of `ok_coordinates`; for unramified quadratic fields and integral coefficients the buffer is a 1b2 kernel point buffer (stride 2, basis `1, g`, modulus `p^N`); `Q_p` has stride 1 (1b2 pads `x1 = 0`) and ramified fields one modulus per coordinate: adapter in Stage 3b; pinned by `TestFlatKernelLayout`). |
| `integers` | padic_integers.py (WP 0g; formerly theta_additive) | moved; `padic_integers` and `theta_additive` re-export the same objects; public aliases; `ok_coordinates` uncached (the cached `_ok_coordinates` stays in `padic_integers`). The compiled `moments.moebius_moment_matrix` is required. |

## Precision of roots
For a unit `u` known to relative precision `r`, the `n`-th roots are determined to `rho = r - e v_p(n)` when
`p ∤ n` or `rho > e/(p-1)`; else `PrecisionError`. Roots are returned with precision at most `rho` and checked
(`y^n == x`). The old functions returned the previous Newton iterate, which keeps the full cap even when `u` has fewer
digits: e.g. `util.our_sqrt(Qp(5,20)(100).add_bigoh(3))` is `2*5 + O(5^21)` (true: `O(5^2)`); the new one is the
old root truncated. An inexact zero `O(pi^N)` has the root `O(pi^ceil(N/n))`. If a Newton iterate becomes zero to
its precision (p | n, start not close enough for Hensel's lemma) `core.errors.PrecisionError` is raised (the old
function let Sage's own `PrecisionError` escape). The precision tests are random lift tests with p = 2 and p = 3
explicit (`tests/padic/test_roots.py::TestRootsLifts`, `test_extensions.py::TestQuadExtSqrtLifts`): each inexact
input is lifted to exact completions in the same field with a larger cap, and every root returned must be
congruent, to its own precision, to a root of every lift.

## Certified roots of polynomials (`roots.polynomial_roots`, WP 1b3, author decision 2026-12-23)
Behaviour change of the new API (C1 freeze note): the old `util.polynomial_roots` (= `polynomial_roots_legacy`) returns
Sage's roots, whose last digit can be wrong even for exact `f`. The new function returns Sage's roots (same order)
truncated to a precision certified by Hensel's lemma in its Newton-polygon form: with `b_k = g^(k)(r)/k!` the Taylor
coefficients of the squarefree part `g` at the zero-padded candidate `r` (computed at a working precision
`2 cap + 16`, doubled up to twice when it limits the conclusion), `t = v(b_0) - v(b_1)` and `(k-1) t > v(b_1) - v(b_k)`
for `k >= 2` imply exactly one root in `v(y - r) >= t`. Precision `min(t, Sage's)`. `PrecisionError` (never a wrong
digit) when a candidate cannot be isolated (clusters closer than the cap), when two candidates isolate the same root,
or when the number of certified roots differs from an independent count (PARI `polrootspadic` for `e = 1`; Sage's
`roots(secure=True)` at the working precision for Eisenstein fields, the one place where completeness rests on Sage).
p-adic coefficients known to `N_j`: the change of `b_k` over the lifts is at least `min_{j>=k} (N_j + (j-k) v(r))`;
the roots are returned only if all `deg f` roots are certified (then the list is complete for every lift), else
`PrecisionError`. Two-step extensions: `NotImplementedError`. Tests: `tests/padic/test_polynomial_roots.py`
(random exact polynomials with known roots and random lift tests with p-adic coefficients, p = 2 and 3 explicit:
0 unsound; the same checks find unsound roots of the legacy function).

## Precision of `truncated`
Bounds of `core.precision.Certified` (sum, product, inverse, exact rational factor), applied per coefficient on
zero-padded representatives; `log u` for `u` known to `A`: `min_j (p^j A - e j)` (sound, not always tight: for
`p = 2, e = 2`, `log(1 + O(pi))` is `O(pi)` because the terms of valuation 0 cancel modulo `pi`, the bound gives
`O(pi^0)`); `exp s` for `s` known to `N`: `N` (needs `N > e/(p-1)` for an inexact zero); `w^m` for a unit `w` known to
`A`: `min_{0<=j<=v_p(m)} (e (v_p(m) - j) + p^j A)`. Exact zeros of a series are structural (`+Infinity`), which keeps
the `t`-adic bookkeeping exact (product known modulo `t^min(n_a + ord b, n_b + ord a)`, composition modulo
`t^min(r n_f, n_g)`); a product of two inexact zeros keeps `A + B` even beyond the cap (`Certified` caps an exact-zero
representative at the cap). Tests: `tests/padic/test_truncated.py` (bit for bit, random lift tests of every function
and series operation, identities, p = 2 and 3 explicit).

## Old defects found (not fixed in the old modules; Stage 1 does not change old behaviour)
- (1b3) `theta_additive.exp_small` returns `1 + O(pi^N)` for an inexact zero `O(pi^N)` with `N <= e/(p-1)` (e.g.
  `O(2)` over `Q_2`), although `exp` diverges at some lifts, and for an inexact zero it claims an explicit `prec`
  beyond `N`. `log_principal` / `exp_small` raise `ValueError` over `Z_p` as soon as a term `1/k` has `p | k`.
  `integrals.log_pseries` with a power series ring and `prec=None` raises `AttributeError` (`default_precision`).
  `util._series_revert` (Sage's `reverse`) takes > 10 s for 12 terms at cap 40 over unramified extensions.
- `our_sqrt` / `our_nroot`: precision over-claimed for inputs known to fewer digits than the cap, for `p | n`
  (by `e v_p(n)` digits) and for zeros; `our_nroot(0, -n)` returns 0.
- `our_sqrt` over Q_2 fails its own assertion for every square unit (residue candidate 0 stops the Newton loop at
  once); over unramified extensions of Q_2 it declares squares non-squares.
- Ramified fields: `our_sqrt` / `our_nroot` test `v(x) * e` for divisibility, then raise `TypeError`;
  `our_cuberoot` returns a root of valuation `e v(x)/3` (wrong). With `p | n` the enumeration of integer residues
  misses the roots not congruent to an integer: a wrong root (12 of the 18 cubes `(c0 + c1 pi)^3` in Q_3(sqrt 3)),
  or an incomplete `return_all` (1 of the 3 cube roots of 1 in Q_3(sqrt -3)).
- `our_nroot` with e = 1, p = 2 in unramified extensions of degree >= 2 (n = 4, 8): wrong roots (the new function
  raises `PrecisionError`: Newton from residues modulo 8 does not converge there).
- `mixed_extension.QuadExtElement.sqrt` raises `AttributeError` whenever `b != 0`; for `a` an inexact zero and `b`
  exactly zero it returns an exact zero pi-coordinate (wrong when the lifts of `a` have odd valuation).
- `polynomial_roots` (old and new, Sage's `roots()`): the last digit can be wrong when `v(f'(r)) > 0`, even for
  exact `f` (e.g. `x^2 - 9` over `Qp(2, 12)`); with coefficients known only to their precision, roots can be wrong,
  missing or extra. Not changed (bit for bit with the old function); documented in the docstring.
- `divisors._hash`: two approximations of one point to different precisions get different keys.
- `find_containing_affinoid` / `point_radius` / `find_center` / `is_in_principal_affinoid` / `act_flt`: answers
  that are artefacts of the precision (see `affinoid` docstring); `act_flt(g, Infinity)` raises
  `NotImplementedError`.
