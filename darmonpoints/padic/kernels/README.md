# darmonpoints.padic.kernels and darmonpoints.padic.linalg (L1, WP 1b2): the contract

Successors of the compiled module `darmonpoints.moments` (2538 lines, Cython over FLINT; MAP §I.19). The old module
stays importable and unchanged: it is the oracle. Every new kernel is **bit for bit** with its old counterpart on the
integer outputs (same values, same order, same Python types through the adapters), for every input the old one
accepts, and raises the same exception types on the inputs it rejects.

## Layers

| layer | module | role |
|---|---|---|
| buffers | `kernels.buffers` | `FmpzVec`: flat vector of arbitrary-size integers (FLINT `fmpz`) |
| threads | `kernels.threads` | `KernelContext(threads)`, built from `core.config.Settings` (`DARMONPOINTS_NUM_THREADS`) |
| kernels (FLINT) | `kernels.moebius`, `kernels.powersums`, `kernels.accumulate`, `kernels.edges`, `padic.linalg` | Cython over FLINT; flat buffers in and out |
| contract | `kernels.contract` | `KernelBackend` (abstract: one method per kernel, the signatures below), `FlintBackend`, `backend(name)` |
| adapters | `kernels.adapters` | the old `moments` signatures (nested lists, `Matrix_integer_dense`, task lists) on the new kernels; used by the equivalence tests and by Stage 5 `compat/` |
| precision | `kernels.precision` | the precision labels of the pairings built on the kernels (DP, DV), via `core.precision` |

A second backend (Rust, own crate or Sagebrush R1/R2) implements `KernelBackend` with the same buffers; nothing above
L1 sees FLINT.

## Conventions (all kernels)

- **Integers**: Python `int` or Sage `Integer` in; Sage `Integer` out. Residues modulo `N` are returned in `[0, N)`.
- **Modulus** `N`: a positive integer, in practice `p^n`; `p` is passed separately where a kernel divides by it.
- **Points** of `O = Z[g]/(g^2 - t1 g - t0)` (`dK = 2`) or `Z` (`dK = 1`): pairs `(x0, x1)` (coordinates in `1, g`),
  stride 2 in every buffer, `x1 = 0` when `dK = 1`. Degree `dK <= 2` only (as the old kernels; the order may be
  ramified: the arithmetic does not use `p`, only the valuation-based kernels `edges` assume `e = 1`; see
  "Deferred" below for the MAP requirement of ramified and general degree).
- **Matrices** `[[a, b], [c, d]]`: 4 consecutive entries `a, b, c, d` of an `FmpzVec`.
- **Small integers** (multiplicities `n_P`, coefficients, offsets, indices): Python sequences of C `long`
  (`OverflowError` beyond 64 bits, as before).
- **Big matrices** (the `U_p` matrix, columns of moments): `Matrix_integer_dense` (a FLINT `fmpz_mat`, row-major),
  modified in place where stated. Kernels that modify a matrix check all their hypotheses **before** modifying it.
- **Threads**: every parallel kernel takes a `KernelContext` `ctx` first; the result never depends on
  `ctx.threads`. The kernels enlarge FLINT's thread pool when needed but never change `flint_get_num_threads()`.
  No module-level state (the old `set_num_threads` / `get_num_threads` globals are gone; the adapters build a context
  from the environment when none is given).
  `accumulate_scaled` serialises the additions into `U` with one mutex per (row, column block) when every target
  block starts at a multiple of `depth` (all callers), and one mutex per row otherwise: the old kernel always used
  the per-block mutex, so two threads could add to the same entry of blocks at unaligned offsets (a race; the result
  then depended on the scheduling; test `TestAccumulateUnaligned`).
- **Errors**: `ZeroDivisionError` (an element that must be a unit is not), `ValueError` (a hypothesis on the inputs
  fails: divisibility, not in the maximal ideal, dimensions), `IndexError` (a block out of range), `OverflowError`
  (the merge kernel: weights beyond its C `long` bound; the caller falls back to `transform_points`), `MemoryError`.

## Kernels (flat signatures; `ctx` = `KernelContext`)

| kernel | arguments | returns | old (moments.pyx) |
|---|---|---|---|
| `moebius.moment_matrix(a, b, c, d, N, depth)` | integers; `d` a unit mod `N` | `Matrix_integer_dense` depth x depth: row `i` = first `depth` coefficients of `((b + a z)/(d + c z))^i` mod `N` | `moebius_moment_matrix` :173 |
| `moebius.OKArith(N, t0, t1, dK)` | | `.mul`, `.pow`, `.norm`, `.conj`, `.inv` on coordinate lists (the inline arithmetic of the kernels) | `_OKArith` :1003, `_ok_*` :1690 |
| `moebius.transform_points(ctx, mats, coeffs, task_div, xs, ns, dstart, p, N, t0, t1, dK, with_constant)` | `mats`: FmpzVec 4T; `coeffs`, `task_div`: T longs; `xs`: FmpzVec 2·NP (the points of all divisors, concatenated); `ns`: NP longs; `dstart`: ndiv+1 offsets | `(ys, unit)`: `ys` FmpzVec 2·NOUT, the points `y = (a x - c)/((d - b x) p)` task by task (each task: the points of its divisor, in order), in `[0, N/p)`; `unit` FmpzVec 2 = `prod_tasks (prod_P (1 - x_P b/d)^{n_P})^{coeff}` mod `N`, or `None` without the constants | `mobius_transform_points` :1121, `mobius_transform_points_many` :1881 |
| `moebius.transform_merge(ctx, ...same...)` | as above (constants always) | `(ys, weights, unit)`: the distinct transformed points (exact comparison of the residues) in order of first occurrence, with their summed weights `coeff · n_P`, those of weight 0 dropped; `weights` a list of `Integer`. `OverflowError` before any work if `max|coeff| · max|n_P| · (NOUT + 1) >= 2^62` | `mobius_transform_merge_many` :2049 |
| `powersums.power_sums(ctx, ys, class_start, class_w, prob_start, nterms, N, t0, t1, dK, leaf=32)` | `ys`: FmpzVec 2·K (the points of all classes); `class_start`: C+1 offsets (points); `class_w`: FmpzVec C (weights); `prob_start`: Q+1 offsets (classes) | FmpzVec Q·dK·nterms: entry `(q dK + r) nterms + m` = coordinate `r` of `S_m = sum_k w_k y_k^m` of problem `q`, mod `N` | `power_sums_many` :1465, `power_sums_by_class` :1444 |
| `accumulate.accumulate_scaled(ctx, U, mats, tstart, rows, cols, coeffs, p, n, depth)` | `mats` FmpzVec 4P; `tstart` P+1 offsets (targets); `rows`, `cols` T longs; `coeffs` FmpzVec T; `U` modified in place | `None`: adds `coeff` x the scaled moment matrix of each product to the depth x depth block `(r0, c0)` of each of its targets; entry `(i, j)` with `i + j < n` mod `p^(n-i-j)`, not reduced | `moebius_moment_accumulate_scaled_many` :505, `_scaled` :375 |
| `accumulate.accumulate(U, r0, c0, coeff, a, b, c, d, p, n, depth)` | | unscaled block, row `i` mod `p^(n-i)` | `moebius_moment_accumulate` :252 |
| `edges.edge_data(ctx, mats, points, ns, p, W, n, t0, t1, dK)` | `mats` FmpzVec 4E, `points` FmpzVec 2·NP, known mod `p^W` | `(status, xs, c0, prec_c0, c0val)`: per edge `status` 0 (ok), 1 (some `x_P` not in the maximal ideal: subdivide), 2 (not handled: not enough precision or degenerate); for status 0: `xs` (FmpzVec 2·E·NP) `x_P = (cP + d)/(aP + b)` mod `p^n`, `c0` (FmpzVec 2E) `prod_P (-u_P)^{n_P}` mod `p^W`, right mod `p^{prec_c0}`, `c0val = sum n_P v_P` | `edge_data_many` :2407 |
| `linalg.reduce_scaled_matrix(ctx, U, p, n, depth)` | in place | entry `(m, m')` of each block mod `p^(n-m-m')` (0 if `m + m' >= n`) | :661 |
| `linalg.scaled_matvec(ctx, U, v, p, n, depth)` | | `w = U diag(p^m') v`, row `m` mod `p^(n-m)` (Horner in `p`) | :757 |
| `linalg.filtration_valuation(ctx, v, p, n, depth)` | `v` reduced in place | min valuation of the nonzero entries (`n` if none) | :806 |
| `linalg.filtration_weighted_valuation(ctx, v, p, n, depth)` | | min of `m + v_p(x)` | :985 |
| `linalg.divexact_inplace(v, q)`, `add_block_scaled(U, r0, c0, coeff, S, n, depth)`, `matrix_axpy(A, coeff, B)` | in place | | :899, :923, :958 |

### Behaviour that callers rely on (audit V1 C4)

- `integrals._finish_pairing` uses the merge kernel by default; when it raises `OverflowError` it falls back to
  `transform_points` (with the constants) and merges in Python (`_weight_classes`). Both kernels stay, with this
  contract. The switch `DARMONPOINTS_PAIRING_MERGE` is not part of the new API (D14): the old module still reads it.
- DV (`darmonvonk._evaluate_at_cycle_log`) calls `transform_points` without the constants and `power_sums`; DP calls
  `edge_data`, `transform_merge` (or `transform_points` with the constants) and `power_sums`.
- `power_sums` output does not depend on `leaf` (the leaf size of the product trees) nor on the threads.

## Precision (what each output is determined by)

The kernels compute exactly with the integers they are given; the statements below say which digits of the outputs
are determined by the digits of inexact inputs (tested by random **lift tests**: each input known modulo `p^W` is
replaced by many exact lifts, and every output must agree with the exact value of every lift to its claimed
precision; `p = 2` and `p = 3` are always among the primes).

- `moment_matrix`, `accumulate`, `power_sums`, `OKArith`: polynomial in the inputs: inputs mod `N` determine the
  outputs mod `N` (for `accumulate_scaled`: `a, b, c, d` mod `p^n` determine entry `(i, j)` mod `p^(n-i-j)`).
- `transform_points` / `transform_merge`: inputs mod `N = p^n` determine `y` mod `p^(n-1)` (one digit is lost by the
  division by `p`; the returned residue lies in `[0, N/p)`) and the constant mod `p^n`. The merge compares the
  residues exactly: two approximations of one point that differ in their last digit are not merged (hazard noted in
  MAP §I.19; the old kernel does the same).
- `edge_data`: with `v_P = v(aP + b) < W/4`, `v(cP + d) < W/2` and `W - 2 v_P >= n + 1` (else status 2): `x_P` is
  determined mod `p^(W - 2 v_P)`, hence mod `p^n`; `u_P` mod `p^(W - v_P)`, so `c0` mod `p^(W - max v_P)`
  (= `prec_c0`); `v_P` and `c0val` exactly. Status 1 is decided only from digits that are known (`v(cP + d) < W`).
- Pairings built on these kernels (`kernels.precision`): DP labels the result `n - floor(log_p n)` digits
  (`core.precision.integration_loss`: the division by `m <= n`); DV loses `ceil(log_p n)` digits
  (`core.precision.cocycle_loss`).

## Where the new kernels refuse what the old ones accepted (memory-unsafe inputs only)

Bit for bit holds on every input on which the old kernel is memory-safe. On these inputs the old kernel read or wrote
out of bounds (or divided by zero in C); the new one raises before touching anything. No caller passes them (`depth =
n + 1` everywhere).

| kernel | input | old | new |
|---|---|---|---|
| `scaled_matvec` | `n > depth` | reads `U[r, i depth + m']` for `m' >= depth`, past the block and the matrix (segfault reproduced: `n = 20`, `depth = 2`) | `ValueError` |
| `accumulate_scaled` (`moebius_moment_accumulate_scaled_many`) | `n > depth` | writes rows `r0 + i`, `i >= depth`, and past its row buffers | `ValueError` |
| `reduce_scaled_matrix`, `filtration_valuation`, `filtration_weighted_valuation` | `depth <= 0` (with `n > 0`) | `r % depth` in C: division by zero | `ValueError` |
| `transform_points`, `transform_merge` | divisor index out of range (incl. negative) | undefined behaviour (Python indexing, then C) | `IndexError` |

Quirk kept for bit-for-bit: `power_sums_many` returns `S_0 = 0 % N` (a Python `int` when `N` is one) for a problem
without classes, as the old `sum(<empty>) % N`.

## Deferred: the MAP "rewrite" requirement on `OKArith` (ramified and general degree)

MAP §I.19 marks `_OKArith` as **rewrite** with the requirement "ramified and general degree for conjectural fields".
WP 1b2 does **not** meet it; it is deferred (review 1b2) to the WP that brings conjectural fields of higher degree
into the kernels (MAP: `padic.extensions.QuadExt` is the generalisable model). What 1b2 ships:

- **Degree**: `dK in (1, 2)` only, as the old kernels. `OKArith`, `transform_points`, `transform_merge`,
  `power_sums` and `edge_data` raise `NotImplementedError("only degree 1 or 2")` for any other `dK` (test
  `TestDeferredOKArith`).
- **Ramified or split orders** (`dK = 2`, `g^2 - t1 g - t0` not irreducible mod `p`): the ring arithmetic
  (`OKArith`, transforms, merge, power sums) is exact in `Z[g]/(g^2 - t1 g - t0, N)` and does not depend on `p`, so it
  is right for any order. `edge_data` computes valuations as `v(x0 + x1 g) = min(v(x0), v(x1))`, which holds only
  when `p` is inert (`e = 1`, residue field of degree 2). It does **not** check this: on a ramified or split order it
  returns the same values as the old `edge_data_many` (bit for bit, tested on random `(t0, t1)`) without raising,
  and those values are not the valuations of `O_K`. No production caller passes such an order (DP: `p` inert in
  `K`). Making `edge_data` raise there, or handle `e = 2`, is part of the deferred rewrite.

## MAP rows (MAP §I.19, old `moments.pyx` line -> new name)

| old | new |
|---|---|
| `_default_num_threads`, `set_num_threads`, `get_num_threads`, `_flint_num_threads` :76-141 | `kernels.threads.KernelContext` (`from_settings`, `threads`), `buffers.flint_num_threads` |
| `_threads`, `_parallel_do` :144, :161 | `_flint.pxd` `prepare_threads`, `parallel_do` (pool size read from FLINT) |
| `moebius_moment_matrix` :173 | `kernels.moebius.moment_matrix` |
| `moebius_moment_accumulate` :252 | `kernels.accumulate.accumulate` |
| `_powers` :363 | `_flint.pxd` `powers_vec` |
| `moebius_moment_accumulate_scaled` :375, `_row_lock`, `_accumulate_worker`, `moebius_moment_accumulate_scaled_many` :505 | `kernels.accumulate.accumulate_scaled` |
| `reduce_scaled_matrix` :661, `_run_on_rows`, `_reduce_rows`, `_matvec_rows`, `scaled_matvec` :757, `filtration_valuation` :806, `_valuation_rows`, `_valuation_scan`, `divexact_inplace` :899, `add_block_scaled` :923, `matrix_axpy` :958, `filtration_weighted_valuation` :985 | `padic.linalg.*` (same names) |
| `_OKArith` :1003, `_ok_mul`, `_ok_mul_pow`, `_ok_norm`, `_ok_conj`, `_ok_inv` :1690-1759 | `kernels.moebius.OKArith`, `_flint.pxd` `ok_*` |
| `_to_fmpz`, `_from_fmpz` :1111 | `_flint.pxd` `to_fmpz`, `from_fmpz` |
| `mobius_transform_points` :1121, `_mobius_worker`, `_mobius_task`, `mobius_transform_points_many` :1881 | `kernels.moebius.transform_points` |
| `_hash_worker`, `mobius_transform_merge_many` :2049 | `kernels.moebius.transform_merge` |
| `_opoly_mul`, `_ps_leaf`, `_ps_level`, `_ps_fraction`, `_ps_merge`, `_ps_quotient`, `power_sums_by_class` :1444, `power_sums_many` :1465 | `kernels.powersums.power_sums` |
| `_vp`, `_edge_worker`, `_edge_task`, `edge_data_many` :2407 | `kernels.edges.edge_data` |
