r"""
L1 of darmonpoints: p-adic fields and their arithmetic.

Submodules (imported on demand, ``from darmonpoints.padic import roots``):

- :mod:`~darmonpoints.padic.roots`: square, cube and n-th roots with the root order of convention C1, roots of
  polynomials and quadratic equations;
- :mod:`~darmonpoints.padic.points`: precision-aware keys of points (``point_key``), ``is_infinity``;
- :mod:`~darmonpoints.padic.affinoid`: the standard affinoid of the p-adic upper half plane and its translates,
  Moebius transformations;
- :mod:`~darmonpoints.padic.extensions`: ramified quadratic extensions ``QuadExt``, the Frobenius of unramified
  fields;
- :mod:`~darmonpoints.padic.field_model`: the B1 field convention, field records and p-adic embeddings of number
  fields;
- :mod:`~darmonpoints.padic.integers`: coordinates in a basis of the ring of integers, integer Moebius operators;
- :mod:`~darmonpoints.padic.truncated`: truncated power series with a certified precision per coefficient, log/exp of
  principal units, evalpoly, list_powers, series_revert.

See ``README.md`` in this directory for the contracts (precision, root order, keys of points). No module here has
module-level mutable state.
"""
