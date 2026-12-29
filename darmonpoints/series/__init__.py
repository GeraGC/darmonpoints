r"""
L4 of darmonpoints: tree-local series (WP 3b).

One series type with several views (``kind``): the moments of a distribution (the old ``OCVn``), and, from part ii
on, the logarithm, the logarithmic derivative and the principal-unit (Mittag-Leffler) series of the old
``theta_additive.LogSeries`` / ``meromorphic.MeromorphicFunctionsElement``. Submodules (imported on demand,
``from darmonpoints.series import moments``):

- :mod:`~darmonpoints.series.buffers`: the flat integer buffers of ``padic.kernels`` (points, series coefficients,
  moment columns) and the layout of a field in them;
- :mod:`~darmonpoints.series.charts`: charts (a parameter matrix, a convergence domain, an oriented-edge class),
  the standard charts ``e0`` and ``ebar``, transition matrices;
- :mod:`~darmonpoints.series.module`: ``SeriesModule``, ``SeriesElement``, ``ActionCache``;
- :mod:`~darmonpoints.series.moments`: ``MomentModule`` (the moments kind), ``sigma0_action``, the batch entry points
  of the kernels.

See ``README.md`` in this directory for the contracts (precision, actions, caches, the coefficient-module protocol).
No module here has module-level mutable state, and no function takes a timeout.
"""
