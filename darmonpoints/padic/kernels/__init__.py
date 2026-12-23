r"""
The kernels of darmonpoints (L1): successors of the compiled module ``darmonpoints.moments``.

Submodules (imported on demand, ``from darmonpoints.padic.kernels import moebius``):

- :mod:`~darmonpoints.padic.kernels.buffers`: ``FmpzVec``, the flat integer buffer of the interface;
- :mod:`~darmonpoints.padic.kernels.threads`: ``KernelContext`` (the thread count, from ``core.config``);
- :mod:`~darmonpoints.padic.kernels.moebius`: moment matrices, Moebius transforms of point lists (and the merge of the
  repeated points), arithmetic in ``O_K`` modulo ``N``;
- :mod:`~darmonpoints.padic.kernels.powersums`: power sums by weight class (product trees);
- :mod:`~darmonpoints.padic.kernels.accumulate`: the scaled ``U_p`` accumulation;
- :mod:`~darmonpoints.padic.kernels.edges`: the per-edge data of the DP integration;
- :mod:`~darmonpoints.padic.kernels.contract`: the abstract interface (``KernelBackend``) and its FLINT implementation;
- :mod:`~darmonpoints.padic.kernels.adapters`: the old signatures of ``darmonpoints.moments`` on the new kernels.

The filtration-scaled linear algebra is :mod:`darmonpoints.padic.linalg`. See ``README.md`` in this directory for the
contract (buffers, moduli, sizes, precision, errors). No module here has module-level mutable state.
"""
