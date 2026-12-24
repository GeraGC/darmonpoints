# cython: language_level=3
r"""
The angular word problem of the stored ("layout A") Fuchsian groups: the port of ``get_word_rep_fast``
(``mixed_extension.pyx:32-117``, WP 2a2).

It is a compiled module on purpose: ``az0`` and ``twopi`` are C ``float`` (single precision, as in the old code), and
every assignment to them rounds to single precision; the comparisons of ``az0`` with the stored ``fdargs`` are done
on the double value of ``az0``. Everything else is Sage arithmetic, operation for operation as in the old function,
so that the words agree for every input (including those near a boundary of the ``fdargs``).

Differences with the old function (named deviations, each pinned by a test):

- the data are arguments, not read from ``self`` (the module has no state); ``gammas_inv`` and the twisted
  embeddings are computed once per group by the caller, not at every call;
- the "VERY RARE" loop increments ``ii`` also when ``ii + ji == 0`` (the old loop did not, and could run forever);
  where the old function terminates the output is the same;
- the main loop calls ``sig_check()`` and ``PyErr_CheckSignals()`` at every step, so that ``alarm``, a ``KeyboardInterrupt`` or a timeout stops a
  non-terminating input (the old function could not be interrupted from Python);
- ``_trace`` (a dictionary, test hook) counts the branches taken; ``_max_steps`` (test hook) bounds the number of
  side pairings applied (``RuntimeError`` beyond it): the algorithm has no termination guarantee on inconsistent data.
"""

from bisect import bisect_left as bisect

from cpython.exc cimport PyErr_CheckSignals
from cysignals.signals cimport sig_check

from sage.rings.complex_mpfr import ComplexField
from sage.rings.real_mpfr import RealField


def word_rep_angular(delta, list gammas, list gammas_inv, list translate, list translate_inv, int ngquats,
                     list fdargs, list findex, list embgammas, list embgammas_tw, mats, phi, pi,
                     P=None, int realprec=800, _trace=None, _max_steps=None):
    r"""
    The (unreduced) word of ``delta`` in the generators of a stored Fuchsian group, by the angular algorithm.

    INPUT: ``delta`` -- a quaternion of reduced norm 1 of the order; ``gammas`` -- ``[None] + side pairings``;
    ``gammas_inv`` -- ``[None] +`` their conjugates; ``translate``, ``translate_inv`` -- the words of the inverse
    side pairings, and their inverses; ``ngquats``; ``fdargs``; ``findex``; ``embgammas`` -- ``[None] +`` the
    matrices of the side pairings; ``embgammas_tw`` -- ``[None] +`` the tuples of their entries after conjugation
    by the twist of ``P``; ``mats`` -- ``(1, I, J, K)`` of the splitting at infinity used for ``delta``;
    ``phi`` -- the map of the base field into the real field of ``mats``; ``pi`` -- `\pi` at 800 bits;
    ``P`` -- the base point (default ``CC(0, .9)``, 800 bits); ``realprec``; ``_trace``, ``_max_steps`` -- test hooks.

    EXAMPLES::

        sage: from darmonpoints.groups.fuchsian._worda import word_rep_angular
        sage: B = QuaternionAlgebra(-1, -1)
        sage: one = matrix(RR, 2, 2, 1)
        sage: word_rep_angular(B.one(), [None], [None], [None], [None], 0, [], [], [None], [None], (one,) * 4, RR, RealField(800).pi())
        []
    """
    cdef int ii = 0
    cdef int ji = 0
    cdef int oldji = 0
    cdef list ans = []
    cdef list newcs = []
    cdef float az0 = 0
    cdef float twopi = 2 * float(pi)

    B = delta.parent()
    CC = ComplexField(realprec)
    RR = RealField(realprec)
    z0 = CC(0)
    z1 = CC(0)
    a = RR(0)
    b = RR(0)
    c = RR(0)
    d = RR(0)
    if P is None:
        P = CC(0, .9)
    x = P
    y = P.parent()(1)
    Pconj = P.conjugate()
    emb = lambda q: phi(q[0]) + phi(q[1]) * mats[1] + phi(q[2]) * mats[2] + phi(q[3]) * mats[3]
    embgg = emb(delta)
    while not delta.is_one():
        # the loop does not terminate on some inputs (old defect 7): let an alarm (cysignals or Python handlers),
        # Ctrl-C or a timeout stop it
        sig_check()
        PyErr_CheckSignals()
        if (-delta).is_one():
            delta = B.one()
            if _trace is not None:
                _trace["minus_exit"] = _trace.get("minus_exit", 0) + 1
            break
        x, y = embgg[0, 0] * x + embgg[0, 1] * y, embgg[1, 0] * x + embgg[1, 1] * y
        az0 = float((x - P * y).argument()) - float((x - Pconj * y).argument())
        while az0 < 0:
            az0 += twopi
        while az0 > twopi:
            az0 -= twopi
        if az0 > fdargs[-1]:  # LESS COMMON
            z1 = x / y
            z0 = (z1 - P) / (z1 - Pconj)
            ji = findex[0]
            a, b, c, d = embgammas_tw[ji]
            if ((a * z0 + b) / (c * z0 + d)).abs() > z0.abs():
                ji = findex[1]
            if _trace is not None:
                _trace["less_common"] = _trace.get("less_common", 0) + 1
        else:  # COMMON
            ji = findex[bisect(fdargs, az0) + 1]
            if _trace is not None:
                _trace["common"] = _trace.get("common", 0) + 1
        if ji == -oldji:  # VERY RARE (z0 is the value left by an earlier iteration: ported as it is)
            if _trace is not None:
                _trace["very_rare"] = _trace.get("very_rare", 0) + 1
            a, b, c, d = embgammas_tw[ji]
            z0 = (a * z0 + b) / (c * z0 + d)
            ii = -ngquats
            while ii <= ngquats:
                if ii == 0:
                    ii += 1
                    continue
                if ii + ji != 0:
                    a, b, c, d = embgammas_tw[ii]
                    if ((a * z0 + b) / (c * z0 + d)).abs() < z0.abs():
                        ji = ii
                        break
                    else:
                        ii += 1
                else:
                    ii += 1  # the old loop did not advance here (and could run forever)
                    if _trace is not None:
                        _trace["rare_skip"] = _trace.get("rare_skip", 0) + 1
        if ji > 0:
            gg = gammas[ji]
            embgg = embgammas[ji]
            newcs = translate[ji]
        else:
            gg = gammas_inv[-ji]
            embgg = embgammas[-ji].adjugate()
            newcs = translate_inv[-ji]
        delta = gg * delta
        oldji = ji
        ans.extend(newcs)
        if _max_steps is not None:
            _max_steps -= 1
            if _max_steps < 0:
                raise RuntimeError("word_rep_angular: more than the allowed number of steps")
    return ans
