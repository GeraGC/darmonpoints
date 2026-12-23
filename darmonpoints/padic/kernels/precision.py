r"""
The precision labels of the pairings built on the kernels (PLAN 1b2: DV `\lceil \log_p n \rceil`, DP
`n - \lfloor \log_p n \rfloor`), through :mod:`darmonpoints.core.precision`.

Both pairings are `B(F, D) = \sum_m F_m \sum_P n_P y_P^m` modulo `p^n` (audit V1 C4), computed with
:func:`~darmonpoints.padic.kernels.powersums.power_sums`. DP divides the moment `m` by `m \le n`, which loses
`\lfloor \log_p n \rfloor` digits (`core.precision.integration_loss`; the old label
``add_bigoh(n - n.exact_log(p))`` of ``integrate_H1``); the DV rule loses `\lceil \log_p n \rceil` digits
(`core.precision.cocycle_loss`).

EXAMPLES::

    sage: from darmonpoints.padic.kernels.precision import pairing_precision, certified_pairing
    sage: pairing_precision(5, 160, "DP"), pairing_precision(5, 160, "DV"), pairing_precision(5, 125, "DV")
    (157, 156, 122)
    sage: pairing_precision(2, 64, "DP"), pairing_precision(2, 64, "DV"), pairing_precision(3, 1, "DP")
    (58, 58, 1)
    sage: x = certified_pairing(Qp(5, 160)(7), 5, 160, "DP"); x.prec
    157
    sage: pairing_precision(5, 160, "XX")
    Traceback (most recent call last):
    ...
    ValueError: kind must be 'DP' or 'DV', not 'XX'
"""

from darmonpoints.core.precision import Certified, cocycle_loss, integration_loss

__all__ = ["pairing_precision", "certified_pairing"]


def pairing_precision(p, n, kind):
    r"""
    The absolute precision of a pairing computed from ``n`` moments modulo `p^n`: ``n - floor(log_p n)`` (``"DP"``)
    or ``n - ceil(log_p n)`` (``"DV"``).
    """
    if kind == "DP":
        return n - integration_loss(p, n)
    if kind == "DV":
        return n - cocycle_loss(p, n)
    raise ValueError("kind must be 'DP' or 'DV', not %r" % (kind,))


def certified_pairing(value, p, n, kind):
    r"""
    ``value`` (an element of a p-adic field) as a :class:`~darmonpoints.core.precision.Certified` with the label of
    :func:`pairing_precision` (never more than the precision Sage tracks for ``value``).
    """
    return Certified(value, pairing_precision(p, n, kind))
