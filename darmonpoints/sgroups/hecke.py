r"""
Hecke data of the S-arithmetic group (WP 2c). Part i: the `U_p` representatives. (Part ii adds the Hecke
representatives, ``hecke_data``, ``hecke_ti`` and the Hecke matrix on the abelianization.)
"""

from ._local import set_immutable


def up_reps(G):
    r"""
    The `p` representatives of `U_p`: ``lam * g^-1 * wp^-1`` for ``g`` in the BT representatives other than 1
    (``BigArithGroup.get_Up_reps``), with ``lam`` minus the reduced norm of ``wp`` (minus its determinant for
    `D = 1`). A list of immutable quaternions.

    EXAMPLES::

        sage: import os; from darmonpoints.groups.store import Store; from darmonpoints.sgroups.bigarith import BigArithGroup
        sage: G = BigArithGroup.from_parts(*Store([os.path.expanduser("~/DarmonVonk/datasets/arith_groups_v2")]).load_parts(5, 6, 1))
        sage: from darmonpoints.sgroups.hecke import up_reps
        sage: up_reps(G) == G.get_Up_reps()
        True
        sage: len(up_reps(G))
        5
    """
    wp = G.wp()
    lam = G._lam(wp)
    ans = [lam * o**-1 * wp**-1 for o in G.get_BT_reps()[1:]]
    for o in ans:
        set_immutable(o)
    return ans
