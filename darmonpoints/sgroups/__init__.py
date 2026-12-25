r"""
S-arithmetic groups (L2, WP 2c): the Bruhat-Tits tree, the object ``BigArithGroup`` that glues the arithmetic groups
``Gn`` (level `N`) and ``Gpn`` (level `pN`) through a `p`-adic splitting, and the amalgam `G_n *_{G_{pn}} G_n^{\sim}`.

This package imports nothing at import time (no old module, no import cycle: ``sgroups`` imports ``groups``, never the
reverse). Import the submodules you need::

    from darmonpoints.sgroups.bt_tree import BruhatTitsTree, Edge
    from darmonpoints.sgroups.bigarith import BigArithGroup
"""
