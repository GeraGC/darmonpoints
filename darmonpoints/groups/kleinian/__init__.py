r"""
Arithmetic Kleinian groups (WP 2b): successor of ``kleinian.py`` and of ``ArithGroup_nf_kleinian``.

``geometry`` is the 3-dimensional hyperbolic geometry, ``order`` the arithmetic data and the embedding of an order into
`M_2(\mathbb{H})`, ``basis`` the normalized basis (fundamental domain) and the presentation, ``group`` the group class
:class:`KleinianGroup` (with the names of ``order`` re-exported, as the MAP names them ``group.{OrderData, Embedding,
reduce_point, reduce_element}``). Nothing in this package imports an old module and ``groups/__init__.py`` does not
import it.
"""
