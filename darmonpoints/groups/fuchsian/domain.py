r"""
The fundamental domain of a Fuchsian group in the upper half plane: a convex polygon given by its vertices, with the
tests of the old ``ArithGroup_fuchsian_generic`` (``is_in_fundom*``; WP 2a2, MAP I.3 l.53).

The vertices are complex numbers of the stored precision (1000 bits). Side `i` is the geodesic arc from vertex `i` to
vertex `i+1` (the last one closes the polygon). For every side the geodesic circle (``center``, ``r2``) and whether
the interior of the polygon is inside that circle are computed once (:meth:`FundamentalDomain.interior_data`), with
respect to a point inside the polygon: ``centre`` if the domain has one (a domain computed by ``afuch``), else the
53-bit point `0.9 i` (a stored group has no centre: this is how the old code behaved, reachable for every stored
group).

EXAMPLES::

    sage: from darmonpoints.groups.fuchsian.domain import FundamentalDomain
    sage: CC = ComplexField(100)
    sage: rho = (1 + CC(-3).sqrt()) / 2
    sage: D = FundamentalDomain([rho - 1, rho, CC(0, 10)], centre=CC(0, 2))
    sage: D.is_in(CC(0, 2)), D.is_in(CC(3, 2))
    (True, False)
"""

from sage.rings.cc import CC as _CC53

from ..hyperbolic import geodesic_circle, is_in_open_interval

__all__ = ["FundamentalDomain"]


class FundamentalDomain:
    r"""
    A fundamental domain: ``vertices`` (list of complex numbers) and an optional interior point ``centre``.

    Caches (per object, filled on first use): :meth:`data`, :meth:`interior_data`.

    EXAMPLES::

        sage: from darmonpoints.groups.fuchsian.domain import FundamentalDomain
        sage: CC = ComplexField(100)
        sage: D = FundamentalDomain([CC(-1, 1), CC(1, 1), CC(0, 5)])
        sage: len(D.data()), D.data() is D.data()
        (3, True)
    """

    def __init__(self, vertices, centre=None):
        self.vertices = vertices
        self.centre = centre
        self._data = None
        self._interior = None

    def data(self):
        r"""
        The list of sides ``(v1, v2)`` (the same list object at every call).

        EXAMPLES::

            sage: from darmonpoints.groups.fuchsian.domain import FundamentalDomain
            sage: D = FundamentalDomain([1, 2, 3])
            sage: D.data()
            [(1, 2), (2, 3), (3, 1)]
        """
        if self._data is None:
            fdom = self.vertices
            ans = [(fdom[i], fdom[i + 1]) for i in range(len(fdom) - 1)]
            ans.append((fdom[-1], fdom[0]))
            self._data = ans
        return self._data

    def interior_data(self):
        r"""
        ``{(v1, v2): (center, r2, in_interior)}``: the geodesic circle of each side, and whether the domain lies
        inside it (``True``) or outside (``False``).

        EXAMPLES::

            sage: from darmonpoints.groups.fuchsian.domain import FundamentalDomain
            sage: CC = ComplexField(100)
            sage: D = FundamentalDomain([CC(-1, 1), CC(1, 1), CC(0, 5)], centre=CC(0, 2))
            sage: sorted(v[2] for v in D.interior_data().values())
            [False, True, True]
        """
        if self._interior is None:
            P = self.centre
            if P is None:
                P = _CC53(0, 90.0 / 100.0)
            else:
                P = self.vertices[0].parent()(P)
            in_interior = {}
            for v1, v2 in self.data():
                center, r2 = geodesic_circle(v1, v2, False)
                in_interior[(v1, v2)] = (center, r2, ((P - center).norm() < r2))
            self._interior = in_interior
        return self._interior

    def is_in(self, z):
        r"""
        Whether ``z`` is in the (closed) domain: on the correct side of every side.

        EXAMPLES::

            sage: from darmonpoints.groups.fuchsian.domain import FundamentalDomain
            sage: CC = ComplexField(100)
            sage: D = FundamentalDomain([CC(-1, 1), CC(1, 1), CC(0, 5)], centre=CC(0, 2))
            sage: D.is_in(CC(0, 2)), D.is_in(CC(0, 7))
            (True, False)
        """
        in_interior_data = self.interior_data()
        for v1, v2 in self.data():
            center, r2, in_interior = in_interior_data[(v1, v2)]
            if ((z - center).norm() < r2) != in_interior:
                return False
        return True

    def is_in_interior(self, z, tol=None):
        r"""
        Whether ``z`` is in the interior, at distance more than ``tol`` (default ``10^-5``) of every side (in the
        sense of the squared radius, as the old code).

        EXAMPLES::

            sage: from darmonpoints.groups.fuchsian.domain import FundamentalDomain
            sage: CC = ComplexField(100)
            sage: D = FundamentalDomain([CC(-1, 1), CC(1, 1), CC(0, 5)], centre=CC(0, 2))
            sage: D.is_in_interior(CC(0, 2)), D.is_in_interior(CC(0, 2), tol=100)
            (True, False)
        """
        in_interior_data = self.interior_data()
        if tol is None:
            tol = 10**-5
        for v1, v2 in self.data():
            center, r2, in_interior = in_interior_data[(v1, v2)]
            if in_interior:
                if r2 - (z - center).norm() < tol:
                    return False
            else:
                if ((z - center).norm() - r2) < tol:
                    return False
        return True

    def is_in_boundary(self, z, tol=None):
        r"""
        Whether ``z`` is within ``tol`` (default ``10^-5``) of a side, in the open real interval of that side.

        EXAMPLES::

            sage: from darmonpoints.groups.fuchsian.domain import FundamentalDomain
            sage: CC = ComplexField(100)
            sage: D = FundamentalDomain([CC(-1, 1), CC(1, 1), CC(0, 5)], centre=CC(0, 2))
            sage: D.is_in_boundary(CC(0, 2)), D.is_in_boundary(CC(0, 1) + CC(0, 10^-9))
            (False, False)
        """
        in_interior_data = self.interior_data()
        if tol is None:
            tol = 10**-5
        for v1, v2 in self.data():
            center, r2, in_interior = in_interior_data[(v1, v2)]
            if (r2 - (z - center).norm()).abs() < tol:
                if is_in_open_interval(z.real(), v1.real(), v2.real(), 0):
                    return True
        return False

    def is_in_exterior(self, z, tol=None):
        r"""
        Neither in the interior nor on the boundary.

        EXAMPLES::

            sage: from darmonpoints.groups.fuchsian.domain import FundamentalDomain
            sage: CC = ComplexField(100)
            sage: D = FundamentalDomain([CC(-1, 1), CC(1, 1), CC(0, 5)], centre=CC(0, 2))
            sage: D.is_in_exterior(CC(0, 7)), D.is_in_exterior(CC(0, 2))
            (True, False)
        """
        return not (self.is_in_interior(z, tol) or self.is_in_boundary(z, tol))
