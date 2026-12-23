"""Stub groups for the ``groups`` tests: matrix groups with a word-problem table, usable as the parent of OLD elements
(StubGroup subclasses the old ArithGroup_generic, so that ``ArithGroupElement`` runs on it) and of the NEW
``GroupElement`` (which only needs the protocol of ``groups.element``).

The word problem is a lookup table of all reduced words up to ``maxlen`` (up to sign when the group is projective).
"""
import sage.all  # noqa: F401
from sage.all import ComplexField, MatrixSpace, QQ, QuadraticField, ZZ, matrix

from darmonpoints.arithgroup_generic import ArithGroup_generic


def _key(q, projective):
    v = list(q.list())
    if projective:
        for c in v:
            if c != 0:
                if c < 0:
                    v = [-o for o in v]
                break
    return tuple(v)


class StubGroup(ArithGroup_generic):
    def __init__(self, F, mats, grouptype="SL2", relators=(), maxlen=5):
        ArithGroup_generic.__init__(self)
        self.F = F
        self.B = MatrixSpace(F, 2)
        self.discriminant = 1
        self._grouptype = grouptype
        self.level = 1
        U = []
        for m in mats:
            m = self.B(m)
            m.set_immutable()
            U.append(m)
        self.Ugens = U
        self._relation_words = [list(r) for r in relators]
        self._gens = [self.element_class(self, word_rep=[i + 1], quaternion_rep=u, check=False) for i, u in enumerate(U)]
        proj = "P" in grouptype
        one = self.B.one()
        self._table = {_key(one, proj): []}
        frontier = [([], one)]
        for _ in range(maxlen):
            new = []
            for w, q in frontier:
                for i, u in enumerate(U):
                    for s, uu in ((1, u), (-1, u**-1)):
                        if w and w[-1] == -s * (i + 1):
                            continue
                        w2 = w + [s * (i + 1)]
                        q2 = q * uu
                        k = _key(q2, proj)
                        if k not in self._table:
                            self._table[k] = w2
                            new.append((w2, q2))
            frontier = new
        self._proj = proj

    def get_word_rep(self, q):
        try:
            return list(self._table[_key(q, self._proj)])
        except KeyError:
            raise ValueError("stub word problem: %s is too long or not in the group" % (q,))

    def _is_in_order(self, x):
        return all(c in self.F.maximal_order() if self.F != QQ else c in ZZ for c in x.list())

    def get_archimedean_embedding(self, prec):
        C = ComplexField(prec)
        return lambda q: q.change_ring(C)

    def get_relation_words(self):
        return self._relation_words


def sanov():
    """The free group on [[1,2],[0,1]], [[1,0],[2,1]] (Sanov), no relators."""
    return StubGroup(QQ, [[1, 2, 0, 1], [1, 0, 2, 1]], "SL2", [], maxlen=6)


def psl2z():
    """PSL2(Z) = <S, T | S^2, (ST)^3>."""
    return StubGroup(QQ, [[0, -1, 1, 0], [1, 1, 0, 1]], "PSL2", [[1, 1], [1, 2, 1, 2, 1, 2]], maxlen=7)


def sl2z_quad():
    """SL2(Z) inside SL2(Z[sqrt2]), projective (PGL2 type: equality up to units of Z[sqrt 2])."""
    F = QuadraticField(2, "r")
    return StubGroup(F, [[1, 1, 0, 1], [1, 0, 1, 1]], "PGL2", [], maxlen=6)
