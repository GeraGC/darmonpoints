"""Picklable module-level objects for the pickle tests."""
import sage.all  # noqa: F401
from sage.all import ZZ, matrix


def act_integer_matrix(g, v):
    """A matrix group element on an old divisor over the base of the divisor."""
    K = v.parent().base_ring()
    return v.left_act_by_matrix(g.quaternion_rep.change_ring(K))


class Scalar:
    """g -> c * I_n (a homomorphism only for c = 1)."""

    def __init__(self, c, n):
        self.c, self.n = c, n

    def __call__(self, g):
        return matrix(ZZ, self.n, self.n, lambda i, j: self.c if i == j else 0)
