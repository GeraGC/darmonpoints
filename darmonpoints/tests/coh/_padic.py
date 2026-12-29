"""p-adic module pairs (old values, old module for the old cocycle class, new module) over a sarith group."""
import sage.all  # noqa: F401
from sage.all import QQ, ZZ, Matrix, Qq

from ._helpers import rec, rng, seed_of  # noqa: F401

PREC = 20
_KEEP = []


def act_matrix_flt(g, v):
    K = v.parent().base_ring()
    return v.left_act_by_matrix(g.matrix().change_ring(K))


def old_action_map(K):
    def f(g, v):
        return g.matrix().change_ring(K) * v

    return f


def field(p):
    return Qq(ZZ(p) ** 2, PREC, names="a")


def random_point(K, r):
    a = K.gen()
    p = K.prime()
    return K(r.randint(0, p**4)) + a * r.randint(1, p**3) + a * p ** r.randint(0, 2)


def divisor_values(label_, K, ng):
    from darmonpoints.divisors import Divisors

    D = Divisors(K)
    r = rng(seed_of(label_ + "div"))
    out = []
    for i in range(ng):
        out.append(D([(r.choice([-2, -1, 1, 2]), random_point(K, r)) for _ in range(r.randint(1, 3))]))
    return D, out


def mer_values(label_, K, p, ng, prec=8):
    from darmonpoints.divisors import Divisors
    from darmonpoints.meromorphic import MeromorphicFunctions

    D = Divisors(K)
    Mer = MeromorphicFunctions(K, ZZ(p), prec)
    r = rng(seed_of(label_ + "mer"))
    out = []
    for i in range(ng):
        P, Q = random_point(K, r), random_point(K, r)
        out.append(Mer(D([(1, P / K.prime()), (-1, Q / K.prime())])))
    return Mer, out


def old_cohomology(oldG, V, action_map):
    from darmonpoints.cohomology_abstract import CohomologyGroup
    from darmonpoints.cohomology_arithmetic import ArithAction

    # ``CohomologyGroup(action_map=...)`` alone raises NameError (old defect): register as CohArbitrary does
    # registered on the group: Sage asks it before the element's generic action (which asserts on divisors)
    _KEEP.append(V)  # the registered action holds a weak reference to V
    oldG._unset_coercions_used()
    oldG.register_action(ArithAction(oldG, V, action_map))
    return CohomologyGroup(oldG, V)


class OCAdapter:
    """The old ``OCVn`` as a composable module (the four work hooks of correction C4)."""

    composable = True
    exact = False
    finite_free = False

    def __init__(self, V):
        self.V = V

    def zero(self):
        return self.V(0)

    def coerce(self, x):
        return self.V(x)

    def is_zero(self, v):
        return v._moments == 0

    def act(self, g, v):
        return self.V.Sigma0()(g.matrix()) * v  # the old action map of the OCVn oracle

    def to_work(self, v):
        return v._moments.lift()

    def act_work(self, g, w):
        return self.V.acting_matrix(g, self.V.dimension()) * w

    def reduce_work(self, w):
        modulus = self.V._pN
        return w.apply_map(lambda x: ZZ(x) % modulus)

    def from_work(self, w):
        return self.V(w)
