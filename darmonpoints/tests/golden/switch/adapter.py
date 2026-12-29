"""Protocol adapter: Sage wrappers of the new groups, so that the old callers can run on them (WP 2d, test code only).

All computation is done by the new objects; this module converts types at the boundary (wrapper <-> new element) and
supplies the Sage protocol (``Parent(category=Groups())``, ``MultiplicativeGroupElement``). No formula, no cache of
values, no call into an old group class. Members are delegated by the explicit lists below; a missing member is an
``AttributeError`` which is also written to the switch log (``missing``).
"""
from sage.categories.groups import Groups
from sage.structure.element import MultiplicativeGroupElement
from sage.structure.parent import Parent
from sage.structure.richcmp import op_EQ, op_GE, op_GT, op_LE, op_LT, op_NE

from darmonpoints.groups.element import GroupElement
from darmonpoints.groups.matrix import MatrixGroup
from darmonpoints.tests.golden import switch

_CACHE = "_switch_wrapper"  # one wrapper per new object, stored on the new object (identity, not a value cache)


def cls_name(x):
    return "%s.%s" % (type(x).__module__, type(x).__qualname__)


# ---- conversion at the boundary -----------------------------------------------------------------------------------
def wrap(x):
    """New elements (also inside lists, tuples, dicts) -> wrappers; anything else is returned as it is."""
    if isinstance(x, GroupElement):
        return wrap_element(x)
    return _walk(x, wrap)


def unwrap(x):
    """Wrappers (also inside lists, tuples, dicts) -> new objects."""
    if isinstance(x, (WElement, WGroup)):
        return x.new
    return _walk(x, unwrap)


def _walk(x, f):
    # exact types only (an Edge or a named tuple keeps its class); the same object if nothing changed
    if type(x) in (list, tuple):
        out = [f(o) for o in x]
        return x if all(a is b for a, b in zip(out, x)) else type(x)(out)
    if type(x) is dict or type(x).__name__ == "HeckeData":  # groups.hecke_reps.HeckeData, a dict subclass
        keys = [f(k) for k in x]
        vals = [f(v) for v in x.values()]
        if all(a is b for a, b in zip(keys, x)) and all(a is b for a, b in zip(vals, x.values())):
            return x
        return type(x)(zip(keys, vals))
    return x


def wrap_group(G):
    w = getattr(G, _CACHE, None)
    if w is None:
        w = (WMatrixGroup if isinstance(G, MatrixGroup) else WFuchsianGroup)(G)
        setattr(G, _CACHE, w)
    return w


def wrap_element(g):
    w = getattr(g, _CACHE, None)
    if w is None:
        parent = wrap_group(g.parent())
        w = parent.element_class(parent, g)
        setattr(g, _CACHE, w)
    return w


def _delegate(name):
    def method(self, *args, **kwargs):
        return wrap(getattr(self.new, name)(*unwrap(args), **unwrap(kwargs)))

    method.__name__ = name
    return method


def _attribute(name):
    return property(lambda self: getattr(self.new, name))


def _add(cls, methods=(), attributes=()):
    for name in methods:
        setattr(cls, name, _delegate(name))
    for name in attributes:
        setattr(cls, name, _attribute(name))


def _missing(owner, name):
    if not name.startswith("__"):
        switch.log_once({"event": "missing", "class": owner, "member": name})


# ---- elements -----------------------------------------------------------------------------------------------------
class WElement(MultiplicativeGroupElement):
    """A Sage element wrapping one new ``GroupElement`` (``self.new``)."""

    def __init__(self, parent, new):
        MultiplicativeGroupElement.__init__(self, parent)
        self.new = new

    def __getattr__(self, name):
        try:
            return super().__getattr__(name)
        except AttributeError:
            _missing("element", name)
            raise

    has_word_rep = property(lambda self: self.new.has_word_rep)
    has_quaternion_rep = property(lambda self: self.new.has_quaternion_rep)

    @property
    def quaternion_rep(self):
        return self.new.quaternion_rep

    @quaternion_rep.setter
    def quaternion_rep(self, value):
        self.new.quaternion_rep = value

    @property
    def word_rep(self):
        return self.new.word_rep

    @word_rep.setter
    def word_rep(self, value):
        self.new.word_rep = value

    def _mul_(self, right):
        return wrap(self.new * right.new)

    def __invert__(self):
        return wrap(~self.new)

    def __pow__(self, n, modulo=None):
        out = self.new.__pow__(n, modulo)
        return out if out is NotImplemented else wrap(out)

    def __hash__(self):
        return hash(self.new)

    def _richcmp_(self, right, op):
        a, b = self.new, right.new
        if op == op_EQ:
            return a == b
        if op == op_NE:
            return a != b
        return {op_LT: a.__lt__, op_LE: a.__le__, op_GT: a.__gt__, op_GE: a.__ge__}[op](b)

    def _repr_(self):
        return repr(self.new)

    def __iter__(self):
        return iter(self.new)

    def _act_on_(self, x, on_left):
        if not on_left:  # as the old element: left actions only
            switch.log({"event": "right_action", "other": cls_name(x)})
            raise AssertionError("right action of a group element is not defined")
        if isinstance(x, WElement):  # an element of another group: no action (Sage then raises TypeError)
            return None
        return wrap(self.new.act(unwrap(x)))

    def conjugate_by(self, w):
        return wrap(self.new.conjugate_by(unwrap(w)))


_add(WElement, methods=["size", "is_one", "is_scalar", "check_consistency", "embed", "matrix",
                        "is_trivial_in_abelianization", "_is_projective"])


# ---- arithmetic groups --------------------------------------------------------------------------------------------
class WGroup(Parent):
    """A Sage parent wrapping one new arithmetic group (``self.new``)."""

    Element = WElement

    def __init__(self, new):
        self.new = new
        Parent.__init__(self, category=Groups())

    def __getattr__(self, name):
        try:
            return super().__getattr__(name)
        except AttributeError:
            _missing(type(self).__name__, name)
            raise

    def __hash__(self):
        return id(self)

    def __eq__(self, other):
        return self is other

    def __ne__(self, other):
        return self is not other

    def _repr_(self):
        return repr(self.new)

    def _element_constructor_(self, x):
        return wrap(self.new(unwrap(x)))

    def _coerce_map_from_(self, S):  # as ArithGroup_generic: lists only
        return isinstance(S, list)

    def _an_element_(self):
        return self.gen(0)

    def gens(self):
        return [wrap(g) for g in self.new.gens()]

    def gen(self, i):
        return wrap(self.new.gen(i))

    def one(self):
        return wrap(self.new.one())

    @property
    def get_hecke_reps(self):  # the new callable object itself (set_cache / clear_cache)
        return self.new.get_hecke_reps

    def abelianization(self):  # the body of ArithGroup_generic.abelianization: a generic homology object
        from darmonpoints.homology_abstract import Abelianization

        return Abelianization(self)


_add(WGroup,
     methods=["ngens", "get_relation_words", "get_relation_matrix", "relation_matrix", "relation_lattice", "base_field",
              "base_ring", "quaternion_algebra", "order_discriminant", "_get_O_basis", "_get_basis_invmat",
              "_quaternion_to_list", "_is_in_order", "_denominator", "_denominator_valuation", "check_word",
              "_calculate_relation", "calculate_weight_zero_word", "decompose_into_commutators",
              "is_trivial_in_abelianization", "enumerate_elements", "get_word_rep", "get_hecke_data", "get_hecke_ti",
              "element_of_norm", "non_positive_unit", "wp_candidates", "compute_quadratic_embedding", "embed_order",
              "get_archimedean_embedding", "fundamental_domain", "fundamental_domain_data", "is_in_fundom",
              "find_fundom_rep", "mat_list",
              # assigned to the new group by BigArithGroup._attach_to_groups
              "embed", "get_embedding", "embedding_precision", "get_Up_reps"],
     attributes=["B", "F", "O", "discriminant", "level", "_grouptype", "Ugens", "failed_actions"])


class WMatrixGroup(WGroup):
    pass


_add(WMatrixGroup, methods=["local_splitting", "matrix_to_quaternion", "quaternion_to_matrix", "matrix_basis",
                            "get_P1List", "cusp_reduction_table", "find_matrix_from_cusp", "compute_cusp_stabiliser"])


class WFuchsianGroup(WGroup):
    pass


_add(WFuchsianGroup, methods=["get_embgquats_twisted", "fundamental_domain_interior_data", "is_in_fundom_interior",
                              "is_in_fundom_exterior", "is_in_fundom_boundary", "fix_sign",
                              "unit_negative_at_split_place"])


# ---- the S-arithmetic group ---------------------------------------------------------------------------------------
class WBigArithGroup:
    """One new ``sgroups.BigArithGroup`` (``self.new``) whose ``Gn`` / ``Gpn`` are the wrapped groups."""

    def __init__(self, new):
        self.new = new

    def __getattr__(self, name):
        _missing("WBigArithGroup", name)
        raise AttributeError("WBigArithGroup has no member %r" % name)

    def __repr__(self):
        return repr(self.new)

    @property
    def Gn(self):
        return wrap_group(self.new.Gn)

    @property
    def Gpn(self):
        return wrap_group(self.new.Gpn)

    def small_group(self):
        return wrap_group(self.new.small_group())

    def large_group(self):
        return wrap_group(self.new.large_group())


_add(WBigArithGroup,
     methods=["base_field", "quaternion_algebra", "clear_cache", "prime", "use_shapiro", "base_ring_local_embedding",
              "get_gis_local", "get_gitildes_local", "get_gis", "get_gitildes", "clear_local_splitting",
              "local_splitting", "is_in_Gpn_order", "Gpn_Obasis", "Gpn_denominator", "edge_from_quaternion",
              "edges_leaving_even_vertex", "edges_entering_odd_vertex", "get_BT_reps", "do_tilde",
              "get_BT_reps_twisted", "get_Up_reps", "get_Up_reps_bianchi", "get_covering", "get_Zp_covering",
              "get_edges_upto", "construct_edge_reps", "subdivide", "set_wp", "embed_wp", "wp", "embedding_precision",
              "get_embedding", "embed", "get_amalgam_reps", "reduce_in_amalgam", "coset_reps", "get_coset_ti"],
     attributes=["F", "p", "norm_p", "ideal_p", "discriminant", "level", "seed", "magma", "BT", "_use_shapiro"])


def wrap_big(G, how):
    switch.log({"event": "group", "how": how, "p": int(G.p), "D": int(G.discriminant), "N": int(G.level),
                "G": cls_name(G), "Gn": cls_name(G.Gn), "Gpn": cls_name(G.Gpn)})
    return WBigArithGroup(G)


# ---- the seams ----------------------------------------------------------------------------------------------------
def load_group(p, D, N, roots, grouptype="PSL2", magma=None, order_basis=None):
    """In place of ``groups.store.load_group``."""
    from darmonpoints.sgroups import store as sstore

    if magma is not None:
        switch.gap("load_group: a Magma session was passed")
    G = sstore.load(p, D, N, roots, grouptype, order_basis=order_basis)
    return None if G is None else wrap_big(G, "load")


# keywords of the old factory that the old class never reads (sarithgroup.py, arithgroup.py): dropped
IGNORED_BY_OLD = ("cohomological", "magma_seed")
# keywords handed to make_big_arith_group unchanged
PASSED = ("outfile", "use_shapiro")


def BigArithGroup(p, quat_data, level, base=None, grouptype=None, seed=None, use_sage_db=False, magma=None,
                  logfile=None, **kwargs):
    """In place of ``sarithgroup.BigArithGroup`` as seen by ``darmonpoints`` and ``darmonvonk``."""
    from darmonpoints.sgroups.bigarith import make_big_arith_group

    if magma is not None:
        switch.gap("BigArithGroup: a Magma session was passed")
    if use_sage_db:
        switch.gap("BigArithGroup: use_sage_db has no counterpart")
    if kwargs.get("nscartan") is not None:
        switch.gap("BigArithGroup: nscartan is not ported")
    unknown = sorted(set(kwargs) - set(IGNORED_BY_OLD) - set(PASSED) - {"nscartan"})
    if unknown:
        switch.gap("BigArithGroup: unknown keyword(s) %s" % ", ".join(unknown))
    passed = {k: kwargs[k] for k in PASSED if k in kwargs}
    G = make_big_arith_group(p, quat_data, level, base=base, grouptype=grouptype, seed=seed, logfile=logfile, **passed)
    return wrap_big(G, "build")
