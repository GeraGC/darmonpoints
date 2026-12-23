r"""
The working precision of the Kleinian geometry (WP 2b): successor of ``kleinian._Ctx``.

Real numbers are ``gmpy2.mpfr``. The old ``_Ctx`` set the *global* gmpy2 precision and left it. A
:class:`Context` never does: it holds the precision (in decimal digits ``pr`` and bits ``bits``) and the epsilons, and
every public function that takes a context (or an object that holds one) runs in a local gmpy2 context of ``bits``
bits (:func:`with_ctx`, :func:`with_self_ctx`); the ambient precision is the same after the call, also after an
exception. When the ambient precision already is ``bits`` nothing is entered. Functions that take no context
(the quaternion arithmetic of :mod:`.quat`, ``volume_ball``, ``radius_ball``, ...) compute in the caller's context.

EXAMPLES::

    sage: import gmpy2
    sage: from darmonpoints.groups.kleinian.geometry import Context
    sage: ctx = Context(20)
    sage: ctx.pr, ctx.bits
    (20, 76)
    sage: gmpy2.get_context().precision   # the ambient precision is not touched
    53
    sage: abs(ctx.eps12 * 10^10 - 1) < 1e-20
    True
    sage: ctx.pi.precision
    76
"""

import functools

import gmpy2
from gmpy2 import mpfr
from sage.rings.rational_field import QQ

__all__ = ["Context", "with_ctx", "with_self_ctx"]


class Context:
    r"""
    Working precision ``pr`` (decimal digits), the derived ``bits`` and the epsilons ``eps12``, ``eps13``, ``eps110``,
    ``eps910`` (`10^{-pr r}` for `r = 1/2, 1/3, 1/10, 9/10`) of the Kleinian computations.

    EXAMPLES::

        sage: from darmonpoints.groups.kleinian.geometry import Context
        sage: Context(60).bits
        209
        sage: Context(10) == Context(10)   # contexts are compared by precision
        True
    """

    def __init__(self, pr):
        self.pr = pr
        self.bits = int(pr * 3.3219280948873626) + 10
        with self.local():
            self.pi = gmpy2.const_pi()
            self.pi2 = 2 * self.pi
            self.zero = mpfr(0)
            self.one = mpfr(1)
            self.eps12 = self.epsilon(QQ(1) / 2)
            self.eps13 = self.epsilon(QQ(1) / 3)
            self.eps110 = self.epsilon(QQ(1) / 10)
            self.eps910 = self.epsilon(QQ(9) / 10)

    def __eq__(self, other):
        return isinstance(other, Context) and self.pr == other.pr

    def __hash__(self):
        return hash(("Context", self.pr))

    def __repr__(self):
        return "Context(pr=%s, bits=%s)" % (self.pr, self.bits)

    def local(self):
        r"""
        A context manager: a copy of the ambient gmpy2 context with precision ``bits``, restored on exit.

        EXAMPLES::

            sage: import gmpy2
            sage: from darmonpoints.groups.kleinian.geometry import Context
            sage: ctx = Context(20)
            sage: with ctx.local():
            ....:     inside = gmpy2.get_context().precision
            sage: inside, gmpy2.get_context().precision
            (76, 53)
        """
        return gmpy2.context(gmpy2.get_context(), precision=self.bits)

    def epsilon(self, r):
        r"""
        `10^{-r \cdot pr}` as an ``mpfr`` of ``bits`` bits.

        EXAMPLES::

            sage: from darmonpoints.groups.kleinian.geometry import Context
            sage: Context(20).epsilon(1/4)
            mpfr('1e-05',76)
        """
        with self.local():
            return mpfr(10) ** (-mpfr(float(r)) * self.pr)

    def R(self, x):
        r"""
        Convert a Sage real or rational number to ``mpfr`` (of ``bits`` bits).

        EXAMPLES::

            sage: from darmonpoints.groups.kleinian.geometry import Context
            sage: Context(20).R(QQ(1)/3)
            mpfr('0.333333333333333333333336',76)
            sage: Context(20).R(RealField(100)(2).sqrt()) > 1.4142
            True
        """
        with self.local():
            if x in QQ:
                x = QQ(x)
                return mpfr(int(x.numerator())) / int(x.denominator())
            try:
                return mpfr(x)
            except TypeError:
                return mpfr(str(x))


def with_ctx(fn):
    r"""
    Decorator for a function whose first argument is a :class:`Context`: run it in a local gmpy2 context of
    ``ctx.bits`` bits (nothing is entered when the ambient precision already is ``ctx.bits``).

    EXAMPLES::

        sage: import gmpy2
        sage: from darmonpoints.groups.kleinian.geometry.context import Context, with_ctx
        sage: @with_ctx
        ....: def prec(ctx):
        ....:     return gmpy2.get_context().precision
        sage: prec(Context(20)), gmpy2.get_context().precision
        (76, 53)
    """

    @functools.wraps(fn)
    def wrapper(ctx, *args, **kwargs):
        if gmpy2.get_context().precision == ctx.bits:
            return fn(ctx, *args, **kwargs)
        with gmpy2.context(gmpy2.get_context(), precision=ctx.bits):
            return fn(ctx, *args, **kwargs)

    return wrapper


def with_self_ctx(fn):
    r"""
    Like :func:`with_ctx` for a method of an object that holds a context in ``self.ctx``.

    EXAMPLES::

        sage: import gmpy2
        sage: from darmonpoints.groups.kleinian.geometry.context import Context, with_self_ctx
        sage: class A:
        ....:     ctx = Context(20)
        ....:     @with_self_ctx
        ....:     def prec(self):
        ....:         return gmpy2.get_context().precision
        sage: A().prec(), gmpy2.get_context().precision
        (76, 53)
    """

    @functools.wraps(fn)
    def wrapper(self, *args, **kwargs):
        bits = self.ctx.bits
        if gmpy2.get_context().precision == bits:
            return fn(self, *args, **kwargs)
        with gmpy2.context(gmpy2.get_context(), precision=bits):
            return fn(self, *args, **kwargs)

    return wrapper
