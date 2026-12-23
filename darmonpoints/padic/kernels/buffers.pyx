# distutils: libraries = flint gmp
r"""
``FmpzVec``: the flat integer buffer of the kernel interface.

A vector of ``length`` arbitrary-size integers (a FLINT ``fmpz`` vector). Points of ``O_K`` are stored as pairs
``(x0, x1)`` of coordinates in the basis ``1, g`` (stride 2; ``x1 = 0`` when ``dK = 1``), matrices ``[[a, b], [c, d]]``
as 4 consecutive entries ``a, b, c, d``. Entries are Sage ``Integer`` on the Python side.

EXAMPLES::

    sage: from darmonpoints.padic.kernels.buffers import FmpzVec
    sage: v = FmpzVec.from_list([3, -2, 2^100]); len(v), v.tolist()
    (3, [3, -2, 1267650600228229401496703205376])
    sage: w = FmpzVec.from_rows([[1, 2], [3]], 2); w.tolist(), w.rows(2), w.rows(2, width=1)
    ([1, 2, 3, 0], [[1, 2], [3, 0]], [[1], [3]])
    sage: FmpzVec(2).tolist(), w == FmpzVec.from_list([1, 2, 3, 0]), w[2]
    ([0, 0], True, 3)
    sage: FmpzVec.from_rows([[1, 2, 3]], 2)
    Traceback (most recent call last):
    ...
    ValueError: a row has more than 2 entries
"""
from darmonpoints.padic.kernels._flint cimport (
    flint_get_num_threads,
    _fmpz_vec_clear,
    _fmpz_vec_init,
    fmpz_equal,
    fmpz_set,
    from_fmpz,
    to_fmpz,
)
from sage.libs.flint.types cimport fmpz, slong


cdef class FmpzVec:
    r"""
    A flat vector of integers (FLINT ``fmpz``), zero-initialized.
    """

    def __cinit__(self, slong n=0):
        if n < 0:
            raise ValueError("negative length")
        self._alloc = n if n > 0 else 1
        self.data = _fmpz_vec_init(self._alloc)
        self.length = n

    def __dealloc__(self):
        if self.data != NULL:
            _fmpz_vec_clear(self.data, self._alloc)

    @staticmethod
    def from_list(seq):
        r"""
        The vector of the integers of ``seq``.
        """
        cdef slong i, n = len(seq)
        cdef FmpzVec v = vec_new(n)
        for i in range(n):
            to_fmpz(v.data + i, seq[i])
        return v

    @staticmethod
    def from_rows(rows, slong stride):
        r"""
        The rows of ``rows`` (sequences of at most ``stride`` integers), each one padded with zeros to ``stride``
        entries.
        """
        cdef slong i, j, m, n = len(rows)
        cdef FmpzVec v = vec_new(n * stride)
        for i in range(n):
            r = rows[i]
            m = len(r)
            if m > stride:
                raise ValueError("a row has more than %s entries" % stride)
            for j in range(m):
                to_fmpz(v.data + i * stride + j, r[j])
        return v

    def tolist(self):
        r"""
        The entries, as a list of ``Integer``.
        """
        cdef slong i
        return [from_fmpz(self.data + i) for i in range(self.length)]

    def rows(self, slong stride, width=None):
        r"""
        The list of the rows (lists of ``Integer``) of ``stride`` entries, of which the first ``width`` (default
        ``stride``) are returned.
        """
        cdef slong i, j, w = stride if width is None else width
        if stride <= 0 or self.length % stride:
            raise ValueError("the length is not a multiple of the stride")
        return [[from_fmpz(self.data + i * stride + j) for j in range(w)] for i in range(self.length // stride)]

    def copy(self):
        cdef FmpzVec v = vec_new(self.length)
        cdef slong i
        for i in range(self.length):
            fmpz_set(v.data + i, self.data + i)
        return v

    def __len__(self):
        return self.length

    def __getitem__(self, slong i):
        if i < 0:
            i += self.length
        if i < 0 or i >= self.length:
            raise IndexError("index out of range")
        return from_fmpz(self.data + i)

    def __eq__(self, other):
        cdef FmpzVec o
        cdef slong i
        if not isinstance(other, FmpzVec):
            return NotImplemented
        o = <FmpzVec> other
        if o.length != self.length:
            return False
        for i in range(self.length):
            if not fmpz_equal(self.data + i, o.data + i):
                return False
        return True

    def __repr__(self):
        return "FmpzVec(%s)" % self.tolist()

    def __reduce__(self):
        return (FmpzVec.from_list, (self.tolist(),))


cdef FmpzVec vec_new(slong n):
    r"""
    A zero vector of length ``n`` (for the kernels).
    """
    return FmpzVec(n)


def flint_num_threads():
    r"""
    The number of threads that the other FLINT functions use (``flint_get_num_threads``); the kernels never change
    it.

    EXAMPLES::

        sage: from darmonpoints.padic.kernels.buffers import flint_num_threads
        sage: flint_num_threads() >= 1
        True
    """
    return flint_get_num_threads()
