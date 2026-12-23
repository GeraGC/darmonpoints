from sage.libs.flint.types cimport fmpz, slong


cdef class FmpzVec:
    cdef fmpz * data
    cdef readonly slong length
    cdef slong _alloc


cdef FmpzVec vec_new(slong n)
