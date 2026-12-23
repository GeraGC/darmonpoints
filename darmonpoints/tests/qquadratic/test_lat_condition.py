"""``lat_smallvectors`` with a condition ``x^T M x = n`` (the branch of ``lat_smallvectors_cholesky`` used by
``qa_smallnorm1elts`` and ``qa_fundamentaldomain``), with and without a lower bound. The routine that takes the Cholesky
form is not installed by qquadratic.gp: it is installed here, so that all the data is exact and vectors with
``Q(x) = C1`` are a sharp test of the bound."""
import random
import unittest

from darmonpoints import qquadratic

from . import gpproc

# Q(x) = sum_i q_ii (x_i + sum_{j>i} q_ij x_j)^2 = x^T A x with A = L^T diag(q_ii) L. Expected: the x != 0 up to sign with
# C1 < Q(x) <= C2 and x^T M x = n. C2 is shifted by 1/2 (rounding in the outer loops), C1 is exact.
CHECK = r'''
install("lat_smallvectors_cholesky", "GGGGLp", "latchol", getenv("%s"));
key(x)={my(i=1);while(x[i]==0,i++);if(x[i]<0,-x,x)};
chk(Q,C1,C2,M,n)={
  my(d=#Q, L=matrix(d,d,i,j,if(i==j,1,j>i,Q[i,j],0)), A=L~*matdiagonal(vector(d,i,Q[i,i]))*L);
  my(V=qfminim(A,C2,10^7,2)[3], R=latchol(Q,C1,C2+1/2,[M,n],1), want=List(), got=List());
  for(j=1,#V, my(x=V[,j]); if(x~*A*x>C1 && x~*M*x==n, listput(want,key(x))));
  for(j=1,#R, my(x=R[j][1]); if(x==0, return("zero vector")); if(x~*A*x != R[j][2], return("wrong value"));
    listput(got,key(x)));
  if(vecsort(Vec(got)) != vecsort(Vec(want)), return(Str("got ",Vec(got)," want ",Vec(want))));
  "match";
}
''' % qquadratic.ENV_LIBRARY


def cases(seed, count):
    """``(Q, C1, C2, M, n)`` with integral ``Q`` and ``M``, ``M[1][1] != 0``; ``C1`` is 0 or a value attained by a
    solution of the condition, ``n`` is 0 or a value of ``x^T M x``."""
    rng = random.Random(seed)
    out = []
    while len(out) < count:
        d = rng.choice([2, 3, 4])
        Q = [[rng.randint(1, 4) if i == j else (rng.randint(-2, 2) if j > i else 0) for j in range(d)] for i in range(d)]
        M = [[0] * d for _ in range(d)]
        for i in range(d):
            for j in range(i, d):
                M[i][j] = M[j][i] = rng.randint(-2, 2)
        if M[0][0] == 0:
            continue
        x = [rng.randint(-1, 1) for _ in range(d)]
        value = lambda B: sum(B[i][j] * x[i] * x[j] for i in range(d) for j in range(d))
        n = 0 if len(out) % 2 else value(M)
        norm = sum(Q[i][i] * (x[i] + sum(Q[i][j] * x[j] for j in range(i + 1, d))) ** 2 for i in range(d))
        C2 = norm + rng.randint(1, 25)
        C1 = norm if len(out) % 4 >= 2 else 0  # x itself solves the condition unless n was replaced by 0
        out.append((Q, C1, C2, M, n))
    return out


def gp_matrix(A):
    return "[" + ";".join(",".join(map(str, row)) for row in A) + "]"


def outcomes(todo):
    calls = ",".join('iferr(chk(%s,%d,%d,%s,%d),E,"gp error")' % (gp_matrix(Q), C1, C2, gp_matrix(M), n)
                     for Q, C1, C2, M, n in todo)
    # one line, printed at the end: gp's warnings would break a line that is printed piece by piece
    return gpproc.result(CHECK + 'T = [%s]; print("RESULT ", T);' % calls, timeout=120)


class TestLatSmallvectorsCondition(unittest.TestCase):
    def check(self, todo):
        out = outcomes(todo)
        self.assertEqual(out, "[%s]" % ", ".join(['"match"'] * len(todo)), out[:600])

    def test_condition_without_lower_bound(self):
        # includes n = 0, where the zero vector solves the condition and must not be returned
        todo = [c for c in cases(seed=20261227, count=160) if c[1] == 0]
        self.assertGreater(sum(c[4] == 0 for c in todo), 20)
        self.check(todo)

    def test_condition_with_attained_lower_bound(self):
        todo = [c for c in cases(seed=20261228, count=160) if c[1] > 0]
        self.assertGreater(len(todo), 60)
        self.check(todo)

    def test_smallnorm1elts_between_two_bounds(self):
        # Gamma_0(2), counts of test_defect_lat_perm: 3, 3, 7, 9, 9 for C = 4..8
        out = gpproc.result('Qa = qa_init_primes([]); Oa = qa_eichlerorder(Qa, 2, qa_maximalorder(Qa));'
                            'print("RESULT ", [#qa_smallnorm1elts(Qa, Oa, I, 0, 4.0, 6.0), '
                            '#qa_smallnorm1elts(Qa, Oa, I, 0, 5.0, 8.0), #qa_smallnorm1elts(Qa, Oa, I, 0, 6.0, 7.0)]);')
        self.assertEqual(out, "[4, 6, 2]")


if __name__ == "__main__":
    unittest.main()
