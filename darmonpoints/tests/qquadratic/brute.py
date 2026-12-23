"""``lat_smallvectors`` against an exact enumeration (``qfminim``), on seeded random integral lattices."""
import random
from concurrent.futures import ThreadPoolExecutor

from . import gpproc

# The bounds are shifted by 1/2 as the help of lat_smallvectors advises (norms are integers; a vector of norm exactly C2
# may be dropped by rounding), so the expected set is {x : C1 < x^T A x <= C2} up to sign.
CHECK = r'''
key(x)={my(i=1);while(x[i]==0,i++);if(x[i]<0,-x,x)};
chk(A,C1,C2,os)={
  my(R=lat_smallvectors(A,C1+1/2,C2+1/2,os,0), V=qfminim(A,C2,10^7,2)[3], want=List(), got=List());
  for(j=1,#V, my(x=V[,j], v=x~*A*x); if(v>C1 && v<=C2, listput(want,key(x))));
  for(j=1,#R, my(x=R[j][1]); if(abs(x~*A*x - R[j][2]) > 10^-10, return("wrong value")); listput(got,key(x)));
  if(#got != if(os,#want,2*#want), return(Str("count ",#got," vs ",#want)));
  if(Set(Vec(got)) != Set(Vec(want)), return("different set"));
  "match";
}
'''


def random_cases(seed, count, dims, lower_bound):
    rng = random.Random(seed)
    cases = []
    for _ in range(count):
        n = rng.choice(dims)
        M = [[rng.randint(-3, 3) for _ in range(n)] for _ in range(n)]
        A = [[sum(M[k][i] * M[k][j] for k in range(n)) + (rng.randint(1, 6) if i == j else 0) for j in range(n)]
             for i in range(n)]
        C2 = rng.randint(10, 60)
        C1 = rng.randint(1, C2 - 1) if lower_bound else 0
        cases.append((A, C1, C2, rng.choice([0, 1])))
    return cases


def gp_matrix(A):
    return "[" + ";".join(",".join(map(str, row)) for row in A) + "]"


def check(cases, timeout=15, workers=4):
    """Outcome per case: ``"match"``, ``"hang"`` or a description of the difference."""
    def one(case):
        A, C1, C2, os = case
        return gpproc.result(CHECK + 'print("RESULT ", iferr(chk(%s,%d,%d,%d),E,"gp error"));' % (gp_matrix(A), C1, C2, os),
                             timeout)

    gpproc.paths()  # in the main thread
    with ThreadPoolExecutor(workers) as ex:
        return list(ex.map(one, cases))
