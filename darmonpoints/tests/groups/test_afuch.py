"""groups.fuchsian._afuch against the old darmonpoints.afuch (the same C code compiled into two extensions): every one
of the 22 ``afuch*`` functions, on the order matrices of the 11 stored groups and of four Magma-free Eichler orders
((6,1), (6,5), (10,3), (14,1)), at the default and at a larger bit precision. PARI 2.17.2 only (the version of the
``sage`` env; 2.19 does not build with cypari2 on this Python, PLAN/stage0/0f/REPORT.md).

Outputs are compared as PARI objects (``==``) and by their printed form (bit-for-bit for the real numbers).
"""
import os
import shutil
import subprocess
import sys
import unittest

import sage.all  # noqa: F401
from sage.all import QQ, QuaternionAlgebra as SageQA
from sage.libs.pari import pari

from darmonpoints import afuch as old
from darmonpoints.groups.fuchsian import _afuch as new
from darmonpoints.qalg.algebra import QuaternionAlgebra
from darmonpoints.qalg.orders import eichler_order

from ._h2 import count, dump_counts, new_fuchsian


def tearDownModule():
    dump_counts("test_afuch")


def orders():
    out = []
    for label, data, o, g in new_fuchsian():
        out.append(("stored " + label, g.QA, g._order))
    for D, N in ((6, 1), (6, 5), (10, 3), (14, 1)):
        a, b = SageQA(D).invariants()
        QA = QuaternionAlgebra(QQ, a, b)
        out.append(("built D=%d N=%d" % (D, N), QA, eichler_order(QA, N)))
    return out


SEED = 20261223


def seeded(f, *args):
    """f(*args) with PARI's global generator pinned first (afuchinit and afuchfindoneelt make random choices)."""
    pari.setrand(SEED)
    return f(*args)


def same_call(tc, fo, fn, args_o, args_n, msg):
    """Both calls give equal PARI objects, or both raise the same exception class with the same message."""
    try:
        a = seeded(fo, *args_o)
    except Exception as e:  # noqa: BLE001
        with tc.assertRaises(type(e)) as cm:
            seeded(fn, *args_n)
        tc.assertEqual(str(cm.exception), str(e), msg)
        return "err"
    same(tc, a, seeded(fn, *args_n), msg)
    return "ok"


def same(tc, a, b, msg):
    tc.assertEqual(str(a), str(b), msg)
    tc.assertTrue(a == b or str(a) == str(b), msg)
    tc.assertEqual(type(a), type(b), msg)


class TestAfuch(unittest.TestCase):
    def test_all_functions(self):
        n = 0
        for label, QA, O in orders():
            A = QA.A
            M = pari(O.matrix)
            for bitprec in (128, 192):
                Xo = seeded(old.afuchinit, A, M, None, 1, bitprec)
                Xn = seeded(new.afuchinit, A, M, None, 1, bitprec)
                same(self, Xo, Xn, (label, "afuchinit", bitprec))
                n += 1
                for name in ("afuchsignature", "afuchpresentation", "afucharea", "afuchelliptic", "afuchelts", "afuchsides",
                             "afuchspair", "afuchactions", "afuchalg", "afuchmakefdom", "afuchminimalcycles",
                             "afuchnormalizernorms", "afuchorder"):
                    same(self, seeded(getattr(old, name), Xo), seeded(getattr(new, name), Xn), (label, name))
                    n += 1
                for model in (0, 1):
                    same(self, seeded(old.afuchvertices, Xo, model), seeded(new.afuchvertices, Xn, model), (label, "afuchvertices", model))
                    n += 1
                elts = old.afuchelts(Xo)
                gens = old.afuchpresentation(Xo)[0]
                alg = pari("algmul")
                tests = list(elts)[:6] + list(gens)
                tests += [alg(A, tests[0], tests[1]), alg(A, tests[1], alg(A, tests[0], tests[0]))] if len(tests) > 1 else []
                for g in tests:
                    self.assertEqual(seeded(old.afuchelttype, Xo, g), seeded(new.afuchelttype, Xn, g), (label, "afuchelttype"))
                    same_call(self, old.afuchword, new.afuchword, (Xo, g), (Xn, g), (label, "afuchword"))
                    r = same_call(self, old.afuchgeodesic, new.afuchgeodesic, (Xo, g), (Xn, g), (label, "afuchgeodesic"))
                    count("afuchgeodesic_" + r)
                    n += 3
                same_call(self, old.afuchmoreprec, new.afuchmoreprec, (Xo, 1), (Xn, 1), (label, "afuchmoreprec"))
                for pt in (pari(2), pari("0.3+0.8*I"), pari("-0.2+1.3*I")):
                    same_call(self, old.afuchnewp, new.afuchnewp, (Xo, pt), (Xn, pt), (label, "afuchnewp", pt))
                    n += 1
                for t in (0, 1, 2, 3):
                    same_call(self, old.afuchnewtype, new.afuchnewtype, (Xo, t), (Xn, t), (label, "afuchnewtype", t))
                    n += 1
                n += 3
            # the default arguments (O = the maximal order, type 0, flag 1, bitprec 128) and of afuchfindoneelt
            Xo2, Xn2 = seeded(old.afuchinit, A), seeded(new.afuchinit, A)
            same(self, Xo2, Xn2, (label, "afuchinit(A)"))
            same(self, seeded(old.afuchinit, A, M), seeded(new.afuchinit, A, M), (label, "afuchinit(A, O)"))
            same(self, seeded(old.afuchinit, A, M, None, 1), seeded(new.afuchinit, A, M, None, 1), (label, "afuchinit(A, O, None, 1)"))
            Xo3, Xn3 = seeded(old.afuchinit, A, M), seeded(new.afuchinit, A, M)
            same(self, seeded(old.afuchfindoneelt, Xo3), seeded(new.afuchfindoneelt, Xn3), (label, "afuchfindoneelt defaults"))
            n += 5
            # flag 0 (no domain): the structure only
            same(self, seeded(old.afuchinit, A, M, None, 0, 128), seeded(new.afuchinit, A, M, None, 0, 128), (label, "flag 0"))
            n += 1
        count("afuch_calls", n)
        print("afuch: %d calls compared on %d orders (PARI %s)" % (n, len(orders()), pari.version()))

    def test_findoneelt_runs_where_old_does(self):
        # afuchfindoneelt (random) loops forever when there is no such element: only norm 1 (the unit) is asked
        n = 0
        for label, QA, O in orders()[:3]:
            Xo = seeded(old.afuchinit, QA.A, pari(O.matrix), None, 1, 128)
            Xn = seeded(new.afuchinit, QA.A, pari(O.matrix), None, 1, 128)
            same(self, seeded(old.afuchfindoneelt, Xo, 1, None), seeded(new.afuchfindoneelt, Xn, 1, None), (label, "findoneelt"))
            n += 1
        count("afuch_findoneelt", n)

    def test_both_extensions_in_one_process_share_no_state(self):
        # run the old and the new function alternately on two different orders: results must not depend on the order of calls
        os_ = orders()
        (l1, QA1, O1), (l2, QA2, O2) = os_[0], os_[5]
        ref1 = str(old.afuchpresentation(seeded(old.afuchinit, QA1.A, pari(O1.matrix), None, 1, 128)))
        ref2 = str(old.afuchpresentation(seeded(old.afuchinit, QA2.A, pari(O2.matrix), None, 1, 128)))
        for _ in range(3):
            self.assertEqual(ref1, str(new.afuchpresentation(seeded(new.afuchinit, QA1.A, pari(O1.matrix), None, 1, 128))))
            self.assertEqual(ref2, str(old.afuchpresentation(seeded(old.afuchinit, QA2.A, pari(O2.matrix), None, 1, 128))))
            self.assertEqual(ref2, str(new.afuchpresentation(seeded(new.afuchinit, QA2.A, pari(O2.matrix), None, 1, 128))))
            self.assertEqual(ref1, str(old.afuchpresentation(seeded(old.afuchinit, QA1.A, pari(O1.matrix), None, 1, 128))))

    def test_no_writable_data_symbols_in_the_c_source(self):
        # fdom.c has no file-scope variable: the two extensions that compile it share no C state
        import darmonpoints
        import re

        path = os.path.join(os.path.dirname(darmonpoints.__file__), "fdom", "fdom.c")
        with open(path) as f:
            src = f.read()
        pat = r"^(static\s+)?(const\s+)?(GEN|long|int|double|char|unsigned|ulong|void)\b[^(]*[=;]\s*$"
        for positive in ("static long counter = 0;", "GEN cache;", "int n;"):  # the pattern finds file-scope variables
            self.assertTrue(re.match(pat, positive))
        depth = 0
        bad = []
        for ln, line in enumerate(src.splitlines(), 1):
            code = re.sub(r"//.*", "", line)
            if depth == 0 and re.match(pat, code):
                bad.append((ln, line))
            depth += code.count("{") - code.count("}")
        self.assertEqual(bad, [])
        # and the built extensions have no data symbol of their own beyond the module state (nm -D, if available)
        for mod in (old, new):
            so = mod.__file__
            try:
                nm = shutil.which("nm") or shutil.which("x86_64-conda-linux-gnu-nm")  # a13 has only the conda one
                if nm is None:
                    continue
                out = subprocess.run([nm, "-C", "--defined-only", so], capture_output=True, text=True, timeout=60).stdout
            except (OSError, subprocess.TimeoutExpired):
                continue
            # Cython's own module objects (e.g. ``__pyx_mdef_..._afuchmakefdom``, the PyMethodDef) are not fdom.c state
            data_syms = [l for l in out.splitlines()
                         if re.match(r"^[0-9a-f]+ [bBdD] ", l) and "fdom" in l.lower() and "__pyx_" not in l]
            self.assertEqual(data_syms, [], so)


if __name__ == "__main__":
    unittest.main()
