"""WP 2a4 (f): the error class of ``embed_order`` at a prime p ramified in K = QQ(sqrt D), old and new, for the groups of
``test_base_ii`` (Gn and Gpn of the BigArithGroups ``BIGS``). ``classify`` gives one row; ``CASES`` lists the (p, D)."""
import os
import tempfile
import traceback
import warnings

CASES = {
    2: [2, 3, 6, 7, 8, 10, 11, 12, 14, 15, 24, 60],
    3: [3, 6, 12, 15, 21, 24, 30, 60],
    5: [5, 10, 15, 20, 30, 35, 60],
    7: [7, 14, 21, 28, 35, 56],
}


def classify(G, p, D, prec=20):
    """(exception class name, name of the function that raised, first line of the message), or ('ok',)."""
    fn = tempfile.mktemp()
    try:
        with warnings.catch_warnings():
            warnings.filterwarnings("ignore")
            G.embed_order(p, D, prec, outfile=fn)
    except Exception as e:  # noqa: BLE001
        frames = traceback.extract_tb(e.__traceback__)
        names = [f.name for f in frames]
        where = "our_algdep" if "our_algdep" in names else frames[-1].name
        msg = (str(e).splitlines() or [""])[0][:70]
        return (type(e).__name__, where, msg)
    finally:
        if os.path.exists(fn):
            os.remove(fn)
    return ("ok",)
