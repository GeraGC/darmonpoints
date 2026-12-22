"""Two gp sessions for the equivalence tests: the oracle (an external Q-Quadratic, the one level-computations used
before the bundle) and the bundled build. Data are read from the datasets copy of Precomputed_data (read only)."""
import hashlib
import json
import os
import shlex
import unittest

from sage.all import sage_eval

from darmonpoints import qquadratic

ORACLE = os.environ.get("DARMONPOINTS_QQUADRATIC_ORACLE", os.path.expanduser("~/DarmonVonk/Q-Quadratic"))
DATASETS = os.environ.get("DARMON_DATASETS", os.path.expanduser("~/DarmonVonk/datasets"))
PRECOMPUTED = os.path.join(DATASETS, "Precomputed_data")
FULL = os.environ.get("QQ_FULL") == "1"
TIMEOUT = 3600  # seconds per gp expression
FILES = ["quaternion_algebras.json", "eichler_orders.json", "embeddings.json"]


def require(case, condition, message):
    """Skip without the prerequisite, or fail with COMPAT_REQUIRE_LC=1."""
    if not condition:
        if os.environ.get("COMPAT_REQUIRE_LC") == "1":
            case.fail("COMPAT_REQUIRE_LC=1 but a prerequisite is missing: " + message)
        raise unittest.SkipTest(message)


def sha256s(folder=PRECOMPUTED):
    out = {}
    for name in FILES:
        with open(os.path.join(folder, name), "rb") as f:
            out[name] = hashlib.sha256(f.read()).hexdigest()
    return out


def load(name):
    with open(os.path.join(PRECOMPUTED, name)) as f:
        return json.load(f)


class Session:
    def __init__(self, which, seed=1):
        from sage.interfaces.gp import Gp

        assert not os.environ.get(qquadratic.ENV_OVERRIDE), "unset " + qquadratic.ENV_OVERRIDE
        self.gp = Gp(seed=seed)  # both sessions with the gp of the environment, whatever is on PATH
        arguments = self.gp.command().partition(" ")[2]
        self.gp.set_server_and_command(command="%s %s" % (shlex.quote(qquadratic.gp_executable()), arguments))
        self.seed = seed
        if which == "oracle":
            self.eval("\\r " + os.path.join(ORACLE, "qquadratic.gp"))
        else:
            qquadratic.install_into_gp(self.gp)
        self.eval("default(parisizemax, 2^30);")

    def eval(self, command):
        out = str(self.gp.eval(command))
        if qquadratic.gp_error(out):
            raise RuntimeError("gp error in %s: %s" % (command[:300], out[:500]))
        return out

    def value(self, expression):
        """The printed value of ``expression``, after resetting the random generator."""
        out = self.eval("setrand(%d); print(alarm(%d, %s))" % (self.seed, TIMEOUT, expression))
        if "alarm interrupt" in out:
            raise RuntimeError("gp did not return within %d s: %s" % (TIMEOUT, expression[:300]))
        return out

    def order(self, B, N, qa, eo):
        """Define the algebra ``Q<B>`` and the stored order ``O<B>_<N>``; return the two names."""
        a, b = qa["QA_%d" % B]["abtuple"]
        columns = sage_eval(eo["EO_%d_%d" % (B, N)]["basis"])
        rows = ";".join(",".join(str(c[k]) for c in columns) for k in range(4))
        Q, O = "Q%d" % B, "O%d_%d" % (B, N)
        self.eval("%s = qa_init_ab(%s, %s); %s = qa_ord_init(%s, [%s]);" % (Q, a, b, O, Q, rows))
        return Q, O


def stored_keys():
    """(B, N, D) of every stored embedding list."""
    return sorted(tuple(int(a) for a in k.split("_")[1:]) for k in load("embeddings.json"))


def as_stored(printed):
    """A printed ``qa_embed`` output in the format of embeddings.json (see lc generate_embeddings_data)."""
    return [str(v) for v in sage_eval(printed)]
