"""Helpers of the WP 2a2 part ii tests: Magma-free groups built by PARI ("layout B"), the OLD group next to the NEW one.

PARI's random generator is global. Two things in the old constructor are random: ``alginit`` (the basis of the maximal
order) and Rickards' ``afuchinit`` (the signs of the generators). So the pair is built as follows (the same recipe for
every group):

1. ``pari.setrand(seed)``, then the old group (its ``alginit`` is the first random call);
2. the state of PARI's generator at the moment of each old ``afuchinit`` call is recorded (``AfuchStates``);
3. the new algebra is built with the same seed (same ``alginit``), the new order has the matrix ``old._O_mat``, and the
   new group is built with ``seed=<recorded state>`` (``setrand`` for the call): the same random choices.
"""
import os
import random
import select
import signal
import sys
import time

import sage.all  # noqa: F401
from sage.all import QQ, QuadraticField, ZZ, polygen, pari

from ._helpers import count, dump_counts, outcome, rng, same_outcome, seed_of, timed  # noqa: F401

_CACHE = {}


class AfuchStates:
    """Context manager: records ``pari.getrand()`` before every ``afuchinit`` call of the OLD ``quatorder``."""

    def __enter__(self):
        from darmonpoints import quatorder

        self.states = []
        self.module = quatorder
        self.orig = quatorder.afuchinit
        states = self.states
        orig = self.orig

        def wrapped(*a, **k):
            states.append(pari.getrand())
            return orig(*a, **k)

        quatorder.afuchinit = wrapped
        return self

    def __exit__(self, *exc):
        self.module.afuchinit = self.orig
        return False


def new_group_like(old, state=None, cls=None, **kw):
    """The NEW group of the old group ``old`` (same algebra, same order matrix, same random state of afuch)."""
    from darmonpoints.groups.fuchsian import FuchsianGroup, NFQuaternionGroup
    from darmonpoints.qalg.algebra import QuaternionAlgebra
    from darmonpoints.qalg.orders import Order

    a, b = old.B.invariants()
    QA = kw.pop("QA", None)
    if QA is None:
        QA = QuaternionAlgebra(old.F, a, b, seed=kw.pop("seed", 3))
    O = Order(QA, old._O_mat, level=old.level)
    if cls is None:
        cls = FuchsianGroup if old.F is QQ else NFQuaternionGroup
    return cls.from_order(O, grouptype=old._grouptype, seed=state, **kw)


def new_group_matching(old, states, **kw):
    """The new group of ``old`` when several ``afuchinit`` calls (states) happened during the construction (a
    ``BigArithGroup`` builds more than one group): the first recorded state that gives the same generators."""
    last = None
    for state in states:
        new = new_group_like(old, state, **kw)
        if same_list(old.Ugens, new.Ugens) and same_list(old.gquats[1:], new.gquats[1:]):
            return new
        last = new
    raise AssertionError("no recorded afuch state reproduces the generators of %r (%d states)" % (old, len(states)))


def old_new(D, N, seed=3, grouptype="PSL2", presentation=True, **kw):
    """(old, new) groups over QQ for the Eichler order of discriminant D and level N."""
    from darmonpoints.arithgroup import ArithGroup_rationalquaternion

    with AfuchStates() as st:
        pari.setrand(seed)
        old = ArithGroup_rationalquaternion(D, N, magma=None, grouptype=grouptype, compute_presentation=presentation, **kw)
    state = st.states[0] if st.states else None
    new = new_group_like(old, state, seed=seed, compute_presentation=presentation, **{k: v for k, v in kw.items() if k == "bitprec"})
    return old, new


QQ_ORDERS = [(6, 1), (6, 5), (10, 3), (14, 1), (6, 7), (10, 9), (14, 5), (15, 2), (6, 25), (22, 1)]


def qq_pairs():
    """[((D, N), old, new)] for QQ_ORDERS (built once per process)."""
    if "qq" not in _CACHE:
        out = []
        for D, N in QQ_ORDERS:
            old, new = old_new(D, N)
            out.append(((D, N), old, new))
        _CACHE["qq"] = out
    return _CACHE["qq"]


NF_SPECS = []  # filled by nf_specs()


def nf_specs():
    """[(label, F, a, b, level)]: algebras over totally real quadratic fields split at exactly one real place."""
    x = polygen(QQ)
    out = []
    F5 = QuadraticField(5, "r")
    r = F5.gen()
    out.append(("Q(sqrt5) (r,-1) N=1", F5, r, F5(-1), F5.ideal(1)))
    out.append(("Q(sqrt5) (r,-1) N=3", F5, r, F5(-1), F5.ideal(3)))
    out.append(("Q(sqrt5) (-1,r) N=1", F5, F5(-1), r, F5.ideal(1)))
    F2 = QuadraticField(2, "s")
    s = F2.gen()
    out.append(("Q(sqrt2) (1+s,-1) N=1", F2, 1 + s, F2(-1), F2.ideal(1)))
    out.append(("Q(sqrt2) (1+s,-1) N=(3)", F2, 1 + s, F2(-1), F2.ideal(3)))
    return out


def nf_pairs(compute_presentation=True):
    """[(label, old, new)] over number fields (old ``ArithGroup_nf_fuchsian``), built once."""
    key = ("nf", compute_presentation)
    if key not in _CACHE:
        from darmonpoints.arithgroup import ArithGroup_nf_fuchsian

        out = []
        for label, F, a, b, N in nf_specs():
            try:
                with AfuchStates() as st:
                    pari.setrand(3)
                    old = ArithGroup_nf_fuchsian(F, a, b, N, magma=None, compute_presentation=compute_presentation)
            except Exception as e:  # noqa: BLE001
                out.append((label, None, e))
                continue
            state = st.states[0] if st.states else None
            new = new_group_like(old, state, seed=3, compute_presentation=compute_presentation)
            out.append((label, old, new))
        _CACHE[key] = out
    return _CACHE[key]


def random_product(G, r, maxlen=12):
    """A product of 1..maxlen random generators (incl. the generator -1) and inverses (quaternion of norm 1)."""
    U = G.Ugens
    q = G.B.one()
    for _ in range(r.randint(1, maxlen)):
        i = r.randrange(len(U))
        q = q * (U[i] if r.random() < 0.5 else U[i] ** -1)
    return q


def same_quaternion(tc, a, b, msg=""):
    tc.assertEqual(a.parent(), b.parent(), msg)
    tc.assertEqual(list(a), list(b), msg)


def same_list(a, b):
    return [list(x) for x in a] == [list(x) for x in b]


TRIAL_GRACE = 60


def with_alarm(seconds, f, *args, **kwargs):
    """('ok', value) / ('err', class) / ('timeout', None): the call under a cysignals alarm, which also stops PARI.

    An alarm that interrupts a PARI computation can leave PARI in a state in which a later, unrelated call segfaults
    (seen with ``qfminim`` after interrupting the old ``compute_quadratic_embedding``). So the call is first tried in a
    forked child, which is the only process that is ever interrupted; a call that finishes there is repeated here (same
    random state, so the same result). A child that dies before the alarm time is an error. ``f`` must not have effects outside the process; a keyword ``outfile`` is
    replaced by ``os.devnull`` in the trial.
    """
    trial = dict(kwargs)
    if "outfile" in trial:
        trial["outfile"] = os.devnull
    start = time.monotonic()
    status = _trial_in_child(seconds, f, args, trial)
    if status not in ("ok", "err", "timeout") and time.monotonic() - start >= seconds:
        status = "timeout"  # the interrupt itself can crash the computation (seen with the same old call)
    if status == "timeout":
        return ("timeout", None)
    if status not in ("ok", "err"):
        raise AssertionError("the trial of %r in a child process died (%r)" % (f, status))
    # the margin only guards against a hang: an interrupt here would damage this process, so it is an error
    result = _alarmed(10 * seconds + 60, f, args, kwargs)
    if result[0] == "timeout":
        raise AssertionError("%r finished in the trial but not here" % (f,))
    return result


def _alarmed(seconds, f, args, kwargs):
    from cysignals.alarm import AlarmInterrupt, alarm, cancel_alarm
    from cysignals.signals import init_cysignals

    init_cysignals()  # other test helpers install Python-level SIGALRM handlers and leave SIG_DFL behind
    try:
        alarm(seconds)
        try:
            return ("ok", f(*args, **kwargs))
        finally:
            cancel_alarm()
    except AlarmInterrupt:
        return ("timeout", None)
    except Exception as e:  # noqa: BLE001
        return ("err", type(e))


def _trial_in_child(seconds, f, args, kwargs):
    """'ok' / 'err' / 'timeout' of ``_alarmed`` run in a forked child; anything else: the child died. A child that is
    still busy ``TRIAL_GRACE`` seconds after the alarm time (an interrupt can also leave it deadlocked) is killed.

    The child drops the parent's pexpect interfaces (``gp``, used by the old code): sharing their pipes would break the
    parent's session. It starts its own and quits them before leaving.
    """
    from sage.interfaces.quit import expect_objects, invalidate_all

    sys.stdout.flush()
    sys.stderr.flush()
    rfd, wfd = os.pipe()
    pid = os.fork()
    if pid == 0:
        status = b"died"
        try:
            os.close(rfd)
            invalidate_all()
            for ref in expect_objects:  # Sage keeps gp's variable counter: the new session would index past its vector
                if hasattr(ref(), "_Gp__var_store_len"):
                    ref()._Gp__seq = ref()._Gp__var_store_len = 0
            status = _alarmed(seconds, f, args, kwargs)[0].encode()
        except BaseException as e:  # noqa: BLE001 (e.g. cysignals SignalError)
            status = type(e).__name__.encode()
        finally:
            try:
                os.write(wfd, status)
                os.close(wfd)
                signal.alarm(10)  # default action (termination) if quitting hangs
                signal.signal(signal.SIGALRM, signal.SIG_DFL)
                # not expect_quitall: it also kills every process the parent has spawned
                for ref in expect_objects:
                    if ref() is not None and ref()._expect is not None:
                        ref().quit()
            finally:
                os._exit(0)
    os.close(wfd)
    status = ""
    if select.select([rfd], [], [], seconds + TRIAL_GRACE)[0]:
        status = os.read(rfd, 256).decode()
    else:
        os.kill(pid, signal.SIGKILL)
        status = "hung"
    os.close(rfd)
    os.waitpid(pid, 0)
    return status
