r"""
One typed configuration object.

:class:`Settings` replaces the three ``config.ini`` readers (``darmonpoints.py``, ``findcurve.py``,
``padicperiods.py``; also ``plectic.py``) and the environment switches. It is immutable and there is no global
instance: build one with :meth:`Settings.load` and pass it on. Later work packages add their settings as new
fields (sections are frozen dataclasses with defaults).

Precedence (later wins): defaults, configuration file (only if a path is given: nothing is read from the current
directory), environment variables, keyword overrides.

EXAMPLES::

    sage: from darmonpoints.core.config import Settings
    sage: s = Settings.load(env={})
    sage: s.threads, s.forbid_magma, s.methods.up_method, s.recognition_method
    (None, False, 'naive', 'new')
    sage: s = Settings.load(env={"DARMONPOINTS_NUM_THREADS": "4", "DARMONPOINTS_FORBID_MAGMA": "1"})
    sage: s.threads, s.forbid_magma, s.num_threads()
    (4, True, 4)
    sage: s.replace(threads=2).threads
    2
"""

import ast
import configparser
import os
from dataclasses import dataclass, field, fields, is_dataclass, replace

__all__ = [
    "Settings",
    "PrecisionSettings",
    "MethodSettings",
    "PathSettings",
    "RuntimeSettings",
    "PointSettings",
    "CurveSearchSettings",
    "QalgSettings",
    "INI_KEYS",
    "DROPPED_INI_KEYS",
    "ENV_VARIABLES",
    "DROPPED_ENV_VARIABLES",
]


def _check(name, value, allowed):
    if value not in allowed:
        raise ValueError("unknown %s %r; expected one of %s" % (name, value, allowed))


@dataclass(frozen=True)
class PrecisionSettings:
    # moments from which the fast pairing is used (integrals._FAST_PAIRING_MIN_PREC)
    fast_pairing_min_prec: int = 150


@dataclass(frozen=True)
class MethodSettings:
    up_method: str = "naive"
    use_ps_dists: object = None  # None: only if needed
    use_shapiro: bool = False
    parallelize: bool = False
    sign_at_infinity: int = 1
    lindep_generators: str = "expanded"

    def __post_init__(self):
        _check("up_method", self.up_method, ("naive", "bigmatrix"))
        _check("sign_at_infinity", self.sign_at_infinity, (1, -1, 0))  # 0: plus + minus parts
        _check("lindep_generators", self.lindep_generators, ("expanded", "compact"))


@dataclass(frozen=True)
class PathSettings:
    outfile: object = None  # None: a name built from the input data
    read_from: object = None  # "work", a directory, or None (the datasets)


@dataclass(frozen=True)
class RuntimeSettings:
    progress_bar: bool = True
    ncpus: object = None  # worker processes; None: all
    pari_stack_gb: object = None


@dataclass(frozen=True)
class PointSettings:
    idx_orientation: object = None
    idx_embedding: int = 0
    algorithm: object = None
    quaternionic: object = None
    cohomological: object = True


@dataclass(frozen=True)
class CurveSearchSettings:
    grouptype: object = None
    hecke_bound: int = 3
    timeout: int = 0
    check_conductor: bool = True


@dataclass(frozen=True)
class QalgSettings:
    r"""
    Constants of the searches in quaternion orders (:mod:`darmonpoints.qalg`), formerly hard-coded in quatorder.py.

    - ``qfminim_prec``: bits of the real Gram matrices handed to PARI ``qfminim`` / ``qfcvp`` (was ``prec=200``)
    - ``growth``: factor by which a search bound is enlarged (was 1.5)
    - ``max_enlargements``: enlargements of the bound before giving up, element of norm / with minimal polynomial
      (was ``max_tries=40``); ``search_max_enlargements`` for searches with a test (was 30)
    - ``initial_count`` / ``max_count``: batch sizes of short vectors asked from ``qfminim`` (were 2000 / 500000)
    - ``cvp_scale_bits`` / ``cvp_max_count``: exact Gram matrices for ``qfcvp`` are rounded at ``2^cvp_scale_bits``
      (was 40); at most ``cvp_max_count`` vectors per call (was 20000)
    - ``rnfisnorm_flag``: the ``flag`` of PARI ``rnfisnorm`` (was 100: primes up to 100 added to S)
    - ``principalization_max_z`` / ``principalization_max_bound`` / ``principalization_tries``: the small values
      tried for one coordinate of `\sqrt{d}`, over `\QQ` / over number fields, and the enlargements of the
      principalization search (were 50, 12, 60)
    - ``normalizer_timeout``: seconds for Rickards' ``afuchfindoneelt`` (was 60)
    - ``seed``: seed of PARI's random generator for the random choices (Eichler orders); recorded on the results
    """

    qfminim_prec: int = 200
    growth: float = 1.5
    max_enlargements: int = 40
    search_max_enlargements: int = 30
    initial_count: int = 2000
    max_count: int = 500000
    cvp_scale_bits: int = 40
    cvp_max_count: int = 20000
    rnfisnorm_flag: int = 100
    principalization_max_z: int = 50
    principalization_max_bound: int = 12
    principalization_tries: int = 60
    normalizer_timeout: int = 60
    seed: int = 1

    def __post_init__(self):
        if not self.growth > 1:
            raise ValueError("qalg growth must be > 1, not %r" % (self.growth,))
        for name in ("qfminim_prec", "max_enlargements", "initial_count", "max_count", "cvp_scale_bits"):
            if int(getattr(self, name)) < 1:
                raise ValueError("qalg %s must be positive" % name)


# (section of config.ini, key) -> (Settings section, field)
INI_KEYS = {
    "outfile": ("paths", "outfile"),
    "use_ps_dists": ("methods", "use_ps_dists"),
    "use_shapiro": ("methods", "use_shapiro"),
    "parallelize": ("methods", "parallelize"),
    "up_method": ("methods", "up_method"),
    "sign_at_infinity": ("methods", "sign_at_infinity"),
    "progress_bar": ("runtime", "progress_bar"),
    "idx_orientation": ("point", "idx_orientation"),
    "idx_embedding": ("point", "idx_embedding"),
    "algorithm": ("point", "algorithm"),
    "quaternionic": ("point", "quaternionic"),
    "cohomological": ("point", "cohomological"),
    "grouptype": ("curves", "grouptype"),
    "hecke_bound": ("curves", "hecke_bound"),
    "timeout": ("curves", "timeout"),
    "check_conductor": ("curves", "check_conductor"),
}
# Magma and the Sage database are gone; page_path was the path of the Magma package
DROPPED_INI_KEYS = frozenset(["use_sage_db", "magma_seed", "use_magma", "page_path"])
INI_SECTIONS = ("General", "DarmonPoint", "FindCurve", "GuessEquation", "Plectic")

# environment variable -> (Settings section or None, field)
ENV_VARIABLES = {
    "DARMONPOINTS_NUM_THREADS": (None, "threads"),
    "DARMONPOINTS_FORBID_MAGMA": (None, "forbid_magma"),
    "DVK_NCPUS": ("runtime", "ncpus"),
    "DVK_PARI_STACK_GB": ("runtime", "pari_stack_gb"),
    "DVK_READ_FROM": ("paths", "read_from"),
}
# not read by the new API; the old modules still read them
DROPPED_ENV_VARIABLES = frozenset(
    [
        "DARMONPOINTS_PAIRING_MERGE",
        "DARMONPOINTS_PAIRING_EDGES",
        "DARMONPOINTS_FAST_PAIRING_MIN_PREC",  # field precision.fast_pairing_min_prec
        "DVK_RECOGNITION",  # field recognition_method
        "DVK_LINDEP_GENERATORS",  # field methods.lindep_generators
    ]
)


def _from_env(name, value):
    if name == "DARMONPOINTS_FORBID_MAGMA":
        return value not in ("", "0")
    if value == "":
        return None  # unset
    if name == "DARMONPOINTS_NUM_THREADS":
        return max(1, int(value))
    if name == "DVK_NCPUS":
        return int(value)
    if name == "DVK_PARI_STACK_GB":
        return float(value)
    return value


def read_ini(path, command=None):
    r"""
    The kept keys of a ``config.ini`` file, as ``{(section, field): value}``. Values are Python literals
    (parsed with ``ast.literal_eval``, never evaluated). Unknown keys and unreadable values raise ValueError.

    With ``command`` (``"DarmonPoint"``, ``"FindCurve"``, ``"GuessEquation"`` or ``"Plectic"``), read
    ``General`` and then that section, as the old readers do. Without it, read all the sections, and raise
    ValueError if two of the command sections give different values to a key.

    EXAMPLES::

        sage: from darmonpoints.core.config import read_ini
        sage: import os, darmonpoints
        sage: path = os.path.join(os.path.dirname(darmonpoints.__file__), "config.ini")
        sage: read_ini(path, "FindCurve")[("curves", "hecke_bound")]
        3
    """
    if command is not None and command not in INI_SECTIONS:
        raise ValueError("unknown configuration section %r" % command)
    parser = configparser.ConfigParser()
    with open(path) as f:
        parser.read_file(f)
    ans = {}
    seen = {}  # key -> value given by a command section
    for section in INI_SECTIONS if command is None else dict.fromkeys(["General", command]):
        if not parser.has_section(section):
            continue
        for key in parser.options(section):
            if key in DROPPED_INI_KEYS:
                continue
            if key not in INI_KEYS:
                raise ValueError("unknown configuration key %r in section %r" % (key, section))
            raw = parser.get(section, key)
            try:
                value = ast.literal_eval(raw)
            except (SyntaxError, ValueError):
                raise ValueError("value of %r is not a Python literal: %r" % (key, raw))
            if command is None and section != "General":
                if key in seen and seen[key] != value:
                    raise ValueError("sections disagree on %r: give the command" % key)
                seen[key] = value
            ans[INI_KEYS[key]] = value
    return ans


@dataclass(frozen=True)
class Settings:
    threads: object = None  # None: all available cores
    forbid_magma: bool = False
    recognition_method: str = "new"
    precision: PrecisionSettings = field(default_factory=PrecisionSettings)
    methods: MethodSettings = field(default_factory=MethodSettings)
    paths: PathSettings = field(default_factory=PathSettings)
    runtime: RuntimeSettings = field(default_factory=RuntimeSettings)
    point: PointSettings = field(default_factory=PointSettings)
    curves: CurveSearchSettings = field(default_factory=CurveSearchSettings)
    qalg: QalgSettings = field(default_factory=QalgSettings)

    def __post_init__(self):
        _check("recognition_method", self.recognition_method, ("new", "legacy"))

    @classmethod
    def load(cls, config_file=None, env=None, command=None, **overrides):
        r"""
        The settings from the optional ``config_file`` (see :func:`read_ini` for ``command``), the environment
        ``env`` (default ``os.environ``) and the ``overrides`` (see :meth:`replace`).
        """
        env = os.environ if env is None else env
        changes = {}
        if config_file is not None:
            changes.update(read_ini(config_file, command))
        for name, target in ENV_VARIABLES.items():
            if name in env:
                value = _from_env(name, env[name])
                if value is not None:
                    changes[target] = value
        sections = {}
        top = {}
        for (section, key), value in changes.items():
            if section is None:
                top[key] = value
            else:
                sections.setdefault(section, {})[key] = value
        ans = cls()
        for section, values in sections.items():
            top[section] = replace(getattr(ans, section), **values)
        return replace(ans, **top).replace(**overrides)

    def replace(self, **changes):
        r"""
        A copy with some fields changed. A section can be given as an object or as a dictionary of its fields.

        EXAMPLES::

            sage: from darmonpoints.core.config import Settings
            sage: Settings().replace(methods={"use_shapiro": True}).methods.use_shapiro
            True
            sage: Settings().replace(nonsense=1)
            Traceback (most recent call last):
            ...
            TypeError: unknown setting 'nonsense'
            sage: Settings().replace(recognition_method="nonsense")
            Traceback (most recent call last):
            ...
            ValueError: unknown recognition_method 'nonsense'; expected one of ('new', 'legacy')
            sage: Settings().replace(methods={"up_method": 17})
            Traceback (most recent call last):
            ...
            ValueError: unknown up_method 17; expected one of ('naive', 'bigmatrix')
        """
        names = {f.name for f in fields(self)}
        for key, value in list(changes.items()):
            if key not in names:
                raise TypeError("unknown setting %r" % key)
            old = getattr(self, key)
            if is_dataclass(old) and isinstance(value, dict):
                changes[key] = replace(old, **value)
        return replace(self, **changes)

    def num_threads(self):
        r"""
        The number of threads to use: ``threads``, or the number of available cores.

        EXAMPLES::

            sage: from darmonpoints.core.config import Settings
            sage: Settings(threads=3).num_threads()
            3
            sage: Settings().num_threads() >= 1
            True
        """
        if self.threads is not None:
            return max(1, int(self.threads))
        try:
            return len(os.sched_getaffinity(0))
        except AttributeError:
            return os.cpu_count() or 1
