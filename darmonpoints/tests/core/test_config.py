import configparser
import os
import random
import tempfile
import unittest

import sage.all  # noqa: F401

import darmonpoints
from darmonpoints.core import config
from darmonpoints.core.config import Settings
from darmonpoints.groups import store
from darmonpoints.moments import _default_num_threads
from darmonpoints.util import config_section_map

INI = os.path.join(os.path.dirname(darmonpoints.__file__), "config.ini")
COMMANDS = ("DarmonPoint", "FindCurve", "GuessEquation", "Plectic")
VALUES = {
    "outfile": ["None", "'out.txt'"], "use_ps_dists": ["None", "True", "False"],
    "use_shapiro": ["True", "False"], "parallelize": ["True", "False"], "up_method": ["'naive'", "'bigmatrix'"],
    "sign_at_infinity": ["1", "-1"], "progress_bar": ["True", "False"], "idx_orientation": ["None", "0", "-1"],
    "idx_embedding": ["0", "1", "3"], "algorithm": ["None", "'darmon_pollack'"],
    "quaternionic": ["None", "True", "False"], "cohomological": ["True", "False"],
    "grouptype": ["None", "'PSL2'"], "hecke_bound": ["3", "7"], "timeout": ["0", "100"],
    "check_conductor": ["True", "False"],
}


def old_reader(path, command):
    parser = configparser.ConfigParser()
    parser.read(path)
    ans = config_section_map(parser, "General")
    ans.update(config_section_map(parser, command))
    return ans


class TestConfig(unittest.TestCase):
    def compare(self, path, command):
        old = old_reader(path, command)
        s = Settings.load(path, env={}, command=command)
        n = 0
        for key, value in old.items():
            if key in config.DROPPED_INI_KEYS:
                continue
            section, name = config.INI_KEYS[key]
            new = getattr(getattr(s, section), name)
            self.assertEqual(new, value, key)
            self.assertEqual(type(new) is bool, type(value) is bool, key)
            n += 1
        return n

    def test_shipped_file(self):
        n = sum(self.compare(INI, c) for c in COMMANDS)
        self.assertEqual(Settings.load(INI, env={}), Settings.load(env={}))
        print("\nconfig.ini: %d (command, key) values equal to the old readers" % n)

    def test_random_files(self):
        rng = random.Random(20261222)
        n = 0
        with tempfile.TemporaryDirectory() as d:
            for i in range(100):
                path = os.path.join(d, "c%d.ini" % i)
                with open(path, "w") as f:
                    for section in ("General",) + COMMANDS:
                        f.write("[%s]\n" % section)
                        for key in rng.sample(sorted(VALUES), rng.randrange(8)):
                            f.write("%s : %s\n" % (key, rng.choice(VALUES[key])))
                n += sum(self.compare(path, c) for c in COMMANDS)
        print("\nrandom ini files: 100 files, %d values equal to the old readers" % n)

    def test_value_checks(self):
        for s in (1, -1, 0):
            self.assertEqual(config.MethodSettings(sign_at_infinity=s).sign_at_infinity, s)
        for kw in ({"sign_at_infinity": 2}, {"lindep_generators": "bogus"}, {"up_method": "bogus"}):
            self.assertRaises(ValueError, config.MethodSettings, **kw)
        for g in ("expanded", "compact"):
            self.assertEqual(config.MethodSettings(lindep_generators=g).lindep_generators, g)

    def test_bad_files(self):
        with tempfile.TemporaryDirectory() as d:
            path = os.path.join(d, "c.ini")
            for text in ("[General]\nnonsense : 1\n", "[General]\noutfile : open('x')\n",
                         "[FindCurve]\ntimeout : 1\n[GuessEquation]\ntimeout : 2\n"):
                with open(path, "w") as f:
                    f.write(text)
                self.assertRaises(ValueError, Settings.load, path, {})
            self.assertRaises(FileNotFoundError, Settings.load, os.path.join(d, "missing"), {})

    def test_environment_equivalence(self):
        rng = random.Random(1)
        values = ["", "0", "1", "2", "8", "64", "-3"] + [str(rng.randrange(-5, 200)) for _ in range(100)]
        saved = {k: os.environ.get(k) for k in ("DARMONPOINTS_NUM_THREADS", store.FORBID_MAGMA_ENV)}
        try:
            for v in values:
                for k in saved:
                    os.environ[k] = v
                s = Settings.load()
                self.assertEqual(s.num_threads(), _default_num_threads(), v)
                self.assertEqual(s.forbid_magma, store.magma_forbidden(), v)
        finally:
            for k, v in saved.items():
                os.environ.pop(k, None)
                if v is not None:
                    os.environ[k] = v
        print("\nenvironment: %d values, threads and forbid_magma equal to the old readers" % len(values))

    def test_other_variables(self):
        s = Settings.load(env={"DVK_NCPUS": "4", "DVK_PARI_STACK_GB": "2.5", "DVK_READ_FROM": "work",
                               "DARMONPOINTS_PAIRING_EDGES": "legacy"})
        self.assertEqual((s.runtime.ncpus, s.runtime.pari_stack_gb, s.paths.read_from), (4, 2.5, "work"))
        self.assertEqual(s.precision.fast_pairing_min_prec, 150)
        self.assertRaises(Exception, setattr, s, "threads", 1)
