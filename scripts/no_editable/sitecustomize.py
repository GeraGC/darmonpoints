# Put this directory first on PYTHONPATH to ignore an editable install of darmonpoints: its meta-path finder also
# answers for submodules missing from the tree being tested (e.g. an extension that was not built), which would
# silently load them from that other checkout. Other editable installs (level-computations) are kept.
import sys


def _darmonpoints_editable(f):
    return getattr(f, "__module__", "").startswith("__editable___darmonpoints_")


sys.meta_path[:] = [f for f in sys.meta_path if not _darmonpoints_editable(f)]
sys.path_hooks[:] = [h for h in sys.path_hooks if not _darmonpoints_editable(h)]
