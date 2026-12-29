"""Opt-in switch of the golden test layer: run the old callers on the new group classes (WP 2d, test code only).

``GOLDEN_GROUP_CLASS`` = ``old`` or unset (today's behaviour) or ``new`` (switched); any other value raises. Read only
here (``requested``); ``harness.run_item_inprocess`` calls ``install_from_env`` in every item process.

``install`` patches three seams:

- ``darmonpoints.groups.store.load_group`` (the lc loader looks it up at call time) -> ``sgroups.store.load``;
- ``darmonpoints.darmonpoints.BigArithGroup`` and ``darmonpoints.darmonvonk.BigArithGroup`` -> a factory around
  ``sgroups.bigarith.make_big_arith_group``;

and guards the constructors of the old classes (``SwitchLeak``), so that there is no silent fallback. ``SwitchLeak`` and
``SwitchGap`` are ``BaseException`` subclasses: no ``except Exception`` of the old callers swallows them.

``GOLDEN_SWITCH_LOG=<dir>``: one JSON-lines file per item, ``<item>.switch.jsonl``.
"""
import importlib
import json
import os

ENV = "GOLDEN_GROUP_CLASS"
LOG_ENV = "GOLDEN_SWITCH_LOG"


class SwitchError(BaseException):
    pass


class SwitchLeak(SwitchError):
    """An old group class was constructed while the switch is on."""


class SwitchGap(SwitchError):
    """A request the adapter cannot translate."""


_state = {"log": None, "seen": set(), "originals": None}


def requested():
    value = os.environ.get(ENV)
    if value is None or value == "old":
        return "old"
    if value == "new":
        return "new"
    raise ValueError("%s must be 'old', 'new' or unset, not %r" % (ENV, value))


def log(record):
    path = _state["log"]
    if path:
        with open(path, "a") as f:
            f.write(json.dumps(record) + "\n")


def log_once(record):
    key = json.dumps(record, sort_keys=True)
    if key not in _state["seen"]:
        _state["seen"].add(key)
        log(record)


def gap(message):
    log({"event": "gap", "message": message})
    raise SwitchGap(message)


def open_log(item_id):
    d = os.environ.get(LOG_ENV)
    _state["seen"] = set()
    _state["log"] = None
    if d:
        os.makedirs(d, exist_ok=True)
        _state["log"] = os.path.join(d, "%s.switch.jsonl" % item_id)
        open(_state["log"], "w").close()
        log({"event": "installed", "item": item_id})


def install_from_env(item_id):
    """Install the switch if ``GOLDEN_GROUP_CLASS=new`` (a no-op for ``old`` / unset)."""
    if requested() == "new":
        install(item_id)


def _guard(cls):
    orig = cls.__dict__["__init__"]

    def __init__(self, *args, **kwargs):
        name = "%s.%s" % (type(self).__module__, type(self).__qualname__)
        log({"event": "leak", "class": name})
        raise SwitchLeak("old class %s constructed with the switch on" % name)

    cls.__init__ = __init__
    return (cls, orig)


def _guarded_classes():
    from darmonpoints import arithgroup, arithgroup_generic, sarithgroup

    out = [sarithgroup.BigArithGroup_class, arithgroup_generic.ArithGroup_generic]
    for mod in (arithgroup, arithgroup_generic):
        for obj in vars(mod).values():
            if (isinstance(obj, type) and obj.__module__ == mod.__name__ and "__init__" in obj.__dict__
                    and issubclass(obj, arithgroup_generic.ArithGroup_generic) and obj not in out):
                out.append(obj)
    return out


def install(item_id="interactive"):
    open_log(item_id)
    if _state["originals"] is not None:
        return
    from darmonpoints.tests.golden.switch import adapter

    gstore = importlib.import_module("darmonpoints.groups.store")
    dpm = importlib.import_module("darmonpoints.darmonpoints")
    dvm = importlib.import_module("darmonpoints.darmonvonk")
    seams = [(gstore, "load_group", adapter.load_group), (dpm, "BigArithGroup", adapter.BigArithGroup),
             (dvm, "BigArithGroup", adapter.BigArithGroup)]
    originals = {"seams": [(m, n, getattr(m, n)) for m, n, _ in seams],
                 "guards": [_guard(c) for c in _guarded_classes()]}
    for m, n, new in seams:
        setattr(m, n, new)
    _state["originals"] = originals


def uninstall():
    """Undo ``install`` (unit tests only; the item processes never call it)."""
    originals = _state["originals"]
    if originals is None:
        return
    for m, n, old in originals["seams"]:
        setattr(m, n, old)
    for cls, init in originals["guards"]:
        cls.__init__ = init
    _state["originals"] = None
    _state["log"] = None
