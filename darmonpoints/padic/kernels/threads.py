r"""
The thread count of the kernels: a context object, no module state.

Successor of ``moments._default_num_threads`` / ``set_num_threads`` / ``get_num_threads`` (moments.pyx:76-141), which
kept the count in a module variable. The count comes from :class:`darmonpoints.core.config.Settings` (field
``threads``, environment variable ``DARMONPOINTS_NUM_THREADS``) and is capped at the number of cores available to the
process, so that a process never runs more kernel threads than it may use (the fused code once took all the cores of
a node). The FLINT pool is enlarged by the kernels when needed; ``flint_get_num_threads()`` is never changed.

EXAMPLES::

    sage: from darmonpoints.padic.kernels.threads import KernelContext
    sage: from darmonpoints.core.config import Settings
    sage: KernelContext(3).threads, type(KernelContext(3).threads)
    (3, <class 'int'>)
    sage: KernelContext.from_settings(Settings(threads=2)).threads
    2
    sage: KernelContext.from_settings(Settings(threads=10**6)).threads == KernelContext.available_cores()
    True
    sage: KernelContext.from_env({"DARMONPOINTS_NUM_THREADS": "1"}).threads
    1
    sage: KernelContext(0)
    Traceback (most recent call last):
    ...
    ValueError: the number of threads must be a positive integer, not 0
"""

import operator
import os
from dataclasses import dataclass

__all__ = ["KernelContext"]


@dataclass(frozen=True)
class KernelContext:
    r"""
    The parameters of a kernel call that are not data: the number of threads (counting the caller).
    """

    threads: int = 1

    def __post_init__(self):
        try:
            n = None if isinstance(self.threads, bool) else operator.index(self.threads)
        except TypeError:
            n = None
        if n is None or n < 1:
            raise ValueError("the number of threads must be a positive integer, not %r" % (self.threads,))
        object.__setattr__(self, "threads", int(n))

    @staticmethod
    def available_cores():
        r"""
        The number of cores this process may run on.

        EXAMPLES::

            sage: from darmonpoints.padic.kernels.threads import KernelContext
            sage: KernelContext.available_cores() >= 1
            True
        """
        try:
            return len(os.sched_getaffinity(0))
        except AttributeError:
            return os.cpu_count() or 1

    @classmethod
    def from_settings(cls, settings=None):
        r"""
        The context of ``settings`` (default: ``Settings.load()``, i.e. the environment): ``settings.num_threads()``,
        capped at :meth:`available_cores`.
        """
        if settings is None:
            from darmonpoints.core.config import Settings

            settings = Settings.load()
        return cls(int(max(1, min(settings.num_threads(), cls.available_cores()))))

    @classmethod
    def from_env(cls, env=None):
        r"""
        The context of the settings read from ``env`` (default ``os.environ``) only.
        """
        from darmonpoints.core.config import Settings

        return cls.from_settings(Settings.load(env=os.environ if env is None else env))
