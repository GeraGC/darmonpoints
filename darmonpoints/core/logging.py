r"""
One logging channel: messages, progress bars and appending to output files.

The state (verbosity, muting, progress switch, stream) lives in a :class:`Log` object which is passed around;
there is no global logger. Successor of ``util.muted``, ``util.update_progress``, ``util._ProgressBar`` and
``util.fwrite``.

EXAMPLES::

    sage: from darmonpoints.core.logging import Log
    sage: log = Log(verbosity=1)
    sage: log.verbose("shown"); log.verbose("not shown", level=2)
    shown
    sage: with log.muting():
    ....:     log.verbose("muted")
    sage: f = log.muted(lambda x: log.verbose("muted") or x + 1)
    sage: f(1), log.is_muted
    (2, False)
"""

import contextlib
import functools
import sys

__all__ = ["Log", "ProgressBar", "progress_text", "fwrite"]


def progress_text(progress, msg="", barLength=20):
    r"""
    The text of a progress bar (what ``util.update_progress`` writes).

    EXAMPLES::

        sage: from darmonpoints.core.logging import progress_text
        sage: progress_text(float(0.5), "half")
        '\rPercent: [##########----------] 50.00% ( half )'
    """
    if len(msg) > 0:
        msg = "( %s )" % msg
    if isinstance(progress, int):
        progress = float(progress)
    if not isinstance(progress, float):
        progress = 0
    if progress < 0:
        progress = 0
        status = "Halt...%s\r\n" % msg
    elif progress >= 1:
        progress = 1
        status = "Done...%s\r\n" % msg
    else:
        status = msg
    block = int(round(barLength * progress))
    return "\rPercent: [{0}] {1:.2f}% {2}".format(
        "#" * block + "-" * (barLength - block), progress * 100, status
    )


def fwrite(string, outfile, newline=True):
    r"""
    Append ``string`` to the file ``outfile`` (to standard output if it is None).

    EXAMPLES::

        sage: from darmonpoints.core.logging import fwrite
        sage: fwrite("hello", None)
        hello
    """
    if newline:
        string = string + "\n"
    if outfile is None:
        sys.stdout.write(string)
    else:
        with open(outfile, "a") as fout:
            fout.write(string)


class Log:
    r"""
    The logger. ``stream=None`` means the value of ``sys.stdout`` at the time of writing.
    """

    def __init__(self, verbosity=0, progress=True, stream=None):
        self.verbosity = verbosity
        self.show_progress = progress
        self.stream = stream
        self._muted = 0

    @property
    def is_muted(self):
        return self._muted > 0

    def write(self, text):
        r"""
        Write ``text`` to the stream, unless muted.

        EXAMPLES::

            sage: from darmonpoints.core.logging import Log
            sage: Log().write("text")
            text
        """
        if not self.is_muted:
            stream = sys.stdout if self.stream is None else self.stream
            stream.write(text)
            stream.flush()

    def verbose(self, msg, level=1):
        r"""
        Write ``msg`` if ``level`` is at most the verbosity.
        """
        if level <= self.verbosity:
            self.write("%s\n" % msg)

    @contextlib.contextmanager
    def muting(self):
        r"""
        Nothing is written by this logger within the block.
        """
        self._muted += 1
        try:
            yield self
        finally:
            self._muted -= 1

    def muted(self, func):
        r"""
        ``func``, with this logger muted while it runs.
        """

        @functools.wraps(func)
        def ff(*args, **kwargs):
            with self.muting():
                return func(*args, **kwargs)

        return ff

    def update_progress(self, progress, msg="", barLength=20):
        r"""
        Draw a progress bar (see :func:`progress_text`), unless progress is switched off.

        EXAMPLES::

            sage: from darmonpoints.core.logging import Log
            sage: Log().update_progress(float(0.25), "work", barLength=4)
            Percent: [#---] 25.00% ( work )
            sage: Log(progress=False).update_progress(float(0.25))
        """
        if self.show_progress:
            self.write(progress_text(progress, msg, barLength))

    def progress_bar(self, total, msg, show=True):
        return ProgressBar(self, total, msg, show)


class ProgressBar:
    r"""
    A progress bar for a loop of ``total`` steps, which redraws only when the percentage changes. If ``show``
    is ``False``, do nothing.

    EXAMPLES::

        sage: from darmonpoints.core.logging import Log
        sage: bar = Log().progress_bar(3, "Working")
        sage: for _ in range(3):
        ....:     bar.step()
        Percent: [--------------------] 0.00% ( Working (0/3) )
        Percent: [#######-------------] 33.33% ( Working (1/3) )
        Percent: [#############-------] 66.67% ( Working (2/3) )
        sage: bar.done()
        Percent: [####################] 100.00% Done...( Working (3/3) )
    """

    def __init__(self, log, total, msg, show=True):
        self._log = log
        self._total = max(int(total), 1)
        self._msg = msg
        self._show = show
        self._count = 0
        self._shown = -1

    def _draw(self):
        percent = (100 * self._count) // self._total
        if percent != self._shown:
            self._shown = percent
            self._log.update_progress(
                float(self._count) / self._total,
                "%s (%s/%s)" % (self._msg, self._count, self._total),
            )

    def step(self, k=1):
        r"""
        Call at the beginning of each step (or of each group of ``k`` steps).
        """
        if self._show:
            self._draw()
            self._count += k

    def done(self):
        r"""
        Call after the last step.
        """
        if self._show:
            self._count = self._total
            self._draw()
