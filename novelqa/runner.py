"""Runs one action of the window (check, fix, score, humanize ...) in its own process, so Stop can end it.

The worker process runs the command line with the window's arguments and sends back, through a queue, the log
text, ("progress", stage, done, total) and finally ("done", exit code). Stop sets an event the worker looks at
(no new AI requests; requests already sent finish and are cached); "Stop now" ends the process at once.
Where a process cannot be started, the action runs in a thread instead (Stop then only works the gentle way).
"""
from __future__ import annotations

import io
import multiprocessing as mp
import queue
import threading
import traceback
from contextlib import redirect_stderr, redirect_stdout


class _QueueWriter(io.TextIOBase):
    def __init__(self, q):
        self.q = q

    def write(self, s: str) -> int:
        if s:
            self.q.put(s)
        return len(s)

    def flush(self) -> None:
        pass


def _run(args: list[str], q, stop) -> None:
    from . import progress
    progress.install(stop, lambda stage, done, total: q.put(("progress", stage, done, total)))
    rc = 1
    try:
        with redirect_stdout(_QueueWriter(q)), redirect_stderr(_QueueWriter(q)):
            from .cli import main
            rc = main(args)
    except progress.Stopped as e:
        q.put(f"\n{e}\n")
        rc = 130
    except SystemExit as e:
        rc = e.code if isinstance(e.code, int) else 1
    except Exception:                                   # show the error instead of dying silently
        q.put(traceback.format_exc())
    q.put(("done", rc))


class Job:
    """A running action. Read messages with get(); stop() asks it to stop, kill() ends it at once."""

    def __init__(self, args: list[str], use_process: bool = True):
        self.proc = None
        if use_process:
            try:
                ctx = mp.get_context("spawn")
                self.q, self.event = ctx.Queue(), ctx.Event()
                self.proc = ctx.Process(target=_run, args=(list(args), self.q, self.event), daemon=True)
                self.proc.start()
                return
            except Exception:                           # no process possible here: run in a thread
                self.proc = None
        self.q, self.event = queue.Queue(), threading.Event()
        self.thread = threading.Thread(target=_run, args=(list(args), self.q, self.event), daemon=True)
        self.thread.start()

    @property
    def in_process(self) -> bool:
        return self.proc is not None

    def get(self):
        """The next message, or None when there is none right now."""
        try:
            return self.q.get_nowait()
        except (queue.Empty, OSError, EOFError, ValueError):
            return None

    def alive(self) -> bool:
        return self.proc.is_alive() if self.proc is not None else self.thread.is_alive()

    def stop(self) -> None:
        self.event.set()

    def kill(self) -> bool:
        """End the worker at once. False when that is not possible (thread mode)."""
        if self.proc is None:
            return False
        self.proc.terminate()
        self.proc.join(5)
        return True
