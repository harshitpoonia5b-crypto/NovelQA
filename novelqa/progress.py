"""Progress, stop requests and the API call log, shared by every long step.

The window runs each action in a worker process and listens: report() sends "stage, done of total" for the
progress bar, and the Stop button sets the stop event that check() and wait() look at. On the command line
nothing listens, so report() does nothing and Ctrl+C stops as usual.

A stop is graceful: no new AI request is sent, requests already on their way finish (their answers are
cached, so nothing paid for is lost) and the step ends with Stopped. Pressing Stop again ends the worker at
once.
"""
from __future__ import annotations

import sys
import threading
import time

STOP_MESSAGE = "Stopped by you. Answers received so far are cached, so running again continues from here."


class Stopped(RuntimeError):
    """The user pressed Stop."""

    def __init__(self, message: str = STOP_MESSAGE):
        super().__init__(message)


_stop = threading.Event()        # the app's worker process swaps in a multiprocessing.Event
_sink = None                     # callable(stage, done, total) or None
_last = {"t": 0.0, "stage": None}
_lock = threading.Lock()
_local = threading.local()
_calls = {"n": 0}
call_log = True                  # one log line per API call (--ai-log calls); False: only problems


def install(stop_event=None, sink=None) -> None:
    global _stop, _sink
    if stop_event is not None:
        _stop = stop_event
    _sink = sink


def reset() -> None:
    """Start of a run: forget an earlier stop (the command line can be called repeatedly, e.g. by tests)."""
    if isinstance(_stop, threading.Event):
        _stop.clear()
    _calls["n"] = 0


def stop_requested() -> bool:
    return _stop.is_set()


def check() -> None:
    if _stop.is_set():
        raise Stopped()


def wait(seconds: float) -> None:
    """Sleep, but wake up (and raise Stopped) as soon as Stop is pressed."""
    if _stop.wait(max(0.0, seconds)):
        raise Stopped()


def report(stage: str, done: int = 0, total: int = 0) -> None:
    """Progress of a step: `done` of `total` (total 0: no count, the bar just moves)."""
    if _sink is None:
        return
    now = time.monotonic()
    with _lock:
        if stage == _last["stage"] and done < total and now - _last["t"] < 0.3:
            return                                   # at most ~3 updates a second
        _last.update(t=now, stage=stage)
    try:
        _sink(stage, done, total)
    except Exception:                                # the window went away: never break the run
        pass


# ---- API call log

def set_label(text: str) -> None:
    """What the requests made from this thread are about (e.g. "ch 12 ¶40–52"), for the call log."""
    _local.label = text


def label() -> str:
    return getattr(_local, "label", "")


def next_call() -> int:
    with _lock:
        _calls["n"] += 1
        return _calls["n"]


def log_call(n: int, status: str, model: str, what: str = "", seconds: float | None = None,
             tokens: tuple[int, int] | None = None, note: str = "", problem: bool = False) -> None:
    """One line per API call: '  API #12 ok 4.1s · review · ch 3 ¶10–22 · gpt-5 · 2,104→512 tokens'."""
    if not (call_log or problem):
        return
    parts = [f"API #{n} {status}" + (f" {seconds:.1f}s" if seconds is not None else "")]
    parts += [p for p in (what, label(), model) if p]
    if tokens and (tokens[0] or tokens[1]):
        parts.append(f"{tokens[0]:,}→{tokens[1]:,} tokens")
    if note:
        parts.append(note)
    print("  " + " · ".join(parts), file=sys.stderr, flush=True)
