"""Stage timings for a chat request without user or provider payloads."""
from contextlib import contextmanager
from contextvars import ContextVar
from datetime import datetime, timezone
import logging
import sys
from time import monotonic

try:
    import resource
except ImportError:
    resource = None


REQUEST_ID = ContextVar("chat_request_id", default=None)
LOG = logging.getLogger("lyon.chat")
LOG.setLevel(logging.INFO)
if not LOG.handlers:
    LOG.addHandler(logging.StreamHandler())
LOG.propagate = False


def event(stage, name, *, category="-", fallback=False, duration=0):
    request_id = REQUEST_ID.get()
    if request_id is None:
        return
    peak_mib = "-"
    if resource is not None:
        peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        peak_mib = f"{peak / (1024**2 if sys.platform == 'darwin' else 1024):.1f}"
    LOG.info("chat request_id=%s stage=%s event=%s at=%s duration_s=%.3f exception=%s fallback=%s peak_rss_mib=%s",
             request_id, stage, name, datetime.now(timezone.utc).isoformat(),
             duration, category, fallback, peak_mib)


@contextmanager
def request_context(request_id):
    token = REQUEST_ID.set(request_id)
    try:
        yield
    finally:
        REQUEST_ID.reset(token)


@contextmanager
def stage(name):
    started = monotonic()
    event(name, "start")
    category = "-"
    try:
        yield
    except BaseException as exc:
        category = type(exc).__name__
        raise
    finally:
        event(name, "end", category=category, duration=monotonic() - started)
