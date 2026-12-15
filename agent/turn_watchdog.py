"""Per-turn, single event-loop watchdog. Never starts, retries or bills a turn."""

import hashlib
import logging
import math
import time
from collections import OrderedDict
from collections.abc import Callable


class TurnWatchdog:
    """Consume normalized events. A warning is advisory; a stop is irreversible.

    Tools must supply stable call IDs. Failure evidence must identify both the
    operation and its error, not just an exit code. Only a digest is retained.
    Tool counts are observed starts, not a spending reservation or a price.
    """

    def __init__(self, *, warn: Callable[[str], None], idle: float = 300,
                 soft: float = 1800, clock: Callable[[], float] = time.monotonic,
                 max_tools: int | None = None, idle_stop: bool = True,
                 liveness_probe: Callable[[], tuple[bool, str]] | None = None):
        if not all(math.isfinite(t) and t > 0 for t in (idle, soft)):
            raise ValueError('watchdog intervals must be positive and finite')
        if max_tools is not None and max_tools < 1:
            raise ValueError('max_tools must be positive')
        self._warn, self._clock = warn, clock
        self._idle, self._soft = idle, soft
        self._idle_stop = idle_stop
        self._liveness_probe = liveness_probe
        self._start = self.last_activity = clock()
        self.last_progress: float | None = None
        self._soft_sent = self._idle_sent = False
        self._next_probe_at: float | None = None
        self._stop: str | None = None
        self._calls: OrderedDict[str, str] = OrderedDict()
        self._failure = None
        self._repeats = 0
        self._max_tools, self._started = max_tools, 0

    def set_liveness_probe(self, probe: Callable[[], tuple[bool, str]] | None) -> None:
        self._liveness_probe = probe

    def _notify(self, message: str) -> None:
        try:
            self._warn('[watchdog] ' + message)
        except Exception:
            logging.getLogger(__name__).exception('Watchdog warning delivery failed')

    def observe(self, kind: str, identity: str = '', status: str = '', evidence: str = '') -> None:
        if self._stop:
            return
        if kind == 'text':  # adapters filter empty chunks; do not retain model output
            self.last_activity = self._clock()
            self._idle_sent = False
            self._next_probe_at = None
            return
        if kind not in ('tool', 'success', 'failure') or not identity:
            return
        previous = self._calls.get(identity)
        state = kind if kind != 'tool' else 'tool:' + status
        if previous in ('success', 'failure', state):
            return
        if previous is None:
            self._started += 1
            if self._max_tools is not None and self._started > self._max_tools:
                self._stop = 'tool budget exceeded'
                return
        self._calls[identity] = state
        self._calls.move_to_end(identity)
        if len(self._calls) > 1024:
            self._calls.popitem(last=False)
        self.last_activity = self._clock()
        self._idle_sent = False
        self._next_probe_at = None
        if kind == 'success':
            self.last_progress = self.last_activity
            self._failure, self._repeats = None, 0
        elif kind == 'failure':
            if not evidence:
                self._failure, self._repeats = None, 0
                return
            digest = hashlib.sha256(str(evidence).encode()).digest()
            self._repeats = self._repeats + 1 if digest == self._failure else 1
            self._failure = digest
            if self._repeats == 2:
                self._notify('Repeated tool failure twice without a successful tool result')
            elif self._repeats >= 3:
                self._stop = 'repeated tool failure without progress'

    def check(self) -> str | None:
        if self._stop:
            return self._stop
        now = self._clock()
        quiet = now - self.last_activity
        running = any(s in ('tool:in_progress', 'tool:running') for s in self._calls.values())
        if quiet >= self._idle * (2 if running else 1):
            if self._liveness_probe is not None:
                if self._next_probe_at is None or now >= self._next_probe_at:
                    self._next_probe_at = now + self._idle
                    try:
                        alive, detail = self._liveness_probe()
                    except Exception as exc:
                        logging.getLogger(__name__).exception('Watchdog liveness probe raised')
                        alive, detail = False, f'liveness probe raised: {exc}'
                    if not alive:
                        self._stop = f'healthcheck failed after {quiet:g}s without activity: {detail}'
                        return self._stop
                    self._idle_sent = True
                    self._notify(f'No activity for {quiet:.0f}s; alive ({detail}); continuing')
            elif self._idle_stop:
                self._stop = f'idle timeout after {quiet:g}s without activity'
                return self._stop
            elif self._next_probe_at is None or now >= self._next_probe_at:
                self._next_probe_at = now + self._idle
                self._idle_sent = True
                self._notify(f'No activity for {quiet:.0f}s; in-flight tool: {running}; continuing')
        if not self._idle_sent and quiet >= self._idle * 0.6:
            self._idle_sent = True
            self._notify(f'No activity for {quiet:.0f}s; in-flight tool: {running}')
        if not self._soft_sent and now - self._start >= self._soft:
            self._soft_sent = True
            self._notify(f'Running {now - self._start:.0f}s; {self._started} tools observed; continuing')
        return None
