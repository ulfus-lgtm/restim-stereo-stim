"""Helpers for FOCStimProtoDevice. All times are in seconds, from time.monotonic()"""
from collections import deque

import numpy as np


class Connection:
    """
    Keeps track of the updates that the device did not confirm yet. The device confirms every message, in order.
    """
    HISTORY_SECONDS = 3

    def __init__(self):
        self.last_update = 0
        self.unanswered = {}    # update -> number of messages
        self.delays = deque()   # (time, delay)

    def new_update(self) -> int:
        self.last_update += 1
        return self.last_update

    def message_sent(self, update: int):
        self.unanswered[update] = self.unanswered.get(update, 0) + 1

    def message_answered(self, update: int, sent_at: float, now: float):
        self.unanswered[update] -= 1
        if self.unanswered[update] == 0:
            del self.unanswered[update]
            self.delays.append((now, now - sent_at))
            while self.delays[0][0] < now - self.HISTORY_SECONDS:
                self.delays.popleft()

    def is_confirmed(self, update: int) -> bool:
        """The device has this update, and all updates before it"""
        return all(u > update for u in self.unanswered)

    def jitter(self) -> float:
        """How much later than usual some of the updates arrive"""
        if len(self.delays) < 10:
            return 0.0
        median, late = np.percentile([delay for _, delay in self.delays], (50, 90))
        return float(late - median)


class OutputFade:
    """
    Fade out the output to change the waveform, and fade in again. The waveform may only change after the device has
    confirmed that the output is zero, and the output only returns after the device has confirmed the new waveform.
    """
    OUT_SECONDS = 0.15
    IN_SECONDS = 1.0
    SETTLE_SECONDS = 0.1    # the device takes this long at most to reach a value

    def __init__(self, connection: Connection):
        self.connection = connection
        self.state = 'on'           # on -> out -> changed -> in -> on
        self.start = 0.0
        self.start_gain = 1.0
        self.update = None          # must be confirmed before the next state
        self.confirmed_at = None

    def _enter(self, state: str, now: float):
        self.state = state
        self.start = now
        self.update = None
        self.confirmed_at = None

    def fade_out(self, now: float):
        if self.state in ('on', 'in'):
            self.start_gain = self.gain(now)
            self._enter('out', now)
        elif self.state == 'changed':
            self.start_gain = 0.0
            self._enter('out', now)

    def is_silent(self, now: float) -> bool:
        return self.state == 'out' and self._is_settled(now)

    def fade_in(self, now: float):
        """The waveform has changed, and is sent with the next update"""
        if self.state == 'out':
            self._enter('changed', now)

    def gain(self, now: float) -> float:
        if self.state == 'changed' and self._is_settled(now):
            self._enter('in', now)
        if self.state == 'in' and now - self.start >= self.IN_SECONDS:
            self._enter('on', now)

        elapsed = now - self.start
        if self.state == 'out':
            return self.start_gain * max(0.0, 1 - elapsed / self.OUT_SECONDS)
        if self.state == 'changed':
            return 0.0
        if self.state == 'in':
            x = elapsed / self.IN_SECONDS
            return x * x * (3 - 2 * x)
        return 1.0

    def update_sent(self, update: int, gain: float):
        if self.update is None and gain == 0 and self.state in ('out', 'changed'):
            self.update = update

    def _is_settled(self, now: float) -> bool:
        if self.confirmed_at is None and self.update is not None and self.connection.is_confirmed(self.update):
            self.confirmed_at = now
        return self.confirmed_at is not None and now - self.confirmed_at >= self.SETTLE_SECONDS
