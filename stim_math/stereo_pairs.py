import numpy as np

from stim_math.stereo_envelope import StereoEnvelope


class StereoPairs:
    """
    Use four electrodes like the two channels of a stereostim box:
    electrodes A and B are the left channel, C and D are the right channel.

    Or like two channels that share an electrode: A is left, B is right and the current
    of both returns through C. The phase between the channels determines if they add up
    or cancel out in C. D is not used.

    The device only interprets electrode intensities relative to the strongest electrode.
    So the levels are split in a position (the ratio between left and right)
    and a volume (the level of the strongest side).
    """
    # part of the time that a side needs to fade in or out when alternating
    ALTERNATE_FADE = 0.15

    # prevents a sudden start when the source changes while the signal is running
    FADE_IN_SECONDS = 2.0

    def __init__(self):
        self.envelope: StereoEnvelope | None = None     # None: constant level
        self.muted = False      # no output, used while there is no usable file
        self._fade_in_time = -float('inf')
        self.shared = False     # use a shared electrode
        self.swap = False       # AB is the right channel of the file, CD the left
        self.balance = 0.0      # -1: only left, 0: equal, 1: only right
        self.alternate = False
        self.alternate_frequency = 5.0  # Hz

        self._speed = 1.0
        self._start_time = 0.0
        self._start_position = 0.0
        self._last_position = (1.0, 1.0, 1.0, 1.0)

    def set_source(self, envelope: StereoEnvelope | None, at_time: float):
        """Fade in the new source, starting from the beginning"""
        self.envelope = envelope
        self.restart(at_time)
        self._fade_in_time = at_time
        self.muted = False

    def set_shared(self, shared: bool, at_time: float):
        if shared != self.shared:
            self.shared = shared
            self._fade_in_time = at_time    # the current takes a different path

    def restart(self, at_time: float):
        """Start from the beginning of the file"""
        self._start_time = at_time
        self._start_position = 0.0

    def set_speed(self, speed: float, at_time: float):
        self._start_position = self.position(at_time)
        self._start_time = at_time
        self._speed = max(0.0, speed)

    def position(self, at_time: float) -> float:
        return self._start_position + (at_time - self._start_time) * self._speed

    def levels(self, at_time: float) -> tuple[float, float]:
        """Level of the left (AB) and right (CD) side, [0, 1]"""
        if self.muted:
            return 0.0, 0.0

        fade_in = np.clip((at_time - self._fade_in_time) / self.FADE_IN_SECONDS, 0, 1)
        left = fade_in * min(1.0, 1 - self.balance)
        right = fade_in * min(1.0, 1 + self.balance)

        if self.envelope is not None:
            envelope_left, envelope_right = self.envelope.levels(self.position(at_time))
            if self.swap:
                envelope_left, envelope_right = envelope_right, envelope_left
            left *= envelope_left
            right *= envelope_right

        if self.alternate:
            phase = (at_time - self._start_time) * self.alternate_frequency % 1
            fade = self.ALTERNATE_FADE
            left *= np.interp(phase, [0, fade, .5 - fade, .5, 1], [0, 1, 1, 0, 0])
            right *= np.interp(phase, [0, .5, .5 + fade, 1 - fade, 1], [0, 0, 1, 1, 0])

        return float(np.clip(left, 0, 1)), float(np.clip(right, 0, 1))

    def output(self, at_time: float) -> tuple[tuple[float, float, float, float], float]:
        """Returns the intensity of electrode A, B, C, D and the volume, all [0, 1]"""
        left, right = self.levels(at_time)
        if self.shared:
            phase = self.envelope.phase_at(self.position(at_time)) if self.envelope else np.pi / 2
            common = float(abs(left + right * np.exp(1j * phase)))
            # the shared electrode gets up to twice the current of the others
            electrodes = (left / 2, right / 2, common / 2, 0.0)
        else:
            electrodes = (left, left, right, right)
        volume = max(electrodes)
        if volume > 0.001:
            self._last_position = tuple(x / volume for x in electrodes)
        else:
            volume = 0.0
        return self._last_position, volume
