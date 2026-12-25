import numpy as np

from stim_math.stereo_envelope import StereoEnvelope
from stim_math.threephase_currents import currents_to_position


class StereoPairs:
    """
    Use four electrodes like the two channels of a stereostim box:
    electrodes A and B are the left channel, C and D are the right channel.

    Or three electrodes like two channels that share an electrode: A is left, B is right
    and the current of both returns through C. The phase between the channels determines
    if they add up or cancel out in C.

    The device only interprets electrode intensities relative to the strongest electrode.
    So the levels are split in a position (the ratio between left and right)
    and a volume (the level of the strongest side).
    """
    # part of the time that a side needs to fade in or out when alternating
    ALTERNATE_FADE = 0.15

    # prevents a sudden start when the source changes while the signal is running
    FADE_IN_SECONDS = 2.0

    # to switch between the smooth and the previous version
    SWITCH_OUT_SECONDS = 0.15
    SWITCH_IN_SECONDS = 1.0

    # only for the smooth version
    CONTROL_GLIDE_SECONDS = 0.06    # time constant when the user changes a control
    SMOOTH_SILENCE = 0.01           # the ratio between both sides is noise below this level

    def __init__(self):
        self.smooth = False     # False: exactly like before the smooth version was added
        self.envelope: StereoEnvelope | None = None     # None: constant level
        self.muted = False      # no output, used while there is no usable file
        self._fade_in_time = -float('inf')
        self._fade_in_seconds = self.FADE_IN_SECONDS
        self._fade_out_time = float('inf')
        self.swap = False       # exchange the channels of the file
        self.balance = 0.0      # -1: only left, 0: equal, 1: only right
        self.alternate = False
        self.alternate_frequency = 5.0  # Hz

        self._speed = 1.0
        self._start_time = 0.0
        self._start_position = 0.0
        self._last_position = (1.0, 1.0, 1.0, 1.0)
        self._last_position_threephase = (0.0, 0.0)

        self._controls = np.zeros(4)
        self._controls_time = -float('inf')
        self._alternate_phase = 0.0

    def set_source(self, envelope: StereoEnvelope | None, at_time: float):
        """Fade in the new source, starting from the beginning"""
        self.envelope = envelope
        self.restart(at_time)
        self._fade_in_time = at_time
        self._fade_in_seconds = self.FADE_IN_SECONDS
        self.muted = False

    def fade_out(self, at_time: float):
        """Used before set_smooth(), so that the change is not felt as a step"""
        self._fade_out_time = at_time

    def set_smooth(self, smooth: bool, at_time: float):
        """Select the version, and fade it in"""
        self.smooth = smooth
        self._fade_out_time = float('inf')
        self._fade_in_time = at_time
        self._fade_in_seconds = self.SWITCH_IN_SECONDS

    def _fade(self, at_time: float) -> float:
        fade_in = np.clip((at_time - self._fade_in_time) / self._fade_in_seconds, 0, 1)
        if self.smooth:
            fade_in = fade_in * fade_in * (3 - 2 * fade_in)
        fade_out = np.clip((at_time - self._fade_out_time) / self.SWITCH_OUT_SECONDS, 0, 1)
        return fade_in * (1 - fade_out)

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
        """Level of the left and right side, [0, 1]"""
        if self.muted:
            return 0.0, 0.0
        if self.smooth:
            return self._smooth_levels(at_time)

        gain = self._fade(at_time)
        left = gain * min(1.0, 1 - self.balance)
        right = gain * min(1.0, 1 + self.balance)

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

    def _smooth_levels(self, at_time: float) -> tuple[float, float]:
        gain_left, gain_right, swap, alternate = self._follow_controls(at_time)
        left = right = 1.0
        if self.envelope is not None:
            left, right = self.envelope.smoothed.levels(self.position(at_time))
            left, right = left + swap * (right - left), right + swap * (left - right)

        # One side fades out while the other fades in, so there is no gap between them
        angle = np.pi / 4 * (1 - np.sin(2 * np.pi * self._alternate_phase))
        gain = self._fade(at_time)
        left *= gain * gain_left * (1 + alternate * (np.cos(angle) - 1))
        right *= gain * gain_right * (1 + alternate * (np.sin(angle) - 1))
        return float(np.clip(left, 0, 1)), float(np.clip(right, 0, 1))

    def _follow_controls(self, at_time: float) -> np.ndarray:
        """Gain of the left and right side, swap and alternate. These glide to the values set by the user."""
        target = np.array((min(1.0, 1 - self.balance), min(1.0, 1 + self.balance), self.swap, self.alternate), float)
        elapsed = at_time - self._controls_time
        self._controls_time = at_time
        if 0 <= elapsed < 1:
            self._controls = target + (self._controls - target) * np.exp(-elapsed / self.CONTROL_GLIDE_SECONDS)
            self._alternate_phase += elapsed * self.alternate_frequency
        else:       # there was no output in the meantime
            self._controls = target
            self._alternate_phase = (at_time - self._start_time) * self.alternate_frequency
        return self._controls

    def shared_currents(self, at_time: float) -> tuple[float, float, float]:
        """Current of the left, right and shared electrode, [0, 1]"""
        left, right = self.levels(at_time)
        envelope = self.envelope.smoothed if self.envelope and self.smooth else self.envelope
        phase = envelope.phase_at(self.position(at_time)) if envelope else np.pi / 2
        common = float(abs(left + right * np.exp(1j * phase)))
        # the shared electrode gets up to twice the current of the others
        return left / 2, right / 2, common / 2

    def _silence(self) -> float:
        """There is no output below this level"""
        return self.SMOOTH_SILENCE if self.smooth else 0.001

    def output_threephase(self, at_time: float) -> tuple[float, float, float]:
        """
        For devices with three electrodes: A is left, B is shared, C is right.
        Returns alpha and beta [-1, 1], and the volume [0, 1]
        """
        left, right, shared = self.shared_currents(at_time)
        volume = max(left, right, shared)
        if volume > self._silence():
            self._last_position_threephase = currents_to_position(left, shared, right)
        else:
            volume = 0.0
        return *self._last_position_threephase, volume

    def output(self, at_time: float) -> tuple[tuple[float, float, float, float], float]:
        """
        For devices with four electrodes.
        Returns the intensity of electrode A, B, C, D and the volume, all [0, 1]
        """
        left, right = self.levels(at_time)
        volume = max(left, right)
        if volume > self._silence():
            self._last_position = (left / volume, left / volume, right / volume, right / volume)
        else:
            volume = 0.0
        return self._last_position, volume
