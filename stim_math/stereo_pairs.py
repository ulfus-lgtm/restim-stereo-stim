import numpy as np

from stim_math.signal_version import SignalVersion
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

    # not for the previous version
    CONTROL_GLIDE_SECONDS = 0.06    # time constant when the user changes a control
    SMOOTH_SILENCE = 0.01           # the ratio between both sides is noise below this level

    def __init__(self):
        self.version = SignalVersion.PREVIOUS
        # Only for the soft version: how long a sudden change takes, from 10% to 90%, in seconds
        self.file_smoothing = 0.04          # for the current of each electrode, according to the file
        self.transition_smoothing = 0.03    # for everything, also when the user changes a control
        self.envelope: StereoEnvelope | None = None     # None: constant level
        self.muted = False      # no output, used while there is no usable file
        self._fade_in_time = -float('inf')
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
        self._transition = np.zeros((2, 3))
        self._transition_time = -float('inf')

    def set_source(self, envelope: StereoEnvelope | None, at_time: float):
        """Fade in the new source, starting from the beginning"""
        self.envelope = envelope
        self.restart(at_time)
        self._fade_in_time = at_time
        self.muted = False

    def _fade_in(self, at_time: float) -> float:
        fade_in = np.clip((at_time - self._fade_in_time) / self.FADE_IN_SECONDS, 0, 1)
        if self.version != SignalVersion.PREVIOUS:
            fade_in = fade_in * fade_in * (3 - 2 * fade_in)
        return fade_in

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
        if self.version == SignalVersion.SOFT:
            left, right, _ = self._soft_levels(at_time)
            return left, right
        if self.muted:
            return 0.0, 0.0
        if self.version == SignalVersion.SMOOTH:
            return self._smooth_levels(at_time)

        gain = self._fade_in(at_time)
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
        gain_left, gain_right, swap = self._gains(at_time)
        left = right = 1.0
        if self.envelope is not None:
            left, right = self.envelope.smoothed.levels(self.position(at_time))
            left, right = left + swap * (right - left), right + swap * (left - right)
        left *= gain_left
        right *= gain_right
        return float(np.clip(left, 0, 1)), float(np.clip(right, 0, 1))

    def _soft_levels(self, at_time: float) -> tuple[float, float, float]:
        """
        Level of the left and right side [0, 1], and of both in the shared electrode [0, 2].

        The channels can go in and out of phase faster than the device gets updates. So the shared electrode
        is calculated for every point of the file, and then smoothed.
        """
        if self.muted:
            self._transition = np.zeros((2, 3))     # start from zero again
            self._transition_time = at_time
            return 0.0, 0.0, 0.0
        gain_left, gain_right, swap = self._gains(at_time)
        weights, left, right, phase = np.ones(1), np.ones(1), np.ones(1), np.pi / 2
        if self.envelope is not None:
            sigma = self.file_smoothing / 2.563 * self._speed   # relative to time in the file
            weights, left, right, phase = self.envelope.window(self.position(at_time), sigma)
            left, right = left + swap * (right - left), right + swap * (left - right)
        left = left * gain_left
        right = right * gain_right
        shared = np.abs(left + right * np.exp(1j * phase))
        target = np.array([np.sum(weights * current) for current in (left, right, shared)])
        left, right, shared = self._follow_transitions(at_time, target)
        return float(np.clip(left, 0, 1)), float(np.clip(right, 0, 1)), float(np.clip(shared, 0, 2))

    def _follow_transitions(self, at_time: float, target: np.ndarray) -> np.ndarray:
        """
        Follow the target without sudden changes, in level or in speed. The result is always an average
        of earlier targets, so it never exceeds them, and the currents still add up to zero.
        """
        elapsed = at_time - self._transition_time
        self._transition_time = at_time
        if 0 <= elapsed < 1 and self.transition_smoothing > 0:
            p = np.exp(-elapsed / (self.transition_smoothing / 3.36))
            first, second = self._transition
            first = target + (first - target) * p
            second = first + (second - first) * p
            self._transition = np.array((first, second))
        else:       # there was no output in the meantime
            self._transition = np.array((target, target))
        return self._transition[1]

    def _gains(self, at_time: float) -> tuple[float, float, float]:
        """Gain of the left and right side, and how much the channels are exchanged"""
        gain_left, gain_right, swap, alternate = self._follow_controls(at_time)
        # One side fades out while the other fades in, so there is no gap between them
        angle = np.pi / 4 * (1 - np.sin(2 * np.pi * self._alternate_phase))
        fade_in = self._fade_in(at_time)
        return (fade_in * gain_left * (1 + alternate * (np.cos(angle) - 1)),
                fade_in * gain_right * (1 + alternate * (np.sin(angle) - 1)), swap)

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
        if self.version == SignalVersion.SOFT:
            left, right, common = self._soft_levels(at_time)
            return left / 2, right / 2, common / 2
        left, right = self.levels(at_time)
        envelope = self.envelope.smoothed if self.envelope and self.version == SignalVersion.SMOOTH else self.envelope
        phase = envelope.phase_at(self.position(at_time)) if envelope else np.pi / 2
        common = float(abs(left + right * np.exp(1j * phase)))
        # the shared electrode gets up to twice the current of the others
        return left / 2, right / 2, common / 2

    def _silence(self) -> float:
        """There is no output below this level"""
        return 0.001 if self.version == SignalVersion.PREVIOUS else self.SMOOTH_SILENCE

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
