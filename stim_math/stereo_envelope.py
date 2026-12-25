"""
Extract how strong the left and right channel of an audio file feel over time,
and the phase between both channels.

Stereostim files are audio: the waveform in the file is what a stereostim box puts
on the electrodes. Devices that generate their own waveform can't play the file,
but they can follow the loudness of each channel.
"""
from dataclasses import dataclass
from functools import cached_property

import numpy as np
import soundfile as sf

from stim_math.file_analysis import FileAnalysis, analyze

HOP_SECONDS = 0.005             # time resolution of the envelope
CARRIER_WINDOW_SECONDS = 1.0
POINTS_PER_FREQUENCY = round(CARRIER_WINDOW_SECONDS / HOP_SECONDS)
PHASE_WINDOW_HOPS = 4
MAX_BEAT_HZ = 50                # the phase is meaningless if the frequencies differ more
SILENCE = 1e-3
SMOOTH_HZ = 15                  # -3 dB. The device gets 60 updates per second, so above 30 Hz turns into noise


class StereoEnvelopeError(Exception):
    """The file can't be used. The message is shown to the user."""


@dataclass
class StereoEnvelope:
    left: np.ndarray            # [0, 1], relative to the strongest parts of both channels
    right: np.ndarray
    rate: float                 # points per second
    carrier_left: float | None  # Hz, None if the channel is silent
    carrier_right: float | None
    # Phase between left and right in radians, not wrapped. None if they are unrelated.
    # Channels that share an electrode add up or cancel out there, depending on the phase.
    phase: np.ndarray | None = None
    # Strongest tone in Hz, for every POINTS_PER_FREQUENCY points. One row for each channel, NaN if it is silent.
    # None if unknown.
    frequencies: np.ndarray | None = None

    @property
    def duration(self) -> float:
        return len(self.left) / self.rate

    def levels(self, position: float) -> tuple[float, float]:
        """Levels at a position in seconds. The file repeats forever."""
        index = (position * self.rate) % len(self.left)
        i = int(index) % len(self.left)
        j = (i + 1) % len(self.left)
        f = index - int(index)
        return (float(self.left[i] * (1 - f) + self.left[j] * f),
                float(self.right[i] * (1 - f) + self.right[j] * f))

    def phase_at(self, position: float) -> float:
        if self.phase is None:
            return np.pi / 2    # neither add up nor cancel out
        index = (position * self.rate) % len(self.phase)
        i = int(index) % len(self.phase)
        j = min(i + 1, len(self.phase) - 1)
        f = index - int(index)
        return float(self.phase[i] * (1 - f) + self.phase[j] * f)

    @cached_property
    def smoothed(self) -> 'StereoEnvelope':
        """
        The same envelope, without changes that are too fast to be reproduced by the device.
        The end blends into the start, because the file repeats.
        """
        sigma = np.sqrt(np.log(2)) / (2 * np.pi * SMOOTH_HZ) * self.rate
        n = int(np.ceil(4 * sigma))
        kernel = np.exp(-.5 * (np.arange(-n, n + 1) / sigma) ** 2)
        kernel /= np.sum(kernel)

        def smooth(x):
            return np.convolve(np.pad(x, n, mode='wrap'), kernel, 'valid')

        phase = self.phase
        if phase is not None:
            # weighted by the level, because the phase of a quiet passage is noise
            wave = self.right * np.exp(1j * phase)
            phase = np.unwrap(np.angle(smooth(wave)))
        return StereoEnvelope(np.clip(smooth(self.left), 0, 1), np.clip(smooth(self.right), 0, 1),
                              self.rate, self.carrier_left, self.carrier_right, phase)

    def analyze(self) -> FileAnalysis:
        return analyze(self.left, self.right, self.rate, self.frequencies, POINTS_PER_FREQUENCY)

    def window(self, position: float, sigma: float) -> tuple:
        """
        The points around a position in seconds, to calculate a weighted average with a Gaussian window.
        :return: weights, left, right, phase
        """
        center = position * self.rate
        sigma = max(sigma * self.rate, 0.5)     # at least a mix of the nearest points
        n = int(np.ceil(3 * sigma))
        index = np.arange(int(np.floor(center)) - n, int(np.floor(center)) + n + 2)
        weights = np.exp(-.5 * ((index - center) / sigma) ** 2)
        index %= len(self.left)
        phase = np.pi / 2 if self.phase is None else self.phase[index]
        return weights / np.sum(weights), self.left[index], self.right[index], phase

    def beat_range(self) -> tuple[float, float] | None:
        """How often per second the channels go in and out of phase (slowest, fastest)"""
        n = round(self.rate)
        if self.phase is None or len(self.phase) <= n:
            return None
        beat = np.abs(self.phase[n:] - self.phase[:-n]) / (2 * np.pi)
        low, high = np.percentile(beat, (2, 98))
        return (float(low), float(high)) if high > 0.05 else None


class _SequentialSoundFile(sf.SoundFile):
    """
    SoundFile seeks after every read, which causes decoding errors in some mp3 files.
    It does not do that for files that aren't seekable.
    """
    def seekable(self):
        return False

    def read_blocks(self, frames: int):
        while True:
            block = self.read(frames, dtype='float32', always_2d=True)
            if len(block) == 0:
                return
            yield block


def _dominant_frequency(samples: np.ndarray, samplerate: float) -> float | None:
    if len(samples) < 2 or np.max(np.abs(samples)) < SILENCE:
        return None
    spectrum = np.abs(np.fft.rfft(samples * np.hanning(len(samples))))
    frequency = np.fft.rfftfreq(len(samples), 1 / samplerate)
    spectrum[frequency < 20] = 0
    return float(frequency[np.argmax(spectrum)])


def _phase_difference(samples: np.ndarray, hop: int, frequency: float, samplerate: float) -> np.ndarray:
    """
    Phase between two channels for every hop, as a complex number.
    :param samples: starts PHASE_WINDOW_HOPS - 1 hops before the first result
    """
    size = PHASE_WINDOW_HOPS * hop
    # The reference has the same phase for both channels, so it cancels out
    reference = np.exp(-2j * np.pi * frequency / samplerate * np.arange(samples.shape[1]))
    windows = np.lib.stride_tricks.sliding_window_view(samples * reference, size, axis=1)[:, ::hop]
    left, right = windows @ np.hanning(size)
    return right * np.conj(left)


def load_stereo_envelope(path: str, tau: float = 355e-6) -> StereoEnvelope:
    """
    :param path:    any audio file supported by libsndfile
    :param tau:     time constant of the nerves in seconds. The signal is low-pass filtered
                    with this constant, so that different waveforms (sine, square) and
                    frequencies are compared by how strong they feel, not by their peak.
    """
    try:
        with _SequentialSoundFile(path) as f:
            return _analyze(f, tau)
    except (sf.SoundFileError, OSError) as e:
        raise StereoEnvelopeError(f'cannot read the file: {e}')


def _analyze(f: _SequentialSoundFile, tau: float) -> StereoEnvelope:
    samplerate = f.samplerate
    hop = max(1, round(samplerate * HOP_SECONDS))

    kernel = np.exp(-np.arange(int(8 * tau * samplerate) + 1) / (tau * samplerate))
    kernel /= np.sum(kernel)
    history = np.zeros((2, len(kernel) - 1))

    minima, maxima = [], []
    loudest = [0.0, 0.0]
    carrier = [None, None]
    phase_history = np.zeros((2, (PHASE_WINDOW_HOPS - 1) * hop))
    phases = []
    all_frequencies = []

    for block in f.read_blocks(hop * POINTS_PER_FREQUENCY):
        block = np.nan_to_num(block, nan=0, posinf=0, neginf=0)
        block = block[:, [0, min(1, block.shape[1] - 1)]].T     # mono plays on both sides

        extended = np.hstack((history, block))
        history = extended[:, extended.shape[1] - (len(kernel) - 1):]
        filtered = np.vstack([np.convolve(x, kernel, 'valid') for x in extended])

        padding = -filtered.shape[1] % hop
        frequencies = [_dominant_frequency(x, samplerate) for x in block]
        all_frequencies.append(frequencies)
        for i in range(2):
            energy = float(np.sum(block[i] ** 2))
            if energy > loudest[i]:
                loudest[i] = energy
                carrier[i] = frequencies[i]

        extended = np.hstack((phase_history, block, np.zeros((2, padding))))
        phase_history = extended[:, -phase_history.shape[1]:]
        if None not in frequencies and abs(frequencies[0] - frequencies[1]) <= MAX_BEAT_HZ:
            phases.append(_phase_difference(extended, hop, np.mean(frequencies), samplerate))
        else:
            phases.append(np.full((block.shape[1] + padding) // hop, np.nan))

        filtered = np.pad(filtered, ((0, 0), (0, padding)), mode='edge').reshape(2, -1, hop)
        minima.append(filtered.min(axis=2))
        maxima.append(filtered.max(axis=2))

    if not minima:
        raise StereoEnvelopeError('the file is empty')

    # Half the peak-to-peak value, so a DC offset is ignored. Look at two hops at a time
    # to always see a complete cycle, for carriers down to 100 Hz.
    low = np.hstack(minima)
    high = np.hstack(maxima)
    low = np.minimum(low, np.roll(low, 1, axis=1))
    high = np.maximum(high, np.roll(high, 1, axis=1))
    envelope = (high - low) / 2

    audible = envelope[envelope > SILENCE]
    if len(audible) == 0:
        raise StereoEnvelopeError('the file is silent')
    # not the maximum, because a single click would make the entire file weaker
    envelope = np.clip(envelope / np.percentile(audible, 99), 0, 1)
    return StereoEnvelope(envelope[0], envelope[1], samplerate / hop, carrier[0], carrier[1],
                          _unwrap(np.hstack(phases)), np.array(all_frequencies, dtype=float).T)


def _unwrap(phase: np.ndarray) -> np.ndarray | None:
    valid = np.flatnonzero(np.isfinite(phase) & (np.abs(phase) > 0))
    if len(valid) < len(phase) / 2:
        return None
    return np.interp(np.arange(len(phase)), valid, np.unwrap(np.angle(phase[valid])))
