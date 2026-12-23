"""
Extract how strong the left and right channel of an audio file feel over time.

Stereostim files are audio: the waveform in the file is what a stereostim box puts
on the electrodes. Devices that generate their own waveform can't play the file,
but they can follow the loudness of each channel.
"""
from dataclasses import dataclass

import numpy as np
import soundfile as sf

HOP_SECONDS = 0.005             # time resolution of the envelope
CARRIER_WINDOW_SECONDS = 1.0
SILENCE = 1e-3


class StereoEnvelopeError(Exception):
    """The file can't be used. The message is shown to the user."""


@dataclass
class StereoEnvelope:
    left: np.ndarray            # [0, 1], relative to the strongest parts of both channels
    right: np.ndarray
    rate: float                 # points per second
    carrier_left: float | None  # Hz, None if the channel is silent
    carrier_right: float | None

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
    hops_per_block = round(CARRIER_WINDOW_SECONDS / HOP_SECONDS)

    kernel = np.exp(-np.arange(int(8 * tau * samplerate) + 1) / (tau * samplerate))
    kernel /= np.sum(kernel)
    history = np.zeros((2, len(kernel) - 1))

    minima, maxima = [], []
    loudest = [0.0, 0.0]
    carrier = [None, None]

    for block in f.read_blocks(hop * hops_per_block):
        block = np.nan_to_num(block, nan=0, posinf=0, neginf=0)
        block = block[:, [0, min(1, block.shape[1] - 1)]].T     # mono plays on both sides

        extended = np.hstack((history, block))
        history = extended[:, extended.shape[1] - (len(kernel) - 1):]
        filtered = np.vstack([np.convolve(x, kernel, 'valid') for x in extended])

        for i in range(2):
            energy = float(np.sum(block[i] ** 2))
            if energy > loudest[i]:
                loudest[i] = energy
                carrier[i] = _dominant_frequency(block[i], samplerate)

        padding = -filtered.shape[1] % hop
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
    return StereoEnvelope(envelope[0], envelope[1], samplerate / hop, carrier[0], carrier[1])
