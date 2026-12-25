"""What happens in a stereostim file over time, to estimate how it will feel before playing it."""
from dataclasses import dataclass

import numpy as np

STEP_SECONDS = 30
CURVE_POINTS = 1200             # more than the pixels in the chart
CURVE_AVERAGE_SECONDS = 10

MAX_RHYTHM_HZ = 50              # the slowest is two periods in one step
MIN_RHYTHM_DEPTH = 0.05         # relative to the average level. Below this, it feels steady
MIN_SIMILARITY = 0.5            # 1: repeats exactly
QUIET = 0.02

RISE_RATE = 4                   # points per second
RISE_BEFORE_SECONDS = 20
RISE_AFTER_SECONDS = 4
MIN_RISE = 0.15
MIN_RISE_DISTANCE_SECONDS = 25
MAX_RISES = 6


@dataclass
class Side:
    """One channel, during one step"""
    average: float              # level, [0, 1]
    low: float                  # the level is between low and high for 90% of the time
    high: float
    frequency: float | None     # Hz, the strongest tone. None if it is silent or unknown
    frequency_low: float | None     # the frequency is between low and high for 80% of the time
    frequency_high: float | None
    rhythm: float | None        # pulses per second, None if there is no regular rhythm


@dataclass
class Step:
    start: float                # seconds
    end: float
    left: Side
    right: Side


@dataclass
class Curve:
    low: np.ndarray
    average: np.ndarray
    high: np.ndarray


@dataclass
class FileAnalysis:
    duration: float
    steps: list[Step]
    curve_left: Curve           # points at equal distances, for the entire file
    curve_right: Curve
    rises: list[float]          # when it suddenly gets stronger than it was in the time before, in seconds
    has_frequencies: bool       # False for files that were converted before frequencies were stored

    def step_at(self, position: float) -> Step:
        return self.steps[int(np.clip(position / STEP_SECONDS, 0, len(self.steps) - 1))]

    def strongest(self) -> Step | None:
        """None if the level stays about the same"""
        levels = [max(s.left.average, s.right.average) for s in self.steps]
        if max(levels) - min(levels) < 0.05:
            return None
        return self.steps[int(np.argmax(levels))]


def analyze(left: np.ndarray, right: np.ndarray, rate: float,
            frequencies: np.ndarray | None = None, points_per_frequency: int = 1) -> FileAnalysis:
    """
    :param left, right:     levels [0, 1]
    :param rate:            levels per second
    :param frequencies:     strongest tone in Hz, NaN if silent. One row for each channel, or None if unknown
    :param points_per_frequency: number of levels for each value in frequencies
    """
    n = len(left)
    size = round(STEP_SECONDS * rate)
    borders = list(range(0, n, size)) + [n]
    if len(borders) > 2 and borders[-1] - borders[-2] < size / 10:
        del borders[-2]     # too short to say anything about it

    steps = []
    for start, end in zip(borders, borders[1:]):
        sides = []
        for i, levels in enumerate((left[start:end], right[start:end])):
            low, high = np.percentile(levels, (5, 95))
            tones = None, None, None
            if frequencies is not None:
                a = start // points_per_frequency
                b = max(a + 1, end // points_per_frequency)
                tones = _typical_frequency(frequencies[i, a:b], [left, right][i][a * points_per_frequency:],
                                           points_per_frequency)
            sides.append(Side(float(np.mean(levels)), float(low), float(high), *tones, _rhythm(levels, rate)))
        steps.append(Step(start / rate, end / rate, *sides))

    return FileAnalysis(n / rate, steps, _curve(left, rate), _curve(right, rate),
                        _rises(np.maximum(left, right), rate), frequencies is not None)


def _typical_frequency(frequencies: np.ndarray, levels: np.ndarray, points: int) -> tuple:
    """The median, lowest and highest 10%, where loud moments count more"""
    weights = np.array([np.mean(levels[i * points:(i + 1) * points] ** 2) if i * points < len(levels) else 0
                        for i in range(len(frequencies))])
    valid = np.isfinite(frequencies) & (weights > QUIET ** 2)
    if not np.any(valid):
        return None, None, None
    order = np.argsort(frequencies[valid])
    total = np.cumsum(weights[valid][order])
    return tuple(float(frequencies[valid][order][np.searchsorted(total, total[-1] * part)]) for part in (.5, .1, .9))


def _rhythm(levels: np.ndarray, rate: float) -> float | None:
    """
    How often the level repeats itself. This compares the levels with the same levels a bit later. The strongest
    frequency would be less reliable, because short pulses contain multiples of their frequency.
    """
    n = len(levels)
    average = np.mean(levels)
    if average < QUIET or n < 5 * rate:
        return None
    x = np.arange(n)
    levels = levels - np.polyval(np.polyfit(x, levels, 1), x)
    low, high = np.percentile(levels, (5, 95))
    if (high - low) / 2 < MIN_RHYTHM_DEPTH * average:
        return None

    spectrum = np.fft.rfft(levels, 2 * n)
    similarity = np.fft.irfft(np.abs(spectrum) ** 2)[:n // 2] / (n - x[:n // 2])
    similarity /= similarity[0]
    middle = similarity[1:-1]
    # Small ripples on a slow wave are peaks too, so it must have been much less similar in between
    lowest = np.minimum.accumulate(similarity)[1:-1]
    peaks = 1 + np.flatnonzero((middle > similarity[:-2]) & (middle >= similarity[2:])
                               & (middle > MIN_SIMILARITY) & (middle - lowest > .3))
    peaks = peaks[peaks >= rate / MAX_RHYTHM_HZ]
    if len(peaks) == 0:
        return None
    # It also repeats after two periods, three periods...
    peak = peaks[np.argmax(similarity[peaks] > .85 * np.max(similarity[peaks]))]
    before, at, after = similarity[peak - 1:peak + 2]
    rhythm = rate / (peak + (before - after) / (2 * (before - 2 * at + after)))
    if rhythm * n / rate < 10:
        return float(rhythm)
    # With many periods, the strongest frequency close to it is more exact
    size = np.abs(np.fft.rfft(levels * np.hanning(n)))
    frequency = np.fft.rfftfreq(n, 1 / rate)
    size[np.abs(frequency / rhythm - 1) > .12] = 0
    return float(frequency[np.argmax(size)])


def _curve(levels: np.ndarray, rate: float) -> Curve:
    points = min(CURVE_POINTS, len(levels))
    borders = np.linspace(0, len(levels), points + 1).astype(int)
    low, high = np.array([np.percentile(levels[a:b], (5, 95)) for a, b in zip(borders, borders[1:])]).T

    # moving average, without the parts of the window that are outside the file
    half = CURVE_AVERAGE_SECONDS * rate / 2
    total = np.concatenate(([0], np.cumsum(levels)))
    center = (borders[:-1] + borders[1:]) / 2
    a = np.clip(center - half, 0, len(levels)).astype(int)
    b = np.clip(center + half, 1, len(levels)).astype(int)
    return Curve(low, (total[b] - total[a]) / (b - a), high)


def _rises(levels: np.ndarray, rate: float) -> list[float]:
    """Compares the peaks of a moment with the peaks before it, so a rhythm that was there before does not count"""
    size = round(rate / RISE_RATE)
    peaks = levels[:len(levels) // size * size].reshape(-1, size).max(axis=1)
    before, after = RISE_BEFORE_SECONDS * RISE_RATE, RISE_AFTER_SECONDS * RISE_RATE
    if len(peaks) <= after:
        return []

    windows = np.lib.stride_tricks.sliding_window_view
    level_before = np.percentile(windows(np.pad(peaks, (before, 0), mode='edge'), before)[:-after], 95, axis=1)
    level_after = np.percentile(windows(peaks, after), 80, axis=1)[:len(level_before)]
    rise = level_after - level_before[:len(level_after)]

    found = []
    for i in np.argsort(-rise, kind='stable'):
        if rise[i] < MIN_RISE or len(found) == MAX_RISES:
            break
        middle = level_before[i] + rise[i] / 2
        time = (i + int(np.argmax(peaks[i:i + after] > middle))) * size / rate
        if time < RISE_AFTER_SECONDS:
            continue    # this is how the file starts
        if all(abs(time - other) >= MIN_RISE_DISTANCE_SECONDS for other in found):
            found.append(float(time))
    return sorted(found)
