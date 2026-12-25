"""
Small files that describe a stereostim audio file: the level of the left and right channel
and the phase between them. The audio itself is not in the file and can't be restored.
Everything else that the device needs stays the same for the entire file. Those settings are stored once, as a preset.

The file is JSON, compressed with gzip. A curve is stored as the points where its slope changes:
't' is the distance to the previous point, in steps of 1/rate seconds, and 'v' the value.
"""
import gzip
import itertools
import json
import math
import os
import zlib

import numpy as np

from stim_math.stereo_envelope import StereoEnvelope, StereoEnvelopeError, load_stereo_envelope

EXTENSION = '.rstim'
FORMAT = 'restim stereo'
VERSION = 1

LEVEL_SCALE = 1000
LEVEL_TOLERANCE = 0.01
PHASE_SCALE = 100               # steps per radian
PHASE_TOLERANCE = 0.05

MAX_FILE_SIZE = 100_000_000     # bytes, uncompressed
MAX_POINTS = 24 * 3600 * 250    # a day
CHUNK = 2000


def _simplify(y: np.ndarray, tolerance: float) -> np.ndarray:
    """Indices of the points to keep, so that straight lines between them stay within the tolerance"""
    last = len(y) - 1
    keep = set(range(0, last, CHUNK)) | {last}
    borders = sorted(keep)
    stack = list(zip(borders, borders[1:]))
    while stack:
        a, b = stack.pop()
        if b - a < 2:
            continue
        error = np.abs(y[a:b + 1] - np.linspace(y[a], y[b], b - a + 1))
        i = a + int(np.argmax(error))
        if error[i - a] > tolerance:
            keep.add(i)
            stack += [(a, i), (i, b)]
    return np.array(sorted(keep))


def _encode(y: np.ndarray, tolerance: float, scale: int) -> dict:
    index = _simplify(y, tolerance)
    return {'t': np.diff(index, prepend=0).tolist(),
            'v': np.round(y[index] * scale).astype(int).tolist()}


def _decode(curve: dict, points: int, scale: int) -> np.ndarray:
    t = np.array(curve['t'], dtype=float)
    v = np.array(curve['v'], dtype=float) / scale
    if t.ndim != 1 or t.shape != v.shape or not np.all(np.isfinite(t)) or not np.all(np.isfinite(v)):
        raise ValueError('invalid curve')
    index = np.cumsum(t)
    if index[0] != 0 or index[-1] != points - 1 or np.any(t[1:] <= 0):
        raise ValueError('invalid curve')
    return np.interp(np.arange(points), index, v)


def _write(data: dict, file):
    """In small pieces, because json.dumps blocks the entire program, and the device needs updates in the meantime"""
    pieces = json.JSONEncoder(separators=(',', ':'), allow_nan=False).iterencode(data)
    with gzip.GzipFile(filename='', fileobj=file, mode='wb') as f:
        while text := ''.join(itertools.islice(pieces, 10_000)):
            f.write(text.encode())


def save(envelope: StereoEnvelope, path: str, source: str = '', preset: dict | None = None) -> StereoEnvelope:
    """Returns the same as load(path)"""
    data = {
        'format': FORMAT,
        'version': VERSION,
        'source': source,
        'rate': envelope.rate,
        'points': len(envelope.left),
        'carrier_left': envelope.carrier_left,
        'carrier_right': envelope.carrier_right,
        'left': _encode(envelope.left, LEVEL_TOLERANCE, LEVEL_SCALE),
        'right': _encode(envelope.right, LEVEL_TOLERANCE, LEVEL_SCALE),
        'phase': None if envelope.phase is None else _encode(envelope.phase, PHASE_TOLERANCE, PHASE_SCALE),
        'preset': preset,       # not in older files
    }
    tmp = path + '.tmp'
    try:
        with open(tmp, 'wb') as f:
            _write(data, f)
        os.replace(tmp, path)
    except OSError as e:
        raise StereoEnvelopeError(f'cannot write the file: {e}')
    return _to_envelope(data)


def _read(path: str):
    try:
        with gzip.open(path) as f:
            content = f.read(MAX_FILE_SIZE + 1)
        if len(content) > MAX_FILE_SIZE:
            raise StereoEnvelopeError('the file is too large')
        data = json.loads(content)
    except (gzip.BadGzipFile, EOFError, zlib.error, ValueError, RecursionError):
        raise StereoEnvelopeError('this is not a Restim stereo file, or it is damaged')
    except OSError as e:
        raise StereoEnvelopeError(f'cannot read the file: {e}')
    return data


def load_preset(path: str) -> dict | None:
    """The settings that were used when the file was converted. They are not checked."""
    data = _read(path)
    return data.get('preset') if isinstance(data, dict) else None


def load(path: str, tau: float = 355e-6) -> StereoEnvelope:
    """
    Load a converted file or an audio file.
    :param tau: only used for audio files, see load_stereo_envelope
    """
    if not path.lower().endswith(EXTENSION):
        return load_stereo_envelope(path, tau)

    return _to_envelope(_read(path))


def _to_envelope(data) -> StereoEnvelope:
    try:
        if data['format'] != FORMAT:
            raise ValueError('wrong format')
        if data['version'] != VERSION:
            raise StereoEnvelopeError(f"unknown version {data['version']}")
        points = int(data['points'])
        rate = float(data['rate'])
        carriers = [None if data[k] is None else float(data[k]) for k in ('carrier_left', 'carrier_right')]
        if not 1 <= points <= MAX_POINTS or not (math.isfinite(rate) and rate > 0):
            raise ValueError('invalid size')
        return StereoEnvelope(
            np.clip(_decode(data['left'], points, LEVEL_SCALE), 0, 1),
            np.clip(_decode(data['right'], points, LEVEL_SCALE), 0, 1),
            rate, carriers[0], carriers[1],
            None if data['phase'] is None else _decode(data['phase'], points, PHASE_SCALE))
    except (KeyError, IndexError, TypeError, ValueError, OverflowError) as e:
        raise StereoEnvelopeError(f'the file is damaged: {e!r}')


def output_path(path: str) -> str:
    return os.path.splitext(path)[0] + EXTENSION


def convert(path: str, tau: float = 355e-6) -> str:
    """Write a converted file next to the audio file. Returns the path of the new file."""
    output = output_path(path)
    save(load_stereo_envelope(path, tau), output, os.path.basename(path))
    return output
