"""
Stereo Pairs Pattern for Fourphase
"""
import time

from qt_ui.patterns.fourphase.base import FourphasePattern
from stim_math.stereo_pairs import StereoPairs


PATTERN_NAME = 'audio file'


class StereoPairsPattern(FourphasePattern):
    """
    This pattern only updates the display and the inactivity detection. The algorithm reads the position and volume
    directly from StereoPairs, to be independent of the refresh rate of the display.
    """
    def __init__(self, stereo_pairs: StereoPairs):
        super().__init__()
        self.stereo_pairs = stereo_pairs

    def name(self):
        return PATTERN_NAME

    def position(self):
        return self.stereo_pairs.output(time.time())[0]

    def update(self, dt: float):
        position, volume = self.stereo_pairs.output(time.time())
        return tuple(x * volume for x in position)
