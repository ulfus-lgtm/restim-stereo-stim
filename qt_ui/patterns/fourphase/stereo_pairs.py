"""
Stereo Pairs Pattern for Fourphase
"""
import time

from qt_ui.patterns.fourphase.base import FourphasePattern
from stim_math.stereo_pairs import StereoPairs


class StereoPairsPattern(FourphasePattern):
    """
    This pattern only updates the display and the inactivity detection. The algorithm reads the position and volume
    directly from StereoPairs, to be independent of the refresh rate of the display.
    """
    def __init__(self, stereo_pairs: StereoPairs):
        super().__init__()
        self.stereo_pairs = stereo_pairs

    def name(self):
        return 'stereo pairs AB / CD'

    def update(self, dt: float):
        left, right = self.stereo_pairs.levels(time.time())
        return left, left, right, right
