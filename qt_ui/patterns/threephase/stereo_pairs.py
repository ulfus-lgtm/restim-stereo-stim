"""
Audio file Pattern for Threephase. Not registered, because it needs the StereoPairs.
"""
import time

from qt_ui.patterns.fourphase.stereo_pairs import PATTERN_NAME
from qt_ui.patterns.threephase.base import ThreephasePattern
from stim_math.stereo_pairs import StereoPairs


class ThreephaseStereoPairsPattern(ThreephasePattern):
    """Only for the display and the inactivity detection, see StereoPairsPattern"""
    display_name = PATTERN_NAME

    def __init__(self, stereo_pairs: StereoPairs):
        super().__init__()
        self.stereo_pairs = stereo_pairs

    def position(self) -> tuple[float, float]:
        alpha, beta, _ = self.stereo_pairs.output_threephase(time.time())
        return alpha, beta

    def update(self, dt: float) -> tuple[float, float]:
        alpha, beta, volume = self.stereo_pairs.output_threephase(time.time())
        return alpha * volume, beta * volume
