from enum import Enum


class SignalVersion(Enum):
    """How audio files are played. The versions exist to compare how they feel."""
    PREVIOUS = 'previous'   # every change is sent as it is. Must stay as it was in commit b1e8788
    SMOOTH = 'smooth'       # without fast changes in the file, and without steps between updates
    SOFT = 'soft'           # smooths the current of each electrode, by an adjustable amount
