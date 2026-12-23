import math

# direction of electrode A, B, C in the (alpha, beta) plane, in degrees
ANGLES = (0, 120, -120)


def currents_to_position(a: float, b: float, c: float) -> tuple[float, float]:
    """
    Find the position (alpha, beta) where the current in electrode A, B and C has this ratio.
    This is the inverse of what the FOC-Stim firmware does (threephase_math.cpp).

    At the edge of the circle, one electrode carries the current of both others. The current of the
    strongest electrode is 1, the others add up to 1. In the center, all are 1.

    Currents always add up to zero, so none can be larger than the sum of the others.
    """
    currents = (a, b, c)
    largest = max(currents)
    if largest <= 0:
        return 0.0, 0.0

    i = currents.index(largest)
    j, k = (x for x in range(3) if x != i)
    x, y = currents[j] / largest, currents[k] / largest

    radius = min(1.0, max(0.0, 2 - x - y))
    if radius < 1e-6:
        return 0.0, 0.0

    # currents at the edge of the circle, in the same direction
    x = min(1.0, max(0.0, (x - (1 - radius)) / radius))
    y = 1 - x

    # from the strongest electrode towards the second. Halfway, both are 1 and the third is 0.
    neighbour = j if x >= y else k
    angle = 60 * (1 - math.sqrt(max(0.0, 2 * (1 - max(x, y)))))
    direction = 1 if (ANGLES[neighbour] - ANGLES[i]) % 360 == 120 else -1
    angle = math.radians(ANGLES[i] + direction * angle)
    return radius * math.cos(angle), radius * math.sin(angle)
