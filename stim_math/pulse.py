import numpy as np

# With the shortest possible pause (5 ms) this gives 95 pulses per second. Slow pulses are felt as a buzz.
SMOOTH_MIN_CARRIER = 900.0      # Hz
SMOOTH_MAX_WIDTH = 5.0          # carrier cycles
SMOOTH_RANDOM = 10.0            # percent
SMOOTH_RISE_TIME = 10.0         # carrier cycles, the maximum of the FOC-Stim


def smooth_pulse_settings(carrier, pulse_frequency, width, interval_random, rise_time) -> tuple:
    """
    Pulse settings that feel less sharp. Takes and returns: carrier [Hz], pulse frequency [Hz],
    width [cycles], interval random [%], rise time [cycles].

    Pulses that rise and fall during their entire length are smooth already, and stay as they are.
    """
    if rise_time * 2 >= width:
        return carrier, pulse_frequency, width, interval_random, rise_time
    return (max(carrier, SMOOTH_MIN_CARRIER), pulse_frequency, min(width, SMOOTH_MAX_WIDTH),
            max(interval_random, SMOOTH_RANDOM), SMOOTH_RISE_TIME)


def create_pulse_envelope(n_samples):
    return 0.5 - np.cos(np.linspace(0, np.pi * 2, n_samples)) * 0.5


def create_pulse_envelope_half_circle(n_samples):
    return np.sin(np.linspace(0, np.pi, n_samples))


def create_pulse_with_ramp_time(n_samples, carrier_cycles, rise_time):
    a = 1 / carrier_cycles * rise_time
    b = 1 - a
    if a >= b:
        return create_pulse_envelope_half_circle(n_samples)
    theta = np.interp(np.linspace(0, 1, n_samples), [0, a, b, 1], [0, np.pi/2, np.pi/2, np.pi])
    return np.sin(theta)


def create_pause(n_samples):
    return np.zeros(n_samples)