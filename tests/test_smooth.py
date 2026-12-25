"""The smooth version of the signal, and the switch between it and the previous version"""
import json
import time
import unittest
from unittest import mock

import numpy as np

from window_test_case import WindowTestCase, app

from device.focstim.constants_pb2 import AxisType
from device.focstim.proto_device import FOCStimProtoDevice
from qt_ui import settings
from qt_ui.device_wizard.enums import DeviceConfiguration, DeviceType, WaveformType
from qt_ui.presets import PresetStore, set_up_for_file
from stim_math.pulse import smooth_pulse_settings
from stim_math.stereo_envelope import StereoEnvelope
from stim_math.stereo_pairs import StereoPairs

THREE = DeviceType.FOCSTIM_THREE_PHASE
FOUR = DeviceType.FOCSTIM_FOUR_PHASE
AMPS = AxisType.AXIS_WAVEFORM_AMPLITUDE_AMPS
SHARP = (700, 200, 8, 0, 2)
ROUND = (900, 200, 5, 10, 10)


def envelope(left, right=None, phase=None, rate=200):
    left = np.asarray(left, float)
    return StereoEnvelope(left, left if right is None else np.asarray(right, float), rate, 700, 700, phase)


def smooth_pairs(source=None):
    p = StereoPairs()
    p.smooth = True
    p.envelope = source
    return p


class TestSmoothEnvelope(unittest.TestCase):
    t = np.arange(400) / 200

    def depth(self, frequency):
        e = envelope(.5 + .4 * np.sin(2 * np.pi * frequency * self.t)).smoothed
        return np.ptp(e.left) / .8

    def test_keeps_rhythm_and_removes_noise(self):
        self.assertGreater(self.depth(3), .98)
        self.assertGreater(self.depth(10), .8)
        self.assertLess(self.depth(40), .1)

    def test_level_and_timing_stay_the_same(self):
        np.testing.assert_allclose(envelope(np.full(300, .7)).smoothed.left, .7)
        step = envelope(self.t > .5).smoothed
        self.assertAlmostEqual(step.levels(.5025)[0], .5, delta=.02)

    def test_end_blends_into_the_start(self):
        e = envelope(np.linspace(0, 1, 400))
        self.assertEqual(abs(e.left[-1] - e.left[0]), 1)
        self.assertLess(abs(e.smoothed.left[-1] - e.smoothed.left[0]), .3)

    def test_phase_ignores_quiet_passages(self):
        beat = 2 * np.pi * 3 * self.t
        right = np.ones(400)
        phase = beat.copy()
        right[100:110] = 1e-4
        phase[100:110] += np.random.default_rng(1).uniform(-3, 3, 10)
        e = envelope(np.ones(400), right, np.unwrap(phase)).smoothed
        error = np.angle(np.exp(1j * (e.phase - beat)))
        self.assertLess(np.max(np.abs(error[20:-20])), .5)

    def test_very_short_file(self):
        e = envelope([.2, .4], phase=np.zeros(2)).smoothed
        self.assertTrue(np.all(np.isfinite([*e.left, *e.phase])))


class TestSmoothPairs(unittest.TestCase):
    times = np.arange(0, 3, .005)

    def test_alternate_has_no_gap(self):
        p = smooth_pairs()
        p.alternate = True
        p.alternate_frequency = 1
        levels = np.array([p.levels(t) for t in self.times])
        self.assertGreater(np.min(np.max(levels, axis=1)), .7)
        self.assertLess(np.max(np.min(levels, axis=0)), .01)
        self.assertEqual(p.levels(10.25), (1, 0))       # the same side at the same time as in the previous version
        self.assertLess(np.max(np.abs(np.diff(levels, axis=0))), .03)

    def test_controls_glide(self):
        p = smooth_pairs(envelope(np.full(900, .9), np.full(900, .1)))
        changes = {1.0: ('swap', True), 1.5: ('balance', -.5), 2.0: ('alternate', True),
                   2.2: ('alternate_frequency', 1.0), 2.5: ('swap', False)}
        previous = p.levels(0)
        for t in self.times[1:]:
            for name, value in [v for k, v in changes.items() if abs(k - t) < 1e-6]:
                setattr(p, name, value)
            levels = p.levels(t)
            self.assertLess(np.max(np.abs(np.subtract(levels, previous))), .1, t)
            previous = levels

    def test_controls_arrive(self):
        p = smooth_pairs(envelope(np.full(900, .8), np.full(900, .4)))
        p.levels(0)
        p.swap = True
        p.balance = .5
        for t in self.times:
            p.levels(t)
        np.testing.assert_allclose(p.levels(3), (.2, .8), atol=1e-6)

    def test_never_stronger_than_the_volume(self):
        rng = np.random.default_rng(1)
        p = smooth_pairs(envelope(rng.random(600), rng.random(600), rng.random(600) * 6))
        p.alternate = True
        for t in self.times:
            self.assertLessEqual(p.output(t)[1], 1)
            self.assertLessEqual(p.output_threephase(t)[2], 1)

    def test_switch_fades_out_and_in(self):
        for smooth in (False, True):
            p = StereoPairs()
            p.smooth = not smooth
            self.assertEqual(p.output(9)[1], 1)
            p.fade_out(10)
            self.assertEqual(p.output(10)[1], 1)
            self.assertEqual(p.output(10.2)[1], 0)
            p.set_smooth(smooth, 10.25)
            self.assertEqual(p.output(10.25)[1], 0)
            self.assertAlmostEqual(p.output(10.75)[1], .5)
            self.assertEqual(p.output(11.3)[1], 1)

    def test_no_output_while_muted(self):
        p = smooth_pairs()
        p.muted = True
        self.assertEqual((p.output(5)[1], p.output_threephase(5)[2]), (0, 0))


class TestSmoothPulse(unittest.TestCase):
    def test_sharp_pulses_are_changed(self):
        self.assertEqual(smooth_pulse_settings(*SHARP), ROUND)
        self.assertEqual(smooth_pulse_settings(1200, 80, 4, 15, 1), (1200, 80, 4, 15, 10))

    def test_smooth_pulses_are_not(self):
        for values in ((740, 70, 8.8, 9, 10.3), (610, 70, 5, 10, 10)):
            self.assertEqual(smooth_pulse_settings(*values), values)


class SmoothWindowTestCase(WindowTestCase):
    def setUp(self):
        super().setUp()
        self.use_device(FOUR)
        self.pairs = self.window.page_file.stereo_pairs
        self.addCleanup(self.window.signal_switch_timer.stop)

    def set_pulse(self, previous, smooth):
        for group, values in ((settings.PULSE_SETTINGS, previous), (settings.PULSE_SETTINGS_SMOOTH, smooth)):
            for setting, value in zip(group, values):
                setting.set(float(value))
        self.window.tab_pulse_settings.load_settings()

    def pulse(self):
        w = self.window.tab_pulse_settings
        return tuple(x.value() for x in (w.carrier, w.pulse_freq_slider, w.pulse_width_slider,
                                         w.pulse_interval_random, w.pulse_rise_time))

    def switch(self, smooth):
        self.window.signal_switch.buttons[smooth].click()


class TestSwitch(SmoothWindowTestCase):
    def test_both_versions_keep_their_pulse_settings(self):
        self.set_pulse(SHARP, ROUND)
        self.assertEqual(self.pulse(), SHARP)
        self.switch(True)
        self.assertTrue(self.pairs.smooth)
        self.assertEqual(self.pulse(), ROUND)
        self.assertEqual(self.window.tab_pulse_settings.axis_carrier_frequency.last_value(), 900)
        self.assertIn('Smooth', self.window.tab_pulse_settings.groupbox.title())
        self.window.tab_pulse_settings.carrier.setValue(950)
        self.switch(False)
        self.assertFalse(self.pairs.smooth)
        self.assertEqual(self.pulse(), SHARP)
        self.switch(True)
        self.assertEqual(self.pulse()[0], 950)
        self.window.save_settings()
        self.assertEqual((settings.pulse_carrier_frequency.get(), settings.pulse_smooth_carrier_frequency.get()),
                         (700, 950))

    def test_running_signal_fades_out_before_the_change(self):
        self.set_pulse(SHARP, ROUND)
        self.window.comboBox_patternSelect.setCurrentText('audio file')
        self.pairs.set_smooth(False, 0)
        self.window.output_device = device = mock.Mock()
        self.addCleanup(setattr, self.window, 'output_device', None)
        self.switch(True)
        self.assertEqual((self.pulse(), self.pairs.smooth), (SHARP, False))
        deadline = time.time() + 5
        while self.window.signal_switch_timer.isActive():
            self.assertLess(time.time(), deadline)
            before = self.pairs.output(time.time())[1]
            app.processEvents()
        self.assertEqual(before, 0)
        self.assertEqual((self.pulse(), self.pairs.smooth), (ROUND, True))
        self.assertLess(self.pairs.output(time.time())[1], .3)
        device.stop.assert_not_called()

    def test_changing_your_mind(self):
        self.window.output_device = mock.Mock()
        self.addCleanup(setattr, self.window, 'output_device', None)
        self.switch(True)
        self.switch(False)
        self.window.refresh_signal()        # what the timer does
        self.assertFalse(self.pairs.smooth)
        self.assertEqual(self.pairs.output(time.time() + 2)[1], 1)

    def test_only_for_devices_that_play_files(self):
        self.set_pulse(SHARP, ROUND)
        self.switch(True)
        for device, waveform, available in ((DeviceType.AUDIO_THREE_PHASE, WaveformType.PULSE_BASED, False),
                                            (THREE, WaveformType.PULSE_BASED, True)):
            self.use_device(device, waveform)
            self.assertEqual(self.window.signal_switch_action.isVisible(), available)
            self.assertEqual(self.pairs.smooth, available)
            self.assertEqual(self.pulse(), ROUND if available else SHARP)


class TestSmoothPresets(SmoothWindowTestCase):
    def test_preset_has_both_versions(self):
        self.set_pulse(SHARP, ROUND)
        self.switch(True)
        self.save('a')
        self.set_pulse((600, 50, 6, 5, 5), (800, 60, 7, 6, 6))
        self.load('a')
        self.assertEqual(self.errors, [])
        self.assertEqual(self.widget.label.text(), "Loaded 'a'.")
        self.assertEqual(self.pulse(), ROUND)
        self.assertTrue(self.pairs.smooth)      # presets don't change the switch
        self.switch(False)
        self.assertEqual(self.pulse(), SHARP)

    def test_presets_from_before(self):
        self.set_pulse(SHARP, SHARP)
        self.save('sharp')
        self.set_pulse((740, 70, 8.8, 9, 10), SHARP)
        self.save('tuned')
        with open('presets.json') as f:
            data = json.load(f)
        for preset in data['presets']:
            preset['values'] = {k: v for k, v in preset['values'].items() if not k.startswith('pulse_smooth/')}
        with open('presets.json', 'w') as f:
            json.dump(data, f)
        self.widget.store = PresetStore()
        self.switch(True)
        for name, previous, smooth in (('sharp', SHARP, ROUND), ('tuned', (740, 70, 8.8, 9, 10), (740, 70, 8.8, 9, 10))):
            self.load(name)
            self.assertEqual(self.widget.label.text(), f"Loaded '{name}'.")
            self.assertEqual(self.pulse(), smooth)
            self.switch(False)
            self.assertEqual(self.pulse(), previous)
            self.switch(True)

    def test_new_file(self):
        self.switch(True)
        presets, _ = set_up_for_file(self.window, envelope(np.ones(9)), 'a')
        self.assertEqual(self.pulse(), ROUND)
        for preset in presets:
            for group, values in ((settings.PULSE_SETTINGS, SHARP), (settings.PULSE_SETTINGS_SMOOTH, ROUND)):
                self.assertEqual(tuple(preset.values[s.key] for s in group), values)


class TestTransmission(SmoothWindowTestCase):
    """What is sent to the device"""
    def start(self, source, device_type=FOUR):
        self.use_device(device_type)
        self.switch(True)
        self.window.comboBox_patternSelect.setCurrentText('audio file')
        self.window.doubleSpinBox_volume.setValue(50)
        factory = self.window.create_algorithm_factory()
        create = factory.create_focstim_4phase_pulsebased if device_type == FOUR else factory.create_focstim_3phase_pulsebased
        time.sleep(.05)
        self.window.tab_volume.axis_inactivity_volume.add(1)
        self.device = FOCStimProtoDevice()
        self.device.print_data_rate_timer.stop()
        self.device.api = mock.Mock(pending_requests={})
        self.device.algorithm = create(DeviceConfiguration.from_settings())
        self.now = time.time() + 100
        self.pairs.set_source(source, 0)
        self.addCleanup(self.pairs.set_source, None, 0)
        self.pairs.restart(self.now)

    def tick(self, elapsed=.016, interval=30):
        self.now += elapsed
        self.device.api.request_axis_move_to.reset_mock()
        with mock.patch('time.time', return_value=self.now), mock.patch('time.monotonic', return_value=self.now):
            self.device.transmit_dirty_params(interval)
        return {c.args[0]: c.args[1:] for c in self.device.api.request_axis_move_to.call_args_list}

    def test_levels_glide(self):
        ramp = envelope(np.linspace(.1, 1, 2000), np.ones(2000), np.linspace(0, 60, 2000))
        for device_type, axis, count in ((FOUR, AxisType.AXIS_ELECTRODE_1_POWER, 15),
                                         (THREE, AxisType.AXIS_POSITION_ALPHA, 12)):
            self.start(ramp, device_type)
            first = self.tick(interval=0)
            self.assertEqual(len(first), count)
            self.assertEqual({interval for _, interval in first.values()}, {0})
            self.tick()
            self.assertEqual(self.tick(.1)[axis][1], 100)       # longer after a delay
            seen = [self.tick() for _ in range(20)]
            self.assertEqual({s[axis][1] for s in seen if axis in s}, {20})

    def test_repeats_are_spread_out(self):
        self.start(envelope(np.full(2000, .7)))
        self.tick(interval=0)
        count = {}
        for i in range(int(5 / .016)):
            if i % 60 == 0:
                self.device.clear_dirty_params()
            sent = self.tick()
            self.assertLessEqual(len(sent), 1)
            for axis in sent:
                count[axis] = count.get(axis, 0) + 1
        self.assertEqual(len(count), 15)
        self.assertGreaterEqual(min(count.values()), 3)

    def test_small_changes_are_not_lost(self):
        self.start(envelope(np.linspace(.5, .55, 2000)))
        device = {}
        for i in range(600):
            device.update({axis: value for axis, (value, _) in self.tick().items()})
            with mock.patch('time.time', return_value=self.now):
                wanted = self.device.algorithm.parameter_dict()
            self.assertAlmostEqual(device[AMPS], wanted[AMPS], delta=.0001 + 1e-9)

    def test_off_is_exactly_zero(self):
        self.start(envelope(np.full(2000, .7)))
        self.tick()
        self.pairs.fade_out(self.now)
        sent = [self.tick() for _ in range(12)]
        self.assertEqual([s[AMPS][0] for s in sent if AMPS in s][-1], 0)

    def test_previous_version_gets_all_values_after_the_switch(self):
        rng = np.random.default_rng(1)
        self.start(envelope(rng.random(2000), rng.random(2000)))
        device = {}
        for i in range(400):
            if i == 200:
                self.pairs.set_smooth(False, self.now)
            device.update({axis: value for axis, (value, _) in self.tick().items()})
        with mock.patch('time.time', return_value=self.now):
            self.assertEqual(device, self.device.algorithm.parameter_dict())


if __name__ == '__main__':
    unittest.main()
