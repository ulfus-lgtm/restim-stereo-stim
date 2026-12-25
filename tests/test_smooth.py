"""The smooth and the soft version of the signal, and the switch between the versions"""
import json
import time
import unittest
from unittest import mock

import numpy as np

from window_test_case import WindowTestCase, app

from device.focstim.constants_pb2 import AxisType
from device.focstim.connection import Connection, OutputFade
from device.focstim.proto_device import FOCStimProtoDevice
from qt_ui import settings
from qt_ui.device_wizard.enums import DeviceConfiguration, DeviceType, WaveformType
from qt_ui.presets import PresetStore, set_up_for_file
from stim_math.pulse import convert_pulse_settings
from stim_math.signal_version import SignalVersion
from stim_math.stereo_envelope import StereoEnvelope
from stim_math.stereo_pairs import StereoPairs

THREE = DeviceType.FOCSTIM_THREE_PHASE
FOUR = DeviceType.FOCSTIM_FOUR_PHASE
AMPS = AxisType.AXIS_WAVEFORM_AMPLITUDE_AMPS
SHARP = (700, 200, 8, 0, 2)
ROUND = (900, 200, 5, 10, 10)
ROUND_SOFT = (900, 200, 5, 0, 10)
PREVIOUS, SMOOTH, SOFT = SignalVersion.PREVIOUS, SignalVersion.SMOOTH, SignalVersion.SOFT


def envelope(left, right=None, phase=None, rate=200):
    left = np.asarray(left, float)
    return StereoEnvelope(left, left if right is None else np.asarray(right, float), rate, 700, 700, phase)


def smooth_pairs(source=None, version=SMOOTH):
    p = StereoPairs()
    p.version = version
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

    def test_no_output_while_muted(self):
        p = smooth_pairs()
        p.muted = True
        self.assertEqual((p.output(5)[1], p.output_threephase(5)[2]), (0, 0))


class TestSoftPairs(unittest.TestCase):
    times = np.arange(0, 3, .016)

    def run_pairs(self, p, times=None):
        return np.array([p.shared_currents(t) for t in (self.times if times is None else times)])

    def test_level_stays_the_same(self):
        p = smooth_pairs(envelope(np.full(400, .8), np.full(400, .4), np.full(400, np.pi)), SOFT)
        np.testing.assert_allclose(self.run_pairs(p)[-1], (.4, .2, .2), atol=1e-6)
        p.envelope = None
        np.testing.assert_allclose(self.run_pairs(p)[-1], (.5, .5, .5 ** .5), atol=1e-6)

    def test_amount_is_adjustable(self):
        step = envelope(np.arange(600) >= 300)
        for smoothing in (.04, .2):
            for file_smoothing, transition_smoothing in ((smoothing, 0), (0, smoothing)):
                p = smooth_pairs(step, SOFT)
                p.file_smoothing, p.transition_smoothing = file_smoothing, transition_smoothing
                times = np.arange(1, 2.9, .001)
                left = self.run_pairs(p, times)[:, 0] * 2
                duration = times[np.argmax(left > .9)] - times[np.argmax(left > .1)]
                self.assertAlmostEqual(duration, smoothing, delta=.005)

    def test_smoothing_does_not_depend_on_the_speed(self):
        p = smooth_pairs(envelope(np.arange(600) >= 300), SOFT)
        p.transition_smoothing = 0
        p.set_speed(2, 0)
        times = np.arange(.3, 1.4, .001)      # not where the file repeats
        left = self.run_pairs(p, times)[:, 0] * 2
        self.assertAlmostEqual(times[np.argmax(left > .9)] - times[np.argmax(left > .1)], .04, delta=.005)

    def test_fast_beats_do_not_turn_into_slow_waves(self):
        t = np.arange(4000) / 200
        for beat in (28, 31, 45):
            p = smooth_pairs(envelope(np.ones(4000), phase=2 * np.pi * beat * t), SOFT)
            shared = self.run_pairs(p, np.arange(1, 10, 1 / 60))[30:, 2]
            self.assertLess(np.ptp(shared), .05)
            self.assertAlmostEqual(np.mean(shared), 2 / np.pi, delta=.02)

    def test_slow_beats_are_kept(self):
        t = np.arange(4000) / 200
        p = smooth_pairs(envelope(np.ones(4000), phase=2 * np.pi * 2 * t), SOFT)
        self.assertGreater(np.ptp(self.run_pairs(p, np.arange(1, 10, 1 / 60))[30:, 2]), .85)

    def test_currents_are_possible(self):
        """They add up to zero, so none is larger than the others together"""
        rng = np.random.default_rng(1)
        p = smooth_pairs(envelope(rng.random(600), rng.random(600), rng.random(600) * 6), SOFT)
        p.alternate = True
        for i, t in enumerate(self.times):
            p.swap = i % 50 > 25
            p.balance = np.sin(i / 20)
            currents = np.array(p.shared_currents(t))
            self.assertLessEqual(np.max(currents), np.sum(currents) - np.max(currents) + 1e-9)
            self.assertLessEqual(np.max(currents), 1)

    def test_no_steps_when_controls_change(self):
        p = smooth_pairs(envelope(np.full(900, .9), np.full(900, .1)), SOFT)
        levels = []
        for i in range(600):
            p.swap, p.balance, p.alternate = i % 100 > 50, (i // 70 % 3) - 1, i % 200 > 100
            levels.append(p.levels(i * .005))
        self.assertLess(np.max(np.abs(np.diff(levels, axis=0))), .1)

    def test_no_output_while_muted(self):
        p = smooth_pairs(version=SOFT)
        p.levels(0)
        p.muted = True
        self.assertEqual((p.output(.01)[1], p.output_threephase(.01)[2]), (0, 0))

    def test_new_file_does_not_start_with_the_level_of_the_old_file(self):
        p = smooth_pairs(version=SOFT)
        p.transition_smoothing = .2
        for t in np.arange(0, 1, .016):
            p.levels(t)
        p.muted = True      # while the new file is loading
        p.levels(1)
        p.set_source(envelope(np.ones(400)), 1.05)
        levels = [p.levels(t)[0] for t in np.arange(1.05, 1.3, .016)]
        self.assertLess(levels[0], .001)
        self.assertGreaterEqual(np.min(np.diff(levels)), 0)


class TestOutputFade(unittest.TestCase):
    def setUp(self):
        self.connection = Connection()
        self.fade = OutputFade(self.connection)
        self.updates = []
        self.now = 100.0

    def tick(self, answer=True):
        self.now += .016
        gain = self.fade.gain(self.now)
        update = self.connection.new_update()
        self.connection.message_sent(update)
        self.updates.append((update, self.now))
        self.fade.update_sent(update, gain)
        if answer:
            self.answer_all()
        return gain

    def answer_all(self):
        for update, sent_at in self.updates:
            self.connection.message_answered(update, sent_at, self.now)
        self.updates.clear()

    def test_normal_switch(self):
        self.assertEqual(self.tick(), 1)
        self.fade.fade_out(self.now)
        gains = []
        while not self.fade.is_silent(self.now):
            gains.append(self.tick())
        self.assertEqual(gains[-1], 0)
        self.assertLess(len(gains), 20)
        self.assertLess(np.max(-np.diff([1] + gains)), .12)
        self.fade.fade_in(self.now)
        self.assertFalse(self.fade.is_silent(self.now))
        gains = [self.tick() for _ in range(90)]
        self.assertEqual((gains[0], gains[-1]), (0, 1))
        self.assertLess(np.max(np.diff(gains)), .03)

    def test_connection_hangs(self):
        self.fade.fade_out(self.now)
        for _ in range(100):
            self.tick(answer=False)
            self.assertFalse(self.fade.is_silent(self.now))
        self.answer_all()
        self.assertFalse(self.fade.is_silent(self.now))     # the device can still be gliding to zero
        self.now += .11
        self.assertFalse(self.fade.is_silent(self.now - .11))
        self.assertTrue(self.fade.is_silent(self.now))

        self.fade.fade_in(self.now)
        self.assertEqual({self.tick(answer=False) for _ in range(100)}, {0})    # new waveform is not confirmed
        self.answer_all()
        self.assertEqual(max(self.tick() for _ in range(5)), 0)
        self.assertGreater(max(self.tick() for _ in range(80)), .9)

    def test_no_updates_are_sent(self):
        """The device does not get a zero, so the waveform must not change"""
        self.fade.fade_out(self.now)
        self.now += 60
        self.assertFalse(self.fade.is_silent(self.now))

    def test_switch_again_during_fade_in(self):
        self.fade.fade_out(self.now)
        while not self.fade.is_silent(self.now):
            self.tick()
        self.fade.fade_in(self.now)
        while (gain := self.tick()) < .5:
            pass
        self.fade.fade_out(self.now)
        self.assertLess(abs(self.tick() - gain), .1)
        while not self.fade.is_silent(self.now):
            self.assertLess(self.tick(), gain)

    def test_jitter(self):
        self.assertEqual(self.connection.jitter(), 0)
        for i in range(100):
            update = self.connection.new_update()
            self.connection.message_sent(update)
            self.connection.message_answered(update, i, i + (.09 if i % 5 == 0 else .02))
        self.assertEqual(self.connection.jitter(), 0)       # only the last 3 seconds count
        for i in range(100):
            update = self.connection.new_update()
            self.connection.message_sent(update)
            self.connection.message_answered(update, 200, 200 + (.09 if i % 5 == 0 else .02))
        self.assertAlmostEqual(self.connection.jitter(), .07)


class TestSmoothPulse(unittest.TestCase):
    def test_sharp_pulses_are_changed(self):
        self.assertEqual(convert_pulse_settings(SMOOTH, *SHARP), ROUND)
        self.assertEqual(convert_pulse_settings(SMOOTH, 1200, 80, 4, 15, 1), (1200, 80, 4, 15, 10))
        self.assertEqual(convert_pulse_settings(SOFT, *SHARP), ROUND_SOFT)      # not random
        self.assertEqual(convert_pulse_settings(PREVIOUS, *SHARP), SHARP)

    def test_smooth_pulses_are_not(self):
        for values in ((740, 70, 8.8, 9, 10.3), (610, 70, 5, 10, 10)):
            for version in SignalVersion:
                self.assertEqual(convert_pulse_settings(version, *values), values)


class SmoothWindowTestCase(WindowTestCase):
    def setUp(self):
        super().setUp()
        self.use_device(FOUR)
        self.pairs = self.window.page_file.stereo_pairs
        self.addCleanup(self.window.signal_switch_timer.stop)

    def set_pulse(self, previous, smooth, soft=ROUND_SOFT):
        for version, values in ((PREVIOUS, previous), (SMOOTH, smooth), (SOFT, soft)):
            for setting, value in zip(settings.PULSE_SETTINGS[version], values):
                setting.set(float(value))
        self.window.tab_pulse_settings.load_settings()

    def pulse(self):
        w = self.window.tab_pulse_settings
        return tuple(x.value() for x in (w.carrier, w.pulse_freq_slider, w.pulse_width_slider,
                                         w.pulse_interval_random, w.pulse_rise_time))

    def switch(self, version):
        self.window.signal_switch.buttons[version].click()


class TestSwitch(SmoothWindowTestCase):
    def test_versions_keep_their_pulse_settings(self):
        self.set_pulse(SHARP, ROUND)
        self.assertEqual(self.pulse(), SHARP)
        self.switch(SMOOTH)
        self.assertEqual(self.pairs.version, SMOOTH)
        self.assertEqual(self.pulse(), ROUND)
        self.assertEqual(self.window.tab_pulse_settings.axis_carrier_frequency.last_value(), 900)
        self.assertIn('Smooth', self.window.tab_pulse_settings.groupbox.title())
        self.window.tab_pulse_settings.carrier.setValue(950)
        self.switch(PREVIOUS)
        self.assertEqual(self.pairs.version, PREVIOUS)
        self.assertEqual(self.pulse(), SHARP)
        self.switch(SMOOTH)
        self.assertEqual(self.pulse()[0], 950)
        self.switch(SOFT)
        self.assertEqual(self.pulse(), ROUND_SOFT)
        self.window.save_settings()
        self.assertEqual((settings.pulse_carrier_frequency.get(), settings.pulse_smooth_carrier_frequency.get()),
                         (700, 950))

    def test_running_signal_waits_for_the_device(self):
        self.set_pulse(SHARP, ROUND)
        self.window.output_device = device = mock.Mock()
        self.addCleanup(setattr, self.window, 'output_device', None)
        device.is_silent.return_value = False
        self.switch(SOFT)
        device.fade_out.assert_called_once()
        self.window.finish_signal_switch()      # what the timer does
        self.assertEqual((self.pulse(), self.pairs.version), (SHARP, PREVIOUS))
        device.fade_in.assert_not_called()
        self.assertTrue(self.window.signal_switch_timer.isActive())

        device.fade_in.side_effect = lambda: self.assertEqual(self.pulse(), ROUND_SOFT)
        device.is_silent.return_value = True
        self.window.finish_signal_switch()
        self.assertEqual((self.pulse(), self.pairs.version), (ROUND_SOFT, SOFT))
        device.fade_in.assert_called_once()
        self.assertFalse(self.window.signal_switch_timer.isActive())
        device.stop.assert_not_called()

    def test_changing_your_mind(self):
        self.window.output_device = device = mock.Mock()
        self.addCleanup(setattr, self.window, 'output_device', None)
        self.switch(SMOOTH)
        self.switch(PREVIOUS)
        self.window.finish_signal_switch()
        self.assertEqual(self.pairs.version, PREVIOUS)
        device.fade_in.assert_called_once()     # else there would be no output anymore

    def test_device_stops_during_the_switch(self):
        self.window.output_device = mock.Mock()
        self.switch(SMOOTH)
        self.window.signal_stop()
        self.window.finish_signal_switch()
        self.assertEqual(self.pairs.version, SMOOTH)
        self.assertFalse(self.window.signal_switch_timer.isActive())

    def test_selection_from_before_the_soft_version(self):
        for smooth, version in ((True, SMOOTH), (False, PREVIOUS)):
            settings.signal_version.set('')
            settings.signal_smooth.set(smooth)
            self.assertEqual(settings.selected_signal(), version)
        settings.signal_version.set('soft')
        self.assertEqual(settings.selected_signal(), SOFT)

    def test_soft_controls(self):
        page = self.window.page_file
        self.assertFalse(page.soft_group.isEnabled())
        self.switch(SOFT)
        self.assertTrue(page.soft_group.isEnabled())
        page.file_smoothing_slider.setValue(120)
        page.transition_smoothing.setValue(75)
        self.assertEqual((self.pairs.file_smoothing, self.pairs.transition_smoothing), (.12, .075))
        self.save('a')
        page.file_smoothing.setValue(0)
        self.load('a')
        self.assertEqual((page.file_smoothing.value(), page.transition_smoothing_slider.value()), (120, 75))

    def test_only_for_devices_that_play_files(self):
        self.set_pulse(SHARP, ROUND)
        self.switch(SMOOTH)
        for device, waveform, available in ((DeviceType.AUDIO_THREE_PHASE, WaveformType.PULSE_BASED, False),
                                            (THREE, WaveformType.PULSE_BASED, True)):
            self.use_device(device, waveform)
            self.assertEqual(self.window.signal_switch_action.isVisible(), available)
            self.assertEqual(self.pairs.version, SMOOTH if available else PREVIOUS)
            self.assertEqual(self.pulse(), ROUND if available else SHARP)


class TestSmoothPresets(SmoothWindowTestCase):
    def test_preset_has_both_versions(self):
        self.set_pulse(SHARP, ROUND)
        self.switch(SMOOTH)
        self.save('a')
        self.set_pulse((600, 50, 6, 5, 5), (800, 60, 7, 6, 6))
        self.load('a')
        self.assertEqual(self.errors, [])
        self.assertEqual(self.widget.label.text(), "Loaded 'a'.")
        self.assertEqual(self.pulse(), ROUND)
        self.assertEqual(self.pairs.version, SMOOTH)      # presets don't change the switch
        self.switch(PREVIOUS)
        self.assertEqual(self.pulse(), SHARP)

    def test_presets_from_before(self):
        self.set_pulse(SHARP, SHARP)
        self.save('sharp')
        self.set_pulse((740, 70, 8.8, 9, 10), SHARP)
        self.save('tuned')
        with open('presets.json') as f:
            data = json.load(f)
        for preset in data['presets']:
            preset['values'] = {k: v for k, v in preset['values'].items()
                                if not k.startswith(('pulse_smooth/', 'pulse_soft/', 'signal_soft/'))}
        with open('presets.json', 'w') as f:
            json.dump(data, f)
        self.widget.store = PresetStore()
        self.switch(SMOOTH)
        for name, previous, smooth in (('sharp', SHARP, ROUND), ('tuned', (740, 70, 8.8, 9, 10), (740, 70, 8.8, 9, 10))):
            self.load(name)
            self.assertEqual(self.widget.label.text(), f"Loaded '{name}'.")
            self.assertEqual(self.pulse(), smooth)
            self.switch(PREVIOUS)
            self.assertEqual(self.pulse(), previous)
            self.switch(SMOOTH)

    def test_new_file(self):
        self.switch(SMOOTH)
        presets, _ = set_up_for_file(self.window, envelope(np.ones(9)), 'a')
        self.assertEqual(self.pulse(), ROUND)
        for preset in presets:
            for version, values in ((PREVIOUS, SHARP), (SMOOTH, ROUND), (SOFT, ROUND_SOFT)):
                self.assertEqual(tuple(preset.values[s.key] for s in settings.PULSE_SETTINGS[version]), values)


class TestTransmission(SmoothWindowTestCase):
    """What is sent to the device"""
    def start(self, source, device_type=FOUR, version=SMOOTH):
        self.use_device(device_type)
        self.switch(version)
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

    def test_soft_glides_longer_with_an_irregular_connection(self):
        rng = np.random.default_rng(1)
        for version, longer in ((SMOOTH, False), (SOFT, True)):
            self.start(envelope(rng.random(2000), rng.random(2000)), version=version)
            self.tick(interval=0)
            self.assertEqual(self.tick()[AMPS][1], 20)
            self.device.connection.jitter = lambda: .06
            self.assertEqual(self.tick()[AMPS][1], 50 if longer else 20)
            for _ in range(200):
                self.tick()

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
        self.device.output_fade.fade_out(self.now)
        sent = [self.tick() for _ in range(12)]
        self.assertEqual([s[AMPS][0] for s in sent if AMPS in s][-1], 0)

    def test_previous_version_gets_all_values_after_the_switch(self):
        rng = np.random.default_rng(1)
        self.start(envelope(rng.random(2000), rng.random(2000)))
        device = {}
        for i in range(400):
            if i == 200:
                self.pairs.version = PREVIOUS
            device.update({axis: value for axis, (value, _) in self.tick().items()})
        with mock.patch('time.time', return_value=self.now):
            self.assertEqual(device, self.device.algorithm.parameter_dict())


if __name__ == '__main__':
    unittest.main()
