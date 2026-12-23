import gzip
import json
import os
import re
import time
import unittest
from unittest import mock

import numpy as np
import soundfile as sf

from window_test_case import TMP, WindowTestCase, app

from device.focstim.constants_pb2 import AxisType
from device.focstim.proto_device import FOCStimProtoDevice
from qt_ui import settings
from qt_ui.device_wizard.enums import DeviceConfiguration, DeviceType, WaveformType
from qt_ui.presets import PresetStore
from qt_ui.widgets import threephase_widget
from stim_math import stereo_file
from stim_math.stereo_envelope import StereoEnvelope, StereoEnvelopeError, load_stereo_envelope
from stim_math.stereo_pairs import StereoPairs

SAMPLERATE = 22050


def timeline(seconds):
    return np.arange(int(seconds * SAMPLERATE)) / SAMPLERATE


def sine(t, amplitude=1.0, frequency=800):
    return amplitude * np.sin(2 * np.pi * frequency * t)


def write(name, *channels, samplerate=SAMPLERATE):
    path = os.path.join(TMP, name)
    sf.write(path, np.column_stack(channels), samplerate)
    return path


def thump(t):
    """10 Hz, between 0.3 and 0.9, with 10 ms ramps"""
    return np.interp(t * 10 % 1, [0, .1, .5, .6, 1], [.3, .9, .9, .3, .3])


class TestEnvelope(unittest.TestCase):
    def test_channels_are_independent(self):
        t = timeline(3)
        e = load_stereo_envelope(write('a.wav', sine(t, thump(t)), sine(t, 0.45)))
        self.assertAlmostEqual(e.duration, 3, delta=0.01)
        self.assertAlmostEqual(e.levels(1.035)[0], 1.0, delta=0.03)
        self.assertAlmostEqual(e.levels(1.080)[0], 1 / 3, delta=0.03)
        for position in (1.035, 1.080):
            self.assertAlmostEqual(e.levels(position)[1], 0.5, delta=0.03)
        self.assertAlmostEqual(e.carrier_left, 800, delta=2)
        self.assertAlmostEqual(e.carrier_right, 800, delta=2)

    def test_square_wave_is_stronger_than_sine_with_same_peak(self):
        t = timeline(2)
        e = load_stereo_envelope(write('a.wav', sine(t, .5), .5 * np.sign(np.sin(2 * np.pi * 800 * t + .1))))
        left, right = e.levels(1)
        self.assertAlmostEqual(right, 1, delta=0.02)
        self.assertAlmostEqual(left, 1 / 1.445, delta=0.03)     # low-pass response, tau = 355 us

    def test_mono_plays_on_both_sides(self):
        e = load_stereo_envelope(write('a.wav', sine(timeline(1))))
        np.testing.assert_array_equal(e.left, e.right)

    def test_silent_channel(self):
        t = timeline(1)
        e = load_stereo_envelope(write('a.wav', sine(t), 0 * t))
        self.assertEqual(e.levels(.5)[1], 0)
        self.assertIsNone(e.carrier_right)

    def test_click_does_not_weaken_the_file(self):
        t = timeline(5)
        x = sine(t, .3)
        x[30000:30010] = 1
        e = load_stereo_envelope(write('a.wav', x, sine(t, .3)))
        self.assertGreater(e.levels(4)[1], .97)

    def test_dc_offset_is_ignored(self):
        t = timeline(2)
        e = load_stereo_envelope(write('a.wav', sine(t, .4), sine(t, .4) + .5))
        left, right = e.levels(1)
        self.assertAlmostEqual(left, right, delta=0.01)

    def test_repeats(self):
        e = StereoEnvelope(np.array([0, 1.]), np.array([1., 0]), 1, None, None)
        self.assertEqual(e.levels(0), e.levels(2000))
        self.assertEqual(e.levels(1.5), (.5, .5))

    def test_unusable_files(self):
        t = timeline(1)
        with open(os.path.join(TMP, 'text.mp3'), 'w') as f:
            f.write('not audio')
        for path in (os.path.join(TMP, 'missing.wav'), os.path.join(TMP, 'text.mp3'),
                     write('silent.wav', 0 * t, 0 * t), write('empty.wav', t[:0], t[:0])):
            with self.subTest(path=path), self.assertRaises(StereoEnvelopeError):
                load_stereo_envelope(path)

    def test_invalid_samples(self):
        t = timeline(1)
        x = sine(t, .5)
        x[100:200] = np.nan
        x[300] = np.inf
        path = os.path.join(TMP, 'nan.wav')
        sf.write(path, np.column_stack((x, x)), SAMPLERATE, subtype='FLOAT')
        e = load_stereo_envelope(path)
        self.assertTrue(np.all(np.isfinite(e.left)))


class TestStereoPairs(unittest.TestCase):
    def test_balance_only_reduces(self):
        p = StereoPairs()
        for balance, expected in ((0, (1, 1)), (-1, (1, 0)), (1, (0, 1)), (.25, (.75, 1))):
            p.balance = balance
            self.assertEqual(p.levels(0), expected)

    def test_balance_never_boosts_a_quiet_file(self):
        p = StereoPairs()
        p.set_source(StereoEnvelope(np.array([.4, .4]), np.array([.2, .2]), 1, None, None), 0)
        for balance, expected in ((-.5, (.4, .1)), (.5, (.2, .2))):
            p.balance = balance
            np.testing.assert_allclose(p.levels(10), expected)

    def test_common_level_goes_to_volume(self):
        p = StereoPairs()
        p.set_source(StereoEnvelope(np.array([.4, .4]), np.array([.2, .2]), 1, None, None), 0)
        position, volume = p.output(10)
        self.assertAlmostEqual(volume, .4)
        np.testing.assert_allclose(position, (1, 1, .5, .5))

    def test_swap_exchanges_the_channels_but_not_the_balance(self):
        p = StereoPairs()
        p.set_source(StereoEnvelope(np.array([.4, .4]), np.array([.2, .2]), 1, None, None), 0)
        p.swap = True
        self.assertEqual(p.levels(10), (.2, .4))
        p.balance = -.5     # still weakens CD
        self.assertEqual(p.levels(10), (.2, .2))

    def test_alternate_never_overlaps(self):
        p = StereoPairs()
        p.alternate = True
        levels = np.array([p.levels(t) for t in np.arange(0, 2, .001)])
        self.assertEqual(np.max(np.min(levels, axis=1)), 0)
        np.testing.assert_array_equal(np.max(levels, axis=0), (1, 1))

    def test_new_source_fades_in(self):
        p = StereoPairs()
        p.set_source(None, 100)
        self.assertEqual(p.output(100)[1], 0)
        self.assertAlmostEqual(p.output(101)[1], .5)
        self.assertEqual(p.output(103)[1], 1)

    def test_speed_change_does_not_jump(self):
        p = StereoPairs()
        p.restart(100)
        p.set_speed(2, 110)
        self.assertEqual(p.position(110), 10)
        self.assertEqual(p.position(111), 12)

    def test_muted(self):
        p = StereoPairs()
        p.muted = True
        self.assertEqual(p.output(0)[1], 0)


def waves(t, beat=3.0):
    """665 Hz left, slightly higher right"""
    return sine(t, .8, 665), sine(t, .8, 665 + beat)


class TestSharedElectrode(unittest.TestCase):
    def pairs(self, left, right, phase):
        p = StereoPairs()
        p.set_source(StereoEnvelope(np.array([left] * 2), np.array([right] * 2), 1, None, None,
                                    np.array([phase] * 2)), 0)
        return p

    def test_currents(self):
        for left, right, phase, common in ((1, 1, 0, 2), (1, 1, np.pi, 0), (1, 1, np.pi * 2 / 3, 1),
                                           (1, .5, np.pi, .5), (.6, .8, np.pi / 2, 1)):
            with self.subTest(left=left, right=right, phase=phase):
                np.testing.assert_allclose(self.pairs(left, right, phase).shared_currents(10),
                                           (left / 2, right / 2, common / 2), atol=1e-9)

    def test_waves_in_file(self):
        e = load_stereo_envelope(write('waves.wav', *waves(timeline(5))))
        self.assertAlmostEqual(e.beat_range()[0], 3, delta=.05)
        self.assertAlmostEqual(e.beat_range()[1], 3, delta=.05)
        p = StereoPairs()
        p.set_source(e, 0)
        times = np.arange(5.5, 9.5, .005)
        common = [p.shared_currents(t)[2] for t in times]
        # the audio is sampled in the center of the analysis window, 7.5 ms earlier
        expected = np.abs(np.cos(np.pi * 3 * (times - 5 - .005)))
        np.testing.assert_allclose(common, expected, atol=.06)

    def test_no_phase_for_unrelated_channels(self):
        t = timeline(2)
        e = load_stereo_envelope(write('a.wav', sine(t, .5, 600), sine(t, .5, 900)))
        self.assertIsNone(e.phase)
        self.assertIsNone(e.beat_range())
        self.assertIsNone(load_stereo_envelope(write('b.wav', sine(t), 0 * t)).phase)


def position_to_currents(alpha, beta):
    """What the FOC-Stim does with a position (threephase_math.cpp), without calibration"""
    angle = np.degrees(np.arctan2(beta, alpha))
    result = np.zeros(3)
    distance = [abs((angle - x + 180) % 360 - 180) for x in (0, 120, 240)]
    first, second, third = np.argsort(distance)
    t = 1 - distance[first] / 60
    result[[first, second, third]] = 1, 1 - t * t / 2, t * t / 2
    radius = np.hypot(alpha, beta)
    return result * radius + 1 - radius


class TestThreephase(unittest.TestCase):
    def test_all_ratios(self):
        for left in np.linspace(0, 1, 9):
            for right in np.linspace(0, 1, 9):
                for phase in np.linspace(0, 2 * np.pi, 13):
                    p = StereoPairs()
                    p.set_source(StereoEnvelope(np.full(9, left), np.full(9, right), 1, 800, 800, np.full(9, phase)), 0)
                    alpha, beta, volume = p.output_threephase(5)
                    expected = np.array((left, right, abs(left + right * np.exp(1j * phase)))) / 2
                    self.assertLessEqual(volume, 1)
                    self.assertLessEqual(np.hypot(alpha, beta), 1 + 1e-9)
                    np.testing.assert_allclose(position_to_currents(alpha, beta) * volume, expected, atol=1e-6)

    def test_silence_keeps_the_position(self):
        p = StereoPairs()
        p.balance = -1
        position = p.output_threephase(10)[:2]
        p.muted = True
        self.assertEqual(p.output_threephase(11), (*position, 0))


class TestStereoFile(unittest.TestCase):
    def test_round_trip(self):
        t = timeline(6)
        left, right = waves(t, 3 + t / 4)
        path = write('Round.Trip.wav', left * thump(t), right)
        original = load_stereo_envelope(path)
        output = stereo_file.convert(path)
        self.assertEqual(os.path.basename(output), 'Round.Trip.rstim')
        e = stereo_file.load(output)
        np.testing.assert_allclose(e.left, original.left, atol=.011)
        np.testing.assert_allclose(e.right, original.right, atol=.011)
        np.testing.assert_allclose(e.phase, original.phase, atol=.056)
        self.assertEqual((e.rate, e.carrier_left, e.carrier_right),
                         (original.rate, original.carrier_left, original.carrier_right))
        self.assertLess(os.path.getsize(output), os.path.getsize(path) / 50)

    def test_without_phase(self):
        t = timeline(1)
        e = stereo_file.load(stereo_file.convert(write('mono side.wav', sine(t), 0 * t)))
        self.assertIsNone(e.phase)
        self.assertIsNone(e.carrier_right)
        self.assertEqual(e.levels(.5)[1], 0)

    def test_damaged_files(self):
        t = timeline(1)
        good = stereo_file.convert(write('good.wav', *waves(t)))
        with open(good, 'rb') as f:
            content = f.read()
        data = json.loads(gzip.decompress(content))
        damaged = {
            'missing': None, 'empty': b'', 'text': b'hello', 'cut': content[:len(content) // 2],
            'not json': gzip.compress(b'hello'), 'list': gzip.compress(b'[]'),
        }
        for name, change in {'format': {'format': 'x'}, 'version': {'version': 99}, 'points': {'points': 10 ** 12},
                             'rate': {'rate': 0}, 'no curve': {'left': {'t': [], 'v': []}},
                             'backwards': {'left': {'t': [0, -1, data['points']], 'v': [1, 1, 1]}},
                             'infinite': {'left': {'t': [0, data['points'] - 1], 'v': [1, float('inf')]}},
                             'length': {'right': {'t': [0, 1], 'v': [1, 1]}},
                             'text value': {'phase': {'t': ['a'], 'v': ['b']}}}.items():
            damaged[name] = gzip.compress(json.dumps({**data, **change}).encode())
        for name, content in damaged.items():
            path = os.path.join(TMP, f'damaged {name}.rstim')
            if content is not None:
                with open(path, 'wb') as f:
                    f.write(content)
            with self.subTest(name), self.assertRaises(StereoEnvelopeError):
                stereo_file.load(path)


class TestIntegration(WindowTestCase):
    def setUp(self):
        super().setUp()
        self.use_device(DeviceType.FOCSTIM_FOUR_PHASE)
        self.panel = self.window.page_file
        self.addCleanup(self.panel.set_file, '')
        self.window.comboBox_patternSelect.setCurrentText('audio file')
        self.window.doubleSpinBox_volume.setValue(50)
        factory = self.window.create_algorithm_factory()
        self.algorithm = factory.create_focstim_4phase_pulsebased(DeviceConfiguration.from_settings())
        time.sleep(0.05)    # axes take effect after 1/30 s

    def output(self, at_time):
        self.window.tab_volume.axis_inactivity_volume.add(1)    # as if the slow start is finished
        with mock.patch('time.time', return_value=at_time):
            d = self.algorithm.parameter_dict()
        return ([float(d[a]) for a in (AxisType.AXIS_ELECTRODE_1_POWER, AxisType.AXIS_ELECTRODE_2_POWER,
                                       AxisType.AXIS_ELECTRODE_3_POWER, AxisType.AXIS_ELECTRODE_4_POWER)],
                float(d[AxisType.AXIS_WAVEFORM_AMPLITUDE_AMPS]))

    def wait_for_file(self):
        deadline = time.time() + 10
        while self.panel.stereo_pairs.muted and 'Loading' in self.panel.label_file.text():
            self.assertLess(time.time(), deadline)
            app.processEvents()
            time.sleep(.005)

    def load_file(self, path):
        self.panel.set_file(path)
        self.assertEqual(self.output(time.time())[1], 0)    # no output while loading
        self.wait_for_file()

    def test_file_controls_position_and_volume(self):
        full = self.output(time.time() + 10)[1]
        self.assertGreater(full, 0)
        t = timeline(2)
        self.load_file(write('lr.wav', sine(t, thump(t)), sine(t, .6)))
        self.assertIn('left: 800 Hz, level 33% to 100%', self.panel.label_file.text())

        start = time.time() + 10
        self.panel.stereo_pairs.restart(start)
        position, amps = self.output(start + 1.035)
        np.testing.assert_allclose(position, (1, 1, .667, .667), atol=.03)
        self.assertAlmostEqual(amps, full, delta=.03 * full)
        position, amps = self.output(start + 1.080)
        np.testing.assert_allclose(position, (.5, .5, 1, 1), atol=.03)
        self.assertAlmostEqual(amps, .667 * full, delta=.03 * full)

    def test_never_exceeds_the_volume_of_other_patterns(self):
        full = self.output(time.time() + 10)[1]
        for balance in (-100, -30, 0, 60):
            self.panel.balance.setValue(balance)
            for alternate in (False, True):
                self.panel.alternate.setChecked(alternate)
                for t in np.arange(0, 1, .013):
                    self.assertLessEqual(self.output(time.time() + 10 + t)[1], full + 1e-9)

    def test_other_patterns_are_not_affected(self):
        self.panel.set_file('')
        self.panel.balance.setValue(-100)
        self.window.comboBox_patternSelect.setCurrentText('mouse')
        self.window.motion_4.mouse_event(.2, 1, .3, .4)
        position, _ = self.output(time.time() + 1)
        np.testing.assert_allclose(position, (.2, 1, .3, .4))

    def test_levels_are_sent_without_smoothing(self):
        def sent_intervals():
            device = FOCStimProtoDevice()
            device.api = mock.Mock(pending_requests={})
            device.algorithm = self.algorithm
            device.transmit_dirty_params()
            device.print_data_rate_timer.stop()
            return {call.args[0]: call.args[2] for call in device.api.request_axis_move_to.call_args_list}

        levels = (AxisType.AXIS_ELECTRODE_1_POWER, AxisType.AXIS_ELECTRODE_4_POWER,
                  AxisType.AXIS_WAVEFORM_AMPLITUDE_AMPS)
        intervals = sent_intervals()
        self.assertEqual([intervals[axis] for axis in levels], [0, 0, 0])
        self.assertEqual(intervals[AxisType.AXIS_CARRIER_FREQUENCY_HZ], 30)
        self.window.comboBox_patternSelect.setCurrentText('mouse')
        intervals = sent_intervals()
        self.assertEqual([intervals[axis] for axis in levels], [30, 30, 30])

    def test_equal_channels_are_not_inactive(self):
        t = timeline(2)
        self.load_file(write('mono.wav', sine(t, thump(t))))
        start = time.time() + 10
        self.panel.stereo_pairs.restart(start)
        seen = []
        for offset in (.035, .080):
            with mock.patch('time.time', return_value=start + offset):
                self.window.motion_4.timeout()
            seen.append(self.window.intensity_a.last_value())
        self.assertGreater(abs(seen[0] - seen[1]), .5)

    def test_display_shows_the_same_ratio_as_the_device(self):
        t = timeline(2)
        self.load_file(write('quiet left.wav', sine(t, .2), sine(t, .1) + (t > 1.5) * sine(t, .7)))
        shown = []
        self.window.motion_4.position_updated.connect(lambda *x: shown.append(x))
        start = time.time() + 10
        self.panel.stereo_pairs.restart(start)
        position, _ = self.output(start + 1)
        with mock.patch('time.time', return_value=start + 1):
            self.window.motion_4.timeout()
        np.testing.assert_allclose(shown[-1], position)

    def test_silence_can_be_displayed(self):
        self.window.graphicsView_fourphase.set_electrode_intensities(0, 0, 0, 0)

    def test_convert_and_play(self):
        t = timeline(4)
        path = write('tide.wav', *waves(t))
        messages, questions = [], []
        self.panel.show_message = messages.append
        self.panel.confirm = lambda text: questions.append(text)     # answer: no

        def convert(paths):
            self.panel.convert_files(paths)
            deadline = time.time() + 10
            while not self.panel.button_convert.isEnabled():
                self.assertLess(time.time(), deadline)
                app.processEvents()
                time.sleep(.005)

        convert([path, os.path.join(TMP, 'nothing.wav')])
        self.assertEqual(questions, [])
        self.assertIn('→ tide.rstim', messages[0])
        self.assertIn('nothing.wav: cannot read', messages[0])
        convert([path])
        self.assertEqual((len(questions), len(messages)), (1, 1))    # asks before replacing

        self.load_file(os.path.join(TMP, 'tide.rstim'))
        self.assertIn('3.0 to 3.0 waves per second', self.panel.label_file.text())
        stereo_pairs = self.panel.stereo_pairs
        start = time.time() + 10
        stereo_pairs.restart(start)
        common = [stereo_pairs.shared_currents(start + x)[2] for x in np.arange(1, 2, .01)]
        self.assertLess(min(common), .1 * max(common))

    def test_missing_file_gives_no_output(self):
        self.load_file(os.path.join(TMP, 'missing.wav'))
        self.assertIn('no output', self.panel.label_file.text())
        self.assertEqual(self.output(time.time() + 10)[1], 0)

    def test_result_of_previous_file_is_ignored(self):
        t = timeline(1)
        self.panel.set_file(write('old.wav', sine(t), 0 * t))
        self.panel.set_file('')
        for _ in range(40):
            app.processEvents()
            time.sleep(.005)
        self.assertIsNone(self.panel.stereo_pairs.envelope)
        self.assertEqual(self.panel.label_file.text(), "No file. The pattern 'audio file' has a constant level.")

    def test_start_plays_from_the_beginning(self):
        self.panel.stereo_pairs.restart(0)
        with mock.patch('qt_ui.mainwindow.DeviceConfiguration.from_settings', side_effect=InterruptedError):
            with self.assertRaises(InterruptedError):   # do not really start
                self.window.signal_start()
        self.assertLess(self.panel.stereo_pairs.position(time.time()), 1)

    def test_preset(self):
        t = timeline(1)
        path = write('preset.wav', sine(t), sine(t, .5))
        self.load_file(path)
        self.panel.balance.setValue(-20)
        self.panel.swap.setChecked(True)
        self.panel.alternate.setChecked(True)
        self.panel.alternate_frequency.setValue(3)
        self.save('pairs')
        self.panel.set_file('')
        self.panel.balance.setValue(40)
        self.panel.swap.setChecked(False)
        self.panel.alternate.setChecked(False)
        self.window.comboBox_patternSelect.setCurrentText('mouse')
        self.load('pairs')
        self.wait_for_file()
        self.assertEqual(self.errors, [])
        self.assertEqual(self.panel.path, path)
        self.assertIsNotNone(self.panel.stereo_pairs.envelope)
        self.assertEqual(self.panel.stereo_pairs.balance, -.2)
        self.assertTrue(self.panel.stereo_pairs.swap)
        self.assertTrue(self.panel.stereo_pairs.alternate)
        self.assertEqual(self.panel.stereo_pairs.alternate_frequency, 3)
        self.assertIsNotNone(self.window.motion_4.active_stereo_pairs())
        settings.stereo_pairs_file.set('')


class TestThreephaseIntegration(WindowTestCase):
    def setUp(self):
        super().setUp()
        self.use_device(DeviceType.FOCSTIM_THREE_PHASE)
        self.assertEqual(self.window.comboBox_patternSelect.currentText(), 'Mouse')
        self.stereo_pairs = self.window.motion_3.stereo_pairs
        self.addCleanup(self.stereo_pairs.set_source, None, 0)
        self.window.doubleSpinBox_volume.setValue(50)
        factory = self.window.create_algorithm_factory()
        self.algorithm = factory.create_focstim_3phase_pulsebased(DeviceConfiguration.from_settings())
        time.sleep(.05)

    def output(self, at_time):
        self.window.tab_volume.axis_inactivity_volume.add(1)
        with mock.patch('time.time', return_value=at_time):
            d = self.algorithm.parameter_dict()
        return [float(d[a]) for a in (AxisType.AXIS_POSITION_ALPHA, AxisType.AXIS_POSITION_BETA,
                                      AxisType.AXIS_WAVEFORM_AMPLITUDE_AMPS)]

    def test_file_controls_position_and_volume(self):
        full = self.output(time.time() + 1)[2]
        self.assertGreater(full, 0)
        transform = self.window.tab_threephase.transform_params
        transform.transform_enabled.add(True)       # would mix the channels
        transform.transform_mirror.add(True)
        transform.transform_top_limit.add(.2)
        self.window.comboBox_patternSelect.setCurrentText('audio file')
        self.stereo_pairs.set_source(StereoEnvelope(np.full(9, .8), np.full(9, .2), 1, 800, 800, np.full(9, np.pi)), 0)
        alpha, beta, amps = self.output(time.time() + 1)
        np.testing.assert_allclose(position_to_currents(alpha, beta) * amps / full, (.4, .1, .3), atol=1e-6)

        shown = []
        self.window.motion_3.position_updated.connect(lambda *x: shown.append(x))
        self.window.motion_3.timeout()
        np.testing.assert_allclose(shown[-1], (alpha, beta))
        dot = self.window.graphicsView_threephase.dot.pos()
        np.testing.assert_allclose((dot.x() + 5, dot.y() + 5), (beta * -83, alpha * -83))

        axes = self.algorithm.immediate_axes()
        self.assertEqual(axes, {AxisType.AXIS_POSITION_ALPHA, AxisType.AXIS_POSITION_BETA,
                                AxisType.AXIS_WAVEFORM_AMPLITUDE_AMPS})

    def test_diagram_labels(self):
        with mock.patch.object(threephase_widget.QtSvg, 'QSvgRenderer') as renderer:
            threephase_widget.ThreephaseWidgetBase.load_stereo_file_diagram()
        svg = renderer.call_args.args[0].decode()
        self.assertEqual(re.findall(r'>([^<>]*[A-Za-z][^<>]*)</tspan>', svg), ['A left', 'C', 'B', 'right', 'both'])

    def test_other_patterns_are_not_affected(self):
        self.stereo_pairs.muted = True
        self.addCleanup(setattr, self.stereo_pairs, 'muted', False)
        self.assertGreater(self.output(time.time() + 1)[2], 0)
        self.assertEqual(self.algorithm.immediate_axes(), set())
        self.assertFalse(self.window.graphicsView_threephase.stereo_file)

    def test_only_for_focstim(self):
        for device, waveform, available in (
                (DeviceType.FOCSTIM_THREE_PHASE, WaveformType.PULSE_BASED, True),
                (DeviceType.FOCSTIM_THREE_PHASE, WaveformType.A_B_TESTING, False),
                (DeviceType.AUDIO_THREE_PHASE, WaveformType.PULSE_BASED, False),
                (DeviceType.FOCSTIM_FOUR_PHASE, WaveformType.PULSE_BASED, True)):
            self.use_device(device, waveform)
            self.assertEqual(self.window.comboBox_patternSelect.findText('audio file') != -1, available)


class TestMode(WindowTestCase):
    """Switch between three-phase and four-phase"""
    THREE = DeviceType.FOCSTIM_THREE_PHASE
    FOUR = DeviceType.FOCSTIM_FOUR_PHASE

    def setUp(self):
        super().setUp()
        self.use_device(self.FOUR, amps=.17)
        self.page = self.window.page_file

    def checked(self):
        return [d for d, button in self.page.mode_buttons.items() if button.isChecked()]

    def test_switch(self):
        self.assertEqual(self.checked(), [self.FOUR])
        self.window.comboBox_patternSelect.setCurrentText('audio file')
        self.window.tab_fourphase.b_power.setValue(-3)
        device = mock.Mock()
        self.window.output_device = device
        self.page.mode_buttons[self.THREE].click()

        device.stop.assert_called_once()
        self.assertIsNone(self.window.output_device)
        config = DeviceConfiguration.from_settings()
        self.assertEqual(config, DeviceConfiguration(self.THREE, WaveformType.PULSE_BASED, 500, 1000, .17))
        self.assertEqual(self.checked(), [self.THREE])
        self.assertIn('C = both', self.page.label_mode.text())
        tabs = self.window.tabWidget
        self.assertTrue(tabs.isTabVisible(tabs.indexOf(self.window.tab_threephase)))
        self.assertFalse(tabs.isTabVisible(tabs.indexOf(self.window.tab_fourphase)))
        self.assertEqual(self.window.comboBox_patternSelect.currentText(), 'audio file')
        self.assertIsNotNone(self.window.motion_3.active_stereo_pairs())
        self.assertTrue(self.window.graphicsView_threephase.stereo_file)

        self.page.mode_buttons[self.FOUR].click()
        self.assertEqual(DeviceConfiguration.from_settings().device_type, self.FOUR)
        self.assertEqual(self.window.tab_fourphase.b_power.value(), -3)
        self.assertIsNotNone(self.window.motion_4.active_stereo_pairs())

    def test_current_mode_does_nothing(self):
        self.window.output_device = mock.Mock()
        self.page.mode_buttons[self.FOUR].click()
        self.assertIsNotNone(self.window.output_device)
        self.window.output_device = None
        self.assertEqual(self.checked(), [self.FOUR])

    def test_other_devices(self):
        for device, waveform in ((DeviceType.AUDIO_THREE_PHASE, WaveformType.PULSE_BASED),
                                 (self.THREE, WaveformType.A_B_TESTING)):
            self.use_device(device, waveform)
            self.assertEqual(self.checked(), [])
            self.assertFalse(any(b.isEnabled() for b in self.page.mode_buttons.values()))
        self.use_device(self.THREE)
        self.assertEqual(self.checked(), [self.THREE])

    def test_preset_for_the_other_mode(self):
        self.save('four')
        self.page.mode_buttons[self.THREE].click()
        questions = []
        self.widget.confirm = lambda text: questions.append(text)   # no
        self.load('four')
        self.assertEqual(DeviceConfiguration.from_settings().device_type, self.THREE)
        self.widget.confirm = lambda text: True
        self.load('four')
        self.assertEqual(DeviceConfiguration.from_settings().device_type, self.FOUR)
        self.assertIn('Switch from 3-phase to 4-phase', questions[0])
        self.assertEqual(self.errors, [])

    def test_old_presets(self):
        self.save('pairs')
        with open('presets.json') as f:
            data = json.load(f)
        data['presets'][0]['pattern'] = 'stereo pairs AB / CD'
        data['presets'][0]['values']['stereo_pairs/shared'] = False
        data['presets'].append(json.loads(json.dumps(data['presets'][0])))
        data['presets'][1]['name'] = 'shared'
        data['presets'][1]['values']['stereo_pairs/shared'] = True
        with open('presets.json', 'w') as f:
            json.dump(data, f)
        store = PresetStore()
        self.widget.store = store
        self.widget.refresh()
        self.assertEqual(store.find('pairs').device_type, self.FOUR.value)

        self.window.tab_threephase.neutral.setValue(5)
        self.load('shared')
        self.assertEqual(self.errors, [])
        self.assertEqual(self.widget.label.text(), "Loaded 'shared'.")
        self.assertEqual(DeviceConfiguration.from_settings().device_type, self.THREE)
        self.assertEqual(self.window.tab_threephase.neutral.value(), 0)
        self.assertEqual(self.window.comboBox_patternSelect.currentText(), 'audio file')


if __name__ == '__main__':
    unittest.main()
