"""Convert the open file, and compare the converted version with the original"""
import gzip
import json
import os
import time
import unittest
from unittest import mock

import numpy as np
import soundfile as sf

from test_file_presets import FOUR, THREE, FileTestCase
from window_test_case import app

from qt_ui.device_wizard.enums import DeviceConfiguration
from stim_math import stereo_file
from stim_math.signal_version import SignalVersion
from stim_math.stereo_envelope import StereoEnvelope


class TestConvert(FileTestCase):
    def setUp(self):
        super().setUp()
        self.pairs = self.page.stereo_pairs
        self.converts = []
        self.replace = True
        self.page.confirm = lambda text: self.converts.append(text) or self.replace

    def tide(self, name='tide.wav', seconds=6, speed=1.):
        """Levels and phase that change all the time"""
        t = np.arange(seconds * 22050) / 22050
        left = (.55 + .4 * np.sin(2 * np.pi * speed * t)) * np.sin(2 * np.pi * 700 * t)
        right = (.55 + .4 * np.sin(2 * np.pi * .7 * speed * t)) * np.sin(2 * np.pi * 703 * t)
        path = os.path.join(self.dir, name)
        sf.write(path, np.column_stack((left, right)), 22050)
        return path

    def wait(self, done):
        deadline = time.time() + 10
        while not done():
            self.assertLess(time.time(), deadline)
            app.processEvents()
            time.sleep(.005)

    def convert(self):
        self.page.button_convert.click()
        self.wait(lambda: self.page.label_converted.text() != 'Converting…')

    def test_uses_the_open_file(self):
        path = self.audio('a.wav')
        self.assertFalse(self.page.button_convert.isEnabled())      # no file
        self.open(path)
        self.assertTrue(self.page.button_convert.isEnabled())
        self.assertFalse(self.page.button_converted.isEnabled())
        self.assertEqual(self.page.button_original.text(), 'WAV')
        with open(path, 'rb') as f:
            before = f.read()
        with mock.patch('qt_ui.file_page.FileDialog') as dialog:
            self.convert()
            dialog.assert_not_called()
        with open(path, 'rb') as f:
            self.assertEqual(f.read(), before)
        self.assertTrue(os.path.exists(os.path.join(self.dir, 'a.rstim')))
        self.assertEqual(self.converts, [])
        self.assertRegex(self.page.label_converted.text(), r'^\d+ KB instead of \d+ KB$')
        self.assertIs(self.pairs.envelope, self.page.original)      # until the user selects the other one
        self.assertTrue(self.page.button_converted.isEnabled())
        self.assertTrue(self.page.button_original.isChecked())

    def test_switch_while_playing(self):
        self.open(self.tide())
        self.convert()
        device = self.window.output_device = mock.Mock()
        now = time.time() + 5       # after the fade-in
        for version in SignalVersion:
            self.pairs.version = version
            self.page.button_original.click()
            for button, envelope in ((self.page.button_converted, self.page.converted),
                                     (self.page.button_original, self.page.original)):
                for i in range(20):
                    before = self.pairs.shared_currents(now + i * .016)
                position = self.pairs.position(now)
                button.click()
                self.assertIs(self.pairs.envelope, envelope)
                self.assertEqual(self.pairs.position(now), position)
                after = self.pairs.shared_currents(now + 19 * .016)
                np.testing.assert_allclose(after, before, atol=.03)
        self.assertFalse(self.pairs.muted)
        device.stop.assert_not_called()

    def test_same_output(self):
        self.open(self.tide(seconds=20))
        self.convert()
        times = time.time() + 5 + np.arange(0, 10, .016)
        for version in SignalVersion:
            self.pairs.version = version
            results = []
            for button in (self.page.button_original, self.page.button_converted):
                button.click()
                results.append(np.array([self.pairs.shared_currents(t) for t in times]))
            np.testing.assert_allclose(*results, atol=.03, err_msg=str(version))
            self.assertGreater(np.ptp(results[0], axis=0).min(), .3)

    def test_save_returns_what_is_in_the_file(self):
        self.open(self.tide())
        self.convert()
        a, b = self.page.converted, stereo_file.load(os.path.join(self.dir, 'tide.rstim'))
        for name in ('left', 'right', 'phase'):
            np.testing.assert_array_equal(getattr(a, name), getattr(b, name))
        self.assertEqual((a.rate, a.carrier_left, a.carrier_right), (b.rate, b.carrier_left, b.carrier_right))

    def test_available_after_opening_again(self):
        path = self.tide()
        self.open(path)
        self.convert()
        self.page.button_converted.click()
        self.open(self.audio('b.wav'))
        self.assertFalse(self.page.button_converted.isEnabled())
        self.open(path)
        self.assertTrue(self.page.button_converted.isEnabled())
        self.assertTrue(self.page.button_original.isChecked())
        self.assertIs(self.pairs.envelope, self.page.original)

    def test_replace(self):
        self.open(self.tide())
        self.convert()
        first = self.page.converted
        self.page.button_converted.click()
        self.replace = False
        self.page.button_convert.click()
        self.assertEqual(self.converts, ['tide.rstim already exists. Replace it?'])
        self.assertTrue(self.page.button_convert.isEnabled())
        self.assertIs(self.page.converted, first)
        self.replace = True
        self.convert()
        self.assertIsNot(self.page.converted, first)
        self.assertIs(self.pairs.envelope, self.page.converted)     # continues with the new one

    def test_converted_from_another_file(self):
        self.open(self.tide('a.wav', 6))
        self.convert()
        os.remove(os.path.join(self.dir, 'a.wav'))
        with self.assertLogs('restim.file', 'WARNING'):
            self.open(self.tide('a.wav', 8))
        self.assertFalse(self.page.button_converted.isEnabled())
        self.assertTrue(self.page.button_convert.isEnabled())
        self.assertFalse(self.pairs.muted)

    def test_damaged_converted_file(self):
        path = self.audio('a.wav')
        with open(os.path.join(self.dir, 'a.rstim'), 'wb') as f:
            f.write(b'nonsense')
        with self.assertLogs('restim.file', 'WARNING'):
            self.open(path)
        self.assertFalse(self.page.button_converted.isEnabled())
        self.assertIsNotNone(self.pairs.envelope)
        self.assertFalse(self.pairs.muted)

    def test_cannot_write(self):
        self.open(self.audio('a.wav'))
        with mock.patch('stim_math.stereo_file.os.replace', side_effect=PermissionError('read-only')), \
                self.assertLogs('restim.file', 'ERROR'):
            self.convert()
        self.assertIn('Not converted: cannot write', self.page.label_converted.text())
        self.assertTrue(self.page.button_convert.isEnabled())
        self.assertFalse(self.page.button_converted.isEnabled())
        self.assertIs(self.pairs.envelope, self.page.original)

    def test_other_file_opened_in_the_meantime(self):
        first, second = self.tide('a.wav'), self.audio('b.wav')
        self.open(first)
        with mock.patch.object(self.page.converter, 'start') as start:
            self.page.button_convert.click()
        self.open(second)
        function, *args = start.call_args[0]
        function(*args)         # finishes now
        app.processEvents()
        self.assertTrue(os.path.exists(os.path.join(self.dir, 'a.rstim')))
        self.assertIsNone(self.page.converted)
        self.assertFalse(self.page.button_converted.isEnabled())
        self.assertTrue(self.page.button_convert.isEnabled())

    def test_converted_file_only(self):
        """The settings are in the file, so it works without the audio file and its presets"""
        self.open(self.tide())
        self.window.tab_pulse_settings.carrier.setValue(910)
        self.page.balance.setValue(20)
        self.convert()
        self.page.open_file('')
        self.page.balance.setValue(0)
        for name in ('tide.wav', 'tide.presets.json'):
            os.remove(os.path.join(self.dir, name))
        mode = self.mode()
        self.open(os.path.join(self.dir, 'tide.rstim'))
        self.assertEqual(self.errors, [])
        self.assertEqual((self.pulse()[0], self.page.balance.value(), self.mode()), (910, 20, mode))
        self.assertEqual(self.panel.store.names(), ['tide'])
        self.assertFalse(self.page.button_convert.isEnabled())      # it is converted already
        self.assertTrue(self.page.source_row.isHidden())
        self.assertTrue(self.page.stereo_pairs.envelope is self.page.original)

    def test_settings_do_not_raise_the_volume(self):
        self.open(self.audio('a.wav'))
        self.window.doubleSpinBox_volume.setValue(80)
        self.convert()
        os.remove(os.path.join(self.dir, 'a.presets.json'))
        self.window.doubleSpinBox_volume.setValue(5)
        self.open(os.path.join(self.dir, 'a.rstim'))
        self.assertEqual(self.window.doubleSpinBox_volume.value(), 5)

    def test_unusable_settings_in_the_file(self):
        self.open(self.audio('a.wav'))
        self.convert()
        path = os.path.join(self.dir, 'a.rstim')
        with gzip.open(path) as f:
            data = json.loads(f.read())
        self.assertNotIn(self.dir, json.dumps(data))        # no private folder names
        for preset in ('missing', None, 'x', [1], {'name': 'x'}, {**data['preset'], 'volume': 'loud'}):
            data['preset'] = preset
            if preset == 'missing':
                del data['preset']      # an older file
            with gzip.open(path, 'wb') as f:
                f.write(json.dumps(data).encode())
            if os.path.exists(os.path.join(self.dir, 'a.presets.json')):
                os.remove(os.path.join(self.dir, 'a.presets.json'))
            self.open(path)
            self.assertEqual(self.errors, [])
            self.assertIsNotNone(self.pairs.envelope)
            self.assertEqual(self.panel.store.names(), ['a', 'a swapped'])      # like any new file


if __name__ == '__main__':
    unittest.main()
