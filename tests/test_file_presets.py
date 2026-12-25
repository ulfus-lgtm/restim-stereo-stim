import json
import os
import shutil
import tempfile
import time
from unittest import mock

import numpy as np
import soundfile as sf

from window_test_case import WindowTestCase, app

from qt_ui import settings
from qt_ui.device_wizard.enums import DeviceConfiguration, DeviceType
from qt_ui.mainwindow import Window
from qt_ui.presets import PresetStore, move_presets_to_files
from stim_math import stereo_file

THREE = DeviceType.FOCSTIM_THREE_PHASE
FOUR = DeviceType.FOCSTIM_FOUR_PHASE


class FileTestCase(WindowTestCase):
    def setUp(self):
        super().setUp()
        self.use_device(FOUR)
        self.setUpWindow(self.window)
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.dir = directory.name

    def setUpWindow(self, window):
        self.window = window
        self.page = window.page_file
        self.live = window.preset_widget
        self.panel = window.file_preset_widget
        self.questions = []
        self.answer = True
        self.errors = []
        for widget in (self.live, self.panel):
            widget.show_error = self.errors.append
            widget.confirm = lambda text: self.questions.append(text) or self.answer

    def audio(self, name, left=800, right=800):
        t = np.arange(2 * 22050) / 22050
        path = os.path.join(self.dir, name)
        sf.write(path, np.column_stack((np.sin(2 * np.pi * left * t), .5 * np.sin(2 * np.pi * right * t))), 22050)
        return path

    def open(self, path):
        self.page.open_file(path)
        deadline = time.time() + 10
        while 'Loading' in self.page.label_file.text():
            self.assertLess(time.time(), deadline)
            app.processEvents()
            time.sleep(.005)

    def mode(self):
        return DeviceConfiguration.from_settings().device_type

    def pulse(self):
        w = self.window.tab_pulse_settings
        return tuple(x.value() for x in (w.carrier, w.pulse_freq_slider, w.pulse_width_slider,
                                         w.pulse_interval_random, w.pulse_rise_time))


class TestFilePresets(FileTestCase):
    def test_new_file(self):
        self.page.balance.setValue(-96)
        self.page.alternate.setChecked(True)
        self.window.tab_fourphase.b_power.setValue(-3)
        self.window.doubleSpinBox_volume.setValue(75)
        device = mock.Mock()
        self.window.output_device = device
        self.open(self.audio('good stuff.wav'))

        device.stop.assert_called_once()
        self.assertIsNone(self.window.output_device)
        self.assertEqual((self.errors, self.questions), ([], []))
        self.assertEqual(self.pulse(), (800, 200, 8, 0, 2))
        self.assertEqual((self.page.balance.value(), self.page.alternate.isChecked(), self.page.swap.isChecked()),
                         (0, False, False))
        self.assertEqual(self.window.tab_fourphase.b_power.value(), -3)
        self.assertEqual(self.window.doubleSpinBox_volume.value(), 30)      # unknown file
        self.assertIsNotNone(self.window.motion_4.active_stereo_pairs())
        self.assertFalse(os.path.exists('presets.json'))

        store = PresetStore(os.path.join(self.dir, 'good stuff.presets.json'))
        self.assertEqual(store.names(), ['good stuff', 'good stuff swapped'])
        self.assertEqual([p.values['stereo_pairs/swap'] for p in store.presets], [False, True])
        for widget in (self.live, self.panel):
            self.assertEqual(widget.combobox.count(), 2)
            self.assertEqual(widget.combobox.currentText(), 'good stuff')
        self.assertEqual(self.panel.title(), 'Presets for good stuff.wav')

    def test_signal_stops_before_the_file_is_loaded(self):
        self.window.output_device = device = mock.Mock()
        self.page.open_file(self.audio('a.wav'))
        device.stop.assert_called_once()

    def test_volume_is_never_raised(self):
        self.window.doubleSpinBox_volume.setValue(3)
        path = self.audio('a.wav')
        self.open(path)
        self.assertEqual(self.window.doubleSpinBox_volume.value(), 3)
        self.window.doubleSpinBox_volume.setValue(60)
        self.panel.save_as('loud')
        self.window.doubleSpinBox_volume.setValue(4)
        self.open(path)
        self.assertEqual(self.window.doubleSpinBox_volume.value(), 4)

    def test_old_start_volume(self):
        """New files used to get a volume of 10%"""
        path = self.audio('a.wav')
        self.open(path)
        file = os.path.join(self.dir, 'a.presets.json')
        with open(file) as f:
            data = json.load(f)
        for saved_at, volume, start, expected in (
                ('2026-12-23T19:26:57', 10, 30, 30),
                ('2026-12-23T19:26:57', 10, 5, 5),      # never raised
                ('2026-12-23T19:26:57', 12, 30, 12),    # chosen by the user
                ('2026-12-26T12:00:00', 10, 30, 10)):   # also
            for preset in data['presets']:
                preset.update(saved_at=saved_at, volume=volume)
            with open(file, 'w') as f:
                json.dump(data, f)
            self.page.open_file('')
            self.window.doubleSpinBox_volume.setValue(start)
            self.open(path)
            self.assertEqual(self.window.doubleSpinBox_volume.value(), expected)

    def test_every_file_has_its_own_presets(self):
        a, b = self.audio('a.wav'), self.audio('b.wav', 700, 700)
        self.save('general')
        self.open(a)
        self.window.tab_pulse_settings.carrier.setValue(900)
        self.panel.save_as('mine')
        self.open(b)
        self.assertEqual(self.pulse()[0], 700)
        self.assertEqual(self.live.store.names(), ['b', 'b swapped'])
        self.open(a)
        self.assertEqual(self.live.store.names(), ['a', 'a swapped', 'mine'])
        self.assertEqual(self.live.combobox.currentText(), 'mine')      # the last used one is loaded
        self.assertEqual(self.pulse()[0], 900)
        self.open('')
        self.assertEqual(self.live.store.names(), ['general'])
        self.assertEqual(self.window.comboBox_patternSelect.currentIndex(), 0)
        self.assertIsNone(self.window.motion_4.active_stereo_pairs())
        self.assertEqual(self.errors, [])

    def test_both_lists_stay_the_same(self):
        self.open(self.audio('a.wav'))
        self.live.save_as('new')
        self.assertEqual(self.panel.combobox.currentText(), 'new')
        self.assertEqual(self.panel.combobox.count(), 3)
        self.panel.combobox.setCurrentText('a')
        self.assertEqual(self.live.combobox.currentText(), 'a')
        self.panel.ask_name = lambda title, suggestion: 'renamed'
        self.panel.rename()
        self.assertEqual(self.live.combobox.currentText(), 'renamed')
        self.live.delete()
        self.assertEqual(self.panel.store.names(), ['a swapped', 'new'])
        self.assertEqual(self.panel.combobox.count(), 2)

    def test_swapped_preset(self):
        self.open(self.audio('a.wav'))
        self.live.combobox.setCurrentText('a swapped')
        self.live.button_load.click()
        self.assertTrue(self.page.stereo_pairs.swap)
        self.assertIsNotNone(self.page.stereo_pairs.envelope)

    def test_converted_file_and_moved_folder(self):
        audio = self.audio('a.wav')
        self.open(audio)
        self.panel.save_as('mine')
        converted = stereo_file.convert(audio)
        self.open(converted)
        self.assertIn('mine', self.panel.store.names())

        moved = os.path.join(self.dir, 'moved')
        os.mkdir(moved)
        for name in ('a.wav', 'a.presets.json'):
            shutil.move(os.path.join(self.dir, name), moved)
        self.open(os.path.join(moved, 'a.wav'))
        self.assertEqual(self.panel.combobox.currentText(), 'mine')
        self.assertIsNotNone(self.page.stereo_pairs.envelope)
        self.assertEqual(self.errors, [])

    def test_file_with_waves(self):
        path = self.audio('tide.wav', 660, 680)
        self.window.tab_threephase.neutral.setValue(13.6)
        self.window.tab_threephase.right.setValue(-13.6)
        self.answer = False
        self.open(path)
        self.assertEqual(self.mode(), FOUR)
        self.assertIn('Switch to 3-phase', self.questions[0])

        os.remove(os.path.join(self.dir, 'tide.presets.json'))
        self.answer = True
        self.open(path)
        self.assertEqual(self.mode(), THREE)
        self.assertEqual(self.pulse(), (670, 200, 8, 0, 2))
        self.assertEqual(self.window.tab_threephase.neutral.value(), 0)
        self.assertEqual(self.window.tab_threephase.right.value(), 0)
        self.assertIsNotNone(self.window.motion_3.active_stereo_pairs())
        self.assertEqual({p.device_type for p in self.panel.store.presets}, {THREE.value})

        # another file is for four-phase
        self.page.mode_buttons[FOUR].click()
        self.open(self.audio('b.wav'))
        self.questions.clear()
        self.open(path)
        self.assertEqual(len(self.questions), 1)
        self.assertEqual(self.mode(), THREE)

    def test_file_that_cannot_be_read(self):
        path = os.path.join(self.dir, 'text.mp3')
        with open(path, 'w') as f:
            f.write('no audio')
        self.open(path)
        self.assertIn('no output', self.page.label_file.text())
        self.assertTrue(self.page.stereo_pairs.muted)
        self.assertEqual(os.listdir(self.dir), ['text.mp3'])

    def test_folder_that_cannot_be_written(self):
        path = self.audio('a.wav')
        os.chmod(self.dir, 0o555)
        self.addCleanup(os.chmod, self.dir, 0o755)
        self.open(path)
        self.assertIn('Could not write', self.errors[0])
        self.assertIsNotNone(self.page.stereo_pairs.envelope)
        self.assertEqual(self.pulse()[1], 200)

    def test_damaged_presets_are_kept(self):
        path = self.audio('a.wav')
        with open(os.path.join(self.dir, 'a.presets.json'), 'w') as f:
            f.write('{damaged')
        self.open(path)
        self.assertEqual(self.panel.store.names(), ['a', 'a swapped'])
        self.assertIn('could not be read', self.panel.label.text())
        backups = [x for x in os.listdir(self.dir) if 'unreadable' in x]
        with open(os.path.join(self.dir, backups[0])) as f:
            self.assertEqual(f.read(), '{damaged')

    def test_only_the_last_selected_file_is_set_up(self):
        a, b = self.audio('a.wav'), self.audio('b.wav')
        self.page.open_file(a)
        self.open(b)
        for _ in range(30):
            app.processEvents()
            time.sleep(.005)
        self.assertFalse(os.path.exists(os.path.join(self.dir, 'a.presets.json')))
        self.assertTrue(os.path.exists(os.path.join(self.dir, 'b.presets.json')))

    def test_restart_with_open_file(self):
        self.open(self.audio('a.wav'))
        self.window.tab_pulse_settings.carrier.setValue(910)     # not saved in a preset
        self.window.save_settings()
        for s in vars(settings).values():
            if isinstance(s, settings.Setting):
                s.cache = None
        window = Window()
        self.addCleanup(window.deleteLater)
        self.addCleanup(window.motion_3.timer.stop)
        self.addCleanup(window.motion_4.timer.stop)
        self.setUpWindow(window)
        deadline = time.time() + 10
        while self.page.stereo_pairs.muted:
            self.assertLess(time.time(), deadline)
            app.processEvents()
        self.assertEqual(self.live.store.names(), ['a', 'a swapped'])
        self.assertIsNotNone(window.motion_4.active_stereo_pairs())
        self.assertEqual(self.pulse()[0], 910)
        self.assertEqual(len(self.live.store.presets), 2)


class TestMovePresets(FileTestCase):
    def general_presets(self, *files):
        """Like an older version: the file is one of the settings"""
        for i, file in enumerate(files):
            self.save(f'preset {i}')
        with open('presets.json') as f:
            data = json.load(f)
        for preset, file in zip(data['presets'], files):
            preset['values']['stereo_pairs/file'] = file
        with open('presets.json', 'w') as f:
            json.dump(data, f)
        return data

    def names(self, path=None):
        return PresetStore(path and os.path.join(self.dir, path)).names()

    def test_move(self):
        a, b, missing = self.audio('a.wav'), self.audio('b.wav'), os.path.join(self.dir, 'missing.wav')
        before = self.general_presets(a, '', b, missing, a)
        self.addCleanup(os.remove, 'presets.json.before-files')
        for _ in range(2):      # the second time does nothing
            move_presets_to_files(PresetStore())
            self.assertEqual(self.names(), ['preset 1', 'preset 3'])
            self.assertEqual(self.names('a.presets.json'), ['preset 0', 'preset 4'])
            self.assertEqual(self.names('b.presets.json'), ['preset 2'])
        with open('presets.json.before-files') as f:
            self.assertEqual(json.load(f), before)
        self.assertFalse(os.path.exists(os.path.join(self.dir, 'missing.presets.json')))

        # interrupted before they were removed from the general presets
        shutil.copy('presets.json.before-files', 'presets.json')
        move_presets_to_files(PresetStore())
        self.assertEqual(self.names('a.presets.json'), ['preset 0', 'preset 4'])
        self.assertEqual(self.names(), ['preset 1', 'preset 3'])

        # the preset of a missing file must not play a constant level
        self.live.set_store(PresetStore())
        self.load('preset 3')
        self.assertIn('missing.wav', self.errors[0])

    def test_nothing_is_lost_if_saving_fails(self):
        a = self.audio('a.wav')
        self.general_presets(a)
        self.addCleanup(os.remove, 'presets.json.before-files')
        os.chmod(self.dir, 0o555)
        self.addCleanup(os.chmod, self.dir, 0o755)
        move_presets_to_files(PresetStore())
        self.assertEqual(self.names(), ['preset 0'])

    def test_same_name(self):
        a = self.audio('a.wav')
        self.open(a)
        self.panel.save_as('preset 0')
        self.open('')
        self.general_presets(a)
        self.addCleanup(os.remove, 'presets.json.before-files')
        move_presets_to_files(PresetStore())
        self.assertEqual(self.names('a.presets.json'), ['a', 'a swapped', 'preset 0', 'preset 0 (moved)'])
