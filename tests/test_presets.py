"""
Run with: python -m unittest discover tests

Uses the real main window with a temporary config. No signal is started,
and no network servers are opened.
"""
import json
import os
import sys
import tempfile
import unittest
from unittest import mock

os.environ.setdefault('QT_QPA_PLATFORM', 'offscreen')
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
_original_cwd = os.getcwd()
_tmp = tempfile.TemporaryDirectory()
os.chdir(_tmp.name)     # restim.ini and presets.json live in the working directory

from PySide6.QtWidgets import QApplication, QCheckBox, QComboBox, QDoubleSpinBox

from qt_ui import presets, settings
from qt_ui.device_wizard.enums import DeviceConfiguration, DeviceType, WaveformType
from qt_ui.mainwindow import Window
from qt_ui.presets import PresetError, PresetStore
from stim_math.axis import create_precomputed_axis, DummyTimestampMapper

app = QApplication.instance() or QApplication([])


def tearDownModule():
    os.chdir(_original_cwd)
    _tmp.cleanup()


def configure(device, waveform=WaveformType.PULSE_BASED, amps=0.12):
    DeviceConfiguration(device, waveform, 500, 1000, amps).save()


class PresetTestCase(unittest.TestCase):
    def setUp(self):
        for s in (settings.websocket_enabled, settings.tcp_enabled, settings.udp_enabled,
                  settings.serial_enabled, settings.rest_enabled, settings.buttplug_wsdm_enabled):
            s.set(False)
        if os.path.exists('presets.json'):
            os.remove('presets.json')
        configure(DeviceType.FOCSTIM_THREE_PHASE)
        self.window = Window()
        self.widget = self.window.preset_widget
        self.errors = []
        self.widget.show_error = self.errors.append
        self.widget.confirm = lambda text: True
        self.addCleanup(self.window.deleteLater)
        for s in (self.window.motion_3, self.window.motion_4):
            self.addCleanup(s.timer.stop)

    def use_device(self, *args, **kwargs):
        configure(*args, **kwargs)
        self.window.refresh_device_type()

    def save(self, name):
        self.widget.ask_name = lambda title, suggestion: name
        self.widget.button_save_new.click()

    def load(self, name):
        self.widget.combobox.setCurrentText(name)
        self.widget.button_load.click()

    def controls(self):
        """All controls on the tabs that presets cover"""
        result = []
        for tab, _ in presets._active_tabs(self.window):
            for cls in (QDoubleSpinBox, QCheckBox):
                result += tab.findChildren(cls)
        w = self.window
        ignore = {w.tab_volume.checkBox_ramp_enabled}   # deliberately not restored
        return [c for c in result if c not in ignore]

    def state(self):
        return [c.isChecked() if isinstance(c, QCheckBox) else c.value() for c in self.controls()]


class TestRoundTrip(PresetTestCase):
    def modify_everything(self, fraction):
        for i, c in enumerate(self.controls()):
            if isinstance(c, QCheckBox):
                c.setChecked(not c.isChecked())
            else:
                lo, hi = max(c.minimum(), -10), min(c.maximum(), 1000)
                c.setValue(lo + (hi - lo) * ((fraction + i * 0.037) % 1))

    def check(self):
        self.modify_everything(0.3)
        self.window.doubleSpinBox.setValue(2.5)
        # one round trip, because electrode power is normalized when loaded
        self.save('a')
        self.load('a')
        self.save('a')
        a = self.state()
        self.modify_everything(0.55)
        b = self.state()
        self.assertNotEqual(a, b)
        self.window.doubleSpinBox.setValue(0.5)
        self.load('a')
        self.assertEqual(self.errors, [])
        for control, before, after in zip(self.controls(), a, self.state()):
            self.assertAlmostEqual(before, after, delta=0.02, msg=control.objectName())
        self.assertEqual(self.window.doubleSpinBox.value(), 2.5)

    def test_focstim_threephase(self):
        self.check()

    def test_focstim_fourphase(self):
        self.use_device(DeviceType.FOCSTIM_FOUR_PHASE)
        self.check()

    def test_audio_pulse_based(self):
        self.use_device(DeviceType.AUDIO_THREE_PHASE)
        self.check()

    def test_audio_continuous(self):
        self.use_device(DeviceType.AUDIO_THREE_PHASE, WaveformType.CONTINUOUS)
        self.check()

    def test_signal_axes_follow_the_controls(self):
        tab = self.window.tab_pulse_settings
        tab.carrier.setValue(800)
        tab.pulse_interval_random.setValue(25)
        self.save('a')
        tab.carrier.setValue(600)
        tab.pulse_interval_random.setValue(5)
        self.load('a')
        self.assertEqual(tab.axis_carrier_frequency.last_value(), 800)
        self.assertAlmostEqual(tab.axis_pulse_interval_random.last_value(), 0.25)

    def test_threephase_limits_do_not_disturb_each_other(self):
        tab = self.window.tab_threephase
        tab.limit_top.setValue(-0.5)    # pulls limit_bottom along
        tab.limit_bottom.setValue(-0.9)
        tab.limit_top.setValue(-0.5)
        self.save('low')
        tab.limit_top.setValue(0.9)
        tab.limit_bottom.setValue(0.4)
        self.load('low')
        self.assertEqual((tab.limit_bottom.value(), tab.limit_top.value()), (-0.9, -0.5))
        self.assertAlmostEqual(tab.transform_params.transform_top_limit.last_value(), -0.5)

    def test_pattern(self):
        box = self.window.comboBox_patternSelect
        box.setCurrentText('Circle')
        self.save('a')
        box.setCurrentText('Mouse')
        self.load('a')
        self.assertEqual(box.currentText(), 'Circle')
        self.assertEqual(self.window.motion_3.pattern.name(), 'Circle')

    def test_value_is_restored_after_funscript_is_unlinked(self):
        tab = self.window.tab_pulse_settings
        tab.pulse_freq_slider.setValue(40)
        self.save('a')
        tab.pulse_freq_slider.setValue(60)
        script = create_precomputed_axis([0, 1], [90, 90], DummyTimestampMapper())
        tab.pulse_frequency_controller.link_axis(script)
        self.load('a')
        tab.pulse_frequency_controller.link_axis(tab.axis_pulse_frequency)
        self.assertEqual(tab.pulse_freq_slider.value(), 40)


class TestSafety(PresetTestCase):
    def test_volume_is_never_increased(self):
        self.window.doubleSpinBox_volume.setValue(40)
        self.save('loud')
        self.window.doubleSpinBox_volume.setValue(15)
        self.load('loud')
        self.assertEqual(self.window.doubleSpinBox_volume.value(), 15)
        self.assertIn('saved at 40%', self.widget.label.text())

    def test_volume_is_lowered(self):
        self.window.doubleSpinBox_volume.setValue(5)
        self.save('quiet')
        self.window.doubleSpinBox_volume.setValue(50)
        self.load('quiet')
        self.assertEqual(self.window.doubleSpinBox_volume.value(), 5)

    def test_loading_stops_the_signal_before_changing_anything(self):
        carrier = self.window.tab_pulse_settings.carrier
        carrier.setValue(800)
        self.save('a')
        carrier.setValue(600)
        device = mock.Mock()
        device.stop.side_effect = lambda: self.assertEqual(carrier.value(), 600)
        self.window.output_device = device
        self.load('a')
        device.stop.assert_called_once()
        self.assertIsNone(self.window.output_device)
        self.assertEqual(carrier.value(), 800)

    def test_saving_does_not_stop_the_signal(self):
        self.window.output_device = mock.Mock()
        self.save('a')
        self.window.output_device.stop.assert_not_called()
        self.window.output_device = None

    def test_loading_stops_the_volume_ramp(self):
        self.save('a')
        self.window.tab_volume.checkBox_ramp_enabled.setChecked(True)
        self.load('a')
        self.assertFalse(self.window.tab_volume.checkBox_ramp_enabled.isChecked())

    def amps(self):
        return DeviceConfiguration.from_settings().waveform_amplitude_amps

    def test_lower_current_limit_is_restored_without_asking(self):
        self.save('a')
        configure(DeviceType.FOCSTIM_THREE_PHASE, amps=0.15)
        self.widget.ask_raise_current_limit = mock.Mock()
        self.load('a')
        self.widget.ask_raise_current_limit.assert_not_called()
        self.assertAlmostEqual(self.amps(), 0.12)

    def test_higher_current_limit_asks(self):
        for answer, expected_amps, expected_carrier in ((None, 0.05, 600), (False, 0.05, 800), (True, 0.12, 800)):
            with self.subTest(answer=answer):
                configure(DeviceType.FOCSTIM_THREE_PHASE, amps=0.12)
                carrier = self.window.tab_pulse_settings.carrier
                carrier.setValue(800)
                self.save('a')
                carrier.setValue(600)
                configure(DeviceType.FOCSTIM_THREE_PHASE, amps=0.05)
                self.widget.ask_raise_current_limit = lambda *args: answer
                self.load('a')
                self.assertAlmostEqual(self.amps(), expected_amps)
                self.assertEqual(carrier.value(), expected_carrier)

    def test_frequency_limits_stay_in_effect(self):
        self.window.tab_pulse_settings.carrier.setValue(900)
        self.save('a')
        DeviceConfiguration(DeviceType.FOCSTIM_THREE_PHASE, WaveformType.PULSE_BASED, 500, 700, 0.12).save()
        self.window.refresh_device_type()
        self.load('a')
        self.assertEqual(self.window.tab_pulse_settings.carrier.value(), 700)
        self.assertIn('adjusted from 900 to 700', self.widget.label.text())

    def test_other_device_is_refused(self):
        self.window.tab_pulse_settings.carrier.setValue(800)
        self.save('a')
        self.use_device(DeviceType.FOCSTIM_FOUR_PHASE)
        self.window.tab_pulse_settings.carrier.setValue(600)
        self.load('a')
        self.assertEqual(len(self.errors), 1)
        self.assertIn('FOC-Stim three-phase', self.errors[0])
        self.assertEqual(self.window.tab_pulse_settings.carrier.value(), 600)

    def test_ab_testing_is_refused(self):
        self.use_device(DeviceType.FOCSTIM_THREE_PHASE, WaveformType.A_B_TESTING)
        self.save('a')
        self.assertEqual(len(self.errors), 1)
        self.assertEqual(self.widget.store.names(), [])

    def test_bad_values_in_file_are_ignored(self):
        self.window.tab_pulse_settings.carrier.setValue(600)
        self.save('a')
        preset = self.widget.store.find('a')
        preset.values.update({'carrier/pulse_carrier_frequency': 'x', 'carrier/pulse_width': float('nan'),
                              'network/tcp-port': 1, 'carrier/pulse_frequency': 1e9})
        del preset.values['volume/tau_us']
        preset.current_limit_amps = 5.0
        self.widget.ask_raise_current_limit = lambda *args: True
        self.load('a')
        self.assertEqual(self.errors, [])
        self.assertEqual(self.window.tab_pulse_settings.carrier.value(), 600)
        self.assertEqual(settings.tcp_port.get(), 12347)
        self.assertAlmostEqual(self.amps(), 0.2)
        slider = self.window.tab_pulse_settings.pulse_freq_slider
        self.assertEqual(slider.value(), slider.maximum())


class TestStore(PresetTestCase):
    def test_versions_survive_a_restart(self):
        for name in ('soft', 'soft v2', 'Ünï ❤'):
            self.save(name)
        self.assertEqual(PresetStore().names(), ['soft', 'soft v2', 'Ünï ❤'])

    def test_suggested_names(self):
        store = self.widget.store
        self.assertEqual(store.suggest_name(), 'Preset 1')
        self.save('soft')
        self.assertEqual(store.suggest_name('soft'), 'soft v2')
        self.save('soft v2')
        self.assertEqual(store.suggest_name('soft'), 'soft v3')
        self.assertEqual(store.suggest_name('soft v2'), 'soft v3')

    def test_update_rename_delete(self):
        carrier = self.window.tab_pulse_settings.carrier
        carrier.setValue(600)
        self.save('a')
        self.save('b')
        self.widget.combobox.setCurrentText('a')
        carrier.setValue(900)
        self.widget.button_update.click()
        key = settings.pulse_carrier_frequency.key
        self.assertEqual(PresetStore().find('a').values[key], 900)
        self.assertEqual(PresetStore().find('b').values[key], 600)

        self.widget.ask_name = lambda title, suggestion: 'B'
        self.widget.action_rename.trigger()
        self.assertEqual(len(self.errors), 1)       # name is taken
        self.widget.ask_name = lambda title, suggestion: '  c  '
        self.widget.action_rename.trigger()
        self.assertEqual(PresetStore().names(), ['c', 'b'])
        self.widget.action_delete.trigger()
        self.assertEqual(PresetStore().names(), ['b'])

    def test_replacing_asks(self):
        self.window.tab_pulse_settings.carrier.setValue(600)
        self.save('a')
        self.window.tab_pulse_settings.carrier.setValue(900)
        self.widget.confirm = lambda text: False
        self.save('A')
        self.assertEqual(self.widget.store.find('a').values[settings.pulse_carrier_frequency.key], 600)

    def test_empty_name_and_cancel(self):
        self.save('   ')
        self.assertEqual(len(self.errors), 1)
        self.save(None)
        self.assertEqual(self.widget.store.names(), [])

    def test_unreadable_file_is_kept(self):
        for content in ('{broken', '[]', '{"format": 99, "presets": []}', '{"format": 1, "presets": [{"name": "x"}]}'):
            with self.subTest(content=content), tempfile.TemporaryDirectory() as d:
                path = os.path.join(d, 'presets.json')
                with open(path, 'w') as f:
                    f.write(content)
                store = PresetStore(path)
                self.assertEqual(store.names(), [])
                self.assertTrue(store.warning)
                backup, = os.listdir(d)
                with open(os.path.join(d, backup)) as f:
                    self.assertEqual(f.read(), content)

    def test_write_error_is_reported(self):
        self.save('a')
        self.widget.store.path = os.path.join(_tmp.name, 'missing', 'presets.json')
        self.save('b')
        self.assertEqual(len(self.errors), 1)
        self.assertEqual(self.widget.store.names(), ['a'])

    def test_no_wifi_password_in_presets(self):
        settings.focstim_password.set('secret')
        self.save('a')
        with open('presets.json') as f:
            text = f.read()
        self.assertNotIn('secret', text)
        json.loads(text)


if __name__ == '__main__':
    unittest.main()
