"""
Base for tests that use the real main window, with a temporary config.
No signal is started, and no network servers are opened.
"""
import atexit
import os
import sys
import tempfile
import unittest

os.environ.setdefault('QT_QPA_PLATFORM', 'offscreen')
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
_original_cwd = os.getcwd()
_tmp = tempfile.TemporaryDirectory()
TMP = _tmp.name
os.chdir(TMP)     # restim.ini and presets.json live in the working directory

from PySide6.QtWidgets import QApplication, QCheckBox, QDoubleSpinBox

from qt_ui import presets, settings
from qt_ui.device_wizard.enums import DeviceConfiguration, DeviceType, WaveformType
from qt_ui.mainwindow import Window

app = QApplication.instance() or QApplication([])


@atexit.register
def _cleanup():
    os.chdir(_original_cwd)
    _tmp.cleanup()


def configure(device, waveform=WaveformType.PULSE_BASED, amps=0.12):
    DeviceConfiguration(device, waveform, 500, 1000, amps).save()


class WindowTestCase(unittest.TestCase):
    def setUp(self):
        for s in (settings.websocket_enabled, settings.tcp_enabled, settings.udp_enabled,
                  settings.serial_enabled, settings.rest_enabled, settings.buttplug_wsdm_enabled):
            s.set(False)
        for s in (settings.stereo_pairs_file, settings.stereo_pairs_swap,
                  settings.stereo_pairs_balance, settings.stereo_pairs_alternate,
                  settings.soft_file_smoothing, settings.soft_transition_smoothing):
            s.set(s.default_value)
        settings.signal_version.set('previous')     # test_smooth.py tests the other versions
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
