import os
import subprocess
import sys
import tempfile
import unittest
from unittest import mock

from window_test_case import TMP, WindowTestCase

from PySide6.QtWidgets import QMessageBox

import version_switch
from version_switch import NEW, ORIGINAL, VersionSwitch, VersionSwitchError


class TestVersionSwitch(WindowTestCase):
    def setUp(self):
        super().setUp()
        self.addCleanup(version_switch.select_version, NEW)
        version_switch.select_version(NEW)
        self.restart = mock.Mock()
        self.switch = VersionSwitch(self.window, NEW, self.restart)
        self.addCleanup(self.switch.deleteLater)

    def click_original(self):
        self.switch.buttons[ORIGINAL].click()

    def assert_not_switched(self):
        self.restart.assert_not_called()
        self.assertEqual(version_switch.selected_version(), NEW)
        self.assertTrue(self.switch.buttons[NEW].isChecked())

    def test_switch(self):
        with mock.patch('version_switch.ensure_original'):
            self.click_original()
        self.restart.assert_called_once()
        self.assertEqual(version_switch.selected_version(), ORIGINAL)

    def test_current_version_does_nothing(self):
        self.switch.buttons[NEW].click()
        self.assert_not_switched()

    def test_original_not_available(self):
        with mock.patch('version_switch.ensure_original', side_effect=VersionSwitchError('no git')), \
                mock.patch.object(QMessageBox, 'warning') as warning:
            self.click_original()
        warning.assert_called_once()
        self.assert_not_switched()

    def test_asks_when_signal_is_running(self):
        for answer, restarts in ((QMessageBox.StandardButton.No, 0), (QMessageBox.StandardButton.Yes, 1)):
            with mock.patch.object(self.window, 'output_device', mock.Mock()), \
                    mock.patch('version_switch.ensure_original'), \
                    mock.patch.object(QMessageBox, 'question', return_value=answer):
                self.click_original()
            self.assertEqual(self.restart.call_count, restarts)
            if not restarts:
                self.assert_not_switched()


class TestOriginal(unittest.TestCase):
    def test_git_missing(self):
        with mock.patch('version_switch.subprocess.run', side_effect=FileNotFoundError):
            with self.assertRaises(VersionSwitchError):
                version_switch.ensure_original(os.path.join(TMP, 'none'))

    def test_git_fails(self):
        with mock.patch.object(version_switch, 'ROOT', TMP), self.assertRaises(VersionSwitchError):
            version_switch.ensure_original(os.path.join(TMP, 'none'))

    def test_start_selects_the_code(self):
        """Start each version in a new process, with a fake original"""
        code = ("import sys; sys.path.insert(0, sys.argv[1])\n"
                "import version_switch as v; v.ORIGINAL_DIR = sys.argv[2]\n"
                "v.select_version(sys.argv[3]); v.main()")
        with tempfile.TemporaryDirectory() as directory:
            original = os.path.join(directory, 'original')
            os.makedirs(os.path.join(original, 'qt_ui'))
            for name, content in (('restim.py', ''), ('qt_ui/__init__.py', ''),
                                  ('qt_ui/mainwindow.py', 'class Window: pass\n'
                                                          'def run(): raise SystemExit(42)\n')):
                with open(os.path.join(original, name), 'w') as f:
                    f.write(content)
            result = subprocess.run([sys.executable, '-c', code, version_switch.ROOT, original, ORIGINAL],
                                    cwd=directory, capture_output=True, text=True)
            self.assertEqual(result.returncode, 42, result.stderr)


if __name__ == '__main__':
    unittest.main()
