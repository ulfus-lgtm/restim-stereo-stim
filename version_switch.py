"""
Start either this version of Restim or the original version from GitHub.

The original is an unmodified checkout in the directory .original, created when it is
first needed. The switch is added to the main window from here, because the original
doesn't know about it. Both versions use the same restim.ini in the working directory.

Nothing from Restim may be imported in this file before the version is chosen.
"""
import os
import subprocess
import sys

from PySide6.QtCore import QSettings, Qt, QTimer
from PySide6.QtWidgets import QApplication, QButtonGroup, QLabel, QMessageBox, QPushButton, QVBoxLayout, QWidget

ROOT = os.path.dirname(os.path.abspath(__file__))
ORIGINAL_DIR = os.path.join(ROOT, '.original')
ORIGINAL_COMMIT = '8d0524b72a57692eadc6e1dee43e44b9fb8ef0c8'    # v1.67, which this version is based on

NEW = 'new'
ORIGINAL = 'original'
SETTING = 'version_switch/version'


class VersionSwitchError(Exception):
    """The message is shown to the user."""


def _settings() -> QSettings:
    return QSettings(os.path.join(os.getcwd(), 'restim.ini'), QSettings.Format.IniFormat)


def selected_version() -> str:
    return ORIGINAL if _settings().value(SETTING) == ORIGINAL else NEW


def select_version(version: str):
    settings = _settings()
    settings.setValue(SETTING, version)
    settings.sync()


def ensure_original(directory: str = ORIGINAL_DIR):
    if os.path.exists(os.path.join(directory, 'restim.py')):
        return
    try:
        # --force: also when the directory was deleted without telling git
        subprocess.run(['git', '-C', ROOT, 'worktree', 'add', '--force', '--detach', directory, ORIGINAL_COMMIT],
                       check=True, capture_output=True, text=True)
    except subprocess.CalledProcessError as e:
        raise VersionSwitchError(f'Cannot get the original version:\n{e.stderr.strip()}')
    except OSError as e:
        raise VersionSwitchError(f'Cannot get the original version, git does not start:\n{e}')


class VersionSwitch(QWidget):
    def __init__(self, window, version: str, restart):
        super().__init__(window)
        self.window_ = window
        self.version = version
        self.restart = restart

        layout = QVBoxLayout(self)
        layout.setContentsMargins(4, 4, 4, 4)
        layout.setSpacing(2)
        layout.addWidget(QLabel('Version', alignment=Qt.AlignmentFlag.AlignCenter))
        self.group = QButtonGroup(self)
        self.buttons = {}
        for name, text, tooltip in (
                (NEW, 'New', 'With presets and stereo pairs'),
                (ORIGINAL, 'Original', 'Unmodified v1.67 from GitHub')):
            button = QPushButton(text=text, checkable=True, toolTip=f'{tooltip}.\nSwitching restarts Restim.')
            self.group.addButton(button)
            self.buttons[name] = button
            layout.addWidget(button)
            button.clicked.connect(lambda _=False, name=name: self.switch_to(name))
        self.buttons[version].setChecked(True)

    def switch_to(self, version: str):
        if version == self.version:
            return
        try:
            if self.window_.output_device is not None and not self.confirm_stop():
                self.buttons[self.version].setChecked(True)
                return
            if version == ORIGINAL:
                ensure_original()
        except VersionSwitchError as e:
            self.buttons[self.version].setChecked(True)
            QMessageBox.warning(self.window_, 'Switch version', str(e))
            return
        select_version(version)
        self.restart()

    def confirm_stop(self) -> bool:
        answer = QMessageBox.question(self.window_, 'Switch version',
                                      'The signal is running. Stop it and switch to the other version?')
        return answer == QMessageBox.StandardButton.Yes


def main():
    version = selected_version()
    startup_error = None
    if version == ORIGINAL:
        try:
            ensure_original()
            sys.path[:] = [ORIGINAL_DIR] + [p for p in sys.path if os.path.abspath(p or '.') != ROOT]
        except VersionSwitchError as e:
            version = NEW
            startup_error = str(e)

    from qt_ui import mainwindow

    restart_requested = False

    def add_switch(window):
        def restart():
            nonlocal restart_requested
            restart_requested = True
            window.close()          # stops the signal and saves the settings
            QApplication.exit(0)

        window.version_switch = VersionSwitch(window, version, restart)
        window.toolBar.insertWidget(window.actionStart, window.version_switch)
        if startup_error:
            QTimer.singleShot(0, lambda: QMessageBox.warning(window, 'Switch version', startup_error))

    original_init = mainwindow.Window.__init__

    def init(self, *args, **kwargs):
        original_init(self, *args, **kwargs)
        add_switch(self)

    mainwindow.Window.__init__ = init

    try:
        mainwindow.run()
    except SystemExit:
        if not restart_requested:
            raise
    if restart_requested:
        sys.stdout.flush()
        sys.stderr.flush()
        os.execv(sys.executable, [sys.executable, os.path.join(ROOT, 'restim.py'), *sys.argv[1:]])
