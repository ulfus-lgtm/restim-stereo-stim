from PySide6.QtCore import Qt, Signal
from PySide6.QtWidgets import QButtonGroup, QLabel, QPushButton, QVBoxLayout, QWidget

from stim_math.signal_version import SignalVersion

NAMES = {
    SignalVersion.SOFT: 'Soft',
    SignalVersion.SMOOTH: 'Smooth',
    SignalVersion.PREVIOUS: 'Previous',
}
DESCRIPTIONS = {
    SignalVersion.SOFT: 'Audio files are played with soft changes. Set how soft on the File page.',
    SignalVersion.SMOOTH: 'Audio files are played with gradual changes.',
    SignalVersion.PREVIOUS: 'Audio files are played like before the other versions were added.',
}


class SignalSwitch(QWidget):
    """Compare the versions of the signal, also while it is running."""

    selected = Signal(object)       # SignalVersion

    def __init__(self, parent=None):
        super().__init__(parent)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(4, 4, 4, 4)
        layout.setSpacing(2)
        layout.addWidget(QLabel('Signal', alignment=Qt.AlignmentFlag.AlignCenter))
        self.group = QButtonGroup(self)
        self.buttons = {}
        for version, name in NAMES.items():
            button = QPushButton(text=name, checkable=True)
            button.setToolTip(f'{DESCRIPTIONS[version]}\nEvery version has its own pulse settings.\n'
                              'You can switch while the signal is running: it fades out and in.\n'
                              'One version can feel stronger than another at the same volume.')
            self.group.addButton(button)
            self.buttons[version] = button
            layout.addWidget(button)
            button.clicked.connect(lambda _=False, version=version: self.selected.emit(version))

    def show_selected(self, version: SignalVersion):
        self.buttons[version].setChecked(True)
