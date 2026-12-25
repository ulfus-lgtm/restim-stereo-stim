from PySide6.QtCore import Qt, Signal
from PySide6.QtWidgets import QButtonGroup, QLabel, QPushButton, QVBoxLayout, QWidget

NAMES = {True: 'Smooth', False: 'Previous'}


class SignalSwitch(QWidget):
    """Compare the smooth version of the signal with the previous version, also while it is running."""

    selected = Signal(bool)     # True: smooth

    def __init__(self, parent=None):
        super().__init__(parent)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(4, 4, 4, 4)
        layout.setSpacing(2)
        layout.addWidget(QLabel('Signal', alignment=Qt.AlignmentFlag.AlignCenter))
        self.group = QButtonGroup(self)
        self.buttons = {}
        for smooth, tooltip in ((True, 'Audio files are played with gradual changes.'),
                                (False, 'Audio files are played like before the smooth version was added.')):
            button = QPushButton(text=NAMES[smooth], checkable=True)
            button.setToolTip(f'{tooltip}\nBoth versions have their own pulse settings.\n'
                              'You can switch while the signal is running: it fades out and in.\n'
                              'One version can feel stronger than the other at the same volume.')
            self.group.addButton(button)
            self.buttons[smooth] = button
            layout.addWidget(button)
            button.clicked.connect(lambda _=False, smooth=smooth: self.selected.emit(smooth))

    def show_selected(self, smooth: bool):
        self.buttons[smooth].setChecked(True)
