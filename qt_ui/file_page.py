import logging
import os
import threading
import time
from dataclasses import dataclass

import numpy as np
from PySide6.QtCore import QEvent, QObject, Qt, QTimer, Signal
from PySide6.QtWidgets import (
    QAbstractSlider, QAbstractSpinBox, QButtonGroup, QCheckBox, QComboBox, QDoubleSpinBox, QFileDialog, QFormLayout,
    QFrame, QGroupBox, QHBoxLayout, QLabel, QMessageBox, QProgressBar, QPushButton, QScrollArea, QSizePolicy, QSlider,
    QSpinBox, QVBoxLayout, QWidget
)

from qt_ui import settings
from qt_ui.device_wizard.enums import DeviceConfiguration, DeviceType, WaveformType
from qt_ui.file_dialog import FileDialog
from qt_ui.widgets.file_chart import FileChart
from stim_math import stereo_file
from stim_math.file_analysis import FileAnalysis
from stim_math.signal_version import SignalVersion
from stim_math.stereo_envelope import StereoEnvelope, StereoEnvelopeError
from stim_math.stereo_pairs import StereoPairs

logger = logging.getLogger('restim.file')

AUDIO_FILES = '*.mp3 *.wav *.flac *.ogg *.aif *.aiff'

MODES = {
    DeviceType.FOCSTIM_THREE_PHASE: '3-phase',
    DeviceType.FOCSTIM_FOUR_PHASE: '4-phase',
}
WIRING = {
    DeviceType.FOCSTIM_THREE_PHASE: 'Electrode A = left, B = both, C = right. D is not used.',
    DeviceType.FOCSTIM_FOUR_PHASE: 'Electrodes A and B = left, C and D = right.',
}


def active_mode() -> DeviceType | None:
    """None if the active device can't play files"""
    config = DeviceConfiguration.from_settings()
    if config.device_type in MODES and config.waveform_type == WaveformType.PULSE_BASED:
        return config.device_type
    return None


@dataclass
class LoadedFile:
    envelope: StereoEnvelope
    analysis: FileAnalysis | None
    converted: StereoEnvelope | None    # from the converted file next to the audio file


def load_converted(path: str, original: StereoEnvelope) -> StereoEnvelope | None:
    """The converted version of an audio file, if there is one that belongs to it"""
    converted_path = stereo_file.output_path(path)
    if converted_path == path or not os.path.exists(converted_path):
        return None
    converted = stereo_file.load(converted_path)
    if (len(converted.left), converted.rate) != (len(original.left), original.rate):
        raise StereoEnvelopeError('it was made from a different file')
    _ = converted.smoothed
    return converted


class BackgroundTask(QObject):
    def start(self, function, *args):
        threading.Thread(target=function, args=args, daemon=True).start()

    def emit(self, *args):
        try:
            self.finished.emit(*args)
        except RuntimeError:
            pass    # the application was closed in the meantime


class EnvelopeLoader(BackgroundTask):
    """Analyze audio files in the background, because long files take a while."""
    finished = Signal(str, object)      # path, LoadedFile or error message

    def load(self, path: str, tau: float):
        self.start(self._run, path, tau)

    def _run(self, path, tau):
        try:
            envelope = stereo_file.load(path, tau)
            _ = envelope.smoothed   # calculate it here, because it is slow for long files
        except StereoEnvelopeError as e:
            self.emit(path, str(e))
            return
        except Exception as e:
            logger.exception(f'cannot analyze {path}')
            self.emit(path, f'cannot analyze the file: {e!r}')
            return

        # The file can be played without these
        analysis = converted = None
        try:
            analysis = envelope.analyze()
        except Exception:
            logger.exception(f'no chart for {path}')
        try:
            converted = load_converted(path, envelope)
        except StereoEnvelopeError as e:
            logger.warning(f'converted version of {path} is not used: {e}')
        except Exception:
            logger.exception(f'converted version of {path} is not used')
        self.emit(path, LoadedFile(envelope, analysis, converted))


class Converter(BackgroundTask):
    """Write a converted file next to the audio file, and load it, in the background"""
    finished = Signal(str, object)      # path of the audio file, StereoEnvelope or error message

    def convert(self, path: str, envelope: StereoEnvelope, preset: dict | None):
        self.start(self._run, path, envelope, preset)

    def _run(self, path, envelope, preset):
        try:
            result = stereo_file.save(envelope, stereo_file.output_path(path), os.path.basename(path), preset)
            _ = result.smoothed
        except StereoEnvelopeError as e:
            result = str(e)
        except Exception as e:
            logger.exception(f'cannot convert {path}')
            result = repr(e)
        self.emit(path, result)


def _size(size: int) -> str:
    return f'{size / 1e6:.1f} MB' if size >= 1e6 else f'{size / 1e3:.0f} KB'


class WheelGuard(QObject):
    """The mouse wheel scrolls the page, and never changes a control that happens to be under the mouse"""
    def install(self, widget: QWidget):
        for cls in (QAbstractSlider, QAbstractSpinBox, QComboBox):
            for control in widget.findChildren(cls):
                control.installEventFilter(self)

    def eventFilter(self, control, event):
        if event.type() == QEvent.Type.Wheel:
            event.ignore()      # so the page gets it
            return True
        return False


class FilePage(QWidget):
    """Play a stereostim audio file, and select how the electrodes are used."""

    file_changing = Signal()            # stop the signal
    file_selected = Signal(str)         # path, or empty
    file_opened = Signal(str, object)   # path, StereoEnvelope. Only for files that the user opened
    mode_selected = Signal(object)      # DeviceType

    def __init__(self, parent=None):
        super().__init__(parent)
        self.stereo_pairs = StereoPairs()
        self.path = ''
        self.opened_by_user = False
        # set by the main window
        self.is_playing = lambda: False     # is the file played by the device?
        self.capture_settings = lambda: None    # -> dict, for the converted file
        self.original: StereoEnvelope | None = None
        self.converted: StereoEnvelope | None = None
        self.loader = EnvelopeLoader(self)
        self.loader.finished.connect(self.file_loaded)
        self.converter = Converter(self)
        self.converter.finished.connect(self.convert_finished)

        self.button_open = QPushButton('Open…')
        self.button_open.setToolTip('Follow the loudness of the left and right channel of an audio file.\n'
                                    'The waveform is set in the pulse settings.')
        self.button_close = QPushButton('Close file')
        self.button_convert = QPushButton('Convert')
        self.button_convert.setToolTip(
            f'Write a small {stereo_file.EXTENSION} file next to the audio file, with everything that the device needs:\n'
            'both levels and the phase between them over time, and the current settings.\n'
            'The audio file is not changed.')
        self.button_original = QPushButton(checkable=True)
        self.button_converted = QPushButton('Converted', checkable=True)
        self.button_converted.setToolTip('Play the converted file. It continues at the same position,\n'
                                         'so you can compare them while the signal is running.')
        self.source_group = QButtonGroup(self)
        self.source_group.addButton(self.button_original)
        self.source_group.addButton(self.button_converted)
        self.label_converted = QLabel()
        self.label_file = QLabel()
        self.label_file.setWordWrap(True)
        self.label_file.setTextFormat(Qt.TextFormat.PlainText)
        self.label_file.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred)

        self.mode_group = QButtonGroup(self)
        self.mode_buttons = {}
        for device_type, text in MODES.items():
            button = QPushButton(text, checkable=True)
            button.setToolTip(f'{WIRING[device_type]}\nSwitching stops the signal.')
            button.clicked.connect(lambda _=False, d=device_type: self.mode_selected.emit(d))
            self.mode_group.addButton(button)
            self.mode_buttons[device_type] = button
        self.label_mode = QLabel()
        self.label_mode.setWordWrap(True)

        self.swap = QCheckBox('swap left and right')

        self.balance_slider = QSlider(Qt.Orientation.Horizontal, minimum=-100, maximum=100)
        self.balance_slider.setToolTip('To the left: weaker right side, to the right: weaker left side.\n'
                                       'Never makes a side stronger.')
        self.balance = QSpinBox(minimum=-100, maximum=100)
        self.balance.setKeyboardTracking(False)
        self.balance_reset = QPushButton('Center')

        self.alternate = QCheckBox('alternate between left and right, times per second:')
        self.alternate.setToolTip('Only one side is active at a time.\nAdds a pulsing sensation.')
        self.alternate_frequency = QDoubleSpinBox(minimum=0.1, maximum=10, singleStep=0.5, decimals=1)
        self.alternate_frequency.setKeyboardTracking(False)

        self.file_smoothing_slider, self.file_smoothing = self.create_smoothing_control(
            'How long a sudden change in the file takes.\nHigher values flatten fast rhythms: '
            'at 40 ms, 60% of a rhythm of 10 per second is left.')
        self.transition_smoothing_slider, self.transition_smoothing = self.create_smoothing_control(
            'How long any other change takes, for example of the balance, or when alternating.\n'
            'Changes in the file are delayed and smoothed by this too.')

        self.chart = FileChart()

        self.level_left = QProgressBar(maximum=100, textVisible=False)
        self.level_right = QProgressBar(maximum=100, textVisible=False)

        def row(*widgets):
            container = QWidget()
            layout = QHBoxLayout(container)
            layout.setContentsMargins(0, 0, 0, 0)
            for widget in widgets:
                layout.addWidget(widget)
            return container

        def group(title):
            box = QGroupBox(title)
            layout = QFormLayout(box)
            layout.setFieldGrowthPolicy(QFormLayout.FieldGrowthPolicy.AllNonFixedFieldsGrow)
            self.content.addWidget(box)
            return layout

        scroll_area = QScrollArea(widgetResizable=True, frameShape=QFrame.Shape.NoFrame)
        scroll_area.setWidget(QWidget())
        self.content = QVBoxLayout(scroll_area.widget())
        QVBoxLayout(self).addWidget(scroll_area)
        self.layout().setContentsMargins(0, 0, 0, 0)

        layout = group('File')
        layout.addRow(row(self.button_open, self.button_close, self.button_convert))
        layout.addRow(self.label_file)
        self.source_row = row(QLabel('play'), self.button_original, self.button_converted, self.label_converted)
        self.source_row.layout().setStretch(3, 1)
        layout.addRow(self.source_row)
        self.chart_group = QGroupBox('What is in the file')
        QVBoxLayout(self.chart_group).addWidget(self.chart)
        self.content.addWidget(self.chart_group, stretch=1)
        layout = group('Mode')
        layout.addRow(row(*self.mode_buttons.values()))
        layout.addRow(self.label_mode)
        layout = group('Playback')
        layout.addRow('', self.swap)
        layout.addRow('balance', row(self.balance_slider, self.balance, self.balance_reset))
        layout.addRow('', row(self.alternate, self.alternate_frequency))
        layout.addRow('level', row(QLabel('left'), self.level_left, QLabel('right'), self.level_right))
        layout = group('Soft signal')
        self.soft_group = layout.parentWidget()
        layout.addRow('smooth the file', row(self.file_smoothing_slider, self.file_smoothing))
        layout.addRow('smooth transitions', row(self.transition_smoothing_slider, self.transition_smoothing))
        self.content.addStretch()
        self.wheel_guard = WheelGuard(self)
        self.wheel_guard.install(scroll_area.widget())

        self.button_open.clicked.connect(self.choose_file)
        self.button_close.clicked.connect(lambda: self.open_file(''))
        self.button_convert.clicked.connect(self.convert)
        self.button_original.clicked.connect(self.select_source)
        self.button_converted.clicked.connect(self.select_source)
        self.balance_slider.valueChanged.connect(self.balance.setValue)
        self.balance.valueChanged.connect(self.balance_slider.setValue)
        self.balance.valueChanged.connect(self.controls_changed)
        self.balance_reset.clicked.connect(lambda: self.balance.setValue(0))
        self.swap.toggled.connect(self.controls_changed)
        self.alternate.toggled.connect(self.controls_changed)
        self.alternate_frequency.valueChanged.connect(self.controls_changed)

        for control in (self.file_smoothing, self.transition_smoothing):
            control.valueChanged.connect(self.controls_changed)

        self.level_timer = QTimer(self)
        self.level_timer.setInterval(50)
        self.level_timer.timeout.connect(self.refresh_levels)
        self.level_timer.start()

        self.load_settings()
        self.load_last_file()
        self.refresh_mode()

    @staticmethod
    def create_smoothing_control(tooltip: str) -> tuple[QSlider, QSpinBox]:
        slider = QSlider(Qt.Orientation.Horizontal, minimum=0, maximum=200)
        spinbox = QSpinBox(minimum=0, maximum=200, suffix=' ms')
        spinbox.setKeyboardTracking(False)
        for control in (slider, spinbox):
            control.setToolTip(tooltip)
        slider.valueChanged.connect(spinbox.setValue)
        spinbox.valueChanged.connect(slider.setValue)
        return slider, spinbox

    def set_version(self, version: SignalVersion):
        self.stereo_pairs.version = version
        self.soft_group.setEnabled(version == SignalVersion.SOFT)

    def refresh_mode(self):
        """Show the active device"""
        mode = active_mode()
        self.mode_group.setExclusive(False)     # allow that none is checked
        for device_type, button in self.mode_buttons.items():
            button.setChecked(device_type == mode)
            button.setEnabled(mode is not None)
        self.mode_group.setExclusive(True)
        self.label_mode.setText(WIRING[mode] if mode else
                                'Files can only be played with a FOC-Stim. Select it with Setup → Device selection.')

    def controls_changed(self, _=None):
        self.stereo_pairs.swap = self.swap.isChecked()
        self.stereo_pairs.balance = self.balance.value() / 100
        self.stereo_pairs.alternate = self.alternate.isChecked()
        self.stereo_pairs.alternate_frequency = self.alternate_frequency.value()
        self.stereo_pairs.file_smoothing = self.file_smoothing.value() / 1000
        self.stereo_pairs.transition_smoothing = self.transition_smoothing.value() / 1000

    def open_file(self, path: str):
        """Used when the user selects a file. An empty path closes the file."""
        self.file_changing.emit()
        self.set_file(path)
        self.opened_by_user = True
        self.file_selected.emit(path)

    def add_presets(self, widget: QWidget):
        self.content.insertWidget(self.content.count() - 1, widget)
        self.wheel_guard.install(widget)

    def choose_file(self):
        dialog = FileDialog(self)
        dialog.setWindowTitle('Choose a stereostim file')
        dialog.setFileMode(QFileDialog.FileMode.ExistingFile)
        dialog.setNameFilters([f'Stereostim files (*{stereo_file.EXTENSION} {AUDIO_FILES})', 'All files (*)'])
        if dialog.exec():
            self.open_file(dialog.selectedFiles()[0])

    def convert(self):
        output = stereo_file.output_path(self.path)
        if os.path.exists(output) and not self.confirm(f'{os.path.basename(output)} already exists. Replace it?'):
            return
        self.button_convert.setEnabled(False)
        self.label_converted.setText('Converting…')
        self.converter.convert(self.path, self.original, self.capture_settings())

    def convert_finished(self, path: str, result):
        if path != self.path or self.original is None:
            return      # another file was selected in the meantime
        if isinstance(result, StereoEnvelope):
            self.converted = result
            self.select_source()
        self.refresh_source()
        if isinstance(result, str):
            logger.error(f'cannot convert {path}: {result}')
            self.label_converted.setText(f'Not converted: {result}')

    def select_source(self):
        """Continue with the audio file or the converted file, at the same position"""
        use_converted = self.button_converted.isChecked() and self.converted is not None
        self.stereo_pairs.envelope = self.converted if use_converted else self.original

    def refresh_source(self):
        """Show whether there is a converted file"""
        is_audio = self.original is not None and not self.path.lower().endswith(stereo_file.EXTENSION)
        self.button_convert.setEnabled(is_audio)
        self.source_row.setVisible(is_audio)
        if not is_audio:
            return
        self.button_original.setText(os.path.splitext(self.path)[1][1:].upper() or 'Audio file')
        self.button_converted.setEnabled(self.converted is not None)
        self.label_converted.setText('')
        if self.converted is not None:
            try:
                before, after = (os.path.getsize(p) for p in (self.path, stereo_file.output_path(self.path)))
                self.label_converted.setText(f'{_size(after)} instead of {_size(before)}')
            except OSError:
                pass

    def confirm(self, text: str) -> bool:
        return QMessageBox.question(self, 'Convert', text) == QMessageBox.StandardButton.Yes

    def set_file(self, path: str):
        """There is no output until the file is loaded. Without a file, the level is constant."""
        self.path = path
        self.opened_by_user = False
        self.button_close.setEnabled(bool(path))
        self.chart.set_analysis(None)
        self.chart_group.setVisible(bool(path))
        self.original = self.converted = None
        self.button_original.setChecked(True)
        self.refresh_source()
        if path:
            self.stereo_pairs.muted = True
            self.label_file.setText(f'Loading {os.path.basename(path)}…')
            self.loader.load(path, settings.tau_us.get() * 1e-6)
        else:
            self.stereo_pairs.set_source(None, time.time())
            self.label_file.setText("No file. The pattern 'audio file' has a constant level.")

    def file_loaded(self, path: str, result):
        if path != self.path:
            return      # another file was selected in the meantime
        name = os.path.basename(path)
        if isinstance(result, LoadedFile):
            self.original, self.converted = result.envelope, result.converted
            self.stereo_pairs.set_source(self.original, time.time())
            self.label_file.setText(f'{name}\n{self.describe(self.original)}')
            self.chart.set_analysis(result.analysis)
            self.chart_group.setVisible(result.analysis is not None)
            self.refresh_source()
            if self.opened_by_user:
                self.opened_by_user = False
                self.file_opened.emit(path, self.original)
        else:
            logger.error(f'{path}: {result}')
            self.label_file.setText(f'{name}: {result}\nThere is no output.')
            self.chart_group.hide()

    @staticmethod
    def describe(envelope: StereoEnvelope) -> str:
        def describe_side(name, levels, carrier):
            if carrier is None:
                return f'{name}: silent'
            lo, hi = np.percentile(levels, (2, 98))     # ignore silence at the start or end
            level = f'{hi:.0%}' if hi - lo < 0.05 else f'{lo:.0%} to {hi:.0%}'
            return f'{name}: {carrier:.0f} Hz, level {level}'
        minutes, seconds = divmod(round(envelope.duration), 60)
        lines = [f'{minutes}:{seconds:02d} min, repeats',
                 describe_side('left', envelope.left, envelope.carrier_left),
                 describe_side('right', envelope.right, envelope.carrier_right)]
        beat = envelope.beat_range()
        if beat:
            lines.append(f'{beat[0]:.1f} to {beat[1]:.1f} waves per second between left and right, '
                         f'made for 3-phase')
        carriers = [c for c in (envelope.carrier_left, envelope.carrier_right) if c is not None]
        if not beat and len(carriers) == 2 and abs(carriers[0] - carriers[1]) > 5:
            lines.append('The channels have different frequencies, but all electrodes use the '
                         'carrier frequency from the pulse settings.')
        return '\n'.join(lines)

    def refresh_levels(self):
        if self.isVisible():
            left, right = self.stereo_pairs.levels(time.time())
            self.level_left.setValue(round(left * 100))
            self.level_right.setValue(round(right * 100))
            envelope = self.stereo_pairs.envelope
            playing = envelope is not None and self.is_playing()
            self.chart.set_position(self.stereo_pairs.position(time.time()) % envelope.duration if playing else None)

    def load_settings(self):
        """Everything except the file, which is loaded once with load_last_file()"""
        self.swap.setChecked(settings.stereo_pairs_swap.get())
        self.balance.setValue(round(settings.stereo_pairs_balance.get()))
        self.alternate.setChecked(settings.stereo_pairs_alternate.get())
        self.alternate_frequency.setValue(settings.stereo_pairs_alternate_frequency.get())
        self.file_smoothing.setValue(round(settings.soft_file_smoothing.get()))
        self.transition_smoothing.setValue(round(settings.soft_transition_smoothing.get()))
        self.controls_changed()

    def load_last_file(self):
        self.set_file(settings.stereo_pairs_file.get())

    def save_settings(self):
        settings.stereo_pairs_swap.set(self.swap.isChecked())
        settings.stereo_pairs_balance.set(float(self.balance.value()))
        settings.stereo_pairs_alternate.set(self.alternate.isChecked())
        settings.stereo_pairs_alternate_frequency.set(self.alternate_frequency.value())
        settings.soft_file_smoothing.set(float(self.file_smoothing.value()))
        settings.soft_transition_smoothing.set(float(self.transition_smoothing.value()))
        settings.stereo_pairs_file.set(self.path)
