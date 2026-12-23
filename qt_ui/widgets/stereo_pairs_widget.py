import logging
import os
import threading
import time

import numpy as np
from PySide6.QtCore import QObject, Qt, QTimer, Signal
from PySide6.QtWidgets import (
    QCheckBox, QDoubleSpinBox, QFileDialog, QFormLayout, QGroupBox, QHBoxLayout, QLabel, QMessageBox, QProgressBar,
    QPushButton,
    QSizePolicy, QSlider, QSpinBox, QWidget
)

from qt_ui import settings
from qt_ui.file_dialog import FileDialog
from stim_math import stereo_file
from stim_math.stereo_envelope import StereoEnvelope, StereoEnvelopeError
from stim_math.stereo_pairs import StereoPairs

logger = logging.getLogger('restim.stereo_pairs')

AUDIO_FILES = '*.mp3 *.wav *.flac *.ogg *.aif *.aiff'


class EnvelopeLoader(QObject):
    """Analyze audio files in the background, because long files take a while."""
    finished = Signal(str, object)      # path, StereoEnvelope or error message

    def load(self, path: str, tau: float):
        threading.Thread(target=self._run, args=(path, tau), daemon=True).start()

    def _run(self, path, tau):
        try:
            result = stereo_file.load(path, tau)
        except StereoEnvelopeError as e:
            result = str(e)
        except Exception as e:
            logger.exception(f'cannot analyze {path}')
            result = f'cannot analyze the file: {e!r}'
        try:
            self.finished.emit(path, result)
        except RuntimeError:
            pass    # the application was closed in the meantime


class Converter(QObject):
    """Convert audio files in the background"""
    progress = Signal(str)
    finished = Signal(list)     # one line of text for each file

    def convert(self, paths: list[str], tau: float):
        threading.Thread(target=self._run, args=(paths, tau), daemon=True).start()

    def _run(self, paths, tau):
        lines = []
        for i, path in enumerate(paths):
            name = os.path.basename(path)
            self._emit(self.progress, f'Converting {i + 1} of {len(paths)}: {name}…')
            try:
                output = stereo_file.convert(path, tau)
                lines.append(f'{name} ({_size(path)}) → {os.path.basename(output)} ({_size(output)})')
            except StereoEnvelopeError as e:
                lines.append(f'{name}: {e}')
            except Exception as e:
                logger.exception(f'cannot convert {path}')
                lines.append(f'{name}: {e!r}')
        self._emit(self.finished, lines)

    @staticmethod
    def _emit(signal, value):
        try:
            signal.emit(value)
        except RuntimeError:
            pass    # the application was closed in the meantime


def _size(path: str) -> str:
    size = os.path.getsize(path)
    return f'{size / 1e6:.1f} MB' if size >= 1e6 else f'{size / 1e3:.0f} KB'


class StereoPairsWidget(QGroupBox):
    def __init__(self, parent=None):
        super().__init__('Stereo pairs', parent)
        self.stereo_pairs = StereoPairs()
        self.path = ''
        self.loader = EnvelopeLoader(self)
        self.loader.finished.connect(self.file_loaded)
        self.converter = Converter(self)
        self.converter.progress.connect(self.convert_progress)
        self.converter.finished.connect(self.convert_finished)

        self.label_pattern = QLabel("Select the pattern 'stereo pairs AB / CD' to use this.")
        self.label_pattern.setWordWrap(True)

        self.button_file = QPushButton('Choose…')
        self.button_file.setToolTip('Follow the loudness of the left and right channel of an audio file.\n'
                                    'The waveform is set in the pulse settings.')
        self.button_constant = QPushButton('Constant')
        self.button_constant.setToolTip('Constant level, without a file')
        self.button_convert = QPushButton('Convert…')
        self.button_convert.setToolTip('Convert audio files to small .rstim files, that can be used instead.\n'
                                       'The audio files are not changed.')
        self.label_file = QLabel()
        self.label_file.setWordWrap(True)
        self.label_file.setTextFormat(Qt.TextFormat.PlainText)
        self.label_file.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred)

        self.shared = QCheckBox('shared electrode: A = left, B = right, C = both')
        self.shared.setToolTip('For files that make waves with two slightly different frequencies.\n'
                               'Off: two separate pairs, AB = left, CD = right.\n'
                               'On: three electrodes, D is not used.')
        self.swap = QCheckBox('swap left and right')

        self.balance_slider = QSlider(Qt.Orientation.Horizontal, minimum=-100, maximum=100)
        self.balance_slider.setToolTip('Left: weaker CD, right: weaker AB.\nNever makes a side stronger.')
        self.balance = QSpinBox(minimum=-100, maximum=100)
        self.balance.setKeyboardTracking(False)
        self.balance_reset = QPushButton('Center')

        self.alternate = QCheckBox('alternate between left and right, times per second:')
        self.alternate.setToolTip('Only one side is active at a time, so no current flows between separate pairs.\n'
                                  'Adds a pulsing sensation.')
        self.alternate_frequency = QDoubleSpinBox(minimum=0.1, maximum=10, singleStep=0.5, decimals=1)
        self.alternate_frequency.setKeyboardTracking(False)

        self.label_left = QLabel()
        self.label_right = QLabel()
        self.level_left = QProgressBar(maximum=100, textVisible=False)
        self.level_right = QProgressBar(maximum=100, textVisible=False)

        def row(*widgets):
            container = QWidget()
            layout = QHBoxLayout(container)
            layout.setContentsMargins(0, 0, 0, 0)
            for widget in widgets:
                layout.addWidget(widget)
            return container

        layout = QFormLayout(self)
        layout.setFieldGrowthPolicy(QFormLayout.FieldGrowthPolicy.AllNonFixedFieldsGrow)
        layout.addRow(self.label_pattern)
        layout.addRow('source', row(self.button_file, self.button_constant, self.button_convert))
        layout.addRow('', self.label_file)
        layout.addRow('', self.shared)
        layout.addRow('', self.swap)
        layout.addRow('balance', row(self.balance_slider, self.balance, self.balance_reset))
        layout.addRow(row(self.alternate, self.alternate_frequency))
        layout.addRow('level', row(self.label_left, self.level_left, self.label_right, self.level_right))

        self.button_file.clicked.connect(self.choose_file)
        self.button_constant.clicked.connect(lambda: self.set_file(''))
        self.button_convert.clicked.connect(self.choose_files_to_convert)
        self.balance_slider.valueChanged.connect(self.balance.setValue)
        self.balance.valueChanged.connect(self.balance_slider.setValue)
        self.balance.valueChanged.connect(self.controls_changed)
        self.balance_reset.clicked.connect(lambda: self.balance.setValue(0))
        self.shared.toggled.connect(self.controls_changed)
        self.swap.toggled.connect(self.controls_changed)
        self.alternate.toggled.connect(self.controls_changed)
        self.alternate_frequency.valueChanged.connect(self.controls_changed)

        self.level_timer = QTimer(self)
        self.level_timer.setInterval(50)
        self.level_timer.timeout.connect(self.refresh_levels)
        self.level_timer.start()

        self.load_settings()

    def controls_changed(self, _=None):
        shared = self.shared.isChecked()
        self.stereo_pairs.set_shared(shared, time.time())
        self.label_left.setText('A' if shared else 'AB')
        self.label_right.setText('B' if shared else 'CD')
        self.stereo_pairs.swap = self.swap.isChecked()
        self.stereo_pairs.balance = self.balance.value() / 100
        self.stereo_pairs.alternate = self.alternate.isChecked()
        self.stereo_pairs.alternate_frequency = self.alternate_frequency.value()

    def choose_file(self):
        dialog = FileDialog(self)
        dialog.setWindowTitle('Choose a stereostim file')
        dialog.setFileMode(QFileDialog.FileMode.ExistingFile)
        dialog.setNameFilters([f'Stereostim files (*{stereo_file.EXTENSION} {AUDIO_FILES})', 'All files (*)'])
        if dialog.exec():
            self.set_file(dialog.selectedFiles()[0])

    def choose_files_to_convert(self):
        dialog = FileDialog(self)
        dialog.setWindowTitle('Choose audio files to convert')
        dialog.setFileMode(QFileDialog.FileMode.ExistingFiles)
        dialog.setNameFilters([f'Audio files ({AUDIO_FILES})', 'All files (*)'])
        if dialog.exec():
            self.convert_files(dialog.selectedFiles())

    def convert_files(self, paths: list[str]):
        existing = [os.path.basename(p) for p in map(stereo_file.output_path, paths) if os.path.exists(p)]
        if existing and not self.confirm('These files already exist. Replace them?\n\n' + '\n'.join(existing)):
            return
        self.button_convert.setEnabled(False)
        self.converter.convert(paths, settings.tau_us.get() * 1e-6)

    def convert_progress(self, text: str):
        self.button_convert.setToolTip(text)
        self.button_convert.setText('Converting…')

    def convert_finished(self, lines: list[str]):
        self.button_convert.setText('Convert…')
        self.button_convert.setEnabled(True)
        self.show_message('\n'.join(lines))

    def confirm(self, text: str) -> bool:
        return QMessageBox.question(self, 'Convert', text) == QMessageBox.StandardButton.Yes

    def show_message(self, text: str):
        QMessageBox.information(self, 'Convert', text)

    def set_file(self, path: str):
        """There is no output until the file is loaded. An empty path selects a constant level."""
        self.path = path
        if path:
            self.stereo_pairs.muted = True
            self.label_file.setText(f'Loading {os.path.basename(path)}…')
            self.loader.load(path, settings.tau_us.get() * 1e-6)
        else:
            self.stereo_pairs.set_source(None, time.time())
            self.label_file.setText('constant level')

    def file_loaded(self, path: str, result):
        if path != self.path:
            return      # another file was selected in the meantime
        name = os.path.basename(path)
        if isinstance(result, StereoEnvelope):
            self.stereo_pairs.set_source(result, time.time())
            self.label_file.setText(f'{name}\n{self.describe(result)}')
        else:
            logger.error(f'{path}: {result}')
            self.label_file.setText(f'{name}: {result}\nThere is no output.')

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
                         f'needs a shared electrode')
        carriers = [c for c in (envelope.carrier_left, envelope.carrier_right) if c is not None]
        if not beat and len(carriers) == 2 and abs(carriers[0] - carriers[1]) > 5:
            lines.append('The channels have different frequencies, but both pairs use the carrier '
                         'frequency from the pulse settings.')
        return '\n'.join(lines)

    def refresh_levels(self):
        if self.isVisible():
            left, right = self.stereo_pairs.levels(time.time())
            self.level_left.setValue(round(left * 100))
            self.level_right.setValue(round(right * 100))

    def load_settings(self):
        self.shared.setChecked(settings.stereo_pairs_shared.get())
        self.swap.setChecked(settings.stereo_pairs_swap.get())
        self.balance.setValue(round(settings.stereo_pairs_balance.get()))
        self.alternate.setChecked(settings.stereo_pairs_alternate.get())
        self.alternate_frequency.setValue(settings.stereo_pairs_alternate_frequency.get())
        self.controls_changed()
        self.set_file(settings.stereo_pairs_file.get())

    def save_settings(self):
        settings.stereo_pairs_shared.set(self.shared.isChecked())
        settings.stereo_pairs_swap.set(self.swap.isChecked())
        settings.stereo_pairs_balance.set(float(self.balance.value()))
        settings.stereo_pairs_alternate.set(self.alternate.isChecked())
        settings.stereo_pairs_alternate_frequency.set(self.alternate_frequency.value())
        settings.stereo_pairs_file.set(self.path)
