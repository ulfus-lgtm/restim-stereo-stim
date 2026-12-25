import os

from PySide6.QtCore import Qt, Signal
from PySide6.QtWidgets import (
    QComboBox, QGridLayout, QGroupBox, QInputDialog, QLabel, QLineEdit, QMenu, QMessageBox, QPushButton, QSizePolicy
)

from qt_ui import file_page, presets, settings
from qt_ui.device_wizard.enums import DeviceConfiguration, DeviceType, WaveformType
from qt_ui.presets import Preset, PresetError, PresetStore
from stim_math.stereo_envelope import StereoEnvelope

MAX_MESSAGE_LINES = 4


class PresetWidget(QGroupBox):
    """Save the current settings under a name, and load them again."""

    changed = Signal(str)   # presets or selection changed by the user, with the name of the selected preset

    def __init__(self, window, store: PresetStore = None, show_file_name=False):
        super().__init__('Presets', window)
        self.window_ = window
        self.show_file_name = show_file_name
        self.store = store or PresetStore()

        self.combobox = QComboBox(self)
        self.combobox.setPlaceholderText('no presets saved')
        # long names must not make the panel wider
        self.combobox.setSizeAdjustPolicy(QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon)
        self.combobox.setMinimumContentsLength(8)

        self.button_load = QPushButton('Load', self)
        self.button_load.setToolTip('Stop the signal and load the selected preset.\nNever increases the volume.')
        self.button_save_new = QPushButton('Save new…', self)
        self.button_save_new.setToolTip('Save the current settings as a new preset')
        self.button_update = QPushButton('Update', self)
        self.button_update.setToolTip('Replace the selected preset with the current settings')
        self.button_more = QPushButton('More', self)
        menu = QMenu(self.button_more)
        self.action_rename = menu.addAction('Rename…')
        self.action_delete = menu.addAction('Delete…')
        self.button_more.setMenu(menu)

        self.label = QLabel(self)
        self.label.setWordWrap(True)
        self.label.setTextFormat(Qt.TextFormat.PlainText)
        self.label.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred)

        layout = QGridLayout(self)
        layout.addWidget(self.combobox, 0, 0, 1, 2)
        layout.addWidget(self.button_load, 1, 0)
        layout.addWidget(self.button_save_new, 1, 1)
        layout.addWidget(self.button_update, 2, 0)
        layout.addWidget(self.button_more, 2, 1)
        layout.addWidget(self.label, 3, 0, 1, 2)
        layout.setVerticalSpacing(4)

        self.button_load.clicked.connect(lambda: self.guard(self.load))
        self.button_save_new.clicked.connect(lambda: self.guard(self.save_new))
        self.button_update.clicked.connect(lambda: self.guard(self.update_selected))
        self.action_rename.triggered.connect(lambda: self.guard(self.rename))
        self.action_delete.triggered.connect(lambda: self.guard(self.delete))
        self.combobox.currentIndexChanged.connect(self.selection_changed)
        self.combobox.currentIndexChanged.connect(lambda _: self.changed.emit(self.combobox.currentText()))

        self.set_store(self.store)

    def set_store(self, store: PresetStore):
        self.store = store
        name = os.path.basename(store.audio_path)
        if not name:
            self.setTitle('Presets')
        else:
            self.setTitle(f'Presets for {name}' if self.show_file_name else 'Presets for this file')
        self.refresh(store.last_used)
        self.set_message(store.warning)

    # user interaction, replaced in tests

    def show_error(self, text):
        QMessageBox.warning(self, 'Presets', text)

    def ask_name(self, title, suggestion) -> str | None:
        name, ok = QInputDialog.getText(self, title, 'Name:', QLineEdit.EchoMode.Normal, suggestion)
        return name if ok else None

    def confirm(self, text) -> bool:
        return QMessageBox.question(self, 'Presets', text) == QMessageBox.StandardButton.Yes

    def ask_raise_current_limit(self, preset: Preset, current: float, new: float) -> bool | None:
        """True: raise the limit, False: keep the current limit, None: cancel"""
        box = QMessageBox(self)
        box.setIcon(QMessageBox.Icon.Warning)
        box.setWindowTitle('Presets')
        box.setText(f"'{preset.name}' raises the current limit from {current * 1000:.0f} mA to {new * 1000:.0f} mA.")
        box.setInformativeText('The same volume will feel stronger with a higher limit.')
        keep = box.addButton(f'Keep {current * 1000:.0f} mA', QMessageBox.ButtonRole.AcceptRole)
        increase = box.addButton(f'Use {new * 1000:.0f} mA', QMessageBox.ButtonRole.AcceptRole)
        box.addButton(QMessageBox.StandardButton.Cancel)
        box.setDefaultButton(keep)
        box.exec()
        return {keep: False, increase: True}.get(box.clickedButton())

    # actions

    def guard(self, action):
        try:
            action()
        except PresetError as e:
            self.show_error(str(e))

    def load(self):
        preset = self.selected()
        if preset is not None:
            self.load_preset(preset)

    def load_preset(self, preset: Preset):
        audio_file = presets.audio_file_of(preset)
        if audio_file and not self.store.audio_path:
            raise PresetError(f"'{preset.name}' belongs to this file, which is missing:\n{audio_file}")
        if not self.select_mode(preset):
            return
        config = DeviceConfiguration.from_settings()
        presets.check_preset_matches_device(preset, config)

        restore_limit = True
        new_limit = presets.clamped_current_limit(preset)
        if new_limit is not None and new_limit > config.waveform_amplitude_amps + 0.0001:
            restore_limit = self.ask_raise_current_limit(preset, config.waveform_amplitude_amps, new_limit)
            if restore_limit is None:
                return

        notes = presets.apply(self.window_, preset, restore_limit)
        if not restore_limit:
            notes.insert(0, f'current limit kept at {config.waveform_amplitude_amps * 1000:.0f} mA')
        self.store.set_last_used(preset.name)
        self.refresh(preset.name)
        self.changed.emit(preset.name)
        self.set_message(f"Loaded '{preset.name}'.", notes)

    def set_up(self, envelope: StereoEnvelope):
        """Choose the settings for a new file, and save them."""
        name = os.path.splitext(os.path.basename(self.store.audio_path))[0]
        new, notes = presets.set_up_for_file(self.window_, envelope, name)
        self.store.last_used = name
        self.store.add(new)
        settings.get_settings_instance().sync()
        self.refresh(name)
        self.changed.emit(name)
        self.set_message('New file: saved two presets.', ([self.store.warning] if self.store.warning else []) + notes)

    def select_mode(self, preset: Preset) -> bool:
        """Offer to switch between three-phase and four-phase. Returns False to cancel."""
        current = file_page.active_mode()
        wanted = DeviceType(preset.device_type)
        if current is None or wanted == current or wanted not in file_page.MODES \
                or preset.waveform_type != WaveformType.PULSE_BASED.value:
            return True
        if not self.confirm(f"'{preset.name}' is for {file_page.MODES[wanted]}. "
                            f"Switch from {file_page.MODES[current]} to {file_page.MODES[wanted]}?\n\n"
                            f"For audio files: {file_page.WIRING[wanted]}"):
            return False
        self.window_.set_mode(wanted)
        return True

    def save_new(self):
        presets.check_device_supported(DeviceConfiguration.from_settings())
        selected = self.selected()
        name = self.ask_name('Save new preset', self.store.suggest_name(selected.name if selected else ''))
        if name is None:
            return
        name = self.validated_name(name)
        existing = self.store.find(name)
        if existing and not self.confirm(f"Replace the existing preset '{existing.name}'?"):
            return
        self.save_as(name)

    def update_selected(self):
        preset = self.selected()
        if preset is None:
            return
        presets.check_preset_matches_device(preset, DeviceConfiguration.from_settings())
        if self.confirm(f"Replace '{preset.name}' with the current settings?"):
            self.save_as(preset.name)

    def rename(self):
        preset = self.selected()
        if preset is None:
            return
        name = self.ask_name('Rename preset', preset.name)
        if name is None:
            return
        name = self.validated_name(name)
        self.store.rename(preset.name, name)
        self.refresh(name)
        self.changed.emit(name)
        self.set_message(f"Renamed to '{name}'.")

    def delete(self):
        preset = self.selected()
        if preset and self.confirm(f"Delete preset '{preset.name}'?"):
            self.store.delete(preset.name)
            self.refresh()
            self.changed.emit(self.combobox.currentText())
            self.set_message(f"Deleted '{preset.name}'.")

    # helpers

    def save_as(self, name):
        preset = presets.capture(self.window_, name)
        self.store.last_used = name
        self.store.save(preset)
        settings.get_settings_instance().sync()
        self.refresh(name)
        self.changed.emit(name)
        self.set_message(f"Saved '{name}'.")

    @staticmethod
    def validated_name(name) -> str:
        name = ' '.join(name.split())
        if not name:
            raise PresetError('Enter a name for the preset.')
        return name

    def selected(self) -> Preset | None:
        return self.store.find(self.combobox.currentText()) if self.combobox.currentIndex() != -1 else None

    def refresh(self, select: str = None):
        names = sorted(self.store.names(), key=str.casefold)
        select = select or self.combobox.currentText()
        self.combobox.blockSignals(True)
        self.combobox.clear()
        for name in names:
            self.combobox.addItem(name)
            self.combobox.setItemData(self.combobox.count() - 1, self.describe(self.store.find(name)),
                                      Qt.ItemDataRole.ToolTipRole)
        if names:
            self.combobox.setCurrentIndex(max(0, self.combobox.findText(select)))
        self.combobox.blockSignals(False)
        self.selection_changed()

    def selection_changed(self, _=None):
        preset = self.selected()
        for button in (self.button_load, self.button_update, self.button_more):
            button.setEnabled(preset is not None)
        self.combobox.setToolTip(self.describe(preset) if preset else '')

    def set_message(self, text, notes=()):
        lines = [text] + [f'• {note}' for note in notes]
        self.label.setToolTip('\n'.join(lines))
        if len(lines) > MAX_MESSAGE_LINES:
            hidden = len(lines) - (MAX_MESSAGE_LINES - 1)
            lines = lines[:MAX_MESSAGE_LINES - 1] + [f'• {hidden} more (hover to see all)']
        self.label.setText('\n'.join(lines))
        self.label.setVisible(bool(text))
        self.reserve_label_height()

    def reserve_label_height(self):
        # layouts reserve too little space for word-wrapped labels, which squeezes the widgets below
        margins = self.layout().contentsMargins()
        width = self.contentsRect().width() - margins.left() - margins.right()
        self.label.setMinimumHeight(max(0, self.label.heightForWidth(width)))

    def resizeEvent(self, event):
        super().resizeEvent(event)
        self.reserve_label_height()

    def describe(self, preset: Preset) -> str:
        carrier, frequency, width, _, _ = self.window_.tab_pulse_settings.active_settings()
        mode = file_page.MODES.get(DeviceType(preset.device_type))
        lines = [preset.name] + ([f'mode: {mode}'] if mode else [])
        lines += [f"saved: {preset.saved_at.replace('T', ' ')}", f'volume: {preset.volume:g}%']
        if preset.current_limit_amps is not None:
            lines.append(f'current limit: {preset.current_limit_amps * 1000:.0f} mA')
        for label, setting, unit in (
                ('carrier', carrier, 'Hz'),
                ('carrier', settings.mk312_carrier, 'Hz'),
                ('pulse frequency', frequency, 'Hz'),
                ('pulse width', width, 'cycles'),
        ):
            if setting.key in preset.values:
                lines.append(f'{label}: {preset.values[setting.key]} {unit}')
        lines.append(f'pattern: {preset.pattern}')
        if preset.values.get(settings.stereo_pairs_swap.key):
            lines.append('left and right swapped')
        return '\n'.join(lines)
