"""
Named snapshots ("presets") of the signal settings.

A preset holds the settings of the tabs that are relevant for the active device,
plus the current limit, volume and pattern. Presets are stored in presets.json,
in the same directory as restim.ini.
"""
import datetime
import json
import logging
import math
import os
import re
from dataclasses import asdict, dataclass, field

from qt_ui import file_page, settings
from qt_ui.device_wizard.enums import DeviceConfiguration, DeviceType, WaveformType
from stim_math.limits import WaveformAmpltiudeFOC

logger = logging.getLogger('restim.presets')

FILE_FORMAT = 1

FOCSTIM_DEVICES = (DeviceType.FOCSTIM_THREE_PHASE, DeviceType.FOCSTIM_FOUR_PHASE)

DEVICE_NAMES = {
    DeviceType.AUDIO_THREE_PHASE: 'audio three-phase',
    DeviceType.FOCSTIM_THREE_PHASE: 'FOC-Stim three-phase',
    DeviceType.FOCSTIM_FOUR_PHASE: 'FOC-Stim four-phase',
}

# Which settings to store, for each tab in the main window.
# A tab must implement save_settings() and load_settings() to be listed here.
TAB_SETTINGS = {
    'tab_pulse_settings': [
        settings.pulse_carrier_frequency,
        settings.pulse_frequency,
        settings.pulse_width,
        settings.pulse_interval_random,
        settings.pulse_rise_time,
    ],
    'tab_carrier': [
        settings.mk312_carrier,
    ],
    'tab_volume': [
        settings.volume_ramp_target,
        settings.volume_ramp_increment_rate,
        settings.volume_inactivity_time,
        settings.volume_inactivity_threshold,
        settings.volume_inactivity_volume,
        settings.volume_slow_start_time,
        settings.tau_us,
        settings.pulse_frequency_calibration_enable,
        settings.burst_gap_enable,
    ],
    'tab_vibrate': [
        settings.vibration_1_enabled,
        settings.vibration_1_frequency,
        settings.vibration_1_strength,
        settings.vibration_1_left_right_bias,
        settings.vibration_1_high_low_bias,
        settings.vibration_1_random,
        settings.vibration_2_enabled,
        settings.vibration_2_frequency,
        settings.vibration_2_strength,
        settings.vibration_2_left_right_bias,
        settings.vibration_2_high_low_bias,
        settings.vibration_2_random,
    ],
    'tab_threephase': [
        settings.threephase_calibration_neutral,
        settings.threephase_calibration_right,
        settings.threephase_calibration_center,
        settings.threephase_transform_combobox_selection,
        settings.threephase_transform_enabled,
        settings.threephase_transform_rotate,
        settings.threephase_transform_mirror,
        settings.threephase_transform_limit_top,
        settings.threephase_transform_limit_bottom,
        settings.threephase_transform_limit_left,
        settings.threephase_transform_limit_right,
        settings.threephase_map_to_edge_start,
        settings.threephase_map_to_edge_length,
        settings.threephase_map_to_edge_invert,
    ],
    'page_file': [
        settings.stereo_pairs_file,
        settings.stereo_pairs_swap,
        settings.stereo_pairs_balance,
        settings.stereo_pairs_alternate,
        settings.stereo_pairs_alternate_frequency,
    ],
    'tab_fourphase': [
        settings.fourphase_calibration_a,
        settings.fourphase_calibration_b,
        settings.fourphase_calibration_c,
        settings.fourphase_calibration_d,
        settings.fourphase_calibration_center_reduction,
    ],
}



# Before files could be played in three-phase mode, this option did the same with a four-phase device.
OLD_SHARED_ELECTRODE = 'stereo_pairs/shared'

RENAMED_PATTERNS = {'stereo pairs AB / CD': 'audio file'}


class PresetError(Exception):
    """Something the user needs to know about. The message is shown in the UI."""


@dataclass
class Preset:
    name: str
    device_type: int
    waveform_type: int
    volume: float               # percent
    pattern: str
    pattern_velocity: float
    current_limit_amps: float | None = None     # FOC-Stim only
    saved_at: str = ''
    values: dict = field(default_factory=dict)  # Setting.key -> value

    @staticmethod
    def from_dict(d: dict):
        """Raises ValueError, TypeError or KeyError if the data is not a valid preset."""
        limit = d.get('current_limit_amps')
        return Preset(
            name=str(d['name']),
            device_type=DeviceType(d['device_type']).value,
            waveform_type=WaveformType(d['waveform_type']).value,
            volume=_to_type(d['volume'], float),
            pattern=str(d['pattern']),
            pattern_velocity=_to_type(d['pattern_velocity'], float),
            current_limit_amps=None if limit is None else _to_type(limit, float),
            saved_at=str(d.get('saved_at', '')),
            values=dict(d['values']),
        )


def _to_type(value, dtype):
    if dtype is bool:
        if not isinstance(value, bool):
            raise TypeError(f'expected true or false, got {value!r}')
        return value
    if dtype is str:
        if not isinstance(value, str):
            raise TypeError(f'expected text, got {value!r}')
        return value
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise TypeError(f'expected a number, got {value!r}')
    if not math.isfinite(value):
        raise ValueError(f'expected a finite number, got {value!r}')
    return dtype(value)


def _upgrade(preset: Preset) -> Preset:
    """Convert presets from older versions"""
    preset.pattern = RENAMED_PATTERNS.get(preset.pattern, preset.pattern)
    if preset.values.pop(OLD_SHARED_ELECTRODE, False) is True and preset.device_type == DeviceType.FOCSTIM_FOUR_PHASE.value:
        # The electrodes are used in the same way: A is left, B is right, C is both. Start without calibration.
        preset.device_type = DeviceType.FOCSTIM_THREE_PHASE.value
        for setting in TAB_SETTINGS['tab_fourphase']:
            preset.values.pop(setting.key, None)
        for setting in TAB_SETTINGS['tab_threephase']:
            preset.values[setting.key] = setting.default_value
    return preset


class PresetStore:
    def __init__(self, path=None):
        self.path = path or os.path.join(os.getcwd(), 'presets.json')
        self.presets: list[Preset] = []
        self.warning = ''
        self._load()

    def _load(self):
        try:
            with open(self.path, encoding='utf-8') as f:
                data = json.load(f)
            if data['format'] != FILE_FORMAT:
                raise ValueError(f"unknown file format {data['format']}")
            self.presets = [_upgrade(Preset.from_dict(d)) for d in data['presets']]
        except FileNotFoundError:
            pass
        except (OSError, ValueError, TypeError, KeyError, AttributeError) as e:
            # Move the file out of the way, so that saving never destroys it.
            logger.error(f'cannot read {self.path}: {e!r}')
            backup = f'{self.path}.unreadable-{datetime.datetime.now():%Y%m%d-%H%M%S}'
            try:
                os.replace(self.path, backup)
                self.warning = f'Presets could not be read. The file was kept as {os.path.basename(backup)}.'
            except OSError:
                self.warning = 'Presets could not be read.'

    def _write(self, presets: list[Preset]):
        data = {'format': FILE_FORMAT, 'presets': [asdict(p) for p in presets]}
        tmp = self.path + '.tmp'
        try:
            with open(tmp, 'w', encoding='utf-8') as f:
                json.dump(data, f, indent=2, ensure_ascii=False, allow_nan=False)
            os.replace(tmp, self.path)
        except (OSError, ValueError) as e:
            logger.error(f'cannot write {self.path}: {e!r}')
            raise PresetError(f'Could not write {self.path}:\n{e}')
        self.presets = presets

    def names(self) -> list[str]:
        return [p.name for p in self.presets]

    def find(self, name: str) -> Preset | None:
        """Names are not case-sensitive"""
        for p in self.presets:
            if p.name.casefold() == name.casefold():
                return p
        return None

    def save(self, preset: Preset):
        """Add the preset, or replace the one with the same name."""
        existing = self.find(preset.name)
        if existing:
            self._write([preset if p is existing else p for p in self.presets])
        else:
            self._write(self.presets + [preset])

    def delete(self, name: str):
        existing = self.find(name)
        self._write([p for p in self.presets if p is not existing])

    def rename(self, name: str, new_name: str):
        existing = self.find(name)
        other = self.find(new_name)
        if other and other is not existing:
            raise PresetError(f"There already is a preset named '{other.name}'.")
        renamed = Preset(**{**asdict(existing), 'name': new_name})
        self._write([renamed if p is existing else p for p in self.presets])

    def suggest_name(self, based_on: str = '') -> str:
        """'soft' -> 'soft v2' -> 'soft v3'"""
        if not based_on:
            base, number, template = '', 1, 'Preset {n}'
        else:
            match = re.fullmatch(r'(.*\S)\s+v(\d+)', based_on, re.IGNORECASE)
            base, number = (match[1], int(match[2]) + 1) if match else (based_on, 2)
            template = '{base} v{n}'
        while self.find(template.format(base=base, n=number)):
            number += 1
        return template.format(base=base, n=number)


def check_device_supported(config: DeviceConfiguration):
    if config.device_type == DeviceType.NONE:
        raise PresetError('Select a device first, with Setup → Device selection wizard.')
    if config.device_type not in DEVICE_NAMES or config.waveform_type == WaveformType.A_B_TESTING:
        raise PresetError('Presets are not available for NeoStim and A/B testing.')


def check_preset_matches_device(preset: Preset, config: DeviceConfiguration):
    check_device_supported(config)
    if (preset.device_type, preset.waveform_type) != (config.device_type.value, config.waveform_type.value):
        def describe(device_type, waveform_type):
            name = DEVICE_NAMES.get(device_type, device_type.name)
            return f"{name}, {waveform_type.name.lower().replace('_', ' ')}"
        raise PresetError(
            f"'{preset.name}' was saved for: {describe(DeviceType(preset.device_type), WaveformType(preset.waveform_type))}.\n"
            f"The active device is: {describe(config.device_type, config.waveform_type)}.\n\n"
            f"Change the device with the device selection wizard to use this preset.")


def _active_tabs(window):
    for tab_name, tab_settings in TAB_SETTINGS.items():
        tab = getattr(window, tab_name)
        if tab is window.page_file:
            if file_page.active_mode():
                yield tab, tab_settings
        elif window.tabWidget.isTabVisible(window.tabWidget.indexOf(tab)):
            yield tab, tab_settings


def capture(window, name: str) -> Preset:
    """Create a preset from what is currently set in the user interface."""
    config = DeviceConfiguration.from_settings()
    check_device_supported(config)

    values = {}
    for tab, tab_settings in _active_tabs(window):
        tab.save_settings()
        for setting in tab_settings:
            values[setting.key] = setting.dtype(setting.get())

    return Preset(
        name=name,
        device_type=config.device_type.value,
        waveform_type=config.waveform_type.value,
        volume=window.doubleSpinBox_volume.value(),
        pattern=window.comboBox_patternSelect.currentText(),
        pattern_velocity=window.doubleSpinBox.value(),
        current_limit_amps=config.waveform_amplitude_amps if config.device_type in FOCSTIM_DEVICES else None,
        saved_at=datetime.datetime.now().isoformat(timespec='seconds'),
        values=values,
    )


def clamped_current_limit(preset: Preset) -> float | None:
    if preset.current_limit_amps is None:
        return None
    return min(max(preset.current_limit_amps, WaveformAmpltiudeFOC.min), WaveformAmpltiudeFOC.max)


def apply(window, preset: Preset, restore_current_limit=True) -> list[str]:
    """
    Load the preset into the user interface. Returns notes for the user about
    anything that differs from what is stored in the preset.

    Safety: this always stops the signal and never increases the volume.
    The frequency limits from the device wizard stay in effect.
    """
    config = DeviceConfiguration.from_settings()
    check_preset_matches_device(preset, config)
    notes = []

    window.signal_stop()

    if restore_current_limit and config.device_type in FOCSTIM_DEVICES and preset.current_limit_amps is not None:
        settings.device_config_waveform_amplitude_amps.set(clamped_current_limit(preset))

    for tab, tab_settings in _active_tabs(window):
        tab.save_settings()     # anything missing in the preset keeps its current value
        wanted = {}
        for setting in tab_settings:
            if setting.key not in preset.values:
                notes.append(f'{setting.key} is not in the preset')
                continue
            try:
                wanted[setting] = _to_type(preset.values[setting.key], setting.dtype)
            except (TypeError, ValueError) as e:
                notes.append(f'{setting.key} ignored: {e}')
        for setting, value in wanted.items():
            setting.set(value)
        tab.load_settings()

        tab.save_settings()     # read back what the controls accepted
        for setting, value in wanted.items():
            # controls round to a few decimals
            if setting.dtype is not str and abs(setting.get() - value) > 0.02 + abs(value) * 1e-3:
                notes.append(f'{setting.key} adjusted from {value:g} to {setting.get():g}')

    index = window.comboBox_patternSelect.findText(preset.pattern)
    if index != -1:
        window.comboBox_patternSelect.setCurrentIndex(index)
    else:
        notes.append(f"pattern '{preset.pattern}' is not available")
    window.doubleSpinBox.setValue(preset.pattern_velocity)

    current_volume = window.doubleSpinBox_volume.value()
    if preset.volume < current_volume:
        window.doubleSpinBox_volume.setValue(preset.volume)
    elif preset.volume > current_volume:
        notes.insert(0, f'volume kept at {current_volume:g}%, saved at {preset.volume:g}%')

    settings.get_settings_instance().sync()
    logger.info(f"loaded preset '{preset.name}'. {'; '.join(notes)}")
    return notes
