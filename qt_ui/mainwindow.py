import json
import os
import sys
import time
from dataclasses import asdict
from enum import Enum

from PySide6 import QtGui
from PySide6.QtCore import Qt, QTimer
from PySide6.QtHttpServer import QHttpServerRequest
from PySide6.QtWidgets import (
    QMessageBox, QApplication, QMainWindow, QWidget, QSizePolicy, QFrame, QStyleFactory, QVBoxLayout, QHBoxLayout, QLCDNumber
)
import logging

from net.media_source.internal import Internal
from qt_ui.algorithm_factory import AlgorithmFactory
from qt_ui.file_page import WIRING, active_mode
from qt_ui.main_window_ui import Ui_MainWindow
import qt_ui.patterns.threephase_patterns
import qt_ui.patterns.fourphase_patterns
from device.audio.audio_stim_device import AudioStimDevice
import net.websocketserver
import net.tcpudpserver
import net.http_server
import qt_ui.funscript_conversion_dialog
import qt_ui.simfile_conversion_dialog
import qt_ui.focstim_flash_dialog
import qt_ui.funscript_decomposition_dialog
import qt_ui.preferences_dialog
import qt_ui.about_dialog
import qt_ui.settings
from qt_ui.services.sleep_inhibitor import SleepInhibitor
import net.serialproxy
import net.buttplug_wsdm_client
from qt_ui import resources
from qt_ui.models.funscript_kit import FunscriptKitModel
from qt_ui.models.script_mapping import ScriptMappingModel
from device.focstim.proto_device import EMERGENCY_VOLUME, FOCStimProtoDevice, LSM6DSOX_SAMPLERATE_HZ
from device.neostim.neostim_device import NeoStim
from qt_ui.widgets.battery_progress_bar import BatteryProgressBar
from qt_ui.patterns.fourphase.stereo_pairs import PATTERN_NAME
from qt_ui.presets import PresetError, PresetStore, capture, move_presets_to_files, preset_in_converted_file
from qt_ui.widgets.preset_widget import PresetWidget
from qt_ui.widgets.signal_switch import NAMES, SignalSwitch
from stim_math.axis import create_temporal_axis
from stim_math.signal_version import SignalVersion
from stim_math.stereo_envelope import StereoEnvelope


import sounddevice as sd

from qt_ui.device_wizard.wizard import DeviceSelectionWizard
from qt_ui.device_wizard.enums import DeviceConfiguration, DeviceType, WaveformType

from qt_ui.tcode_command_router import TCodeCommandRouter

logger = logging.getLogger('restim.main')


class PlayState(Enum):
    STOPPED = 0
    PLAYING = 1


class Window(QMainWindow, Ui_MainWindow):
    def __init__(self, parent=None):
        super().__init__(parent)
        self.setupUi(self)

        self.sleep_inhibitor = SleepInhibitor()
        self.preset_widget = None
        self.file_preset_widget = None

        # there is no media player and there are no funscripts
        self.media_sync = Internal()
        self.script_mapping = ScriptMappingModel()

        self._set_playstate(PlayState.STOPPED)

        # set the first tab as active tab, in case we forgot to set it in designer
        self.tabWidget.setCurrentIndex(0)

        # TODO: credit https://glyphs.fyi/ for icons
        icon = QtGui.QIcon()
        icon.addPixmap(QtGui.QPixmap(resources.favicon), QtGui.QIcon.Normal, QtGui.QIcon.Off)
        self.setWindowIcon(icon)

        # setup left toolbar
        spacer = QWidget()
        spacer.sizePolicy()
        spacer.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)

        self.battery_bar = BatteryProgressBar(self)
        self.battery_bar.setSizePolicy(QSizePolicy.Policy.Fixed, QSizePolicy.Policy.Fixed)

        self.device_volume_display = QLCDNumber(self, digitCount=3, segmentStyle=QLCDNumber.SegmentStyle.Filled)
        self.device_volume_display.setToolTip("Device volume\r\nAdjust with knob on device")
        self.device_volume_display.setFixedHeight(30)
        self.device_volume_display.display(0)
        self.last_device_volume = None

        self.frame = QWidget()
        frame_layout = QVBoxLayout(self.toolBar)
        frame_layout.addWidget(spacer)
        frame_layout.addWidget(self.device_volume_display)
        frame_layout.addWidget(self.battery_bar)
        self.frame.setLayout(frame_layout)
        self.toolBar.insertWidget(self.actionStart, self.frame)

        line = QFrame()
        line.setFrameShape(QFrame.Shape.HLine)
        line.setFrameShadow(QFrame.Shadow.Sunken)
        self.toolBar.insertWidget(self.actionStart, line)

        self.signal_switch = SignalSwitch(self)
        self.signal_switch.selected.connect(self.select_signal)
        self.signal_switch_action = self.toolBar.insertWidget(self.actionStart, self.signal_switch)
        self.signal_switch_timer = QTimer(self)
        self.signal_switch_timer.setInterval(20)
        self.signal_switch_timer.timeout.connect(self.finish_signal_switch)

        self.doubleSpinBox_volume.setValue(qt_ui.settings.volume_default_level.get())
        self.tab_volume.link_volume_controls(self.doubleSpinBox_volume, self.progressBar_volume)
        self.tab_volume.burst_gap_enable_changed.connect(self.tab_pulse_settings.burst_gap_enable_changed)
        self.tab_volume.burst_gap_changed() # trigger update

        # default alpha/beta axis. Used by:
        # pattern generator
        # network stuff (intiface, tcode)
        self.alpha = create_temporal_axis(0.0)
        self.beta = create_temporal_axis(0.0)

        self.intensity_a = create_temporal_axis(0.0)
        self.intensity_b = create_temporal_axis(0.0)
        self.intensity_c = create_temporal_axis(0.0)
        self.intensity_d = create_temporal_axis(0.0)

        self.sensor_suppression = create_temporal_axis(0.0)

        self.tcode_command_router = TCodeCommandRouter(
            self.alpha,
            self.beta,

            self.tab_volume.axis_api_volume,
            self.tab_volume.axis_external_volume,

            self.tab_carrier.axis_carrier,  # this gets set to the device-specific axis later

            self.tab_pulse_settings.axis_pulse_frequency,
            self.tab_pulse_settings.axis_pulse_width,
            self.tab_pulse_settings.axis_pulse_interval_random,
            self.tab_pulse_settings.axis_pulse_rise_time,

            self.tab_vibrate.vibration_1.frequency,
            self.tab_vibrate.vibration_1.strength,
            self.tab_vibrate.vibration_1.left_right_bias,
            self.tab_vibrate.vibration_1.high_low_bias,
            self.tab_vibrate.vibration_1.random,

            self.tab_vibrate.vibration_2.frequency,
            self.tab_vibrate.vibration_2.strength,
            self.tab_vibrate.vibration_2.left_right_bias,
            self.tab_vibrate.vibration_2.high_low_bias,
            self.tab_vibrate.vibration_2.random,

            self.intensity_a,
            self.intensity_b,
            self.intensity_c,
            self.intensity_d,

            self.sensor_suppression,

            # TODO: neostim
        )

        # threephase view
        self.motion_3 = qt_ui.patterns.threephase_patterns.ThreephaseMotionGenerator(
            self, self.alpha, self.beta, self.page_file.stereo_pairs)
        self.graphicsView_threephase.set_transform_params(self.tab_threephase.transform_params)
        self.graphicsView_threephase.mousePositionChanged.connect(self.motion_3.mouse_event)
        self.motion_3.position_updated.connect(self.graphicsView_threephase.set_cursor_position_ab)
        self.motion_3.path_updated.connect(self.graphicsView_threephase.set_path)

        # fourphase view
        self.motion_4 = qt_ui.patterns.fourphase_patterns.FourphaseMotionGenerator(
            self, self.intensity_a, self.intensity_b, self.intensity_c, self.intensity_d,
            self.page_file.stereo_pairs)
        self.graphicsView_fourphase.mouse_update_all.connect(self.motion_4.mouse_event)
        self.graphicsView_fourphase.mouse_update_e1.connect(self.motion_4.mouse_event_e1)
        self.graphicsView_fourphase.mouse_update_e2.connect(self.motion_4.mouse_event_e2)
        self.graphicsView_fourphase.mouse_update_e3.connect(self.motion_4.mouse_event_e3)
        self.graphicsView_fourphase.mouse_update_e4.connect(self.motion_4.mouse_event_e4)
        self.motion_4.position_updated.connect(self.graphicsView_fourphase.set_electrode_intensities)

        # TODO: implement details for 4-phase
        self.tab_details.set_axis(
            self.alpha,
            self.beta,
            self.tab_threephase.calibrate_params,
            self.tab_threephase.transform_params,
        )
        # self.tab_details.set_config_manager(self.threephase_parameters)

        self.comboBox_patternSelect.currentIndexChanged.connect(self.pattern_selection_changed)
        self.motion_3.set_pattern(self.comboBox_patternSelect.currentText())
        self.doubleSpinBox.valueChanged.connect(self.motion_3.set_velocity)
        self.doubleSpinBox.valueChanged.connect(self.motion_4.set_velocity)
        self.motion_3.set_velocity(self.doubleSpinBox.value())

        self.output_device = None

        self.websocket_server = net.websocketserver.WebSocketServer(self)
        self.websocket_server.new_tcode_command.connect(self.tcode_command_router.route_command)

        self.http_server = net.http_server.HttpServer(self)
        self.http_server.route('/v1/status', self.api_status)
        self.http_server.add_action('start', self.api_start)
        self.http_server.add_action('stop', self.api_stop)

        self.tcpudp_server = net.tcpudpserver.TcpUdpServer(self)
        self.tcpudp_server.new_tcode_command.connect(self.tcode_command_router.route_command)

        self.serial_proxy = net.serialproxy.SerialProxy(self)
        self.serial_proxy.new_tcode_command.connect(self.tcode_command_router.route_command)

        self.buttplug_wsdm_client = net.buttplug_wsdm_client.ButtplugWsdmClient(self)
        self.buttplug_wsdm_client.new_tcode_command.connect(self.tcode_command_router.route_command)

        self.tab_volume.set_monitor_axis([
            self.alpha,
            self.beta,
            self.intensity_a,
            self.intensity_b,
            self.intensity_c,
            self.intensity_d,
        ])

        self.page_file.file_changing.connect(self.signal_stop)
        self.page_file.mode_selected.connect(self.set_mode)

        # trigger updates.... maybe not all needed?
        # self.tab_carrier.settings_changed()
        self.tab_pulse_settings.settings_changed()
        self.tab_threephase.settings_changed()
        self.tab_volume.refresh_master_volume()
        self.tab_vibrate.settings_changed()

        self.wizard = DeviceSelectionWizard(self)
        self.actionDevice_selection_wizard.triggered.connect(self.open_setup_wizard)

        self.dialog = qt_ui.funscript_conversion_dialog.FunscriptConversionDialog()
        self.actionFunscript_conversion.triggered.connect(self.open_funscript_conversion_dialog)

        self.simfile_conversion_dialog = qt_ui.simfile_conversion_dialog.SimfileConversionDialog()
        self.actionSimfile_conversion.triggered.connect(self.open_simfile_conversion_dialog)

        self.focstim_flash_dialog = qt_ui.focstim_flash_dialog.FocStimFlashDialog()
        self.actionFirmware_updater.triggered.connect(self.open_focstim_flash_dialog)

        self.funscript_decomposition_dialog = qt_ui.funscript_decomposition_dialog.FunscriptDecompositionDialog()
        self.actionFunscript_decomposition.triggered.connect(self.open_funscript_decomposition_dialog)

        self.settings_dialog = qt_ui.preferences_dialog.PreferencesDialog()
        self.actionPreferences.triggered.connect(self.open_preferences_dialog)

        self.about_dialog = qt_ui.about_dialog.AboutDialog(self)
        self.actionAbout.triggered.connect(self.open_about_dialog)

        # self.iconDevice = IconWithConnectionStatus(self.actionDevice.icon(), self.toolBar.widgetForAction(self.actionDevice))
        # self.actionDevice.setIcon(QIcon(self.iconDevice))

        self.connect_signals_slots_actionbar()

        self.refresh_device_type()

        # The same presets are shown next to the controls and on the file page
        move_presets_to_files(PresetStore())
        store = PresetStore.for_audio_file(self.page_file.path)
        self.preset_widget = PresetWidget(self, store)
        self.verticalLayout.insertWidget(self.verticalLayout.indexOf(self.groupBox_pattern) + 1, self.preset_widget)
        self.file_preset_widget = PresetWidget(self, store, show_file_name=True)
        self.page_file.add_presets(self.file_preset_widget)
        self.preset_widget.changed.connect(self.file_preset_widget.refresh)
        self.file_preset_widget.changed.connect(self.preset_widget.refresh)
        self.page_file.file_selected.connect(self.file_selected)
        self.page_file.file_opened.connect(self.file_opened)
        self.page_file.is_playing = self.is_playing_file
        self.page_file.capture_settings = self.capture_settings_for_file
        if self.page_file.path:
            self.select_pattern(PATTERN_NAME)

        config = DeviceConfiguration.from_settings()
        if config.device_type == DeviceType.NONE:
            self.timer = QTimer()
            self.timer.setSingleShot(True)
            self.timer.timeout.connect(self.open_setup_wizard)
            self.timer.start(0)

    def connect_signals_slots_actionbar(self):
        def uncheck():
            self.actionControl.setChecked(False)
            self.actionFile.setChecked(False)
            # self.actionDevice.setChecked(False)
            # self.actionLog.setChecked(False)

        def show_control():
            uncheck()
            self.actionControl.setChecked(True)
            self.stackedWidget.setCurrentIndex(self.stackedWidget.indexOf(self.page_control))

        def show_file():
            uncheck()
            self.actionFile.setChecked(True)
            self.stackedWidget.setCurrentIndex(self.stackedWidget.indexOf(self.page_file))

        # def show_device():
        #     uncheck()
        #     self.actionDevice.setChecked(True)
        #     self.stackedWidget.setCurrentIndex(self.stackedWidget.indexOf(self.page_device))

        # def show_log():
        #     uncheck()
        #     self.actionLog.setChecked(True)
        #     self.stackedWidget.setCurrentIndex(self.stackedWidget.indexOf(self.page_log))

        self.actionControl.triggered.connect(show_control)
        self.actionFile.triggered.connect(show_file)
        # self.actionDevice.triggered.connect(show_device)
        # self.actionLog.triggered.connect(show_log)
        self.actionStart.triggered.connect(self.signal_start_stop)

    def update_device_volume(self, value):
        self.last_device_volume = value
        self.device_volume_display.display(int(round(value * 100)))

    def create_algorithm_factory(self) -> AlgorithmFactory:
        return AlgorithmFactory(
            self,
            FunscriptKitModel.load_from_settings(),
            self.script_mapping,
            self.media_sync,
            self.media_sync,
            load_funscripts=False,
        )

    def funscript_mapping_changed(self):
        """
        Link the controls to the axes. Called whenever the settings change.
        """
        self.signal_stop(PlayState.STOPPED)

        algorithm_factory = self.create_algorithm_factory()

        # 3-phase visualization
        self.motion_3.set_scripts(
            algorithm_factory.get_axis_alpha(),
            algorithm_factory.get_axis_beta(),
        )

        # 4-phase visualization
        self.motion_4.set_scripts(
            algorithm_factory.get_axis_intensity_a(),
            algorithm_factory.get_axis_intensity_b(),
            algorithm_factory.get_axis_intensity_c(),
            algorithm_factory.get_axis_intensity_d(),
        )

        # volume tab
        self.tab_volume.set_monitor_axis([
            algorithm_factory.get_axis_alpha(),
            algorithm_factory.get_axis_beta(),
            self.intensity_a,
            self.intensity_b,
            self.intensity_c,
            self.intensity_d,
        ])
        self.tab_volume.axis_funscript_volume = algorithm_factory.get_axis_volume_api()

        # continuous tab
        self.tab_carrier.carrier_controller.link_axis(algorithm_factory.get_axis_continuous_carrier_frequency())

        # pulse tab
        self.tab_pulse_settings.carrier_controller.link_axis(algorithm_factory.get_axis_pulse_carrier_frequency())
        self.tab_pulse_settings.pulse_frequency_controller.link_axis(algorithm_factory.get_axis_pulse_frequency())
        self.tab_pulse_settings.pulse_width_controller.link_axis(algorithm_factory.get_axis_pulse_width())
        self.tab_pulse_settings.pulse_interval_random_controller.link_axis(algorithm_factory.get_axis_pulse_interval_random())
        self.tab_pulse_settings.pulse_rise_time_controller.link_axis(algorithm_factory.get_axis_pulse_rise_time())

        # vibration tab
        self.tab_vibrate.vib1_enabled_controller.link_axis(algorithm_factory.get_axis_vib1_enabled())
        self.tab_vibrate.vib1_freq_controller.link_axis(algorithm_factory.get_axis_vib1_frequency())
        self.tab_vibrate.vib1_strength_controller.link_axis(algorithm_factory.get_axis_vib1_strength())
        self.tab_vibrate.vib1_left_right_bias_controller.link_axis(algorithm_factory.get_axis_vib1_left_right_bias())
        self.tab_vibrate.vib1_high_low_bias_controller.link_axis(algorithm_factory.get_axis_vib1_high_low_bias())
        self.tab_vibrate.vib1_random_controller.link_axis(algorithm_factory.get_axis_vib1_random())
        self.tab_vibrate.vib2_enabled_controller.link_axis(algorithm_factory.get_axis_vib2_enabled())
        self.tab_vibrate.vib2_freq_controller.link_axis(algorithm_factory.get_axis_vib2_frequency())
        self.tab_vibrate.vib2_strength_controller.link_axis(algorithm_factory.get_axis_vib2_strength())
        self.tab_vibrate.vib2_left_right_bias_controller.link_axis(algorithm_factory.get_axis_vib2_left_right_bias())
        self.tab_vibrate.vib2_high_low_bias_controller.link_axis(algorithm_factory.get_axis_vib2_high_low_bias())
        self.tab_vibrate.vib2_random_controller.link_axis(algorithm_factory.get_axis_vib2_random())

        # neostim tab
        # TODO

    def refresh_device_type(self):
        def set_visible(widget, state):
            self.tabWidget.setTabVisible(self.tabWidget.indexOf(widget), state)
            self.tabWidget.setTabEnabled(self.tabWidget.indexOf(widget), state)

        all_tabs = {self.tab_threephase,
                    self.tab_fourphase,
                    self.tab_pulse_settings,
                    self.tab_carrier,
                    self.tab_volume,
                    self.tab_vibrate,
                    self.tab_details,
                    self.tab_a_b_testing,
                    self.tab_neostim}

        visible = {self.tab_threephase, self.tab_volume, self.tab_vibrate, self.tab_details}

        all_widgets = {self.device_volume_display, self.battery_bar, self.foc_device_stats}
        visible_widgets = set()

        config = DeviceConfiguration.from_settings()

        # determine tab visibility
        if config.device_type == DeviceType.AUDIO_THREE_PHASE:
            if config.waveform_type == WaveformType.CONTINUOUS:
                visible |= {self.tab_carrier}
            if config.waveform_type == WaveformType.PULSE_BASED:
                visible |= {self.tab_pulse_settings}
            if config.waveform_type == WaveformType.A_B_TESTING:
                visible |= {self.tab_a_b_testing}
        if config.device_type == DeviceType.FOCSTIM_THREE_PHASE:
            if config.waveform_type == WaveformType.A_B_TESTING:
                visible |= {self.tab_a_b_testing}
                visible -= {self.tab_vibrate}
            else:
                visible |= {self.tab_pulse_settings}
                visible -= {self.tab_vibrate}
            visible_widgets |= {self.device_volume_display, self.battery_bar, self.foc_device_stats}
        if config.device_type == DeviceType.FOCSTIM_FOUR_PHASE:
            visible |= {self.tab_pulse_settings, self.tab_fourphase}
            visible -= {self.tab_vibrate, self.tab_threephase, self.tab_details}
            visible_widgets |= {self.device_volume_display, self.battery_bar, self.foc_device_stats}
        if config.device_type == DeviceType.NEOSTIM_THREE_PHASE:
            visible |= {self.tab_neostim}
            visible -= {self.tab_vibrate, self.tab_details}

        for tab in all_tabs:
            set_visible(tab, tab in visible)

        for widget in all_widgets:
            widget.setVisible(widget in visible_widgets)
            widget.setEnabled(widget in visible_widgets)

        # set safety limits
        self.tab_carrier.set_safety_limits(config.min_frequency, config.max_frequency)
        self.tab_pulse_settings.set_safety_limits(config.min_frequency, config.max_frequency)
        self.tab_a_b_testing.set_safety_limits(config.min_frequency, config.max_frequency)

        # configure tcode router
        if config.waveform_type == WaveformType.CONTINUOUS:
            self.tcode_command_router.set_carrier_axis(self.tab_carrier.axis_carrier)
        if config.waveform_type == WaveformType.PULSE_BASED:
            self.tcode_command_router.set_carrier_axis(self.tab_pulse_settings.axis_carrier_frequency)

        # populate motion generator and patterns combobox
        if config.device_type in (DeviceType.AUDIO_THREE_PHASE, DeviceType.NEOSTIM_THREE_PHASE, DeviceType.FOCSTIM_THREE_PHASE):
            self.motion_3.set_enable(True)
            self.motion_4.set_enable(False)
            self.stackedWidget_visual.setCurrentIndex(
                self.stackedWidget_visual.indexOf(self.page_threephase)
            )

        if config.device_type == DeviceType.FOCSTIM_FOUR_PHASE:
            self.motion_3.set_enable(False)
            self.motion_4.set_enable(True)
            self.stackedWidget_visual.setCurrentIndex(
                self.stackedWidget_visual.indexOf(self.page_fourphase)
            )

        if config.device_type == DeviceType.AUDIO_THREE_PHASE:
            self.graphicsView_threephase.set_background(stereo=True)
            self.tab_threephase.phase_widget_calibration.set_background(stereo=True)
        else:
            self.graphicsView_threephase.set_background(foc=True)
            self.tab_threephase.phase_widget_calibration.set_background(foc=True)

        self.page_file.refresh_mode()
        self.refresh_signal()
        self.refresh_pattern_combobox()
        self.foc_device_stats.reset_utilization()

    def select_signal(self, version: SignalVersion):
        """Switch to another version of the signal"""
        if version == qt_ui.settings.selected_signal():
            return
        qt_ui.settings.signal_version.set(version.value)
        if self.output_device is None:
            self.refresh_signal()
        else:
            self.output_device.fade_out()
            self.signal_switch_timer.start()

    def finish_signal_switch(self):
        """Wait until the device has confirmed that there is no output. If it never does, it gets disconnected."""
        if self.output_device is None:
            self.refresh_signal()
        elif self.output_device.is_silent():
            self.refresh_signal()
            self.output_device.fade_in()

    def refresh_signal(self):
        self.signal_switch_timer.stop()
        available = active_mode() is not None
        selected = qt_ui.settings.selected_signal()
        version = selected if available else SignalVersion.PREVIOUS
        self.signal_switch_action.setVisible(available)
        self.signal_switch.show_selected(selected)
        self.page_file.set_version(version)
        self.tab_pulse_settings.set_version(
            version, f'Pulse settings for signal: {NAMES[version]}' if available else 'Pulse settings')
        for widget in (self.preset_widget, self.file_preset_widget):
            if widget is not None:
                widget.refresh()    # shows the pulse settings

    def select_pattern(self, name: str):
        index = self.comboBox_patternSelect.findText(name)
        if index != -1:
            self.comboBox_patternSelect.setCurrentIndex(index)

    def file_selected(self, path: str):
        """The user opened another file, or closed the file if the path is empty."""
        store = PresetStore.for_audio_file(path)
        self.preset_widget.set_store(store)
        self.file_preset_widget.set_store(store)
        if path:
            self.select_pattern(PATTERN_NAME)
        else:
            self.comboBox_patternSelect.setCurrentIndex(0)      # without a file, the output is constant

    def file_opened(self, path: str, envelope: StereoEnvelope):
        """The file is loaded. Use its presets, or create them."""
        self.signal_stop(PlayState.STOPPED)
        widget = self.file_preset_widget
        mode = active_mode()
        if mode is None:
            return
        try:
            if widget.store.presets:
                widget.load_preset(widget.store.last_used_preset())
                return
            preset = preset_in_converted_file(path)
            if preset:
                widget.store.add([preset])
                widget.load_preset(preset)
                return
            if mode == DeviceType.FOCSTIM_FOUR_PHASE and envelope.beat_range() and widget.confirm(
                    f'{os.path.basename(path)} makes waves between left and right, which only work in 3-phase mode. '
                    f'Switch to 3-phase?\n\n{WIRING[DeviceType.FOCSTIM_THREE_PHASE]}'):
                self.set_mode(DeviceType.FOCSTIM_THREE_PHASE)
            widget.set_up(envelope)
        except PresetError as e:
            widget.show_error(str(e))

    def capture_settings_for_file(self) -> dict | None:
        try:
            return asdict(capture(self, os.path.splitext(os.path.basename(self.page_file.path))[0]))
        except PresetError:
            return None     # the active device does not support it

    def set_mode(self, device_type: DeviceType):
        """Switch the FOC-Stim between three-phase and four-phase. The limits stay the same."""
        config = DeviceConfiguration.from_settings()
        if device_type == config.device_type:
            return
        self.signal_stop(PlayState.STOPPED)
        self.save_settings()
        config.device_type = device_type
        config.save()
        self.refresh_device_type()
        self.reload_settings()

    def pattern_selection_changed(self, index):
        pattern = self.comboBox_patternSelect.currentData()
        self.motion_3.set_pattern(pattern)
        self.graphicsView_threephase.set_stereo_file(self.motion_3.active_stereo_pairs() is not None)
        self.motion_4.set_pattern(pattern)

    def is_playing_file(self) -> bool:
        motion = self.motion_4 if active_mode() == DeviceType.FOCSTIM_FOUR_PHASE else self.motion_3
        return self.playstate == PlayState.PLAYING and motion.active_stereo_pairs() is not None

    def signal_start_stop(self):
        if self.playstate == PlayState.STOPPED:
            self.signal_start()
        else:
            self.signal_stop(PlayState.STOPPED)

    def signal_start(self):
        assert self.output_device is None

        # always play stereo files from the beginning
        self.page_file.stereo_pairs.restart(time.time())

        device = DeviceConfiguration.from_settings()
        algorithm_factory = self.create_algorithm_factory()
        algorithm = algorithm_factory.create_algorithm(device)

        if device.device_type in [
            DeviceType.AUDIO_THREE_PHASE,
        ]: # is audio device
            api_name = qt_ui.settings.audio_api.get() or sd.query_hostapis(sd.default.hostapi)['name']
            output_device_name = qt_ui.settings.audio_output_device.get() or sd.query_devices(sd.default.device[1])['name']
            latency = qt_ui.settings.audio_latency.get() or 'high'
            try:
                latency = float(latency)
            except ValueError:
                pass

            output_device = AudioStimDevice(None)
            mapping_parameters = output_device.auto_detect_channel_mapping_parameters(algorithm)
            output_device.start(api_name, output_device_name, latency, algorithm, mapping_parameters)
            if output_device.is_connected_and_running():
                self.output_device = output_device
                self._set_playstate(PlayState.PLAYING)
        elif device.device_type in (DeviceType.FOCSTIM_THREE_PHASE, DeviceType.FOCSTIM_FOUR_PHASE):
            output_device = FOCStimProtoDevice()
            use_teleplot = qt_ui.settings.focstim_use_teleplot.get()
            dump_notifications = qt_ui.settings.focstim_dump_notifications_to_file.get()
            comms_wifi = qt_ui.settings.focstim_communication_wifi.get()
            if not comms_wifi:
                serial_port_name = qt_ui.settings.focstim_serial_port.get()
                output_device.start_serial(serial_port_name, use_teleplot, dump_notifications, algorithm)
            else:
                ip = qt_ui.settings.focstim_ip.get()
                output_device.start_tcp(ip, 55533, use_teleplot, dump_notifications, algorithm)

            if output_device.is_connected_and_running():
                self.output_device = output_device
                self._set_playstate(PlayState.PLAYING)
                self.output_device.disconnected.connect(self.signal_stop)
                self.output_device.emergency.connect(self.lower_volume)
                self.output_device.failed.connect(self.show_device_error)

                output_device.new_as5311_sensor_data.connect(self.websocket_server.transmit_as5311_data)
                output_device.new_imu_sensor_data.connect(self.websocket_server.transmit_imu_data)
                output_device.new_pressure_sensor_data.connect(self.websocket_server.transmit_pressure_data)

                output_device.new_battery_data.connect(self.battery_bar.setValue)
                output_device.new_device_volume_data.connect(self.update_device_volume)
                output_device.new_utilization_data.connect(self.foc_device_stats.update_utilization)
                output_device.new_resistance_data.connect(self.foc_device_stats.update_resistance)
            else:
                self.show_device_error(output_device.error)


        elif device.device_type == DeviceType.NEOSTIM_THREE_PHASE:
            output_device = NeoStim()
            serial_port_name = qt_ui.settings.neostim_serial_port.get()
            output_device.start(serial_port_name, algorithm)
            if output_device.is_connected_and_running():
                self.output_device = output_device
                self._set_playstate(PlayState.PLAYING)
        else:
            raise RuntimeError("Unknown device type")

    def lower_volume(self):
        """After an emergency stop, the next start must not be as strong as before"""
        self.tab_volume.checkBox_ramp_enabled.setChecked(False)     # it also increases the volume while stopped
        self.doubleSpinBox_volume.setValue(min(self.doubleSpinBox_volume.value(), EMERGENCY_VOLUME))

    def show_device_error(self, message: str):
        """Doesn't wait until the message is closed, because the caller is still busy with the device"""
        box = QMessageBox(QMessageBox.Icon.Warning, 'FOC-Stim', message, QMessageBox.StandardButton.Ok, self)
        box.setAttribute(Qt.WidgetAttribute.WA_DeleteOnClose)
        box.open()

    def signal_stop(self, new_playstate: PlayState = PlayState.STOPPED):
        if self.output_device is not None:
            self.output_device.stop()
            self.output_device = None
        self._set_playstate(new_playstate)

    def refresh_play_button_icon(self):
        if self.playstate == PlayState.PLAYING:
            self.actionStart.setIcon(QtGui.QIcon(":/restim/stop-sign_poly.svg"))
            self.actionStart.setText("Stop")
        else:
            self.actionStart.setIcon(QtGui.QIcon(":/restim/play_poly.svg"))
            self.actionStart.setText("Start")

    def _set_playstate(self, new_playstate: PlayState):
        self.playstate = new_playstate
        self.tab_volume.set_play_state(self.playstate)
        self.refresh_play_button_icon()

        if self.playstate == PlayState.PLAYING and qt_ui.settings.prevent_system_sleep_when_active.get():
            self.sleep_inhibitor.start()
        else:
            self.sleep_inhibitor.stop()

    def open_setup_wizard(self):
        self.signal_stop(PlayState.STOPPED)
        self.wizard.exec()
        self.refresh_device_type()
        self.reload_settings()

    def open_funscript_conversion_dialog(self):
        self.signal_stop(PlayState.STOPPED)
        self.dialog.exec()

    def open_simfile_conversion_dialog(self):
        self.signal_stop(PlayState.STOPPED)
        self.simfile_conversion_dialog.exec()

    def open_focstim_flash_dialog(self):
        self.signal_stop(PlayState.STOPPED)
        self.focstim_flash_dialog.exec()

    def open_funscript_decomposition_dialog(self):
        self.signal_stop(PlayState.STOPPED)
        self.funscript_decomposition_dialog.exec()

    def open_preferences_dialog(self):
        self.signal_stop(PlayState.STOPPED)
        self.settings_dialog.exec()
        self.reload_settings()

    def open_about_dialog(self):
        self.signal_stop(PlayState.STOPPED)
        self.about_dialog.exec()

    def reload_settings(self):
        """
        Reload everything that is stored in settings and may be changed
        by the preferences dialog
        """
        self.tcode_command_router.reload_kit()
        self.tab_volume.refreshSettings()
        self.buttplug_wsdm_client.refreshSettings()
        self.funscript_mapping_changed()  # reload funscript axis
        self.tab_a_b_testing.refreshSettings()
        self.motion_3.refreshSettings()
        self.motion_4.refreshSettings()
        self.refresh_pattern_combobox()

    def refresh_pattern_combobox(self):
        config = DeviceConfiguration.from_settings()
        currently_selected_text = self.comboBox_patternSelect.currentText()

        if config.device_type in (DeviceType.AUDIO_THREE_PHASE, DeviceType.NEOSTIM_THREE_PHASE, DeviceType.FOCSTIM_THREE_PHASE):
            self.comboBox_patternSelect.clear()
            for pattern in self.motion_3.patterns:
                if pattern is self.motion_3.stereo_pairs_pattern and (
                        config.device_type != DeviceType.FOCSTIM_THREE_PHASE
                        or config.waveform_type == WaveformType.A_B_TESTING):
                    continue    # only implemented for FOC-Stim
                self.comboBox_patternSelect.addItem(pattern.name(), pattern)
        else:
            self.comboBox_patternSelect.clear()
            for pattern in self.motion_4.patterns:
                self.comboBox_patternSelect.addItem(pattern.name(), pattern)

        # try to select pattern with similar name as was previously selected
        index = self.comboBox_patternSelect.findText(currently_selected_text)
        if index == -1:
            index = 0
        self.comboBox_patternSelect.setCurrentIndex(index)


    def save_settings(self):
        """
        Save everything that is stored in settings but isn't immediately saved
        for performance reasons.
        """
        self.tab_threephase.save_settings()
        self.tab_fourphase.save_settings()
        self.tab_carrier.save_settings()
        self.tab_vibrate.save_settings()
        self.tab_pulse_settings.save_settings()
        self.tab_volume.save_settings()
        self.page_file.save_settings()

    def closeEvent(self, event):
        logger.warning('Shutting down')
        if self.output_device is not None:
            self.output_device.stop()
        self.sleep_inhibitor.stop()
        self.save_settings()
        event.accept()

    def api_status(self, request: QHttpServerRequest):
        params = {
            "playing": self.playstate == PlayState.PLAYING,
            "volume": {
                "ui": self.doubleSpinBox_volume.value() / 100,
            },
        }
        if self.last_device_volume is not None:
            params["volume"]["device"] = self.last_device_volume
        return json.dumps(params)

    def api_start(self, request: QHttpServerRequest):
        if self.output_device is None:
            self.signal_start()
        return "{}"

    def api_stop(self, request: QHttpServerRequest):
        self.signal_stop()
        return "{}"


def run():
    log_path = os.getcwd()
    logging.basicConfig(filename=os.path.join(log_path, 'restim.log'), filemode='w')
    logging.getLogger().addHandler(logging.StreamHandler())
    logger = logging.getLogger('restim')
    logger.setLevel(logging.DEBUG)
    logging.getLogger('matplotlib').setLevel(logging.WARN)

    def excepthook(exc_type, exc_value, exc_tb):
        exc_info = (exc_type, exc_value, exc_tb)
        logger.critical('Exception occurred', exc_info=exc_info)
        QApplication.quit()

    sys.excepthook = excepthook

    app = QApplication(sys.argv)
    wayland_app_id = os.environ.get("RESTIM_APP_ID","restim")
    app.setDesktopFileName(wayland_app_id)
    app.setApplicationName(wayland_app_id)
    win = Window()
    # the File page is tall. Leave some space for the title bar
    win.resize(win.width(), max(win.height(), min(1080, win.screen().availableGeometry().height() - 40)))
    win.show()
    sys.exit(app.exec())