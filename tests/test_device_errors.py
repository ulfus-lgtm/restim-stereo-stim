"""What happens when the FOC-Stim stops by itself or disappears. Uses a simulated device."""
import os
import sys
import time
import unittest
from unittest import mock

from window_test_case import WindowTestCase, app

from PySide6.QtNetwork import QHostAddress, QTcpServer
from PySide6.QtWidgets import QMessageBox

from device.focstim.focstim_rpc_pb2 import RpcMessage
from device.focstim.hdlc import HDLC
from device.focstim.proto_device import FOCStimProtoDevice, describe_emergency
from qt_ui import settings
from qt_ui.device_wizard.enums import DeviceType
from qt_ui.mainwindow import PlayState

# from a real device
EMERGENCY = ['Current limit exceeded',
             'currents were: -0.000048 0.001405 -0.000402 -0.288098',
             'mainloop timings:',
             '     start|      play|      next|     skips|',
             ' 545627644       8151      10555          0']


class SimulatedDevice:
    def __init__(self):
        self.hdlc = HDLC()
        self.requests = []
        self.answers = True
        self.socket = None
        self.server = QTcpServer()
        self.server.newConnection.connect(self.connected)
        assert self.server.listen(QHostAddress.SpecialAddress.LocalHost, 55533), self.server.errorString()

    def connected(self):
        self.socket = self.server.nextPendingConnection()
        self.socket.readyRead.connect(self.read)

    def read(self):
        for frame in self.hdlc.parse(self.socket.readAll().data()):
            request = RpcMessage.FromString(frame).request
            kind = request.WhichOneof('params')
            self.requests.append(kind)
            if not self.answers:
                continue
            message = RpcMessage()
            message.response.id = request.id
            if kind == 'request_firmware_version':
                version = message.response.response_firmware_version.stm32_firmware_version_2
                version.major, version.branch = 2, 'main'
            elif kind == 'request_capabilities_get':
                message.response.response_capabilities_get.fourphase = True
            else:
                getattr(message.response, kind.replace('request_', 'response_')).SetInParent()
            self.send(message)

    def send(self, message):
        self.socket.write(self.hdlc.encode(message.SerializeToString()))

    def debug(self, *texts):
        for text in texts:
            message = RpcMessage()
            message.notification.notification_debug_string.message = text
            self.send(message)

    def close(self):
        if self.socket:
            self.socket.abort()
        self.server.close()


def wait(done, seconds=6.):
    deadline = time.time() + seconds
    while not done():
        if time.time() > deadline:
            raise AssertionError('timeout')
        app.processEvents()
        time.sleep(.002)


def pause(seconds):
    end = time.time() + seconds
    wait(lambda: time.time() > end, seconds + 1)


class TestDeviceErrors(WindowTestCase):
    def setUp(self):
        super().setUp()
        self.use_device(DeviceType.FOCSTIM_FOUR_PHASE)
        for setting, value in ((settings.focstim_communication_wifi, True), (settings.focstim_ip, '127.0.0.1')):
            self.addCleanup(setting.set, setting.get())
            setting.set(value)
        self.device = SimulatedDevice()
        self.addCleanup(self.device.close)
        self.addCleanup(self.window.signal_stop)
        self.messages = []
        self.window.show_device_error = self.messages.append

    def start(self):
        self.window.signal_start()
        wait(lambda: 'request_signal_start' in self.device.requests)
        pause(.1)
        self.assertEqual(self.window.playstate, PlayState.PLAYING)

    def assert_stopped(self):
        self.assertEqual(self.window.playstate, PlayState.STOPPED)
        self.assertIsNone(self.window.output_device)

    def test_emergency_stop(self):
        self.start()
        self.device.answers = False
        self.device.debug(*EMERGENCY[:2])
        pause(.1)
        self.device.requests.clear()
        self.device.debug(*EMERGENCY[2:])       # everything is written to the log
        with self.assertLogs('restim.focstim', 'WARNING') as logs:
            wait(lambda: self.messages, 2)      # and not after the usual timeout of 4 seconds
        self.assertIn(EMERGENCY[-1], '\n'.join(logs.output))
        self.assertEqual(len(self.messages), 1)
        self.assertIn('current of electrode D was', self.messages[0])
        self.assert_stopped()
        self.assertNotIn('request_axis_move_to', self.device.requests)

        self.device.answers = True      # it works again after switching the device off and on
        self.device.requests.clear()
        self.start()
        self.assertEqual(len(self.messages), 1)

    def emergency(self):
        with self.assertLogs('restim.focstim', 'WARNING'):
            self.device.debug(*EMERGENCY)
            wait(lambda: self.messages, 2)

    def test_volume_after_emergency_stop(self):
        volume = self.window.doubleSpinBox_volume
        for before, after in ((62.5, 30), (30, 30), (12, 12)):
            volume.setValue(before)
            self.messages.clear()
            self.device.requests.clear()
            self.start()
            self.emergency()
            self.assertEqual(volume.value(), after)
            self.assertAlmostEqual(self.window.tab_volume.axis_master_volume.last_value(), after / 100)
            self.assertIn('volume is now 30% or less', self.messages[0])

    def test_volume_does_not_increase_by_itself(self):
        volume, tab = self.window.doubleSpinBox_volume, self.window.tab_volume
        volume.setValue(50)
        tab.doubleSpinBox_ramp_target.setValue(90)
        tab.doubleSpinBox_ramp_rate.setValue(tab.doubleSpinBox_ramp_rate.maximum())
        tab.checkBox_ramp_enabled.setChecked(True)
        self.start()
        self.assertGreater(volume.value(), 50)
        self.emergency()
        for _ in range(100):
            tab.timeout_ramp(1)
        self.assertEqual(volume.value(), 30)

    def test_volume_after_other_problems(self):
        """Pulling out the cable is not dangerous"""
        self.window.doubleSpinBox_volume.setValue(62)
        self.start()
        with self.assertLogs('restim.focstim', 'ERROR'):
            self.device.socket.abort()
            wait(lambda: self.messages)
        self.assertEqual(self.window.doubleSpinBox_volume.value(), 62)

    def test_user_stops_during_the_explanation(self):
        self.window.doubleSpinBox_volume.setValue(62)
        self.start()
        with self.assertLogs('restim.focstim', 'WARNING'):
            self.device.debug(EMERGENCY[0])
            wait(lambda: self.window.output_device.debug_messages)
            self.assertEqual(self.window.doubleSpinBox_volume.value(), 30)
            self.window.signal_stop()
        self.assertEqual(len(self.messages), 1)
        self.assertIn('switched off its output for safety', self.messages[0])
        pause(.7)
        self.assertEqual(len(self.messages), 1)
        self.assert_stopped()

    def test_other_messages_of_the_device(self):
        self.start()
        self.device.debug('PASS: sense A', 'something')
        pause(.7)
        self.assertEqual(self.window.playstate, PlayState.PLAYING)
        self.assertEqual(self.messages, [])

    def test_connection_lost(self):
        self.start()
        with self.assertLogs('restim.focstim', 'ERROR') as logs:
            self.device.socket.abort()
            wait(lambda: self.messages)
        self.assertEqual(len(logs.output), 1)
        self.assertEqual(len(self.messages), 1)
        self.assertIn('was lost', self.messages[0])
        self.assert_stopped()

    def test_lost_after_emergency_stop(self):
        """The reason for the emergency stop is more important"""
        self.start()
        with self.assertLogs('restim.focstim', 'WARNING'):
            self.device.debug(*EMERGENCY)
            pause(.1)
            self.device.socket.abort()
            wait(lambda: self.messages)
        pause(.7)
        self.assertEqual(len(self.messages), 1)
        self.assertIn('electrode D', self.messages[0])

    def test_no_answer(self):
        self.device.answers = False
        self.window.signal_start()
        with self.assertLogs('restim.focstim', 'ERROR'):
            wait(lambda: self.messages)
        self.assertIn('does not answer', self.messages[0])
        self.assert_stopped()

    def test_stopped_by_the_user(self):
        self.start()
        self.window.signal_stop()
        pause(.7)
        self.assertEqual(self.messages, [])
        self.assertIn('request_signal_stop', self.device.requests)
        self.assert_stopped()

    def test_wrong_port(self):
        settings.focstim_communication_wifi.set(False)
        self.addCleanup(settings.focstim_serial_port.set, settings.focstim_serial_port.get())
        settings.focstim_serial_port.set('does-not-exist')
        with self.assertLogs('restim.focstim', 'ERROR'):
            self.window.signal_start()
        self.assertEqual(len(self.messages), 1)
        self.assertIn('Cannot connect', self.messages[0])
        self.assert_stopped()

    @unittest.skipIf(sys.platform == 'win32', 'needs a pseudo terminal')
    def test_usb_disappears(self):
        """Closing the connection causes an error, and an error closes the connection. That was an endless loop."""
        import tty
        device, port = os.openpty()
        tty.setraw(port)
        settings.focstim_communication_wifi.set(False)
        self.addCleanup(settings.focstim_serial_port.set, settings.focstim_serial_port.get())
        settings.focstim_serial_port.set(os.ttyname(port))
        self.window.signal_start()
        self.assertEqual(self.window.playstate, PlayState.PLAYING)
        pause(.3)
        with self.assertLogs('restim.focstim', 'ERROR') as logs:
            os.close(port)
            os.close(device)
            wait(lambda: self.messages)
        self.assertEqual(len(logs.output), 1)
        self.assertIn('was lost', self.messages[0])
        self.assert_stopped()


class TestMessages(WindowTestCase):
    def test_describe_emergency(self):
        self.assertIsNone(describe_emergency([]))
        self.assertIsNone(describe_emergency(['Producer too slow 1 2']))
        self.assertIn('electrode D was', describe_emergency(EMERGENCY))
        self.assertIn('electrode B was', describe_emergency([EMERGENCY[0], 'currents were: 0.1 -0.3 0.2']))
        self.assertIn('electrode was', describe_emergency(EMERGENCY[:1]))       # not known

    def test_message_does_not_block(self):
        started = time.time()
        self.window.show_device_error('text')
        self.assertLess(time.time() - started, 1)
        box = self.window.findChild(QMessageBox)
        self.assertEqual(box.text(), 'text')
        box.accept()
        app.processEvents()

    def test_only_the_first_problem_is_shown(self):
        device = FOCStimProtoDevice()
        device.transport = mock.Mock(isOpen=lambda: False)
        messages = []
        device.failed.connect(messages.append)
        device.fail('first')
        device.fail('second')
        self.assertEqual(messages, ['first'])


if __name__ == '__main__':
    unittest.main()
