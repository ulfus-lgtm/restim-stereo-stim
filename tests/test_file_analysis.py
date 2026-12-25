"""The chart on the File page, and the numbers in it"""
import os
import time
import unittest
from unittest import mock

import numpy as np
from PySide6.QtCore import QEvent, QPoint, QPointF, Qt
from PySide6.QtGui import QMouseEvent
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QScrollArea

from test_file_presets import FileTestCase
from window_test_case import app

from qt_ui.file_page import LoadedFile
from qt_ui.mainwindow import PlayState
from qt_ui.widgets import file_chart
from stim_math.file_analysis import analyze
from stim_math.stereo_envelope import StereoEnvelope

RATE = 200


def timeline(seconds):
    return np.arange(int(seconds * RATE)) / RATE


def pulses(t, frequency, low=.1, high=.9, part=.4):
    return np.where(np.round(t * frequency, 6) % 1 < part, high, low)


class TestAnalysis(unittest.TestCase):
    def rhythms(self, levels):
        return [step.left.rhythm for step in analyze(levels, levels, RATE).steps]

    def test_steps(self):
        t = timeline(75)
        a = analyze(np.where(t < 30, .2, .8), .5 + .3 * np.sin(2 * np.pi * t), RATE)
        self.assertEqual([(s.start, s.end) for s in a.steps], [(0, 30), (30, 60), (60, 75)])
        self.assertEqual([round(s.left.average, 2) for s in a.steps], [.2, .8, .8])
        self.assertAlmostEqual(a.steps[0].right.average, .5, delta=.01)
        self.assertAlmostEqual(a.steps[0].right.low, .2, delta=.02)
        self.assertAlmostEqual(a.steps[0].right.high, .8, delta=.02)
        self.assertEqual([a.step_at(p).start for p in (-1, 0, 29.9, 30, 74, 999)], [0, 0, 0, 30, 60, 60])

    def test_short_end_belongs_to_the_step_before(self):
        x = np.full(61 * RATE, .5)
        self.assertEqual([s.end for s in analyze(x, x, RATE).steps], [30, 61])

    def test_very_short_files(self):
        for n in (1, 2, 10, 300):
            a = analyze(np.full(n, .5), np.zeros(n), RATE)
            self.assertEqual((len(a.steps), a.steps[0].left.rhythm, a.rises), (1, None, []))

    def test_rhythm(self):
        t = timeline(30)
        for frequency in (.1, .2, .5, 1, 2, 3.3, 4, 10, 20):
            for part in (.1, .4, .8):       # short pulses contain strong multiples of their frequency
                found = self.rhythms(pulses(t, frequency, part=part))[0]
                self.assertAlmostEqual(found / frequency, 1, delta=.03, msg=f'{frequency} {part}')

    def test_no_rhythm(self):
        t = timeline(30)
        rng = np.random.default_rng(1)
        for levels in (np.full(len(t), .7), np.zeros(len(t)), np.linspace(.1, .9, len(t)), rng.random(len(t)),
                       .7 + .01 * np.sin(2 * np.pi * t),                            # too small to feel
                       .5 + .4 * np.cos(np.pi * t / 30) + .01 * np.sin(2 * np.pi * t)):   # small ripples on a slow change
            self.assertEqual(self.rhythms(levels), [None])

    def test_every_second_pulse_is_weaker(self):
        t = timeline(30)
        self.assertAlmostEqual(self.rhythms(pulses(t, 2) * np.where(t % 1 < .5, 1, .4))[0], 1, delta=.02)

    def test_sudden_rises(self):
        t = timeline(200)
        levels = pulses(t, .3) * np.where((t > 60) & (t < 100) | (t > 150), 1, .4)
        rises = analyze(levels, np.zeros(len(t)), RATE).rises
        self.assertEqual(len(rises), 2)     # and not every pulse
        self.assertAlmostEqual(rises[0], 60, delta=1)
        self.assertAlmostEqual(rises[1], 150, delta=1)
        self.assertEqual(analyze(np.linspace(0, 1, 60000), np.zeros(60000), RATE).rises, [])       # gradually

    def test_strongest(self):
        x = np.full(90 * RATE, .5)
        self.assertIsNone(analyze(x, x, RATE).strongest())
        x[35 * RATE:50 * RATE] = 1
        self.assertEqual(analyze(x * 0, x, RATE).strongest().start, 30)

    def test_curve(self):
        t = timeline(600)
        curve = analyze(pulses(t, 5, .2, .8, .5), np.zeros(len(t)), RATE).curve_left
        self.assertEqual(len(curve.average), 1200)
        np.testing.assert_allclose(curve.average, .5, atol=.05)
        np.testing.assert_allclose(curve.low, .2)
        np.testing.assert_allclose(curve.high, .8)


class TestChart(FileTestCase):
    def setUp(self):
        super().setUp()
        self.window.stackedWidget.setCurrentWidget(self.page)
        self.window.resize(900, 700)
        self.window.show()
        self.addCleanup(self.window.hide)
        self.chart = self.page.chart
        self.plot = self.chart.plot

    def show_file(self, seconds=90):
        """A long file, without waiting until it is analyzed"""
        t = timeline(seconds)
        envelope = StereoEnvelope(pulses(t, 2, .1, .3, .5), np.where(t < 30, .2, .8), RATE, 500, 700)
        self.page.path = 'x.mp3'
        self.page.file_loaded('x.mp3', LoadedFile(envelope, envelope.analyze(), None))
        app.processEvents()

    def point_at(self, x):
        self.plot.mouseMoveEvent(QMouseEvent(QEvent.Type.MouseMove, QPointF(x, 50), QPointF(x, 50), Qt.MouseButton.NoButton,
                                             Qt.MouseButton.NoButton, Qt.KeyboardModifier.NoModifier))

    def test_appears_with_the_file(self):
        self.assertFalse(self.page.chart_group.isVisible())
        self.open(self.audio('a.wav'))
        self.assertTrue(self.page.chart_group.isVisible())
        self.assertAlmostEqual(self.plot.analysis.duration, 2, delta=.01)
        self.assertIn('equally strong', self.chart.label.text())
        self.page.open_file('')
        self.assertFalse(self.page.chart_group.isVisible())
        self.open(os.path.join(self.dir, 'missing.wav'))
        self.assertFalse(self.page.chart_group.isVisible())

    def test_file_plays_without_chart(self):
        with mock.patch.object(StereoEnvelope, 'analyze', side_effect=ZeroDivisionError), self.assertLogs('restim.file'):
            self.open(self.audio('a.wav'))
        self.assertFalse(self.page.chart_group.isVisible())
        self.assertFalse(self.page.stereo_pairs.muted)
        self.assertIsNotNone(self.page.stereo_pairs.envelope)

    def test_values_under_the_mouse(self):
        self.show_file()
        summary = self.chart.label.text()
        self.assertIn('Strongest around 0:30', summary)
        self.assertIn('Suddenly stronger (▼) at 0:30', summary)
        self.point_at(self.plot.width() / 2)
        self.assertEqual(self.chart.label.text().split('\n'), [
            '0:30 to 1:00', 'left: 20% on average, between 10% and 30%, 2.0 pulses per second',
            'right: 80%'])
        self.point_at(5)        # next to the plot
        self.assertEqual(self.chart.label.text(), summary)
        self.point_at(self.plot.width() / 2)
        self.plot.leaveEvent(None)
        self.assertEqual(self.chart.label.text(), summary)

    def test_position(self):
        self.show_file()
        self.window.comboBox_patternSelect.setCurrentText('audio file')
        pairs = self.page.stereo_pairs
        pairs.restart(time.time() - 90 - 45)        # repeats, and is halfway now
        self.page.refresh_levels()
        self.assertIsNone(self.plot.position_x)     # not playing

        self.window.playstate = PlayState.PLAYING
        self.addCleanup(setattr, self.window, 'playstate', PlayState.STOPPED)
        self.page.refresh_levels()
        self.assertAlmostEqual(self.plot.position_x, self.plot._x(45), delta=3)
        self.window.comboBox_patternSelect.setCurrentIndex(0)       # does not play the file
        self.page.refresh_levels()
        self.assertIsNone(self.plot.position_x)

    def test_position_does_not_draw_everything_again(self):
        self.show_file()
        self.plot.grab()
        with mock.patch.object(self.plot, '_draw') as draw:
            for seconds in range(90):
                self.plot.set_position(seconds)
                self.plot.grab()
            draw.assert_not_called()

    def test_draw_unusual_files(self):
        silent = np.zeros(40 * RATE)
        for left, right in ((silent, silent), (silent[:1], silent[:1]), (silent + 1, silent)):
            self.chart.set_analysis(analyze(left, right, RATE))
            for size in ((300, 200), (900, 500)):
                self.plot.resize(*size)
                self.assertFalse(self.plot.grab().isNull())
            self.point_at(self.plot.width() / 2)

    def test_wheel_scrolls_and_does_not_change_controls(self):
        self.show_file()
        area = self.page.findChild(QScrollArea)
        bar = area.verticalScrollBar()
        self.assertGreater(bar.maximum(), 0)
        for control in (self.page.balance, self.page.balance_slider, self.page.file_smoothing_slider,
                        self.page.alternate_frequency, self.panel.combobox, self.plot):
            bar.setValue(0)
            area.ensureWidgetVisible(control)
            app.processEvents()
            position = bar.value()
            before = control.value() if hasattr(control, 'value') else None
            up = position == bar.maximum()
            QTest.wheelEvent(self.window.windowHandle(), QPointF(control.mapTo(self.window, QPoint(5, 5))),
                             QPoint(0, 120 if up else -120))
            app.processEvents()
            self.assertNotEqual(bar.value(), position, control)
            if before is not None:
                self.assertEqual(control.value(), before)


class TestTexts(unittest.TestCase):
    def test_time(self):
        self.assertEqual([file_chart.format_time(t) for t in (0, 59.6, 61, 7312)], ['0:00', '1:00', '1:01', '121:52'])

    def test_slow_rhythm(self):
        t = timeline(30)
        self.assertIn('a pulse every 10 s', file_chart.describe_side(
            analyze(pulses(t, .1), np.zeros(len(t)), RATE).steps[0].left))


if __name__ == '__main__':
    unittest.main()
