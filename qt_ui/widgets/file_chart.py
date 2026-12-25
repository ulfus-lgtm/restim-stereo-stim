"""Chart of what happens in a stereostim file over time"""
import math

import numpy as np
from PySide6.QtCore import QEvent, QPointF, QRectF, Qt
from PySide6.QtGui import QColor, QFontMetricsF, QPainter, QPainterPath, QPen, QPixmap, QPolygonF
from PySide6.QtWidgets import QLabel, QSizePolicy, QVBoxLayout, QWidget

from stim_math.file_analysis import Curve, FileAnalysis, Side

# (light, dark). Easy to distinguish, also if you are color blind
LEFT = QColor('#257de0'), QColor('#338ced')
RIGHT = QColor('#f47230'), QColor('#e76624')
RISE = QColor('#dc3c3d'), QColor('#eb6263')

TIME_STEPS = (1, 2, 5, 10, 30, 60, 120, 300, 600, 900, 1800, 3600)     # seconds


def format_time(seconds: float) -> str:
    minutes, seconds = divmod(round(seconds), 60)
    return f'{minutes}:{seconds:02d}'


def describe_side(side: Side) -> str:
    parts = [f'{side.average:.0%}']
    if side.high - side.low >= 0.05:
        parts[0] += f' on average, between {side.low:.0%} and {side.high:.0%}'
    if side.frequency is not None:
        if side.frequency_high > side.frequency_low * 1.05:
            parts.append(f'{side.frequency_low:.0f} to {side.frequency_high:.0f} Hz')
        else:
            parts.append(f'{side.frequency:.0f} Hz')
    if side.rhythm is not None:
        parts.append(f'{side.rhythm:.1f} pulses per second' if side.rhythm > 0.95 else
                     f'a pulse every {1 / side.rhythm:.{0 if side.rhythm < 0.2 else 1}f} s')
    return ', '.join(parts)


def summarize(analysis: FileAnalysis) -> str:
    strongest = analysis.strongest()
    lines = [f'Strongest around {format_time(strongest.start)}.' if strongest else 'About equally strong all the time.']
    if analysis.rises:
        lines[0] += f' Suddenly stronger (▼) at {", ".join(map(format_time, analysis.rises))}.'
    lines.append('Point at the chart to see the values for every 30 seconds.')
    return '\n'.join(lines)


class FileChart(QWidget):
    def __init__(self, parent=None):
        super().__init__(parent)
        self.plot = _Plot()
        self.plot.setToolTip('Level: how strong each channel of the file is, compared to its loudest parts.\n'
                             'The line is the average, the shaded area shows how far it swings.\n'
                             'Swap, balance, alternating and smoothing are not included.\n\n'
                             'Base frequency: the strongest tone in the file. A stereostim box would play it,\n'
                             'but Restim uses the carrier frequency from the pulse settings.')
        self.label = QLabel()
        self.label.setTextFormat(Qt.TextFormat.PlainText)
        self.label.setWordWrap(True)
        self.label.setAlignment(Qt.AlignmentFlag.AlignTop)
        self.label.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred)
        self.label.setMinimumHeight(3 * self.label.fontMetrics().lineSpacing() + 2)     # keeps its size
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.addWidget(self.plot, stretch=1)
        layout.addWidget(self.label)
        self.plot.hover_changed = self.refresh_label

    def set_analysis(self, analysis: FileAnalysis | None):
        self.plot.set_analysis(analysis)
        self.refresh_label()

    def set_position(self, seconds: float | None):
        """Show what is played now. None if it is not playing."""
        self.plot.set_position(seconds)

    def refresh_label(self):
        analysis, hover = self.plot.analysis, self.plot.hover
        if analysis is None:
            self.label.setText('')
        elif hover is None:
            self.label.setText(summarize(analysis))
        else:
            step = analysis.step_at(hover)
            self.label.setText(f'{format_time(step.start)} to {format_time(step.end)}\n'
                               f'left: {describe_side(step.left)}\n'
                               f'right: {describe_side(step.right)}')


class _Plot(QWidget):
    """
    The curves are drawn once. The device gets its updates from the same thread, so drawing everything
    again for every movement of the playback position would disturb the signal.
    """
    MARGIN_LEFT = 42
    MARGIN_RIGHT = 12
    MARKER = 8          # height of the row with markers
    GAP = 6             # between a plot and the next title

    def __init__(self):
        super().__init__()
        self.analysis: FileAnalysis | None = None
        self.hover: float | None = None         # seconds
        self.hover_changed = lambda: None
        self.position_x: int | None = None      # pixels
        self.picture: QPixmap | None = None
        self.setMinimumHeight(300)
        self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)
        self.setMouseTracking(True)

    def set_analysis(self, analysis: FileAnalysis | None):
        self.analysis = analysis
        self.hover = None
        self.position_x = None
        self.picture = None
        self.update()

    def set_position(self, seconds: float | None):
        x = None if seconds is None or self.analysis is None else round(self._x(seconds))
        if x != self.position_x:
            self.position_x = x
            self.update()

    def _set_hover(self, seconds: float | None):
        if seconds != self.hover:
            self.hover = seconds
            self.update()
            self.hover_changed()

    def mouseMoveEvent(self, event):
        x = event.position().x()
        if self.analysis is None or not self.MARGIN_LEFT <= x <= self.width() - self.MARGIN_RIGHT:
            self._set_hover(None)
        else:
            self._set_hover(self.analysis.duration * (x - self.MARGIN_LEFT) / self._plot_width())

    def leaveEvent(self, event):
        self._set_hover(None)

    def changeEvent(self, event):
        if event.type() in (QEvent.Type.PaletteChange, QEvent.Type.FontChange, QEvent.Type.StyleChange):
            self.picture = None
            self.update()
        super().changeEvent(event)

    def resizeEvent(self, event):
        self.picture = None
        self.position_x = None      # it is set again soon

    def _plot_width(self) -> float:
        return max(1, self.width() - self.MARGIN_LEFT - self.MARGIN_RIGHT)

    def _x(self, seconds):
        return self.MARGIN_LEFT + seconds / self.analysis.duration * self._plot_width()

    def paintEvent(self, event):
        if self.analysis is None:
            return
        ratio = self.devicePixelRatioF()
        if self.picture is None or self.picture.devicePixelRatio() != ratio:
            self.picture = QPixmap(self.size() * ratio)
            self.picture.setDevicePixelRatio(ratio)
            self.picture.fill(Qt.GlobalColor.transparent)
            painter = QPainter(self.picture)
            painter.setRenderHint(QPainter.RenderHint.Antialiasing)
            painter.setFont(self.font())
            self._draw(painter)
            painter.end()

        painter = QPainter(self)
        areas = self._areas()
        if self.hover is not None:
            step = self.analysis.step_at(self.hover)
            left, right = self._x(step.start), self._x(step.end)
            for area in areas:
                painter.fillRect(QRectF(left, area.top(), max(2, right - left), area.height()), self._ink(.12))
        painter.drawPixmap(0, 0, self.picture)
        if self.position_x is not None:
            for area in areas:
                painter.fillRect(QRectF(self.position_x - 1, area.top(), 2, area.height()), self._ink(1))

    def _is_dark(self) -> bool:
        return self.palette().window().color().lightness() < 128

    def _ink(self, opacity: float) -> QColor:
        color = QColor(self.palette().windowText().color())
        color.setAlphaF(opacity)
        return color

    def _areas(self) -> list[QRectF]:
        """The left level, right level, frequency and rhythm"""
        line = QFontMetricsF(self.font()).height()
        weights = (1.3, 1.3, 1, 1)
        free = self.height() - 5 * line - self.MARKER - 3 * self.GAP - 4
        areas, y = [], self.MARKER
        for weight in weights:
            y += line
            height = max(10.0, free * weight / sum(weights))
            areas.append(QRectF(self.MARGIN_LEFT, y, self._plot_width(), height))
            y += height + self.GAP
        return areas

    def _draw(self, painter: QPainter):
        analysis = self.analysis
        dark = self._is_dark()
        left, right, rise = LEFT[dark], RIGHT[dark], RISE[dark]
        areas = self._areas()

        for area, curve, color, name in ((areas[0], analysis.curve_left, left, 'left channel'),
                                         (areas[1], analysis.curve_right, right, 'right channel')):
            top = self.MARKER if area is areas[0] else 0
            self._draw_title(painter, area, f'level, {name}', [(color, '')], top)
            self._draw_grid(painter, area, [(0, '0'), (.5, '50'), (1, '100%')])
            self._draw_curve(painter, area, curve, color)
        for time in analysis.rises:
            x, y = self._x(time), areas[0].top() - 1
            painter.setPen(Qt.PenStyle.NoPen)
            painter.setBrush(rise)
            painter.drawPolygon(QPolygonF([QPointF(x - 5, y - self.MARKER), QPointF(x + 5, y - self.MARKER), QPointF(x, y)]))

        legend = [(left, 'left'), (right, 'right')]
        area = areas[2]
        self._draw_title(painter, area, 'base frequency, Hz', legend)
        highest = [side.frequency_high for step in analysis.steps for side in (step.left, step.right)
                   if side.frequency is not None]
        if highest:
            top = max(highest) * 1.1
            self._draw_grid(painter, area, [(value / top, f'{value:g}') for value in _round_values(top)])
            self._draw_steps(painter, area, legend, lambda side: side.frequency, lambda value: value / top,
                             lambda side: (side.frequency_low, side.frequency_high))
        else:
            self._draw_grid(painter, area, [(0, '')])
            self._draw_text(painter, area, 'silent' if analysis.has_frequencies else
                            'not in this file, convert the audio file again to add it')

        area = areas[3]
        self._draw_title(painter, area, 'rhythm, pulses per second', legend)
        rhythms = [side.rhythm for step in analysis.steps for side in (step.left, step.right) if side.rhythm is not None]
        if rhythms:
            low, high = math.log(min(rhythms) / 1.5), math.log(max(rhythms) * 1.5)
            scale = lambda value: (math.log(value) - low) / (high - low)
            values = [v for v in (.1, .2, .5, 1, 2, 5, 10, 20, 50) if 0 <= scale(v) <= 1]
            if len(values) > 4:
                values = [v for v in values if v in (.1, 1, 10)]
            self._draw_grid(painter, area, [(scale(v), f'{v:g}') for v in values], base=True)
            self._draw_steps(painter, area, legend, lambda side: side.rhythm, scale)
        else:
            self._draw_grid(painter, area, [(0, '')])
            self._draw_text(painter, area, 'no regular rhythm')
        self._draw_times(painter, area)

    def _draw_title(self, painter, area, text, legend, extra=0):
        """The legend is a list of (color, name). Without a name, the color belongs to the title."""
        metrics = QFontMetricsF(self.font())
        baseline = area.top() - extra - metrics.descent() - 1
        size = 9
        x = area.left()
        names = [entry for entry in legend if entry[1]]
        painter.setPen(Qt.PenStyle.NoPen)
        if not names:
            painter.setBrush(legend[0][0])
            painter.drawRoundedRect(QRectF(x, baseline - size + 1, size, size), 2, 2)
            x += size + 5
        end = area.right()
        for color, name in reversed(names):
            end -= metrics.horizontalAdvance(name)
            painter.setPen(self._ink(.65))
            painter.drawText(QPointF(end, baseline), name)
            end -= size + 5
            painter.setPen(Qt.PenStyle.NoPen)
            painter.setBrush(color)
            painter.drawRoundedRect(QRectF(end, baseline - size + 1, size, size), 2, 2)
            end -= 12
        painter.setPen(self._ink(.9))
        painter.drawText(QPointF(x, baseline), text)

    def _draw_grid(self, painter, area, values, base=False):
        metrics = QFontMetricsF(self.font())
        if base:
            painter.fillRect(QRectF(area.left(), area.bottom(), area.width(), 1), self._ink(.15))
        for y, text in values:
            y = area.bottom() - y * area.height()
            painter.fillRect(QRectF(area.left(), round(y), area.width(), 1), self._ink(.15))
            painter.setPen(self._ink(.65))
            baseline = min(max(y + metrics.ascent() / 2 - 1, area.top() + metrics.ascent() / 2), area.bottom() + 3)
            painter.drawText(QPointF(area.left() - 6 - metrics.horizontalAdvance(text), baseline), text)

    def _draw_text(self, painter, area, text):
        painter.setPen(self._ink(.65))
        painter.drawText(area, Qt.AlignmentFlag.AlignCenter, text)

    def _draw_times(self, painter, area):
        metrics = QFontMetricsF(self.font())
        duration = self.analysis.duration
        width = metrics.horizontalAdvance(format_time(duration)) + 24
        step = next((s for s in TIME_STEPS if s / duration * area.width() >= width), TIME_STEPS[-1])
        painter.setPen(self._ink(.65))
        for time in np.arange(0, duration, step):
            text = format_time(time)
            x = self._x(time) - metrics.horizontalAdvance(text) / 2
            if x + metrics.horizontalAdvance(text) <= self.width():
                painter.drawText(QPointF(x, area.bottom() + metrics.ascent() + 4), text)

    def _draw_curve(self, painter, area, curve: Curve, color):
        n = len(curve.average)
        xs = area.left() + (np.arange(n) + .5) / n * area.width()

        def points(values):
            return [QPointF(x, y) for x, y in zip(xs, area.bottom() - values * area.height())]

        shade = QColor(color)
        shade.setAlphaF(.25)
        painter.setPen(Qt.PenStyle.NoPen)
        painter.setBrush(shade)
        painter.drawPolygon(QPolygonF(points(curve.high) + points(curve.low)[::-1]))
        painter.setPen(QPen(color, 2, j=Qt.PenJoinStyle.RoundJoin))
        painter.drawPolyline(QPolygonF(points(curve.average)))

    def _draw_steps(self, painter, area, sides, value_of, scale, range_of=None):
        for i, (color, _) in enumerate(sides):
            values = [(self._x(step.start), self._x(step.end), (step.left, step.right)[i]) for step in self.analysis.steps]
            values = [(a, b, side) for a, b, side in values if value_of(side) is not None]
            y = lambda value: area.bottom() - scale(value) * area.height()
            if range_of:
                shade = QColor(color)
                shade.setAlphaF(.18)
                for a, b, side in values:
                    low, high = range_of(side)
                    painter.fillRect(QRectF(a, y(high), b - a, y(low) - y(high)), shade)

            path = QPainterPath()
            previous = None
            for a, b, side in values:
                if previous is not None and abs(previous - a) < .01:
                    path.lineTo(a, y(value_of(side)))
                else:
                    path.moveTo(a, y(value_of(side)))
                path.lineTo(b, y(value_of(side)))
                previous = b
            line = QColor(color)
            if i == 0:
                line.setAlphaF(.55)     # wide, so it can be seen behind the other
            painter.setBrush(Qt.BrushStyle.NoBrush)
            painter.setPen(QPen(line, 5 if i == 0 else 1.8, c=Qt.PenCapStyle.FlatCap, j=Qt.PenJoinStyle.MiterJoin))
            painter.drawPath(path)


def _round_values(maximum: float) -> list[float]:
    """0 and up to three round numbers below the maximum"""
    magnitude = 10 ** math.floor(math.log10(maximum))
    step = next(s * magnitude for s in (.2, .25, .5, 1, 2, 5) if maximum / (s * magnitude) < 4)
    return [i * step for i in range(int(maximum / step) + 1)]
