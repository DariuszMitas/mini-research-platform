"""Inline SVG charts rendered on the server.

Bar charts: one series, horizontal bars (long model names stay readable), value at
the tip, 4 px rounded data end, square at the baseline. Line charts: one unit per
chart (never two y-scales), 2 px lines, hairline grid, legend for two or more
series; `static/charts.js` adds the crosshair tooltip from the embedded data.
Colours come from CSS variables (`--series-1` ...), so light and dark mode swap in
the stylesheet. Every chart sits next to a table with the same numbers.
"""

from __future__ import annotations

import json
import math
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from html import escape

from markupsafe import Markup

FONT_PX = 12
CHAR_PX = 7.4  # generous average glyph width of the UI sans at 12 px
BAR_PX = 18
BAR_GAP = 10


@dataclass(frozen=True)
class Bar:
    label: str
    value: float | None
    text: str  # value as shown at the tip
    href: str | None = None


def _nice_step(span: float, target_ticks: int = 5) -> float:
    if span <= 0:
        return 1.0
    raw = span / target_ticks
    power = 10.0 ** math.floor(math.log10(raw))
    for m in (1, 2, 2.5, 5, 10):
        if raw <= m * power:
            return m * power
    return 10 * power


def nice_max(value: float) -> float:
    step = _nice_step(value)
    return max(step, math.ceil(value / step) * step)


def _text(cls: str, x: float, y: float, text: str, anchor: str, extra: str = "") -> str:
    return (
        f'<text class="{cls}" x="{x:.1f}" y="{y:.1f}" text-anchor="{anchor}"{extra}>'
        f"{escape(text)}</text>"
    )


def _bar_path(x: float, y: float, w: float, h: float, r: float = 4) -> str:
    """Rectangle with the right (data) end rounded and the left (baseline) end square."""
    r = min(r, w / 2, h / 2)
    return (
        f"M{x:.1f},{y:.1f} H{x + w - r:.1f} Q{x + w:.1f},{y:.1f} {x + w:.1f},{y + r:.1f} "
        f"V{y + h - r:.1f} Q{x + w:.1f},{y + h:.1f} {x + w - r:.1f},{y + h:.1f} H{x:.1f} Z"
    )


def bar_chart(bars: Sequence[Bar], *, title: str, max_value: float | None = None) -> Markup:
    if not bars:
        return Markup("")
    width = 640
    label_w = min(260, max(len(b.label) for b in bars) * CHAR_PX + 12)
    value_w = max(len(b.text) for b in bars) * CHAR_PX + 18
    plot_x, plot_w = label_w, width - label_w - value_w
    height = len(bars) * (BAR_PX + BAR_GAP) + BAR_GAP
    top = max((b.value or 0) for b in bars)
    scale_max = max_value if max_value is not None else nice_max(top) if top > 0 else 1.0
    parts = [
        f'<svg class="chart bar-chart" viewBox="0 0 {width} {height}" role="img" '
        f'aria-label="{escape(title)}" preserveAspectRatio="xMinYMin meet">',
        f'<line class="axis" x1="{plot_x}" y1="0" x2="{plot_x}" y2="{height}"/>',
    ]
    for i, b in enumerate(bars):
        y = BAR_GAP / 2 + i * (BAR_PX + BAR_GAP)
        cy = y + BAR_PX / 2 + FONT_PX * 0.35
        label = escape(b.label)
        if len(b.label) * CHAR_PX + 12 > label_w:
            keep = int((label_w - 12) / CHAR_PX) - 1
            label = escape(b.label[:keep]) + "…"
        parts.append(
            f'<g class="bar" tabindex="0"><title>{escape(b.label)}: {escape(b.text)}</title>'
        )
        parts.append(
            f'<text class="label" x="{plot_x - 8}" y="{cy:.1f}" text-anchor="end">{label}</text>'
        )
        if b.value is not None and b.value > 0:
            w = max(2.0, plot_w * min(b.value, scale_max) / scale_max)
            shape = f'<path class="mark" d="{_bar_path(plot_x, y, w, BAR_PX)}"/>'
            if b.href:
                shape = f'<a href="{escape(b.href)}">{shape}</a>'
            parts.append(shape)
            end = plot_x + w
        else:
            end = plot_x
        parts.append(f'<text class="value" x="{end + 6:.1f}" y="{cy:.1f}">{escape(b.text)}</text>')
        parts.append("</g>")
    parts.append("</svg>")
    return Markup("".join(parts))


@dataclass(frozen=True)
class Series:
    name: str
    points: Sequence[tuple[float, float | None]]  # (x, y); y None = no value
    slot: int  # categorical colour slot, fixed per series identity


def _ticks(max_value: float) -> list[float]:
    step = _nice_step(max_value)
    return [i * step for i in range(round(max_value / step) + 1)]


def _downsample(
    points: Sequence[tuple[float, float | None]], limit: int = 400
) -> list[tuple[float, float | None]]:
    if len(points) <= limit:
        return list(points)
    stride = math.ceil(len(points) / limit)
    kept = list(points[::stride])
    if kept[-1] != points[-1]:
        kept.append(points[-1])
    return kept


def line_chart(
    series: Sequence[Series],
    *,
    title: str,
    x_label: str,
    y_label: str,
    y_max: float | None = None,
    y_format: Callable[[float], str] = lambda v: f"{v:g}",
    x_format: Callable[[float], str] = lambda v: f"{v:g}",
) -> Markup:
    drawn = [Series(s.name, _downsample(s.points), s.slot) for s in series]
    values = [y for s in drawn for _, y in s.points if y is not None]
    xs = [x for s in drawn for x, _ in s.points]
    if not values or not xs:
        return Markup('<p class="muted">No samples yet.</p>')
    width, height = 640, 240
    left, right, top, bottom = 56, 16, 12, 38
    plot_w, plot_h = width - left - right, height - top - bottom
    ymax = y_max if y_max is not None else nice_max(max(values) or 1.0)
    xmax = nice_max(max(xs) or 1.0)

    def px(x: float) -> float:
        return left + plot_w * x / xmax

    def py(y: float) -> float:
        return top + plot_h * (1 - min(y, ymax) / ymax)

    data = {
        "x": {"min": 0, "max": xmax, "left": left, "width": plot_w, "label": x_label},
        "series": [
            {"name": s.name, "slot": s.slot, "points": [[x, y] for x, y in s.points]} for s in drawn
        ],
        "unit": y_label,
    }
    parts = [
        f'<svg class="chart line-chart" viewBox="0 0 {width} {height}" role="img" '
        f'aria-label="{escape(title)}" data-chart="{escape(json.dumps(data))}" '
        f'preserveAspectRatio="xMinYMin meet">'
    ]
    base = top + plot_h
    for t in _ticks(ymax):
        gy = py(t)
        parts.append(
            f'<line class="grid" x1="{left}" y1="{gy:.1f}" x2="{left + plot_w}" y2="{gy:.1f}"/>'
        )
        parts.append(_text("tick", left - 6, gy + 4, y_format(t), "end"))
    for t in _ticks(xmax):
        parts.append(_text("tick", px(t), base + 16, x_format(t), "middle"))
    parts.append(f'<line class="axis" x1="{left}" y1="{base}" x2="{left + plot_w}" y2="{base}"/>')
    parts.append(_text("axis-title", left + plot_w / 2, height - 4, x_label, "middle"))
    mid = top + plot_h / 2
    parts.append(
        _text("axis-title", 12, mid, y_label, "middle", f' transform="rotate(-90 12 {mid:.1f})"')
    )
    for line in drawn:
        segments: list[list[str]] = [[]]
        for px_, py_ in line.points:
            if py_ is None:
                segments.append([])
                continue
            segments[-1].append(f"{px(px_):.1f},{py(py_):.1f}")
        for seg in segments:
            if len(seg) > 1:
                parts.append(f'<polyline class="line s{line.slot}" points="{" ".join(seg)}"/>')
        known = [(a, b) for a, b in line.points if b is not None]
        if known:
            lx, ly = known[-1]
            parts.append(
                f'<circle class="dot s{line.slot}" cx="{px(lx):.1f}" cy="{py(ly):.1f}" r="4"/>'
            )
    parts.append(
        f'<line class="crosshair" x1="0" y1="{top}" x2="0" y2="{base}" visibility="hidden"/>'
    )
    parts.append("</svg>")
    legend = ""
    if len(drawn) > 1:
        keys = "".join(
            f'<span class="key"><span class="swatch-line s{s.slot}"></span>{escape(s.name)}</span>'
            for s in drawn
        )
        legend = f'<div class="legend">{keys}</div>'
    tooltip = '<div class="tooltip" hidden></div>'
    return Markup(f'<figure class="chart-box">{legend}{"".join(parts)}{tooltip}</figure>')
