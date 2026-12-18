"""Where captions go: the configured safe box and orange line, and the automatic edge check.

The guide is a 1080x1920 picture with a red box (the safe area) and an orange line. A caption sits just above the
orange line, centred, on one fixed baseline (so captions don't jump up and down when a word has a g or a y), and its
real pixels, outline and shadow included, must stay inside:

    left   >= box left  + side margin        right <= box right - side margin
    bottom <= orange line - line gap         top   >= box top

All sizes are written for a 1080-wide frame and scale with the video (a 720x1280 video uses 2/3 of each).
"""
from __future__ import annotations

import math
from dataclasses import dataclass, asdict
from pathlib import Path

import numpy as np
from PIL import Image

from .render import Rendered, Style, render

DESCENDERS = {"upper": "QJÇ$@", "lower": "gjpqy$@", "as_is": "gjpqyQJ$@"}   # the lowest marks each case can show
ASCENDERS = "ÁÅÉbdfhklt"                                                  # the highest (accents included)


@dataclass
class Frame:
    """The caption area of one video size, in pixels."""
    width: int
    height: int
    scale: float
    x_min: float            # a caption's left-most pixel may not be left of this
    x_max: float            # ... nor its right-most pixel right of this
    y_min: float
    y_max: float            # lowest allowed pixel (just above the orange line)
    center_x: float
    baseline: float
    band_top: int           # the strip of the frame that captions can cover (the burn overlays only this strip)
    band_height: int
    box_px: tuple[float, float, float, float, float]   # left, right, top, bottom, line (for drawing the guide)

    @property
    def max_ink_width(self) -> float:
        return self.x_max - self.x_min

    def to_dict(self) -> dict:
        d = asdict(self)
        return {k: (round(v, 2) if isinstance(v, float) else v) for k, v in d.items()}


@dataclass
class Placement:
    x: int                  # where the caption picture's top-left corner goes in the frame
    y: int
    ink: tuple[int, int, int, int]       # the visible pixels in frame coordinates (x0, y0, x1, y1)
    problems: list[str]


def frame_for(width: int, height: int, settings: dict, style: Style) -> Frame:
    """`style` must already be scaled for this video (render.style_from(settings, scale))."""
    scale = min(width, height) / 1080.0
    b = settings["box"]
    left, right = b["left"] * width, b["right"] * width
    top, bottom, line = b["top"] * height, b["bottom"] * height, b["line"] * height
    x_min = left + float(settings.get("side_margin", 40)) * scale
    x_max = right - float(settings.get("side_margin", 40)) * scale
    y_max = line - float(settings.get("line_gap", 14)) * scale
    down = render(DESCENDERS.get(settings.get("case", "as_is"), DESCENDERS["as_is"]), style)
    up = render(ASCENDERS, style)
    below = down.ink[3] - down.baseline           # how far the lowest pixel can sit under the baseline
    above = up.baseline - up.ink[1]               # how far the highest pixel can sit over it
    baseline = math.floor(y_max - below)
    band_top = max(0, int(math.floor(baseline - above - 4 * scale)))
    band_bottom = min(height, int(math.ceil(y_max + 4 * scale)))
    if band_bottom - band_top < 8:
        band_top, band_bottom = max(0, band_bottom - 8), band_bottom
    return Frame(width=width, height=height, scale=scale, x_min=x_min, x_max=x_max, y_min=top, y_max=y_max,
                 center_x=(left + right) / 2, baseline=baseline, band_top=band_top,
                 band_height=band_bottom - band_top, box_px=(left, right, top, bottom, line))


def place(r: Rendered, frame: Frame) -> Placement:
    """Centre the caption's visible pixels in the box, on the shared baseline, and check every edge."""
    cx = (r.ink[0] + r.ink[2]) / 2
    x = int(round(frame.center_x - cx))
    y = int(round(frame.baseline - r.baseline))
    ink = (r.ink[0] + x, r.ink[1] + y, r.ink[2] + x, r.ink[3] + y)
    return Placement(x=x, y=y, ink=ink, problems=check(ink, frame))


def check(ink: tuple[int, int, int, int], frame: Frame) -> list[str]:
    out = []
    x0, y0, x1, y1 = ink
    if x0 < frame.x_min:
        out.append(f"touches the left edge ({frame.x_min - x0:.0f} px too far)")
    if x1 > frame.x_max:
        out.append(f"touches the right edge ({x1 - frame.x_max:.0f} px too far)")
    if y1 > frame.y_max + 0.5:
        out.append(f"reaches the orange line ({y1 - frame.y_max:.0f} px too low)")
    if y0 < frame.y_min:
        out.append(f"goes above the safe box ({frame.y_min - y0:.0f} px)")
    if y0 < frame.band_top or y1 > frame.band_top + frame.band_height:
        out.append("does not fit the caption strip")
    return out


# ----------------------------------------------------------------------------- reading a guide picture
def detect_guide(path: str | Path) -> dict:
    """Read a guide picture: the red box's inner edges and the top of the orange line, as fractions of the picture.

    Works with a transparent overlay or a flat picture. Returns {"box": {...}, "size": [w, h], "found": {...}}."""
    im = Image.open(path).convert("RGBA")
    a = np.asarray(im).astype(np.int16)
    r, g, bl, al = a[..., 0], a[..., 1], a[..., 2], a[..., 3]
    opaque = al > 128
    red = opaque & (r > 170) & (g < 90) & (bl < 90)
    orange = opaque & (r > 170) & (g >= 90) & (g < 200) & (bl < 100)
    h, w = red.shape
    if red.sum() < (w + h):
        raise ValueError("no red box found in the guide picture (expected a red rectangle)")
    ys, xs = np.nonzero(red)
    top_o, bot_o, left_o, right_o = ys.min(), ys.max(), xs.min(), xs.max()
    mid_y = int((top_o + bot_o) / 2)
    mid_x = int((left_o + right_o) / 2)
    row, col = red[mid_y], red[:, mid_x]

    def inner(line: np.ndarray, start: int, step: int) -> int:
        i = start
        while 0 <= i < len(line) and line[i]:
            i += step
        return i

    left = inner(row, left_o, 1)                    # first non-red pixel inside the left border
    right = inner(row, right_o, -1) + 1             # one past the last non-red pixel before the right border
    top = inner(col, top_o, 1)
    bottom = inner(col, bot_o, -1) + 1
    found = {"box_px": [int(left), int(top), int(right), int(bottom)], "border_px": int(left - left_o)}
    if orange.sum() > 0.3 * (right - left):
        oys = np.nonzero(orange.sum(axis=1) > 0.3 * (right - left))[0]
        line = int(oys.min())
        found["line_px"] = [line, int(oys.max()) + 1]
    else:
        line = bottom
        found["line_px"] = None
    box = {"left": float(left / w), "right": float(right / w), "top": float(top / h), "bottom": float(bottom / h),
           "line": float(line / h)}
    return {"box": box, "size": [w, h], "found": found}


def draw_guide(img: Image.Image, frame: Frame, alpha: int = 160) -> Image.Image:
    """The safe box, the orange line and the side margins drawn over a frame (for previews and contact sheets)."""
    from PIL import ImageDraw
    out = img.convert("RGBA")
    layer = Image.new("RGBA", out.size, (0, 0, 0, 0))
    d = ImageDraw.Draw(layer)
    sx, sy = out.width / frame.width, out.height / frame.height
    left, right, top, bottom, line = frame.box_px
    lw = max(1, int(round(3 * sx)))
    d.rectangle([left * sx, top * sy, right * sx - 1, bottom * sy - 1], outline=(255, 0, 0, alpha), width=lw)
    d.line([left * sx, line * sy, right * sx, line * sy], fill=(238, 118, 0, alpha), width=lw)
    for x in (frame.x_min, frame.x_max):
        d.line([x * sx, frame.band_top * sy, x * sx, (frame.band_top + frame.band_height) * sy],
               fill=(255, 255, 0, alpha // 2), width=1)
    return Image.alpha_composite(out, layer)
