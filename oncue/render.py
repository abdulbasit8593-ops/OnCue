"""Drawing one caption: white letters, a black outline and a soft shadow, then measuring exactly which pixels it covers.

The picture made here is the picture burned into the video (and shown in the app), so the edge check is done on the
real pixels, outline and shadow included: nothing is estimated at the end.

Letter positions come from HarfBuzz (the text shaper browsers use), so spacing and kerning are the same on every
computer; Pillow/FreeType draws each letter at that position. Without uharfbuzz installed, Pillow lays the text out
on its own (still measured exactly, only the spacing differs slightly).
"""
from __future__ import annotations

import hashlib
import json
import math
import os
import unicodedata
from dataclasses import dataclass, replace
from functools import lru_cache
from pathlib import Path

from PIL import Image, ImageDraw, ImageFilter, ImageFont

from . import config

ALPHA_INK = 8          # a pixel belongs to the caption from this opacity (of 255) up; fainter shadow edge is invisible
BUNDLED = {
    "Figtree SemiBold": "Figtree-SemiBold.ttf",
    "Figtree Bold": "Figtree-Bold.ttf",
    "Figtree ExtraBold": "Figtree-ExtraBold.ttf",
    "Figtree Black": "Figtree-Black.ttf",
}

try:                                                     # optional: exact, platform-independent letter spacing
    import uharfbuzz as hb
except Exception:                                        # noqa: BLE001
    hb = None


class FontError(ValueError):
    pass


# ----------------------------------------------------------------------------- fonts
def _font_dirs() -> list[Path]:
    dirs: list[Path] = []
    if os.name == "nt":
        dirs.append(Path(os.environ.get("WINDIR", r"C:\Windows")) / "Fonts")
        dirs.append(Path(os.environ.get("LOCALAPPDATA", "")) / "Microsoft" / "Windows" / "Fonts")
    else:
        dirs += [Path("/usr/share/fonts"), Path("/usr/local/share/fonts"), Path.home() / ".fonts",
                 Path.home() / ".local" / "share" / "fonts", Path("/Library/Fonts"), Path.home() / "Library" / "Fonts"]
    return [d for d in dirs if d.is_dir()]


def system_fonts(refresh: bool = False) -> dict[str, str]:
    """Installed fonts by name ("Proxima Nova Bold" -> path), read once and remembered."""
    cache = config.DATA_DIR / "fonts.json"
    dirs = _font_dirs()
    key = "|".join(f"{d}:{int(d.stat().st_mtime)}" for d in dirs)
    if not refresh:
        try:
            data = json.loads(cache.read_text(encoding="utf-8"))
            if data.get("key") == key:
                return data["fonts"]
        except (OSError, ValueError, KeyError):
            pass
    found: dict[str, str] = {}
    for d in dirs:
        for p in d.rglob("*"):
            if p.suffix.lower() not in (".ttf", ".otf") or not p.is_file():
                continue
            try:
                fam, sty = ImageFont.truetype(str(p), 12).getname()
            except Exception:                            # noqa: BLE001 - unreadable font files are skipped
                continue
            name = fam if sty in ("Regular", "", None) else f"{fam} {sty}"
            found.setdefault(name, str(p))
    try:
        config.atomic_write(cache, json.dumps({"key": key, "fonts": found}))
    except OSError:
        pass
    return found


def font_choices() -> list[str]:
    return list(BUNDLED) + sorted(n for n in system_fonts() if n not in BUNDLED)


def font_path(name: str) -> str:
    """A bundled font name, an installed font's name, or a path to a .ttf/.otf file -> the file."""
    name = (name or "").strip().strip('"')
    if not name or name == "auto":
        name = "Figtree Bold"
    if name in BUNDLED:
        return str(config.FONTS_DIR / BUNDLED[name])
    p = Path(name).expanduser()
    if p.suffix.lower() in (".ttf", ".otf", ".ttc") and p.is_file():
        return str(p)
    fonts = system_fonts()
    if name in fonts:
        return fonts[name]
    low = name.lower()
    for n, path in fonts.items():
        if n.lower() == low or n.lower().replace(" ", "") == low.replace(" ", ""):
            return path
    raise FontError(f'font "{name}" was not found: use one of {", ".join(BUNDLED)}, an installed font\'s name, '
                    f"or the path to a .ttf/.otf file")


# ----------------------------------------------------------------------------- style
def _rgb(hexstr: str) -> tuple[int, int, int]:
    h = hexstr.lstrip("#")
    if len(h) == 3:
        h = "".join(c * 2 for c in h)
    return int(h[0:2], 16), int(h[2:4], 16), int(h[4:6], 16)


@dataclass(frozen=True)
class Style:
    font: str                      # file path
    size: int                      # font size in pixels (the em)
    fill: tuple[int, int, int]
    stroke: int
    stroke_fill: tuple[int, int, int]
    shadow: float                  # shadow opacity 0..1
    shadow_dx: int
    shadow_dy: int
    shadow_blur: float
    shadow_fill: tuple[int, int, int]

    def scaled(self, k: float) -> "Style":
        if abs(k - 1.0) < 1e-6:
            return self
        return replace(self, size=max(6, int(round(self.size * k))), stroke=int(round(self.stroke * k)),
                       shadow_dx=int(round(self.shadow_dx * k)), shadow_dy=int(round(self.shadow_dy * k)),
                       shadow_blur=self.shadow_blur * k)

    def key(self) -> str:
        st = Path(self.font).stat() if Path(self.font).is_file() else None
        raw = json.dumps([self.font, st.st_size if st else 0, self.size, self.fill, self.stroke, self.stroke_fill,
                          round(self.shadow, 3), self.shadow_dx, self.shadow_dy, round(self.shadow_blur, 2),
                          self.shadow_fill, hb is not None])
        return hashlib.sha1(raw.encode()).hexdigest()[:16]


def style_from(settings: dict, scale: float = 1.0) -> Style:
    dx, dy = (list(settings.get("shadow_offset") or [0, 4]) + [0, 0])[:2]
    return Style(font=font_path(settings.get("font", "Figtree Bold")),
                 size=max(6, int(round(float(settings.get("font_size", 72)) * scale))),
                 fill=_rgb(settings.get("text_color", "#FFFFFF")),
                 stroke=int(round(float(settings.get("stroke", 6)) * scale)),
                 stroke_fill=_rgb(settings.get("stroke_color", "#000000")),
                 shadow=max(0.0, min(1.0, float(settings.get("shadow", 0.5)))),
                 shadow_dx=int(round(float(dx) * scale)), shadow_dy=int(round(float(dy) * scale)),
                 shadow_blur=max(0.0, float(settings.get("shadow_blur", 6)) * scale),
                 shadow_fill=_rgb(settings.get("shadow_color", "#000000")))


# ----------------------------------------------------------------------------- shaping
@lru_cache(maxsize=64)
def _pil_font(path: str, size: int) -> ImageFont.FreeTypeFont:
    return ImageFont.truetype(path, size, layout_engine=ImageFont.Layout.BASIC)


@lru_cache(maxsize=16)
def _hb_font(path: str):
    blob = hb.Blob.from_file_path(path)
    face = hb.Face(blob)
    font = hb.Font(face)
    return font, face.upem


def _invisible(ch: str) -> bool:
    """Characters that take no space and are never drawn (zero-width joiners, direction marks, emoji selectors)."""
    o = ord(ch)
    return (unicodedata.category(ch) in ("Cf", "Cc") or 0xFE00 <= o <= 0xFE0F or 0xE0100 <= o <= 0xE01EF
            or o == 0x034F)


def _visible(g: str) -> str:
    return "".join(c for c in g if not _invisible(c))


@lru_cache(maxsize=16)
def _cmap_check(path: str):
    """has(char) -> does the font itself have a letter for it (Pillow draws a box for any it hasn't)."""
    if hb is None:
        return lambda ch: True
    font, _ = _hb_font(path)
    seen: dict[str, bool] = {}

    def has(ch: str) -> bool:
        if ch not in seen:
            seen[ch] = bool(font.get_nominal_glyph(ord(ch)))
        return seen[ch]
    return has


@lru_cache(maxsize=4096)
def shape(text: str, path: str, size: int) -> tuple[tuple[tuple[str, float, bool], ...], float]:
    """Where each letter goes: ((cluster_text, pen_x, missing), ...) and the total advance, in pixels."""
    if hb is None:
        font = _pil_font(path, size)
        return ((text, 0.0, False),), float(font.getlength(text))
    font, upem = _hb_font(path)
    has = _cmap_check(path)
    buf = hb.Buffer()
    buf.add_str(text)
    buf.guess_segment_properties()
    hb.shape(font, buf, {"liga": False, "clig": False, "dlig": False, "kern": True})
    k = size / upem
    infos, poss = buf.glyph_infos, buf.glyph_positions
    starts = [i.cluster for i in infos]
    out, x = [], 0.0
    for n, (info, pos) in enumerate(zip(infos, poss)):
        if n > 0 and info.cluster == infos[n - 1].cluster:       # one letter made of several glyphs: drawn once
            x += pos.x_advance * k
            continue
        nxt = min([c for c in starts if c > info.cluster], default=len(text))
        g = text[info.cluster:nxt]
        miss = info.codepoint == 0 or any(not has(c) for c in _visible(g) if not c.isspace())
        out.append((g, x + pos.x_offset * k, miss))
        x += pos.x_advance * k
    return tuple(out), x


def missing_chars(text: str, style: Style) -> list[str]:
    """Letters the font can't draw (they would come out as empty boxes)."""
    glyphs, _ = shape(text, style.font, style.size)
    has = _cmap_check(style.font)
    out = []
    for g, _, miss in glyphs:
        if miss:
            out += [c for c in _visible(g) if not c.isspace() and not has(c)] or ([g] if _visible(g).strip() else [])
    return out


@lru_cache(maxsize=8192)
def ink_width(text: str, style: Style) -> float:
    """Quick width estimate (letters + outline + shadow) used while choosing where captions break; the final
    check always uses render()."""
    glyphs, adv = shape(text, style.font, style.size)
    font = _pil_font(style.font, style.size)
    if not glyphs:
        return 0.0
    first, last = glyphs[0], glyphs[-1]
    l_box = font.getbbox(_visible(first[0]) or " ", anchor="ls")
    r_box = font.getbbox(_visible(last[0]) or " ", anchor="ls")
    left = first[1] + l_box[0]
    right = last[1] + r_box[2]
    spread = style.stroke * 2 + (abs(style.shadow_dx) + 2.2 * style.shadow_blur if style.shadow > 0 else 0)
    return max(adv, right - left) + spread


# ----------------------------------------------------------------------------- drawing
@dataclass
class Rendered:
    image: Image.Image             # RGBA
    ink: tuple[int, int, int, int]  # visible pixels: x0, y0, x1, y1 (x1/y1 exclusive), in image coordinates
    baseline: float                # baseline y in image coordinates
    advance: float

    @property
    def ink_width(self) -> int:
        return self.ink[2] - self.ink[0]


def _mask(glyphs, font, size_wh, origin, stroke: int) -> Image.Image:
    m = Image.new("L", size_wh, 0)
    d = ImageDraw.Draw(m)
    ox, oy = origin
    for g, x, miss in glyphs:
        g = _visible(g)
        if miss or not g.strip():
            continue
        d.text((ox + x, oy), g, font=font, fill=255, anchor="ls", stroke_width=stroke, stroke_fill=255)
    return m


def render(text: str, style: Style) -> Rendered:
    font = _pil_font(style.font, style.size)
    glyphs, adv = shape(text, style.font, style.size)
    asc, desc = font.getmetrics()
    reach = style.stroke + (style.shadow_blur * 3 + max(abs(style.shadow_dx), abs(style.shadow_dy))
                            if style.shadow > 0 else 0)
    pad = int(math.ceil(reach + style.size * 0.25 + 4))
    w = int(math.ceil(adv + 2 * pad))
    h = int(math.ceil(asc + desc + 2 * pad))
    origin = (pad, pad + asc)
    stroke_m = _mask(glyphs, font, (w, h), origin, style.stroke) if style.stroke > 0 else None
    fill_m = _mask(glyphs, font, (w, h), origin, 0)
    img = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    if style.shadow > 0:
        base = stroke_m if stroke_m is not None else fill_m
        sh = Image.new("L", (w, h), 0)
        sh.paste(base, (style.shadow_dx, style.shadow_dy))
        if style.shadow_blur > 0:
            sh = sh.filter(ImageFilter.GaussianBlur(style.shadow_blur))
        sh = sh.point(lambda v, a=style.shadow: int(round(v * a)))
        img = Image.alpha_composite(img, _solid(style.shadow_fill, sh))
    if stroke_m is not None:
        img = Image.alpha_composite(img, _solid(style.stroke_fill, stroke_m))
    img = Image.alpha_composite(img, _solid(style.fill, fill_m))
    alpha = img.getchannel("A").point(lambda v: 255 if v >= ALPHA_INK else 0)
    box = alpha.getbbox() or (0, 0, 0, 0)
    return Rendered(image=img, ink=box, baseline=float(origin[1]), advance=adv)


def _solid(rgb: tuple[int, int, int], alpha: Image.Image) -> Image.Image:
    layer = Image.new("RGBA", alpha.size, rgb + (0,))
    layer.putalpha(alpha)
    return layer
