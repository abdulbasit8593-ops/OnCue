"""Files made from captions: SRT (for CapCut or any editor) and a contact sheet to check every caption at a glance."""
from __future__ import annotations

import math
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from . import config, media
from .burn import caption_picture, paste
from .captions import Caption, Layout
from .layout import draw_guide
from .media import VideoInfo


def srt_time(sec: float) -> str:
    ms = int(round(max(0.0, sec) * 1000))
    h, ms = divmod(ms, 3_600_000)
    m, ms = divmod(ms, 60_000)
    s, ms = divmod(ms, 1000)
    return f"{h:02d}:{m:02d}:{s:02d},{ms:03d}"


def srt(caps: list[Caption]) -> str:
    blocks = []
    for i, c in enumerate(caps, 1):
        blocks.append(f"{i}\n{srt_time(c.start)} --> {srt_time(max(c.end, c.start + 0.001))}\n{c.text}\n")
    return "\n".join(blocks)


def parse_srt(text: str) -> list[dict]:
    """[{start, end, text}] from an SRT file (used to align someone else's SRT text to the audio)."""
    import re
    out = []
    for block in re.split(r"\n\s*\n", text.replace("\r\n", "\n").strip()):
        lines = [ln for ln in block.split("\n") if ln.strip()]
        for k, ln in enumerate(lines):
            m = re.match(r"(\d+):(\d+):(\d+)[,.](\d+)\s*-->\s*(\d+):(\d+):(\d+)[,.](\d+)", ln.strip())
            if m:
                g = [int(x) for x in m.groups()]
                a = g[0] * 3600 + g[1] * 60 + g[2] + g[3] / 1000
                b = g[4] * 3600 + g[5] * 60 + g[6] + g[7] / 1000
                out.append({"start": a, "end": b, "text": " ".join(lines[k + 1:]).strip()})
                break
    return out


def _font(size: int) -> ImageFont.FreeTypeFont:
    return ImageFont.truetype(str(config.FONTS_DIR / "Figtree-SemiBold.ttf"), size)


def frames_at(info: VideoInfo, times: list[float], width: int, height: int) -> list[Image.Image]:
    """Decoded frames at the given times (nearest frame, by the frames' real timestamps), scaled to width x height,
    in one ffmpeg pass. HDR videos are tone-mapped like the burned copy."""
    if not times:
        return []
    ft = media.frame_times(info)

    def num(t: float) -> int:
        i = int(np.searchsorted(ft, t))
        if i >= len(ft):
            return len(ft) - 1
        return i if i == 0 or ft[i] - t < t - ft[i - 1] else i - 1
    nums = sorted({num(t) for t in times})
    expr = "+".join(f"eq(n\\,{n})" for n in nums)
    sdr = media.sdr_filter(info)                       # tone-mapped after picking: only the chosen frames
    vf = f"select='{expr}'," + (f"{sdr}," if sdr else "") + f"scale={width}:{height}"
    raw = media.run([media.tool("ffmpeg"), "-v", "error", "-i", str(info.path), "-map", "0:V:0", "-vf", vf,
                     *media.fps_mode("vfr"), "-f", "rawvideo", "-pix_fmt", "rgb24", "pipe:"])
    size = width * height * 3
    got = [Image.frombuffer("RGB", (width, height), raw[i:i + size], "raw", "RGB", 0, 1)
           for i in range(0, len(raw) - size + 1, size)]
    by_num = dict(zip(nums, got))
    blank = Image.new("RGB", (width, height), (40, 40, 40))
    return [by_num.get(num(t), got[-1] if got else blank) for t in times]


def contact_sheet(info: VideoInfo, caps: list[Caption], lay: Layout, out: Path, tile_w: int = 270,
                  cols: int = 5, max_tiles: int = 60) -> Path:
    """Every caption over its frame (at the caption's middle), with the safe box drawn; problems in red."""
    pick = list(range(len(caps)))
    if len(pick) > max_tiles:                               # always keep the ones with problems
        bad = [k for k in pick if caps[k].errors or caps[k].flags]
        rest = [k for k in pick if k not in bad]
        step = max(1, math.ceil(len(rest) / max(1, max_tiles - len(bad))))
        pick = sorted(bad[:max_tiles] + rest[::step])[:max_tiles]
    times = [(caps[k].start + caps[k].end) / 2 for k in pick]
    tile_h = int(round(tile_w * info.height / max(1, info.width) / 2)) * 2
    try:
        frames = frames_at(info, times, tile_w, tile_h) if pick else []
    except media.MediaError:
        frames = []
    label_h = 46
    rows = max(1, math.ceil(len(pick) / cols))
    sheet = Image.new("RGB", (cols * tile_w, rows * (tile_h + label_h)), (12, 13, 16))
    d = ImageDraw.Draw(sheet)
    f_small = _font(13)
    sx = tile_w / lay.frame.width
    for n, k in enumerate(pick):
        c = caps[k]
        frame = frames[n] if n < len(frames) else Image.new("RGB", (tile_w, tile_h), (40, 40, 40))
        tile = draw_guide(frame, lay.frame, alpha=170)
        band, _ = caption_picture(c, lay)
        band = band.resize((tile_w, max(1, int(round(band.height * sx)))), Image.LANCZOS)
        paste(tile, band, 0, int(round(lay.frame.band_top * tile_h / lay.frame.height)))
        x0, y0 = (n % cols) * tile_w, (n // cols) * (tile_h + label_h)
        sheet.paste(tile.convert("RGB"), (x0, y0))
        colour = (255, 107, 107) if c.errors else ((255, 196, 87) if c.flags else (200, 204, 214))
        d.text((x0 + 6, y0 + tile_h + 4), f"#{k + 1}  {c.start:.2f}-{c.end:.2f}s", fill=colour, font=f_small)
        note = "; ".join(c.errors or c.flags) or c.text
        d.text((x0 + 6, y0 + tile_h + 23), note[:44], fill=colour, font=f_small)
    out.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(out, quality=88) if out.suffix.lower() in (".jpg", ".jpeg") else sheet.save(out)
    return out
