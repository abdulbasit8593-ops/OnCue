"""Proof that a burned video shows each caption on exactly the right frames.

The source and the captioned copy are both decoded (only the caption strip, in grey). For every frame the expected
picture is rebuilt (the source strip with the caption that should be visible on that frame laid over it) and compared
with what the captioned copy really shows. A frame passes when the expected caption matches clearly better than any
other caption or than no caption at all. Which caption a frame should show comes from the frame's real timestamp
(variable frame rate included), and the copy must have exactly as many frames as the source.
"""
from __future__ import annotations

import subprocess

import numpy as np
from PIL import Image

from . import media
from .burn import caption_picture, switch_time, visible
from .captions import Caption, Layout
from .media import VideoInfo


def _strip_reader(path, frame, w, h, pre: str | None = None):
    vf = f"crop={frame.width}:{frame.band_height}:0:{frame.band_top},scale={w}:{h}:flags=area"
    cmd = [media.tool("ffmpeg"), "-nostdin", "-v", "error", "-i", str(path), "-map", "0:V:0",
           "-vf", f"{pre},{vf}" if pre else vf, *media.fps_mode("passthrough"),
           "-f", "rawvideo", "-pix_fmt", "gray", "pipe:"]
    return subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, stdin=subprocess.DEVNULL,
                            creationflags=media.NO_WINDOW)


def expected_index(caps: list[Caption], frames, nudge: float = 0.0) -> np.ndarray:
    """Which caption should be on screen on each frame (-1 = none): the burn's nearest-frame rule.
    `nudge` moves every boundary a little, to accept both frames when a boundary falls exactly between two."""
    if not nudge:
        return visible(caps, frames)
    f = np.asarray(frames, np.float64)
    want = np.full(len(f), -1, np.int32)
    for k, c in enumerate(caps):
        want[(f >= switch_time(c.start + nudge, f)) & (f < switch_time(c.end + nudge, f))] = k
    return want


def verify(info: VideoInfo, output, caps: list[Caption], lay: Layout, scale: float = 0.5) -> dict:
    f = lay.frame
    w = max(16, int(f.width * scale) // 2 * 2)
    h = max(4, int(f.band_height * scale) // 2 * 2)
    pics = []                                              # each caption as grey + alpha at the comparison size
    for c in caps:
        band, _ = caption_picture(c, lay)
        small = band.resize((w, h), Image.BOX)
        rgba = np.asarray(small).astype(np.float32) / 255.0
        grey = rgba[..., 0] * 0.299 + rgba[..., 1] * 0.587 + rgba[..., 2] * 0.114
        pics.append((grey * 255.0, rgba[..., 3]))
    times = media.frame_times(info)
    n_max = len(times)
    want = expected_index(caps, times)
    early = expected_index(caps, times, -0.002)
    late = expected_index(caps, times, 0.002)
    src = _strip_reader(info.path, f, w, h, media.sdr_filter(info))
    out = _strip_reader(output, f, w, h)
    size = w * h
    starts = [c.start for c in caps]
    ends = [c.end for c in caps]
    frames, wrong, noise, details = 0, 0, [], []
    extra_src = extra_out = 0
    try:
        while True:
            a, b = src.stdout.read(size), out.stdout.read(size)
            if len(a) < size or len(b) < size:
                extra_src = int(len(a) == size)          # one stream ended first: count what the other has left
                extra_out = int(len(b) == size)
                rest = src if extra_src else out if extra_out else None
                while rest is not None and len(rest.stdout.read(size)) == size:
                    if rest is src:
                        extra_src += 1
                    else:
                        extra_out += 1
                break
            k = frames
            frames += 1
            t = float(times[k]) if k < n_max else k / info.fps
            s = np.frombuffer(a, np.uint8).reshape(h, w).astype(np.float32)
            o = np.frombuffer(b, np.uint8).reshape(h, w).astype(np.float32)
            exp = int(want[k]) if k < n_max else -1
            cands = {-1, exp} | {i for i in range(len(caps)) if starts[i] - 0.5 <= t <= ends[i] + 0.5}
            if k < n_max:
                cands |= {int(early[k]), int(late[k])}
            err = {}
            for i in cands:
                if i < 0:
                    err[i] = float(np.mean(np.abs(o - s)))
                else:
                    grey, alpha = pics[i]
                    err[i] = float(np.mean(np.abs(o - (s * (1 - alpha) + grey * alpha))))
            seen = min(err, key=err.get)
            noise.append(err[exp])
            # two captions with the same words look alike: only a clearly better match counts as wrong
            ties = {exp, int(early[k]), int(late[k])} if k < n_max else {exp}
            if seen not in ties and err[exp] > err[seen] + 1.0:
                wrong += 1
                if len(details) < 20:
                    details.append({"frame": k, "time": round(t, 3), "expected": exp, "seen": seen})
    finally:
        for p in (src, out):
            p.kill()
            p.wait()
            p.stdout.close()
    if not frames:
        return {"ok": False, "frames": 0, "reason": "could not decode the videos"}
    res = {"ok": wrong == 0 and not extra_src and not extra_out, "frames": frames, "wrong_frames": wrong,
           "details": details, "noise": round(float(np.median(noise)), 2)}
    if extra_out:
        res["reason"] = f"the captioned copy has {extra_out} more frame(s) than the original"
    elif extra_src:
        res["reason"] = f"the captioned copy is missing the last {extra_src} frame(s) of the original"
    return res
