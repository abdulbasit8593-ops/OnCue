"""Burning captions into a video with ffmpeg, frame-exact and in one pass.

Each caption is drawn once as a picture of the caption strip (the band just above the orange line). Those pictures
play as a second video track whose picture changes exactly at the caption times (an ffmpeg concat list with
millisecond timing), and the track is laid over the video. Only the picture is re-encoded; the audio is copied.

Frame rounding: a caption appears on the frame nearest the moment its first word starts and is gone from the frame
nearest the moment its last word ends. ffmpeg shows the latest track picture at or before each frame, so each change
in the track is placed between the frame that must still show the old picture and the one that must show the new one,
three quarters of the way to the new one. Not halfway: the overlay rounds the track's times onto the video's own clock,
and a video that keeps time in whole frames (a CapCut export: 1/30 s) would round a halfway change to either frame;
a quarter frame before the new frame always rounds to it. The frames' real timestamps are used, so this is exact for
variable-frame-rate videos too.
The captioned copy has exactly the frames of the original, with the same timestamps.
"""
from __future__ import annotations

import bisect
import os
import shutil
import subprocess
import tempfile
import threading
import time
from pathlib import Path
from typing import Callable

import numpy as np
from PIL import Image

from . import media
from .captions import Caption, Layout
from .layout import place
from .media import MediaError, VideoInfo
from .render import render

MP4_AUDIO = {"aac", "mp3", "ac3", "eac3", "alac"}
HDR_TRANSFER = {"smpte2084", "arib-std-b67"}
SWITCH_AT = 0.75        # where between two frames the caption track changes (0.5 = halfway rounds both ways on a 1/30 clock)


def caption_picture(c: Caption, lay: Layout) -> tuple[Image.Image, tuple[int, int, int, int]]:
    """The caption drawn at its place, cropped to the caption strip (band). Returns the strip and the ink box."""
    r = render(c.text, lay.style.scaled(c.scale) if c.scale != 1.0 else lay.style)
    p = place(r, lay.frame)
    band = Image.new("RGBA", (lay.frame.width, lay.frame.band_height), (0, 0, 0, 0))
    paste(band, r.image, p.x, p.y - lay.frame.band_top)
    return band, p.ink


def paste(dst: Image.Image, src: Image.Image, x: int, y: int) -> None:
    """alpha_composite with clipping (src may stick out of dst on any side)."""
    sx0, sy0 = max(0, -x), max(0, -y)
    sx1, sy1 = min(src.width, dst.width - x), min(src.height, dst.height - y)
    if sx1 <= sx0 or sy1 <= sy0:
        return
    dst.alpha_composite(src, dest=(x + sx0, y + sy0), source=(sx0, sy0, sx1, sy1))


def switch_time(t: float, frames) -> float:
    """When the track must change so that the frame nearest to moment t is the first to show the change: between
    that frame and the one before it, three quarters of the way to it (see the module notes; a tie of t between two
    frames goes to the earlier frame). `frames`: sorted frame times."""
    n_f = len(frames)
    if n_f == 0:
        return t
    step = (frames[-1] - frames[0]) / (n_f - 1) if n_f > 1 else 0.04
    i = bisect.bisect_left(frames, t)
    if i >= n_f:
        n = n_f - 1 if t - frames[-1] <= step / 2 else n_f
    elif i == 0:
        n = 0
    else:
        n = i if frames[i] - t < t - frames[i - 1] else i - 1
    if n <= 0:
        return float(frames[0]) - step / 2
    if n >= n_f:
        return float(frames[-1]) + step
    return float(frames[n - 1]) + SWITCH_AT * (float(frames[n]) - float(frames[n - 1]))


def visible(caps: list[Caption], frames) -> np.ndarray:
    """Which caption each frame shows (-1 = none), by the nearest-frame rule."""
    f = np.asarray(frames, np.float64)
    want = np.full(len(f), -1, np.int32)
    for k, c in enumerate(caps):
        want[(f >= switch_time(c.start, f)) & (f < switch_time(c.end, f))] = k
    return want


def schedule(caps: list[Caption], frames, offset: float = 0.0) -> list[tuple[int, float]]:
    """The track as (caption index or -1 for blank, seconds) steps. Caption times and `frames` count from the first
    video frame; `offset` is where that frame sits on ffmpeg's clock (not 0 when the audio starts before the picture).
    Steps are never negative, and the track runs on past the last frame (so it never ends before the video)."""
    f = np.asarray(frames, np.float64)
    steps: list[tuple[int, float]] = []
    t = 0.0
    for k, c in enumerate(caps):
        a = max(0.0, switch_time(c.start, f) + offset, t)
        b = max(0.0, switch_time(c.end, f) + offset)
        if b - a < 0.0005:
            continue                                      # shorter than a frame: never on screen
        if a - t > 0.0005:
            steps.append((-1, a - t))
        steps.append((k, b - a))
        t = b
    last = float(f[-1]) + offset if len(f) else 0.0
    steps.append((-1, max(1.0, last - t + 1.0)))
    return steps


def write_track(caps: list[Caption], lay: Layout, info: VideoInfo, workdir: Path, exact: bool = True,
                frames=None) -> list[str]:
    """Write the caption pictures and the list ffmpeg plays; returns the ffmpeg input arguments for the track."""
    workdir.mkdir(parents=True, exist_ok=True)
    Image.new("RGBA", (lay.frame.width, lay.frame.band_height), (0, 0, 0, 0)).save(workdir / "blank.png", compress_level=1)
    if frames is None:
        frames = media.frame_times(info)
    steps = schedule(caps, frames, offset=max(0.0, info.video_start - info.file_start))
    names: dict[int, str] = {-1: "blank.png"}
    for k, _ in steps:
        if k >= 0 and k not in names:
            pic, _ = caption_picture(caps[k], lay)
            names[k] = f"c{k:05d}.png"
            pic.save(workdir / names[k], compress_level=1)
    if exact:
        lines = ["ffconcat version 1.0"]
        for k, secs in steps:
            lines += [f"file '{names[k]}'", "option framerate 1000", f"duration {secs:.6f}"]
        lines += ["file 'blank.png'", "option framerate 1000"]     # the last entry's duration is ignored by ffmpeg
        (workdir / "track.ffconcat").write_text("\n".join(lines) + "\n", encoding="utf-8")
        return ["-f", "concat", "-safe", "0", "-i", str(workdir / "track.ffconcat")]
    # older ffmpeg: an animated PNG with millisecond frame durations does the same job (each change is rounded to
    # the millisecond from the start, so rounding never adds up along the video)
    pics, durs, t, done_ms = [], [], 0.0, 0
    for k, secs in steps:
        t += secs
        ms = int(round(t * 1000))
        pics.append(Image.open(workdir / names[k]))
        durs.append(max(1, ms - done_ms))
        done_ms += durs[-1]
    pics[0].save(workdir / "track.apng", format="PNG", save_all=True, append_images=pics[1:], duration=durs,
                 loop=1, compress_level=1, default_image=False)
    return ["-f", "apng", "-i", str(workdir / "track.apng")]


def command(info: VideoInfo, track_args: list[str], band_top: int, out: Path, encoder: str, quality: str) -> list[str]:
    enc, presets = media.ENCODERS[encoder]
    # [0:V:0]: the video itself, never a cover picture. eof_action=pass: the output has exactly the source's frames
    # (the overlay only follows the source; the caption track never adds frames at the end).
    sdr = media.sdr_filter(info)
    base = f"[0:V:0]{sdr}[base];[base]" if sdr else "[0:V:0]"
    cmd = [media.tool("ffmpeg"), "-hide_banner", "-nostdin", "-y", "-v", "error", "-progress", "pipe:1", "-nostats",
           "-i", str(info.path), *track_args,
           "-filter_complex", f"[1:v]format=rgba[cap];{base}[cap]overlay=x=0:y={band_top}:eof_action=pass:format=auto[v]",
           "-map", "[v]"]
    if info.has_audio:
        cmd += ["-map", "0:a:0"]
        cmd += ["-c:a", "copy"] if info.audio_codec in MP4_AUDIO else ["-c:a", "aac", "-b:a", "256k"]
    cmd += ["-c:v", enc, *presets.get(quality, presets["high"]), "-pix_fmt", "yuv420p"]
    if encoder == "x264":
        cmd += ["-profile:v", "high"]
    color = info.color
    if sdr:
        cmd += ["-color_primaries", "bt709", "-color_trc", "bt709", "-colorspace", "bt709", "-color_range", "tv"]
    elif color and color.get("color_transfer") not in HDR_TRANSFER:
        for key, opt in (("color_primaries", "-color_primaries"), ("color_transfer", "-color_trc"),
                         ("color_space", "-colorspace"), ("color_range", "-color_range")):
            if color.get(key):
                cmd += [opt, color[key]]
    cmd += media.fps_mode("passthrough")
    cmd += ["-map_metadata", "0", "-movflags", "+faststart", "-f", "mp4", str(out)]
    return cmd


def burn(info: VideoInfo, caps: list[Caption], lay: Layout, out: Path, encoder: str = "auto", quality: str = "high",
         progress: Callable[[float, str], None] | None = None, cancel: Callable[[], bool] | None = None,
         workroot: Path | None = None) -> dict:
    """Burn `caps` into the video; writes `out` (mp4). Returns {"output", "encoder", "seconds", "size", "notes"}."""
    t0 = time.time()
    progress = progress or (lambda f, m: None)
    cancel = cancel or (lambda: False)
    kind = media.pick_encoder(encoder)
    notes = []
    if info.color.get("color_transfer") in HDR_TRANSFER:
        notes.append("HDR source: the captioned copy was tone-mapped to standard range (SDR)" if media.sdr_filter(info)
                     else "HDR source: this ffmpeg can't tone-map (no zscale filter), so colours will look washed out;"
                          " install the full build (winget install Gyan.FFmpeg) and burn again")
    exact = media.capabilities().get("concat_option", True)
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    if workroot:
        Path(workroot).mkdir(parents=True, exist_ok=True)
    work = Path(tempfile.mkdtemp(prefix="track_", dir=str(workroot) if workroot else None))
    part = out.with_name(f".{out.stem}.part.mp4")
    try:
        progress(0.0, "Drawing captions")
        frames = media.frame_times(info)
        track = write_track(caps, lay, info, work, exact=exact, frames=frames)
        for k in ([kind] + (["x264"] if kind != "x264" else [])):
            try:
                try:
                    _run(command(info, track, lay.frame.band_top, part, k, quality), info.duration, progress, cancel)
                except MediaError as e:
                    msg = str(e).lower()
                    if not exact or cancel() or not any(w in msg for w in ("concat", "option", "keyword", "ffconcat")):
                        raise
                    exact = False                        # this ffmpeg can't read the exact list: use the PNG track
                    track = write_track(caps, lay, info, work, exact=False, frames=frames)
                    _run(command(info, track, lay.frame.band_top, part, k, quality), info.duration, progress, cancel)
                kind = k
                break
            except MediaError as e:
                if k == "x264" or cancel():
                    raise
                notes.append(f"{k} failed ({str(e)[:160]}), used the CPU encoder instead")
        for attempt in range(20):                        # a player (or the app's preview) may still hold the old file
            try:
                os.replace(part, out)
                break
            except PermissionError:
                if attempt == 19:
                    raise MediaError(f"{out.name} is open in another program: close it and burn again") from None
                time.sleep(0.5)
    finally:
        shutil.rmtree(work, ignore_errors=True)
        try:
            part.unlink()
        except OSError:
            pass
    return {"output": str(out), "encoder": kind, "seconds": round(time.time() - t0, 2), "size": out.stat().st_size,
            "notes": notes}


def _run(cmd: list[str], duration: float, progress, cancel) -> None:
    with tempfile.TemporaryFile() as err:
        p = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=err, stdin=subprocess.DEVNULL,
                             creationflags=media.NO_WINDOW)
        stop = threading.Event()

        def watch():
            while not stop.wait(0.3):
                if cancel():
                    p.kill()
                    return
        threading.Thread(target=watch, daemon=True).start()
        try:
            for raw in p.stdout:  # noqa: SIM115
                line = raw.decode("utf-8", "replace").strip()
                if line.startswith("out_time_us=") or line.startswith("out_time_ms="):
                    try:
                        t = int(line.split("=", 1)[1]) / 1e6
                    except ValueError:
                        continue
                    if duration > 0:
                        progress(min(0.999, max(0.0, t / duration)), "Burning")
            p.wait()
        finally:
            stop.set()
            p.stdout.close()
        if cancel():
            raise MediaError("cancelled")
        if p.returncode != 0:
            err.seek(0)
            raise MediaError(media.last_lines(err.read().decode("utf-8", "replace")) or f"ffmpeg failed ({p.returncode})")
    progress(1.0, "Burned")
