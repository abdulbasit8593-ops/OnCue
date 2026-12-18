"""ffmpeg and ffprobe: finding them, reading a video's facts, decoding its audio, and the video encoders.

Audio always comes out lined up with the video's first frame: if a file's audio track starts a little after (or
before) its first frame, silence is added (or the extra is cut), so second 12.40 in the audio is second 12.40 on
screen. Caption times are only right if this is true.
"""
from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import tempfile
from dataclasses import dataclass, field
from fractions import Fraction
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    from PIL import Image

from . import config

IS_WIN = os.name == "nt"
NO_WINDOW = getattr(subprocess, "CREATE_NO_WINDOW", 0) if IS_WIN else 0
_TOOLS: dict[str, str] = {}


class MediaError(RuntimeError):
    pass


def tool(name: str) -> str:
    """ffmpeg / ffprobe: on PATH, in OnCue's or SceneScope's ffmpeg folder, or where winget installs it."""
    if name in _TOOLS:
        return _TOOLS[name]
    path = shutil.which(name)
    if not path:
        exe = name + (".exe" if IS_WIN else "")
        spots = [config.APP_ROOT / "ffmpeg" / "bin" / exe, config.APP_ROOT / "ffmpeg" / exe]
        ss = config.scenescope_path()
        if ss is not None:
            spots += [ss / "ffmpeg" / "bin" / exe, ss / "ffmpeg" / exe]
        if IS_WIN:
            local = Path(os.environ.get("LOCALAPPDATA", ""))
            spots.append(local / "Microsoft" / "WinGet" / "Links" / exe)
            spots += sorted((local / "Microsoft" / "WinGet" / "Packages").glob(f"Gyan.FFmpeg*/*/bin/{exe}"), reverse=True)
        path = next((str(p) for p in spots if p.is_file()), None)
    if not path:
        raise MediaError(f"{name} was not found. Install ffmpeg (Windows: winget install Gyan.FFmpeg), then try again.")
    _TOOLS[name] = path
    return path


def run(cmd: list[str], input: bytes | None = None, timeout: float | None = None) -> bytes:
    """Run ffmpeg/ffprobe and return stdout; on failure raise MediaError with ffmpeg's last words."""
    kw: dict = {"capture_output": True, "timeout": timeout, "creationflags": NO_WINDOW}
    if input is None:
        kw["stdin"] = subprocess.DEVNULL
        if Path(cmd[0]).stem.lower() == "ffmpeg" and "-nostdin" not in cmd:
            cmd = [cmd[0], "-nostdin", *cmd[1:]]
    else:
        kw["input"] = input
    try:
        p = subprocess.run(cmd, **kw)
    except FileNotFoundError as e:
        raise MediaError(f"cannot run {cmd[0]}: {e}") from None
    except subprocess.TimeoutExpired:
        raise MediaError(f"{Path(cmd[0]).stem} took too long") from None
    if p.returncode != 0:
        raise MediaError(last_lines(p.stderr.decode("utf-8", "replace")) or f"{Path(cmd[0]).stem} failed ({p.returncode})")
    return p.stdout


def last_lines(text: str, n: int = 4) -> str:
    lines = [ln.strip() for ln in text.strip().splitlines() if ln.strip()]
    return " | ".join(ln if len(ln) <= 300 else ln[:300] + " ..." for ln in lines[-n:])


@dataclass
class VideoInfo:
    path: Path
    width: int
    height: int
    fps: float
    fps_fraction: str
    duration: float
    vcodec: str = ""
    pix_fmt: str = ""
    has_audio: bool = False
    audio_codec: str = ""
    audio_rate: int = 48000
    audio_channels: int = 2
    audio_start: float = 0.0
    video_start: float = 0.0
    file_start: float = 0.0          # ffmpeg counts time from here (the earliest stream), not from the first frame
    color: dict = field(default_factory=dict)
    size: int = 0
    mtime: float = 0.0

    def to_dict(self) -> dict:
        return {"width": self.width, "height": self.height, "fps": round(self.fps, 4), "fps_fraction": self.fps_fraction,
                "duration": round(self.duration, 3), "vcodec": self.vcodec, "has_audio": self.has_audio,
                "audio_codec": self.audio_codec, "size": self.size, "mtime": self.mtime}


def _rotation(stream: dict) -> int:
    for sd in stream.get("side_data_list") or []:
        if "rotation" in sd:
            try:
                return int(round(float(sd["rotation"])))
            except (TypeError, ValueError):
                pass
    try:
        return int((stream.get("tags") or {}).get("rotate", 0))
    except (TypeError, ValueError):
        return 0


def probe(path: Path | str) -> VideoInfo:
    path = Path(str(path).strip().strip('"')).expanduser()
    if not path.is_file():
        raise MediaError(f"file not found: {path}")
    out = json.loads(run([tool("ffprobe"), "-v", "error", "-show_entries",
                          "stream=index,codec_type,codec_name,width,height,pix_fmt,avg_frame_rate,r_frame_rate,sample_rate,"
                          "channels,start_time,duration,color_space,color_primaries,color_transfer,color_range,"
                          "side_data_list:stream_tags=rotate:stream_disposition=attached_pic:format=duration,size,"
                          "start_time",
                          "-of", "json", str(path)]))
    streams = out.get("streams") or []
    v = next((s for s in streams if s.get("codec_type") == "video"
              and not (s.get("disposition") or {}).get("attached_pic")), None)
    if v is None:
        raise MediaError(f"{path.name} has no video stream")
    a = next((s for s in streams if s.get("codec_type") == "audio"), None)
    fr = v.get("avg_frame_rate") or "0/0"
    if fr in ("0/0", "0"):
        fr = v.get("r_frame_rate") or "30/1"
    try:
        fps = Fraction(fr)
    except (ValueError, ZeroDivisionError):
        fps = Fraction(30)
    if fps <= 0 or fps > 500:
        fps = Fraction(30)
    fps = fps.limit_denominator(1001)
    w, h = int(v.get("width") or 0), int(v.get("height") or 0)
    if abs(_rotation(v)) in (90, 270):          # ffmpeg turns the picture upright when decoding
        w, h = h, w
    fmt = out.get("format") or {}
    color = {k: v[k] for k in ("color_space", "color_primaries", "color_transfer", "color_range")
             if v.get(k) and v.get(k) != "unknown"}
    st = path.stat()
    return VideoInfo(path=path, width=w, height=h, fps=float(fps), fps_fraction=f"{fps.numerator}/{fps.denominator}",
                     duration=float(fmt.get("duration") or v.get("duration") or 0), vcodec=v.get("codec_name", ""),
                     pix_fmt=v.get("pix_fmt", ""), has_audio=a is not None, audio_codec=(a or {}).get("codec_name", ""),
                     audio_rate=int((a or {}).get("sample_rate") or 48000),
                     audio_channels=int((a or {}).get("channels") or 2),
                     audio_start=float((a or {}).get("start_time") or 0), video_start=float(v.get("start_time") or 0),
                     file_start=float(fmt.get("start_time") or 0), color=color, size=st.st_size,
                     mtime=round(st.st_mtime, 3))


def _sync_filter(info: VideoInfo) -> list[str]:
    offset = info.audio_start - info.video_start          # > 0: the audio starts after the first frame
    if offset > 0.0005:
        return [f"adelay={int(round(offset * 1000))}:all=1"]
    if offset < -0.0005:
        return [f"atrim=start={-offset:.6f}", "asetpts=PTS-STARTPTS"]
    return []


def audio(info: VideoInfo, rate: int = 16000, channels: int = 1) -> np.ndarray:
    """Float32 samples lined up with the first frame: shape (n,) for mono, (channels, n) otherwise."""
    if not info.has_audio:
        return np.zeros(0 if channels == 1 else (channels, 0), np.float32)
    filt = _sync_filter(info)
    raw = run([tool("ffmpeg"), "-v", "error", "-i", str(info.path), "-map", "0:a:0", "-vn"]
              + (["-af", ",".join(filt)] if filt else []) + ["-ac", str(channels), "-ar", str(rate), "-f", "f32le", "pipe:"])
    x = np.frombuffer(raw, np.float32).copy()
    return x if channels == 1 else x.reshape(-1, channels).T.copy()


def resample(x: np.ndarray, rate_in: int, rate_out: int, channels_out: int = 1) -> np.ndarray:
    """Resample/downmix float32 audio through ffmpeg (shape (n,) or (channels, n) in; mono (n,) out by default)."""
    chans = 1 if x.ndim == 1 else x.shape[0]
    data = (x if x.ndim == 1 else x.T).astype(np.float32).tobytes()
    raw = run([tool("ffmpeg"), "-v", "error", "-f", "f32le", "-ar", str(rate_in), "-ac", str(chans), "-i", "pipe:",
               "-ac", str(channels_out), "-ar", str(rate_out), "-f", "f32le", "pipe:"], input=data)
    y = np.frombuffer(raw, np.float32).copy()
    return y if channels_out == 1 else y.reshape(-1, channels_out).T.copy()


def frame_times(info: VideoInfo) -> np.ndarray:
    """When each frame is shown, in seconds from the first frame, read from the file's own timestamps (no decoding),
    so variable-frame-rate videos (phone recordings, screen captures) are handled exactly. Falls back to a constant
    frame rate when the file has no usable timestamps."""
    times: list[float] = []
    try:
        out = run([tool("ffprobe"), "-v", "error", "-select_streams", "V:0", "-show_entries", "packet=pts_time,flags",
                   "-of", "csv=p=0", str(info.path)], timeout=600).decode("utf-8", "replace")
        for line in out.splitlines():
            pts, _, flags = line.partition(",")
            if pts not in ("", "N/A") and "D" not in flags:          # D: dropped by the file's edit list
                times.append(float(pts))
    except (MediaError, ValueError):
        times = []
    n_cfr = max(1, int(round(info.duration * info.fps)))
    if len(times) < 2 or len(times) < 0.5 * n_cfr or len(set(times)) != len(times):
        return np.arange(n_cfr) / info.fps
    t = np.sort(np.asarray(times, np.float64))
    return t - t[0]


def sdr_filter(info: VideoInfo) -> str | None:
    """For an HDR video (iPhone HLG, HDR10): the filter that tone-maps it to standard range, so the captioned copy
    looks right everywhere. None for standard videos, or when this ffmpeg can't (no zscale)."""
    c = info.color or {}
    if c.get("color_transfer") not in ("smpte2084", "arib-std-b67") or not capabilities().get("tonemap"):
        return None
    tin = c["color_transfer"]
    pin = c.get("color_primaries") or "bt2020"
    min_ = c.get("color_space") or "bt2020nc"
    rin = c.get("color_range") or "tv"
    return (f"zscale=tin={tin}:pin={pin}:min={min_}:rin={rin}:t=linear:npl=100,format=gbrpf32le,zscale=p=bt709,"
            "tonemap=tonemap=hable:desat=0,zscale=t=bt709:m=bt709:r=tv,format=yuv420p")


def frame_at(path: Path, t: float, width: int | None = None) -> "Image.Image":
    """One decoded frame (RGB PIL image) at time t, optionally scaled to `width`."""
    from PIL import Image
    vf = [f"scale={width}:-2"] if width else []
    raw = run([tool("ffmpeg"), "-v", "error", "-ss", f"{max(0.0, t):.3f}", "-i", str(path), "-frames:v", "1"]
              + (["-vf", ",".join(vf)] if vf else []) + ["-f", "image2pipe", "-vcodec", "png", "pipe:"])
    import io
    return Image.open(io.BytesIO(raw)).convert("RGB")


# ----------------------------------------------------------------------------- encoders
# kind -> (ffmpeg encoder, args per quality). Quality "high" is visually lossless for upload; the source is
# re-encoded once, so it is worth spending the bits.
ENCODERS = {
    "nvenc": ("h264_nvenc", {"high": ["-preset", "p5", "-tune", "hq", "-rc", "vbr", "-cq", "19", "-b:v", "0"],
                             "normal": ["-preset", "p4", "-rc", "vbr", "-cq", "23", "-b:v", "0"],
                             "small": ["-preset", "p4", "-rc", "vbr", "-cq", "27", "-b:v", "0"]}),
    "qsv": ("h264_qsv", {"high": ["-preset", "medium", "-global_quality", "19"],
                         "normal": ["-preset", "medium", "-global_quality", "23"],
                         "small": ["-preset", "fast", "-global_quality", "27"]}),
    "amf": ("h264_amf", {"high": ["-quality", "quality", "-rc", "cqp", "-qp_i", "18", "-qp_p", "20", "-qp_b", "22"],
                         "normal": ["-quality", "balanced", "-rc", "cqp", "-qp_i", "22", "-qp_p", "24", "-qp_b", "26"],
                         "small": ["-quality", "speed", "-rc", "cqp", "-qp_i", "26", "-qp_p", "28", "-qp_b", "30"]}),
    "x264": ("libx264", {"high": ["-preset", "veryfast", "-crf", "18"],
                         "normal": ["-preset", "veryfast", "-crf", "21"],
                         "small": ["-preset", "faster", "-crf", "25"]}),
}
HARDWARE = ("nvenc", "qsv", "amf")
_CAPS: dict | None = None


def _caps_file() -> Path:
    return config.DATA_DIR / "ffmpeg_caps.json"


def capabilities(refresh: bool = False) -> dict:
    """What this ffmpeg can do, tested once and remembered: {"version", "encoders": [...], "concat_option": bool}.
    A hardware encoder only counts if a real test encode works (it can be listed with no GPU behind it)."""
    global _CAPS
    if _CAPS is not None and not refresh:
        return _CAPS
    ff = tool("ffmpeg")
    st = Path(ff).stat()
    key = f"2|{ff}|{st.st_size}|{int(st.st_mtime)}"
    if not refresh:
        try:
            cached = json.loads(_caps_file().read_text(encoding="utf-8"))
            if cached.get("key") == key:
                _CAPS = cached
                return cached
        except (OSError, ValueError):
            pass
    caps: dict = {"key": key, "ffmpeg": ff, "version": "", "encoders": [], "concat_option": False,
                  "fps_mode": False, "tonemap": False}
    try:
        first = run([ff, "-hide_banner", "-version"]).decode("utf-8", "replace").splitlines()[0]
        caps["version"] = first.split(" Copyright")[0].replace("ffmpeg version ", "").strip()
    except MediaError:
        pass
    try:
        listed = run([ff, "-hide_banner", "-encoders"]).decode("utf-8", "replace")
    except MediaError:
        listed = ""
    for kind, (enc, _) in ENCODERS.items():
        if f" {enc} " not in listed:
            continue
        try:
            run([ff, "-hide_banner", "-v", "error", "-f", "lavfi", "-i", "color=c=black:s=640x360:r=30:d=0.3",
                 "-c:v", enc, "-f", "null", "-"], timeout=60)
            caps["encoders"].append(kind)
        except MediaError:
            pass
    caps["concat_option"] = _test_concat_option(ff)
    try:                                                   # -fps_mode exists from ffmpeg 5.1 (-vsync before)
        run([ff, "-hide_banner", "-v", "error", "-f", "lavfi", "-i", "color=s=16x16:d=0.1", "-fps_mode", "passthrough",
             "-f", "null", "-"], timeout=30)
        caps["fps_mode"] = True
    except MediaError:
        pass
    try:
        filters = run([ff, "-hide_banner", "-filters"]).decode("utf-8", "replace")
        caps["tonemap"] = " zscale " in filters and " tonemap " in filters
    except MediaError:
        pass
    try:
        config.atomic_write(_caps_file(), json.dumps(caps, indent=2))
    except OSError:
        pass
    _CAPS = caps
    return caps


def _test_concat_option(ff: str) -> bool:
    """Newer ffmpeg reads `option framerate 1000` in a concat list (millisecond-exact caption timing)."""
    from PIL import Image
    with tempfile.TemporaryDirectory() as d:
        Image.new("RGBA", (16, 16), (0, 0, 0, 0)).save(Path(d) / "a.png")
        lst = Path(d) / "list.txt"
        lst.write_text("ffconcat version 1.0\nfile 'a.png'\noption framerate 1000\nduration 0.1\nfile 'a.png'\n"
                       "option framerate 1000\n", encoding="utf-8")
        try:
            run([ff, "-hide_banner", "-v", "error", "-f", "concat", "-safe", "0", "-i", str(lst), "-f", "null", "-"],
                timeout=30)
            return True
        except MediaError:
            return False


def pick_encoder(want: str = "auto") -> str:
    caps = capabilities()
    if want != "auto":
        if want == "x264" or want in caps["encoders"]:
            return want
        raise MediaError(f"the {want} encoder does not work on this computer (working: "
                         f"{', '.join(caps['encoders']) or 'none'}); set encoder to auto")
    for kind in ("nvenc", "qsv", "amf", "x264"):
        if kind in caps["encoders"]:
            return kind
    raise MediaError("this ffmpeg has no H.264 encoder (libx264); install the full build: winget install Gyan.FFmpeg")


def fps_mode(mode: str) -> list[str]:
    """-fps_mode (ffmpeg 5.1+) or the older -vsync spelling of the same thing."""
    return ["-fps_mode", mode] if capabilities().get("fps_mode") else ["-vsync", mode]


def python_exe() -> str:
    exe = Path(sys.executable)
    if exe.name.lower() == "pythonw.exe" and (exe.parent / "python.exe").exists():
        return str(exe.parent / "python.exe")
    return sys.executable
