"""Paths and settings.

Everything OnCue keeps lives inside its own folder: settings and caches in data/, the voice model for songs in
models/. (Setup also adds one small package, uharfbuzz, to SceneScope's Python and copies the Claude Code skill to
~/.claude/skills/oncue.)
"""
from __future__ import annotations

import copy
import json
import os
import sys
import tempfile
import threading
import time
from pathlib import Path

PKG_DIR = Path(__file__).resolve().parent
APP_ROOT = PKG_DIR.parent
DATA_DIR = APP_ROOT / "data"
SETTINGS_FILE = DATA_DIR / "settings.json"
CACHE_DIR = DATA_DIR / "cache"
MODELS_DIR = APP_ROOT / "models"
FONTS_DIR = PKG_DIR / "fonts"
WEB_DIR = PKG_DIR / "web"
GUIDE_IMAGE = PKG_DIR / "assets" / "guide_1080x1920.png"
SCENESCOPE_FILE = APP_ROOT / "scenescope_path.txt"
DEFAULT_PORT = 8003

# Default guide (1080x1920): the red safe box's inner edges and the top of the orange line, as fractions of
# the frame so they fit any video size. Measured from guide_1080x1920.png; `oncue box GUIDE.png` re-reads a new one.
GUIDE_BOX = {"left": 11 / 1080, "right": 1069 / 1080, "top": 296 / 1920, "bottom": 1624 / 1920, "line": 1429 / 1920}

DEFAULTS: dict = {
    # --- the words on screen
    "max_words": 4,               # most words in one caption; a caption is always one line
    "banned": "-,.*'",            # never shown (their look-alikes such as ’ ‘ – — … • count too)
    "strip": "\"“”„«»:;()[]{}<>|/\\_~^`=",   # other marks removed for plain captions (? ! % $ & + @ # stay)
    "case": "as_is",              # as_is | upper | lower
    "replace": {},                # fixed spellings, whole words, any case: {"acma": "Acme"}
    "keep_together": [],          # phrases never split across two captions when they fit: ["money back"]
    # --- timing (seconds)
    "min_gap": 0.15,              # a pause shorter than this keeps the caption up (a blank this short reads as a flicker)
    "pause_split": 0.3,           # a caption never runs across a pause this long
    "tail": 0.0,                  # extra time after a caption's last word
    # --- look (pixels are for a 1080-wide frame; other sizes scale)
    "font": "Figtree Bold",       # a bundled font (Figtree SemiBold/Bold/ExtraBold/Black) or a .ttf/.otf path
    "font_size": 72,
    "text_color": "#FFFFFF",
    "stroke": 6,
    "stroke_color": "#000000",
    "shadow": 0.5,                # shadow strength 0..1 (0 = no shadow)
    "shadow_offset": [0, 4],
    "shadow_blur": 6,
    "shadow_color": "#000000",
    "min_scale": 0.8,             # one word wider than the box on its own is shrunk to fit, down to this
    # --- where
    "box": dict(GUIDE_BOX),       # safe box + orange line as fractions of the frame
    "guide": "",                  # the guide image the box came from ("" = the bundled 1080x1920 guide)
    "side_margin": 40,            # captions keep at least this far from the box's left and right edges
    "line_gap": 14,               # gap between a caption's lowest pixel and the orange line
    # --- output
    "out_dir": "captioned",       # a folder name made next to each video, or a full path
    "encoder": "auto",            # auto | nvenc | qsv | amf | x264
    "quality": "high",            # high | normal | small
    "parallel": 0,                # videos burned at once (0 = automatic)
    "write_srt": True,
    # --- speech engine (SceneScope's models)
    "language": "en",             # en: Parakeet v2 (English); multi: Parakeet v3 (25 European languages)
    "device": "auto",             # auto | cuda | cpu
    "aligner": "mms",             # mms (most accurate) | w2v (faster, English only)
    "song_vocals": True,          # songs: separate the voice from the music before timing
}

# What the app's settings page may change, and how to read each value.
NUMBER_KEYS = {"max_words": (1, 8), "min_gap": (0.0, 2.0), "pause_split": (0.1, 3.0), "tail": (0.0, 1.0),
               "font_size": (16, 300), "stroke": (0, 40), "shadow": (0.0, 1.0), "shadow_blur": (0, 40),
               "min_scale": (0.4, 1.0), "side_margin": (0, 300), "line_gap": (0, 300), "parallel": (0, 8)}
CHOICE_KEYS = {"case": ("as_is", "upper", "lower"), "encoder": ("auto", "nvenc", "qsv", "amf", "x264"),
               "quality": ("high", "normal", "small"), "language": ("en", "multi"), "device": ("auto", "cuda", "cpu"),
               "aligner": ("mms", "w2v")}


def _merge(base: dict, stored: dict) -> dict:
    out = copy.deepcopy(base)
    for k, v in stored.items():
        if k in out:
            out[k] = v
    if not isinstance(out.get("box"), dict) or not all(k in out["box"] for k in GUIDE_BOX):
        out["box"] = dict(GUIDE_BOX)
    return out


def load_settings() -> dict:
    try:
        stored = json.loads(SETTINGS_FILE.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        stored = {}
    return _merge(DEFAULTS, stored if isinstance(stored, dict) else {})


def validate(values: dict) -> dict:
    """Clean a partial settings dict (from the app, the command line or a file); unknown keys are dropped."""
    out: dict = {}
    for k, v in values.items():
        if k not in DEFAULTS:
            continue
        if k in NUMBER_KEYS:
            lo, hi = NUMBER_KEYS[k]
            try:
                v = float(v)
            except (TypeError, ValueError):
                raise ValueError(f"{k} must be a number") from None
            if not lo <= v <= hi:
                raise ValueError(f"{k} must be between {lo} and {hi}")
            if isinstance(DEFAULTS[k], int) and not isinstance(DEFAULTS[k], bool):
                v = int(round(v))
        elif k in CHOICE_KEYS:
            if v not in CHOICE_KEYS[k]:
                raise ValueError(f"{k} must be one of: {', '.join(CHOICE_KEYS[k])}")
        elif k in ("write_srt", "song_vocals"):
            v = bool(v) if not isinstance(v, str) else v.strip().lower() in ("1", "true", "yes", "on")
        elif k == "replace":
            if not isinstance(v, dict):
                raise ValueError("replace must be a map of word -> spelling")
            v = {str(a).strip(): str(b).strip() for a, b in v.items() if str(a).strip()}
        elif k == "keep_together":
            if isinstance(v, str):
                v = [p for p in (x.strip() for x in v.split(",")) if p]
            v = [str(p).strip() for p in v if str(p).strip()]
        elif k == "box":
            if not isinstance(v, dict) or not all(key in v for key in GUIDE_BOX):
                raise ValueError("box needs left, right, top, bottom and line")
            v = {key: float(v[key]) for key in GUIDE_BOX}
            if not (0 <= v["left"] < v["right"] <= 1 and 0 <= v["top"] < v["line"] <= v["bottom"] <= 1):
                raise ValueError("box edges are out of order")
        elif k in ("shadow_offset",):
            v = [float(x) for x in v][:2]
        elif k in ("text_color", "stroke_color", "shadow_color"):
            v = str(v).strip()
            if not (v.startswith("#") and len(v) in (4, 7)):
                raise ValueError(f"{k} must be a colour like #FFFFFF")
        else:
            v = str(v)
        out[k] = v
    return out


def save_settings(values: dict) -> dict:
    s = load_settings()
    s.update(validate(values))
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    stored = {k: v for k, v in s.items() if v != DEFAULTS.get(k)}
    atomic_write(SETTINGS_FILE, json.dumps(stored, indent=2, ensure_ascii=False))
    return s


def reset_settings(keys: list[str] | None = None) -> dict:
    if not keys:
        try:
            SETTINGS_FILE.unlink()
        except OSError:
            pass
        return load_settings()
    s = load_settings()
    for k in keys:
        if k in DEFAULTS:
            s[k] = copy.deepcopy(DEFAULTS[k])
    stored = {k: v for k, v in s.items() if v != DEFAULTS.get(k)}
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    atomic_write(SETTINGS_FILE, json.dumps(stored, indent=2, ensure_ascii=False))
    return s


def scenescope_path() -> Path | None:
    """The SceneScope folder written by setup (cmd writes it in the Windows code page, setup.sh in UTF-8)."""
    try:
        raw = SCENESCOPE_FILE.read_bytes()
    except OSError:
        return None
    import locale
    encs = ["utf-8-sig"]
    if os.name == "nt":                                  # cmd's echo writes in the console (OEM) code page
        try:
            import ctypes
            encs.append(f"cp{ctypes.windll.kernel32.GetOEMCP()}")
        except Exception:                                # noqa: BLE001
            pass
    for enc in encs + [locale.getpreferredencoding(False) or "cp1252", "cp1252", "latin-1"]:
        try:
            text = raw.decode(enc).strip().strip('"').strip()
            return Path(text) if text else None
        except (UnicodeDecodeError, LookupError):
            continue
    return None


_WRITE_LOCK = threading.Lock()
_UMASK = os.umask(0)                                     # read once (at import, before any thread starts)
os.umask(_UMASK)


def atomic_write(path: Path, text: str) -> None:
    """Write a whole file or nothing: a reader never sees half a file, even if OnCue stops mid-write.
    Each write uses its own temporary file, and writes from different threads take turns."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with _WRITE_LOCK:
        fd, tmp = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=str(path.parent))
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as f:
                f.write(text)
            os.chmod(tmp, 0o666 & ~_UMASK)               # a normal file, not the private one mkstemp makes
            for attempt in range(10):                    # Windows: a reader (antivirus, an editor) may hold it a moment
                try:
                    os.replace(tmp, path)
                    return
                except PermissionError:
                    if attempt == 9:
                        raise
                    time.sleep(0.1)
        finally:
            if os.path.exists(tmp):
                os.unlink(tmp)


def quiet_console(log_name: str = "app.log") -> None:
    """Started with pythonw (the windowless launcher), Python has no console: print() goes nowhere and libraries that
    write to the console fail. Send that output to data/<log_name> instead (also handy when something goes wrong)."""
    if sys.stdout is not None and sys.stderr is not None:
        return
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    log_file = DATA_DIR / log_name
    try:
        mode = "w" if log_file.is_file() and log_file.stat().st_size > 2_000_000 else "a"
    except OSError:
        mode = "a"
    log = open(log_file, mode, encoding="utf-8", buffering=1)     # noqa: SIM115 - stays open for the whole run
    sys.stdout = sys.stdout or log
    sys.stderr = sys.stderr or log
