"""Running OnCue on videos. One video = one job; the command line and the app both use this.

A job goes through four steps, each saved in a job file next to the output (clip.oncue.json), so nothing is done
twice: a second run reuses the word timings, and edited captions are kept.

    1. words     what is said/sung and when (speech models; the slow part, done once per video)
    2. captions  cleaned text, breaks, edge check, times (instant; redone whenever settings change)
    3. burn      the captioned video (ffmpeg; several videos burn at the same time)
    4. files     SRT next to the video, and a contact sheet when something needs a look

Speed: the speech models load once per batch, and while one video burns the next one is already being timed.
"""
from __future__ import annotations

import hashlib
import json
import threading
import time
import traceback
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

from . import captions as capmod
from . import config, export, media, script as scriptmod, text as textmod
from .captions import Caption
from .media import MediaError, VideoInfo

JOB_VERSION = 1
VIDEO_EXT = {".mp4", ".mov", ".m4v", ".mkv", ".webm", ".avi", ".mts", ".m2ts", ".wmv", ".flv"}


class Cancelled(Exception):
    pass


def find_videos(paths: list[str], problems: list[dict] | None = None) -> list[Path]:
    """Files and folders (a folder means every video directly inside it) -> video files, in order, no repeats.
    Outputs of an earlier run are skipped (in a "captioned" folder, or next to their own job file in a shared folder).
    A path that is missing or not a video raises MediaError, or is reported in `problems` when a list is given."""
    out: list[Path] = []
    seen = set()

    def bad(p: Path, why: str) -> None:
        if problems is None:
            raise MediaError(f"{why}: {p}")
        problems.append({"video": str(p), "status": "error", "error": why})
    for raw in paths:
        p = Path(str(raw).strip().strip('"')).expanduser().absolute()
        if p.is_dir():
            items = sorted(x for x in p.iterdir() if x.is_file())
            items = [x for x in items if x.suffix.lower() in VIDEO_EXT and not x.name.startswith(".")
                     and x.parent.name != "captioned" and not x.with_name(f"{x.stem}.oncue.json").is_file()]
        elif not p.exists():
            bad(p, "not found")
            continue
        elif p.suffix.lower() not in VIDEO_EXT:
            bad(p, "not a video file")
            continue
        else:
            items = [p]
        for x in items:
            key = str(x.resolve()).lower()
            if key not in seen:
                seen.add(key)
                out.append(x)
    return out


def out_dir_for(video: Path, settings: dict) -> Path:
    o = str(settings.get("out_dir") or "captioned").strip()
    p = Path(o).expanduser()
    return p if p.is_absolute() else video.parent / o


@dataclass
class Job:
    video: Path
    out_dir: Path
    mode: str = "auto"                   # auto | speech | song
    script_text: str | None = None       # lyrics / script given directly
    script_path: str | None = None
    script_source: str = ""              # "typed" (app / command line), "file" (clip.txt) or "none" (cleared)
    status: str = "waiting"              # waiting | working | done | needs_fix | error | cancelled
    step: str = ""                       # words | captions | burn
    pct: float = 0.0
    message: str = ""
    error: str = ""
    info: VideoInfo | None = None
    data: dict = field(default_factory=dict)
    lock: threading.RLock = field(default_factory=threading.RLock, repr=False)
    job_path: Path | None = None         # a job file given by name (otherwise it is found from the video)
    stamp: int = 0                       # the job file's modification time when it was last read or written
    needs_check: bool = False            # the job file was changed by hand: check the captions before using them
    replaced: dict | None = field(default=None, repr=False)   # an older job file for a changed video, until saved
    load_error: str = ""                 # the job file can't be used (damaged, or another video's): never written

    def __post_init__(self):
        self.video = Path(self.video).absolute()
        self.out_dir = Path(self.out_dir).absolute()

    @property
    def id(self) -> str:
        return hashlib.sha1(str(self.video.resolve()).lower().encode()).hexdigest()[:10]

    @property
    def dedicated(self) -> bool:
        """The output folder is a folder of its own inside the video's folder (the default "captioned")."""
        try:
            return self.out_dir.resolve().parent == self.video.parent.resolve()
        except OSError:
            return False

    @property
    def name(self) -> str:
        """File name (without extension) of everything made for this video. In a shared folder (the video's own
        folder, or one full path for all videos) it ends in _captioned, so it can never replace a source video."""
        if self.job_path is not None:
            return self.job_path.name[:-len(".oncue.json")] if self.job_path.name.lower().endswith(".oncue.json") \
                else self.job_path.stem
        return self.video.stem if self.dedicated else f"{self.video.stem}_captioned"

    @property
    def job_file(self) -> Path:
        return self.job_path if self.job_path is not None else self.out_dir / f"{self.name}.oncue.json"

    @property
    def output(self) -> Path:
        return self.out_dir / f"{self.name}.mp4"

    @property
    def srt_path(self) -> Path:
        return self.out_dir / f"{self.name}.srt"

    @property
    def sheet_path(self) -> Path:
        return self.out_dir / f"{self.name}_check.jpg"

    def script(self) -> str | None:
        if self.script_text and self.script_text.strip():
            return self.script_text
        if self.script_path:
            return scriptmod.read(Path(self.script_path))
        return None

    def captions(self) -> list[Caption]:
        return [Caption.from_dict(d) for d in self.data.get("captions") or []]

    def summary(self) -> dict:
        d = self.data
        from_burn = burned_is_current
        chk = d.get("check") or {}
        return {"id": self.id, "video": str(self.video), "name": self.video.name, "status": self.status,
                "step": self.step, "pct": round(self.pct, 3), "message": self.message, "error": self.error,
                "mode": d.get("mode") or self.mode,
                "has_script": bool((self.script_text or "").strip()) or bool(self.script_path),
                "captions": len(d.get("captions") or []), "ok": chk.get("ok"),
                "errors": len(chk.get("errors") or []), "flags": len(chk.get("flags") or []),
                "output": (d.get("outputs") or {}).get("video"), "output_current": from_burn(self),
                "srt": (d.get("outputs") or {}).get("srt"),
                "job_file": str(self.job_file), "edited": bool(d.get("edited")), "stamp": str(self.stamp),
                "duration": (d.get("source") or {}).get("duration")}


# ----------------------------------------------------------------------------- job files
def words_key(job: Job, mode: str, settings: dict) -> str:
    info = job.info
    s = job.script() or ""
    raw = json.dumps([info.size, info.mtime, mode, s.strip(), settings.get("language"),   # not the path: moving a
                      settings.get("aligner"), settings.get("song_vocals") if mode == "song" else None])  # folder is free
    return hashlib.sha1(raw.encode()).hexdigest()[:16]


def captions_hash(caps: list[dict]) -> str:
    raw = json.dumps([[c.get("text"), round(float(c.get("start", 0)), 3), round(float(c.get("end", 0)), 3)]
                      for c in caps])
    return hashlib.sha1(raw.encode()).hexdigest()[:16]


def _stamp(job: Job) -> int:
    try:
        return job.job_file.stat().st_mtime_ns
    except OSError:
        return 0


def file_sig(path) -> str:
    try:
        st = Path(path).stat()
        return f"{st.st_size}:{st.st_mtime_ns}"
    except OSError:
        return ""


def _owner_conflict(job: Job, d: dict) -> str | None:
    """The job file belongs to a different video that still exists (two videos with the same name sharing one output
    folder: ad1.mov next to ad1.mp4, or clip.mp4 from two folders in one shared folder). A copied or moved project
    (same name, same file) is not a conflict."""
    rec = d.get("video")
    if not rec or _same_file(rec, job.video):
        return None
    other = Path(rec)
    try:
        if not other.is_file():
            return None                                   # moved or renamed: the job file is free
        if other.name.lower() == job.video.name.lower() and other.stat().st_size == job.video.stat().st_size:
            return None                                   # a copy of the same video
    except OSError:
        return None
    return str(other)


def load_job(job: Job) -> Job:
    """Probe the video and read its job file (if it belongs to this exact video)."""
    job.info = media.probe(job.video)
    job.data = {}
    job.stamp = _stamp(job)
    job.needs_check = False
    job.replaced = None
    d = None
    job.load_error = ""
    if job.job_file.is_file():
        try:
            d = json.loads(job.job_file.read_text(encoding="utf-8"))
            if not isinstance(d, dict):
                raise ValueError("not a JSON object")
        except (OSError, ValueError) as e:
            job.load_error = f"{job.job_file} can't be read ({e}): fix it, or delete it to start this video again"
            raise MediaError(job.load_error) from None
    if d is not None:
        other = _owner_conflict(job, d)
        if other:
            job.load_error = (f"{job.job_file.name} belongs to another video with the same name ({other}): two "
                              "videos with the same name can't share an output folder, so rename one of them")
            raise MediaError(job.load_error)
        src = d.get("source") or {}
        if d.get("oncue") == JOB_VERSION and src.get("size") == job.info.size and abs(
                float(src.get("mtime", 0)) - job.info.mtime) < 2:
            job.data = d
            caps = d.get("captions") or []
            if caps and d.get("captions_hash") and captions_hash(caps) != d["captions_hash"]:
                d["edited"] = True                      # changed by hand (or by Claude) in the job file: keep as is,
                for c in caps:                          # and check it again before showing or burning it
                    c["edited"] = True
                job.needs_check = True
            if job.mode == "auto" and d.get("mode_choice") in ("speech", "song"):
                job.mode = d["mode_choice"]
        elif d.get("edited") and d.get("captions"):     # the video was changed (re-exported): its old, edited
            job.replaced = d                            # captions are kept in a copy when the job file is replaced
    if job.script_text is None and job.script_path is None:          # nothing given this time:
        stored, src = job.data.get("script"), job.data.get("script_source")   # typed text, then the file
        found = scriptmod.find_for(job.video)
        if job.script_source == "none" or src == "none":              # cleared in the app: the file there then is
            cleared = (job.data.get("script_cleared") or {}).get("sig")  # ignored, a new or changed one is used
            if found and file_sig(found) != cleared:
                job.script_path, job.script_source = str(found), "file"
            else:
                job.script_source = "none"
        elif stored and src == "typed":
            job.script_text, job.script_source = stored, "typed"
        elif found:
            job.script_path, job.script_source = str(found), "file"
        elif stored:
            job.script_text, job.script_source = stored, src or "typed"
    return job


def reload_if_changed(job: Job) -> bool:
    """Read the job file again if something else changed it (Claude or a person editing it while the app is open),
    so an edit made in the app never silently undoes theirs."""
    if job.info is not None and _stamp(job) == job.stamp:
        return False
    load_job(job)
    return True


def _backup_edits(job: Job, captions: list) -> str:
    backup = job.out_dir / f"{job.name}.edits-{time.strftime('%Y%m%d-%H%M%S')}.json"
    config.atomic_write(backup, json.dumps({"video": str(job.video), "captions": captions}, indent=1,
                                           ensure_ascii=False))
    return str(backup)


def save_job(job: Job) -> None:
    with job.lock:
        if job.load_error:                              # a damaged or foreign job file is left for a person to fix
            return
        if job.replaced is not None:                    # never drop someone's edits without a copy
            job.data["dropped_edits"] = _backup_edits(job, job.replaced.get("captions") or [])
            job.replaced = None
        job.data["oncue"] = JOB_VERSION
        job.data["video"] = str(job.video)
        job.data["source"] = job.info.to_dict() if job.info else job.data.get("source", {})
        job.data["mode_choice"] = job.mode
        job.data["script"] = job.script()
        job.data["script_source"] = job.script_source
        job.data["captions_hash"] = captions_hash(job.data.get("captions") or [])
        job.data["updated"] = time.strftime("%Y-%m-%d %H:%M:%S")
        job.out_dir.mkdir(parents=True, exist_ok=True)
        config.atomic_write(job.job_file, json.dumps(job.data, indent=1, ensure_ascii=False))
        job.stamp = _stamp(job)


def resolve_mode(job: Job) -> str:
    """speech unless told otherwise; with lyrics/script and no choice made, it's a song (the usual case)."""
    if job.mode in ("speech", "song"):
        return job.mode
    return "song" if job.script() else "speech"


# ----------------------------------------------------------------------------- the steps
def needs_words(job: Job, settings: dict, force: bool = False) -> bool:
    mode = resolve_mode(job)
    return force or job.data.get("words_key") != words_key(job, mode, settings) or job.data.get("words") is None


def _lines(job: Job, mode: str):
    lines = scriptmod.parse(job.script()) if job.script() else None
    if mode == "song" and not lines:
        raise ValueError("song mode needs the lyrics: add them in the app, or put clip.txt next to the video")
    return lines


def words_voice(job: Job, engine, progress=None):
    """Song, step 1: the voice separated from the music (kept on disk, so a re-run is instant)."""
    from . import words as wmod
    _lines(job, "song")
    t0 = time.time()
    voice = wmod.separated_voice(engine, job.info, progress=progress, cache_dir=config.CACHE_DIR)
    job.data.setdefault("times", {})["voice"] = round(time.time() - t0, 2)
    return voice


def words_hear(job: Job, engine, progress=None):
    """Speech, step 1: the audio and what Parakeet heard."""
    from . import words as wmod
    t0 = time.time()
    samples = media.audio(job.info, 16000, 1)
    heard = wmod.hear(engine, samples, progress)
    job.data.setdefault("times", {})["listen"] = round(time.time() - t0, 2)
    return samples, heard


def words_finish(job: Job, engine, settings: dict, prepared, progress=None) -> None:
    """Last step (both modes): every word pinned to its exact start and end, saved in the job."""
    from . import words as wmod
    mode = resolve_mode(job)
    t0 = time.time()
    lines = _lines(job, mode)
    if mode == "song":
        words, meta = wmod.align_lyrics(engine, prepared, lines, progress=progress,
                                        separated=bool(settings.get("song_vocals", True)))
        meta["mode"] = "song"
        meta["voice"] = "separated" if settings.get("song_vocals", True) else "mix"
    else:
        samples, heard = prepared
        words, meta = wmod.pin(engine, samples, heard, lines, progress)
    with job.lock:
        if job.data.get("edited") and job.data.get("captions"):      # new words, new captions: keep the old edits
            job.data["dropped_edits"] = _backup_edits(job, job.data["captions"])
        elif not job.replaced:
            job.data.pop("dropped_edits", None)
        job.data.update({"mode": mode, "words": words, "words_key": words_key(job, mode, settings), "word_stats": meta,
                         "engine": engine.describe()})
        job.data.pop("captions", None)
        job.data["edited"] = False
        t = job.data.setdefault("times", {})
        t["words"] = round(time.time() - t0 + t.pop("voice", 0) + t.pop("listen", 0), 2)


def step_words(job: Job, engine, settings: dict, force: bool = False, progress=None) -> None:
    """All word steps for one video (the batch runner does them in phases instead)."""
    if not needs_words(job, settings, force):
        return
    progress = progress or (lambda f, m: None)
    if resolve_mode(job) == "song":
        if settings.get("song_vocals", True):
            prepared = words_voice(job, engine, lambda f, m: progress(0.45 * f, m))
        else:
            prepared = media.audio(job.info, 16000, 1)
        words_finish(job, engine, settings, prepared, lambda f, m: progress(0.45 + 0.55 * f, m))
    else:
        prepared = words_hear(job, engine, lambda f, m: progress(0.5 * f, m))
        words_finish(job, engine, settings, prepared, lambda f, m: progress(0.5 + 0.5 * f, m))


def settings_key(settings: dict, info: VideoInfo) -> str:
    keys = ["max_words", "banned", "strip", "case", "replace", "keep_together", "min_gap", "pause_split", "tail",
            "font", "font_size", "text_color", "stroke", "stroke_color", "shadow", "shadow_offset", "shadow_blur",
            "shadow_color", "min_scale", "box", "side_margin", "line_gap"]
    raw = json.dumps([{k: settings.get(k) for k in keys}, info.width, info.height], sort_keys=True)
    return hashlib.sha1(raw.encode()).hexdigest()[:16]


def step_captions(job: Job, settings: dict, rebuild: bool = False) -> capmod.Layout:
    """Build (or re-check) the captions. Edited captions are kept unless rebuild=True."""
    t0 = time.time()
    info = job.info
    lay = capmod.layout_for(info.width, info.height, settings)
    key = settings_key(settings, info)
    with job.lock:
        keep = job.data.get("edited") and job.data.get("captions") and not rebuild
        if keep:
            caps = job.captions()
            pieces = textmod.clean_words(job.data.get("words") or [], settings).pieces
            for c in caps:
                if c.edited:
                    c.text = textmod.tidy(c.text, settings) or c.text
            capmod.set_times(caps, pieces, settings, info.duration)
            for c in caps:
                capmod.fit(c, lay, settings)
            capmod.check_timing(caps, settings, pieces)
            notes = job.data.get("text_notes") or []
        else:
            caps, pieces, notes = capmod.build(job.data.get("words") or [], settings, lay, info.duration)
            job.data["edited"] = False
        job.data["captions"] = [c.to_dict() for c in caps]
        job.data["text_notes"] = notes
        job.data["settings_key"] = key
        job.data["layout"] = lay.frame.to_dict()
        chk = capmod.summary(caps)
        chk["notes"] = notes
        job.data["check"] = chk
        job.data.setdefault("times", {})["captions"] = round(time.time() - t0, 2)
    return lay


def step_files(job: Job, settings: dict, lay: capmod.Layout, sheet: bool | None = None) -> None:
    caps = job.captions()
    outs = job.data.setdefault("outputs", {})
    if settings.get("write_srt", True):
        job.out_dir.mkdir(parents=True, exist_ok=True)
        config.atomic_write(job.srt_path, export.srt(caps))
        outs["srt"] = str(job.srt_path)
    chk = job.data.get("check") or {}
    if sheet or (sheet is None and (chk.get("errors") or chk.get("flags"))):
        export.contact_sheet(job.info, caps, lay, job.sheet_path)
        outs["sheet"] = str(job.sheet_path)
    else:
        outs.pop("sheet", None)                          # an older sheet no longer matches these captions


def step_burn(job: Job, settings: dict, lay: capmod.Layout, progress=None, cancel=None, force=False) -> dict:
    from . import burn as burnmod
    caps = job.captions()
    chk = job.data.get("check") or {}
    if chk.get("errors") and not force:
        raise ValueError(f"{len(chk['errors'])} caption(s) break a rule (see the job file); fix them or burn with --force")
    if _same_file(job.output, job.video):
        raise ValueError(f"the captioned copy would replace the video itself ({job.output}): choose another out_dir")
    res = burnmod.burn(job.info, caps, lay, job.output, encoder=settings.get("encoder", "auto"),
                       quality=settings.get("quality", "high"), progress=progress, cancel=cancel,
                       workroot=config.CACHE_DIR)
    with job.lock:
        job.data.setdefault("outputs", {})["video"] = res["output"]
        job.data["burn"] = {k: res[k] for k in ("encoder", "seconds", "size", "notes")}
        job.data["burn"]["captions_hash"] = captions_hash(job.data.get("captions") or [])
        job.data["burn"]["settings_key"] = job.data.get("settings_key")
        job.data.pop("verify", None)
        job.data.setdefault("times", {})["burn"] = res["seconds"]
    return res


# ----------------------------------------------------------------------------- batches
def auto_parallel(settings: dict) -> int:
    n = int(settings.get("parallel") or 0)
    if n > 0:
        return n
    try:
        kind = media.pick_encoder(settings.get("encoder", "auto"))
    except MediaError:
        kind = "x264"
    if kind in media.HARDWARE:
        return 3
    import os
    return 2 if (os.cpu_count() or 4) >= 12 else 1


class Runner:
    """Runs jobs: timing one video while earlier ones burn. Reports through on_update(job)."""

    def __init__(self, settings: dict | None = None, log: Callable[[str], None] = lambda m: None,
                 on_update: Callable[[Job], None] = lambda j: None, engine=None):
        from .words import Engine
        self.settings = settings or config.load_settings()
        self.log = log
        self.on_update = on_update
        self.engine = engine or Engine(self.settings, log)
        self.cancel_event = threading.Event()
        self._pool: ThreadPoolExecutor | None = None

    def _set(self, job: Job, **kw) -> None:
        with job.lock:
            for k, v in kw.items():
                setattr(job, k, v)
        self.on_update(job)

    def _check_cancel(self):
        if self.cancel_event.is_set():
            raise Cancelled()

    def run(self, jobs: list[Job], burn: bool = True, force_words: bool = False, rebuild: bool = False,
            sheet: bool | None = None, verify: bool = False, force: bool = False, reburn: bool = False) -> list[dict]:
        """Phases, so the speech models load once and (on a small GPU) take turns:
        videos already timed go straight to captions and burning; then songs get their voice separated; then speech
        is listened to; then every remaining video gets its words pinned, its captions made, and starts burning
        while the next one is pinned."""
        self.cancel_event.clear()
        self._opts = {"burn": burn, "verify": verify, "force": force, "rebuild": rebuild, "sheet": sheet,
                      "reburn": reburn}
        workers = auto_parallel(self.settings) if burn else 1
        self._pool = ThreadPoolExecutor(max_workers=workers, thread_name_prefix="burn")
        self._futures: list[Future] = []
        songs, talks, todo = [], [], []
        try:
            for job in jobs:                                    # 0. read every video; timed ones go ahead
                if self.cancel_event.is_set():
                    self._set(job, status="cancelled", message="Cancelled")
                    continue
                try:
                    self._set(job, status="working", step="words", pct=0.0, message="Reading the video", error="")
                    with job.lock:
                        load_job(job)
                    if needs_words(job, self.settings, force_words):
                        mode = resolve_mode(job)
                        _lines(job, mode)                       # a song without lyrics fails here, early
                        (songs if mode == "song" else talks).append(job)
                        todo.append(job)
                        self._set(job, message="Waiting for the speech models")
                    else:
                        self._captions_then_burn(job)
                except Exception as e:                          # noqa: BLE001 - one bad video never stops the batch
                    self._fail(job, e)
            prepared: dict[str, object] = {}
            low = self.engine.low_memory_gpu()
            for job in songs:                                   # 1. songs: the voice alone
                if not self.settings.get("song_vocals", True):
                    prepared[job.id] = media.audio(job.info, 16000, 1)
                    continue
                prepared[job.id] = self._phase(job, "Separating the voice", lambda j, p: words_voice(j, self.engine, p))
            if low:
                self.engine.release_separator()
            for job in talks:                                   # 2. speech: what was said
                prepared[job.id] = self._phase(job, "Listening", lambda j, p: words_hear(j, self.engine, p))
            if low:
                self.engine.release_asr()
            for job in todo:                                    # 3. exact word times, captions, burn
                ready = prepared.pop(job.id, None)
                if ready is None or job.status in ("error", "cancelled"):
                    continue
                if self._phase(job, "Timing words",
                               lambda j, p: words_finish(j, self.engine, self.settings, ready, p) or True):
                    self._captions_then_burn(job)
            for fut in self._futures:
                fut.result()
        finally:
            self._pool.shutdown(wait=True)
            self._pool = None
        return [result(j) for j in jobs]

    def _phase(self, job: Job, label: str, fn):
        """One step for one job, with progress and error handling; returns its result (None if it failed)."""
        if job.status in ("error", "cancelled"):
            return None
        try:
            self._check_cancel()
            self._set(job, status="working", step="words", pct=0.0, message=label)

            def prog(f, m):
                self._check_cancel()
                self._set(job, pct=f, message=m or label)
            return fn(job, prog)
        except Cancelled:
            self._set(job, status="cancelled", message="Cancelled")
        except Exception as e:                                  # noqa: BLE001
            self._fail(job, e)
        return None

    def _captions_then_burn(self, job: Job) -> None:
        o = self._opts
        try:
            self._set(job, status="working", step="captions", pct=0.0, message="Making captions")
            lay = step_captions(job, self.settings, rebuild=o["rebuild"])
            step_files(job, self.settings, lay, sheet=o["sheet"])
            save_job(job)
            self._set(job, pct=1.0, message=f"{len(job.data['captions'])} captions")
        except Exception as e:                                  # noqa: BLE001
            self._fail(job, e)
            return
        if not o["burn"]:
            self._finish(job)
            return
        if not job.data.get("captions"):                        # nothing was said: nothing to burn
            save_job(job)
            self._set(job, status="done", step="", pct=1.0, message="No speech found: nothing to burn")
            return
        if (job.data.get("check") or {}).get("errors") and not o["force"]:
            self._set(job, status="needs_fix", step="captions", pct=1.0,
                      message="Some captions break a rule: fix them, then burn")
            return
        out = (job.data.get("outputs") or {}).get("video")
        if not o["reburn"] and burned_is_current(job) and out and Path(out).is_file():
            self._finish(job)                                   # nothing changed since the last burn
            return
        self._set(job, status="working", step="burn", pct=0.0, message="Waiting to burn")
        self._futures.append(self._pool.submit(self._burn, job, lay, o["verify"], o["force"]))

    def _burn(self, job: Job, lay: capmod.Layout, verify: bool, force: bool) -> None:
        try:
            self._check_cancel()
            self._set(job, step="burn", pct=0.0, message="Burning")
            res = step_burn(job, self.settings, lay, progress=lambda f, m: self._set(job, pct=f, message=m),
                            cancel=self.cancel_event.is_set, force=force)
            if verify:
                from .verify import verify as vf
                self._set(job, message="Checking every frame")
                job.data["verify"] = vf(job.info, res["output"], job.captions(), lay)
            self._finish(job)
        except Exception as e:                           # noqa: BLE001
            if self.cancel_event.is_set():
                self._set(job, status="cancelled", message="Cancelled")
            else:
                self._fail(job, e)

    def _finish(self, job: Job) -> None:
        save_job(job)
        chk = job.data.get("check") or {}
        vf = frames_failed(job)
        status = "done" if chk.get("ok", True) and not vf else "needs_fix"
        n = len(job.data.get("captions") or [])
        msg = f"{n} captions" + (f", {len(chk.get('flags') or [])} to look at" if chk.get("flags") else "")
        if vf:
            msg = f"The frame check failed: {vf.get('reason') or str(vf.get('wrong_frames')) + ' frame(s) wrong'}"
        self._set(job, status=status, step="", pct=1.0, message=msg)

    def _fail(self, job: Job, e: Exception) -> None:
        msg = str(e) or e.__class__.__name__
        if not isinstance(e, (MediaError, ValueError, RuntimeError)):
            msg = f"{e.__class__.__name__}: {msg}"
            self.log(traceback.format_exc())
        self._set(job, status="error", error=msg[:500], message="Failed")
        try:
            if job.info is not None:
                save_job(job)
        except Exception:                                # noqa: BLE001
            pass

    def cancel(self) -> None:
        self.cancel_event.set()


def result(job: Job) -> dict:
    """What a person or Claude needs to know about a finished job."""
    d = job.data
    chk = d.get("check") or {}
    out = {"video": str(job.video), "status": job.status, "mode": d.get("mode") or resolve_mode(job),
           "captions": len(d.get("captions") or []), "burned": burned_is_current(job), "job_file": str(job.job_file)}
    outs = d.get("outputs") or {}
    fresh = burned_is_current(job)
    for k in ("video", "srt", "sheet"):
        if outs.get(k):
            out["output" if k == "video" else k] = outs[k]
    if outs.get("video") and not fresh:
        out.pop("output", None)
        out["output_outdated"] = outs["video"]
        out.setdefault("next", "captions changed since the last burn: run  oncue burn  again")
    if job.error:
        out["error"] = job.error
    if chk.get("errors"):
        out["problems"] = chk["errors"]
    if chk.get("flags"):
        out["to_look_at"] = chk["flags"]
    notes = list(chk.get("notes") or [])
    ws = d.get("word_stats") or {}
    if job.status == "done" and not d.get("captions"):
        notes.append({"kind": "no speech found: nothing was burned"})
    if ws.get("script"):
        sc = ws["script"]
        if sc.get("not_said"):
            notes.append({"kind": "script words not heard", "words": sc["not_said"][:15]})
    if ws.get("unsure"):
        notes.append({"kind": "song words placed with low certainty", "count": ws["unsure"]})
    if ws.get("stretched_lines"):
        notes.append({"kind": "lyric lines spread out to fit the singing (the lyrics may differ from the song there)",
                      "lines": [{k: x[k] for k in ("line", "text", "start", "end")} for x in ws["stretched_lines"]]})
    if ws.get("singing_without_lyrics"):
        notes.append({"kind": "singing with no lyrics placed (lines missing from the lyrics?)",
                      "seconds": ws["singing_without_lyrics"]})
    if d.get("dropped_edits"):
        notes.append({"kind": "caption edits replaced: the words were timed again (the video, the lyrics or script, "
                              "language, aligner or voice setting changed, or --redo-words); the edited captions were "
                              "saved", "file": d["dropped_edits"]})
    if (d.get("burn") or {}).get("notes"):
        notes += d["burn"]["notes"]
    if notes:
        out["notes"] = notes
    if d.get("verify") and fresh:
        out["frame_check"] = {k: d["verify"][k] for k in ("ok", "frames", "wrong_frames", "reason")
                              if k in d["verify"]}
    if d.get("times"):
        out["seconds"] = d["times"]
    return out


def frames_failed(job: Job) -> dict | None:
    """The frame check of the current burned video, if it failed (an older burn's check doesn't count)."""
    vf = job.data.get("verify") or {}
    return vf if vf and not vf.get("ok", True) and burned_is_current(job) else None


def status_of(job: Job) -> str:
    """done, or needs_fix when a caption breaks a rule or the burned video failed its frame check."""
    return "done" if (job.data.get("check") or {}).get("ok", True) and not frames_failed(job) else "needs_fix"


def _same_file(a: Path, b: Path) -> bool:
    try:
        return Path(a).resolve() == Path(b).resolve()
    except OSError:
        return False


def burned_is_current(job: Job) -> bool:
    """Does the burned video show the captions as they are now (same words, times and look), and is it still there,
    where this job puts it, as OnCue wrote it?"""
    d = job.data
    b = d.get("burn") or {}
    out = (d.get("outputs") or {}).get("video")
    if not out or b.get("captions_hash") != captions_hash(d.get("captions") or []) \
            or b.get("settings_key", d.get("settings_key")) != d.get("settings_key"):
        return False
    p = Path(out)
    if not p.is_absolute():                              # written by a command run with a relative path
        p = job.out_dir / p.name
    try:
        size = p.stat().st_size
    except OSError:
        return False
    return _same_file(p, job.output) and (not b.get("size") or size == b["size"])


def check_names(jobs: list[Job], others: list[Job] = ()) -> None:
    """Two videos must never write to the same files (the same name in one output folder: ad1.mov and ad1.mp4, or
    clip.mp4 from two folders sent to one shared folder)."""
    seen = {str(j.output.resolve()).lower(): j for j in others}
    for j in jobs:
        key = str(j.output.resolve()).lower()
        if key in seen and not _same_file(seen[key].video, j.video):
            hint = "" if j.dedicated else ", or use the default output folder (out_dir = captioned)"
            raise MediaError(f"{seen[key].video.name} and {j.video.name} would both be saved as {j.output}: rename "
                             f"one of them{hint}")
        seen[key] = j


def make_jobs(paths: list[str], settings: dict, mode: str = "auto", script: str | None = None,
              script_file: str | None = None, problems: list[dict] | None = None) -> list[Job]:
    vids = find_videos(paths, problems)
    jobs = []
    for v in vids:
        j = Job(video=v, out_dir=out_dir_for(v, settings), mode=mode)
        if script is not None:
            j.script_text, j.script_source = script, "typed"
        if script_file:
            j.script_path, j.script_source = script_file, "file"
        jobs.append(j)
    check_names(jobs)
    return jobs
