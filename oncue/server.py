"""The OnCue app: a local web page (http://127.0.0.1:8003) over the same engine the command line uses.

Add videos (they stay where they are), paste lyrics for songs, press Caption. Each video shows a live preview with the
exact caption pictures that will be burned, the safe box, and every caption with its times; fix anything by clicking
it, then burn. Work runs in one background worker, so the speech models load once and stay ready.
"""
from __future__ import annotations

import hashlib
import io
import json
import mimetypes
import os
import queue
import re
import subprocess
import sys
import threading
import time
import uuid
import webbrowser
from collections import OrderedDict
from pathlib import Path
from urllib.parse import unquote, urlparse

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import FileResponse, HTMLResponse, PlainTextResponse, Response, StreamingResponse
from starlette.concurrency import run_in_threadpool

from . import __version__, captions as capmod, config, edit, media, pipeline, text as textmod
from .pipeline import Job

QUEUE_FILE = config.DATA_DIR / "queue.json"
UPLOADS = config.DATA_DIR / "uploads"
LOCAL_HOSTS = {"127.0.0.1", "localhost", "::1"}
PART = 4 * 1024 * 1024                  # a video is served in parts of at most this many bytes


class State:
    def __init__(self):
        self.settings = config.load_settings()
        self.jobs: "OrderedDict[str, Job]" = OrderedDict()
        self.lock = threading.RLock()
        self.tasks: "queue.Queue[tuple]" = queue.Queue()
        self.runner: pipeline.Runner | None = None
        self.current: list[str] = []
        self.log: list[str] = []
        self.last_seen = time.time()
        self.version = 0                         # bumps on every change the page should redraw for
        self._load_queue()
        threading.Thread(target=self._work, daemon=True, name="oncue-worker").start()

    # ---- the list of videos
    def _load_queue(self) -> None:
        try:
            items = json.loads(QUEUE_FILE.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            items = []
        for it in items:
            v = Path(it.get("video", ""))
            if not v.is_file():
                continue
            job = Job(video=v, out_dir=pipeline.out_dir_for(v, self.settings), mode=it.get("mode", "auto"))
            if it.get("script_text"):
                job.script_text, job.script_source = it["script_text"], "typed"
            try:
                pipeline.load_job(job)
                job.status = self._resting_status(job)
            except Exception as e:                           # noqa: BLE001
                job.status, job.error = "error", str(e)
            self.jobs[job.id] = job

    def save_queue(self) -> None:
        items = []
        for j in self.jobs.values():
            it = {"video": str(j.video), "mode": j.mode}
            if j.script_source == "typed" and j.script_text:
                it["script_text"] = j.script_text
            items.append(it)
        config.atomic_write(QUEUE_FILE, json.dumps(items, indent=1, ensure_ascii=False))

    @staticmethod
    def _resting_status(job: Job) -> str:
        d = job.data
        if not d.get("captions"):
            return "waiting"
        if pipeline.status_of(job) == "needs_fix":
            return "needs_fix"
        return "done" if pipeline.burned_is_current(job) else "ready"

    def add(self, paths: list[str]) -> list[Job]:
        vids = pipeline.find_videos(paths)
        with self.lock:
            new, ids = [], set(self.jobs)
            for v in vids:
                job = Job(video=v, out_dir=pipeline.out_dir_for(v, self.settings))
                if job.id not in ids:
                    new.append(job)
                    ids.add(job.id)
            pipeline.check_names(new, list(self.jobs.values()))      # two videos never share output files
        for job in new:
            try:
                pipeline.load_job(job)
                job.status = self._resting_status(job)
            except Exception as e:                           # noqa: BLE001
                job.status, job.error = "error", str(e)
            with self.lock:
                self.jobs[job.id] = job
        self.save_queue()
        self.touch()
        return new

    def refresh_from_disk(self) -> None:
        """Pick up job files changed outside the app (Claude editing captions while the app is open), and check
        them with every rule before showing them."""
        for j in list(self.jobs.values()):
            if j.status in ("working", "queued"):
                continue
            try:
                with j.lock:
                    if pipeline.reload_if_changed(j):
                        self.recheck(j)
                        j.error = ""
                        j.status = self._resting_status(j)
                        self.touch()
            except Exception as e:                           # noqa: BLE001 - e.g. a damaged job file: shown
                if j.error != str(e):
                    j.status, j.error = "error", str(e)
                    self.touch()

    def recheck(self, j: Job) -> None:
        """Captions changed by hand in the job file: clean and check them (rules, box, timing) and save."""
        if j.needs_check and j.data.get("words") is not None and j.data.get("captions"):
            lay = pipeline.step_captions(j, self.settings)
            pipeline.step_files(j, self.settings, lay, sheet=False)
            pipeline.save_job(j)
        j.needs_check = False

    def job(self, jid: str) -> Job:
        j = self.jobs.get(jid)
        if j is None:
            raise HTTPException(404, "no such video in the list")
        return j

    def touch(self) -> None:
        self.version += 1

    # ---- the worker
    def enqueue(self, ids: list[str], **opts) -> None:
        jobs = [self.job(i) for i in ids]
        for j in jobs:
            if j.status == "working":
                continue
            j.status, j.message, j.error, j.pct = "queued", "Waiting", "", 0.0
        self.tasks.put(([j.id for j in jobs], opts))
        self.touch()

    def _update(self, job: Job) -> None:
        self.touch()

    def _log(self, msg: str) -> None:
        self.log = (self.log + [time.strftime("%H:%M:%S ") + msg])[-200:]
        self.touch()

    def _work(self) -> None:
        while True:
            ids, opts = self.tasks.get()
            jobs = [self.jobs[i] for i in ids if i in self.jobs and self.jobs[i].status == "queued"]
            if not jobs:
                continue
            if self.runner is None:
                self.runner = pipeline.Runner(self.settings, log=self._log, on_update=self._update)
            self.runner.settings = self.settings
            self.runner.engine.settings = self.settings
            self.current = [j.id for j in jobs]
            try:
                self.runner.run(jobs, **opts)
            except Exception as e:                           # noqa: BLE001
                self._log(f"batch stopped: {e}")
            finally:
                self.current = []
                for j in jobs:
                    if j.status == "queued":
                        j.status = self._resting_status(j)
                    elif j.status in ("done",) and not pipeline.burned_is_current(j):
                        j.status = self._resting_status(j)
                self.touch()

    def cancel(self) -> None:
        while not self.tasks.empty():
            try:
                ids, _ = self.tasks.get_nowait()
                for i in ids:
                    if i in self.jobs and self.jobs[i].status == "queued":
                        self.jobs[i].status = self._resting_status(self.jobs[i])
            except queue.Empty:
                break
        if self.runner:
            self.runner.cancel()
        self.touch()

    def apply_settings(self, values: dict) -> dict:
        old = self.settings
        merged = {**old, **config.validate(values)}
        if merged.get("out_dir") != old.get("out_dir"):        # a new output folder must not make videos collide
            moved = [Job(video=j.video, out_dir=pipeline.out_dir_for(j.video, merged)) for j in self.jobs.values()]
            try:
                pipeline.check_names(moved)
            except media.MediaError as e:
                raise ValueError(str(e)) from None
        self.settings = config.save_settings(values)
        if self.runner and any(old.get(k) != self.settings.get(k) for k in ("language", "device", "aligner")):
            self.runner.engine.release()
        for j in self.jobs.values():
            j.out_dir = pipeline.out_dir_for(j.video, self.settings) if j.status != "working" else j.out_dir
        self.touch()
        return self.settings


STATE: State | None = None
app = FastAPI(title="OnCue", docs_url=None, redoc_url=None)


def st() -> State:
    global STATE
    if STATE is None:
        STATE = State()
    return STATE


def _host(value: str) -> str:
    value = (value or "").strip().lower()
    if value.startswith("["):                                # [::1]:8003
        return value[1:value.find("]")] if "]" in value else value
    return value.rsplit(":", 1)[0] if value.count(":") == 1 else value


@app.middleware("http")
async def guard(request: Request, call_next):
    """Only this computer's own pages may use OnCue: another website open in the browser must not be able to start
    work, change settings or open files (a request from one carries its Origin, or "cross-site")."""
    if STATE is not None:
        STATE.last_seen = time.time()
    if _host(request.headers.get("host", "")) not in LOCAL_HOSTS:
        return PlainTextResponse("OnCue only answers on this computer (http://127.0.0.1)", status_code=403)
    if request.method not in ("GET", "HEAD", "OPTIONS"):
        origin = request.headers.get("origin")
        if (origin and urlparse(origin).hostname not in LOCAL_HOSTS) or \
                request.headers.get("sec-fetch-site") == "cross-site":
            return PlainTextResponse("blocked: a request from another website", status_code=403)
    return await call_next(request)


# ----------------------------------------------------------------------------- pages
@app.get("/", response_class=HTMLResponse)
def index():
    return HTMLResponse((config.WEB_DIR / "index.html").read_text(encoding="utf-8"),
                        headers={"Cache-Control": "no-store"})


@app.get("/static/{name}")
def static(name: str):
    p = (config.WEB_DIR / name).resolve()
    if p.parent != config.WEB_DIR.resolve() or not p.is_file():
        raise HTTPException(404)
    return FileResponse(p, headers={"Cache-Control": "no-store"})


# ----------------------------------------------------------------------------- state
@app.get("/api/state")
def state():
    s = st()
    s.refresh_from_disk()
    with s.lock:
        jobs = [j.summary() for j in s.jobs.values()]
    eng = s.runner.engine.describe() if s.runner else {}
    return {"version": __version__, "rev": s.version, "busy": bool(s.current) or not s.tasks.empty(),
            "current": s.current, "jobs": jobs, "engine": eng, "log": s.log[-30:]}


@app.get("/api/settings")
def get_settings():
    from . import render
    s = st()
    return {"settings": s.settings, "defaults": config.DEFAULTS, "fonts": render.font_choices(),
            "guide": s.settings.get("guide") or str(config.GUIDE_IMAGE)}


@app.put("/api/settings")
async def put_settings(request: Request):
    body = await request.json()
    try:
        values = config.validate(body.get("settings") or {})
        if "font" in values:
            from . import render
            render.font_path(values["font"])
        return {"settings": st().apply_settings(values)}
    except ValueError as e:
        raise HTTPException(400, str(e)) from None


@app.post("/api/settings/reset")
async def reset_settings(request: Request):
    body = await request.json()
    s = st()
    s.settings = config.reset_settings(body.get("keys") or None)
    s.touch()
    return {"settings": s.settings}


# ----------------------------------------------------------------------------- the list
@app.post("/api/add")
async def add(request: Request):
    body = await request.json()
    try:
        added = await run_in_threadpool(st().add, [p for p in body.get("paths") or [] if str(p).strip()])
    except media.MediaError as e:
        raise HTTPException(400, str(e)) from None
    return {"added": [j.id for j in added]}


@app.post("/api/pick")
async def pick(request: Request):
    body = await request.json()
    paths = await run_in_threadpool(native_pick, bool(body.get("folder")))
    added = await run_in_threadpool(st().add, paths) if paths else []
    return {"added": [j.id for j in added], "picked": len(paths)}


@app.put("/api/upload")
async def upload(request: Request):
    """Drag-and-drop: the browser sends the file itself (no path), it is copied into OnCue's uploads folder."""
    name = Path(unquote(request.headers.get("x-filename", "video.mp4"))).name
    if Path(name).suffix.lower() not in pipeline.VIDEO_EXT:
        raise HTTPException(400, "not a video file")
    UPLOADS.mkdir(parents=True, exist_ok=True)
    tmp = UPLOADS / f".{uuid.uuid4().hex}.part"
    digest = hashlib.sha1()
    try:
        with open(tmp, "wb") as f:
            async for chunk in request.stream():
                f.write(chunk)
                digest.update(chunk)
        dest, created = await run_in_threadpool(_upload_place, tmp, name, digest.hexdigest())
    finally:
        if tmp.exists():
            tmp.unlink()
    try:
        added = await run_in_threadpool(st().add, [str(dest)])
    except media.MediaError as e:
        if created:
            dest.unlink(missing_ok=True)                     # not kept when it can't be added
        raise HTTPException(400, str(e)) from None
    return {"added": [j.id for j in added], "path": str(dest)}


def _sha1(path: Path) -> str:
    h = hashlib.sha1()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def _upload_place(tmp: Path, name: str, digest: str) -> tuple[Path, bool]:
    """Where a dropped file goes: its own name, or "name (2).mp4" when a different video of that name (any extension)
    is already there. Dropping the very same file again reuses the copy. Returns (path, newly placed)."""
    stem, ext, size = Path(name).stem, Path(name).suffix, tmp.stat().st_size
    n = 1
    while True:
        cand = stem if n == 1 else f"{stem} ({n})"
        twins = [x for x in UPLOADS.iterdir() if x.is_file() and x.stem.lower() == cand.lower()
                 and x.suffix.lower() in pipeline.VIDEO_EXT]
        same = [x for x in twins if x.stat().st_size == size and _sha1(x) == digest]
        if same:
            return same[0], False
        if not twins:
            dest = UPLOADS / f"{cand}{ext}"
            os.replace(tmp, dest)
            return dest, True
        n += 1


@app.delete("/api/jobs/{jid}")
def remove(jid: str):
    s = st()
    j = s.job(jid)
    if j.status in ("working", "queued"):
        raise HTTPException(409, "this video is being worked on")
    with s.lock:
        s.jobs.pop(jid, None)
    s.save_queue()
    s.touch()
    return {"ok": True}


@app.post("/api/jobs/{jid}/setup")
async def setup(jid: str, request: Request):
    """Mode (auto / speech / song) and typed lyrics or script."""
    body = await request.json()
    s = st()
    j = s.job(jid)
    if j.status in ("working", "queued"):
        raise HTTPException(409, "wait until this video is finished")
    await run_in_threadpool(_reload, j)
    if "mode" in body:
        if body["mode"] not in ("auto", "speech", "song"):
            raise HTTPException(400, "mode must be auto, speech or song")
        j.mode = body["mode"]
    if "script" in body:
        text = str(body["script"] or "")
        if text.strip():
            j.script_text, j.script_source = text, "typed"
            if j.script_path:
                try:
                    Path(j.script_path).write_text(text, encoding="utf-8")     # keep clip.txt in step
                except OSError:
                    pass
        else:                                            # cleared: no lyrics, even if clip.txt is there
            j.script_text, j.script_path, j.script_source = None, None, "none"
    if j.info is not None:
        await run_in_threadpool(pipeline.save_job, j)
    s.save_queue()
    s.touch()
    return {"job": j.summary()}


@app.post("/api/run")
async def run(request: Request):
    body = await request.json()
    s = st()
    ids = body.get("ids") or [j.id for j in s.jobs.values()]
    opts = {"burn": bool(body.get("burn", True)), "force_words": bool(body.get("redo_words")),
            "rebuild": bool(body.get("rebuild")), "verify": bool(body.get("verify")), "force": bool(body.get("force")),
            "reburn": bool(body.get("reburn"))}
    s.enqueue(ids, **opts)
    return {"queued": ids}


@app.post("/api/cancel")
def cancel():
    st().cancel()
    return {"ok": True}


# ----------------------------------------------------------------------------- one video
def _reload(j: Job) -> None:
    with j.lock:
        pipeline.reload_if_changed(j)


def _fresh(j: Job) -> None:
    """Re-check captions if the settings changed since they were made, or the job file was edited by hand (fast: no
    speech models involved)."""
    s = st()
    if j.status in ("working", "queued"):
        return
    if pipeline.reload_if_changed(j) or j.needs_check:
        s.recheck(j)
        j.status = s._resting_status(j)
    if j.data.get("words") is None:
        return
    if j.data.get("captions") is not None and j.data.get("settings_key") != pipeline.settings_key(s.settings, j.info):
        lay = pipeline.step_captions(j, s.settings)
        pipeline.step_files(j, s.settings, lay, sheet=False)
        pipeline.save_job(j)
        j.status = s._resting_status(j)


@app.get("/api/jobs/{jid}")
def job_detail(jid: str):
    s = st()
    j = s.job(jid)
    with j.lock:
        try:
            if j.info is None:
                pipeline.load_job(j)
            _fresh(j)
        except Exception as e:                               # noqa: BLE001
            return {"job": j.summary(), "error": str(e)}
        d = j.data
        lay = capmod.layout_for(j.info.width, j.info.height, s.settings)
        return {"job": j.summary(), "info": j.info.to_dict(), "frame": lay.frame.to_dict(),
                "captions": d.get("captions") or [], "check": d.get("check") or {},
                "words": len(d.get("words") or []), "word_stats": d.get("word_stats") or {},
                "script": j.script() or "", "script_file": j.script_path, "mode_used": d.get("mode"),
                "burn": d.get("burn"), "verify": d.get("verify"), "output_current": pipeline.burned_is_current(j),
                "browser_plays": j.info.vcodec in ("h264", "vp8", "vp9", "av1", "hevc")}


@app.post("/api/jobs/{jid}/edit")
async def job_edit(jid: str, request: Request):
    body = await request.json()
    return await run_in_threadpool(_job_edit, jid, body)


def _job_edit(jid: str, body: dict):
    s = st()
    j = s.job(jid)
    if j.status in ("working", "queued"):
        raise HTTPException(409, "wait until this video is finished")
    try:
        with j.lock:
            if pipeline.reload_if_changed(j):                # changed outside the app since the page last saw it
                s.recheck(j)
            if body.get("stamp") is not None and str(body["stamp"]) != str(j.stamp):
                raise HTTPException(409, "these captions were just changed outside the app (by Claude?): the list "
                                         "has been refreshed, please make your change again")
            op = body.get("op")
            if op == "rebuild":
                edit.apply(j, "rebuild", s.settings)
                lay = pipeline.step_captions(j, s.settings, rebuild=True)
            else:
                edit.apply(j, op, s.settings, index=int(body.get("index", -1)),
                           **{k: v for k, v in body.items() if k in ("text", "at", "start", "end")})
                lay = capmod.layout_for(j.info.width, j.info.height, s.settings)
            pipeline.step_files(j, s.settings, lay, sheet=False)
            pipeline.save_job(j)
            j.status = s._resting_status(j)
    except edit.EditError as e:
        raise HTTPException(400, str(e)) from None
    s.touch()
    return job_detail(jid)


_PNG_CACHE: "OrderedDict[str, bytes]" = OrderedDict()


@app.get("/api/jobs/{jid}/cap/{k}")
def caption_png(jid: str, k: int):
    """Caption k exactly as it will be burned: the caption strip as a transparent PNG."""
    from .burn import caption_picture
    s = st()
    j = s.job(jid)
    caps = j.captions()
    if not 0 <= k < len(caps):
        raise HTTPException(404)
    c = caps[k]
    lay = capmod.layout_for(j.info.width, j.info.height, s.settings)
    key = f"{lay.style.key()}|{j.info.width}x{j.info.height}|{lay.frame.band_top}|{c.text}|{c.scale}"
    data = _PNG_CACHE.get(key)
    if data is None:
        pic, _ = caption_picture(c, lay)
        buf = io.BytesIO()
        pic.save(buf, "PNG", compress_level=1)
        data = buf.getvalue()
        _PNG_CACHE[key] = data
        while len(_PNG_CACHE) > 600:
            _PNG_CACHE.popitem(last=False)
    return Response(data, media_type="image/png", headers={"Cache-Control": "max-age=3600"})


def _serve_part(request: Request, path: Path) -> Response:
    """A video file, served the way players ask for it: in parts (HTTP range requests), each read and closed at
    once. No file is kept open between requests, so a new burn can replace a video while it is being watched (on
    Windows an open file can't be replaced)."""
    try:
        size = path.stat().st_size
    except OSError:
        raise HTTPException(404, "file not found") from None
    kind = "video/mp4" if path.suffix.lower() in (".mp4", ".m4v") else (mimetypes.guess_type(path.name)[0]
                                                                        or "application/octet-stream")
    head = {"Accept-Ranges": "bytes", "Cache-Control": "no-store"}
    m = re.fullmatch(r"\s*bytes=(\d*)-(\d*)\s*", request.headers.get("range", ""))
    if m and (m.group(1) or m.group(2)):
        if m.group(1):
            start, end = int(m.group(1)), int(m.group(2)) if m.group(2) else size - 1
        else:                                                # the last N bytes
            start, end = max(0, size - int(m.group(2))), size - 1
        if start >= size or end < start:
            return Response(status_code=416, headers={"Content-Range": f"bytes */{size}", **head})
        end = min(end, size - 1, start + PART - 1)
        with open(path, "rb") as f:
            f.seek(start)
            data = f.read(end - start + 1)
        return Response(data, status_code=206, media_type=kind,
                        headers={"Content-Range": f"bytes {start}-{start + len(data) - 1}/{size}", **head})

    def parts():                                             # the whole file, opened and closed for every part
        pos = 0
        while pos < size:
            with open(path, "rb") as f:
                f.seek(pos)
                data = f.read(min(PART, size - pos))
            if not data:
                return
            pos += len(data)
            yield data
    return StreamingResponse(parts(), media_type=kind, headers={"Content-Length": str(size), **head})


@app.get("/api/jobs/{jid}/video")
def video(jid: str, request: Request):
    return _serve_part(request, st().job(jid).video)


@app.get("/api/jobs/{jid}/output")
def output(jid: str, request: Request):
    j = st().job(jid)
    p = (j.data.get("outputs") or {}).get("video")
    if not p or not Path(p).is_file():
        raise HTTPException(404, "not burned yet")
    return _serve_part(request, Path(p))


@app.get("/api/jobs/{jid}/sheet")
def sheet(jid: str):
    from . import export
    s = st()
    j = s.job(jid)
    lay = capmod.layout_for(j.info.width, j.info.height, s.settings)
    path = export.contact_sheet(j.info, j.captions(), lay, j.sheet_path)
    return FileResponse(path, headers={"Cache-Control": "no-store"})


@app.post("/api/open")
async def open_path(request: Request):
    body = await request.json()
    p = Path(str(body.get("path") or ""))
    if not p.exists():
        raise HTTPException(404, "not found")
    reveal(p)
    return {"ok": True}


# ----------------------------------------------------------------------------- look and placement
_BG_CACHE: dict = {}


@app.post("/api/preview")
async def preview(request: Request):
    """A sample caption with unsaved settings, over a frame of the chosen video (or a plain background)."""
    body = await request.json()
    return await run_in_threadpool(_preview, body)


def _preview(body: dict):
    from PIL import Image
    from .burn import caption_picture, paste
    from .layout import draw_guide
    s = st()
    try:
        values = {**s.settings, **config.validate(body.get("settings") or {})}
    except ValueError as e:
        raise HTTPException(400, str(e)) from None
    j = s.jobs.get(body.get("job") or "")
    w, h = (j.info.width, j.info.height) if j and j.info else (1080, 1920)
    try:
        lay = capmod.layout_for(w, h, values)
    except Exception as e:                                   # noqa: BLE001 (bad font path etc.)
        raise HTTPException(400, str(e)) from None
    text = textmod.tidy(str(body.get("text") or ""), values) or "And it actually worked"    # as it would be burned
    cap = capmod.Caption(text=text, start=0, end=1)
    capmod.fit(cap, lay, values)
    bg = _BG_CACHE.get(j.id) if j else None
    if bg is None and j and j.info:
        caps = j.captions()
        t = (caps[0].start + caps[0].end) / 2 if caps else min(1.0, j.info.duration / 2)
        try:
            bg = media.frame_at(j.video, t)
            _BG_CACHE[j.id] = bg
        except media.MediaError:
            bg = None
    if bg is None:
        bg = Image.linear_gradient("L").resize((w, h)).convert("RGB")
    frame = draw_guide(bg.resize((w, h)), lay.frame, alpha=200)
    band, _ = caption_picture(cap, lay)
    paste(frame, band, 0, lay.frame.band_top)
    top = max(0, lay.frame.band_top - int(0.12 * h))
    bottom = min(h, int(lay.frame.box_px[4] + 0.06 * h))
    crop = frame.crop((0, top, w, bottom)).convert("RGB")
    buf = io.BytesIO()
    crop.save(buf, "JPEG", quality=90)
    hdrs = {"X-Caption-Check": json.dumps({"errors": cap.errors, "flags": cap.flags, "ink": cap.ink,
                                           "limit": [round(lay.frame.x_min), round(lay.frame.x_max)]})}
    return Response(buf.getvalue(), media_type="image/jpeg", headers=hdrs)


@app.put("/api/guide")
async def put_guide(request: Request):
    """A new guide picture (red box + orange line): read it and use it."""
    from .layout import detect_guide
    data = await request.body()
    name = Path(unquote(request.headers.get("x-filename", "guide.png"))).name
    dest = config.DATA_DIR / f"guide{Path(name).suffix.lower() or '.png'}"
    config.DATA_DIR.mkdir(parents=True, exist_ok=True)
    dest.write_bytes(data)
    try:
        g = await run_in_threadpool(detect_guide, dest)
    except Exception as e:                                   # noqa: BLE001
        raise HTTPException(400, f"could not read the guide: {e}") from None
    s = st()
    s.apply_settings({"box": g["box"], "guide": str(dest)})
    return {"guide": g, "settings": s.settings}


@app.get("/api/guide.png")
def guide_png():
    p = Path(st().settings.get("guide") or config.GUIDE_IMAGE)
    if not p.is_file():
        p = config.GUIDE_IMAGE
    return FileResponse(p, headers={"Cache-Control": "no-store"})


@app.get("/api/doctor")
def doctor_report():
    from . import doctor
    return doctor.run()


# ----------------------------------------------------------------------------- desktop helpers
def native_pick(folder: bool = False) -> list[str]:  # noqa: C901
    """The system's own Open dialog. Windows: through PowerShell (works without tkinter)."""
    exts = ";".join(f"*{e}" for e in sorted(pipeline.VIDEO_EXT))
    if os.name == "nt":
        if folder:
            ps = ("Add-Type -AssemblyName System.Windows.Forms; $o = New-Object System.Windows.Forms.Form -Property "
                  "@{TopMost=$true}; $d = New-Object System.Windows.Forms.FolderBrowserDialog; "
                  "$d.Description = 'Folder with videos to caption'; if ($d.ShowDialog($o) -eq 'OK') { $d.SelectedPath }")
        else:
            ps = ("Add-Type -AssemblyName System.Windows.Forms; $o = New-Object System.Windows.Forms.Form -Property "
                  "@{TopMost=$true}; $d = New-Object System.Windows.Forms.OpenFileDialog; $d.Multiselect = $true; "
                  f"$d.Title = 'Videos to caption'; $d.Filter = 'Videos|{exts}|All files|*.*'; "
                  "if ($d.ShowDialog($o) -eq 'OK') { $d.FileNames -join \"`n\" }")
        # PowerShell writes in the console code page unless told otherwise: names with é, ñ, – or emoji would come
        # back garbled, so it is told to write UTF-8 and read as such.
        ps = "[Console]::OutputEncoding = [System.Text.Encoding]::UTF8; " + ps
        try:
            out = subprocess.run(["powershell", "-NoProfile", "-STA", "-Command", ps], capture_output=True,
                                 encoding="utf-8", errors="replace", timeout=3600,
                                 creationflags=media.NO_WINDOW).stdout or ""
        except (OSError, subprocess.TimeoutExpired):
            return []
        return [ln.strip() for ln in out.splitlines() if ln.strip()]
    try:
        import tkinter as tk
        from tkinter import filedialog
    except ImportError:
        raise HTTPException(400, "no file dialog on this system: type or paste the path instead") from None
    root = tk.Tk()
    root.withdraw()
    root.attributes("-topmost", True)
    try:
        if folder:
            d = filedialog.askdirectory(title="Folder with videos to caption")
            return [d] if d else []
        return list(filedialog.askopenfilenames(title="Videos to caption",
                                                filetypes=[("Videos", " ".join(f"*{e}" for e in pipeline.VIDEO_EXT))]))
    finally:
        root.destroy()


def reveal(p: Path) -> None:
    if os.name == "nt":
        if p.is_file():
            subprocess.Popen(["explorer", "/select,", str(p)])
        else:
            os.startfile(str(p))                             # noqa: S606
    elif sys.platform == "darwin":
        subprocess.Popen(["open", "-R" if p.is_file() else "", str(p)])
    else:
        subprocess.Popen(["xdg-open", str(p if p.is_dir() else p.parent)])


def serve(port: int = config.DEFAULT_PORT, open_browser: bool = True, auto_exit: bool = False) -> None:
    import uvicorn
    st()
    url = f"http://127.0.0.1:{port}"
    if open_browser:
        threading.Timer(1.0, lambda: webbrowser.open(url)).start()
    if auto_exit:
        def watchdog():
            while True:
                time.sleep(15)
                s = STATE
                if s and time.time() - s.last_seen > 180 and not s.current and s.tasks.empty():
                    os._exit(0)
        threading.Thread(target=watchdog, daemon=True).start()
    config.quiet_console()                               # pythonw: no console to write to
    print(f"OnCue {__version__} is open at {url}  (close this window to quit)", flush=True)
    uvicorn.run(app, host="127.0.0.1", port=port, log_level="warning", use_colors=False)
