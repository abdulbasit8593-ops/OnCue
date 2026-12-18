"""OnCue command line - what Claude Code (and you) run.

  oncue run VIDEO|FOLDER ...        caption and burn (lyrics: --song --script lyrics.txt, or clip.txt next to clip.mp4)
  oncue run ... --no-burn           only make the captions (job file + SRT) to check them first
  oncue burn VIDEO|JOBFILE ...      burn the captions in the job file (after editing them)
  oncue check VIDEO|JOBFILE ...     re-check the rules and the box for every caption (after editing)
  oncue sheet VIDEO|JOBFILE ...     a contact sheet: every caption over its frame, problems in red
  oncue verify VIDEO|JOBFILE ...    prove the burned video shows each caption on exactly the right frames
  oncue words VIDEO ...             word timings only
  oncue box GUIDE.png               read a new guide picture (red box + orange line) and use it from now on
  oncue settings [--set k=v ...]    show or change settings;  oncue fonts;  oncue doctor;  oncue serve (the app)
  oncue skill                       install the Claude Code skill

Add --json for a machine-readable result on stdout (progress goes to stderr): always one JSON object,
{"results": [...]} for commands about videos, {"error": "..."} when the command itself could not run.
Exit code: 0 = every video done, 1 = something needs a look or failed, 2 = the command was wrong.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

from . import __version__, config


class CliError(Exception):
    """A command that can't run as given (exit code 2), reported as {"error": ...} with --json."""

    def __init__(self, msg: str, code: int = 2):
        super().__init__(msg)
        self.code = code


class Parser(argparse.ArgumentParser):
    def error(self, message):                            # argparse would print usage and exit: let main report it
        raise CliError(f"{message} (see: {self.prog} --help)")


def _overrides(pairs: list[str] | None) -> dict:
    out = {}
    for p in pairs or []:
        if "=" not in p:
            raise CliError(f"--set needs key=value, got {p!r}")
        k, v = p.split("=", 1)
        k, v = k.strip(), v.strip()
        if k not in config.DEFAULTS:
            raise CliError(f"unknown setting {k!r}; see: oncue settings")
        d = config.DEFAULTS[k]
        if isinstance(d, (dict, list)):
            try:
                v = json.loads(v)
            except ValueError:
                if isinstance(d, list):
                    v = [x.strip() for x in v.split(",") if x.strip()]
                elif k == "replace":                     # replace=acma:Acme,back pack:backpack
                    v = dict(x.split(":", 1) for x in v.split(",") if ":" in x)
                else:
                    raise CliError(f"{k} needs JSON, e.g. {json.dumps(d)}")
        out[k] = v
    try:
        return config.validate(out)
    except ValueError as e:
        raise CliError(str(e)) from None


def _settings(args) -> dict:
    s = config.load_settings()
    s.update(_overrides(getattr(args, "set", None)))
    if getattr(args, "out", None):
        s["out_dir"] = args.out
    from . import render
    try:
        render.font_path(s.get("font", ""))
    except render.FontError as e:
        raise CliError(str(e)) from None
    return s


class Reporter:
    def __init__(self, quiet: bool = False):
        self.quiet = quiet
        self.last: dict[str, tuple] = {}

    def log(self, msg: str) -> None:
        if not self.quiet:
            print(msg, file=sys.stderr, flush=True)

    def update(self, job) -> None:
        if self.quiet:
            return
        key = (job.status, job.step, int(job.pct * 10), job.message if job.status != "working" else "")
        if self.last.get(job.id) == key:
            return
        self.last[job.id] = key
        if job.status == "working":
            print(f"  {job.video.name}: {job.message} {int(job.pct * 100)}%", file=sys.stderr, flush=True)
        elif job.status == "error":
            print(f"  {job.video.name}: FAILED - {job.error}", file=sys.stderr, flush=True)
        else:
            print(f"  {job.video.name}: {job.status} - {job.message}", file=sys.stderr, flush=True)


def _emit(obj, as_json: bool) -> None:
    if as_json:
        print(json.dumps(obj, indent=1, ensure_ascii=False))
        return
    if isinstance(obj, dict) and "results" in obj:
        for r in obj["results"]:
            line = f"{Path(r['video']).name}: {r.get('status', '')}"
            if "captions" in r:
                line += f", {r['captions']} captions"
            for k in ("output", "sheet"):
                if r.get(k):
                    line += f" -> {r[k]}"
            print(line)
            for p in r.get("problems") or []:
                print(f"   problem: caption {p['caption'] + 1} \"{p['text']}\": {'; '.join(p['errors'])}")
            for f in r.get("to_look_at") or []:
                print(f"   look at: caption {f['caption'] + 1} \"{f['text']}\": {'; '.join(f['flags'])}")
            if r.get("error"):
                print(f"   error: {r['error']}")
            fc = r.get("frame_check")
            if fc:
                print(f"   frame check: {'OK' if fc.get('ok') else 'MISMATCH'} ({fc.get('frames')} frames, "
                      f"{fc.get('wrong_frames', 0)} wrong){': ' + fc['reason'] if fc.get('reason') else ''}")
            for n in r.get("notes") or []:
                if isinstance(n, dict) and n.get("kind") not in ("rewritten",):
                    print(f"   note: {n.get('kind')}{': ' + str(n['file']) if n.get('file') else ''}")
        if "seconds" in obj:
            print(f"done in {obj['seconds']} s")
    else:
        print(json.dumps(obj, indent=1, ensure_ascii=False) if not isinstance(obj, str) else obj)


# ----------------------------------------------------------------------------- commands
def cmd_run(args, burn_default=True) -> int:
    from . import pipeline
    s = _settings(args)
    script_text = None
    if args.script:
        p = Path(args.script)
        if not p.is_file():
            raise CliError(f"script not found: {p}")
    mode = "song" if args.song else ("speech" if args.speech else "auto")
    bad: list[dict] = []
    jobs = pipeline.make_jobs(args.paths, s, mode=mode, script=script_text, script_file=args.script, problems=bad)
    if not jobs and not bad:
        raise CliError("no videos found", 1)
    rep = Reporter(args.quiet)
    rep.log(f"OnCue {__version__}: {len(jobs)} video(s)")
    t0 = time.time()
    runner = pipeline.Runner(s, log=rep.log, on_update=rep.update)
    burn = burn_default and not getattr(args, "no_burn", False)
    results = bad + (runner.run(jobs, burn=burn, force_words=getattr(args, "redo_words", False),
                                rebuild=getattr(args, "rebuild", False),
                                sheet=True if getattr(args, "sheet", False) else None,
                                verify=getattr(args, "verify", False), force=getattr(args, "force", False))
                     if jobs else [])
    out = {"results": results, "seconds": round(time.time() - t0, 1), "engine": runner.engine.describe()}
    if runner.engine.notes:
        out["engine_notes"] = runner.engine.notes
    _emit(out, args.json)
    return 0 if all(r["status"] in ("done",) for r in results) else 1


def _jobs_from(paths: list[str], s: dict) -> tuple[list, list[dict]]:
    """Job files or videos (whose job file is found in the output folder) -> (loaded jobs with captions, results
    for the ones that can't be used, each {"video", "status": "error", "error"})."""
    from . import pipeline
    jobs, bad = [], []
    for raw in paths:
        p = Path(raw.strip().strip('"')).expanduser()
        if p.suffix.lower() == ".json":
            try:
                d = json.loads(p.read_text(encoding="utf-8"))
                jobs.append(pipeline.Job(video=Path(d["video"]), out_dir=p.parent, job_path=p.absolute()))
            except (OSError, ValueError, KeyError) as e:
                bad.append({"video": str(p), "status": "error", "error": f"not a job file: {e}"})
            continue
        n_bad = len(bad)
        vids = pipeline.find_videos([str(p)], bad)
        if not vids and len(bad) == n_bad:
            bad.append({"video": str(p), "status": "error", "error": "no video found there"})
        jobs += [pipeline.Job(video=v, out_dir=pipeline.out_dir_for(v, s)) for v in vids]
    loaded = []
    for job in jobs:
        try:
            pipeline.load_job(job)
        except Exception as e:                           # noqa: BLE001
            bad.append({"video": str(job.video), "status": "error", "error": str(e)})
            continue
        if not job.data.get("captions"):
            bad.append({"video": str(job.video), "status": "error",
                        "error": f"no captions yet: run  oncue run \"{job.video}\" --no-burn  first"})
            continue
        loaded.append(job)
    return loaded, bad


def cmd_check(args) -> int:
    from . import pipeline
    s = _settings(args)
    jobs, res = _jobs_from(args.paths, s)
    for job in jobs:
        lay = pipeline.step_captions(job, s)
        pipeline.step_files(job, s, lay, sheet=True if args.sheet else None)
        pipeline.save_job(job)
        job.status = pipeline.status_of(job)
        res.append(pipeline.result(job))
    _emit({"results": res}, args.json)
    return 0 if res and all(r["status"] == "done" for r in res) else 1


def cmd_burn(args) -> int:
    from . import pipeline
    s = _settings(args)
    rep = Reporter(args.quiet)
    jobs, bad = _jobs_from(args.paths, s)
    t0 = time.time()
    runner = pipeline.Runner(s, log=rep.log, on_update=rep.update)
    results = bad + (runner.run(jobs, burn=True, verify=args.verify, force=args.force,
                                sheet=True if args.sheet else None, reburn=True) if jobs else [])
    _emit({"results": results, "seconds": round(time.time() - t0, 1)}, args.json)
    return 0 if results and all(r["status"] == "done" for r in results) else 1


def cmd_sheet(args) -> int:
    from . import captions as capmod, export
    s = _settings(args)
    jobs, out = _jobs_from(args.paths, s)
    for job in jobs:
        lay = capmod.layout_for(job.info.width, job.info.height, s)
        path = export.contact_sheet(job.info, job.captions(), lay, job.sheet_path)
        out.append({"video": str(job.video), "status": "done", "sheet": str(path)})
    _emit({"results": out}, args.json)
    return 0 if out and all(r["status"] == "done" for r in out) else 1


def cmd_verify(args) -> int:
    from . import captions as capmod, pipeline, verify
    s = _settings(args)
    jobs, out = _jobs_from(args.paths, s)
    for job in jobs:
        video = (job.data.get("outputs") or {}).get("video")
        if not video or not Path(video).is_file():
            out.append({"video": str(job.video), "status": "error", "error": "not burned yet"})
            continue
        lay = capmod.layout_for(job.info.width, job.info.height, s)
        r = verify.verify(job.info, video, job.captions(), lay)
        job.data["verify"] = r
        pipeline.save_job(job)
        fresh = pipeline.burned_is_current(job)
        out.append({"video": str(job.video), "status": "done" if r["ok"] else "needs_fix", "output": video,
                    "frame_check": {k: r[k] for k in ("ok", "frames", "wrong_frames", "reason", "details") if k in r},
                    **({} if fresh else {"note": "the captions changed after this burn: burn again"})})
    _emit({"results": out}, args.json)
    return 0 if out and all(r["status"] == "done" for r in out) else 1


def cmd_words(args) -> int:
    from . import pipeline
    s = _settings(args)
    mode = "song" if args.song else ("speech" if args.speech else "auto")
    jobs = pipeline.make_jobs(args.paths, s, mode=mode, script_file=args.script)
    rep = Reporter(args.quiet)
    runner = pipeline.Runner(s, log=rep.log, on_update=rep.update)
    out = []
    for job in jobs:
        try:
            pipeline.load_job(job)
            pipeline.step_words(job, runner.engine, s, force=args.redo_words)
            pipeline.save_job(job)
            out.append({"video": str(job.video), "status": "done", "mode": job.data.get("mode"),
                        "words": job.data.get("words"), "stats": job.data.get("word_stats")})
        except Exception as e:                           # noqa: BLE001
            out.append({"video": str(job.video), "status": "error", "error": str(e)})
    if args.json:
        _emit({"results": out}, True)
    else:
        for o in out:
            print(f"# {o['video']}")
            for w in o.get("words") or []:
                print(f"{w['start']:.3f}\t{w['end']:.3f}\t{w['w']}")
            if o.get("error"):
                print("error:", o["error"])
    return 0 if out and not any(o.get("error") for o in out) else 1


def cmd_box(args) -> int:
    from . import layout
    if not Path(args.guide).is_file():
        raise CliError(f"guide picture not found: {args.guide}", 1)
    g = layout.detect_guide(args.guide)
    if args.dry:
        _emit(g, True)
        return 0
    config.save_settings({"box": g["box"], "guide": str(Path(args.guide).resolve())})
    _emit({"saved": True, **g}, True)
    return 0


def cmd_settings(args) -> int:
    if args.reset is not None:
        s = config.reset_settings(args.reset or None)
    elif args.set:
        s = config.save_settings(_overrides(args.set))
    else:
        s = config.load_settings()
    _emit(s, True)
    return 0


def cmd_fonts(args) -> int:
    from . import render
    fonts = render.font_choices()
    _emit({"fonts": fonts} if args.json else "\n".join(fonts), args.json)
    return 0


def cmd_doctor(args) -> int:
    from . import doctor
    rep = doctor.run()
    _emit(rep if args.json else doctor.text(rep), args.json)
    return 0 if rep.get("ok") else 1


def cmd_skill(args) -> int:
    """Install the Claude Code skill (skill/SKILL.md with this OnCue folder written into it)."""
    src = config.APP_ROOT / "skill" / "SKILL.md"
    text = src.read_text(encoding="utf-8").replace("{{ONCUE_DIR}}", str(config.APP_ROOT))
    if args.print:
        print(text)
        return 0
    dest = Path(args.dest).expanduser() if args.dest else Path.home() / ".claude" / "skills" / "oncue" / "SKILL.md"
    config.atomic_write(dest, text)
    _emit({"installed": str(dest)}, True)
    return 0


def cmd_serve(args) -> int:
    from . import server
    server.serve(port=args.port, open_browser=not args.no_browser, auto_exit=args.auto_exit)
    return 0


def main(argv: list[str] | None = None) -> int:
    config.quiet_console()
    ap = Parser(prog="oncue", description="Captions that appear exactly when each word is said.",
                formatter_class=argparse.RawDescriptionHelpFormatter, epilog=__doc__)
    ap.add_argument("--version", action="version", version=f"OnCue {__version__}")
    sub = ap.add_subparsers(dest="cmd", parser_class=Parser)

    def common(p, outdir=True):
        p.add_argument("--json", action="store_true", help="machine-readable result on stdout")
        p.add_argument("--quiet", action="store_true", help="no progress on stderr")
        p.add_argument("--set", action="append", metavar="KEY=VALUE", help="override a setting for this run only")
        if outdir:
            p.add_argument("--out", help="output folder (name next to each video, or a full path)")

    p = sub.add_parser("run", help="caption and burn videos")
    p.add_argument("paths", nargs="+", help="videos or folders")
    p.add_argument("--song", action="store_true", help="it's a song: align the lyrics (needs --script or clip.txt)")
    p.add_argument("--speech", action="store_true", help="it's speech, even if a script is given")
    p.add_argument("--script", help="lyrics or script file (default: clip.txt next to clip.mp4)")
    p.add_argument("--no-burn", action="store_true", help="only make the captions (job file + SRT)")
    p.add_argument("--sheet", action="store_true", help="always write the contact sheet")
    p.add_argument("--verify", action="store_true", help="after burning, check every frame shows the right caption")
    p.add_argument("--force", action="store_true", help="burn even if a caption breaks a rule")
    p.add_argument("--redo-words", action="store_true", help="time the words again even if done before")
    p.add_argument("--rebuild", action="store_true", help="throw away caption edits and make them again")
    common(p)
    p.set_defaults(fn=cmd_run)

    p = sub.add_parser("captions", help="same as run --no-burn")
    p.add_argument("paths", nargs="+")
    p.add_argument("--song", action="store_true")
    p.add_argument("--speech", action="store_true")
    p.add_argument("--script")
    p.add_argument("--sheet", action="store_true")
    p.add_argument("--redo-words", action="store_true")
    p.add_argument("--rebuild", action="store_true")
    common(p)
    p.set_defaults(fn=lambda a: cmd_run(a, burn_default=False))

    p = sub.add_parser("burn", help="burn the captions in the job file")
    p.add_argument("paths", nargs="+", help="videos or their .oncue.json job files")
    p.add_argument("--force", action="store_true")
    p.add_argument("--verify", action="store_true")
    p.add_argument("--sheet", action="store_true")
    common(p)
    p.set_defaults(fn=cmd_burn)

    p = sub.add_parser("check", help="check every caption against the rules and the box")
    p.add_argument("paths", nargs="+")
    p.add_argument("--sheet", action="store_true")
    common(p)
    p.set_defaults(fn=cmd_check)

    p = sub.add_parser("sheet", help="contact sheet of every caption")
    p.add_argument("paths", nargs="+")
    common(p)
    p.set_defaults(fn=cmd_sheet)

    p = sub.add_parser("verify", help="check the burned video frame by frame")
    p.add_argument("paths", nargs="+")
    common(p)
    p.set_defaults(fn=cmd_verify)

    p = sub.add_parser("words", help="word timings only")
    p.add_argument("paths", nargs="+")
    p.add_argument("--song", action="store_true")
    p.add_argument("--speech", action="store_true")
    p.add_argument("--script")
    p.add_argument("--redo-words", action="store_true")
    common(p)
    p.set_defaults(fn=cmd_words)

    p = sub.add_parser("box", help="read a guide picture (red box + orange line)")
    p.add_argument("guide")
    p.add_argument("--dry", action="store_true", help="only show what was found")
    p.add_argument("--json", action="store_true", help="(the result is always JSON)")
    p.set_defaults(fn=cmd_box)

    p = sub.add_parser("settings", help="show or change settings")
    p.add_argument("--set", action="append", metavar="KEY=VALUE")
    p.add_argument("--reset", nargs="*", help="back to defaults (all, or the keys given)")
    p.add_argument("--json", action="store_true", help="(the result is always JSON)")
    p.set_defaults(fn=cmd_settings)

    p = sub.add_parser("fonts", help="fonts you can use")
    p.add_argument("--json", action="store_true")
    p.set_defaults(fn=cmd_fonts)

    p = sub.add_parser("doctor", help="check everything OnCue needs")
    p.add_argument("--json", action="store_true")
    p.set_defaults(fn=cmd_doctor)

    p = sub.add_parser("skill", help="install the Claude Code skill for OnCue")
    p.add_argument("--json", action="store_true", help="(the result is always JSON)")
    p.add_argument("--print", action="store_true", help="only print it")
    p.add_argument("--dest", help="where to write SKILL.md (default: ~/.claude/skills/oncue/SKILL.md)")
    p.set_defaults(fn=cmd_skill)

    p = sub.add_parser("serve", help="open the app")
    p.add_argument("--port", type=int, default=config.DEFAULT_PORT)
    p.add_argument("--no-browser", action="store_true")
    p.add_argument("--auto-exit", action="store_true", help="quit a while after the last browser tab closes")
    p.set_defaults(fn=cmd_serve)

    raw = list(sys.argv[1:] if argv is None else argv)
    want_json = "--json" in raw
    try:
        args = ap.parse_args(raw)
    except CliError as e:
        return _fail(str(e), e.code, want_json)
    if not getattr(args, "cmd", None):
        if want_json:
            return _fail("no command given (see: oncue --help)", 2, True)
        return cmd_serve(argparse.Namespace(port=config.DEFAULT_PORT, no_browser=False, auto_exit=False))
    try:
        return int(args.fn(args) or 0)
    except KeyboardInterrupt:
        print("cancelled", file=sys.stderr)
        return 130
    except CliError as e:
        return _fail(str(e), e.code, want_json)
    except SystemExit:
        raise
    except Exception as e:                               # noqa: BLE001
        return _fail(str(e) or e.__class__.__name__, 1, want_json)


def _fail(msg: str, code: int, as_json: bool) -> int:
    if as_json:
        print(json.dumps({"error": msg}, ensure_ascii=False))
    else:
        print(f"error: {msg}", file=sys.stderr)
    return code


if __name__ == "__main__":
    sys.exit(main())
