"""`oncue doctor`: checks everything OnCue needs and says how to fix what's missing."""
from __future__ import annotations

import platform
import sys
from pathlib import Path

from . import __version__, config


def run() -> dict:
    items: list[dict] = []

    def add(name: str, ok: bool, detail: str, fix: str = "", critical: bool = True) -> None:
        items.append({"name": name, "ok": bool(ok), "detail": detail, "fix": fix if not ok else "",
                      "critical": critical})

    add("python", sys.version_info >= (3, 10), f"{platform.python_version()} at {sys.executable}",
        "OnCue needs Python 3.10+ (it runs inside SceneScope's Python)")
    # ffmpeg
    try:
        from . import media
        caps = media.capabilities(refresh=True)
        add("ffmpeg", True, f"{caps['version']} ({caps['ffmpeg']})")
        enc = caps["encoders"]
        hw = [e for e in enc if e in media.HARDWARE]
        add("video encoder", "x264" in enc or bool(hw),
            f"working: {', '.join(enc) or 'none'}" + (" (GPU encoding: fast)" if hw else " (CPU encoding)"),
            "install the full ffmpeg build: winget install Gyan.FFmpeg")
        add("exact caption timing", caps["concat_option"],
            "ffmpeg reads millisecond caption timing" if caps["concat_option"] else
            "old ffmpeg: OnCue uses an animated-PNG track instead (same result, a little slower)",
            "update ffmpeg: winget upgrade Gyan.FFmpeg", critical=False)
        add("HDR videos (iPhone)", caps.get("tonemap", False),
            "tone-mapped to standard range when burned" if caps.get("tonemap") else
            "this ffmpeg has no zscale filter: HDR videos would look washed out",
            "install the full ffmpeg build: winget install Gyan.FFmpeg", critical=False)
    except Exception as e:                               # noqa: BLE001
        add("ffmpeg", False, str(e), "install ffmpeg: winget install Gyan.FFmpeg, then open a new window")
    # SceneScope speech engine
    try:
        from . import words
        d = words.scenescope_dir()
        words.scenescope()
        import scenescope
        where = Path(scenescope.__file__).resolve().parent.parent
        add("SceneScope", True, f"speech engine from {where}")
        hub = where / "models" / "huggingface" / "hub"
        import os
        hub = Path(os.environ.get("HF_HOME", str(where / "models" / "huggingface"))) / "hub"
        for label, repo in (("Parakeet model", "models--istupakov--parakeet-tdt-0.6b-v2-onnx"),
                            ("MMS aligner model", "models--MahmoudAshraf--mms-300m-1130-forced-aligner")):
            have = (hub / repo).is_dir()
            add(label, have, "downloaded" if have else "not downloaded yet (downloads on first use, ~1 GB)",
                "it downloads by itself the first time a video is timed", critical=False)
        _ = d
    except Exception as e:                               # noqa: BLE001
        add("SceneScope", False, str(e), "install SceneScope first, then run OnCue's setup again")
    # GPU
    try:
        import torch
        cuda = torch.cuda.is_available()
        add("GPU (PyTorch)", cuda, torch.cuda.get_device_name(0) if cuda else "no NVIDIA GPU visible: the aligner runs "
            "on the CPU (slower)", "update the NVIDIA driver, then run SceneScope's setup again", critical=False)
    except Exception as e:                               # noqa: BLE001
        add("GPU (PyTorch)", False, f"PyTorch not available: {e}", "run SceneScope's setup", critical=False)
    try:
        import onnxruntime as ort
        prov = ort.get_available_providers()
        add("GPU (ONNX Runtime)", "CUDAExecutionProvider" in prov, ", ".join(prov),
            "Parakeet and the voice separator run on the CPU without it (slower)", critical=False)
    except Exception as e:                               # noqa: BLE001
        add("GPU (ONNX Runtime)", False, str(e), "run SceneScope's setup")
    # text
    try:
        from . import render
        add("letter spacing (uharfbuzz)", render.hb is not None,
            "HarfBuzz shaping (same spacing on every computer)" if render.hb is not None else
            "missing: captions still work, spacing comes from Pillow",
            "run setup.bat again (it installs uharfbuzz)", critical=False)
        s = config.load_settings()
        st = render.style_from(s)
        r = render.render("Test 123", st)
        add("font", r.ink_width > 0, f"{s.get('font')} ({st.font})")
    except Exception as e:                               # noqa: BLE001
        add("font", False, str(e), "set a font that exists: oncue fonts")
    from . import vocals
    have = vocals.model_path().is_file()
    add("voice separator model", have, "downloaded" if have else "downloads on the first song (67 MB)",
        "", critical=False)
    try:
        config.DATA_DIR.mkdir(parents=True, exist_ok=True)
        probe = config.DATA_DIR / ".write_test"
        probe.write_text("ok", encoding="utf-8")
        probe.unlink()
        add("data folder", True, str(config.DATA_DIR))
    except OSError as e:
        add("data folder", False, str(e), "move OnCue to a folder you can write to")
    ok = all(i["ok"] for i in items if i["critical"])
    return {"ok": ok, "version": __version__, "app": str(config.APP_ROOT), "items": items}


def text(rep: dict) -> str:
    lines = [f"OnCue {rep['version']} in {rep['app']}"]
    for i in rep["items"]:
        mark = "OK  " if i["ok"] else ("FAIL" if i["critical"] else "note")
        lines.append(f"  [{mark}] {i['name']}: {i['detail']}")
        if i.get("fix"):
            lines.append(f"         fix: {i['fix']}")
    lines.append("Everything needed is in place." if rep["ok"] else "Something needed is missing (see FAIL above).")
    return "\n".join(lines)
