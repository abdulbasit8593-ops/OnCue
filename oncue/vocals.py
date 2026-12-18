"""Separating the singing voice from the music (for songs), and measuring how loud the voice is over time.

Why: the word aligner was trained on speech. Music under the voice confuses it, and a held note looks to it like
silence. With the voice alone, words are found more reliably, and the voice's loudness shows exactly when a held
word really ends, which is when its caption must go.

Model: Kim Vocal 2 (an MDX-Net model from the Ultimate Vocal Remover project), run with ONNX Runtime on the NVIDIA
GPU when there is one, otherwise the CPU. Downloaded once (67 MB) into OnCue's models folder.
"""
from __future__ import annotations

import hashlib
import os
import urllib.request
from pathlib import Path
from typing import Callable

import numpy as np

from . import config

MODEL = {
    "name": "Kim_Vocal_2.onnx",
    "url": "https://github.com/TRvlvr/model_repo/releases/download/all_public_uvr_models/Kim_Vocal_2.onnx",
    "bytes": 66759214,
    "n_fft": 7680, "hop": 1024, "dim_f": 3072, "dim_t": 256, "compensate": 1.009,
}
SR = 44100


def model_path() -> Path:
    return config.MODELS_DIR / MODEL["name"]


def ensure_model(progress: Callable[[float, str], None] | None = None) -> Path:
    path = model_path()
    if path.is_file() and path.stat().st_size == MODEL["bytes"]:
        return path
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".part")
    progress = progress or (lambda f, m: None)
    req = urllib.request.Request(MODEL["url"], headers={"User-Agent": "OnCue"})
    with urllib.request.urlopen(req, timeout=60) as r, open(tmp, "wb") as f:
        total = int(r.headers.get("Content-Length") or MODEL["bytes"])
        done = 0
        while True:
            chunk = r.read(1 << 20)
            if not chunk:
                break
            f.write(chunk)
            done += len(chunk)
            progress(done / total, f"Downloading the voice model ({done // 1_000_000} of {total // 1_000_000} MB)")
    if tmp.stat().st_size != MODEL["bytes"]:
        tmp.unlink(missing_ok=True)
        raise RuntimeError("the voice model download was incomplete; try again")
    os.replace(tmp, path)
    return path


def _providers(device: str) -> list[str]:
    import onnxruntime as ort
    avail = ort.get_available_providers()
    if device in ("auto", "cuda") and "CUDAExecutionProvider" in avail:
        try:
            import torch  # noqa: F401  (loads the CUDA libraries onnxruntime shares)
        except Exception:                                # noqa: BLE001
            pass
        if hasattr(ort, "preload_dlls"):
            try:
                ort.preload_dlls()
            except Exception:                            # noqa: BLE001
                pass
        return ["CUDAExecutionProvider", "CPUExecutionProvider"]
    if device in ("auto",) and "DmlExecutionProvider" in avail:
        return ["DmlExecutionProvider", "CPUExecutionProvider"]
    return ["CPUExecutionProvider"]


class Separator:
    def __init__(self, device: str = "auto", progress: Callable[[float, str], None] | None = None):
        import onnxruntime as ort
        import torch
        self.torch = torch
        path = ensure_model(progress)
        so = ort.SessionOptions()
        so.log_severity_level = 3
        self.session = ort.InferenceSession(str(path), so, providers=_providers(device))
        self.device = "cuda" if self.session.get_providers()[0] == "CUDAExecutionProvider" else (
            "directml" if self.session.get_providers()[0] == "DmlExecutionProvider" else "cpu")
        self.window = torch.hann_window(MODEL["n_fft"], periodic=True)

    def separate(self, mix: np.ndarray, progress: Callable[[float, str], None] | None = None,
                 overlap: float = 0.25) -> np.ndarray:
        """mix: (2, n) float32 at 44.1 kHz -> the voice, same shape."""
        torch = self.torch
        progress = progress or (lambda f, m: None)
        n_fft, hop, dim_f, dim_t = MODEL["n_fft"], MODEL["hop"], MODEL["dim_f"], MODEL["dim_t"]
        chunk = hop * (dim_t - 1)
        trim = n_fft // 2
        n = mix.shape[1]
        step = int(chunk * (1 - overlap))
        count = max(1, int(np.ceil((n + 2 * trim - chunk) / step)) + 1)
        length = (count - 1) * step + chunk
        x = np.zeros((2, length), np.float32)
        x[:, trim:trim + n] = mix
        out = np.zeros((2, length), np.float32)
        weight = np.zeros(length, np.float32)
        fade = np.hanning(chunk).astype(np.float32) + 1e-3
        bins = n_fft // 2 + 1
        for k in range(count):
            s = k * step
            seg = torch.from_numpy(x[:, s:s + chunk])
            spec = torch.stft(seg, n_fft, hop, window=self.window, center=True, return_complex=True)
            inp = torch.view_as_real(spec).permute(0, 3, 1, 2).reshape(1, 4, bins, dim_t)[:, :, :dim_f].contiguous()
            inp[:, :, :3, :] = 0
            pred = torch.from_numpy(self.session.run(None, {"input": inp.numpy()})[0])
            pred = torch.cat([pred, torch.zeros(1, 4, bins - dim_f, dim_t)], 2)
            pred = pred.reshape(2, 2, bins, dim_t).permute(0, 2, 3, 1).contiguous()
            y = torch.istft(torch.view_as_complex(pred), n_fft, hop, window=self.window, center=True, length=chunk)
            out[:, s:s + chunk] += y.numpy() * fade
            weight[s:s + chunk] += fade
            progress((k + 1) / count, f"Separating the voice {k + 1}/{count}")
        out /= np.maximum(weight, 1e-6)
        return out[:, trim:trim + n] * MODEL["compensate"]


def envelope_db(x: np.ndarray, sr: int = 16000, hop_s: float = 0.01, win_s: float = 0.03) -> np.ndarray:
    """Loudness of mono audio every 10 ms, in dB (0 dB = full scale)."""
    hop, win = int(sr * hop_s), int(sr * win_s)
    if len(x) < win:
        return np.full(1, -120.0)
    n = 1 + (len(x) - win) // hop
    idx = np.arange(win)[None, :] + hop * np.arange(n)[:, None]
    frames = x[idx]
    rms = np.sqrt(np.mean(frames.astype(np.float64) ** 2, axis=1) + 1e-12)
    db = 20 * np.log10(rms)
    pad = (win // 2) // hop                           # value k describes the 30 ms around k*10 ms
    return np.concatenate([np.full(pad, db[0]), db])


def cache_key(path: Path, size: int, mtime: float) -> str:
    return hashlib.sha1(f"{Path(path).name}|{size}|{mtime}|{MODEL['name']}".encode()).hexdigest()[:16]
