"""Word timings: what is said or sung, and exactly when each word starts and ends.

Two modes:

  speech  Parakeet (NVIDIA's speech recogniser) hears the words; the MMS forced aligner then pins each word's start
          and end. This is SceneScope's engine, measured on human-labelled speech at ~25 ms average error (about one
          video frame). If a script is given, its spellings and punctuation replace close matches (brand names come
          out right), but what was really said always wins.

  song    The lyrics are known, so nothing is guessed: the voice is separated from the music, then every lyric word
          is located in the voice by forced alignment. A sung word often ends on a long held note, which the aligner
          sees as silence, so each word's end is moved to where the voice's loudness actually drops.

The speech models come from SceneScope (OnCue runs inside SceneScope's Python and uses its downloaded models).
"""
from __future__ import annotations

import os
import sys
import time
from pathlib import Path
from typing import Callable

import numpy as np

from . import config
from . import align as al
from . import vocals as vx

Progress = Callable[[float, str], None]
SR = 16000


# ----------------------------------------------------------------------------- SceneScope bridge
def scenescope_dir() -> Path | None:
    """Where SceneScope is: ONCUE_SCENESCOPE, scenescope_path.txt, or a SceneScope folder next to OnCue."""
    cands = []
    if os.environ.get("ONCUE_SCENESCOPE"):
        cands.append(Path(os.environ["ONCUE_SCENESCOPE"]))
    if config.scenescope_path() is not None:
        cands.append(config.scenescope_path())
    cands += [config.APP_ROOT.parent / "SceneScope", config.APP_ROOT.parent / "scenescope"]
    for c in cands:
        if (c / "scenescope" / "transcribe.py").is_file():
            return c
    return None


def scenescope():
    """Import SceneScope's speech modules (sets its model folder first)."""
    try:
        import scenescope.transcribe  # noqa: F401  (already importable, e.g. PYTHONPATH set by oncue.bat)
    except ImportError:
        d = scenescope_dir()
        if d is None:
            raise RuntimeError("SceneScope was not found. OnCue uses SceneScope's speech models: put OnCue next to "
                               "the SceneScope folder, or write SceneScope's folder path into scenescope_path.txt")
        sys.path.insert(0, str(d))
    import scenescope.config  # noqa: F401  (points the model downloads at SceneScope's models folder)
    from scenescope import align as ss_align, transcribe as ss_transcribe, util as ss_util
    return ss_transcribe, ss_align, ss_util


class Engine:
    """The models, loaded on first use and kept for a whole batch (loading takes seconds, using them is fast)."""

    def __init__(self, settings: dict, log: Callable[[str], None] = lambda m: None):
        self.settings = settings
        self.log = log
        self._asr = None
        self._aligner = None
        self._separator = None
        self.notes: list[str] = []

    @property
    def language(self) -> str:
        return self.settings.get("language", "en")

    def _progress(self, cb: Progress | None):
        _, _, ss_util = scenescope()
        cb = cb or (lambda f, m: None)
        return ss_util.Progress(emit=lambda ev: cb(ev.get("pct", 0.0), ev.get("msg", "")) if ev.get("type") == "progress" else None)

    def asr(self):
        if self._asr is None:
            ss_transcribe, _, _ = scenescope()
            t0 = time.time()
            self._asr = ss_transcribe.load_asr(self.language, self.settings.get("device", "auto"))
            self.notes += [n for n in self._asr.notes if n not in self.notes]
            self.log(f"speech recogniser ready ({self._asr.label}, {self._asr.device}, {time.time() - t0:.1f} s)")
        return self._asr

    def aligner(self):
        if self._aligner is None:
            _, ss_align, _ = scenescope()
            kind = ss_align.aligner_for(self.settings.get("aligner", "mms"), self.language) or "mms"
            t0 = time.time()
            self._aligner = ss_align.Aligner(self.settings.get("device", "auto"), kind)
            self.log(f"word aligner ready ({self._aligner.label}, {self._aligner.device}, {time.time() - t0:.1f} s)")
        return self._aligner

    def separator(self, progress: Progress | None = None) -> vx.Separator:
        if self._separator is None:
            t0 = time.time()
            self._separator = vx.Separator(self.settings.get("device", "auto"), progress)
            self.log(f"voice separator ready ({self._separator.device}, {time.time() - t0:.1f} s)")
        return self._separator

    def describe(self) -> dict:
        d = {}
        if self._asr is not None:
            d["recogniser"] = f"{self._asr.label} ({self._asr.device})"
        if self._aligner is not None:
            d["aligner"] = f"{self._aligner.label} ({self._aligner.device})"
        if self._separator is not None:
            d["voice"] = f"{vx.MODEL['name']} ({self._separator.device})"
        return d

    def low_memory_gpu(self) -> bool:
        """A GPU with less than 10 GB: models take turns instead of all staying loaded."""
        try:
            import torch
            if self.settings.get("device", "auto") != "cpu" and torch.cuda.is_available():
                return torch.cuda.get_device_properties(0).total_memory < 10 * 1024 ** 3
        except Exception:                                # noqa: BLE001
            pass
        return False

    def release_asr(self) -> None:
        if self._asr is not None:
            self._asr = None
            self._free()

    def release_separator(self) -> None:
        if self._separator is not None:
            self._separator = None
            self._free()

    @staticmethod
    def _free() -> None:
        import gc
        gc.collect()
        try:
            import torch
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except Exception:                                # noqa: BLE001
            pass

    def release(self) -> None:
        self._asr = self._aligner = self._separator = None
        import gc
        gc.collect()
        try:
            import torch
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except Exception:                                # noqa: BLE001
            pass


# ----------------------------------------------------------------------------- speech
def hear(engine: Engine, samples: np.ndarray, progress: Progress | None = None) -> list:
    """Step 1 of speech: Parakeet writes down the words (rough times)."""
    ss_transcribe, _, _ = scenescope()
    progress = progress or (lambda f, m: None)
    if len(samples) < SR * 0.3:
        return []
    return ss_transcribe.transcribe(samples, engine.asr(), engine._progress(lambda f, m: progress(f, "Listening")))


def pin(engine: Engine, samples: np.ndarray, heard: list, script_lines: list[list[str]] | None = None,
        progress: Progress | None = None) -> tuple[list[dict], dict]:
    """Step 2 of speech: the forced aligner pins each heard word's start and end; a script fixes spellings."""
    _, ss_align, _ = scenescope()
    progress = progress or (lambda f, m: None)
    meta: dict = {"mode": "speech"}
    if not heard:
        return [], {**meta, "note": "no speech found"}
    stats = ss_align.refine(heard, samples, engine.aligner(), engine._progress(lambda f, m: progress(f, "Timing words")),
                            engine.language)
    words = [{"w": w.w, "start": round(w.start, 3), "end": round(w.end, 3),
              "conf": 1.0 if w.src == "aligned" else 0.7, "src": "aligned" if w.src == "aligned" else "heard"}
             for w in heard]
    meta.update(stats)
    if script_lines:
        meta["script"] = apply_script(words, script_lines)
    return words, meta


def speech(engine: Engine, samples: np.ndarray, script_lines: list[list[str]] | None = None,
           progress: Progress | None = None) -> tuple[list[dict], dict]:
    progress = progress or (lambda f, m: None)
    heard = hear(engine, samples, lambda f, m: progress(0.5 * f, m))
    return pin(engine, samples, heard, script_lines, lambda f, m: progress(0.5 + 0.5 * f, m))


def apply_script(words: list[dict], script_lines: list[list[str]]) -> dict:
    """Use the script's spelling and punctuation for words that match what was said (what was said wins; see
    align.respell). Changes `words` in place; two heard words that together spell one script word become one."""
    script_words = [w for line in script_lines for w in line]
    new, joins, stats = al.respell([w["w"] for w in words], script_words)
    for i, text in enumerate(new):
        words[i]["w"] = text
    for i in sorted(joins, reverse=True):                 # "back" + "pack" -> "backpack", from the first start to the last end
        words[i]["end"] = words[i + 1]["end"]
        words[i]["conf"] = min(words[i].get("conf", 1.0), words[i + 1].get("conf", 1.0))
        del words[i + 1]
    return stats


# ----------------------------------------------------------------------------- song
UNSURE = 0.003                 # a lyric word whose first letter the model barely heard (about 1 word in 20)
SONG = {
    "filler_cost": 1.0,        # per 20 ms frame: singing that isn't in the lyrics may be skipped at this price
    "inner_cost": 0.03,        # per 20 ms frame of silence inside a word (keeps a word's letters together)
    "line_cost": 0.01,         # per 20 ms frame of silence between two words of the same line
    "hold_db": 10.0,           # a held word lasts while the voice stays within this many dB of the word's peak...
    "floor_db": -50.0,         # ... and above this absolute level
    "max_hold": 4.0,           # never stretch a word end by more than this (s)
    "quiet_cost": 3.0,         # per 20 ms frame: price of placing a letter where the separated voice is silent
}


def voice_activity(voice: np.ndarray, frames: int) -> np.ndarray:
    """How clearly someone is singing in each 20 ms frame: 1 = singing, 0 = silent (more than 30 dB below the song's
    loud singing, its 90th percentile level)."""
    act = np.zeros(frames)
    if len(voice) == 0:
        return act
    env = vx.envelope_db(voice, SR)                        # every 10 ms
    n = min(len(env) // 2, frames)
    if n <= 0:
        return act
    e20 = np.maximum(env[0:2 * n:2], env[1:2 * n:2])
    loud = float(np.percentile(e20, 90))
    act[:n] = np.clip((e20 - (loud - 30.0)) / 15.0, 0.0, 1.0)
    return act


def quiet_cost(voice: np.ndarray, frames: int, weight: float) -> np.ndarray | None:
    """Price of hearing a letter in each 20 ms frame: `weight` where the voice is silent, 0 where it clearly sings."""
    if weight <= 0 or len(voice) == 0:
        return None
    return weight * (1.0 - voice_activity(voice, frames))


def singing_without_lyrics(words: list[dict], act: np.ndarray, em: np.ndarray | None = None, blank: int = 0,
                           min_s: float = 4.0) -> list[list[float]]:
    """Stretches where the voice clearly sings words but no lyric word was placed: usually lines missing from the
    lyrics (a repeated chorus, an extra verse) - worth telling the person. "Sings words" = loud in the separated
    voice and the aligner hears letters there (music that leaks into the voice track has no letters)."""
    covered = np.zeros(len(act), bool)
    for w in words:
        covered[max(0, int(w["start"] / 0.02) - 10):int(w["end"] / 0.02) + 10] = True
    singing = (act > 0.7) & ~covered
    if em is not None and len(em):
        letters = np.zeros(len(act), bool)
        n = min(len(act), len(em))
        letters[:n] = em[:n].argmax(1) != blank
    else:
        letters = np.ones(len(act), bool)
    out, k = [], 0
    while k < len(singing):
        if not singing[k]:
            k += 1
            continue
        j = k
        while j < len(singing) and (singing[j] or (j + 25 < len(singing) and singing[j:j + 25].any())):
            j += 1
        if (j - k) * 0.02 >= min_s and singing[k:j].mean() > 0.5 and letters[k:j].mean() > 0.12:
            out.append([round(k * 0.02, 1), round(j * 0.02, 1)])
        k = j + 1
    return out


def separated_voice(engine: Engine, info, progress: Progress | None = None, cache_dir: Path | None = None) -> np.ndarray:
    """The voice alone, 16 kHz mono (kept in the cache so a second run of the same video is instant)."""
    from . import media
    key = vx.cache_key(info.path, info.size, info.mtime)
    cached = (cache_dir / f"voice_{key}.npy") if cache_dir else None
    if cached is not None and cached.is_file():
        try:
            return np.load(cached)
        except (OSError, ValueError):
            pass
    mix = media.audio(info, vx.SR, 2)
    if mix.shape[1] == 0:
        return np.zeros(0, np.float32)
    voice = engine.separator(progress).separate(mix, progress=progress)
    mono = media.resample(voice, vx.SR, SR, 1).astype(np.float32)
    if cached is not None:
        try:
            cached.parent.mkdir(parents=True, exist_ok=True)
            np.save(cached, mono)
        except OSError:
            pass
    return mono


def align_lyrics(engine: Engine, voice: np.ndarray, lyrics_lines: list[list[str]],
                 progress: Progress | None = None, emissions: np.ndarray | None = None, params: dict | None = None,
                 separated: bool = True) -> tuple[list[dict], dict]:
    """Locate every lyric word in the voice. Returns words ({w, start, end, conf, line}) and stats.
    `separated` = `voice` is the voice alone; on the full mix the music would keep held notes "sounding", so word
    ends are not stretched to the fading voice there."""
    p = {**SONG, **(params or {})}
    progress = progress or (lambda f, m: None)
    aligner = engine.aligner()
    flat = [(w, li) for li, line in enumerate(lyrics_lines) for w in line]
    if not flat:
        return [], {"words": 0}
    em = emissions if emissions is not None else al.emissions_long(aligner, voice, progress=lambda f, m: progress(0.8 * f, m))
    tokens, owner = [], []
    for wi, (w, _) in enumerate(flat):
        for t in sung_tokens(aligner, w, engine.language):
            tokens.append(t)
            owner.append(wi)
    filler_after = set()
    for k in range(len(tokens) - 1):                   # between lines, unscripted singing may be skipped
        if flat[owner[k]][1] != flat[owner[k + 1]][1]:
            filler_after.add(k)
    progress(0.85, "Placing the lyrics")
    gap_cost = [p["inner_cost"] if owner[k] == owner[k + 1] else
                (p["line_cost"] if flat[owner[k]][1] == flat[owner[k + 1]][1] else 0.0) for k in range(len(tokens) - 1)]
    act = voice_activity(voice, len(em))
    spans = al.viterbi(em, tokens, aligner.blank, filler_after=filler_after, filler_cost=p["filler_cost"],
                       filler_edges=True, gap_cost=gap_cost,
                       letter_cost=p["quiet_cost"] * (1.0 - act) if p["quiet_cost"] > 0 else None)
    if spans is None:
        raise RuntimeError("the song is too short for these lyrics: check the lyrics belong to this video")
    first: dict[int, int] = {}
    last: dict[int, int] = {}
    peaks: dict[int, list[float]] = {}
    for k, sp in enumerate(spans):
        if sp is None:
            continue
        wi = owner[k]
        first.setdefault(wi, sp.first)
        last[wi] = sp.last
        peaks.setdefault(wi, []).append(sp.peak)
    n_s = len(voice) / SR
    words = []
    for wi, (w, li) in enumerate(flat):
        if wi in first:
            s = first[wi] * al.FRAME_S - aligner.start_bias
            e = (last[wi] + 1) * al.FRAME_S + aligner.end_bias
            conf = float(peaks[wi][0])          # how clearly its first letter was heard: that is when it appears
        else:
            s = e = None
            conf = 0.0
        words.append({"w": w, "start": s, "end": e, "conf": round(conf, 4), "line": li, "src": "lyrics"})
    _fill_gaps(words, n_s)
    stretched = stretched_lines(words, lyrics_lines)
    held = extend_held(words, vx.envelope_db(voice, SR), p) if separated else 0
    for w in words:
        w["start"], w["end"] = round(max(0.0, w["start"]), 3), round(min(n_s, w["end"]), 3)
    low = sum(1 for w in words if w["conf"] < UNSURE)
    progress(1.0, "Lyrics placed")
    return words, {"words": len(words), "unsure": low, "held_extended": held,
                   "singing_without_lyrics": singing_without_lyrics(words, act, em, aligner.blank),
                   "stretched_lines": stretched}


def stretched_lines(words: list[dict], lyrics_lines: list[list[str]], max_gap: float = 2.0,
                    max_total: float = 3.0) -> list[dict]:
    """Lines whose words had to be spread far apart to fit the singing: the usual sign that the lyrics don't match
    the song there (a line sung that isn't written, or written but not sung). Their words become "timing unsure"."""
    out = []
    by_line: dict[int, list[dict]] = {}
    for w in words:
        by_line.setdefault(w["line"], []).append(w)
    for li, ws in by_line.items():
        gaps = [max(0.0, b["start"] - a["end"]) for a, b in zip(ws, ws[1:])]
        if gaps and (max(gaps) > max_gap or sum(gaps) > max_total):
            for w in ws:
                w["conf"] = min(w["conf"], 0.0)
            out.append({"line": li + 1, "text": " ".join(lyrics_lines[li]) if li < len(lyrics_lines) else "",
                        "start": round(ws[0]["start"], 2), "end": round(ws[-1]["end"], 2)})
    return out


def sung_tokens(aligner, word: str, lang: str) -> list[int]:
    """The letters the aligner should look for. Years are sung as years ("1999" -> nineteen ninety-nine)."""
    import re
    core = re.sub(r"[^0-9]", "", word)
    if core and re.fullmatch(r"(1[1-9]|20)\d\d", core) and core == re.sub(r"[^\w]", "", word):
        try:
            from num2words import num2words
            return aligner.tokens(num2words(int(core), to="year", lang="en" if lang in ("multi", "auto") else lang), lang)
        except Exception:                                # noqa: BLE001
            pass
    return aligner.tokens(word, lang)


def _fill_gaps(words: list[dict], n_s: float) -> None:
    """Words the aligner could not place (no letters it knows) get a share of the time between their neighbours."""
    k = 0
    while k < len(words):
        if words[k]["start"] is not None:
            k += 1
            continue
        j = k
        while j < len(words) and words[j]["start"] is None:
            j += 1
        a = words[k - 1]["end"] if k > 0 else 0.0
        b = words[j]["start"] if j < len(words) else min(n_s, a + 0.4 * (j - k))
        step = max(0.04, (b - a) / (j - k))
        for m in range(k, j):
            words[m]["start"], words[m]["end"] = a + step * (m - k), a + step * (m - k + 1)
        k = j


def extend_held(words: list[dict], env_db: np.ndarray, p: dict) -> int:
    """A sung word ends when its voice fades, not when the aligner stops hearing new letters."""
    n = len(env_db)
    count = 0
    for k, w in enumerate(words):
        nxt = words[k + 1]["start"] if k + 1 < len(words) else n * 0.01
        f0 = max(0, int(w["start"] / 0.01))
        f1 = min(n, int(w["end"] / 0.01) + 1)
        if f1 <= f0:
            continue
        peak = float(np.max(env_db[f0:f1]))
        if peak < p["floor_db"]:
            continue
        thr = max(p["floor_db"], peak - p["hold_db"])
        limit = min(n, int(min(nxt, w["end"] + p["max_hold"]) / 0.01))
        f = f1
        while f < limit and env_db[f] >= thr:
            f += 1
        new_end = f * 0.01
        if new_end > w["end"] + 0.02:
            w["end"] = min(new_end, nxt)
            count += 1
    return count
