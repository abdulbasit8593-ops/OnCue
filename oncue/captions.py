"""From timed words to finished captions: clean the text, choose the breaks, prove each caption fits, set the times.

Timing rules (default: a caption shows only while it is being said):
  start = the moment its first word starts
  end   = the moment its last word ends (+ settings["tail"], 0 by default)
  A pause shorter than settings["min_gap"] between two captions is bridged (the first stays until the next one
  starts) because a blank that short reads as a flicker; any longer pause leaves the screen empty.
  On video, a caption appears on the frame nearest to its first word's start (at most half a frame early or late,
  17 ms at 30 fps) and is gone from the frame nearest to its last word's end.
Times changed by hand are kept as they are, and checked: captions out of order, overlapping one another or squeezed
to a flash are errors (they block burning); a caption that starts before its first word is said, or stays after its
last word ends, is flagged.

Fit rule: every caption is drawn and its real pixels are checked against the box (layout.place). A group of words
that doesn't fit is never used: the breaks are chosen again without it. One word too wide on its own is shrunk
just enough to fit (down to settings["min_scale"]) and flagged; if even that fails it is an error that blocks burning.
"""
from __future__ import annotations

from dataclasses import dataclass, field

from . import chunk, text as textmod
from .layout import Frame, frame_for, place
from .render import Style, ink_width, missing_chars, render, style_from

LOW_CONF = 0.003      # word certainty below this (song words only; speech words are 0.7-1) -> "timing unsure"
TIME_TOL = 0.15       # hand-set times this close to the words' own times are fine
MIN_SHOW = 0.1        # a hand-timed caption on screen for less than this is an error (an unreadable flash)
TIMING_FLAGS = ("timing unsure", "starts ", "stays ", "ends ")
TIMING_ERRORS = ("out of order", "overlaps ", "on screen only ")


@dataclass
class Caption:
    text: str
    start: float
    end: float
    first: int = -1                 # first and last piece (displayed word) it covers
    last: int = -1
    scale: float = 1.0              # 1 = normal size; < 1 = shrunk to fit
    ink: list[int] = field(default_factory=list)     # its pixels in the frame: x0, y0, x1, y1
    flags: list[str] = field(default_factory=list)   # worth a look, does not block burning
    errors: list[str] = field(default_factory=list)  # breaks a rule: blocks burning
    edited: bool = False
    said: list[float] = field(default_factory=list)  # when its words are said: [first word start, last word end]
    unsure: bool = False            # the word aligner was unsure where its first or last word is

    def to_dict(self) -> dict:
        d = {"text": self.text, "start": round(self.start, 3), "end": round(self.end, 3), "first": self.first,
             "last": self.last, "scale": round(self.scale, 3), "ink": self.ink, "flags": self.flags,
             "errors": self.errors}
        if self.said:
            d["said"] = [round(self.said[0], 3), round(self.said[1], 3)]
        if self.unsure:
            d["unsure"] = True
        if self.edited:
            d["edited"] = True
        return d

    @classmethod
    def from_dict(cls, d: dict) -> "Caption":
        said = d.get("said") or []
        return cls(text=str(d.get("text", "")), start=float(d["start"]), end=float(d["end"]),
                   first=int(d.get("first", -1)), last=int(d.get("last", -1)), scale=float(d.get("scale", 1.0)),
                   ink=list(d.get("ink") or []), flags=list(d.get("flags") or []), errors=list(d.get("errors") or []),
                   edited=bool(d.get("edited", False)),
                   said=[float(said[0]), float(said[1])] if len(said) == 2 else [], unsure=bool(d.get("unsure")))


@dataclass
class Layout:
    """Everything needed to draw captions for one video size."""
    style: Style
    frame: Frame


def layout_for(width: int, height: int, settings: dict) -> Layout:
    scale = min(width, height) / 1080.0
    style = style_from(settings, scale)
    return Layout(style=style, frame=frame_for(width, height, settings, style))


def group(pieces: list, settings: dict, lay: Layout) -> list[tuple[int, int]]:
    """The best breaks for these pieces such that every caption of 2+ words really fits the box (checked on the
    drawn pixels; a grouping that doesn't fit is banned and the breaks are chosen again)."""
    texts = [p.text for p in pieces]
    rules = chunk.Rules.from_settings(settings)
    style, frame = lay.style, lay.frame

    def width(i: int, j: int) -> float:
        return ink_width(" ".join(texts[i:j]), style)

    banned: set[tuple[int, int]] = set()
    fits: dict[tuple[int, int], bool] = {}
    spans: list[tuple[int, int]] = []
    for _ in range(25):
        spans = chunk.choose(pieces, width, frame.max_ink_width, rules, banned)
        rejected = False
        for i, j in spans:
            if j - i < 2:
                continue
            if (i, j) not in fits:
                fits[(i, j)] = not place(render(" ".join(texts[i:j]), style), frame).problems
            if not fits[(i, j)]:
                banned.add((i, j))
                rejected = True
        if not rejected:
            break
    return spans


def build(words: list[dict], settings: dict, lay: Layout, duration: float = 0.0) -> tuple[list[Caption], list, list[dict]]:
    """Timed words -> captions (and the cleaned pieces, and notes about rewritten numbers)."""
    cleaned = textmod.clean_words(words, settings)
    pieces = cleaned.pieces
    caps = []
    for i, j in group(pieces, settings, lay):
        caps.append(Caption(text=" ".join(p.text for p in pieces[i:j]), start=pieces[i].start, end=pieces[j - 1].end,
                            first=i, last=j - 1, said=[pieces[i].start, pieces[j - 1].end],
                            unsure=min(pieces[i].conf, pieces[j - 1].conf) < LOW_CONF))   # it shows with these two
    set_times(caps, pieces, settings, duration)
    for c in caps:
        fit(c, lay, settings)
    check_timing(caps, settings, pieces)
    return caps, pieces, cleaned.notes


def fits(text: str, lay: Layout) -> bool:
    return not place(render(text, lay.style), lay.frame).problems


def set_times(caps: list[Caption], pieces: list, settings: dict, duration: float = 0.0) -> None:
    """Start at the first word, end at the last word (+ tail), bridge pauses shorter than min_gap. Hand-set times
    are kept; one that runs into the next caption ends where the next starts (check_timing reports a squeeze)."""
    tail = float(settings.get("tail", 0.0))
    min_gap = float(settings.get("min_gap", 0.15))
    for c in caps:
        if 0 <= c.first < len(pieces) and 0 <= c.last < len(pieces) and not c.edited:
            c.start, c.end = pieces[c.first].start, pieces[c.last].end + tail
            c.said = [pieces[c.first].start, pieces[c.last].end]
    for k, c in enumerate(caps):
        c.start = max(0.0, c.start)
        if k + 1 < len(caps):
            nxt = caps[k + 1]
            if nxt.start >= c.start:                      # out of order: left alone, check_timing reports it
                if nxt.start - c.end < min_gap and not c.edited:
                    c.end = nxt.start
                c.end = min(c.end, nxt.start)
        if duration > 0:
            c.end = min(c.end, duration)
            c.start = min(c.start, max(0.0, duration - 0.04))
        c.end = max(c.end, c.start + 0.04)


def _said(c: Caption, pieces: list | None) -> list[float]:
    if c.said:
        return c.said
    if pieces and 0 <= c.first <= c.last < len(pieces) and c.text.split() == [p.text for p in pieces[c.first:c.last + 1]]:
        return [pieces[c.first].start, pieces[c.last].end]
    return []


def check_timing(caps: list[Caption], settings: dict, pieces: list | None = None) -> None:
    """Timing problems, worked out again from scratch every time (call after fit, which resets the errors):
    errors for captions out of order, overlapping or squeezed to a flash; flags for a caption shown away from its
    words, or whose first or last word the aligner was unsure about."""
    tail = float(settings.get("tail", 0.0))
    min_gap = float(settings.get("min_gap", 0.15))
    for c in caps:
        c.flags = [f for f in c.flags if not f.startswith(TIMING_FLAGS)]
        c.errors = [e for e in c.errors if not e.startswith(TIMING_ERRORS)]
    for k, c in enumerate(caps):
        prev = caps[k - 1] if k > 0 else None
        nxt = caps[k + 1] if k + 1 < len(caps) else None
        if prev is not None and c.start < prev.start - 0.0005:
            c.errors.append(f"out of order: starts at {c.start:.2f} s, before caption {k} (at {prev.start:.2f} s); "
                            "captions must be in time order")
        elif prev is not None and c.start < prev.end - 0.0005:
            c.errors.append(f"overlaps caption {k} by {prev.end - c.start:.2f} s")
        if c.edited and c.end - c.start < MIN_SHOW:
            c.errors.append(f"on screen only {c.end - c.start:.2f} s, too short to read: give it more time, or join it "
                            "with the caption next to it")
        said = _said(c, pieces)
        if pieces and 0 <= c.first <= c.last < len(pieces):   # the words it shows, if they are still the same ones
            p0, p1 = pieces[c.first], pieces[c.last]
            if not said or (abs(p0.start - said[0]) < 0.02 and abs(p1.end - said[1]) < 0.02):
                c.unsure = min(p0.conf, p1.conf) < LOW_CONF
        moved = bool(c.edited and said and (abs(c.start - said[0]) > TIME_TOL or c.end < said[1] - TIME_TOL))
        if c.unsure and not moved:                           # still worth a look until someone sets its times
            c.flags.append("timing unsure")
        if not said or not c.edited:
            continue
        s0, s1 = said
        if c.start < s0 - TIME_TOL:
            c.flags.append(f"starts {s0 - c.start:.2f} s before its first word is said")
        elif c.start > s0 + TIME_TOL:
            c.flags.append(f"starts {c.start - s0:.2f} s after its first word is said")
        allowed = s1 + tail
        if nxt is not None and nxt.start - allowed < min_gap:
            allowed = max(allowed, nxt.start)               # a short pause is bridged
        if c.end > allowed + TIME_TOL:
            c.flags.append(f"stays {c.end - (s1 + tail):.2f} s after its last word ends")
        elif c.end < s1 - TIME_TOL:
            c.flags.append(f"ends {s1 - c.end:.2f} s before its last word ends")


def fit(c: Caption, lay: Layout, settings: dict) -> None:
    """Draw the caption, check its pixels against the box; shrink a lone word that is too wide; record problems."""
    c.errors = [e for e in textmod.problems(c.text, settings)]
    c.flags = [f for f in c.flags if not f.startswith("shrunk")]
    miss = missing_chars(c.text, lay.style)
    if miss:
        c.errors.append("the font has no " + " ".join(sorted(set(miss))))
    p = place(render(c.text, lay.style), lay.frame)
    if not p.problems:
        c.scale, c.ink = 1.0, list(p.ink)
        return
    lo = float(settings.get("min_scale", 0.8))
    if len(c.text.split()) > 1:
        c.scale, c.ink = 1.0, list(p.ink)
        c.errors += p.problems
        return
    small = place(render(c.text, lay.style.scaled(lo)), lay.frame)
    if small.problems:
        c.scale, c.ink = lo, list(small.ink)
        c.errors += [pr + f" even at {int(lo * 100)}% size" for pr in small.problems]
        return
    best, hi = (lo, small), 1.0
    for _ in range(7):                                       # the largest size that still fits
        mid = (lo + hi) / 2
        pm = place(render(c.text, lay.style.scaled(mid)), lay.frame)
        if pm.problems:
            hi = mid
        else:
            lo, best = mid, (mid, pm)
    c.scale = int(best[0] * 100) / 100.0
    final = place(render(c.text, lay.style.scaled(c.scale)), lay.frame)
    c.ink = list(final.ink)
    c.flags.append(f"shrunk to {int(round(c.scale * 100))}% to fit")


def summary(caps: list[Caption]) -> dict:
    errors = [{"caption": k, "text": c.text, "errors": c.errors} for k, c in enumerate(caps) if c.errors]
    flags = [{"caption": k, "text": c.text, "flags": c.flags} for k, c in enumerate(caps) if c.flags]
    widest = max((c.ink[2] - c.ink[0] for c in caps if len(c.ink) == 4), default=0)
    return {"ok": not errors, "captions": len(caps), "errors": errors, "flags": flags, "widest_px": widest}
