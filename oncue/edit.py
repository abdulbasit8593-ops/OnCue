"""Changing captions by hand (in the app, or by Claude through the job file): new words, split, merge, move, delete.

Every change is checked again (rules, box and timing) right away, and the job remembers that its captions were
edited, so a later run keeps them instead of making them again (unless asked to rebuild).

Times after an edit come from the words themselves wherever possible: a caption's words are matched to the words that
were heard (also after a spelling fix), so a split happens exactly where the second half starts being said. A word
typed in that was never heard shares time with its neighbours, always inside the caption's own start and end (also
when those were set by hand) and with enough time to be read; it never gets a sliver of time past the caption's end.
"""
from __future__ import annotations

from . import align, captions as capmod, text as textmod
from .captions import Caption

MIN_LEN = 0.04


class EditError(ValueError):
    pass


def _pieces(job, settings):
    return textmod.clean_words(job.data.get("words") or [], settings).pieces


def _heard(c: Caption, pieces) -> tuple[int, list]:
    """The heard words behind a caption: (index of the first, the pieces)."""
    if 0 <= c.first <= c.last < len(pieces):
        return c.first, pieces[c.first:c.last + 1]
    lo, hi = (c.said if c.said else [c.start, c.end])
    idx = [k for k, p in enumerate(pieces) if p.end > lo + 0.01 and p.start < hi - 0.01]
    return (idx[0], pieces[idx[0]:idx[-1] + 1]) if idx else (-1, [])


MIN_WORD = 0.12          # the least time a word typed in by hand gets when it has to share


class _Block:
    """Consecutive words of a caption that get their time together: one heard word (fixed), or words that share a
    stretch of time by letters."""
    __slots__ = ("words", "start", "end", "fixed", "idx")

    def __init__(self, words, start, end, fixed=False, idx=-1):
        self.words, self.start, self.end, self.fixed, self.idx = list(words), start, end, fixed, idx

    def need(self) -> float:
        return MIN_LEN if self.fixed else MIN_WORD * len(self.words)


def word_times(c: Caption, words: list[str], pieces) -> list[tuple[float, float, int]]:
    """(start, end, piece index or -1) for each word of a caption's (possibly retyped) text, in order and inside the
    caption's own start and end.
      - a word that matches a heard word takes its time (moved along if the caption itself was moved by hand)
      - between two matches, as many new words as heard words are taken one for one (a word retyped: "one" -> "uno")
      - otherwise new words share the heard words' time there, or the gap between their neighbours
      - a stretch too short for its words to be read (say words typed after the last word heard) borrows time from
        its neighbours: they are merged and share the time by letters."""
    first, heard = _heard(c, pieces)
    n = len(words)
    lo = c.start
    hi = max(c.end, c.start + MIN_LEN)                  # never past the caption's own end (the next one may start)
    said = c.said or ([heard[0].start, heard[-1].end] if heard else [lo, hi])
    shift = c.start - said[0] if abs(c.start - said[0]) > capmod.TIME_TOL else 0.0      # moved by hand

    def heard_time(j: int) -> tuple[float, float]:
        a = min(max(heard[j].start + shift, lo), hi)
        return a, min(max(heard[j].end + shift, a), hi)
    pairs = [(i, j) for i, j, _ in (align.match_words(words, [p.text for p in heard]) if heard else [])]
    anchors = [(-1, -1)] + pairs + [(n, len(heard))]
    blocks: list[_Block] = []
    for (i0, j0), (i1, j1) in zip(anchors, anchors[1:]):
        if 0 <= i0 < n:
            blocks.append(_Block([i0], *heard_time(j0), fixed=True, idx=first + j0))
        new, old = list(range(i0 + 1, i1)), list(range(j0 + 1, j1))
        if not new:
            continue
        if len(new) == len(old):
            for i, j in zip(new, old):
                blocks.append(_Block([i], *heard_time(j), fixed=True, idx=first + j))
        elif old:
            blocks.append(_Block(new, heard_time(old[0])[0], heard_time(old[-1])[1]))
        else:
            blocks.append(_Block(new, None, None))           # nothing heard here: the gap between its neighbours
    for k, b in enumerate(blocks):
        if b.start is None:
            b.start = blocks[k - 1].end if k > 0 else lo
            nxt = next((x.start for x in blocks[k + 1:] if x.start is not None), hi)
            b.end = max(b.start, nxt)
    while len(blocks) > 1:                                   # too short to read: borrow from a neighbour
        k = next((k for k, b in enumerate(blocks) if b.end - b.start < b.need() - 1e-9), None)
        if k is None:
            break
        room = [(blocks[x].end - blocks[x].start - blocks[x].need(), x) for x in (k - 1, k + 1) if 0 <= x < len(blocks)]
        x = max(room)[1]
        a, b = sorted((k, x))
        blocks[a:b + 1] = [_Block(blocks[a].words + blocks[b].words, min(blocks[a].start, blocks[b].start),
                                  max(blocks[a].end, blocks[b].end))]
    out: list[tuple[float, float, int]] = [(lo, lo, -1)] * n
    for b in blocks:
        if b.fixed:
            out[b.words[0]] = (b.start, b.end, b.idx)
            continue
        total = sum(len(words[i]) + 1 for i in b.words)
        t, span = b.start, max(0.0, b.end - b.start)        # too little time is reported by the timing check
        for i in b.words:
            t1 = t + span * (len(words[i]) + 1) / total
            out[i] = (t, t1, -1)
            t = t1
    return out


def _part(text_words: list[str], times, start: float, end: float) -> Caption:
    idx = [t[2] for t in times if t[2] >= 0]
    return Caption(" ".join(text_words), start, end, idx[0] if idx else -1, idx[-1] if idx else -1, edited=True,
                   said=[times[0][0], times[-1][1]])


def _bridge(parts: list[Caption], settings: dict) -> list[Caption]:
    """A pause shorter than min_gap between the parts of one caption is bridged (a blank that short is a flicker)."""
    min_gap = float(settings.get("min_gap", 0.15))
    for x, y in zip(parts, parts[1:]):
        if 0 < y.start - x.end < min_gap:
            x.end = y.start
    return parts


def _resplit(c: Caption, words: list[str], settings: dict, lay, pieces) -> list[Caption]:
    """Typed text longer than one caption allows: break it up with the same rules as everything else, each part
    timed by its own words."""
    times = word_times(c, words, pieces)
    tmp = [textmod.Piece(w, t0, t1, brk=textmod.break_strength(w)) for w, (t0, t1, _) in zip(words, times)]
    out = []
    groups = capmod.group(tmp, settings, lay)
    for n, (i, j) in enumerate(groups):
        start = c.start if n == 0 else times[i][0]
        end = c.end if n == len(groups) - 1 else times[j - 1][1]
        out.append(_part(words[i:j], times[i:j], start, max(start + MIN_LEN, end)))
    return _bridge(out, settings)


def apply(job, op: str, settings: dict, index: int = -1, **kw) -> dict:
    """Apply one edit; returns the job's new check summary."""
    caps = job.captions()
    pieces = _pieces(job, settings)
    n = len(caps)
    if op != "rebuild" and op != "add" and not 0 <= index < n:
        raise EditError("no such caption")
    lay = capmod.layout_for(job.info.width, job.info.height, settings)
    if op == "text":
        new = textmod.tidy(str(kw.get("text", "")), settings)
        if not new:
            raise EditError("a caption needs at least one word (use delete to remove it)")
        c = caps[index]
        words = new.split()
        if len(words) > int(settings.get("max_words", 4)) or (len(words) > 1 and not capmod.fits(new, lay)):
            caps[index:index + 1] = _resplit(c, words, settings, lay, pieces)      # too long for one caption
        else:
            c.said = c.said or capmod._said(c, pieces)       # before the text changes: the words it covers
            c.text, c.edited = new, True
    elif op == "split":
        c = caps[index]
        words = c.text.split()
        at = int(kw.get("at", len(words) // 2))
        if not 0 < at < len(words):
            raise EditError("split between two words")
        times = word_times(c, words, pieces)
        cut_a = max(c.start + MIN_LEN, min(times[at - 1][1], c.end - MIN_LEN))
        a = _part(words[:at], times[:at], c.start, cut_a)
        b = _part(words[at:], times[at:], max(cut_a, min(times[at][0], c.end - MIN_LEN)), c.end)
        caps[index:index + 1] = _bridge([a, b], settings)
    elif op == "merge":
        if index + 1 >= n:
            raise EditError("there is no caption after this one")
        a, b = caps[index], caps[index + 1]
        joined = f"{a.text} {b.text}"
        most = int(settings.get("max_words", 4))
        if len(joined.split()) > most:
            raise EditError(f"joined, it would have {len(joined.split())} words (the most is {most})")
        if not capmod.fits(joined, lay):
            raise EditError("joined, it would not fit inside the box on one line")
        gap = (b.said[0] if b.said else b.start) - (a.said[1] if a.said else a.end)
        if gap > float(settings.get("pause_split", 0.3)):
            raise EditError(f"there is a {gap:.1f} s pause between them: joined, the caption would stay on screen "
                            "through the silence")
        said = [a.said[0] if a.said else a.start, b.said[1] if b.said else b.end]
        m = Caption(joined, a.start, b.end, a.first if a.first >= 0 else -1, b.last if b.last >= 0 else -1,
                    edited=True, said=said)
        caps[index:index + 2] = [m]
    elif op == "time":
        c = caps[index]
        start = float(kw.get("start", c.start))
        end = float(kw.get("end", c.end))
        lo = caps[index - 1].start + MIN_LEN if index > 0 else 0.0
        hi = caps[index + 1].end - MIN_LEN if index + 1 < n else max(end, start + MIN_LEN)
        start = max(lo, min(start, hi - MIN_LEN))
        end = max(start + MIN_LEN, min(end, hi))
        c.start, c.end, c.edited = start, end, True
        if index > 0 and caps[index - 1].end > start:     # the neighbours give way
            caps[index - 1].end, caps[index - 1].edited = start, True
        if index + 1 < n and caps[index + 1].start < end:
            caps[index + 1].start, caps[index + 1].edited = end, True
    elif op == "delete":
        del caps[index]
    elif op == "rebuild":
        job.data["edited"] = False
        job.data.pop("captions", None)
        return None
    else:
        raise EditError(f"unknown edit: {op}")
    for c in caps:                                       # keep the hand-set times exactly
        if not c.said:
            c.said = list(capmod._said(c, pieces)) or []
        c.edited = True
    capmod.set_times(caps, pieces, settings, job.info.duration)
    for c in caps:
        capmod.fit(c, lay, settings)
    capmod.check_timing(caps, settings, pieces)
    with job.lock:
        job.data["captions"] = [c.to_dict() for c in caps]
        job.data["edited"] = True
        job.data.pop("dropped_edits", None)
        chk = capmod.summary(caps)
        chk["notes"] = job.data.get("text_notes") or []
        job.data["check"] = chk
    return chk
