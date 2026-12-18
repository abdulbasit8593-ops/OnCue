"""Where captions break: at most N words, one line that fits the box, broken where a person would break it.

Words are first cut into stretches at hard stops (the end of a lyric/script line, or a pause long enough that the
screen should go blank). Inside a stretch every possible grouping is scored and the cheapest one is kept (dynamic
programming, so the best answer is always found, not just a good one). The score:

  - size: 3 words is ideal, 4 fine, 2 acceptable, 1 only when it can't be helped
  - a caption should end where the speaker breaks: a full stop or a pause (reward), a comma (smaller reward)
  - a caption should not end on "the", "to", "and"... in the middle of a sentence, nor split one written word
    (money-back), a rewritten number ($19 99), a number from its unit (30 days) or a keep-together phrase
  - a caption should not carry a full stop or a pause inside it
  - a caption wider than the box is not allowed at all (a single word too wide on its own is allowed, and shrunk later)
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Callable

from .text import Piece

INF = float("inf")
# A caption that ends on one of these, mid-sentence, leaves the reader hanging ("...and the" / "...to"); an article or
# a possessive is the worst ("...in the | right place"): it belongs to the word after it.
ENDS_WORST = {"a", "an", "the", "my", "your", "our", "their"}
ENDS_BADLY = set("""a an the my your his her its our their this that these those and or but nor so to of in on at for
from by with as into onto about than then if because while although though unless until since whether without within
through across after before during under over between against toward towards around among upon via per like is are
was were be been am do does did has have had will would can could should shall may might must not no very just
dont cant wont isnt arent wasnt werent didnt doesnt havent hasnt couldnt wouldnt shouldnt whose""".split())
# Ending on these is a little awkward but often fine ("If youre | on this page").
ENDS_WEAKLY = set("""i you he she we they it me him us them im ive id ill youre youve youd theyre theyve weve were
hes shes its thats theres whats who whom which what when where how why""".split())
FUNCTION_WORDS = ENDS_BADLY | ENDS_WEAKLY
SIZE_COST_4 = {1: 8.0, 2: 2.5, 3: 0.0, 4: 0.6}


@dataclass
class Rules:
    max_words: int = 4
    min_gap: float = 0.15
    pause_split: float = 0.3
    keep_together: list[list[str]] = field(default_factory=list)

    @classmethod
    def from_settings(cls, s: dict) -> "Rules":
        phrases = [norm(p).split() for p in (s.get("keep_together") or []) if norm(p).split()]
        return cls(max_words=int(s.get("max_words", 4)), min_gap=float(s.get("min_gap", 0.15)),
                   pause_split=float(s.get("pause_split", 0.3)), keep_together=[p for p in phrases if len(p) > 1])


def norm(text: str) -> str:
    return re.sub(r"[^\w\s$%&]", "", str(text).lower()).strip()


def size_cost(n: int, max_words: int) -> float:
    if max_words == 4:
        return SIZE_COST_4.get(n, 20.0)
    ideal = min(max_words, 3)
    if n == ideal:
        return 0.0
    if n == 1:
        return 8.0
    return 2.5 * (ideal - n) if n < ideal else 0.6 * (n - ideal)


def segments(pieces: list[Piece], rules: Rules) -> list[tuple[int, int]]:
    """Stretches of words between hard stops (line ends and real pauses)."""
    out, a = [], 0
    for k in range(len(pieces) - 1):
        gap = pieces[k + 1].start - pieces[k].end
        if pieces[k].brk >= 3 or gap >= rules.pause_split:
            out.append((a, k + 1))
            a = k + 1
    if pieces:
        out.append((a, len(pieces)))
    return out


def _phrase_cuts(pieces: list[Piece], rules: Rules) -> set[int]:
    """Boundaries (index of the word after the cut) that would split a keep-together phrase or a number+unit."""
    cuts: set[int] = set()
    words = [norm(p.text) for p in pieces]
    for ph in rules.keep_together:
        n = len(ph)
        for k in range(len(words) - n + 1):
            if words[k:k + n] == ph:
                cuts.update(range(k + 1, k + n))
    for k in range(len(words) - 1):                  # 30 days, 10 minutes, $40 off: a number stays with its unit
        if re.fullmatch(r"[$£€]?\d[\d:]*%?(st|nd|rd|th)?", words[k]) and words[k + 1] not in FUNCTION_WORDS:
            cuts.add(k + 1)
    return cuts


def choose(pieces: list[Piece], width: Callable[[int, int], float], limit: float, rules: Rules,
           banned: frozenset | set = frozenset()) -> list[tuple[int, int]]:
    """The best grouping of all pieces into captions, as (first, last+1) index pairs.
    `width(i, j)` estimates the pixel width of pieces[i:j] on one line; `limit` is the widest allowed."""
    cuts = _phrase_cuts(pieces, rules)
    out: list[tuple[int, int]] = []
    for a, b in segments(pieces, rules):
        out += _best(pieces, a, b, width, limit, rules, banned, cuts)
    return out


def _best(pieces, a, b, width, limit, rules, banned, cuts) -> list[tuple[int, int]]:
    n = b - a
    best = [INF] * (n + 1)
    back = [0] * (n + 1)
    best[0] = 0.0
    for j in range(1, n + 1):
        for size in range(1, min(rules.max_words, j) + 1):
            i = j - size
            if best[i] == INF:
                continue
            c = best[i] + cost(pieces, a + i, a + j, a, b, width, limit, rules, banned, cuts)
            if c < best[j]:
                best[j], back[j] = c, i
    if best[n] == INF:                               # only if every grouping was banned: one word per caption
        return [(k, k + 1) for k in range(a, b)]
    spans, j = [], n
    while j > 0:
        spans.append((a + back[j], a + j))
        j = back[j]
    return spans[::-1]


def cost(pieces, i, j, seg_a, seg_b, width, limit, rules, banned=frozenset(), cuts=frozenset()) -> float:
    if (i, j) in banned:
        return INF
    n = j - i
    c = 0.0
    if width(i, j) > limit:
        if n > 1:
            return INF
        c += 30.0                                    # a lone word too wide for the box: shrunk later, if needed
    if seg_b - seg_a > 1:
        c += size_cost(n, rules.max_words)
        dur = pieces[j - 1].end - pieces[i].start
        if n == 1 and dur < 0.3:
            c += 3.0                                 # a flash of one short word
        elif dur < 0.4:
            c += (0.4 - dur) * 5.0                   # very short captions are hard to read: prefer even ones
        if n == 1 and i > seg_a and pieces[i - 1].brk == 0 and pieces[i].start - pieces[i - 1].end < rules.min_gap:
            c += 2.5                                 # an orphan: the last word of a phrase left on its own ("place")
    for k in range(i, j - 1):                        # what the caption carries inside it
        p = pieces[k]
        if p.brk >= 2:
            c += 6.0
        elif p.brk == 1:
            c += 2.5
        gap = pieces[k + 1].start - p.end
        if gap >= rules.min_gap:
            c += 3.0 * min(1.0, gap / rules.pause_split)
    if j < seg_b:                                    # how good the break after it is
        last = pieces[j - 1]
        if last.brk >= 2:
            c -= 4.0
        elif last.brk == 1:
            c -= 2.0
        elif norm(last.text) in ENDS_WORST:
            c += 8.0
        elif norm(last.text) in ENDS_BADLY:
            c += 6.0
        elif norm(last.text) in ENDS_WEAKLY:
            c += 2.5
        c += last.glue
        if j in cuts:
            c += 8.0
        gap = max(0.0, pieces[j].start - last.end)
        c -= 3.0 * min(1.0, gap / rules.pause_split)
    return c
