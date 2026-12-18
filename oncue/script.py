"""Reading a script or song lyrics: lines of words, without the parts that are never said or sung.

Removed: section labels ([Verse 1], Chorus:, Chorus (x2):, (Bridge), ## Verse), anything in square brackets ([music],
[laughs]), *stage directions* (a whole line in asterisks, or a cue such as *laughs* or *music*; a sung word written
*maybe* for emphasis is kept, and so is a censored word like f*cking), and speaker labels at the start of a line:
role words (VO:, Narrator:, Singer:) and names in capitals when the line goes on in lower case (JOHN: hi).
A line written all in capitals keeps every word ("I SAID: GO AWAY" is sung as is). Kept: words in (round brackets),
because in lyrics those are usually backing vocals that are sung. Repeats are expanded:
    a line ending in (x2) / (2x) / [x2] / " x2" is sung twice;  [Chorus x2] repeats the block under it.
When in doubt a word is kept: a word that isn't sung costs little (it is flagged), a sung word left out is lost.
A script file next to a video is found automatically: clip.mp4 + clip.txt (or clip.lyrics.txt).
"""
from __future__ import annotations

import re
from pathlib import Path

STRONG = r"verse|chorus|pre[- ]?chorus|post[- ]?chorus|bridge|intro|outro|hook|refrain|interlude|instrumental"
WEAK = r"break|breakdown|drop|solo|coda|tag|ad[- ]?libs?|spoken|rap|part|scene"
ANY = f"{STRONG}|{WEAK}"
_TIMES = r"(?:\s*[\(\[]?\s*(?:[x×]\s*\d|\d\s*[x×])\s*[\)\]]?)?"         # x2, (x2), [2x]
SECTION = re.compile(
    r"^\s*(?:"
    r"\[[^\]]*\]"                                                  # [Verse 1], [Instrumental], [x2] ...
    rf"|\((?=[^)]*\b(?:{ANY})\b)[^)]*\)"                            # (Chorus)
    rf"|(?:[\w-]+\s+)?(?:{ANY})(?:\s+\d+)?{_TIMES}\s*:"              # Verse 1:  Final Chorus:  Chorus (x2):
    rf"|(?:{ANY})\s+\d+{_TIMES}"                                       # Part 2
    rf"|(?:{STRONG}){_TIMES}"                                           # Chorus
    r")\s*$", re.I)
HEADING = re.compile(r"^\s*#+\s*")                                 # ## Verse 1 (lyrics pasted from a chat answer)
LIST_MARK = re.compile(r"^\s*(?:[-•]\s+|\d{1,2}[.)]\s+)")                # "- line" or "1. line": a list, not sung
CUES = re.compile(r"\b(?:laugh|chuckl|giggl|sigh|music|instrumental|applause|clap|cough|whisper|breath|inhal|exhal"
                  r"|gasp|groan|sob|cry|crying|scream|hum|humming|sniff|smil|pause|beat|spoken|beatbox|silence|outro"
                  r"|intro|fade|clears? throat)", re.I)
# (x2) [2x] at the end of a line, or a bare x2 standing on its own ("the max 2" is not a repeat)
REPEAT = re.compile(r"(?:[\(\[]\s*(?:[x×]\s*(\d)|(\d)\s*[x×])\s*[\)\]]|(?<!\S)[x×]\s?(\d))\s*$", re.I)
SQUARE = re.compile(r"\[[^\]]*\]")
STARRED = re.compile(r"(?<![\w*])\*([^*\n]+)\*(?![\w*])")
ROLE = re.compile(r"^\s*(?i:vo|v\.o\.|narrator|host|speaker|avatar|voice ?over|singer|lead|backing(?: vocals)?|both|all"
                  r"|male|female)(?:\s*\d+)?\s*:\s+")
CAPS_LABEL = re.compile(r"^\s*(?!(?:OK|OKAY|NO|YES|YEAH|HEY|OH|WOW|WAIT|LISTEN|LOOK|NOW|SO|AND|BUT|STOP|GO)\s*:)"
                        r"[A-Z][A-Z0-9.'-]*(?: [A-Z0-9][A-Z0-9.'-]*){0,2}(?:\s*\d+)?\s*:\s+(?=.*[a-z])")
BOLD = re.compile(r"\*\*\*?([^*\n]+?)\*?\*\*")                     # **bold** (lyrics pasted from a chat answer)


def parse(text: str) -> list[list[str]]:
    """Script text -> lines, each a list of words (punctuation kept on the words; it helps place breaks)."""
    out: list[list[str]] = []
    block: list[list[str]] = []
    block_repeat = 1

    def flush():
        nonlocal block, block_repeat
        for _ in range(block_repeat):
            out.extend([list(x) for x in block])
        block, block_repeat = [], 1

    for raw in text.replace("\r\n", "\n").replace("\r", "\n").split("\n"):
        line = LIST_MARK.sub("", BOLD.sub(r"\1", raw)).strip()
        heading = bool(HEADING.match(line))
        line = HEADING.sub("", line)
        if not line:
            continue
        if SECTION.match(line) or heading:                     # a label (a markdown heading: a label or a title)
            flush()
            m = re.search(r"[x×]\s*(\d)|(\d)\s*[x×]", line, re.I)
            n = int(m.group(1) or m.group(2)) if m else 1
            block_repeat = n if 1 < n <= 8 else 1
            continue
        times = 1
        m = REPEAT.search(line)
        if m and re.search(r"\w", line[:m.start()]):
            times = max(1, min(8, int(next(g for g in m.groups() if g))))
            line = line[:m.start()]
        line = SQUARE.sub(" ", line)
        whole = STARRED.fullmatch(line.strip())
        line = "" if whole else STARRED.sub(lambda m: " " if CUES.search(m.group(1)) else f" {m.group(1)} ", line)
        line = ROLE.sub("", line)
        line = CAPS_LABEL.sub("", line)
        line = line.replace("(", " ").replace(")", " ")
        words = [w for w in line.split() if re.search(r"\w", w)]
        for _ in range(times):
            if words:
                block.append(list(words))
    flush()
    return out


def find_for(video: Path) -> Path | None:
    """clip.mp4 -> clip.lyrics.txt, clip.script.txt or clip.txt in the same folder."""
    for name in (f"{video.stem}.lyrics.txt", f"{video.stem}.script.txt", f"{video.stem}.txt"):
        p = video.with_name(name)
        if p.is_file():
            return p
    return None


def read(path: Path) -> str:
    """A text file in whatever encoding Windows tools save: UTF-8, UTF-16 (Notepad's "Unicode") or ANSI (cp1252)."""
    raw = Path(path).read_bytes()
    if raw.startswith((b"\xff\xfe", b"\xfe\xff")):
        return raw.decode("utf-16")
    if len(raw) >= 4 and raw.count(0) * 3 > len(raw):       # UTF-16 without a BOM: every other byte is 0 for text
        le = raw[1::2].count(0) >= raw[0::2].count(0)
        return raw.decode("utf-16-le" if le else "utf-16-be", "replace")
    for enc in ("utf-8-sig", "cp1252"):
        try:
            return raw.decode(enc)
        except UnicodeDecodeError:
            continue
    return raw.decode("latin-1")


def words_of(lines: list[list[str]]) -> list[tuple[str, int]]:
    """Flatten to (word, line number)."""
    return [(w, i) for i, line in enumerate(lines) for w in line]
