"""What a caption may say: banned characters, plain punctuation, numbers, spellings and case.

Each spoken word becomes one or more *pieces* (one displayed word each) with its own time. Punctuation is used only
to decide where captions should break, then removed: a full stop is a strong place to break, a comma a good one.

Rules applied, in order:
  1. every character is made plain first: anything that looks like a banned mark becomes that mark (’ ‘ ′ ʼ -> ',
     – — ‐ − -> -, … ․ · • -> ., ‚ ， ¸ -> ,, ∗ ✱ -> *), so banning ' also bans ’; invisible characters (soft hyphens,
     zero-width joiners, direction marks, emoji variation selectors) are dropped; odd spaces become plain spaces
  2. fixed spellings from settings["replace"] ({"acma": "Acme"}); fixing twice changes nothing
  3. numbers and web addresses that would lose meaning without their . or , are rewritten:
       1,000 -> 1000     $19.99 -> $19 99     2.5 -> 2 point 5     example.com -> example dot com
  4. a hyphen or dash inside a word becomes a space (money-back -> money back; the parts stay together if they fit)
  5. banned characters (- , . * ' by default) and other marks in settings["strip"] are removed; 3:30 keeps its colon
     and 24/7 or 1/2 keep their slash (a slash on its own, like a line break in lyrics, is removed)
  6. case (as_is | upper | lower)
"""
from __future__ import annotations

import json
import re
import unicodedata
from dataclasses import dataclass, field
from functools import lru_cache

ABBREV = {"dr", "mr", "mrs", "ms", "st", "vs", "etc", "jr", "sr", "prof", "no", "approx", "mt", "ft", "inc", "co", "ltd"}
TLDS = "com|net|org|co|io|us|uk|ca|au|shop|store|app|ai|tv|me|info|biz|health|life|care"
GLUE_SPLIT = 10.0         # cost of splitting the parts of one written word (money-back) across two captions
GLUE_NUMBER = 16.0        # cost of splitting a rewritten number or web address ($19 99) across two captions


# ----------------------------------------------------------------------------- plain characters
_DOT_WORDS = ("FULL STOP", "ELLIPSIS", "DOT LEADER", "MIDDLE DOT", "DOT OPERATOR", "HYPHENATION POINT")
_QUOTE_LIKE = {"PRIME", "REVERSED PRIME", "ACUTE ACCENT", "GRAVE ACCENT", "FULLWIDTH GRAVE ACCENT",
               "HEBREW PUNCTUATION GERESH", "LATIN SMALL LETTER SALTILLO", "LATIN CAPITAL LETTER SALTILLO"}
_DASH_NAMES = {"MINUS SIGN", "HEAVY MINUS SIGN", "HORIZONTAL BAR", "HORIZONTAL LINE EXTENSION"}
_BOX_DASH = re.compile(r"BOX DRAWINGS (?:LIGHT|HEAVY)(?: (?:DOUBLE|TRIPLE|QUADRUPLE) DASH)? HORIZONTAL")
_INVISIBLE_MARKS = {0x034F, 0x180B, 0x180C, 0x180D, 0x180F}        # combining grapheme joiner, Mongolian selectors


def _plain_char(ch: str) -> str:
    """The plain form of one character. Look-alikes are found by what Unicode calls them (every "... COMMA",
    "... FULL STOP", "... ASTERISK", dash, apostrophe and quotation mark), so rare variants are caught too."""
    o = ord(ch)
    if o < 0x80:
        if ch == "`":
            return "'"
        return ch if ch.isprintable() or ch == "\n" else " "
    cat = unicodedata.category(ch)
    if cat == "Cf" or 0xFE00 <= o <= 0xFE0F or 0xE0100 <= o <= 0xE01EF or o in _INVISIBLE_MARKS:
        return ""                    # invisible: soft hyphen, zero-width (non-)joiner, direction marks, selectors
    if cat in ("Zs", "Zl", "Zp", "Cc"):
        return " "
    if cat[0] not in "PS" and cat != "Lm" and o not in (0xA78B, 0xA78C):
        return ch                    # letters, digits and accents stay as they are
    name = unicodedata.name(ch, "")
    if "ASTERISK" in name or "ASTERISM" in name or name in ("ARABIC FIVE POINTED STAR", "FLOWER PUNCTUATION MARK"):
        return "*"
    if name.startswith("MODIFIER LETTER") and any(w in name for w in ("APOSTROPHE", "COMMA", "PRIME", "ACUTE", "GRAVE",
                                                                      "VERTICAL LINE")):
        return "'"
    if "APOSTROPHE" in name or name in _QUOTE_LIKE or ("SINGLE" in name and "QUOTATION MARK" in name
                                                        and "ANGLE" not in name):
        return "'"
    if "QUOTATION MARK" in name or "DOUBLE PRIME" in name or "TRIPLE PRIME" in name or name == "DITTO MARK":
        return '"'
    if "COMMA" in name or name in ("CEDILLA", "OGONEK"):
        return ","
    if name == "HORIZONTAL ELLIPSIS":
        return "..."
    if any(w in name for w in _DOT_WORDS) or ("BULLET" in name and "HYPHEN" not in name) or name == "DOT ABOVE":
        return "."
    if (cat == "Pd" or name in _DASH_NAMES or _BOX_DASH.fullmatch(name)
            or (re.search(r"\b(?:HYPHEN|DASH)\b", name) and "VERTICAL" not in name)):
        return "-"
    k = unicodedata.normalize("NFKC", ch)        # fullwidth and small forms: ！ -> !, ＆ -> &
    if k != ch and k.isascii() and not any(c.isalnum() for c in k):
        return k
    return ch


class _PlainTable(dict):
    """A str.translate table that works out each character's plain form the first time it is seen."""

    def __missing__(self, cp: int) -> str:
        v = _plain_char(chr(cp))
        self[cp] = v
        return v


_PLAIN = _PlainTable()


def plain(text: str) -> str:
    return unicodedata.normalize("NFC", text).translate(_PLAIN)


# ----------------------------------------------------------------------------- pieces
@dataclass
class Piece:
    """One displayed word."""
    text: str
    start: float
    end: float
    brk: int = 0           # break after it: 0 none, 1 clause (, ; : dash /), 2 sentence (. ! ?), 3 end of a script line
    glue: float = 0.0      # cost of a caption break right after it (parts of one written word stick together)
    word: int = -1         # which source word it came from
    conf: float = 1.0      # how sure the timing is (1 = sure)

    def to_dict(self) -> dict:
        return {"text": self.text, "start": round(self.start, 3), "end": round(self.end, 3), "brk": self.brk,
                "word": self.word}


@dataclass
class CleanResult:
    pieces: list[Piece]
    notes: list[dict] = field(default_factory=list)     # rewrites a person may want to check


def break_strength(raw: str) -> int:
    """How strongly the punctuation at the end of a written word asks for a caption break."""
    core = plain(raw).strip().rstrip("\"')]}")
    if not core:
        return 0
    if core.endswith(("!", "?")):
        return 2
    if core.endswith("."):
        word = core.rstrip(".").lower().lstrip("(\"'")
        if word in ABBREV or re.fullmatch(r"(?:[a-z]\.)+[a-z]?", word) or re.fullmatch(r"\d+", word):
            return 0 if not core.endswith("...") else 1
        return 2
    if core.endswith((",", ";", ":", "-", "/", "|")):
        return 1
    return 0


def _rewrite_numbers(s: str, banned: str) -> tuple[str, bool]:
    """Returns the text and whether something worth a second look changed (1,000 -> 1000 is not)."""
    if "," in banned:
        while True:                                                   # 1,000,000 -> 1000000
            t = re.sub(r"(\d),(\d{3})(?!\d)", r"\1\2", s)
            if t == s:
                break
            s = t
    before = s
    if "." in banned:
        s = re.sub(r"([$£€])(\d+)\.(\d{2})(?!\d)", r"\1\2 \3", s)       # $19.99 -> $19 99
        s = re.sub(r"(?<![\d.])(\d+)\.(\d+)(?![\d.])", r"\1 point \2", s)   # 2.5 -> 2 point 5
        s = re.sub(rf"\b([A-Za-z0-9][A-Za-z0-9-]*)\.({TLDS})\b", r"\1 dot \2", s, flags=re.I)   # a.com -> a dot com
    return s, s != before


def clean_word(raw: str, settings: dict, replace: bool = True) -> tuple[list[str], bool]:
    """A written word -> the displayed word(s); also whether a number/address was rewritten (worth a note)."""
    banned = plain(settings.get("banned", "-,.*'"))
    drop = set(banned) | set(plain(settings.get("strip", "")))
    s = plain(raw)
    if replace:
        s = apply_replacements(s, settings.get("replace") or {})
    s, rewritten = _rewrite_numbers(s, banned)
    if ":" in drop and ":" not in banned:
        s = re.sub(r"(\d):(\d)", "\\1\u0001\\2", s)                    # keep the colon in 3:30
    if "/" in drop and "/" not in banned:
        s = re.sub(r"(?<=[^\W_])/(?=[^\W_])", "\u0002", s)            # keep 24/7, 1/2, and/or
    if "-" in banned:
        s = re.sub(r"(?<=\w)-(?=\w)", " ", s)                         # money-back -> money back
    s = "".join((" " if ch == "-" else "") if ch in drop else ch for ch in s)
    s = s.replace("\u0001", ":").replace("\u0002", "/")
    case = settings.get("case", "as_is")
    if case == "upper":
        s = s.upper()
    elif case == "lower":
        s = s.lower()
    parts = [p for p in s.split() if re.search(r"\w", p) or p in ("&", "+")]
    return parts, rewritten


# ----------------------------------------------------------------------------- fixed spellings
@lru_cache(maxsize=64)
def _replacer(table_json: str):
    """One pattern for all fixed spellings, longest first. A replacement that is already in place is matched as itself
    and left alone, so fixing twice changes nothing: with {"open": "open source"}, "open source" stays "open source"."""
    rules: dict[str, str] = {}
    for k, v in json.loads(table_json):
        k, v = " ".join(plain(str(k)).split()), " ".join(plain(str(v)).split())
        if k:
            rules[k.lower()] = v
    if not rules:
        return None, {}
    keep = {v.lower() for v in rules.values() if v and v.lower() not in rules}
    alts = sorted(set(rules) | keep, key=len, reverse=True)
    pattern = re.compile(r"(?<!\w)(?<!\w')(?:" + "|".join(r"\s+".join(re.escape(w) for w in a.split()) for a in alts)
                         + r")(?!\w)", re.I)                     # whole words; 'acma' in quotes counts too
    return pattern, rules


def apply_replacements(s: str, table: dict) -> str:
    """Fixed spellings, whole words or phrases, any case ("Acma's" -> "Acme's")."""
    if not table:
        return s
    pattern, rules = _replacer(json.dumps(sorted((str(k), str(v)) for k, v in table.items())))
    if pattern is None:
        return s

    def sub(m: re.Match) -> str:
        found = " ".join(m.group(0).lower().split())
        return rules[found] if found in rules else m.group(0)
    return pattern.sub(sub, s)


def clean_words(words: list[dict], settings: dict) -> CleanResult:
    """Source words ({w, start, end, conf?, line?}) -> pieces ready to be grouped into captions."""
    pieces: list[Piece] = []
    notes: list[dict] = []
    table = settings.get("replace") or {}
    phrase_table = {" ".join(plain(k).lower().split()): v for k, v in table.items() if len(str(k).split()) > 1}
    for i, w in enumerate(words):
        raw = str(w.get("w", ""))
        start, end = float(w["start"]), float(w["end"])
        brk = break_strength(raw)
        parts, rewritten = clean_word(raw, settings)
        nxt = words[i + 1] if i + 1 < len(words) else None
        if nxt is not None and w.get("line", -1) != nxt.get("line", -1) and w.get("line", -1) >= 0:
            brk = 3
        if not parts:                                    # a lone "-" or "...": only its break survives
            if pieces:
                pieces[-1].brk = max(pieces[-1].brk, brk)
            continue
        if rewritten:
            notes.append({"t": round(start, 2), "kind": "rewritten", "from": plain(raw).strip(), "to": " ".join(parts)})
        weights = [max(1, len(p)) for p in parts]
        total = float(sum(weights))
        t = start
        for k, (p, wt) in enumerate(zip(parts, weights)):
            t1 = end if k == len(parts) - 1 else t + (end - start) * wt / total
            last = k == len(parts) - 1
            pieces.append(Piece(text=p, start=t, end=t1, brk=brk if last else 0,
                                glue=0.0 if last else (GLUE_NUMBER if rewritten else GLUE_SPLIT),
                                word=i, conf=float(w.get("conf", 1.0) or 0.0)))
            t = t1
    if phrase_table:
        _replace_phrases(pieces, phrase_table)
    return CleanResult(pieces, notes)


def _replace_phrases(pieces: list[Piece], table: dict) -> None:
    """Multi-word fixed spellings ("back pack" -> "backpack"): matched on the displayed words."""
    for src, dst in sorted(table.items(), key=lambda kv: -len(kv[0])):
        n = len(src.split())
        dst_parts = str(dst).split()
        k = 0
        while k + n <= len(pieces):
            window = " ".join(p.text.lower() for p in pieces[k:k + n])
            if window == src and dst_parts:
                group = pieces[k:k + n]
                a, b = group[0].start, group[-1].end
                new = []
                for m, part in enumerate(dst_parts):
                    t0 = a + (b - a) * m / len(dst_parts)
                    t1 = a + (b - a) * (m + 1) / len(dst_parts)
                    last = m == len(dst_parts) - 1
                    new.append(Piece(part, t0, t1, brk=group[-1].brk if last else 0,
                                     glue=group[-1].glue if last else GLUE_SPLIT, word=group[0].word,
                                     conf=min(p.conf for p in group)))
                pieces[k:k + n] = new
                k += len(new)
            else:
                k += 1


# ----------------------------------------------------------------------------- checks
def problems(text: str, settings: dict) -> list[str]:
    """Why a caption text breaks the rules (empty list = fine)."""
    out = []
    raw_banned = set(plain(settings.get("banned", "-,.*'")))
    bad = sorted({ch for ch in text if any(c in raw_banned for c in plain(ch))})
    if bad:
        out.append("has " + " ".join(repr(c) for c in bad))
    if any(_plain_char(ch) == "" for ch in text):
        out.append("has invisible characters")
    n = len(text.split())
    if n > int(settings.get("max_words", 4)):
        out.append(f"{n} words (max {settings.get('max_words', 4)})")
    if not text.strip():
        out.append("empty")
    if "\n" in text:
        out.append("more than one line")
    return out


def tidy(text: str, settings: dict) -> str:
    """Clean a caption typed by hand (app edits, JSON edits) with the same rules as spoken words. Running it again on
    its own result changes nothing."""
    s = apply_replacements(plain(text), settings.get("replace") or {})
    out: list[str] = []
    for word in s.split():
        out += clean_word(word, settings, replace=False)[0]
    return " ".join(out)
