"""Finding known words in audio (forced alignment), and matching two versions of the same text.

Forced alignment, from first principles: an acoustic model (MMS, from SceneScope) listens to the audio and, every
20 ms, gives the probability of each letter (plus "blank" = no new letter). We already know the words, so we look for
the single most probable way to read those letters, in order, through those 20 ms steps (the Viterbi algorithm,
like finding the cheapest path through a grid). Where a word's first and last letters land is where it starts and
ends. Between lyric lines a "filler" state may soak up singing that isn't in the lyrics (ad-libs, "ooh"), so one
unscripted phrase cannot drag the following words away from where they really are.
"""
from __future__ import annotations

import difflib
import re
import unicodedata
from dataclasses import dataclass

import numpy as np

SR = 16000
FRAME_S = 0.02
NEG = -1e30


# ----------------------------------------------------------------------------- acoustic model output
def emissions_long(aligner, x: np.ndarray, win_s: float = 20.0, ctx_s: float = 1.5, progress=None) -> np.ndarray:
    """Letter log-probabilities every 20 ms for audio of any length: the model sees 20 s windows with 1.5 s of
    context on each side (attention cost grows with the square of the length, so long audio is never fed whole)."""
    n = len(x)
    total = int(np.ceil(n / SR / FRAME_S))
    out = None
    starts = list(np.arange(0.0, max(n / SR, 1e-6), win_s))
    for k, w0 in enumerate(starts):
        a = max(0.0, w0 - ctx_s)
        b = min(n / SR, w0 + win_s + ctx_s)
        seg = x[int(a * SR):int(b * SR)]
        if len(seg) < 800:
            continue
        lp = aligner.emissions(seg)
        if out is None:
            out = np.full((total, lp.shape[1]), NEG, np.float32)
        f0 = int(round(a / FRAME_S))                       # global frame index of this window's first output frame
        keep0 = int(round(w0 / FRAME_S))
        keep1 = min(total, int(round((w0 + win_s) / FRAME_S)))
        for g in range(keep0, keep1):
            i = g - f0
            if 0 <= i < len(lp):
                out[g] = lp[i]
        if progress:
            progress((k + 1) / len(starts), f"Listening {k + 1}/{len(starts)}")
    if out is None:
        return np.zeros((0, 1), np.float32)
    missing = out[:, 0] <= NEG / 2                         # the last few frames past the final window output
    if missing.any():
        good = np.nonzero(~missing)[0]
        if len(good):
            for g in np.nonzero(missing)[0]:
                out[g] = out[good[np.argmin(np.abs(good - g))]]
    return out


# ----------------------------------------------------------------------------- the Viterbi path
@dataclass
class TokenSpan:
    first: int        # first frame of the letter
    last: int         # last frame of the letter
    peak: float       # the letter's best probability while it lasts (how clearly it was heard)


def viterbi(logp: np.ndarray, tokens: list[int], blank: int, filler_after: set[int] | None = None,
            filler_cost: float = 1.0, filler_edges: bool = False,
            gap_cost: list[float] | None = None, letter_cost: np.ndarray | None = None) -> list[TokenSpan | None] | None:
    """Most probable CTC path reading `tokens` in order through `logp` (frames x letters, natural log).

    `filler_after`: token positions after which a filler state may soak up frames (unscripted singing) at
    `filler_cost` per frame; `filler_edges` adds one before the first and after the last token.
    `gap_cost[i]`: price per frame of silence between token i and token i+1. A small price inside a word and inside
    a lyric line stops the path from tearing a word or a line apart (half here, the rest a minute later, where the
    singer repeats something similar); between lines silence stays free (instrumental breaks are long).
    `letter_cost[t]`: extra price for hearing any letter at frame t (high where the voice is silent, so words are
    not placed in instrumental parts).
    Returns one span per token (None if a token got no frame), or None when the audio is too short for the text."""
    T, L = logp.shape[0], len(tokens)
    if L == 0:
        return []
    need = L + sum(1 for a, b in zip(tokens, tokens[1:]) if a == b)
    if T < need:
        return None
    filler_after = filler_after or set()
    kinds, labels, owner = [], [], []                      # kind: 0 blank, 1 letter, 2 filler

    def add(kind: int, label: int, own: int) -> None:
        kinds.append(kind)
        labels.append(label)
        owner.append(own)

    if filler_edges:
        add(2, blank, -1)
    add(0, blank, -1)
    priced: list[tuple[int, float]] = []                  # (blank state, price per frame)
    for i, t in enumerate(tokens):
        add(1, t, i)
        add(0, blank, -1)
        if gap_cost is not None and i + 1 < L and gap_cost[i] > 0:
            priced.append((len(kinds) - 1, gap_cost[i]))
        if (i in filler_after and i < L - 1) or (filler_edges and i == L - 1):
            add(2, blank, -1)
    S = len(kinds)
    allow = np.zeros((4, S), bool)                         # allow[d, s]: state s may be entered from state s-d
    allow[0] = True
    for st in range(1, S):
        k, k1 = kinds[st], kinds[st - 1]
        k2 = kinds[st - 2] if st >= 2 else -1
        k3 = kinds[st - 3] if st >= 3 else -1
        allow[1, st] = True
        if k == 2 and k2 == 1:                             # letter -> filler (no blank in between)
            allow[2, st] = True
        if k == 1:
            if k1 == 0 and k2 == 1 and labels[st - 2] != labels[st]:
                allow[2, st] = True                        # letter -> next letter (the usual CTC skip)
            if (k1 == 2 and k2 == 0) or (k1 == 0 and k2 == 2):
                allow[2, st] = True                        # around a filler
            if k1 == 2 and k2 == 0 and k3 == 1 and labels[st - 3] != labels[st]:
                allow[3, st] = True                        # letter -> next letter, past an unused filler
    first_tok = owner.index(0)
    last_tok = len(owner) - 1 - owner[::-1].index(L - 1)
    em = logp[:, np.asarray(labels)].astype(np.float64)
    em[:, np.asarray(kinds) == 2] = -filler_cost
    for st_i, price in priced:
        em[:, st_i] -= price
    if letter_cost is not None:
        lc = np.zeros(T)
        lc[:min(T, len(letter_cost))] = letter_cost[:T]
        em[:, np.asarray(kinds) == 1] -= lc[:, None]
    dp = np.full(S, NEG)
    dp[:first_tok + 1] = em[0, :first_tok + 1]
    bp = np.zeros((T, S), np.int8)
    pads = [np.full(d, NEG) for d in range(4)]
    rows = np.arange(S)
    for t in range(1, T):
        cand = np.stack([dp] + [np.where(allow[d], np.concatenate((pads[d], dp[:-d])), NEG) for d in (1, 2, 3)])
        arg = cand.argmax(0)
        bp[t] = arg
        dp = cand[arg, rows] + em[t]
    st = last_tok + int(np.argmax(dp[last_tok:]))
    path = np.empty(T, np.int64)
    for t in range(T - 1, -1, -1):
        path[t] = st
        st -= int(bp[t, st])
    spans: list[TokenSpan | None] = [None] * L
    tok_of = np.asarray(owner)[path]
    for t in np.nonzero(tok_of >= 0)[0]:
        i = int(tok_of[t])
        lp = float(logp[t, tokens[i]])
        sp = spans[i]
        if sp is None:
            spans[i] = TokenSpan(int(t), int(t), lp)
        else:
            sp.last = int(t)
            sp.peak = max(sp.peak, lp)
    for sp in spans:
        if sp is not None:
            sp.peak = float(np.exp(sp.peak))
    return spans


# ----------------------------------------------------------------------------- matching two versions of a text
def normalize(word: str) -> str:
    w = unicodedata.normalize("NFKD", str(word).lower())
    w = "".join(c for c in w if not unicodedata.combining(c))
    return re.sub(r"[^a-z0-9]", "", w.replace("&", "and"))


def similarity(a: str, b: str) -> float:
    if a == b:
        return 1.0
    if not a or not b:
        return 0.0
    return difflib.SequenceMatcher(None, a, b, autojunk=False).ratio()


def match_words(a: list[str], b: list[str], min_sim: float = 0.6) -> list[tuple[int, int, float]]:
    """Pairs (i, j, similarity) of words that correspond in two versions of the same text (in order).
    Exact runs are found first (fast, reliable), the stretches between them are matched word by word."""
    na, nb = [normalize(x) for x in a], [normalize(x) for x in b]
    sm = difflib.SequenceMatcher(None, na, nb, autojunk=False)
    pairs: list[tuple[int, int, float]] = []
    ai = bj = 0
    for blk in sm.get_matching_blocks():
        pairs += _fuzzy(na, nb, ai, blk.a, bj, blk.b, min_sim)
        pairs += [(blk.a + k, blk.b + k, 1.0) for k in range(blk.size)]
        ai, bj = blk.a + blk.size, blk.b + blk.size
    return pairs


def _fuzzy(na, nb, a0, a1, b0, b1, min_sim) -> list[tuple[int, int, float]]:
    """Needleman-Wunsch on a small stretch: pair words that look alike, leave the rest unpaired."""
    n, m = a1 - a0, b1 - b0
    if n == 0 or m == 0 or n * m > 250_000:
        return []
    gap = -0.4
    score = np.zeros((n + 1, m + 1))
    score[:, 0] = gap * np.arange(n + 1)
    score[0, :] = gap * np.arange(m + 1)
    sims = np.zeros((n, m))
    for i in range(n):
        for j in range(m):
            sims[i, j] = similarity(na[a0 + i], nb[b0 + j])
    for i in range(1, n + 1):
        for j in range(1, m + 1):
            s = sims[i - 1, j - 1]
            score[i, j] = max(score[i - 1, j - 1] + (s * 2 - 1 if s >= min_sim else -1.0),
                              score[i - 1, j] + gap, score[i, j - 1] + gap)
    out, i, j = [], n, m
    while i > 0 and j > 0:
        s = sims[i - 1, j - 1]
        if score[i, j] == score[i - 1, j - 1] + (s * 2 - 1 if s >= min_sim else -1.0):
            if s >= min_sim:
                out.append((a0 + i - 1, b0 + j - 1, float(s)))
            i, j = i - 1, j - 1
        elif score[i, j] == score[i - 1, j] + gap:
            i -= 1
        else:
            j -= 1
    return out[::-1]


# ----------------------------------------------------------------------------- a script vs the words heard (speech)
# Contractions are compared as the words they stand for, so "doesn't" never pairs with a lone "does" (which would
# drop the "not" and turn the meaning around) and "do not" never pairs with "don't" (which would say "not" twice).
_CONTRACTED = {"won't": ["will", "not"], "can't": ["can", "not"], "cannot": ["can", "not"], "shan't": ["shall", "not"],
               "ain't": ["am", "not"], "let's": ["let", "us"], "y'all": ["you", "all"]}
_SUFFIXES = (("n't", ["not"]), ("'re", ["are"]), ("'ve", ["have"]), ("'ll", ["will"]), ("'m", ["am"]),
             ("'d", ["would"]), ("'s", ["is"]))
_S_IS = {"it", "that", "what", "there", "here", "he", "she", "who", "where", "how", "when", "why", "this",
         "everything", "nothing", "something", "someone", "everyone", "everybody", "nobody", "somebody"}
_NO_APOSTROPHE = {    # the same words typed without the apostrophe (scripts often are)
    "dont": ["do", "not"], "doesnt": ["does", "not"], "didnt": ["did", "not"], "cant": ["can", "not"],
    "wont": ["will", "not"], "isnt": ["is", "not"], "arent": ["are", "not"], "wasnt": ["was", "not"],
    "werent": ["were", "not"], "havent": ["have", "not"], "hasnt": ["has", "not"], "hadnt": ["had", "not"],
    "wouldnt": ["would", "not"], "couldnt": ["could", "not"], "shouldnt": ["should", "not"], "mustnt": ["must", "not"],
    "neednt": ["need", "not"], "aint": ["am", "not"], "im": ["i", "am"], "ive": ["i", "have"], "youre": ["you", "are"],
    "youve": ["you", "have"], "youll": ["you", "will"], "youd": ["you", "would"], "theyre": ["they", "are"],
    "theyve": ["they", "have"], "theyll": ["they", "will"], "weve": ["we", "have"], "itll": ["it", "will"],
    "thats": ["that", "is"], "whats": ["what", "is"], "theres": ["there", "is"], "heres": ["here", "is"],
    "hes": ["he", "is"], "shes": ["she", "is"], "whos": ["who", "is"]}
_NEGATIONS = {"not", "no", "never", "nor", "neither", "none", "nothing", "nobody", "nowhere"}
# Small everyday words are never "respelled" from the script: if the speaker said "then" where the script says
# "the", the caption shows "then". Respelling is for names and rarer words the speech model may misspell.
FUNCTION_WORDS = frozenset("""a an the and or but if then than so as at by for from in into of off on onto out over to up
with without about above after before below between down under until upon via is am are was were be been being do does
did done have has had having will would shall should can could may might must not no nor yes i me my mine we us our ours
you your yours he him his she her hers it its they them their theirs this that these those there here where when what
who whom whose which why how all any both each few more most other some such only own same too very just now also well
even still oh ah hey ok okay yeah uh um hmm like get got go goes went gone come came make made say said see saw know knew
think one two buy bye""".split())


_NEG_PREFIXES = ("un", "in", "im", "il", "ir", "non", "dis", "anti", "mis")


def _negated(a: str, b: str) -> bool:
    """One word is the other with its meaning turned around: possible / impossible, safe / unsafe, toxic / non-toxic,
    careful / careless. Never respelled into each other."""
    for x, y in ((a, b), (b, a)):
        if any(x == p + y for p in _NEG_PREFIXES):
            return True
    stem_a, stem_b = re.sub(r"(?:less|ful)$", "", a), re.sub(r"(?:less|ful)$", "", b)
    return a != b and stem_a == stem_b and (a.endswith("less") or b.endswith("less"))


def word_tokens(word: str) -> list[str]:
    """A written word as the plain words it stands for: "doesn't" -> ["does", "not"], "Acme," -> ["acme"]."""
    w = unicodedata.normalize("NFKD", str(word).lower()).replace("’", "'").replace("‘", "'")
    w = re.sub(r"[^a-z0-9']", "", "".join(c for c in w if not unicodedata.combining(c))).strip("'")
    if w in _CONTRACTED:
        return list(_CONTRACTED[w])
    for suffix, rest in _SUFFIXES:
        if w.endswith(suffix) and len(w) > len(suffix):
            base = w[:-len(suffix)]
            if suffix == "'s" and base not in _S_IS:
                break                                     # "name's", "John's": one word (possessive or not)
            return [normalize(base)] + rest
    n = normalize(w)
    if n in _NO_APOSTROPHE:
        return list(_NO_APOSTROPHE[n])
    return [n] if n else []


def respell(said: list[str], script: list[str], min_sim: float = 0.6) -> tuple[list[str], list[int], dict]:
    """Use a script's spelling for the words that were said (what was said always wins):
      - a said word that is the same word as in the script takes the script's form ("acme" -> "Acme,")
      - a said word that looks like a script word takes its spelling, unless either is a small everyday word or one
        of them says "not" and the other doesn't ("acma" -> "Acme"; "then" stays "then")
      - a contraction against the full form keeps what was said ("doesn't" stays "doesn't" against "does not")
      - two said words that together spell one script word become that word ("back" "pack" -> "backpack")
    Returns (new text per said word, indices i whose next word joins word i, stats)."""
    ta, oa, tb, ob = [], [], [], []
    for i, w in enumerate(said):
        for t in word_tokens(w):
            ta.append(t)
            oa.append(i)
    for j, w in enumerate(script):
        for t in word_tokens(w):
            tb.append(t)
            ob.append(j)
    pairs = match_words(ta, tb, min_sim)
    by_a = {p[0]: p for p in pairs}
    toks_a: dict[int, list[int]] = {}
    toks_b: dict[int, list[int]] = {}
    for k, i in enumerate(oa):
        toks_a.setdefault(i, []).append(k)
    for k, j in enumerate(ob):
        toks_b.setdefault(j, []).append(k)
    owner_of_b = {p[1]: oa[p[0]] for p in pairs}           # script token -> the said word it paired with
    new = list(said)
    joins: list[int] = []
    used_script: set[int] = set()
    said_matched: set[int] = set()
    for i in range(len(said)):
        mine = toks_a.get(i, [])
        got = [by_a[k] for k in mine if k in by_a]
        if not got:
            continue
        said_matched.add(i)
        js = sorted({ob[p[1]] for p in got})
        used_script.update(js)
        exact = all(p[2] >= 1.0 for p in got) and len(got) == len(mine)
        j = js[0]
        whole = len(js) == 1 and all(owner_of_b.get(k) == i for k in toks_b.get(j, []))
        if exact and whole:                                # the same word(s): take the script's form
            new[i] = script[j]
            continue
        if exact and len(js) > 1:                          # contraction said, full form scripted: keep what was said
            tail = re.search(r"[.,!?;:…]+$", script[js[-1]])
            if tail and not re.search(r"[.,!?;:…]$", said[i]):
                new[i] = said[i] + tail.group(0)
            continue
        if not (len(mine) == 1 and len(got) == 1 and whole and len(toks_b.get(j, [])) == 1):
            continue                                       # only part of a word matched: keep what was said
        a_tok, b_tok = ta[mine[0]], tb[toks_b[j][0]]

        def free(k: int) -> bool:                          # a heard word that matched nothing in the script
            return 0 <= k < len(said) and k not in said_matched and not any(t in by_a for t in toks_a.get(k, []))
        joined = False
        for k in (i + 1, i - 1):                           # two heard words that together are the script word:
            a, b = sorted((i, k))                          # "back" "pack" -> "backpack", "non" "toxic" -> "non-toxic",
            if not free(k):                                # "back" "pak" -> "backpack"
                continue
            cat = normalize(said[a] + said[b])
            if cat == b_tok or (normalize(said[k]) not in FUNCTION_WORDS and similarity(cat, b_tok) >= 0.8
                                and similarity(cat, b_tok) > similarity(a_tok, b_tok)):
                joins.append(a)
                said_matched.add(k)
                new[a] = script[j]
                joined = True
                break
        if joined:
            continue
        if (a_tok in FUNCTION_WORDS or b_tok in FUNCTION_WORDS or ((a_tok in _NEGATIONS) != (b_tok in _NEGATIONS))
                or _negated(a_tok, b_tok)):
            continue
        nb = [script[x] for x in (j - 1, j + 1)
              if 0 <= x < len(script) and not any(k in owner_of_b for k in toks_b.get(x, []))]
        if any(normalize(script[j] + x) == a_tok or normalize(x + script[j]) == a_tok for x in nb):
            continue                                       # "everyday" said, "every day" scripted: keep what was said
        new[i] = script[j]
    stats = {"matched": len(said_matched), "respelled": sum(1 for a, b in zip(said, new) if a != b),
             "script_words": len(script),
             "not_said": [script[j] for j in range(len(script)) if j not in used_script and toks_b.get(j)][:40],
             "said_not_in_script": [said[i] for i in range(len(said)) if i not in said_matched][:40]}
    return new, joins, stats
