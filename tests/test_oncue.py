"""OnCue tests. Run from the OnCue folder:  python -m unittest discover -s tests -t .

Everything here runs without the speech models (word timings are made up), so it is fast. The burn test needs ffmpeg
and is skipped without it.
"""
from __future__ import annotations

import json
import shutil
import tempfile
import unittest
from pathlib import Path

import numpy as np

from oncue import align, burn, captions as capmod, chunk, config, edit, export, layout, pipeline, render, script
from oncue import text as textmod
from oncue import words as wmod

BASE = json.loads(json.dumps(config.DEFAULTS))


def settings(**kw) -> dict:
    s = json.loads(json.dumps(BASE))
    s.update(kw)
    return s


def timed(text: str, start: float = 0.0, word_s: float = 0.3, gap: float = 0.0, line: int = -1) -> list[dict]:
    out, t = [], start
    for w in text.split():
        out.append({"w": w, "start": round(t, 3), "end": round(t + word_s, 3), "line": line})
        t += word_s + gap
    return out


class TextRules(unittest.TestCase):
    def test_banned_characters_never_survive(self):
        s = settings()
        for raw, want in [("don't", ["dont"]), ("it’s", ["its"]), ("f*ck", ["fck"]), ("Hello,", ["Hello"]),
                          ("U.S.", ["US"]), ("“Wow.”", ["Wow"]), ("money-back", ["money", "back"]), ("—", []),
                          ("e.g.,", ["eg"]), ("rock–solid", ["rock", "solid"]), ("...", [])]:
            self.assertEqual(textmod.clean_word(raw, s)[0], want, raw)

    def test_numbers_keep_their_meaning(self):
        s = settings()
        self.assertEqual(textmod.clean_word("$19.99", s), (["$19", "99"], True))
        self.assertEqual(textmod.clean_word("2.5%", s), (["2", "point", "5%"], True))
        self.assertEqual(textmod.clean_word("1,000", s), (["1000"], False))
        self.assertEqual(textmod.clean_word("example.com", s), (["example", "dot", "com"], True))
        self.assertEqual(textmod.clean_word("3:30", s)[0], ["3:30"])

    def test_replace_and_case(self):
        s = settings(replace={"acma": "Acme"})
        self.assertEqual(textmod.clean_word("Acma's", s)[0], ["Acmes"])
        self.assertEqual(textmod.clean_word("hello", settings(case="upper"))[0], ["HELLO"])
        self.assertEqual(textmod.clean_word("Hello", settings(case="lower"))[0], ["hello"])

    def test_breaks_from_punctuation(self):
        self.assertEqual(textmod.break_strength("done."), 2)
        self.assertEqual(textmod.break_strength("really?"), 2)
        self.assertEqual(textmod.break_strength("so,"), 1)
        self.assertEqual(textmod.break_strength("Dr."), 0)
        self.assertEqual(textmod.break_strength("plain"), 0)

    def test_clean_words_splits_time_and_marks_lines(self):
        words = [{"w": "money-back", "start": 1.0, "end": 2.0, "line": 0}, {"w": "now.", "start": 2.0, "end": 2.5, "line": 1}]
        res = textmod.clean_words(words, settings())
        self.assertEqual([p.text for p in res.pieces], ["money", "back", "now"])
        self.assertAlmostEqual(res.pieces[0].start, 1.0)
        self.assertAlmostEqual(res.pieces[1].end, 2.0)
        self.assertGreater(res.pieces[0].glue, 0)              # parts of one word stick together
        self.assertEqual(res.pieces[1].brk, 3)                 # line change = hard stop
        self.assertEqual(res.pieces[2].brk, 2)

    def test_problems_and_tidy(self):
        s = settings()
        self.assertTrue(textmod.problems("don't stop", s))
        self.assertTrue(textmod.problems("one two three four five", s))
        self.assertEqual(textmod.problems("one two three four", s), [])
        self.assertEqual(textmod.tidy("Wait, don't—stop.", s), "Wait dont stop")


class Scripts(unittest.TestCase):
    def test_parse(self):
        lines = script.parse("[Verse 1]\nBreak my heart again, baby\n(oh oh) I know\nChorus:\nSing it loud x2\n"
                             "VO: Hello there.\n*laughs* Remember: this\n[Chorus x2]\nWe go\n")
        self.assertEqual(lines, [["Break", "my", "heart", "again,", "baby"], ["oh", "oh", "I", "know"],
                                 ["Sing", "it", "loud"], ["Sing", "it", "loud"], ["Hello", "there."],
                                 ["Remember:", "this"], ["We", "go"], ["We", "go"]])

    def test_find_for(self):
        d = Path(tempfile.mkdtemp())
        try:
            (d / "clip.mp4").write_bytes(b"x")
            self.assertIsNone(script.find_for(d / "clip.mp4"))
            (d / "clip.txt").write_text("hi", encoding="utf-8")
            self.assertEqual(script.find_for(d / "clip.mp4").name, "clip.txt")
            (d / "clip.lyrics.txt").write_text("hi", encoding="utf-8")
            self.assertEqual(script.find_for(d / "clip.mp4").name, "clip.lyrics.txt")
        finally:
            shutil.rmtree(d)


class Chunking(unittest.TestCase):
    rules = chunk.Rules()

    def pieces(self, text, **kw):
        return textmod.clean_words(timed(text, **kw), settings()).pieces

    def test_never_more_than_four_words(self):
        p = self.pieces("one two three four five six seven eight nine ten eleven twelve thirteen")
        spans = chunk.choose(p, lambda i, j: 10 * (j - i), 1000, self.rules)
        self.assertTrue(all(1 <= j - i <= 4 for i, j in spans))
        self.assertEqual(sum(j - i for i, j in spans), len(p))

    def test_breaks_at_sentence_end_and_pauses(self):
        p = self.pieces("So I tried it. And it worked")
        spans = chunk.choose(p, lambda i, j: 10, 1000, self.rules)
        self.assertIn((0, 4), spans)
        words = timed("we went home", word_s=0.3) + timed("and then slept", start=2.0)
        p = textmod.clean_words(words, settings()).pieces
        self.assertEqual(chunk.segments(p, self.rules), [(0, 3), (3, 6)])

    def test_does_not_end_on_the(self):
        p = self.pieces("I went to the big old store today")
        spans = chunk.choose(p, lambda i, j: 10, 1000, self.rules)
        for i, j in spans[:-1]:
            self.assertNotIn(p[j - 1].text, ("the", "to"))

    def test_width_limit_forces_smaller_groups(self):
        p = self.pieces("aaaa bbbb cccc dddd")
        spans = chunk.choose(p, lambda i, j: 100 * (j - i), 250, self.rules)
        self.assertTrue(all(j - i <= 2 for i, j in spans))


class Layout(unittest.TestCase):
    def test_guide_is_read_exactly(self):
        g = layout.detect_guide(config.GUIDE_IMAGE)
        self.assertEqual(g["found"]["box_px"], [11, 296, 1069, 1624])
        self.assertEqual(g["found"]["line_px"], [1429, 1451])
        for k, v in config.GUIDE_BOX.items():
            self.assertAlmostEqual(g["box"][k], v, places=6)

    def test_frame_and_edges(self):
        s = settings()
        lay = capmod.layout_for(1080, 1920, s)
        f = lay.frame
        self.assertEqual((f.x_min, f.x_max, f.y_max), (51.0, 1029.0, 1415.0))
        p = layout.place(render.render("glyphs jumping quickly", lay.style), f)
        self.assertEqual(p.problems, [])
        self.assertLessEqual(p.ink[3], f.y_max)                # never into the orange line
        wide = layout.place(render.render("Gastroenterologists recommend", lay.style), f)
        self.assertTrue(any("left edge" in x for x in wide.problems))
        self.assertTrue(any("right edge" in x for x in wide.problems))

    def test_scaling_to_other_sizes(self):
        lay = capmod.layout_for(720, 1280, settings())
        self.assertAlmostEqual(lay.frame.scale, 2 / 3)
        self.assertEqual(lay.style.size, 48)


class Building(unittest.TestCase):
    def test_every_caption_follows_the_rules(self):
        s = settings()
        lay = capmod.layout_for(1080, 1920, s)
        text = ("If you're on this page, you already know your gut needs more than another supplement. "
                "Gastroenterologists recommend extraordinarily comprehensive gastrointestinal assessments, don't they?")
        caps, pieces, notes = capmod.build(timed(text), s, lay, duration=60)
        for c in caps:
            self.assertLessEqual(len(c.text.split()), 4)
            self.assertFalse(set("-,.*'") & set(c.text), c.text)
            self.assertEqual(c.errors, [], c.text)
            x0, y0, x1, y1 = c.ink
            self.assertGreaterEqual(x0, lay.frame.x_min)
            self.assertLessEqual(x1, lay.frame.x_max)
            self.assertLessEqual(y1, lay.frame.y_max)
        self.assertEqual(" ".join(c.text for c in caps).split(), [p.text for p in pieces])

    def test_lone_long_word_shrinks_or_errors(self):
        s = settings()
        lay = capmod.layout_for(1080, 1920, s)
        caps, _, _ = capmod.build(timed("Pneumonoultramicroscopicsilicovolcanoconiosis"), s, lay)
        self.assertTrue(caps[0].errors or caps[0].scale < 1)
        caps, _, _ = capmod.build(timed("Antidisestablishmentarianism"), s, lay)
        self.assertEqual(caps[0].errors, [])
        self.assertLess(caps[0].scale, 1.0)
        self.assertTrue(any(f.startswith("shrunk") for f in caps[0].flags))

    def test_timing_rules(self):
        s = settings(min_gap=0.15, pause_split=0.3, tail=0.0)
        lay = capmod.layout_for(1080, 1920, s)
        words = timed("one two three", start=1.0) + timed("four five six", start=2.0) + timed("seven", start=4.0)
        caps, pieces, _ = capmod.build(words, s, lay, duration=10)
        self.assertEqual([c.text for c in caps], ["one two three", "four five six", "seven"])
        self.assertAlmostEqual(caps[0].start, 1.0)             # appears when its first word starts
        self.assertAlmostEqual(caps[0].end, 2.0)               # a 0.1 s pause is bridged (no flicker)
        self.assertAlmostEqual(caps[1].end, 2.9)               # gone when its last word ends: a long pause follows
        words = timed("one two three", start=1.0) + timed("four five six", start=2.0)
        words[3]["start"] = 1.95                               # a 50 ms gap is bridged (no flicker)
        caps, _, _ = capmod.build(words, s, lay, duration=10)
        self.assertAlmostEqual(caps[0].end, caps[1].start)
        self.assertGreaterEqual(caps[1].start, 1.95)           # never before its first word


class Burning(unittest.TestCase):
    def test_schedule(self):
        caps = [capmod.Caption("a", 1.0, 2.0), capmod.Caption("b", 2.0, 2.5), capmod.Caption("c", 3.0, 3.5)]
        steps = burn.schedule(caps, np.arange(150) / 30.0)
        quarter = 0.25 / 30                                   # each change sits a quarter frame before its frame
        self.assertEqual([k for k, _ in steps], [-1, 0, 1, -1, 2, -1])
        self.assertAlmostEqual(steps[0][1], 1.0 - quarter)
        self.assertAlmostEqual(steps[1][1], 1.0)

    def test_schedule_never_goes_backwards(self):
        # captions out of order (a hand edit gone wrong, burned with --force): no step is ever negative
        caps = [capmod.Caption("a", 1.0, 3.0), capmod.Caption("b", 2.0, 2.5), capmod.Caption("c", 2.4, 4.0)]
        steps = burn.schedule(caps, np.arange(150) / 30.0)
        self.assertTrue(all(secs > 0 for _, secs in steps), steps)

    def test_nearest_frame_with_variable_frame_rate(self):
        frames = np.array([0.0, 0.05, 0.10, 0.1167, 0.1333, 0.15, 0.20])
        caps = [capmod.Caption("x", 0.11, 0.16)]
        # nearest frame to 0.11 is 0.1167 (first shown); nearest to 0.16 is 0.15, so 0.15 is the first without it
        self.assertEqual(burn.visible(caps, frames).tolist(), [-1, -1, -1, 0, 0, -1, -1])

    def test_srt(self):
        caps = [capmod.Caption("hello there", 1.0, 2.25), capmod.Caption("again", 62.5, 63.0)]
        out = export.srt(caps)
        self.assertIn("00:00:01,000 --> 00:00:02,250\nhello there", out)
        self.assertIn("00:01:02,500 --> 00:01:03,000", out)
        back = export.parse_srt(out)
        self.assertEqual([b["text"] for b in back], ["hello there", "again"])

    @unittest.skipUnless(shutil.which("ffmpeg"), "needs ffmpeg")
    def test_burn_is_frame_exact(self):
        from oncue import media, verify
        d = Path(tempfile.mkdtemp())
        try:
            src = d / "src.mp4"
            media.run([media.tool("ffmpeg"), "-v", "error", "-y", "-f", "lavfi", "-i", "testsrc2=s=540x960:r=30:d=4",
                       "-f", "lavfi", "-i", "sine=f=300:d=4", "-c:v", "libx264", "-preset", "ultrafast", "-pix_fmt",
                       "yuv420p", "-c:a", "aac", "-shortest", str(src)])
            info = media.probe(src)
            s = settings(encoder="x264")
            lay = capmod.layout_for(info.width, info.height, s)
            caps = [capmod.Caption("first caption here", 0.51, 1.234), capmod.Caption("and the second", 1.234, 2.0),
                    capmod.Caption("third", 2.77, 3.4)]
            for c in caps:
                capmod.fit(c, lay, s)
            res = burn.burn(info, caps, lay, d / "out.mp4", encoder="x264")
            self.assertTrue(Path(res["output"]).is_file())
            v = verify.verify(info, res["output"], caps, lay)
            self.assertTrue(v["ok"], v)
            # a file whose picture starts 0.4 s after its audio: captions still land on the right frames
            late = d / "late.mp4"
            media.run([media.tool("ffmpeg"), "-v", "error", "-y", "-f", "lavfi", "-i", "sine=f=300:d=4.4",
                       "-f", "lavfi", "-i", "testsrc2=s=540x960:r=30:d=4", "-map", "1:v", "-map", "0:a",
                       "-c:v", "libx264", "-preset", "ultrafast", "-pix_fmt", "yuv420p", "-c:a", "aac",
                       "-bsf:v", "setts=ts=PTS+0.4/TB", str(late)])
            info2 = media.probe(late)
            self.assertGreater(info2.video_start - info2.file_start, 0.3)
            res2 = burn.burn(info2, caps, lay, d / "late_out.mp4", encoder="x264")
            v2 = verify.verify(info2, res2["output"], caps, lay)
            self.assertTrue(v2["ok"], v2)
        finally:
            shutil.rmtree(d)

    @unittest.skipUnless(shutil.which("ffmpeg"), "needs ffmpeg")
    def test_burn_is_frame_exact_on_a_whole_frame_clock(self):
        # CapCut exports keep time in whole frames (timescale 1/30): the caption track's changes are rounded onto that
        # clock, so a change exactly halfway between two frames could land on either one (2026-10-26: 60-160 caption
        # edges one frame off in every CapCut export)
        from oncue import media, verify
        d = Path(tempfile.mkdtemp())
        try:
            src = d / "capcut.mp4"
            media.run([media.tool("ffmpeg"), "-v", "error", "-y", "-f", "lavfi", "-i", "testsrc2=s=540x960:r=30:d=6",
                       "-f", "lavfi", "-i", "sine=f=300:d=6", "-c:v", "libx264", "-preset", "ultrafast", "-pix_fmt",
                       "yuv420p", "-c:a", "aac", "-shortest", "-video_track_timescale", "30", str(src)])
            info = media.probe(src)
            s = settings(encoder="x264")
            lay = capmod.layout_for(info.width, info.height, s)
            caps = [capmod.Caption(f"caption {i}", 0.2 + i * 0.287, 0.2 + i * 0.287 + 0.211) for i in range(19)]
            for c in caps:
                capmod.fit(c, lay, s)
            res = burn.burn(info, caps, lay, d / "out.mp4", encoder="x264")
            v = verify.verify(info, res["output"], caps, lay)
            self.assertTrue(v["ok"], v)
        finally:
            shutil.rmtree(d)

    @unittest.skipUnless(shutil.which("ffmpeg"), "needs ffmpeg")
    def test_variable_frame_rate_and_hdr(self):
        from oncue import media, verify
        d = Path(tempfile.mkdtemp())
        try:
            vfr = d / "vfr.mp4"                                # 30 fps, then 20, then 60: a phone-like recording
            media.run([media.tool("ffmpeg"), "-v", "error", "-y", "-f", "lavfi", "-i", "testsrc2=s=360x640:r=60:d=4",
                       "-vf", "select='if(lt(t,1.3),not(mod(n,2)),if(lt(t,2.6),not(mod(n,3)),1))'",
                       *media.fps_mode("vfr"), "-c:v", "libx264", "-preset", "ultrafast", "-pix_fmt", "yuv420p",
                       str(vfr)])
            info = media.probe(vfr)
            ft = media.frame_times(info)
            self.assertGreater(np.ptp(np.diff(ft)), 0.02)       # really variable
            s = settings(encoder="x264")
            lay = capmod.layout_for(info.width, info.height, s)
            caps = [capmod.Caption("one two", 0.21, 1.17), capmod.Caption("three", 1.31, 2.02),
                    capmod.Caption("four five", 2.63, 3.71)]
            for c in caps:
                capmod.fit(c, lay, s)
            res = burn.burn(info, caps, lay, d / "vfr_out.mp4", encoder="x264")
            v = verify.verify(info, res["output"], caps, lay)
            self.assertTrue(v["ok"], v)
            self.assertEqual(v["frames"], len(ft))
            if media.capabilities().get("tonemap") and " libx265 " in media.run(
                    [media.tool("ffmpeg"), "-hide_banner", "-encoders"]).decode():
                hlg = d / "hlg.mp4"                            # an iPhone-style HDR (HLG) video
                media.run([media.tool("ffmpeg"), "-v", "error", "-y", "-f", "lavfi", "-i", "testsrc2=s=360x640:r=30:d=2",
                           "-vf", "zscale=tin=709:pin=709:min=709:t=arib-std-b67:p=bt2020:m=bt2020nc:r=tv,"
                                  "format=yuv420p10le", "-c:v", "libx265", "-x265-params", "log-level=error",
                           "-color_primaries", "bt2020", "-color_trc", "arib-std-b67", "-colorspace", "bt2020nc",
                           str(hlg)])
                info2 = media.probe(hlg)
                self.assertIsNotNone(media.sdr_filter(info2))
                res2 = burn.burn(info2, caps[:2], lay, d / "hlg_out.mp4", encoder="x264")
                self.assertTrue(any("tone-mapped" in n for n in res2["notes"]))
                self.assertEqual(media.probe(res2["output"]).color.get("color_transfer"), "bt709")
                v2 = verify.verify(info2, res2["output"], caps[:2], lay)
                self.assertTrue(v2["ok"], v2)
        finally:
            shutil.rmtree(d)


class Alignment(unittest.TestCase):
    def test_viterbi_places_tokens(self):
        T, V = 40, 5
        lp = np.full((T, V), -8.0)
        lp[:, 0] = -0.05
        for t, k in [(3, 1), (5, 2), (30, 1), (32, 2)]:
            lp[t] = -8.0
            lp[t, k] = -0.01
        spans = align.viterbi(lp, [1, 2, 1, 2], 0, filler_after={1}, filler_edges=True)
        self.assertEqual([(s.first, s.last) for s in spans], [(3, 3), (5, 5), (30, 30), (32, 32)])

    def test_viterbi_too_short(self):
        self.assertIsNone(align.viterbi(np.zeros((2, 4)), [1, 2, 3], 0))

    def test_match_words(self):
        pairs = align.match_words(["my", "name", "is", "Acma", "today"], ["My", "name", "is", "Acme", "today."])
        self.assertEqual([(i, j) for i, j, _ in pairs], [(0, 0), (1, 1), (2, 2), (3, 3), (4, 4)])

    def test_held_notes_and_gaps(self):
        words = [{"w": "a", "start": 0.5, "end": 0.6}, {"w": "b", "start": None, "end": None},
                 {"w": "c", "start": 2.0, "end": 2.1}]
        wmod._fill_gaps(words, 5.0)
        self.assertTrue(0.6 <= words[1]["start"] < words[1]["end"] <= 2.0)
        env = np.full(500, -80.0)
        env[50:150] = -10.0                                    # the voice holds "a" until 1.5 s
        words = [{"w": "a", "start": 0.5, "end": 0.6}, {"w": "b", "start": 2.0, "end": 2.1}]
        n = wmod.extend_held(words, env, wmod.SONG)
        self.assertEqual(n, 1)
        self.assertAlmostEqual(words[0]["end"], 1.5, places=2)


class FakeInfo:
    width, height, duration, fps = 1080, 1920, 30.0, 30.0


class Editing(unittest.TestCase):
    def job(self):
        s = settings()
        j = pipeline.Job(video=Path("x.mp4"), out_dir=Path("."))
        j.info = FakeInfo()
        words = timed("one two three four five six seven eight", start=1.0)
        lay = capmod.layout_for(1080, 1920, s)
        caps, _, _ = capmod.build(words, s, lay, 30)
        j.data = {"words": words, "captions": [c.to_dict() for c in caps]}
        return j, s

    def test_split_merge_delete_text_time(self):
        j, s = self.job()
        n = len(j.data["captions"])
        edit.apply(j, "split", s, index=0, at=1)
        self.assertEqual(len(j.data["captions"]), n + 1)
        self.assertEqual(j.data["captions"][0]["text"], "one")
        edit.apply(j, "merge", s, index=0)
        self.assertEqual(len(j.data["captions"]), n)
        edit.apply(j, "text", s, index=0, text="Uno, dos")
        self.assertEqual(j.data["captions"][0]["text"], "Uno dos")
        c1 = j.data["captions"][1]
        edit.apply(j, "time", s, index=1, start=c1["start"] + 0.1, end=c1["end"])
        self.assertAlmostEqual(j.data["captions"][1]["start"], c1["start"] + 0.1, places=3)
        edit.apply(j, "delete", s, index=1)
        self.assertEqual(len(j.data["captions"]), n - 1)
        self.assertTrue(j.data["edited"])

    def test_long_typed_text_is_split_up(self):
        j, s = self.job()
        n = len(j.data["captions"])
        edit.apply(j, "text", s, index=0, text="this is far too many words for a single caption")
        self.assertGreater(len(j.data["captions"]), n)
        for c in j.data["captions"]:
            self.assertLessEqual(len(c["text"].split()), 4)
            self.assertEqual(c["errors"], [])


class MoreEditing(unittest.TestCase):
    def test_merge_refuses_to_break_rules(self):
        j, s = Editing().job()
        caps = j.data["captions"]
        while len(caps) > 1 and len((caps[0]["text"] + " " + caps[1]["text"]).split()) <= 4:
            edit.apply(j, "merge", s, index=0)
            caps = j.data["captions"]
        with self.assertRaises(edit.EditError):
            edit.apply(j, "merge", s, index=0)


class ScriptHelp(unittest.TestCase):
    def test_script_fixes_spellings_but_speech_wins(self):
        words = [{"w": "My", "start": 0, "end": 0.2}, {"w": "name's", "start": 0.2, "end": 0.4},
                 {"w": "Acma,", "start": 0.4, "end": 0.8}, {"w": "honestly", "start": 0.8, "end": 1.2},
                 {"w": "hi.", "start": 1.2, "end": 1.4}]
        info = wmod.apply_script(words, [["My", "name's", "Acme,"], ["hi!"]])
        self.assertEqual([w["w"] for w in words], ["My", "name's", "Acme,", "honestly", "hi!"])
        self.assertEqual(info["said_not_in_script"], ["honestly"])      # said but not scripted: kept as said
        self.assertEqual(info["respelled"], 2)


class LyricsTokens(unittest.TestCase):
    def test_years_are_sung_as_years(self):
        class FakeAligner:
            def tokens(self, word, lang):
                return list(word)
        self.assertEqual("".join(wmod.sung_tokens(FakeAligner(), "1999", "en")), "nineteen ninety-nine")
        self.assertEqual("".join(wmod.sung_tokens(FakeAligner(), "love", "en")), "love")
        self.assertEqual("".join(wmod.sung_tokens(FakeAligner(), "42", "en")), "42")


class Jobs(unittest.TestCase):
    def test_burned_video_goes_out_of_date(self):
        d = Path(tempfile.mkdtemp())
        try:
            (d / "x.mp4").write_bytes(b"source")
            j = pipeline.Job(video=d / "x.mp4", out_dir=d / "captioned")
            j.out_dir.mkdir()
            j.output.write_bytes(b"burned!")
            caps = [{"text": "a b", "start": 1.0, "end": 2.0}]
            j.data = {"captions": caps, "settings_key": "k1", "outputs": {"video": str(j.output)},
                      "burn": {"captions_hash": pipeline.captions_hash(caps), "settings_key": "k1", "size": 7}}
            self.assertTrue(pipeline.burned_is_current(j))
            j.data["settings_key"] = "k2"                           # the look changed
            self.assertFalse(pipeline.burned_is_current(j))
            j.data["settings_key"] = "k1"
            j.data["captions"] = [{"text": "a c", "start": 1.0, "end": 2.0}]     # the words changed
            self.assertFalse(pipeline.burned_is_current(j))
            j.data["captions"] = caps
            j.output.write_bytes(b"something else")                 # replaced by another file
            self.assertFalse(pipeline.burned_is_current(j))
            j.output.unlink()                                       # deleted
            self.assertFalse(pipeline.burned_is_current(j))
            j.output.write_bytes(b"burned!")
            j.data["outputs"]["video"] = str(d / "elsewhere.mp4")    # recorded somewhere else (a copied project)
            (d / "elsewhere.mp4").write_bytes(b"burned!")
            self.assertFalse(pipeline.burned_is_current(j))
        finally:
            shutil.rmtree(d)

    def test_script_precedence(self):
        d = Path(tempfile.mkdtemp())
        try:
            v = d / "clip.mp4"
            v.write_bytes(b"x")
            (d / "clip.txt").write_text("from the file", encoding="utf-8")
            j = pipeline.Job(video=v, out_dir=d / "captioned")
            j.info = FakeInfo()
            j.data = {}
            found = script.find_for(v)
            self.assertEqual(found.name, "clip.txt")
            j.script_path, j.script_source = str(found), "file"
            self.assertEqual(j.script(), "from the file")
            self.assertEqual(pipeline.resolve_mode(j), "song")          # lyrics given and no choice made: a song
            j.mode = "speech"
            self.assertEqual(pipeline.resolve_mode(j), "speech")
        finally:
            shutil.rmtree(d)

    def test_find_videos_and_outputs(self):
        d = Path(tempfile.mkdtemp())
        try:
            (d / "a.mp4").write_bytes(b"x")
            (d / "b.MOV").write_bytes(b"x")
            (d / "notes.txt").write_text("x", encoding="utf-8")
            (d / "captioned").mkdir()
            (d / "captioned" / "a.mp4").write_bytes(b"x")
            vids = pipeline.find_videos([str(d)])
            self.assertEqual([v.name for v in vids], ["a.mp4", "b.MOV"])
            s = settings()
            self.assertEqual(pipeline.out_dir_for(vids[0], s), d / "captioned")
            j = pipeline.Job(video=vids[0], out_dir=d)
            self.assertEqual(j.output.name, "a_captioned.mp4")    # never overwrites the source
        finally:
            shutil.rmtree(d)

    def test_hand_edits_in_the_job_file_are_detected(self):
        caps = [{"text": "a b", "start": 1.0, "end": 2.0}]
        h = pipeline.captions_hash(caps)
        caps[0]["text"] = "a c"
        self.assertNotEqual(h, pipeline.captions_hash(caps))


class Settings(unittest.TestCase):
    def test_validate(self):
        self.assertEqual(config.validate({"max_words": "3"}), {"max_words": 3})
        with self.assertRaises(ValueError):
            config.validate({"max_words": 99})
        with self.assertRaises(ValueError):
            config.validate({"encoder": "magic"})
        self.assertEqual(config.validate({"unknown": 1}), {})

    def test_fonts(self):
        for name in render.BUNDLED:
            self.assertTrue(Path(render.font_path(name)).is_file())
        with self.assertRaises(render.FontError):
            render.font_path("No Such Font Anywhere")


# ----------------------------------------------------------------------------- added after the independent review
class LookAlikes(unittest.TestCase):
    def test_every_look_alike_of_a_banned_mark_is_removed(self):
        s = settings()
        for raw in ["wait…", "‚quoted‘", "dot˙above", "a·b", "x•y", "itʼs", "5′",
                    "star＊", "small﹐comma", "、", "rock–solid", "minus−5", "✱note",
                    "dash―bar", "⸺"]:
            out = textmod.tidy(raw, s)
            if out:
                self.assertEqual(textmod.problems(out, s), [], (raw, out))
            self.assertFalse(set("-,.*'") & set(out), (raw, out))
            self.assertTrue(textmod.problems(raw, s) or not raw.strip(".,"), raw)   # caught in raw text too

    def test_invisible_characters_are_dropped(self):
        s = settings()
        self.assertEqual(textmod.tidy("soft­hyphen zero‍width heart❤️ rtl‎", s),
                         "softhyphen zerowidth heart❤ rtl")
        self.assertIn("has invisible characters", textmod.problems("a​b", s))

    def test_slashes(self):
        s = settings()
        self.assertEqual(textmod.tidy("24/7 support, 1/2 price, 50/50 and/or", s), "24/7 support 1/2 price 50/50 and/or")
        self.assertEqual(textmod.tidy("I'm alive / I'm free", s), "Im alive Im free")
        self.assertEqual(textmod.tidy("Rated 4.8/5", s), "Rated 4 point 8/5")
        self.assertEqual(textmod.break_strength("alive /"), 1)

    def test_fixed_spellings_apply_once(self):
        s = settings(replace={"open": "open source", "acma": "Acme", "back pack": "backpack"})
        once = textmod.tidy("your open project loves acma back pack", s)
        self.assertEqual(once, "your open source project loves Acme backpack")
        self.assertEqual(textmod.tidy(once, s), once)
        self.assertEqual(textmod.tidy(textmod.tidy(once, s), s), once)

    def test_font_gaps_are_errors_not_boxes(self):
        st = render.style_from(settings())
        self.assertEqual(render.missing_chars("soft­hyphen a‍b", st), [])     # invisible: nothing drawn
        self.assertEqual(sorted(render.missing_chars("ok ✓ 漢", st)), ["✓", "漢"])
        a, b = render.render("ab", st), render.render("a‍b", st)
        self.assertEqual(a.ink_width, b.ink_width)


class LyricsParsing(unittest.TestCase):
    def test_emphasis_headings_and_labels(self):
        lines = script.parse("## Verse 1\nCall me *maybe* tonight\n*laughs* Remember: this\n*whispers softly*\n"
                             "Chorus (x2):\nSing it loud\n# My Song Title\n[Bridge (2x)]\nWe go\n")
        self.assertEqual(lines, [["Call", "me", "maybe", "tonight"], ["Remember:", "this"], ["Sing", "it", "loud"],
                                 ["Sing", "it", "loud"], ["We", "go"], ["We", "go"]])

    def test_sung_words_are_kept(self):
        lines = script.parse("**[Chorus]**\nSh*t, I'm so f*cking done\nI SAID: GO AWAY\nJOHN: hello there\n"
                             "Turn it to the max 2\nSing it loud (x2)\nHey (2x)\nGo x2\n*laughs*\n**Verse 1:**\n"
                             "**I love you**\nOK: let's go\n")
        self.assertEqual(lines, [["Sh*t,", "I'm", "so", "f*cking", "done"], ["I", "SAID:", "GO", "AWAY"],
                                 ["hello", "there"], ["Turn", "it", "to", "the", "max", "2"],
                                 ["Sing", "it", "loud"], ["Sing", "it", "loud"], ["Hey"], ["Hey"], ["Go"], ["Go"],
                                 ["I", "love", "you"], ["OK:", "let's", "go"]])

    def test_file_encodings(self):
        d = Path(tempfile.mkdtemp())
        try:
            text = "I don’t care… at all"
            for name, data in [("ansi_even", text.encode("cp1252")), ("ansi_odd", (text + "!").encode("cp1252")),
                               ("u16", text.encode("utf-16")), ("u16le", text.encode("utf-16-le")),
                               ("u8", text.encode("utf-8")), ("u8bom", text.encode("utf-8-sig"))]:
                p = d / name
                p.write_bytes(data)
                self.assertTrue(script.read(p).startswith("I don’t care…"), name)
        finally:
            shutil.rmtree(d)


class ScriptMeaning(unittest.TestCase):
    def check(self, said, scripted):
        words = [{"w": w, "start": i * 0.5, "end": i * 0.5 + 0.4} for i, w in enumerate(said.split())]
        wmod.apply_script(words, [scripted.split()])
        return " ".join(w["w"] for w in words), words

    def test_contractions_never_change_the_meaning(self):
        self.assertEqual(self.check("this doesn't replace your doctor", "This does not replace your doctor.")[0],
                         "This doesn't replace your doctor.")
        self.assertEqual(self.check("I don't care", "I do not care.")[0], "I don't care.")
        self.assertEqual(self.check("I do not care", "I don't care.")[0], "I do not care.")
        self.assertEqual(self.check("you will love it", "you'll love it!")[0], "you will love it!")
        self.assertEqual(self.check("we can't do it", "We can do it.")[0], "We can't do it.")
        self.assertEqual(self.check("it's never too late", "It's always too late")[0], "It's never too late")

    def test_split_words_join_and_opposites_never_swap(self):
        self.assertEqual(self.check("it is non toxic", "It is non-toxic.")[0], "It is non-toxic.")
        self.assertEqual(self.check("try north star today", "Try Northstar today.")[0], "Try Northstar today.")
        self.assertEqual(self.check("it is possible", "It is impossible.")[0], "It is possible")
        self.assertEqual(self.check("be careful", "Be careless")[0], "Be careful")

    def test_everyday_words_stay_as_said_names_get_fixed(self):
        self.assertEqual(self.check("then we go", "the we go")[0], "then we go")
        self.assertEqual(self.check("my name is acma today", "My name is Acme today.")[0], "My name is Acme today.")
        text, words = self.check("try the back pack strap", "Try the backpack strap.")
        self.assertEqual(text, "Try the backpack strap.")
        self.assertEqual((words[2]["start"], words[2]["end"]), (1.0, 1.9))    # one word over both heard words


class HandTiming(unittest.TestCase):
    def build(self):
        s = settings()
        lay = capmod.layout_for(1080, 1920, s)
        words = timed("your gut needs more", start=1.0) + timed("than another pill", start=3.0) + \
            timed("to enjoy meals", start=5.0)
        caps, pieces, _ = capmod.build(words, s, lay, duration=10)
        return s, lay, caps, pieces

    def recheck(self, s, lay, caps, pieces):
        for c in caps:
            c.edited = True
        capmod.set_times(caps, pieces, s, 10)
        for c in caps:
            capmod.fit(c, lay, s)
        capmod.check_timing(caps, s, pieces)
        return capmod.summary(caps)

    def test_problems_in_hand_set_times_are_reported(self):
        s, lay, caps, pieces = self.build()
        self.assertEqual(capmod.summary(caps)["errors"], [])
        caps[1].start, caps[1].end = 0.5, 2.0                  # moved before the caption before it
        chk = self.recheck(s, lay, caps, pieces)
        self.assertTrue(any("out of order" in e for x in chk["errors"] for e in x["errors"]), chk)
        s, lay, caps, pieces = self.build()
        caps[1].start = caps[0].start + 0.05                   # squeezes the first one to a flash
        chk = self.recheck(s, lay, caps, pieces)
        self.assertTrue(any("on screen only" in e for x in chk["errors"] for e in x["errors"]), chk)
        s, lay, caps, pieces = self.build()
        caps[2].start -= 0.9                                   # shown 0.9 s before its first word
        chk = self.recheck(s, lay, caps, pieces)
        self.assertEqual(chk["errors"], [])
        self.assertTrue(any("before its first word" in f for x in chk["flags"] for f in x["flags"]), chk)

    def test_unsure_flag_survives_other_edits(self):
        s = settings()
        j = pipeline.Job(video=Path("x.mp4"), out_dir=Path("."))
        j.info = FakeInfo()
        words = timed("we sing along", start=1.0) + timed("all night long", start=3.0) + timed("so loud", start=5.0)
        words[3]["conf"] = 0.0
        lay = capmod.layout_for(1080, 1920, s)
        caps, _, _ = capmod.build(words, s, lay, 30)
        j.data = {"words": words, "captions": [c.to_dict() for c in caps]}
        self.assertIn("timing unsure", j.data["captions"][1]["flags"])
        edit.apply(j, "text", s, index=0, text="we sing along now")      # another caption changed
        self.assertIn("timing unsure", j.data["captions"][1]["flags"])
        c1 = j.data["captions"][1]
        edit.apply(j, "time", s, index=1, start=c1["start"] + 0.3, end=c1["end"])   # its own times set by hand
        self.assertNotIn("timing unsure", j.data["captions"][1]["flags"])

    def test_unsure_last_word_is_flagged(self):
        s = settings()
        lay = capmod.layout_for(1080, 1920, s)
        words = timed("we sing along", start=1.0)
        words[-1]["conf"] = 0.0
        caps, _, _ = capmod.build(words, s, lay, duration=10)
        self.assertIn("timing unsure", caps[-1].flags)


class EditingTimes(unittest.TestCase):
    def job(self, words):
        s = settings()
        j = pipeline.Job(video=Path("x.mp4"), out_dir=Path("."))
        j.info = FakeInfo()
        lay = capmod.layout_for(1080, 1920, s)
        caps, _, _ = capmod.build(words, s, lay, 30)
        j.data = {"words": words, "captions": [c.to_dict() for c in caps]}
        return j, s

    def test_merge_refuses_across_silence(self):
        j, s = self.job(timed("hello there", start=1.0) + timed("my friend", start=4.0))
        self.assertEqual(len(j.data["captions"]), 2)
        with self.assertRaises(edit.EditError) as e:
            edit.apply(j, "merge", s, index=0)
        self.assertIn("pause", str(e.exception))

    def test_typed_words_always_get_readable_time_inside_the_caption(self):
        cases = [("hello there my friend", "hello there my friend you are great", None),
                 ("hello there my friend", "hello there friend again", 3),
                 ("hello there my friend", "oh wow hello there my friend", None)]
        for heard, typed, split_at in cases:
            j, s = self.job(timed(heard, start=1.0, word_s=0.3, gap=0.05) + timed("and more words", start=4.0))
            c0 = dict(j.data["captions"][0])
            edit.apply(j, "text", s, index=0, text=typed)
            if split_at is not None:
                edit.apply(j, "split", s, index=0, at=split_at)
            caps = j.data["captions"]
            mine = [c for c in caps if c["start"] < 3.9]
            self.assertEqual(j.data["check"]["errors"], [], (typed, caps))
            self.assertAlmostEqual(mine[0]["start"], c0["start"], places=3)
            self.assertLessEqual(mine[-1]["end"], 4.0)
            for a, b in zip(caps, caps[1:]):
                self.assertLessEqual(a["end"], b["start"] + 1e-6, (typed, caps))
            for c in mine:
                self.assertGreaterEqual(c["end"] - c["start"], 0.1, (typed, caps))

    def test_a_moved_caption_keeps_its_place_when_retyped(self):
        j, s = self.job(timed("hello there my friend", start=1.0) + timed("and more words", start=5.0))
        c = j.data["captions"][0]
        edit.apply(j, "time", s, index=0, start=c["start"] + 1.2, end=c["end"] + 1.2)
        edit.apply(j, "text", s, index=0, text="hello there my good old friend")
        caps = j.data["captions"]
        self.assertEqual(j.data["check"]["errors"], [], caps)
        self.assertAlmostEqual(caps[0]["start"], c["start"] + 1.2, places=3)

    def test_split_after_a_spelling_fix_uses_the_words_times(self):
        words = timed("one two three", start=1.0, word_s=0.3, gap=0.2)
        j, s = self.job(words)
        edit.apply(j, "text", s, index=0, text="uno two three")
        edit.apply(j, "split", s, index=0, at=1)
        a, b = j.data["captions"][0], j.data["captions"][1]
        self.assertEqual((a["text"], b["text"]), ("uno", "two three"))
        self.assertAlmostEqual(a["end"], words[0]["end"], places=3)   # the end of "one" as heard
        self.assertAlmostEqual(b["start"], words[1]["start"], places=3)   # "two" starts being said
        self.assertEqual(j.data["check"]["flags"], [])


class Naming(unittest.TestCase):
    def test_videos_never_share_or_replace_files(self):
        d = Path(tempfile.mkdtemp())
        try:
            for n in ("ad1.mp4", "ad1.mov", "solo.mov"):
                (d / n).write_bytes(b"x")
            s = settings()
            with self.assertRaises(media_error()) as e:          # same name, one output folder: refused, never mixed
                pipeline.make_jobs([str(d)], s)
            self.assertIn("rename one of them", str(e.exception))
            self.assertNotIn("default output folder", str(e.exception))
            self.assertEqual(pipeline.make_jobs([str(d / "solo.mov")], s)[0].output.name, "solo.mp4")
            # one shared folder (a full path) for two folders with the same file name: refused, never mixed up
            (d / "f1").mkdir()
            (d / "f2").mkdir()
            (d / "f1" / "clip.mp4").write_bytes(b"x")
            (d / "f2" / "clip.mp4").write_bytes(b"x")
            with self.assertRaises(media_error()):
                pipeline.make_jobs([str(d / "f1"), str(d / "f2")], settings(out_dir=str(d / "out")))
            # out_dir pointing at another video's folder never targets that video
            j = pipeline.make_jobs([str(d / "f2" / "clip.mp4")], settings(out_dir=str(d / "f1")))[0]
            self.assertEqual(j.output, d / "f1" / "clip_captioned.mp4")
        finally:
            shutil.rmtree(d)

    def test_job_file_edited_outside_is_read_again(self):
        d = Path(tempfile.mkdtemp())
        try:
            v = d / "clip.mp4"
            media_mod().run([media_mod().tool("ffmpeg"), "-v", "error", "-y", "-f", "lavfi", "-i",
                             "color=s=64x64:d=1", "-c:v", "libx264", "-pix_fmt", "yuv420p", str(v)])
            j = pipeline.make_jobs([str(v)], settings())[0]
            pipeline.load_job(j)
            j.data["captions"] = [{"text": "a b", "start": 0.1, "end": 0.5}]
            pipeline.save_job(j)
            self.assertFalse(pipeline.reload_if_changed(j))
            data = json.loads(j.job_file.read_text(encoding="utf-8"))
            data["captions"][0]["text"] = "edited externally"
            import os
            import time as _t
            j.job_file.write_text(json.dumps(data), encoding="utf-8")
            os.utime(j.job_file, (_t.time() + 5, _t.time() + 5))
            self.assertTrue(pipeline.reload_if_changed(j))
            self.assertEqual(j.data["captions"][0]["text"], "edited externally")
            self.assertTrue(j.data["edited"])
        finally:
            shutil.rmtree(d)


class JobFiles(unittest.TestCase):
    def make(self, d: Path, name="clip.mp4") -> Path:
        v = d / name
        media_mod().run([media_mod().tool("ffmpeg"), "-v", "error", "-y", "-f", "lavfi", "-i", "color=s=64x64:d=1",
                         "-c:v", "libx264", "-pix_fmt", "yuv420p", str(v)])
        return v

    def test_damaged_or_foreign_job_files_are_never_overwritten(self):
        d = Path(tempfile.mkdtemp())
        try:
            v = self.make(d)
            j = pipeline.make_jobs([str(v)], settings())[0]
            j.out_dir.mkdir()
            j.job_file.write_text('{"oncue": 1, "captions": [', encoding="utf-8")       # cut off half way
            with self.assertRaises(media_error()):
                pipeline.load_job(j)
            other = self.make(d, "clip.mov")                       # a different video with the same name
            j.job_file.write_text(json.dumps({"oncue": 1, "video": str(other)}), encoding="utf-8")
            with self.assertRaises(media_error()) as e:
                pipeline.load_job(pipeline.make_jobs([str(v)], settings())[0])
            self.assertIn("rename one of them", str(e.exception))
        finally:
            shutil.rmtree(d)

    def test_edits_of_a_replaced_video_are_kept_in_a_copy(self):
        d = Path(tempfile.mkdtemp())
        try:
            v = self.make(d)
            j = pipeline.make_jobs([str(v)], settings())[0]
            j.out_dir.mkdir()
            old = {"oncue": 1, "video": str(v), "source": {"size": 1, "mtime": 0}, "edited": True,
                   "captions": [{"text": "my careful edit", "start": 0.1, "end": 0.6}]}
            j.job_file.write_text(json.dumps(old), encoding="utf-8")
            pipeline.load_job(j)                                 # the video changed since: a new job...
            self.assertEqual(j.data, {})
            pipeline.save_job(j)                                 # ...but the old edits are kept in a copy
            copy = Path(j.data["dropped_edits"])
            self.assertEqual(json.loads(copy.read_text(encoding="utf-8"))["captions"][0]["text"], "my careful edit")
        finally:
            shutil.rmtree(d)

    def test_cleared_lyrics_and_a_new_lyrics_file(self):
        d = Path(tempfile.mkdtemp())
        try:
            v = self.make(d, "song.mp4")
            (d / "song.txt").write_text("old words", encoding="utf-8")
            j = pipeline.make_jobs([str(v)], settings())[0]
            pipeline.load_job(j)
            self.assertEqual(j.script(), "old words")
            j.script_text, j.script_path, j.script_source = None, None, "none"          # cleared in the app
            j.data["script_cleared"] = {"sig": pipeline.file_sig(d / "song.txt")}
            pipeline.save_job(j)
            j2 = pipeline.make_jobs([str(v)], settings())[0]
            pipeline.load_job(j2)
            self.assertIsNone(j2.script())                           # the file that was there stays ignored
            import os
            import time as _t
            (d / "song.txt").write_text("new words", encoding="utf-8")
            os.utime(d / "song.txt", (_t.time() + 5, _t.time() + 5))
            j3 = pipeline.make_jobs([str(v)], settings())[0]
            pipeline.load_job(j3)
            self.assertEqual(j3.script(), "new words")               # a new lyrics file is used
        finally:
            shutil.rmtree(d)

    def test_paths_are_absolute_and_frame_checks_count(self):
        import os
        d = Path(tempfile.mkdtemp())
        cwd = os.getcwd()
        try:
            v = self.make(d)
            os.chdir(d)
            j = pipeline.make_jobs(["clip.mp4"], settings())[0]
            self.assertTrue(j.video.is_absolute() and j.output.is_absolute())
            os.chdir(cwd)
            j.out_dir.mkdir()
            j.output.write_bytes(b"burned")
            caps = [{"text": "a b", "start": 0.1, "end": 0.5}]
            j.info = media_mod().probe(v)
            j.data = {"captions": caps, "settings_key": "k", "check": {"ok": True}, "outputs": {"video": "captioned/clip.mp4"},
                      "burn": {"captions_hash": pipeline.captions_hash(caps), "settings_key": "k", "size": 6}}
            self.assertTrue(pipeline.burned_is_current(j))           # an older relative record still counts
            self.assertEqual(pipeline.status_of(j), "done")
            j.data["verify"] = {"ok": False, "frames": 30, "wrong_frames": 3}
            self.assertEqual(pipeline.status_of(j), "needs_fix")     # a failed frame check is never "done"
        finally:
            os.chdir(cwd)
            shutil.rmtree(d)


def media_error():
    from oncue.media import MediaError
    return MediaError


def media_mod():
    from oncue import media
    return media


class CommandLine(unittest.TestCase):
    def run_cli(self, *args):
        import contextlib
        import io
        from oncue import __main__ as cli
        out, err = io.StringIO(), io.StringIO()
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
            code = cli.main(list(args))
        return code, out.getvalue(), err.getvalue()

    def test_json_errors_are_json(self):
        code, out, _ = self.run_cli("run", "--bogus", "x", "--json")
        self.assertEqual(code, 2)
        self.assertIn("error", json.loads(out))
        code, out, _ = self.run_cli("check", "/no/such/video.mp4", "--json")
        self.assertEqual(code, 1)
        self.assertEqual(json.loads(out)["results"][0]["status"], "error")
        code, out, _ = self.run_cli("settings", "--json")
        self.assertEqual(code, 0)
        self.assertEqual(json.loads(out)["max_words"], 4)
        code, out, _ = self.run_cli("run", "x.mp4", "--set", "nope=1", "--json")
        self.assertEqual(code, 2)
        self.assertIn("unknown setting", json.loads(out)["error"])
        code, out, _ = self.run_cli("run", "/no/such/folder", "/no/such/clip.mp4", "--no-burn", "--json")
        self.assertEqual(code, 1)
        self.assertEqual([r["status"] for r in json.loads(out)["results"]], ["error", "error"])
        code, out, _ = self.run_cli("--json")                   # never starts the app: an error instead
        self.assertEqual(code, 2)
        self.assertIn("error", json.loads(out))
        code, out, _ = self.run_cli("check", "x.mp4", "--set", "font=No Such Font", "--json")
        self.assertEqual(code, 2)


class AppServer(unittest.TestCase):
    def test_only_local_pages_may_use_it(self):
        from oncue import server
        self.assertEqual(server._host("127.0.0.1:8003"), "127.0.0.1")
        self.assertEqual(server._host("[::1]:8003"), "::1")
        self.assertEqual(server._host("localhost"), "localhost")
        self.assertNotIn(server._host("evil.example:8003"), server.LOCAL_HOSTS)

    def test_video_parts(self):
        from starlette.requests import Request
        from oncue import server
        d = Path(tempfile.mkdtemp())
        try:
            p = d / "v.mp4"
            p.write_bytes(bytes(range(256)) * 40)               # 10240 bytes
            req = Request({"type": "http", "method": "GET", "path": "/", "headers": [(b"range", b"bytes=100-199")]})
            r = server._serve_part(req, p)
            self.assertEqual(r.status_code, 206)
            self.assertEqual(r.headers["content-range"], "bytes 100-199/10240")
            self.assertEqual(r.body, (bytes(range(256)) * 40)[100:200])
            req = Request({"type": "http", "method": "GET", "path": "/", "headers": [(b"range", b"bytes=-50")]})
            self.assertEqual(server._serve_part(req, p).headers["content-range"], "bytes 10190-10239/10240")
            req = Request({"type": "http", "method": "GET", "path": "/", "headers": [(b"range", b"bytes=500-100")]})
            self.assertEqual(server._serve_part(req, p).status_code, 416)
        finally:
            shutil.rmtree(d)

    def test_same_name_uploads(self):
        from oncue import server
        d = Path(tempfile.mkdtemp())
        old = server.UPLOADS
        try:
            server.UPLOADS = d
            for content, name, want in [(b"first", "clip.mp4", "clip.mp4"), (b"first", "clip.mp4", "clip.mp4"),
                                        (b"second", "clip.mp4", "clip (2).mp4"), (b"third", "clip.mov", "clip (3).mov")]:
                tmp = d / ".t.part"
                tmp.write_bytes(content)
                import hashlib
                dest, _ = server._upload_place(tmp, name, hashlib.sha1(content).hexdigest())
                self.assertEqual(dest.name, want)
                self.assertEqual(dest.read_bytes(), content)
        finally:
            server.UPLOADS = old
            shutil.rmtree(d)


if __name__ == "__main__":
    unittest.main()
