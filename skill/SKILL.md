---
name: oncue
description: Caption videos with OnCue. It burns captions that show only while each word is said, with at most 4 words on one line, inside the configured safe box, and without the characters - , . * '. It works for speech videos and for song videos with lyrics. Use it whenever the user asks to caption or subtitle videos, burn captions, make or fix an SRT, or time lyrics to a song.
---

# OnCue: timed, burned-in captions

OnCue lives in `{{ONCUE_DIR}}`. Run it with `"{{ONCUE_DIR}}\oncue.bat" <command> ... --json`, which always returns one
JSON object on stdout: `{"results": [...]}` for commands about videos, or `{"error": "..."}` when the command itself
could not run (a wrong option, an unknown setting). Progress goes to stderr, and you can ignore it. Exit code: 0 = every
video done, 1 = something needs a look or failed, 2 = the command was wrong.

OnCue enforces these formatting and timing rules by construction, so never re-implement them by hand:

- **Timing:** each caption appears on the frame closest to the moment its first word starts, and is gone on the frame
  closest to the moment its last word ends (the frames' real timestamps are used, so phone videos with a variable
  frame rate are exact too). The captioned copy has exactly the original's frames.
  - A pause shorter than `min_gap` (0.15 s) does not blank the screen, because a blank that short reads as a flicker.
  - Any longer pause leaves the screen empty.
- **Words:** at most 4 words, on one line, and never wrapped. The characters `- , . * '` and every look-alike (curly
  quotes, dashes, `…`, `·`, `•`, low quotes, fullwidth forms) are never shown; invisible characters (soft hyphens,
  zero-width joiners) are dropped. Numbers that would lose their meaning are rewritten: `$19.99` becomes `$19 99`, `2.5`
  becomes `2 point 5`, and `site.com` becomes `site dot com`. `24/7` and `1/2` keep their slash.
- **Place:**
  - Captions sit just above the orange line of the guide, centred.
  - Every caption is drawn, and its real pixels are checked against the red box, outline and shadow included. No pixel
    may come within `side_margin` (40 px at 1080 wide) of the box's left or right edge.
  - A group of words that does not fit is never used; it is split differently.
  - A single word too wide for the box on its own is shrunk to fit and flagged.
- **Style:** white Figtree Bold (an open Proxima Nova look-alike), a black outline, and a slight shadow.

## Commands

| Goal | Command |
| --- | --- |
| Caption and burn videos or whole folders | `oncue.bat run "C:\path\clip.mp4" "C:\folder" --json` |
| Make the captions only (job file + SRT), to check them first | `oncue.bat run ... --no-burn --json` |
| Song with lyrics | Put the lyrics in `clip.txt` next to `clip.mp4`, then `oncue.bat run clip.mp4 --json` (lyrics found = song mode). Or `--song --script lyrics.txt` |
| Speech that has a script (fixes brand spellings) | `oncue.bat run clip.mp4 --speech --script script.txt --json` |
| Re-check captions after editing the job file | `oncue.bat check clip.mp4 --json` |
| Burn the (edited) captions | `oncue.bat burn clip.mp4 --json` |
| See every caption over its frame | `oncue.bat sheet clip.mp4`, then Read the printed `.jpg` |
| Prove the burned video is frame-exact | `oncue.bat verify clip.mp4 --json` (or `run ... --verify`) |
| Settings | `oncue.bat settings --json`; change for one run with `--set font_size=64`; save with `oncue.bat settings --set key=value` |
| New guide picture (red box + orange line) | `oncue.bat box "C:\path\guide.png"` |
| Health check | `oncue.bat doctor --json` |
| The app for the user | `"{{ONCUE_DIR}}\start.bat"`, which opens http://127.0.0.1:8003 |

Outputs go to a `captioned` folder next to each video:

- `clip.mp4`, the burned video;
- `clip.srt`;
- `clip.oncue.json`, the job file;
- `clip_check.jpg`, the contact sheet, made when something needs a look or with `--sheet`.

Two videos that would need the same file names (`ad1.mp4` and `ad1.mov` in one folder, or `clip.mp4` from two folders
with `out_dir` set to one full path) are refused with an error asking to rename one; one video's files never replace
another's. With `out_dir` set to one full path, names end in `_captioned`. Always take paths from the JSON result
instead of guessing them.

Re-running is cheap:

- Word timings are kept in the job file and reused.
- Caption edits are kept unless you pass `--rebuild`.
- `run` does not burn a video again when nothing changed since its last burn; `burn` always burns.

## Reading a result

`run`, `burn` and `check` return `{"results": [ ... ]}`, one entry per video, with these fields:

- `status`:
  - `done` means what was asked finished with no rule broken. `burned: true` once the video is burned and up to date
    (the file is there, where the job puts it, as OnCue wrote it).
  - `needs_fix` means a caption breaks a rule (so it was not burned), or the frame check failed.
  - `error` means the video failed; read `error`.
- `output`: the burned video. `output_outdated` means the captions changed after the last burn; run `burn` again.
- `problems`: blocking. A list of `{caption, text, errors}`, for example "touches the right edge (12 px too far)",
  "out of order: starts at 3.10 s, before caption 4", "overlaps caption 7 by 0.30 s" or "on screen only 0.04 s".
- `to_look_at`: not blocking.
  - `shrunk to 91% to fit`: one long word.
  - `timing unsure`: the first or last word of a song caption was hard to hear.
  - `starts 0.90 s before its first word is said`, `stays 1.20 s after its last word ends`: times set by hand that
    differ from when the words are heard. Fine if deliberate (the user asked for it); otherwise fix them.
- `notes`, which can include:
  - number rewrites;
  - script words not heard;
  - lyric words placed with low certainty;
  - lyric lines spread out to fit the singing;
  - singing with no lyrics placed;
  - caption edits replaced because the words were timed again (the old captions are saved; `file` says where);
  - an encoder fallback, or an HDR video tone-mapped to standard range.

  The last two lyric notes almost always mean the lyrics don't match what is sung there.
- `frame_check`: with `--verify`, `{ok, frames, wrong_frames}` (and `reason`, such as a frame-count mismatch). If it is
  not `ok`, the status is `needs_fix`: report it.
- `seconds`: how long each step took.

## Fixing captions (edit the job file, then `check`, then `burn`)

`clip.oncue.json` → `"captions"` is a list of objects with these fields:

| Field | Meaning |
| --- | --- |
| `text` | the words shown |
| `start` | seconds, when the caption appears |
| `end` | seconds, when it disappears |
| `first` / `last` | word indexes; leave them |
| `said` | when its words are heard, `[start, end]`; leave it (your times are compared with it) |
| `scale` | 1 = normal size |
| `ink` | the pixels it covers |
| `flags` | worth a look, not blocking |
| `errors` | blocking |

You may change `text`, `start` and `end`, delete an entry, or split one entry into two (give each part its share of
`said`). OnCue notices that the file was edited, keeps your captions as they are, cleans the text with the same rules (it
removes banned characters), and checks the box and the timing again. If the user has the app open, it picks up and
checks your edit by itself. A job file that isn't valid JSON is reported as an error and never overwritten: fix it.

Keep these rules when editing (`check` reports any you break):

- `start` must be strictly increasing, and captions must not overlap (blocking errors).
- No caption may be on screen for less than 0.1 s (blocking).
- No caption may have more than 4 words.
- Keep `start` and `end` on the words' own times (`said`) unless the user wants otherwise (flagged, not blocking).
- To go back to automatic captions: `run ... --rebuild`.

Prefer fixing the cause over hand-editing:

- **Misheard word:** in speech mode, the transcript decides the text. Use `--set replace=acma:Acme` for one run, or save it with
  `oncue.bat settings --set "replace=acma:Acme,back pack:backpack"`. Alternatively, pass the script with `--speech --script`,
  which fixes the spelling of names and rarer words that match. What was said always wins: a contraction stays as said
  ("doesn't" is never turned into "does"), small everyday words are never respelled, and words the speaker said
  differently from the script stay as said (listed under "script words not heard").
- **Song words "timing unsure":**
  1. Compare that part of the lyrics with what is sung. The singer may skip, add or repeat a line.
  2. Fix `clip.txt` so it is exactly what is sung, with one sung line per line. Repeats must be written out, or marked
     with `(x2)` at the end of the line or `[Chorus x2]` above a block. Labels (`[Verse]`, `Chorus:`) and `*stage
     directions*` are ignored; censored words such as `f*ck` and lines in capitals are kept as sung words.
  3. Run again; the lyrics change makes it re-time automatically.
- **Captions too big or too small:** use `--set font_size=...`. The box check re-splits automatically.

## Workflow for a batch

1. Run `oncue.bat run <files or folder> --json` (add `--verify` when the user wants proof).
2. Report per video: `done`, `needs_fix` or `error`, the output path, and anything in `to_look_at`.
3. Never claim captions are correct without having looked. If there are flags, Read the `clip_check.jpg` contact sheet:
   problems are shown in red, flags in amber.
4. Fix `needs_fix` items as described above, run `check`, then `burn`.

## Don'ts

- Do not change `box`, `side_margin`, `line_gap`, `banned` or `max_words` unless the user asks. They enforce the configured
  layout and formatting rules.
- Do not burn with `--force` unless the user explicitly accepts a rule break.
- Do not caption a song in speech mode. Song timing needs the lyrics, and the voice is separated from the music first.
