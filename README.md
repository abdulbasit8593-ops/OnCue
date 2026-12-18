# OnCue

**Frame-exact, rule-enforced video captioning and burn-in for speech and songs.**

OnCue transcribes speech or aligns provided song lyrics down to the exact word boundary, splits lines with dynamic programming, renders each caption with HarfBuzz and Pillow to verify its real pixels against a safe-box guide, burns captions in a single FFmpeg pass, and can verify every output frame against the source.

It runs locally through a browser app (`http://127.0.0.1:8003`), a machine-readable JSON CLI (`oncue.bat` / `oncue.sh`), and an installable agent skill (`skill/SKILL.md`). OnCue reuses the Python environment and speech models of its companion repository, [**SceneScope**](https://github.com/abdulbasit8593-ops/SceneScope), so large speech weights are never downloaded twice.

---

## Key Capabilities

- **Word-accurate timing for speech and songs**
  - **Speech mode:** Transcribes with NVIDIA Parakeet TDT 0.6B (`en` v2 or `multi` v3 across 25 European languages) and refines word boundaries with forced alignment (MMS or wav2vec) via [SceneScope](https://github.com/abdulbasit8593-ops/SceneScope). Optional scripts fix spellings and join split words while keeping what was actually spoken (preserving contractions, negations, and function words).
  - **Song mode:** Separates vocals with `Kim_Vocal_2.onnx` (MDX-Net via ONNX Runtime), runs 20 ms windowed acoustic emissions and custom CTC Viterbi alignment with inter-line filler states and silence/voice-activity penalties, and extends held notes using a 10 ms RMS loudness envelope until the voice drops.
- **Rule-enforced text normalization and line breaking**
  - Normalizes Unicode look-alikes (curly quotes, dashes, ellipses, bullets, fullwidth forms) and strips invisible control/format characters.
  - Preserves meaning when removing punctuation (`1,000` -> `1000`, `$19.99` -> `$19 99`, `2.5%` -> `2 point 5%`, `example.com` -> `example dot com`, keeping `3:30` and `24/7`).
  - Splits captions on one line (default max 4 words, ideal 3) using exact dynamic programming guided by punctuation breaks, pauses, trailing function-word penalties, `keep_together` phrases, and number-unit cohesion.
- **Pixel-verified safe-box layout**
  - Detects the safe rectangle and lower baseline divider from a guide image (bundled `1080x1920` default, replaceable via CLI or UI).
  - Renders each caption once (white fill, outline, blurred shadow) and verifies the actual visible pixel bounds (`alpha >= 8`) against the configured margins. Oversized multi-word groups are rejected and re-chunked; lone long words binary-search down to `min_scale` (default `0.8`) and are flagged.
- **Frame-exact FFmpeg burning and proof**
  - Reads per-frame packet timestamps (`pts_time`) via `ffprobe` for exact variable-frame-rate (VFR) handling, and places overlay switches at `0.75` between consecutive frames so rounding onto coarse integer-frame clocks (such as CapCut `1/30 s` timescale exports) lands on the exact target frame.
  - Syncs decoded audio to the first video frame (`adelay` / `atrim`), tone-maps HDR (HLG/HDR10) to BT.709 SDR when `zscale` and `tonemap` are available, auto-selects hardware encoders (`h264_nvenc`, `h264_qsv`, `h264_amf`, falling back to `libx264`), and preserves MP4-compatible audio streams without re-encoding.
  - Includes a frame-by-frame verifier (`verify`) that decodes the caption strip of source and output to confirm every frame and total frame count match.
- **Shared job state for UI, CLI, and automation**
  - Every video writes a deterministic `.oncue.json` job file alongside `.mp4`, `.srt` (for CapCut or other NLEs), and optional `_check.jpg` contact sheets.
  - Edits made externally (e.g., via CLI or Claude Code) are automatically picked up, re-checked, and synced in the web app using modification-time stamps and content hashes; replaced edits are backed up to `<name>.edits-<timestamp>.json`.
- **Phased batch execution for smaller GPUs**
  - On CUDA GPUs under 10 GB VRAM, the batch runner processes all songs' vocal separation, then all speech ASR, then forced alignment, releasing each model between phases while burning finished videos concurrently in a thread pool.

---

## System Architecture

```mermaid
flowchart TB
    subgraph entry["Entry Points"]
        web["Web UI (index.html, oncue.js)"]
        cli["CLI (oncue.bat / oncue.sh)"]
        skill["Agent Skill (skill/SKILL.md)"]
    end

    subgraph core["OnCue Core (oncue/)"]
        srv["FastAPI Server (server.py, 127.0.0.1:8003)"]
        runner["Batch Runner & Queue (pipeline.py)"]
        align["Words, CTC Viterbi & Vocals (words.py, align.py, vocals.py)"]
        text["Text, Chunking & Layout (script.py, text.py, chunk.py, captions.py, render.py, layout.py)"]
        editor["Interactive Edits (edit.py)"]
        burner["Burn, Media & Verify (burn.py, media.py, verify.py, export.py)"]
    end

    subgraph ss["Companion Repo: SceneScope"]
        asr["Parakeet TDT 0.6B (v2/v3 ONNX)"]
        fa["Forced Aligner (MMS / wav2vec)"]
    end

    subgraph runtime["Local Models, Tools & Storage"]
        uvr["Kim Vocal 2 (models/Kim_Vocal_2.onnx)"]
        ff["FFmpeg / ffprobe (NVENC, QSV, AMF, x264)"]
        assets["Figtree Fonts (OFL) & Guide PNG"]
        data["Local State (data/: settings, queue, cache, uploads)"]
    end

    subgraph out["Per-Video Outputs (captioned/)"]
        mp4["Burned Video (.mp4)"]
        srt["Subtitles (.srt for CapCut / NLEs)"]
        job["Job Contract (.oncue.json)"]
        sheet["Contact Sheet (_check.jpg)"]
    end

    web -->|"HTTP JSON & range stream"| srv
    skill -->|"--json commands"| cli
    srv --> runner
    srv --> editor
    cli --> runner
    cli --> burner

    runner --> align
    runner --> text
    runner --> burner
    editor --> text

    align -->|"scenescope.transcribe"| asr
    align -->|"scenescope.align"| fa
    align -->|"ONNX Runtime"| uvr
    align <-->|"voice cache (.npy)"| data

    text --> assets
    burner --> ff
    align -->|"audio decode & pts_time"| ff
    srv <--> data
    runner <--> data

    burner --> mp4
    burner --> srt
    burner --> sheet
    runner <--> job
    editor <--> job
    skill -.->|"direct edits + check"| job

    classDef entryCls fill:#2563eb,stroke:#1d4ed8,color:#ffffff
    classDef coreCls fill:#0f766e,stroke:#115e59,color:#ffffff
    classDef ssCls fill:#7c3aed,stroke:#6d28d9,color:#ffffff
    classDef rtCls fill:#475569,stroke:#334155,color:#ffffff
    classDef outCls fill:#b45309,stroke:#92400e,color:#ffffff

    class web,cli,skill entryCls
    class srv,runner,align,text,editor,burner coreCls
    class asr,fa ssCls
    class uvr,ff,assets,data rtCls
    class mp4,srt,job,sheet outCls
```

---

## End-to-End Automation Pipeline

```mermaid
flowchart LR
    in1["Video / Folder Intake"] --> probe["Probe & Frame PTS (ffprobe)"]
    probe --> mode{"Mode (auto / speech / song)"}

    mode -->|"song (lyrics found or --song)"| s1["Decode 44.1 kHz Stereo"]
    s1 --> s2["Kim Vocal 2 Separation"]
    s2 --> s3["Resample 16 kHz Mono (cached)"]
    s3 --> s4["20 ms Emissions + CTC Viterbi"]
    s4 --> s5["Held-Note RMS Extension"]

    mode -->|"speech"| sp1["Decode 16 kHz Mono (synced)"]
    sp1 --> sp2["Parakeet ASR"]
    sp2 --> sp3["MMS / wav2vec Refinement"]
    sp3 --> sp4["Optional Script Respell"]

    s5 --> clean["Unicode Clean & Rewrites (text.py)"]
    sp4 --> clean

    clean --> dp["DP Word Grouping (chunk.py)"]
    dp --> fit["HarfBuzz/Pillow Render & Box Check"]
    fit -->|"2+ words overflow"| dp
    fit -->|"fits or lone word shrunk"| time["Timing & Rule Validation"]

    time --> files["Write .srt, .oncue.json, _check.jpg"]
    files --> gate{"Burn Enabled & No Errors?"}
    gate -->|"no"| review["Review / Edit (UI, CLI, Agent)"]
    review -->|"check / burn"| gate
    gate -->|"yes"| track["Write Strip PNGs & ffconcat (0.75 switch)"]
    track --> enc["FFmpeg Overlay & Encode (parallel pool)"]
    enc --> ver{"--verify?"}
    ver -->|"yes"| proof["Frame-by-Frame Strip Verification"]
    ver -->|"no"| done["Done (captioned/*.mp4)"]
    proof --> done

    classDef ioCls fill:#2563eb,stroke:#1d4ed8,color:#ffffff
    classDef songCls fill:#9333ea,stroke:#7e22ce,color:#ffffff
    classDef spCls fill:#0284c7,stroke:#0369a1,color:#ffffff
    classDef capCls fill:#0f766e,stroke:#115e59,color:#ffffff
    classDef burnCls fill:#b45309,stroke:#92400e,color:#ffffff
    classDef decCls fill:#475569,stroke:#334155,color:#ffffff

    class in1,done ioCls
    class s1,s2,s3,s4,s5 songCls
    class sp1,sp2,sp3,sp4 spCls
    class clean,dp,fit,time,files capCls
    class track,enc,proof burnCls
    class probe,mode,gate,ver,review decCls
```

---

## Job & Output Data Model

Every processed video is tracked by a single JSON contract (`<name>.oncue.json`, schema version `oncue: 1`). Both the web UI and external automation read and update this file; `words_key`, `settings_key`, and `captions_hash` determine which stages can be skipped safely on re-runs.

```mermaid
erDiagram
    JOB_FILE {
        int oncue
        string video
        string mode
        string mode_choice
        string words_key
        string settings_key
        string captions_hash
        bool edited
        string script_source
        string updated
    }
    SOURCE_INFO {
        int width
        int height
        float fps
        float duration
        string vcodec
        string audio_codec
        int size
        float mtime
    }
    WORD {
        string w
        float start
        float end
        float conf
        string src
        int line
    }
    CAPTION {
        string text
        float start
        float end
        int first
        int last
        float scale
        bool unsure
        bool edited
    }
    CHECK_SUMMARY {
        bool ok
        int captions
        int widest_px
    }
    BURN_RECORD {
        string encoder
        float seconds
        int size
        string captions_hash
        string settings_key
    }
    FRAME_CHECK {
        bool ok
        int frames
        int wrong_frames
        float noise
        string reason
    }

    JOB_FILE ||--|| SOURCE_INFO : "records source"
    JOB_FILE ||--o{ WORD : "caches timings"
    JOB_FILE ||--o{ CAPTION : "stores timeline"
    JOB_FILE ||--|| CHECK_SUMMARY : "validates rules"
    JOB_FILE ||--o| BURN_RECORD : "tracks last burn"
    JOB_FILE ||--o| FRAME_CHECK : "stores verification"
```

---

## Repository Structure

```text
OnCue/
|-- oncue/
|   |-- __init__.py               # Package version (1.0.0)
|   |-- __main__.py               # CLI entry point (oncue subcommands & JSON output)
|   |-- align.py                  # Windowed acoustic emissions, CTC Viterbi, fuzzy script respell
|   |-- burn.py                   # Caption strip PNGs, 0.75-frame scheduler, FFmpeg overlay/encode
|   |-- captions.py               # Caption dataclass, iterative box-fit grouping, timing checks
|   |-- chunk.py                  # Dynamic programming line-break optimizer
|   |-- config.py                 # Paths, validated DEFAULTS, atomic JSON persistence
|   |-- doctor.py                 # Environment, FFmpeg, GPU, SceneScope & font health checks
|   |-- edit.py                   # Text, split, merge, time, delete & rebuild edit operations
|   |-- export.py                 # SRT read/write and multi-tile contact sheet renderer
|   |-- layout.py                 # Guide image detector (red box + orange line) & edge checks
|   |-- media.py                  # FFmpeg/ffprobe wrapper, audio sync, VFR pts_time, HDR tonemap
|   |-- pipeline.py               # Job lifecycle, hashing, collision checks, phased batch Runner
|   |-- render.py                 # HarfBuzz/Pillow text shaping, stroke/shadow RGBA renderer, fonts
|   |-- script.py                 # Script/lyrics parser, repeat expansion, encoding detection
|   |-- server.py                 # Localhost-only FastAPI app, worker queue, range streaming
|   |-- text.py                   # Unicode look-alike normalization, replacements, number rewrites
|   |-- verify.py                 # Frame-by-frame grayscale strip verifier
|   |-- vocals.py                 # Kim Vocal 2 ONNX downloader, MDX-Net STFT separator, RMS dB
|   |-- assets/
|   |   `-- guide_1080x1920.png   # Default safe-box & baseline guide image
|   |-- fonts/
|   |   |-- Figtree-*.ttf         # Bundled Figtree SemiBold, Bold, ExtraBold, Black
|   |   `-- OFL.txt               # SIL Open Font License
|   `-- web/
|       |-- index.html            # Two-pane workspace & inspector layout
|       |-- oncue.js              # Polling SPA, live PNG overlay player, inline editor, modals
|       `-- app.css               # Shared dark-theme design system stylesheet
|-- skill/
|   `-- SKILL.md                  # Claude Code skill definition ({{ONCUE_DIR}} template)
|-- tests/
|   |-- __init__.py
|   `-- test_oncue.py             # Unit & FFmpeg integration tests (runs without speech models)
|-- setup.bat / setup.sh          # Locates SceneScope, installs uharfbuzz, fetches vocal model
|-- start.bat / start.sh          # Launches the web app (http://127.0.0.1:8003, --auto-exit)
|-- oncue.bat / oncue.sh          # CLI wrappers delegating to SceneScope's Python venv
|-- scenescope_path.example.txt   # Template for scenescope_path.txt (gitignored)
|-- .gitignore
`-- README.md
```

---

## CLI & HTTP API Overview

### CLI Commands

Run via `oncue.bat` (Windows) or `./oncue.sh` (macOS/Linux). Add `--json` for a single JSON object on stdout (`{"results": [...]}` or `{"error": "..."}`; progress prints to stderr). Exit codes: `0` = all done, `1` = `needs_fix` or error, `2` = invalid command or option.

| Command | Purpose |
| --- | --- |
| `oncue run PATH ... [flags]` | Caption and burn videos or folders (`--song`, `--speech`, `--script`, `--no-burn`, `--sheet`, `--verify`, `--force`, `--redo-words`, `--rebuild`, `--out`, `--set k=v`) |
| `oncue captions PATH ...` | Alias for `oncue run --no-burn` (writes `.oncue.json` + `.srt`) |
| `oncue burn PATH ...` | Burn captions from existing `.oncue.json` job files or video paths (`--force`, `--verify`, `--sheet`) |
| `oncue check PATH ...` | Re-validate rules, layout, and timing after editing a job file |
| `oncue sheet PATH ...` | Generate a contact sheet (`*_check.jpg`) showing captions over frames |
| `oncue verify PATH ...` | Verify a burned video frame-by-frame against its source and captions |
| `oncue words PATH ...` | Export raw word timings (TSV or `--json`) without building captions |
| `oncue box GUIDE.png [--dry]` | Detect safe box and orange line from a new guide image and save it |
| `oncue settings [--set k=v] [--reset]` | Show, update, or reset persisted settings in `data/settings.json` |
| `oncue fonts` | List bundled and detected system fonts |
| `oncue doctor` | Run diagnostics (Python, FFmpeg, encoders, HDR filters, SceneScope, GPU, fonts, vocal model) |
| `oncue skill [--dest PATH] [--print]` | Install `skill/SKILL.md` (default: `~/.claude/skills/oncue/SKILL.md`) |
| `oncue serve [--port 8003] [--no-browser] [--auto-exit]` | Start the local FastAPI web app |

### Local HTTP API (`127.0.0.1:8003`)

The server rejects non-localhost `Host` headers and cross-site mutating requests (`Origin` / `Sec-Fetch-Site`).

| Method & Endpoint | Purpose |
| --- | --- |
| `GET /` and `GET /static/{name}` | Serve the web UI |
| `GET /api/state` | Poll revision counter, worker status, job summaries (auto-reloads external edits), loaded engines, and recent log |
| `GET /api/settings`, `PUT /api/settings`, `POST /api/settings/reset` | Read, validate/save, or reset settings |
| `POST /api/add`, `POST /api/pick`, `PUT /api/upload` | Add local paths, open native file/folder picker, or upload dropped videos (SHA-1 deduplicated) |
| `POST /api/run`, `POST /api/cancel` | Enqueue jobs (with burn/rebuild/verify options) or cancel running/queued work |
| `GET /api/jobs/{jid}`, `DELETE /api/jobs/{jid}` | Fetch job detail, frame layout, captions, and checks; remove job from list |
| `POST /api/jobs/{jid}/setup`, `POST /api/jobs/{jid}/edit` | Update mode/script or apply `text`, `split`, `merge`, `time`, `delete`, or `rebuild` (checked against `stamp`) |
| `GET /api/jobs/{jid}/cap/{k}`, `/video`, `/output`, `/sheet` | Transparent caption strip PNG, range-streamed source/burned video, and contact sheet |
| `POST /api/preview`, `PUT /api/guide`, `GET /api/guide.png` | Render unsaved style preview (`X-Caption-Check` header) and upload/fetch the safe-box guide |
| `POST /api/open`, `GET /api/doctor` | Reveal a file/folder in the OS file manager; run health check |

---

## Prerequisites & Setup

### Prerequisites

1. [**SceneScope**](https://github.com/abdulbasit8593-ops/SceneScope) installed first (provides the Python 3.10+ `.venv` with FastAPI, Uvicorn, PyTorch, ONNX Runtime, NumPy, Pillow, plus Parakeet and MMS/wav2vec speech models).
2. **FFmpeg & ffprobe** on `PATH` (or inside `ffmpeg/bin/` or SceneScope's `ffmpeg/` folder). On Windows:
   ```powershell
   winget install Gyan.FFmpeg
   ```
   A build with `zscale` and `tonemap` filters is required for HDR-to-SDR tone mapping.
3. **Optional:** An NVIDIA GPU with CUDA (or DirectML on Windows for ONNX Runtime vocal separation) and hardware H.264 encoder (`nvenc`, `qsv`, or `amf`). Everything runs on CPU when no GPU is available.

### Installation

Clone `OnCue` next to `SceneScope` (or anywhere on disk):

```bash
git clone https://github.com/abdulbasit8593-ops/OnCue.git
cd OnCue
```

**Windows:**
```bat
setup.bat
```

**macOS / Linux:**
```bash
chmod +x setup.sh start.sh oncue.sh
./setup.sh
```

Setup locates SceneScope, writes `scenescope_path.txt`, installs `uharfbuzz` into SceneScope's `.venv`, downloads `Kim_Vocal_2.onnx` (~64 MiB) into `models/`, installs the Claude Code skill, and runs `doctor`.

You can also point to SceneScope manually by copying `scenescope_path.example.txt` to `scenescope_path.txt` and replacing `<SCENESCOPE_DIR>` with your local path, or by setting the `ONCUE_SCENESCOPE` environment variable.

### Running

- **Web App:** Run `start.bat` (Windows) or `./start.sh` (macOS/Linux) to open `http://127.0.0.1:8003`. With `--auto-exit`, the server shuts down automatically 3 minutes after the last browser request when idle.
- **CLI Examples:**
  ```bat
  oncue.bat run "clip.mp4" "batch_folder" --json
  oncue.bat run "clip.mp4" --no-burn
  oncue.bat run "song.mp4" --song --script "lyrics.txt"
  oncue.bat check "clip.mp4" --json
  oncue.bat burn "clip.mp4" --verify --json
  oncue.bat sheet "clip.mp4"
  oncue.bat verify "clip.mp4"
  oncue.bat settings --set font_size=64 --set "replace=acma:Acme,back pack:backpack"
  oncue.bat doctor
  ```
- **Tests:** Run from the repository root using SceneScope's Python (no speech models required; FFmpeg integration tests are skipped if `ffmpeg` is absent):
  ```bash
  python -m unittest discover -s tests -t .
  ```

---

## Configuration

Settings are stored as overrides in `data/settings.json` (only values differing from `DEFAULTS` in `oncue/config.py` are written). Pixel sizes are defined for a 1080-wide frame and scale proportionally with `min(width, height) / 1080`.

| Setting | Default | Description |
| --- | --- | --- |
| `max_words` | `4` | Maximum words per single-line caption (`1`–`8`) |
| `banned` | `-,.*'` | Characters never shown (Unicode look-alikes included) |
| `strip` | `` "“”„«»:;()[]{}<>\|/\_~^`= `` | Additional punctuation stripped (keeps `? ! % $ & + @ #`, `3:30`, `24/7`) |
| `case` | `as_is` | `as_is`, `upper`, or `lower` |
| `replace` | `{}` | Idempotent whole-word or phrase replacements, e.g. `{"acma": "Acme"}` |
| `keep_together` | `[]` | Phrases kept in the same caption when they fit |
| `min_gap` | `0.15` | Pauses shorter than this (seconds) are bridged to prevent flicker |
| `pause_split` | `0.3` | Hard caption split threshold across pauses (seconds) |
| `tail` | `0.0` | Extra hold time appended after a caption's last word (seconds) |
| `font` | `Figtree Bold` | Bundled `Figtree` weight, installed system font name, or `.ttf`/`.otf`/`.ttc` path |
| `font_size` | `72` | Font size in px at 1080w (`16`–`300`) |
| `text_color` / `stroke_color` / `shadow_color` | `#FFFFFF` / `#000000` / `#000000` | Hex colors (`#RGB` or `#RRGGBB`) |
| `stroke` | `6` | Outline width in px (`0`–`40`) |
| `shadow` / `shadow_offset` / `shadow_blur` | `0.5` / `[0, 4]` / `6` | Drop shadow opacity (`0`–`1`), offset px, and Gaussian blur radius |
| `min_scale` | `0.8` | Minimum shrink factor for a single word wider than the safe box (`0.4`–`1.0`) |
| `box` / `guide` | Default guide fractions | Normalized `{left, right, top, bottom, line}` safe box and source guide path |
| `side_margin` / `line_gap` | `40` / `14` | Horizontal inset from red box and vertical gap above orange line (px at 1080w) |
| `out_dir` | `captioned` | Subfolder next to each video, or absolute/shared path (uses `_captioned` suffix to prevent overwrites) |
| `encoder` | `auto` | `auto`, `nvenc`, `qsv`, `amf`, or `x264` |
| `quality` | `high` | `high`, `normal`, or `small` |
| `parallel` | `0` | Concurrent FFmpeg burn workers (`0` = auto: `3` for HW encoders, `1`–`2` for CPU) |
| `write_srt` | `true` | Write companion `.srt` file alongside outputs |
| `language` | `en` | `en` (Parakeet v2) or `multi` (Parakeet v3, 25 European languages) |
| `device` | `auto` | `auto`, `cuda`, or `cpu` |
| `aligner` | `mms` | `mms` (default) or `w2v` (faster, English only) |
| `song_vocals` | `true` | Separate vocals with Kim Vocal 2 before aligning song lyrics |

### Lyrics & Script Files

Place a file beside the video (`clip.lyrics.txt`, `clip.script.txt`, or `clip.txt`) for automatic detection, pass `--script`, or paste it in the web UI. When a script is present and mode is `auto`, OnCue treats the video as a song; pass `--speech` to use the script purely for spelling correction on spoken audio.

- Section labels (`[Verse 1]`, `Chorus:`, `(Bridge)`, `## Verse`), bracketed cues (`[music]`), `*stage directions*`, and speaker labels (`VO:`, `JOHN:`) are stripped.
- Words in `(parentheses)` and censored words (`f*ck`) are preserved.
- Repeats such as `(x2)`, `[2x]`, trailing `x2`, and `[Chorus x2]` are expanded automatically.

---

## Performance & Accuracy

- **Speech alignment (via SceneScope):** ~25 ms average word-boundary error, with 89% of boundaries within 50 ms on human-labelled speech.
- **Song alignment (JamendoLyrics benchmark, 10 English songs, 938 captions, separated vocals):**

  | Metric | All 10 Songs | Excluding 2 Hardest* |
  | --- | --- | --- |
  | Caption appears within 0.1 s of first word | 74% | 83% |
  | Caption appears within 0.2 s of first word | 84% | 94% |
  | Median start error | 47 ms | 44 ms |
  | Line-end disappears within 0.3 s of singing | 81% | 87% |

  *\*A fast multi-voice rap track and a heavily processed rock track. Captions whose opening or closing word has low acoustic confidence (`< 0.003`) are flagged `"timing unsure"`.*
- **Throughput (reference RTX 3060 laptop, 1-minute video):** ~2 s timing, instant caption layout, ~6–10 s burning (songs add a few seconds for vocal separation; word timings are cached in `.oncue.json` so re-styling and re-burning skip the speech models).

---

## Notes on Excluded Data & Models

The following runtime artifacts and directories are excluded from version control via `.gitignore` and are created or downloaded locally:

- `data/` — Runtime settings (`settings.json`), UI queue (`queue.json`), cached vocal stems (`cache/*.npy`), temporary FFmpeg burn tracks, probed FFmpeg capabilities (`ffmpeg_caps.json`), system font index (`fonts.json`), drag-and-drop uploads (`uploads/`), and windowless app logs (`app.log`).
- `models/` — Contains `Kim_Vocal_2.onnx` (~63.7 MiB / 66,759,214 bytes), automatically downloaded by `setup.bat` / `setup.sh` (or on first song run) from the [Ultimate Vocal Remover model repository](https://github.com/TRvlvr/model_repo/releases/download/all_public_uvr_models/Kim_Vocal_2.onnx).
- `scenescope_path.txt` — Machine-local path to your [SceneScope](https://github.com/abdulbasit8593-ops/SceneScope) checkout. Generated by setup; see `scenescope_path.example.txt`.
- Speech and alignment model weights (Parakeet TDT 0.6B ONNX, MMS 300M forced aligner) are stored and managed inside [SceneScope](https://github.com/abdulbasit8593-ops/SceneScope)'s `models/` directory (or `HF_HOME`).
- `oncue/fonts/` bundles the four Figtree `.ttf` weights (~40 KB each) licensed under the SIL Open Font License (`oncue/fonts/OFL.txt`).
