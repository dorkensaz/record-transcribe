# Record & Transcribe — VA Tools PH

Free, forever, unlimited. A local, offline call recorder, transcriber, and
subtitled screen recorder for Windows. Everything runs on your own machine —
no cloud, no account, no per-use cost, no usage cap.

## Download

Grab **`Record & Transcribe.exe`** from the [latest release](../../releases/latest)
and double-click it. That's the whole install.

- No Python, no terminal, no setup steps.
- First launch downloads the transcription model once (about 1.5 GB, with a
  progress bar) — after that it works fully offline.
- Windows may show an "unrecognized app" warning since this isn't
  code-signed. Click **More info -> Run anyway**. The source for everything
  it does is right here in this repo.

## The three screens

- **Record** (video): captures your whole screen plus your mic and your
  speakers. On Stop it transcribes everything and produces a video with
  clean subtitles burned in. Your words are prefixed "Me:", the other side
  "Them:". A Markdown transcript is saved alongside it. Subtitles can be
  turned off before recording, and you can pick from four subtitle looks
  (white-on-black outline, black-on-white outline, word-by-word background
  chips, or a full-line background band) — each shown as a live preview in
  the app. The drop zone below it takes any existing video and produces a
  subtitled copy.
- **Transcribe** (audio only): records mic + speakers, no video, and saves a
  tagged Me/Them Markdown transcript. Its drop zone transcribes existing
  audio/video files to Markdown only.
- **History**: transcripts and subtitled videos, newest first; click to open.

Existing files (either drop zone) are one already-mixed track, so there's no
way to know which voice is you — those get no Me/Them labels, and the app
says so.

Your recordings and transcripts save to `Documents\Record & Transcribe\` on
your own PC.

## Design notes / assumptions

- **Transcription**: faster-whisper "medium" on CPU, int8, VAD filter,
  word-level timestamps (used to time subtitles precisely). Expect
  transcription to take roughly as long as the recording itself.
- **Screen capture**: full desktop at 15 fps, H.264.
- **Subtitle look**: uppercase Inter SemiBold, bottom-center, word-by-word
  fade timed to speech. Backgrounds/outlines are drawn as vector shapes laid
  out with Inter's own font metrics; max ~44 characters per cue, cues split
  on sentence ends and pauses.
- **Design system (VA Tools PH, dark only)**: base `#141414`, surface
  `#1C1C1C`, text `#EDEDED`, muted `#A8A8A8`; maroon `#780000` for
  destructive fills, red `#C1121F` for primary-action fills, steel blue
  `#669BBC` for accents, navy `#003049` for structural chrome. Fonts: Space
  Grotesk (headings), IBM Plex Sans (body), IBM Plex Mono (timers).

## Building from source

You only need this if you want to modify the app. End users should just
download the `.exe` above.

```
py -3.11 -m venv .venv
.venv\Scripts\pip install -r requirements.txt   # flask, faster-whisper, pyaudiowpatch, fonttools
.venv\Scripts\python.exe app.py
```

Requires [ffmpeg](https://ffmpeg.org/) reachable on PATH (or drop
`ffmpeg.exe` into `build_ffmpeg\` before running/building) and a
`fonts\` folder with the Inter TTF weights used for subtitles.

**Self-check:**
```
.venv\Scripts\python.exe test_pipeline.py
```

**Building the installer:**
```
.venv\Scripts\pyinstaller.exe --noconfirm "Record & Transcribe.spec"
```
Produces `dist\Record & Transcribe.exe` — a single-file, no-install build
with ffmpeg, fonts, and the UI bundled in. The Whisper model itself is not
bundled (too large); it downloads on first run instead.

## About VA Tools PH

Part of a family of free, unlimited tools for Filipino VAs. See the app's
"More tools" page for the rest, and the story behind why they're free.
