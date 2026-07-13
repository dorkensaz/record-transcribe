"""Record & Transcribe (VA Tools PH) -- local call recorder + offline transcriber + subtitled screen recorder.
Binds to 127.0.0.1 only."""
import datetime
import os
import re
import shutil
import socket
import subprocess
import sys
import threading
import time
import urllib.request
import wave
import webbrowser
from glob import glob
from pathlib import Path

import pyaudiowpatch as pyaudio
from flask import Flask, jsonify, request, send_from_directory

FROZEN = bool(getattr(sys, "frozen", False))
if FROZEN and sys.stdout is None:  # windowed exe has no console
    sys.stdout = sys.stderr = open(os.devnull, "w")

# BASE = read-only bundle assets; user files go under Documents / LocalAppData
BASE = Path(getattr(sys, "_MEIPASS", Path(__file__).resolve().parent))
if FROZEN:
    _DOCS = Path(os.path.expandvars(r"%USERPROFILE%")) / "Documents" / "Record & Transcribe"
    _APPDATA = Path(os.path.expandvars(r"%LOCALAPPDATA%")) / "RecordTranscribe"
    TRANSCRIPTS, RECORDINGS = _DOCS / "transcripts", _DOCS / "recordings"
    TMP, MODELS_DIR = _APPDATA / "tmp", _APPDATA / "models"
else:
    TRANSCRIPTS, RECORDINGS, TMP = BASE / "transcripts", BASE / "recordings", BASE / ".tmp"
    MODELS_DIR = None
for d in (TRANSCRIPTS, RECORDINGS, TMP):
    d.mkdir(parents=True, exist_ok=True)
# the subtitle renderer resolves fonts relative to TMP (its working dir)
if not (TMP / "fonts").exists() or FROZEN:
    shutil.copytree(BASE / "fonts", TMP / "fonts", dirs_exist_ok=True)

PORT = 8737
MODEL = "medium"  # most accurate tier that runs on a typical laptop CPU
VIDEO_FPS = 15


def find_ffmpeg():
    if FROZEN:
        bundled = BASE / "ffmpeg" / "ffmpeg.exe"
        if bundled.exists():
            return str(bundled)
    exe = shutil.which("ffmpeg")
    if exe:
        return exe
    hits = glob(os.path.expandvars(
        r"%LOCALAPPDATA%\Microsoft\WinGet\Packages\Gyan.FFmpeg*\**\bin\ffmpeg.exe"
    ), recursive=True)
    if hits:
        return hits[0]
    raise RuntimeError("ffmpeg not found -- reinstall with: winget install Gyan.FFmpeg")


FFMPEG = find_ffmpeg()

app = Flask(__name__, static_folder=str(BASE / "static"), static_url_path="")

# ponytail: one global state dict + lock; fine for a single-user local app
state = {
    "status": "ready",  # setup | ready | recording | transcribing | rendering | error
    "mode": None,       # video | audio while recording
    "detail": "",
    "started_at": None,
    "last_file": None,
    "setup_total": 0,   # first-run model download progress, bytes
    "setup_done": 0,
}
state_lock = threading.Lock()
_model_cache = {}
_model_lock = threading.Lock()


def set_state(**kw):
    with state_lock:
        state.update(kw)


HF_BASE = f"https://huggingface.co/Systran/faster-whisper-{MODEL}/resolve/main/"
MODEL_FILES = ("model.bin", "config.json", "tokenizer.json", "vocabulary.txt")


def ensure_model():
    """Dev runs use the normal HF cache. Frozen builds download the model
    once to LocalAppData, reporting byte progress through state for the
    first-run setup screen. Returns what WhisperModel should load."""
    if not FROZEN:
        return MODEL
    dest = MODELS_DIR / MODEL
    marker = dest / ".complete"
    if marker.exists():
        return str(dest)
    dest.mkdir(parents=True, exist_ok=True)
    sizes, total = [], 0
    for f in MODEL_FILES:
        req = urllib.request.Request(HF_BASE + f, method="HEAD")
        with urllib.request.urlopen(req) as r:
            size = int(r.headers.get("Content-Length") or 0)
        sizes.append((f, size))
        total += size
    set_state(status="setup", setup_total=total, setup_done=0)
    done = 0
    for f, _size in sizes:
        part = dest / (f + ".part")
        with urllib.request.urlopen(HF_BASE + f) as r, open(part, "wb") as out:
            while True:
                chunk = r.read(512 * 1024)
                if not chunk:
                    break
                out.write(chunk)
                done += len(chunk)
                set_state(setup_done=done)
        part.replace(dest / f)
    marker.write_text("ok")
    set_state(status="ready", detail="")
    return str(dest)


def get_model(size):
    with _model_lock:  # warm-up thread and first transcription may race
        if size not in _model_cache:
            try:
                ref = ensure_model()
            except Exception as e:
                set_state(status="error",
                          detail="I couldn't download my speech-to-text brain -- "
                                 f"check your internet and reopen me. ({e})")
                raise
            from faster_whisper import WhisperModel
            _model_cache[size] = WhisperModel(ref, device="cpu", compute_type="int8")
        return _model_cache[size]


# ---------------------------------------------------------------- recording

class TrackRecorder:
    """Records one PyAudio input stream to a wav file via callback."""

    def __init__(self, pa, device, wav_path):
        self.rate = int(device["defaultSampleRate"])
        self.channels = max(1, device["maxInputChannels"])
        self.frames = []
        self.written_frames = 0
        self.t0 = time.monotonic()
        self.stream = pa.open(
            format=pyaudio.paInt16,
            channels=self.channels,
            rate=self.rate,
            input=True,
            input_device_index=device["index"],
            frames_per_buffer=1024,
            stream_callback=self._cb,
        )
        self.wav_path = wav_path

    def _cb(self, in_data, frame_count, time_info, status):
        # WASAPI loopback delivers no frames while nothing is playing, which
        # silently drops the gaps and skews timestamps vs. the mic track.
        # Fill any gap with silence so wav time == wall-clock time.
        wall = time.monotonic() - self.t0
        expected_end = (self.written_frames + frame_count) / self.rate
        gap = wall - expected_end
        if gap > 0.5:
            pad = int(gap * self.rate)
            self.frames.append(b"\x00" * (pad * self.channels * 2))
            self.written_frames += pad
        self.frames.append(in_data)
        self.written_frames += frame_count
        return (None, pyaudio.paContinue)

    def stop(self):
        self.stream.stop_stream()
        self.stream.close()
        with wave.open(str(self.wav_path), "wb") as w:
            w.setnchannels(self.channels)
            w.setsampwidth(2)
            w.setframerate(self.rate)
            w.writeframes(b"".join(self.frames))
        return self.wav_path


class Session:
    """Mic + loopback audio; optionally an ffmpeg screen capture alongside."""

    def __init__(self):
        self.pa = None
        self.mic = None
        self.loop = None
        self.started = None
        self.ffmpeg = None
        self.video_tmp = TMP / "screen.mkv"

    def start(self, video=False):
        if video:
            # ponytail: ffmpeg and the wav recorders start ~0.2s apart; at
            # 15 fps that skew is under a few frames -- fine for captions.
            self.ffmpeg = subprocess.Popen(
                [FFMPEG, "-y", "-loglevel", "error",
                 "-f", "gdigrab", "-framerate", str(VIDEO_FPS), "-i", "desktop",
                 "-c:v", "libx264", "-preset", "ultrafast", "-crf", "28",
                 "-pix_fmt", "yuv420p", str(self.video_tmp)],
                stdin=subprocess.PIPE, stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
            )
        self.pa = pyaudio.PyAudio()
        mic_dev = self.pa.get_default_input_device_info()
        loop_dev = self.pa.get_default_wasapi_loopback()
        self.mic = TrackRecorder(self.pa, mic_dev, TMP / "mic.wav")
        self.loop = TrackRecorder(self.pa, loop_dev, TMP / "loopback.wav")
        self.started = datetime.datetime.now()

    def stop(self):
        mic_wav = self.mic.stop()
        loop_wav = self.loop.stop()
        self.pa.terminate()
        video = None
        if self.ffmpeg:
            self.ffmpeg.stdin.write(b"q")  # graceful stop so the file finalizes
            self.ffmpeg.stdin.flush()
            self.ffmpeg.wait(timeout=30)
            self.ffmpeg = None
            video = self.video_tmp
        return video, mic_wav, loop_wav, self.started


session = Session()


# ------------------------------------------------------------- transcription

MAX_CUE_CHARS = 44


def transcribe_cues(model, path, tag):
    """Word-timestamped transcription grouped into subtitle-sized cues.
    Returns list of (start, end, tag, text, words) where words is
    [(word_start, word_text), ...] for the in-cue reveal animation."""
    segments, _info = model.transcribe(str(path), vad_filter=True, word_timestamps=True)
    words = [w for seg in segments for w in (seg.words or [])]
    cues, cur = [], []

    def flush():
        if cur:
            text = "".join(w.word for w in cur).strip()
            if text:
                cues.append((cur[0].start, cur[-1].end, tag, text,
                             [(w.start, w.word.strip()) for w in cur]))
            cur.clear()

    for w in words:
        if cur:
            too_long = len("".join(x.word for x in cur) + w.word) > MAX_CUE_CHARS
            gap = w.start - cur[-1].end > 1.0
            sentence_end = cur[-1].word.strip().endswith((".", "?", "!"))
            if too_long or gap or sentence_end:
                flush()
        cur.append(w)
    flush()
    return cues


def make_title(cues):
    for _s, _e, _tag, text, _w in cues:
        words = re.split(r"\s+", re.split(r"[.!?]", text)[0].strip())
        words = [w for w in words if w]
        if len(words) >= 3:
            title = " ".join(words[:8])
            title = re.sub(r'[<>:"/\\|?*]', "", title).strip()
            if title:
                return title
    return "Meeting"


def unique_path(folder, date_str, title, ext):
    p = folder / f"{date_str} - {title}{ext}"
    n = 2
    while p.exists():
        p = folder / f"{date_str} - {title} ({n}){ext}"
        n += 1
    return p


def fmt_ts(seconds):
    m, s = divmod(int(seconds), 60)
    return f"[{m:02d}:{s:02d}]"


def write_markdown(cues, started, duration_s, note=""):
    cues = sorted(cues, key=lambda x: x[0])
    title = make_title(cues)
    date_str = started.strftime("%Y-%m-%d")
    path = unique_path(TRANSCRIPTS, date_str, title, ".md")
    mins, secs = divmod(int(duration_s), 60)
    body = [
        f"# {date_str} - {title}",
        "",
        f"Started {started.strftime('%H:%M')} | Duration {mins}m {secs}s | Model: {MODEL}",
        "",
    ]
    if note:
        body += [f"*{note}*", ""]
    if cues:
        # cues are subtitle-sized fragments; rejoin consecutive same-speaker
        # ones into readable transcript lines
        merged = []
        for start, end, tag, text, _w in cues:
            if merged and merged[-1]["tag"] == tag and start - merged[-1]["end"] < 1.0:
                merged[-1]["text"] += " " + text
                merged[-1]["end"] = end
            else:
                merged.append({"start": start, "end": end, "tag": tag, "text": text})
        for m in merged:
            prefix = f"**{m['tag']}:** " if m["tag"] else ""
            body.append(f"{fmt_ts(m['start'])} {prefix}{m['text']}")
            body.append("")
    else:
        body.append("I listened, but could not make out any words in this one.")
    path.write_text("\n".join(body), encoding="utf-8")
    return path, title


# ---------------------------------------------------------------- subtitles

# Caption look: uppercase Inter SemiBold, word-by-word fade timed to speech.
# Four user-selectable styles. Backgrounds are drawn manually as vector
# rounded rectangles on a lower layer (libass's built-in boxes draw
# per-glyph fragments with ugly seams), laid out with Inter's own font
# metrics so background and text positions always agree.
ASS_HEADER = """[Script Info]
ScriptType: v4.00+
PlayResX: 1920
PlayResY: 1080
WrapStyle: 0

[V4+ Styles]
Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, BackColour, Bold, Italic, Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, Shadow, Alignment, MarginL, MarginR, MarginV, Encoding
Style: Default,Inter SemiBold,46,{primary},&H00000000,{outline_col},&H00000000,0,0,0,0,100,100,0,0,1,{outline_w},0,5,0,0,0,1

[Events]
Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text
"""

# text colour / outline colour / outline width / background mode
SUB_STYLES = {
    "white-outline": {"primary": "&H00FFFFFF", "outline_col": "&H00141414",
                      "outline_w": 2.5, "bg": None},
    "black-outline": {"primary": "&H00000000", "outline_col": "&H00EDEDED",
                      "outline_w": 2.5, "bg": None},
    "chips":         {"primary": "&H00000000", "outline_col": "&H00000000",
                      "outline_w": 0, "bg": "word"},
    "band":          {"primary": "&H00000000", "outline_col": "&H00000000",
                      "outline_w": 0, "bg": "line"},
}
DEFAULT_STYLE = "chips"

FONT_SIZE = 46
WORD_FADE_MS = 160   # chip+word fade-in length
BOX_ALPHA = "40"     # chip transparency: 00 opaque .. FF invisible (~75% opaque)
CHIP_FILL = "&HEDF2F4&"  # #F4F2ED in BGR
CHIP_PAD_X = 16
CHIP_H = 62
CHIP_R = 10          # corner radius
CHIP_GAP = 14
TEXT_DY = 2          # optical nudge: caps sit high in the em box
BASE_Y = 1080 - 56 - CHIP_H // 2  # chip center line

_metrics_cache = None


def _advance():
    """char -> horizontal advance in font units, from the bundled Inter."""
    global _metrics_cache
    if _metrics_cache is None:
        from fontTools.ttLib import TTFont
        f = TTFont(str(BASE / "fonts" / "Inter-SemiBold.ttf"))
        cmap, hmtx = f.getBestCmap(), f["hmtx"]
        upem = f["head"].unitsPerEm
        _metrics_cache = ({c: hmtx[g][0] for c, g in cmap.items()}, upem)
    return _metrics_cache


def _word_px(word):
    adv, upem = _advance()
    units = sum(adv.get(ord(c), int(upem * 0.6)) for c in word)
    return units * FONT_SIZE / upem


def _rrect(w, h, r):
    """ASS vector drawing for a w x h rounded rectangle, origin top-left."""
    k = round(r * 0.552)
    w, h, r = round(w), round(h), round(r)
    return (f"m {r} 0 l {w-r} 0 b {w-r+k} 0 {w} {r-k} {w} {r} l {w} {h-r} "
            f"b {w} {h-r+k} {w-r+k} {h} {w-r} {h} l {r} {h} "
            f"b {r-k} {h} 0 {h-r+k} 0 {h-r} l 0 {r} b 0 {r-k} {r-k} 0 {r} 0")


def ass_time(t):
    t = max(0.0, t)
    h, rem = divmod(t, 3600)
    m, s = divmod(rem, 60)
    return f"{int(h)}:{int(m):02d}:{s:05.2f}"


def _esc(s):
    return s.replace("{", "(").replace("}", ")").replace("\n", " ").upper()


def write_ass(cues, path, style=DEFAULT_STYLE):
    cfg = SUB_STYLES.get(style, SUB_STYLES[DEFAULT_STYLE])
    pad_x = CHIP_PAD_X if cfg["bg"] == "word" else 0
    header = ASS_HEADER.format(primary=cfg["primary"],
                               outline_col=cfg["outline_col"],
                               outline_w=cfg["outline_w"])
    cues = sorted(cues, key=lambda x: x[0])
    out = [header]
    for i, (start, end, tag, _text, words) in enumerate(cues):
        end += 0.25  # linger briefly so short cues stay readable
        if i + 1 < len(cues):
            end = min(end, cues[i + 1][0])
        end = max(end, start + 0.3)
        t0s, t1s = ass_time(start), ass_time(end)

        # layout: [optional speaker tag] + one slot per word, centered
        items = []  # (fade_ms_or_None, TEXT, slot_w)
        if tag:
            txt = _esc(tag + ":")
            items.append((None, txt, _word_px(txt) + 2 * pad_x))
        for w_start, w_text in words:
            txt = _esc(w_text)
            items.append((max(0, int((w_start - start) * 1000)), txt,
                          _word_px(txt) + 2 * pad_x))
        total = sum(w for _f, _t, w in items) + CHIP_GAP * (len(items) - 1)
        x = (1920 - total) / 2

        if cfg["bg"] == "line":  # one continuous band behind the whole line
            band_w = total + 2 * CHIP_PAD_X
            bx = round(1920 / 2)
            out.append(
                f"Dialogue: 0,{t0s},{t1s},Default,,0,0,0,,"
                f"{{\\an5\\pos({bx},{BASE_Y})\\1c{CHIP_FILL}\\1a&H{BOX_ALPHA}&"
                f"\\3a&HFF&\\p1}}{_rrect(band_w, CHIP_H, CHIP_R)}{{\\p0}}"
            )

        for fade_at, txt, slot_w in items:
            cx = round(x + slot_w / 2)
            if cfg["bg"] is None:
                # outline styles: fade every component (glyph + outline)
                text_fx = ("\\alpha&H00&" if fade_at is None else
                           f"\\alpha&HFF&\\t({fade_at},{fade_at + WORD_FADE_MS},\\alpha&H00&)")
            else:
                text_fx = ("\\1a&H00&" if fade_at is None else
                           f"\\1a&HFF&\\t({fade_at},{fade_at + WORD_FADE_MS},\\1a&H00&)")
            if cfg["bg"] == "word":
                chip_fx = (f"\\1a&H{BOX_ALPHA}&" if fade_at is None else
                           f"\\1a&HFF&\\t({fade_at},{fade_at + WORD_FADE_MS},\\1a&H{BOX_ALPHA}&)")
                out.append(
                    f"Dialogue: 0,{t0s},{t1s},Default,,0,0,0,,"
                    f"{{\\an5\\pos({cx},{BASE_Y})\\1c{CHIP_FILL}{chip_fx}\\3a&HFF&\\p1}}"
                    f"{_rrect(slot_w, CHIP_H, CHIP_R)}{{\\p0}}"
                )
            out.append(
                f"Dialogue: 1,{t0s},{t1s},Default,,0,0,0,,"
                f"{{\\an5\\pos({cx},{BASE_Y + TEXT_DY}){text_fx}}}{txt}"
            )
            x += slot_w + CHIP_GAP
    path.write_text("\n".join(out), encoding="utf-8-sig")


# ------------------------------------------------------------------ workers

def _wav_duration(*wavs):
    duration = 0
    for wav in wavs:
        with wave.open(str(wav)) as w:
            duration = max(duration, w.getnframes() / w.getframerate())
    return duration


def _transcribe_both(mic_wav, loop_wav):
    model = get_model(MODEL)
    set_state(detail="Writing down your side of the call...")
    cues = transcribe_cues(model, mic_wav, "Me")
    set_state(detail="Writing down everyone else...")
    cues += transcribe_cues(model, loop_wav, "Them")
    return cues


def process_audio_recording(mic_wav, loop_wav, started):
    try:
        set_state(status="transcribing", detail="Warming up my ears -- one moment...")
        cues = _transcribe_both(mic_wav, loop_wav)
        path, _title = write_markdown(cues, started, _wav_duration(mic_wav, loop_wav))
        set_state(status="ready", detail="", last_file=path.name)
    except Exception as e:  # surface, don't lose the recording
        set_state(status="error", detail=str(e))


def process_video_recording(video_tmp, mic_wav, loop_wav, started, subs_on, style):
    try:
        set_state(status="transcribing", detail="Warming up my ears -- one moment...")
        cues = _transcribe_both(mic_wav, loop_wav)
        _md, title = write_markdown(cues, started, _wav_duration(mic_wav, loop_wav))
        out = unique_path(RECORDINGS, started.strftime("%Y-%m-%d"), title, ".mkv")
        if subs_on:
            set_state(status="rendering", detail="Baking your subtitles into the video...")
            write_ass(cues, TMP / "subs.ass", style)
            cmd = [FFMPEG, "-y", "-loglevel", "error",
                   "-i", str(video_tmp), "-i", str(mic_wav), "-i", str(loop_wav),
                   "-filter_complex",
                   "[0:v]ass=subs.ass:fontsdir=fonts[v];"
                   "[1:a][2:a]amix=inputs=2:duration=longest[a]",
                   "-map", "[v]", "-map", "[a]",
                   "-c:v", "libx264", "-preset", "veryfast", "-crf", "23",
                   "-c:a", "aac", str(out)]
        else:  # no burn-in: keep the captured video as-is, just add the audio
            set_state(status="rendering", detail="Putting your video together...")
            cmd = [FFMPEG, "-y", "-loglevel", "error",
                   "-i", str(video_tmp), "-i", str(mic_wav), "-i", str(loop_wav),
                   "-filter_complex", "[1:a][2:a]amix=inputs=2:duration=longest[a]",
                   "-map", "0:v", "-map", "[a]",
                   "-c:v", "copy", "-c:a", "aac", str(out)]
        subprocess.run(cmd, cwd=str(TMP), check=True, capture_output=True)
        set_state(status="ready", detail="", last_file=out.name)
    except subprocess.CalledProcessError as e:
        set_state(status="error", detail=e.stderr.decode(errors="replace")[-300:])
    except Exception as e:
        set_state(status="error", detail=str(e))


def process_subtitle_file(video_path, keep_name, style=DEFAULT_STYLE):
    """Existing video -> same video with burned-in subtitles. One mixed audio
    track, so no Me/Them tags."""
    try:
        set_state(status="transcribing", detail=f"Listening through {keep_name} now...")
        model = get_model(MODEL)
        cues = transcribe_cues(model, video_path, "")
        set_state(status="rendering", detail="Baking your subtitles into the video...")
        write_ass(cues, TMP / "subs.ass", style)
        stem = re.sub(r'[<>:"/\\|?*]', "", Path(keep_name).stem)
        out = RECORDINGS / f"{stem} - subtitled.mkv"
        n = 2
        while out.exists():
            out = RECORDINGS / f"{stem} - subtitled ({n}).mkv"
            n += 1
        cmd = [FFMPEG, "-y", "-loglevel", "error", "-i", str(video_path),
               "-filter_complex", "[0:v]ass=subs.ass:fontsdir=fonts[v]", "-map", "[v]",
               "-map", "0:a?", "-c:a", "copy",
               "-c:v", "libx264", "-preset", "veryfast", "-crf", "23", str(out)]
        subprocess.run(cmd, cwd=str(TMP), check=True, capture_output=True)
        write_markdown(cues, datetime.datetime.now(), cues[-1][1] if cues else 0,
                       note=f"Subtitled video: {out.name} (one mixed audio track, "
                            "so lines are not split into Me/Them).")
        set_state(status="ready", detail="", last_file=out.name)
    except subprocess.CalledProcessError as e:
        set_state(status="error", detail=e.stderr.decode(errors="replace")[-300:])
    except Exception as e:
        set_state(status="error", detail=str(e))
    finally:
        if video_path.parent == TMP:
            video_path.unlink(missing_ok=True)


def process_upload(file_path):
    try:
        set_state(status="transcribing", detail=f"Listening through {file_path.name} now...")
        model = get_model(MODEL)
        cues = transcribe_cues(model, file_path, "")
        path, _title = write_markdown(
            cues, datetime.datetime.now(), cues[-1][1] if cues else 0,
            note="Imported file: one mixed audio track, so lines are not split "
                 "into Me/Them. Live recordings made in Record & Transcribe are tagged.",
        )
        set_state(status="ready", detail="", last_file=path.name)
    except Exception as e:
        set_state(status="error", detail=str(e))
    finally:
        file_path.unlink(missing_ok=True)


# ------------------------------------------------------------------- routes

@app.get("/")
def index():
    return send_from_directory(app.static_folder, "index.html")


@app.get("/api/status")
def api_status():
    with state_lock:
        s = dict(state)
    if s["started_at"]:
        s["elapsed"] = int(time.time() - s["started_at"])
    return jsonify(s)


def _busy():
    # ponytail: one job at a time; .tmp scratch files are shared
    with state_lock:
        if state["status"] in ("setup", "recording", "transcribing", "rendering"):
            return jsonify(error="I'm still working on the last job -- give me a moment and try again"), 409
    return None


def _start(video):
    if err := _busy():
        return err
    try:
        session.start(video=video)
    except Exception as e:
        set_state(status="error", detail=f"I could not reach your mic or speakers -- {e}")
        return jsonify(error=str(e)), 500
    set_state(status="recording", mode="video" if video else "audio",
              detail="", started_at=time.time())
    return jsonify(ok=True)


@app.post("/api/record/start")
def api_record_start():
    opts = request.get_json(silent=True) or {}
    style = opts.get("style", DEFAULT_STYLE)
    set_state(sub_on=bool(opts.get("subtitles", True)),
              sub_style=style if style in SUB_STYLES else DEFAULT_STYLE)
    return _start(video=True)


@app.post("/api/start")
def api_start():
    return _start(video=False)


@app.post("/api/stop")
def api_stop():
    with state_lock:
        if state["status"] != "recording":
            return jsonify(error="Nothing is recording right now"), 409
        mode = state["mode"]
    video, mic_wav, loop_wav, started = session.stop()
    with state_lock:
        subs_on = state.get("sub_on", True)
        style = state.get("sub_style", DEFAULT_STYLE)
    set_state(started_at=None, mode=None)
    if mode == "video":
        target, args = process_video_recording, (video, mic_wav, loop_wav,
                                                 started, subs_on, style)
    else:
        target, args = process_audio_recording, (mic_wav, loop_wav, started)
    threading.Thread(target=target, args=args, daemon=True).start()
    return jsonify(ok=True)


def _save_upload():
    f = request.files.get("file")
    if not f or not f.filename:
        return None, (jsonify(error="I did not get a file -- mind dropping it again?"), 400)
    safe = re.sub(r'[<>:"/\\|?*]', "_", os.path.basename(f.filename))
    dest = TMP / f"upload_{safe}"
    f.save(dest)
    return (dest, safe), None


@app.post("/api/upload")
def api_upload():
    if err := _busy():
        return err
    saved, err = _save_upload()
    if err:
        return err
    threading.Thread(target=process_upload, args=(saved[0],), daemon=True).start()
    return jsonify(ok=True)


@app.post("/api/subtitle")
def api_subtitle():
    if err := _busy():
        return err
    saved, err = _save_upload()
    if err:
        return err
    style = request.form.get("style", DEFAULT_STYLE)
    if style not in SUB_STYLES:
        style = DEFAULT_STYLE
    threading.Thread(target=process_subtitle_file,
                     args=(*saved, style), daemon=True).start()
    return jsonify(ok=True)


@app.get("/api/history")
def api_history():
    items = []
    for p in TRANSCRIPTS.glob("*.md"):
        meta = ""
        try:
            for line in p.read_text(encoding="utf-8").splitlines():
                if line.startswith("Started"):
                    meta = line
                    break
        except OSError:
            pass
        title = re.sub(r"^\d{4}-\d{2}-\d{2} - ", "", p.stem)
        items.append({"file": p.name, "title": title, "meta": meta,
                      "kind": "transcript", "mtime": p.stat().st_mtime})
    for p in RECORDINGS.glob("*.mkv"):
        title = re.sub(r"^\d{4}-\d{2}-\d{2} - ", "", p.stem)
        items.append({"file": p.name, "title": title,
                      "meta": f"Video | {p.stat().st_size // 1_000_000} MB",
                      "kind": "video", "mtime": p.stat().st_mtime})
    items.sort(key=lambda x: x["mtime"], reverse=True)
    return jsonify(items)


@app.post("/api/open")
def api_open():
    name = os.path.basename(request.json.get("file", ""))
    for folder in (TRANSCRIPTS, RECORDINGS):
        path = folder / name
        if path.is_file():
            os.startfile(path)  # default .md editor / video player
            return jsonify(ok=True)
    return jsonify(error="I could not find that file -- it may have been moved or deleted"), 404


def _close_splash():
    try:  # present only in the PyInstaller build
        import pyi_splash
        pyi_splash.close()
    except Exception:
        pass


def main():
    # already running? just open the browser
    with socket.socket() as s:
        if s.connect_ex(("127.0.0.1", PORT)) == 0:
            _close_splash()
            webbrowser.open(f"http://127.0.0.1:{PORT}")
            return
    # warm the model in the background (downloads once if missing, then loads)
    threading.Thread(target=get_model, args=(MODEL,), daemon=True).start()
    threading.Timer(1.0, lambda: webbrowser.open(f"http://127.0.0.1:{PORT}")).start()
    _close_splash()
    app.run(host="127.0.0.1", port=PORT, debug=False)


if __name__ == "__main__":
    main()
