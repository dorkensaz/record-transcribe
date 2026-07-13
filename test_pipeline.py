"""Self-check: two synthetic tracks -> merged Me/Them markdown + ASS subtitles.
Run: python test_pipeline.py"""
import datetime
from pathlib import Path

from app import MODEL, TMP, get_model, transcribe_cues, write_ass, write_markdown

model = get_model(MODEL)
cues = transcribe_cues(model, TMP / "test_me.wav", "Me")
cues += transcribe_cues(model, TMP / "test_them.wav", "Them")
assert any(t == "Me" for _s, _e, t, _x, _w in cues), "no Me cues transcribed"
assert any(t == "Them" for _s, _e, t, _x, _w in cues), "no Them cues transcribed"
assert all(e > s for s, e, _t, _x, _w in cues), "cue end must be after start"
assert all(w for _s, _e, _t, _x, w in cues), "cues must carry word timings"

path, _title = write_markdown(cues, datetime.datetime.now(), 12)
text = path.read_text(encoding="utf-8")
assert "**Me:**" in text and "**Them:**" in text
assert path.name.startswith(datetime.date.today().isoformat() + " - ")

ass = TMP / "test_subs.ass"
write_ass(cues, ass)
ass_text = ass.read_text(encoding="utf-8-sig")
assert "Dialogue:" in ass_text and "ME:" in ass_text and "THEM:" in ass_text
assert "\\t(" in ass_text, "word fade-in transforms missing"
print("PIPELINE OK ->", path.name)
print(text)
