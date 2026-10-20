"""Generate 15 SYNTHETIC test voice notes + ground truth into eval/notes and eval/truth.

These are text-to-speech clips (Microsoft neural voices via edge-tts; needs internet once, only to make the
fixtures; Yaadi itself stays offline). They are a smoke test, NOT a substitute for real recordings: TTS speech is
cleaner and more regular than people. Hinglish is Roman-script text read by an Indian-English voice.

    python tools/make_samples.py            # writes eval/notes/*.ogg and eval/truth/*.json
"""
from __future__ import annotations

import asyncio
import json
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from yaadi.audio import ffmpeg_exe  # noqa: E402

REF = "2026-10-20T09:00:00+05:30"  # a Tuesday
D = lambda day: f"2026-10-{day}T00:00:00+05:30"          # date only
T = lambda day, hhmm: f"2026-10-{day}T{hhmm}:00+05:30"   # date + time


def task(title, due=None, prec="none", people=()):
    return {"title": title, "due": due, "due_precision": prec, "people": list(people)}


VOICES = {"hinglish": "en-IN-NeerjaNeural", "english": "en-IN-PrabhatNeural",
          "hindi": "hi-IN-SwaraNeural", "marathi": "mr-IN-AarohiNeural"}
ALT = {"hinglish": "en-IN-PrabhatNeural", "english": "en-IN-NeerjaNeural",
       "hindi": "hi-IN-MadhurNeural", "marathi": "mr-IN-ManoharNeural"}

NOTES = [
    ("hinglish_01", "hinglish", "kal subah 8 baje Neha ko notes bhej dena, aur parso tak chemistry record submit karna hai",
     [task("Send notes to Neha", T(21, "08:00"), "datetime", ["Neha"]), task("Submit chemistry record", D(22), "date")]),
    ("hinglish_02", "hinglish", "aaj shaam 6 baje gym jana hai, aur Friday tak electricity bill bhar dena",
     [task("Go to the gym", T(20, "18:00"), "datetime"), task("Pay electricity bill", D(23), "date")]),
    ("hinglish_03", "hinglish", "Riya ke birthday ke liye gift kharidna hai, abhi koi date nahi hai. Aur kal dopahar 2 baje Karan ke saath standup meeting hai",
     [task("Buy birthday gift for Riya", people=["Riya"]), task("Standup meeting with Karan", T(21, "14:00"), "datetime", ["Karan"])]),
    ("hinglish_04", "hinglish", "parso subah 9 baje dentist ka appointment hai, aur Saturday ko mummy ko phone karna hai",
     [task("Dentist appointment", T(22, "09:00"), "datetime"), task("Call mom", D(24), "date")]),
    ("hinglish_05", "hinglish", "next Monday tak DBMS assignment submit karna hai, aur kal raat 8 baje Aman ko resume bhejna hai",
     [task("Submit DBMS assignment", D(26), "date"), task("Send resume to Aman", T(21, "20:00"), "datetime", ["Aman"])]),
    ("marathi_01", "marathi", "उद्या सकाळी दहा वाजता बाबांना फोन कर आणि गुरुवारपर्यंत फी भर",
     [task("Call Dad", T(21, "10:00"), "datetime"), task("Pay fees", D(22), "date")]),
    ("marathi_02", "marathi", "परवा संध्याकाळी सहा वाजता मित्रांसोबत क्रिकेट खेळायचे आहे",
     [task("Play cricket with friends", T(22, "18:00"), "datetime")]),
    ("marathi_03", "marathi", "रविवारी सकाळी नऊ वाजता आजीला भेटायला जायचे आहे आणि उद्या प्रोजेक्टचा रिपोर्ट रोहनला पाठवायचा आहे",
     [task("Visit grandmother", T(25, "09:00"), "datetime"), task("Send project report to Rohan", D(21), "date", ["Rohan"])]),
    ("marathi_04", "marathi", "आज रात्री आठ वाजता औषध घ्यायला विसरू नको, आणि पुस्तक लायब्ररीत परत करायचे आहे",
     [task("Take medicine", T(20, "20:00"), "datetime"), task("Return book to the library")]),
    ("hindi_01", "hindi", "कल सुबह सात बजे जिम जाना है और शुक्रवार तक प्रोजेक्ट रिपोर्ट जमा करनी है",
     [task("Go to the gym", T(21, "07:00"), "datetime"), task("Submit project report", D(23), "date")]),
    ("hindi_02", "hindi", "परसों दोपहर तीन बजे अमन के साथ मीटिंग है, और रविवार को दादी को फोन करना है",
     [task("Meeting with Aman", T(22, "15:00"), "datetime", ["Aman"]), task("Call grandmother", D(25), "date")]),
    ("hindi_03", "hindi", "आज शाम पाँच बजे सब्ज़ी लेनी है और सोमवार तक किराया देना है",
     [task("Buy vegetables", T(20, "17:00"), "datetime"), task("Pay rent", D(26), "date")]),
    ("english_01", "english", "Remind me to renew the library card sometime, and on Monday at 3 pm there is the viva with Professor Rao.",
     [task("Renew library card"), task("Viva with Professor Rao", T(26, "15:00"), "datetime", ["Professor Rao"])]),
    ("english_02", "english", "Tomorrow at 4 pm book the train tickets, and submit the physics lab report by Thursday.",
     [task("Book train tickets", T(21, "16:00"), "datetime"), task("Submit physics lab report", D(22), "date")]),
    ("english_03", "english", "Call the bank on Friday morning at 11, and send the invoice to Meera tonight at 9.",
     [task("Call the bank", T(23, "11:00"), "datetime"), task("Send invoice to Meera", T(20, "21:00"), "datetime", ["Meera"])]),
]


async def synth(text: str, voice: str, out: Path) -> None:
    import edge_tts

    await edge_tts.Communicate(text, voice).save(str(out))


def to_ogg(src: Path, dst: Path) -> Path:
    cmd = [ffmpeg_exe(), "-y", "-v", "error", "-i", str(src), "-ac", "1", "-ar", "24000", "-c:a", "libopus", "-b:a", "24k", str(dst)]
    if subprocess.run(cmd).returncode != 0:  # no libopus in this ffmpeg build: keep mp3
        dst = dst.with_suffix(".mp3")
        dst.write_bytes(src.read_bytes())
    return dst


def main() -> None:
    notes, truth = ROOT / "eval" / "notes", ROOT / "eval" / "truth"
    notes.mkdir(parents=True, exist_ok=True)
    truth.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as tmp:
        for i, (name, lang, text, tasks) in enumerate(NOTES):
            voice = (ALT if i % 2 else VOICES)[lang]
            mp3 = Path(tmp) / f"{name}.mp3"
            asyncio.run(synth(text, voice, mp3))
            out = to_ogg(mp3, notes / f"{name}.ogg")
            (truth / f"{name}.json").write_text(json.dumps(
                {"language": lang, "ref": REF, "synthetic": True, "voice": voice, "spoken_text": text, "tasks": tasks},
                ensure_ascii=False, indent=2), encoding="utf-8")
            print(f"{out.name:20s} {voice:22s} {text[:50]}")


if __name__ == "__main__":
    main()
