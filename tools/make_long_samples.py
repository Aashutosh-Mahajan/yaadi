"""Generate 3 LONG synthetic notes into eval/long/ to test the 30 s target and multi-chunk handling.

    python tools/make_long_samples.py
    python eval/run_eval.py --model e4b --dir eval/long --tag long

long_english_01 (~25 s) and long_hinglish_01 (~26 s) fit one chunk; long_mixed_01 joins the English note and a different Hinglish one (~45 s) so the
chunker has to split it at a pause. Synthetic TTS again (see make_samples.py for the caveats).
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
sys.path.insert(0, str(ROOT / "tools"))
from make_samples import D, REF, T, task, to_ogg, synth  # noqa: E402
from yaadi.audio import ffmpeg_exe  # noqa: E402

EN = ("Okay, list for this week. Tomorrow at 9 am call the dentist to confirm the appointment. "
      "On Thursday, submit the economics assignment, and email Professor Mehta about the project extension. "
      "Friday evening at 7, dinner with Kavya at the new Italian place. "
      "And sometime this weekend, remember to renew the gym membership.")
EN_TASKS = [task("Call the dentist to confirm the appointment", T(21, "09:00"), "datetime"),
            task("Submit the economics assignment", D(22), "date"),
            task("Email Professor Mehta about the project extension", D(22), "date", ["Professor Mehta"]),
            task("Dinner with Kavya", T(23, "19:00"), "datetime", ["Kavya"]),
            task("Renew the gym membership")]

HI = ("Is hafte ka plan hai. Kal subah 9 baje dentist ko call karke appointment confirm karna hai. "
      "Guruvar tak economics ka assignment submit karna hai aur Professor Mehta ko project extension ke liye email bhejna hai. "
      "Shukravar shaam 7 baje Kavya ke saath dinner hai. "
      "Aur weekend mein kabhi gym ki membership renew karni hai.")

HI2 = ("Shanivar subah 10 baje Aman ke saath cricket khelna hai. Ravivar tak physics ka lab record submit karna hai. "
       "Aur kal raat 8 baje mummy ko phone karna hai. Next Monday subah 11 baje placement cell mein resume jama karna hai.")
HI2_TASKS = [task("Play cricket with Aman", T(24, "10:00"), "datetime", ["Aman"]),
             task("Submit physics lab record", D(25), "date"),
             task("Call mom", T(21, "20:00"), "datetime"),
             task("Submit resume at the placement cell", T(26, "11:00"), "datetime")]


def main() -> None:
    notes, truth = ROOT / "eval" / "long" / "notes", ROOT / "eval" / "long" / "truth"
    notes.mkdir(parents=True, exist_ok=True)
    truth.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        asyncio.run(synth(EN, "en-IN-NeerjaNeural", tmp / "en.mp3"))
        asyncio.run(synth(HI, "en-IN-PrabhatNeural", tmp / "hi.mp3"))
        asyncio.run(synth(HI2, "en-IN-PrabhatNeural", tmp / "hi2.mp3"))
        subprocess.run([ffmpeg_exe(), "-y", "-v", "error", "-i", str(tmp / "en.mp3"), "-i", str(tmp / "hi2.mp3"),
                        "-filter_complex", "[0:a]apad=pad_dur=1[a];[a][1:a]concat=n=2:v=0:a=1", str(tmp / "mixed.mp3")], check=True)
        for name, lang, src, text, tasks in [
            ("long_english_01", "english", "en.mp3", EN, EN_TASKS),
            ("long_hinglish_01", "hinglish", "hi.mp3", HI, EN_TASKS),
            ("long_mixed_01", "hinglish", "mixed.mp3", EN + " " + HI2, EN_TASKS + HI2_TASKS),
        ]:
            out = to_ogg(tmp / src, notes / f"{name}.ogg")
            (truth / f"{name}.json").write_text(json.dumps(
                {"language": lang, "ref": REF, "synthetic": True, "spoken_text": text, "tasks": tasks},
                ensure_ascii=False, indent=2), encoding="utf-8")
            secs = subprocess.run([ffmpeg_exe(), "-i", str(out)], capture_output=True, text=True).stderr
            dur = next((l.split("Duration:")[1].split(",")[0].strip() for l in secs.splitlines() if "Duration:" in l), "?")
            print(f"{out.name:22s} duration {dur}")


if __name__ == "__main__":
    main()
