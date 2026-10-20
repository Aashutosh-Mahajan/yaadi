from __future__ import annotations

import argparse
import os
import sys

from . import export


def main(argv=None) -> int:
    p = argparse.ArgumentParser(prog="yaadi", description="Voice note -> tasks.json + tasks.ics (offline).")
    p.add_argument("note", help="audio file (.wav .mp3 .m4a .ogg .opus ...)")
    p.add_argument("--out", default="out", help="output folder (default: out/)")
    p.add_argument("--model", help="e2b | e4b | any HF id (default: e4b)")
    p.add_argument("--quant", choices=["4bit", "8bit", "none"], help="default: 4bit")
    p.add_argument("--lang", help="ASR language hint: Hindi, Marathi, English... (default: original language)")
    p.add_argument("--ref", help="reference datetime ISO, default now (Asia/Kolkata)")
    a = p.parse_args(argv)
    if a.model:
        os.environ["YAADI_MODEL"] = a.model
    if a.quant:
        os.environ["YAADI_QUANT"] = a.quant
    os.environ.setdefault("HF_HUB_OFFLINE", "1")  # inference never touches the network

    from . import pipeline

    res = pipeline.run(a.note, ref=a.ref, asr_lang=a.lang, progress=lambda m: print(f"  .. {m}", file=sys.stderr))
    paths = export.write_all(res, a.out)
    print(f"\nTranscript: {res.transcript}\n")
    for t in res.tasks:
        flag = "  [check date]" if t.low_confidence else ""
        print(f" - {t.title}  ({t.due or 'no date'}){flag}")
    print(f"\nTimings: {res.timings}\nWrote: " + ", ".join(str(v) for v in paths.values()))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
