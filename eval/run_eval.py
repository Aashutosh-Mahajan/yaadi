"""Evaluate Yaadi on hand-labelled voice notes.

  python eval/run_eval.py --model e4b                  # two-pass, saves eval/results/e4b_twopass.json
  python eval/run_eval.py --model e2b
  python eval/run_eval.py --model e4b --mode oneshot   # audio -> JSON in one call (<=28 s notes)
  python eval/run_eval.py --report                     # writes eval/results.md from all saved runs

Notes live in eval/notes/<name>.<ext>; truth in eval/truth/<name>.json (see example.json).
"""
from __future__ import annotations

import argparse
import json
import os
import re
import sys
import time
from collections import defaultdict
from difflib import SequenceMatcher
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT.parent))
AUDIO_EXT = {".wav", ".mp3", ".m4a", ".ogg", ".opus", ".webm", ".flac"}


def toks(s: str) -> set[str]:
    return set(re.findall(r"\w+", s.lower()))


def sim(a: str, b: str) -> float:
    ta, tb = toks(a), toks(b)
    jac = len(ta & tb) / len(ta | tb) if ta | tb else 0.0
    return max(SequenceMatcher(None, a.lower(), b.lower()).ratio(), jac)


def match(pred: list[dict], truth: list[dict]) -> list[tuple[int, int]]:
    """Greedy best-first one-to-one matching. Titles are LLM-written English, so similarity is fuzzy;
    a shared due date lowers the bar."""
    cands = []
    for i, p in enumerate(pred):
        for j, t in enumerate(truth):
            s = sim(p["title"], t["title"])
            same_day = bool(p.get("due")) and bool(t.get("due")) and p["due"][:10] == t["due"][:10]
            if s >= 0.45 or (same_day and s >= 0.25):
                cands.append((s + (0.2 if same_day else 0), i, j))
    cands.sort(reverse=True)
    used_p, used_t, out = set(), set(), []
    for _, i, j in cands:
        if i not in used_p and j not in used_t:
            used_p.add(i), used_t.add(j), out.append((i, j))
    return out


def date_ok(p: dict, t: dict) -> bool:
    if t["due_precision"] == "date":
        return bool(p.get("due")) and p["due"][:10] == t["due"][:10]
    return bool(p.get("due")) and p["due"][:16] == t["due"][:16]


def score_note(pred: list[dict], truth: list[dict]) -> dict:
    m = match(pred, truth)
    dated = [(i, j) for i, j in m if truth[j].get("due")]
    return {"tp": len(m), "pred": len(pred), "truth": len(truth), "dated": len(dated),
            "date_correct": sum(date_ok(pred[i], truth[j]) for i, j in dated),
            "truth_dated": sum(1 for t in truth if t.get("due"))}


def prf(tp: int, pred: int, truth: int) -> tuple[float, float, float]:
    p = tp / pred if pred else 0.0
    r = tp / truth if truth else 0.0
    return p, r, (2 * p * r / (p + r) if p + r else 0.0)


def run(args) -> None:
    os.environ["YAADI_MODEL"] = args.model
    os.environ["YAADI_QUANT"] = args.quant
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    import torch

    from yaadi import model, pipeline

    base = Path(args.dir) if args.dir else ROOT
    notes = sorted(p for p in (base / "notes").iterdir() if p.suffix.lower() in AUDIO_EXT)
    if args.limit:
        notes = notes[: args.limit]
    if not notes:
        sys.exit(f"No audio in {base / 'notes'}. Add recordings there and a truth/<name>.json for each.")
    model.load()
    torch.cuda.reset_peak_memory_stats()
    rows = []
    for n in notes:
        tf = base / "truth" / f"{n.stem}.json"
        if not tf.exists():
            print(f"skip {n.name}: no truth file")
            continue
        truth = json.loads(tf.read_text(encoding="utf-8"))
        t0 = time.perf_counter()
        try:
            res = (pipeline.run_oneshot if args.mode == "oneshot" else pipeline.run)(n, ref=truth["ref"])
            pred, err, transcript, tim = [t.model_dump() for t in res.tasks], None, res.transcript, res.timings
        except Exception as e:  # a failed note counts as zero predicted tasks
            pred, err, transcript, tim = [], str(e), "", {}
        dt = time.perf_counter() - t0
        sc = score_note(pred, truth["tasks"])
        sc.update(name=n.name, language=truth.get("language", "unknown"), seconds=round(dt, 2), error=err,
                  transcript=transcript, pred_tasks=pred, truth_tasks=truth["tasks"], timings=tim)
        rows.append(sc)
        print(f"{n.name:28s} {sc['tp']}/{_n(sc['truth'])} matched, {sc['date_correct']}/{sc['dated']} dates, {dt:.1f}s"
              + (f"  ERROR {err}" if err else ""))
    out = ROOT / "results"
    out.mkdir(exist_ok=True)
    payload = {"tag": args.tag, "model": args.model, "quant": args.quant, "mode": args.mode, "rows": rows,
               "peak_vram_gb": round(torch.cuda.max_memory_allocated() / 1e9, 2),
               "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu"}
    (out / f"{args.model}_{args.mode}{'_' + args.tag if args.tag else ''}.json").write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")


def _n(v) -> int:
    return len(v) if isinstance(v, list) else v


def _med(xs) -> float:
    xs = sorted(x for x in xs if x is not None)
    return xs[len(xs) // 2] if xs else 0.0


def summarise(rows: list[dict]) -> dict:
    tp = sum(r["tp"] for r in rows)
    pr, tr = sum(_n(r["pred"]) for r in rows), sum(_n(r["truth"]) for r in rows)
    p, r, f1 = prf(tp, pr, tr)
    dated, ok = sum(r["dated"] for r in rows), sum(r["date_correct"] for r in rows)
    secs = sorted(r["seconds"] for r in rows)
    return {"n": len(rows), "p": p, "r": r, "f1": f1, "date_acc": ok / dated if dated else 0.0,
            "median_s": secs[len(secs) // 2] if secs else 0.0, "max_s": secs[-1] if secs else 0.0,
            "p1": _med([r.get("timings", {}).get("pass1_transcribe") for r in rows]),
            "p2": _med([r.get("timings", {}).get("pass2_extract") for r in rows])}


def _label(r: dict) -> str:
    return f"{r['model']} {r['mode']} ({r['quant']})"


def _failures(r: dict) -> list[str]:
    """One line per missed task or wrong date, with what was heard."""
    out = []
    for x in r["rows"]:
        pred, truth = x.get("pred_tasks"), x.get("truth_tasks")
        if x["error"]:
            out.append(f"- `{x['name']}`: error: {x['error']}")
        if pred is None:
            continue
        pairs = match(pred, truth)
        matched_truth = {j for _, j in pairs}
        for j, t in enumerate(truth):
            if j not in matched_truth:
                out.append(f"- `{x['name']}` ({x['language']}): missed “{t['title']}”"
                           + (f"; heard: “{x['transcript'][:120]}”" if x["transcript"] else ""))
        for i, j in pairs:
            if truth[j].get("due") and not date_ok(pred[i], truth[j]):
                out.append(f"- `{x['name']}` ({x['language']}): “{pred[i]['title']}” due {pred[i].get('due')} (expected {truth[j]['due']})")
    return out


def report() -> None:
    res = ROOT / "results"
    runs = [json.loads(p.read_text(encoding="utf-8")) for p in sorted(res.glob("*.json"))]
    hist = [json.loads(p.read_text(encoding="utf-8")) for p in sorted((res / "history").glob("*.json"))]
    if not runs:
        sys.exit("No saved runs in eval/results/.")
    short = [r for r in runs if not r.get("tag", "").startswith("long")]
    long_ = [r for r in runs if r.get("tag", "").startswith("long")]
    L = ["# Yaadi evaluation", "",
         "Generated by `python eval/run_eval.py --report`. Everything here is measured on this machine, not a target.", "",
         f"- **Hardware:** {runs[0]['gpu']} (6 GB VRAM), 16 GB RAM, Windows 11. Models run 4-bit (NF4).",
         "- **Notes are synthetic text-to-speech clips** (Microsoft neural voices; see README). They are cleaner and more regular than",
         "  real speech, so read accuracy as an upper bound until it is repeated on real recordings.",
         "- Task match: fuzzy title similarity (English titles) or same due date. Date correct: exact day (and minute when a time was spoken).", ""]

    if short:
        L += ["## Short notes (15 clips, 6-9 s each)", "",
              "| Run | Precision | Recall | F1 | Date correct | Median latency | pass 1 / pass 2 | Max | Peak VRAM |",
              "|---|---|---|---|---|---|---|---|---|"]
        for r in short:
            s = summarise(r["rows"])
            two = r["mode"] == "twopass"
            L.append(f"| {_label(r)} | {s['p']:.2f} | {s['r']:.2f} | **{s['f1']:.2f}** | {s['date_acc']:.0%} | {s['median_s']:.1f}s | "
                     + (f"{s['p1']:.1f}s / {s['p2']:.1f}s" if two else "n/a (single call)")
                     + f" | {s['max_s']:.1f}s | {r['peak_vram_gb']} GB |")
        for r in short:
            by = defaultdict(list)
            for row in r["rows"]:
                by[row["language"]].append(row)
            L += ["", f"### Per language: {_label(r)}", "", "| Language | Notes | F1 | Date correct |", "|---|---|---|---|"]
            for lang, rows in sorted(by.items()):
                s = summarise(rows)
                L.append(f"| {lang} | {s['n']} | {s['f1']:.2f} | {s['date_acc']:.0%} |")
            bad = _failures(r)
            L += ["", f"Misses: {'none' if not bad else ''}"] + bad

    if long_:
        L += ["", "## Long notes (25-45 s; the 45 s note is split into two chunks)", "",
              "| Run | Note | Audio | Chunks | Pass 1 | Pass 2 | Total | Tasks found | Dates correct |", "|---|---|---|---|---|---|---|---|---|"]
        for r in long_:
            for x in r["rows"]:
                t = x.get("timings", {})
                L.append(f"| {_label(r)} | {x['name'].rsplit('.', 1)[0]} | {t.get('audio_s', 0):.0f}s | {int(t.get('chunks', 0))} | "
                         f"{t.get('pass1_transcribe', 0):.1f}s | {t.get('pass2_extract', 0):.1f}s | **{t.get('total', 0):.1f}s** | "
                         f"{x['tp']}/{_n(x['truth'])} | {x['date_correct']}/{x['dated']} |")
        for r in long_:
            bad = _failures(r)
            if bad:
                L += ["", f"Misses: {_label(r)}"] + bad

    if hist:
        L += ["", "## How the numbers got here (E4B, short notes unless noted)", "",
              "Earlier runs, kept for honesty. Each row is a real full run of the same 15 notes.", "",
              "| Version | F1 | Date correct | Median latency | What changed |", "|---|---|---|---|---|"]
        why = {"baseline (no calendar)": "first working pipeline, JSON output with full ISO dates",
               "calendar+indic-weekdays": "added a 14-day calendar to the prompt and Hindi/Marathi weekday names to the resolver",
               "compact-v3": "compact nested-array output (fewer tokens); 2 notes failed JSON validation",
               "lines-v4": "pipe-separated lines (no brackets to unbalance); day offsets instead of dates"}
        for r in hist:
            if r["mode"] != "twopass" or r.get("tag") == "long" or r["model"] != "e4b":
                continue
            s = summarise(r["rows"])
            L.append(f"| {r.get('tag') or 'v1'} | {s['f1']:.2f} | {s['date_acc']:.0%} | {s['median_s']:.1f}s | {why.get(r.get('tag'), '')} |")
    (ROOT / "results.md").write_text("\n".join(L) + "\n", encoding="utf-8")
    print("\n".join(L))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="e4b")
    ap.add_argument("--quant", default="4bit", choices=["4bit", "8bit", "none"])
    ap.add_argument("--mode", default="twopass", choices=["twopass", "oneshot"])
    ap.add_argument("--limit", type=int)
    ap.add_argument("--dir", help="folder with notes/ and truth/ (default: eval/). e.g. eval/private for your own recordings")
    ap.add_argument("--tag", default="", help="label for this run, e.g. baseline")
    ap.add_argument("--report", action="store_true")
    a = ap.parse_args()
    report() if a.report else run(a)
