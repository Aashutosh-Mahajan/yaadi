"""Build demo/yaadi-demo.mp4: a real screen recording of the live app + narration + the actual voice notes.

    1. start the server:   yaadi-serve            (and wait for "model ready")
    2. python demo/build_demo.py

What is real: the web UI, the file uploads, the model run (E4B, on this GPU), the results, the downloaded .ics.
What is synthetic: the narrator (edge-tts, needs internet once to make the voice-over) and the voice notes
themselves (they are the synthetic test clips in eval/notes). Nothing here fakes the app's output.
"""
from __future__ import annotations

import asyncio
import base64
import html
import json
import re
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
BUILD = ROOT / "demo" / "build"
OUT = ROOT / "demo" / "yaadi-demo.mp4"
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "eval"))
from yaadi.audio import ffmpeg_exe  # noqa: E402

APP = "http://127.0.0.1:8000"
VOICE = "en-IN-NeerjaNeural"
W, H = 1280, 720

NARRATION = {
    "n1": "This is Yaadi. Yaadi means list, in Marathi and Hindi. Speak a voice note in Hinglish, Hindi, Marathi or English, "
          "and get a clean task list and a calendar file, entirely on your own laptop.",
    "n2": "We all send ourselves voice notes, and the tasks get buried in the audio. Cloud assistants send your private audio "
          "to someone else's server, and most speech tools struggle with Hinglish and Marathi. Yaadi uses one open model, "
          "Gemma 4, to listen and to reason. No separate speech model, no cloud, and no running cost.",
    "n3": "Here is the web app, running locally on a laptop with six gigabytes of video memory. The indicator says the model "
          "is loaded, and that it is offline.",
    "n4": "First, a Hinglish voice note.",
    "n5": "Yaadi decodes the audio, transcribes it with Gemma 4 in the original language, then extracts the tasks. "
          "This is real time, on this laptop.",
    "n6": "It heard the note correctly, and found two tasks. It turned parso, the day after tomorrow, into a real date, "
          "and a bare Saturday into the right Saturday.",
    "n7": "Everything is editable. I can fix a title, change a date, or untick a task to leave it out of the export. "
          "Anything the model was unsure about is flagged, check date.",
    "n8": "One click gives a standard dot I C S file that imports into any calendar app.",
    "n9a": "Now a Marathi note.",
    "n9b": "Same flow, different language. The transcript stays in Devanagari, the task titles come out in English for the "
           "calendar, and the original words are kept as the source quote.",
    "n9c": "And there it is: the Marathi note, transcribed in Devanagari, with both tasks and their dates worked out.",
    "n10": "Here is the calendar file we just exported. Timed tasks become events, date only tasks become all day events, "
           "and tasks with no date become to dos. Times are stored in universal time, so nine in the morning, India time, "
           "is three thirty U T C.",
    "n11": "Is it really offline? I ran the whole pipeline with every network connection blocked. It completed, with zero "
           "outbound connection attempts.",
    "n12": "Under the hood, ffmpeg decodes the note, and a chunker splits it at pauses into windows under thirty seconds. "
           "Gemma 4 transcribes each chunk. A second pass extracts the tasks as compact lines, which are validated. "
           "Then a deterministic resolver double checks relative dates like kal, parso and Friday, so the model never "
           "does date arithmetic.",
    "n13": "I measured this on fifteen synthetic test notes. The default E4B model gets a task F one of point nine seven, "
           "with every date correct, in about twelve seconds per note, using under five gigabytes of video memory. "
           "The smaller E2B model reaches point nine five in nine seconds, using three gigabytes.",
    "n14": "Some honest limits. The test notes are text to speech, not real voices, so treat this accuracy as an upper bound. "
           "Marathi and names are the weak spots. And a twenty six second note takes about thirty one seconds on E4B, "
           "slightly over my thirty second target.",
    "n15": "Yaadi is open source, runs on a six gigabyte laptop, and keeps your audio private. Thanks for watching.",
}

CSS = """
:root{--bg:#faf7f2;--ink:#1d1a16;--muted:#6f675d;--line:#e6dfd3;--accent:#c2410c;--surface:#fff;--ok:#166534}
*{box-sizing:border-box}html,body{margin:0;height:100%}
body{background:var(--bg);color:var(--ink);font:28px/1.45 "Segoe UI",system-ui,"Noto Sans Devanagari",sans-serif;
display:flex;align-items:center;justify-content:center}
.card{width:1120px}
h1{font-size:96px;margin:0;letter-spacing:-.03em}h1 small{font-size:48px;color:var(--muted);font-weight:400;margin-left:18px}
h2{font-size:52px;margin:0 0 28px;letter-spacing:-.02em}
p.lead{font-size:38px;color:var(--muted);margin:18px 0 0}
.accent{color:var(--accent)}ul{margin:0;padding-left:34px}li{margin:14px 0}
.row{display:flex;gap:18px;align-items:stretch}.box{flex:1;background:var(--surface);border:2px solid var(--line);border-radius:16px;padding:20px 22px;font-size:26px}
.box b{display:block;font-size:30px;margin-bottom:6px}.arrow{align-self:center;font-size:40px;color:var(--accent)}
table{border-collapse:collapse;width:100%;font-size:28px}th,td{padding:14px 18px;text-align:left;border-bottom:2px solid var(--line)}
th{color:var(--muted);font-weight:600;font-size:22px;text-transform:uppercase;letter-spacing:.06em}td.n{font-variant-numeric:tabular-nums}
pre{background:var(--surface);border:2px solid var(--line);border-radius:16px;padding:22px 26px;font:22px/1.5 Consolas,"Cascadia Mono",monospace;margin:0;white-space:pre-wrap}
.ok{color:var(--ok);font-weight:700}.tag{display:inline-block;padding:4px 16px;border-radius:99px;background:var(--surface);border:2px solid var(--line);font-size:24px;color:var(--muted);margin:6px 10px 0 0}
"""


def card(body: str) -> str:
    return f"<!doctype html><meta charset=utf-8><style>{CSS}</style><body><div class=card>{body}</div></body>"


def esc(s: str) -> str:
    return html.escape(s)


def results_rows() -> str:
    import run_eval as e

    rows = []
    for fn, label in (("e4b_twopass_final", "E4B two-pass (default)"), ("e2b_twopass_final", "E2B two-pass"),
                      ("e4b_oneshot_final", "E4B one-shot")):
        d = json.loads((ROOT / "eval" / "results" / f"{fn}.json").read_text(encoding="utf-8"))
        s = e.summarise(d["rows"])
        rows.append(f"<tr><td>{label}</td><td class=n><b>{s['f1']:.2f}</b></td><td class=n>{s['date_acc']:.0%}</td>"
                    f"<td class=n>{s['median_s']:.1f} s</td><td class=n>{d['peak_vram_gb']} GB</td></tr>")
    return "".join(rows)


def ics_for_display(text: str) -> str:
    out, skip = [], False
    for line in text.replace(chr(13) + chr(10), chr(10)).split(chr(10)):
        if line.startswith("BEGIN:VALARM"):
            skip = True
        if not skip and not line.startswith((" ", "UID:", "DTSTAMP:", "PRODID:", "CALSCALE:", "VERSION:", "DESCRIPTION:")) and line.strip():
            out.append(line if len(line) < 70 else line[:67] + "...")
        if line.startswith("END:VALARM"):
            skip = False
    return chr(10).join(out)


def make_cards(ics_text: str | None = None) -> dict[str, Path]:
    d = BUILD / "cards"
    d.mkdir(parents=True, exist_ok=True)
    pages = {
        "title": card("<h1>Yaadi<small>यादी</small></h1><p class=lead>Voice note in. Task list and calendar file out.</p>"
                      "<p class=lead><span class=accent>On your own laptop. No internet. No cloud.</span></p>"
                      "<p><span class=tag>Gemma 4</span><span class=tag>Hinglish</span><span class=tag>Hindi</span>"
                      "<span class=tag>Marathi</span><span class=tag>English</span></p>"),
        "problem": card("<h2>Voice notes bury your tasks</h2><ul><li>Cloud assistants upload your private audio</li>"
                        "<li>Most speech tools stumble on Hinglish and Marathi</li>"
                        "<li>Two-model pipelines are heavy to set up</li></ul>"
                        "<p class=lead>Yaadi: <span class=accent>one open model</span> listens and reasons, on-device.</p>"),
        "offline": card("<h2>Offline, verified</h2><pre>$ python tools/verify_offline.py eval/notes/hindi_01.ogg e4b\n"
                        "  (every non-loopback socket connection and DNS lookup blocked)\n\n"
                        "transcript: कल सुबह 7 बजे जिम जाना है और शुक्रवार तक प्रोजेक्ट रिपोर्ट जमा करनी है।\n"
                        " - Go to gym 2026-10-21T07:00:00+05:30\n - Submit project report 2026-10-23T00:00:00+05:30\n"
                        "outbound connection attempts: <span class=ok>none</span></pre>"),
        "arch": card("<h2>How it works</h2><div class=row><div class=box><b>ffmpeg + chunker</b>mono 16 kHz, cut at pauses, ≤ 28 s</div>"
                     "<div class=arrow>→</div><div class=box><b>Gemma 4, pass 1</b>transcribe each chunk, original script</div>"
                     "<div class=arrow>→</div><div class=box><b>Gemma 4, pass 2</b>one line per task, day numbers from a calendar</div></div>"
                     "<div class=row style='margin-top:18px'><div class=box><b>pydantic</b>validate, one retry</div><div class=arrow>→</div>"
                     "<div class=box><b>date resolver</b>kal / parso / उद्या / Friday checked in code</div><div class=arrow>→</div>"
                     "<div class=box><b>review UI</b>edit, untick, export .ics</div></div>"),
        "results": card("<h2>Measured on an RTX 3050 laptop (6 GB)</h2><table><tr><th>Run</th><th>Task F1</th><th>Dates</th>"
                        "<th>Median</th><th>Peak VRAM</th></tr>" + results_rows() + "</table>"
                        "<p class=lead style='font-size:26px'>15 synthetic notes: 5 Hinglish, 4 Marathi, 3 Hindi, 3 English. 4-bit models.</p>"),
        "limits": card("<h2>Honest limits</h2><ul><li>Test notes are <b>text-to-speech</b>: accuracy is an upper bound</li>"
                       "<li>Marathi and <b>names</b> are the weak spots</li>"
                       "<li>26 s note: <b>31.5 s</b> on E4B (target 30 s), 25 s on E2B</li>"
                       "<li>Cold start: about 75 s to load E4B; the server stays warm</li></ul>"),
        "outro": card("<h1>Yaadi<small>यादी</small></h1><p class=lead>Open source. Private. 6 GB laptop.</p>"
                      "<p class=lead><span class=accent>Best Use of Gemma</span> · Hacktoberfest Open-Source AI Challenge</p>"),
    }
    if ics_text is not None:
        pages["ics"] = card("<h2>The exported calendar file</h2><pre>" + esc(ics_for_display(ics_text)) + "</pre>"
                            "<p style='font-size:22px;color:var(--muted);margin:12px 0 0'>trimmed for the screen: "
                            "UID, timestamps and reminder blocks hidden</p>")
    paths = {}
    for k, v in pages.items():
        paths[k] = d / f"{k}.html"
        paths[k].write_text(v, encoding="utf-8")
    return paths


def duration(path: Path) -> float:
    err = subprocess.run([ffmpeg_exe(), "-i", str(path)], capture_output=True, text=True).stderr
    h, m, s = re.search(r"Duration: (\d+):(\d+):([\d.]+)", err).groups()
    return int(h) * 3600 + int(m) * 60 + float(s)


async def _tts_all() -> None:
    import edge_tts

    for k, text in NARRATION.items():
        f = BUILD / f"{k}.mp3"
        if not f.exists():
            await edge_tts.Communicate(text, VOICE, rate="-4%").save(str(f))


CURSOR_JS = """
(() => {
  const c = document.createElement('div');
  c.style.cssText = 'position:fixed;z-index:99999;width:22px;height:22px;border-radius:50%;background:rgba(220,38,38,.55);border:2px solid #fff;box-shadow:0 0 0 2px rgba(220,38,38,.6);pointer-events:none;left:-50px;top:-50px;transform:translate(-50%,-50%);transition:transform .12s';
  document.addEventListener('DOMContentLoaded', () => document.body.appendChild(c));
  addEventListener('mousemove', e => { c.style.left = e.clientX + 'px'; c.style.top = e.clientY + 'px'; }, true);
  addEventListener('mousedown', () => c.style.transform = 'translate(-50%,-50%) scale(.6)', true);
  addEventListener('mouseup', () => c.style.transform = 'translate(-50%,-50%) scale(1)', true);
})();
"""


def record() -> list[tuple[float, Path]]:
    from playwright.sync_api import sync_playwright

    events: list[tuple[float, Path]] = []
    dur = {k: duration(BUILD / f"{k}.mp3") for k in NARRATION}
    frames_dir = BUILD / "frames"
    frames_dir.mkdir(exist_ok=True)
    for old in frames_dir.glob("*"):
        old.unlink()
    frames: list[tuple[float, bytes]] = []

    with sync_playwright() as p:
        browser = p.chromium.launch(channel="chrome", headless=True, args=["--autoplay-policy=no-user-gesture-required"])
        ctx = browser.new_context(viewport={"width": W, "height": H}, accept_downloads=True)
        ctx.add_init_script(CURSOR_JS)
        page = ctx.new_page()
        # Chrome DevTools screencast: JPEG frames with timestamps. Playwright's own recorder needs a separate
        # ffmpeg download, so we avoid it. Events only fire while Playwright is pumping, hence sleep() below.
        cdp = ctx.new_cdp_session(page)
        t0 = time.time()
        now = lambda: time.time() - t0  # noqa: E731

        def on_frame(params):
            # use Chrome's own capture time (epoch seconds), not when Python got around to handling the event
            frames.append((max(0.0, params["metadata"]["timestamp"] - t0), base64.b64decode(params["data"])))
            cdp.send("Page.screencastFrameAck", {"sessionId": params["sessionId"]})

        cdp.on("Page.screencastFrame", on_frame)
        cdp.send("Page.startScreencast", {"format": "jpeg", "quality": 85, "maxWidth": W, "maxHeight": H, "everyNthFrame": 1})
        sleep = lambda sec: page.wait_for_timeout(int(sec * 1000))  # noqa: E731

        def say(key: str, delay: float = 0.0) -> float:
            start = now() + delay
            events.append((start, BUILD / f"{key}.mp3"))
            return start + dur[key]

        def hold(until: float, pad: float = 0.7) -> None:
            sleep(max(0.0, until + pad - now()))

        def show(name: str) -> None:
            page.goto((BUILD / "cards" / f"{name}.html").as_uri())

        def open_app() -> None:
            page.goto(APP)
            page.add_style_tag(content="main{zoom:1.3}")
            page.wait_for_function("document.getElementById('status').textContent.includes('model ready')", timeout=120_000)

        def click(sel: str) -> None:
            page.locator(sel).first.scroll_into_view_if_needed()
            box = page.locator(sel).first.bounding_box()
            page.mouse.move(box["x"] + box["width"] / 2, box["y"] + box["height"] / 2, steps=25)
            sleep(0.25)
            page.mouse.down()
            page.mouse.up()

        # 1-2: title + problem
        show("title"); hold(say("n1")); show("problem"); hold(say("n2"))
        # 3: the app
        open_app(); hold(say("n3"))

        # 4: Hinglish note, live
        note1 = ROOT / "eval" / "notes" / "hinglish_04.ogg"
        end = say("n4"); hold(end, 0.3)
        with page.expect_file_chooser() as fc:
            click("label.btn")
        fc.value.set_files(str(note1))
        sleep(0.5)
        events.append((now(), note1))
        page.evaluate("document.getElementById('player').play()")
        sleep(duration(note1) + 0.5)
        click("#go")
        hold(say("n5"), 0.2)
        page.wait_for_selector("#out:not([hidden])", timeout=180_000)
        page.evaluate("window.scrollTo(0, 360)")
        hold(say("n6"), 0.5)

        # 7: edit, untick, re-tick
        first_title = page.locator(".task .title").first
        box = first_title.bounding_box()
        page.mouse.move(box["x"] + 60, box["y"] + box["height"] / 2, steps=20)
        end = say("n7")
        first_title.click()
        first_title.press("End")
        first_title.type(" (confirm time)", delay=70)
        sleep(0.5)
        click(".task:nth-child(2) input[type=checkbox]")
        sleep(1.4)
        click(".task:nth-child(2) input[type=checkbox]")
        hold(end)

        # 8: export .ics
        end = say("n8")
        with page.expect_download() as dl:
            click("#ics")
        ics_path = BUILD / "yaadi.ics"
        dl.value.save_as(str(ics_path))
        hold(end)

        # 9: Marathi note, live
        open_app()
        hold(say("n9a"), 0.2)
        note2 = ROOT / "eval" / "notes" / "marathi_01.ogg"
        with page.expect_file_chooser() as fc:
            click("label.btn")
        fc.value.set_files(str(note2))
        sleep(0.5)
        events.append((now(), note2))
        page.evaluate("document.getElementById('player').play()")
        sleep(duration(note2) + 0.5)
        click("#go")
        end = say("n9b")
        page.wait_for_selector("#out:not([hidden])", timeout=180_000)
        page.evaluate("window.scrollTo(0, 360)")
        hold(end, 0.3)
        hold(say("n9c"), 1.2)  # stay on the Marathi result while it is described

        # 10: the .ics, 11: offline, 12-15: explainer cards
        make_cards(ics_path.read_text(encoding="utf-8"))
        show("ics"); hold(say("n10"))
        show("offline"); hold(say("n11"))
        show("arch"); hold(say("n12"))
        show("results"); hold(say("n13"))
        show("limits"); hold(say("n14"))
        show("outro"); hold(say("n15"), 1.5)

        end_t = now()
        cdp.send("Page.stopScreencast")
        for i, (t, jpg) in enumerate(frames):
            (frames_dir / f"{i:06d}.jpg").write_bytes(jpg)
        (BUILD / "frames.json").write_text(json.dumps({"times": [t for t, _ in frames], "end": end_t}), encoding="utf-8")
        page.close()
        ctx.close()
        browser.close()
    return events


def frames_to_video() -> Path:
    """Variable-frame-rate JPEG screencast -> constant 30 fps H.264 (each frame is held until the next one)."""
    meta = json.loads((BUILD / "frames.json").read_text(encoding="utf-8"))
    times, end = meta["times"], meta["end"]
    lines = []
    for i, t in enumerate(times):
        nxt = times[i + 1] if i + 1 < len(times) else end
        d = max(nxt - (t if i else 0.0), 0.001)  # first frame is held from t=0; never stretch bursts (drift)
        lines += [f"file 'frames/{i:06d}.jpg'", f"duration {d:.3f}"]
    lines.append(f"file 'frames/{len(times) - 1:06d}.jpg'")  # concat quirk: repeat the last file
    (BUILD / "frames.txt").write_text(chr(10).join(lines), encoding="utf-8")
    silent = BUILD / "silent.mp4"
    subprocess.run([ffmpeg_exe(), "-y", "-v", "error", "-f", "concat", "-safe", "0", "-i", str(BUILD / "frames.txt"),
                    "-vf", f"scale={W}:{H},fps=30,format=yuv420p", "-c:v", "libx264", "-crf", "20", "-preset", "medium",
                    str(silent)], check=True)
    return silent


def mux(events: list[tuple[float, Path]]) -> None:
    silent = frames_to_video()
    ff = ffmpeg_exe()
    inputs = ["-i", str(silent)]
    parts = []
    for i, (t, f) in enumerate(events, start=1):
        inputs += ["-i", str(f)]
        vol = 1.0 if f.suffix == ".mp3" else 0.85
        parts.append(f"[{i}:a]aresample=44100,volume={vol},adelay={int(t * 1000)}|{int(t * 1000)}[a{i}]")
    mix = "".join(f"[a{i}]" for i in range(1, len(events) + 1))
    graph = ";".join(parts) + f";{mix}amix=inputs={len(events)}:normalize=0,alimiter=limit=0.95[aout]"
    cmd = [ff, "-y", "-v", "error", *inputs, "-filter_complex", graph, "-map", "0:v", "-map", "[aout]",
           "-c:v", "copy", "-c:a", "aac", "-b:a", "160k", "-shortest", "-movflags", "+faststart", str(OUT)]
    subprocess.run(cmd, check=True)


def main() -> None:
    BUILD.mkdir(parents=True, exist_ok=True)
    asyncio.run(_tts_all())
    make_cards()
    events = record()
    (BUILD / "events.json").write_text(json.dumps([(t, str(f)) for t, f in events], indent=1), encoding="utf-8")
    mux(events)
    print(f"wrote {OUT}  ({OUT.stat().st_size / 1e6:.1f} MB, {duration(OUT):.0f} s)")


if __name__ == "__main__":
    main()
