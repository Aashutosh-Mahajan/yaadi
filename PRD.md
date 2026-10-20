# Yaadi — Product Requirements Document (one-day build)

**One-liner:** Speak a Hinglish, Marathi, Hindi or English voice note. Yaadi turns it into a clean task list and a calendar file, on your own laptop, with no internet and no cloud.

*Yaadi (यादी) means "list" in Marathi and Hindi.*

**Challenge:** Hacktoberfest Open-Source AI Challenge, Week 3 "Slow and Steady" (DEV)
**Target category:** Best Use of Gemma (featured, $200) + overall prize. Optional add-on: Best Use of a .tech Domain
**Model:** Gemma 4 E4B (primary), E2B (fallback / comparison)
**Author:** Aashutosh Mahajan
**Status:** Draft v2, 2026-10-20. Scoped to be built and submitted **today (Oct 20)**.
**Official deadline:** Oct 25, 2026, 11:59 PM PDT (= Oct 26, ~12:29 PM IST). That window is only a safety net for finishing the write-up, not for building.

---

## 1. Problem

People dictate tasks as voice notes: to themselves, on WhatsApp, in the middle of a commute. The tasks stay buried in audio. Turning "kal subah 10 baje Parth ko project ka link bhej dena, aur parso tak lab report submit karna hai" into calendar entries is exactly the chore people put off.

Existing tools fail this user in three ways:
- Cloud assistants send private audio to someone else's server.
- Most speech tools handle English well and Hinglish / Marathi / code-mixed speech poorly.
- Two-stage pipelines (separate speech model + LLM) are heavier to run and set up than one model.

## 2. Target users

- **Primary:** Indian students and young professionals who already send themselves voice notes (WhatsApp "message yourself", Notes, Recorder).
- **Secondary:** Family members who prefer speaking in Hindi or Marathi to typing in English.

Persona for the demo and write-up: a college student with deadlines, group projects and a laptop with a modest GPU.

## 3. Goals and non-goals

### Goals (today)
1. Voice note in → structured tasks (title, due date/time, people) + `.ics` file out.
2. Runs fully offline on a 6 GB VRAM laptop GPU (16 GB RAM).
3. One open-weight multimodal model (Gemma 4) handles speech and reasoning. No separate ASR model.
4. Handles Hinglish, Hindi, Marathi and English.
5. Honest, measured accuracy, latency and time-saved numbers for the write-up.

### Non-goals (explicitly cut for the one-day build)
- Voice activity detection (use simple fixed windows instead).
- Batch/folder mode, model-switch flag beyond E2B/E4B, 12B testing.
- Fine-tuning, Sentry tracing, notifications.
- Real-time streaming, speaker diarization, accounts, mobile app.
- Emotion or tone detection (Gemma 4's audio ability is speech recognition and translation, not tone).

## 4. Success metrics

| Metric | Target | How measured |
|---|---|---|
| Task extraction F1 vs hand-labelled truth | ≥ 0.75 (stretch 0.80) | Eval script, 15 notes |
| Due date/time correctness | ≥ 80% of tasks that have a date | Eval script |
| End-to-end latency, 30 s note | ≤ 30 s (stretch ≤ 15 s) | Timed runs, hardware reported |
| Peak VRAM | ≤ 6 GB | `nvidia-smi` |
| Time saved vs manual | ≥ 3× faster than typing into a calendar | 10-note timed comparison |
| Works with Wi-Fi off | Yes | Demo recorded offline |

These are targets, not results. Report the actuals in the post, whatever they are.

## 5. User stories

1. As a student, I drop in a WhatsApp voice note (`.opus`/`.ogg`) and get a task list I can review in seconds.
2. As a user, I record in the browser and see tasks appear.
3. As a user, I can edit or untick a task before export.
4. As a user, I download one `.ics` file and import it into any calendar app.
5. As a privacy-conscious user, I can verify nothing leaves my machine.

## 6. Functional requirements

### P0 (everything below ships today)
- **F1 Audio ingest:** accept `.wav`, `.mp3`, `.m4a`, `.ogg`, `.opus`; convert with ffmpeg to mono WAV at the sample rate the Gemma processor expects (confirm in the processor config; 16 kHz is the usual value).
- **F2 Chunking:** split into windows of at most 28 seconds (Gemma 4 audio limit is 30 s). Try pydub silence splitting first, fall back to fixed windows.
- **F3 Pass 1, transcribe:** each chunk goes to Gemma with the official ASR prompt, in the original language and script.
- **F4 Pass 2, extract:** the joined transcript plus a reference date/time and timezone (Asia/Kolkata) goes to Gemma, which returns JSON matching §9.
- **F5 Validation:** pydantic validation; one automatic retry with the error message on failure.
- **F6 Date resolution:** relative expressions ("kal", "parso", "next Monday") resolved against the reference time; ambiguous cases flagged `low_confidence` rather than guessed.
- **F7 Review UI:** local FastAPI + one HTML page: upload or record, transcript view, editable task list with checkboxes, export button.
- **F8 Export:** `.ics` (timed tasks as events, date-only tasks as all-day events) plus `tasks.json`.
- **F9 CLI:** `yaadi note.ogg --out out/`, used by the eval script.

### P1 (only if ahead of schedule at 21:30)
- Source quote shown beside each task.
- `tasks.md` export.

## 7. Non-functional requirements

- **Offline:** no network calls at inference time. Weights downloaded once beforehand.
- **Privacy:** audio and transcripts stay in a local folder. No telemetry.
- **Hardware:** works on 6 GB VRAM / 16 GB RAM. Document exactly what was tested.
- **Reproducibility:** pinned dependencies, README with exact model names and setup commands.
- **Licensing:** Gemma terms and any third-party code credited in the README.

## 8. Technical design

### Pipeline

```
voice note (.opus/.ogg/.wav/...)
   │  ffmpeg → mono WAV
   ▼
chunker → windows ≤ 28 s
   ▼
Gemma 4 (audio) ── Pass 1: transcribe each chunk ──► transcript (original script)
   ▼
Gemma 4 (text)  ── Pass 2: extract tasks as JSON ──► tasks (§9)
   ▼
validator + date resolver + dedupe
   ▼
review UI ──► tasks.json / tasks.ics
```

### Why two passes with one model
Audio-to-JSON in one call is fragile: long notes exceed the 30 s limit, and mishearing and mis-structuring get tangled. Two passes keep it one model while making each step inspectable and testable. The transcript is shown to the user, which makes mistakes visible.

### Key numbers (from Google's Gemma 4 audio docs)
- Audio max length per clip: 30 seconds.
- Token cost: 25 tokens per second of audio (about 750 tokens per 30 s chunk).
- Audio input exists on E2B and E4B (and 12B Unified), not on 26B A4B or 31B.
- Context: 128K for E2B/E4B.

### Runtime plan (priority order)
Audio in GGUF runtimes looked unreliable in the sources I found (early llama.cpp Gemma 4 support shipped without audio; an open issue reported the audio encoder not wired up in the mmproj; Ollama did not accept separate mmproj files). I could not confirm the October 2026 state, so there is no time to gamble today:

1. **Hugging Face Transformers** (`AutoProcessor` + `AutoModelForMultimodalLM`), 4-bit via bitsandbytes, `google/gemma-4-E4B-it`. Official audio path. **This is the default.**
2. **E2B in Transformers** if E4B does not fit or is too slow.
3. Latest llama.cpp / Ollama only as a bonus, if audio is confirmed working in a quick 10-minute test. Do not sink time here.

Memory expectations (reported): E4B QAT about 5 GB total memory; E2B 4-bit about 2.9 GB. On 6 GB VRAM, E4B is tight: keep context short and allow layer offload to RAM.

**Download warning:** per Google's memory table, unquantized weights are large (E2B about 11 GB, E4B about 15 GB in BF16). Start the download in the first 5 minutes. If bandwidth is slow, download E2B first and develop on it while E4B downloads.

### Prompts
- **Pass 1 (ASR):** official template: "Transcribe the following speech segment in {LANGUAGE} into {LANGUAGE} text." Audio before text. Try `Hindi` / `Marathi` / `English` as the language value on code-mixed clips and keep the best.
- **Pass 2 (extraction):** system prompt with the JSON schema, reference datetime and weekday, timezone, and 3 few-shot examples (Hinglish, Marathi, English). Thinking mode off.

### Hard cases
- "kal" can mean tomorrow or yesterday in Hindi: use verb tense, flag `low_confidence` when unclear. Check the equivalent Marathi words in testing.
- Spoken times without AM/PM ("5 baje"): default by context, flag when ambiguous.
- Names and links: copy through unchanged; never invent URLs or contacts.
- Tasks repeated across chunks: dedupe in pass 2 on the full transcript.

## 9. Data schema

```json
{
  "language_detected": "hinglish",
  "transcript": "...",
  "tasks": [
    {
      "title": "Send project link to Parth",
      "due": "2026-10-21T10:00:00+05:30",
      "due_precision": "datetime",
      "people": ["Parth"],
      "source_quote": "kal subah 10 baje Parth ko project ka link bhej dena",
      "low_confidence": false
    }
  ]
}
```

- `due_precision`: `datetime | date | none`.
- Titles are written in English by default for calendar readability; the original-language quote is kept in `source_quote`.

## 10. Evaluation plan (trimmed for one day)

**Test set:** 15 voice notes recorded by me, 5–30 s each, with hand-written ground truth: 5 Hinglish, 4 Marathi, 3 Hindi, 3 English; at least 4 with relative dates and 3 with names; a couple recorded with background noise. Only my own recordings, or recordings from people who agreed.

**Compare:** E4B two-pass (main), E2B two-pass (speed vs accuracy), and E4B one-shot audio→JSON on a few notes (justifies the two-pass design). Optional if time: one closed-API run for the "open vs closed" paragraph.

**Report:** task F1, date correctness, per-language breakdown, latency, peak VRAM, and a short list of failures. Be honest about weak spots (likely Marathi and code-mixing).

**Time-saved test:** time manual calendar entry vs reviewing Yaadi's output on 10 notes.

## 11. Today's schedule (Tue Oct 20, IST)

Start: ~15:30. Feature freeze: 21:30. Submit: tonight.

| Time | Work | Done when |
|---|---|---|
| **15:30–16:15** | Create the new public repo (`yaadi`). **Start the model downloads first.** Install deps, load Gemma 4 (E2B while E4B downloads), transcribe one real voice note via Transformers. | **Gate 1 (16:15):** one clip transcribed on-device. If not, switch to E2B-only and drop anything that blocks it. |
| **16:15–18:00** | CLI end to end: ffmpeg → chunk → pass 1 → pass 2 → validate → date resolver → `.ics`. | `yaadi note.ogg` produces tasks.json + tasks.ics |
| **18:00–18:30** | Break. Record the 15 test notes while away from the code. | Notes + ground truth drafted |
| **18:30–20:30** | Web UI: upload + browser record, transcript, editable tasks, export. | Full flow works in the browser |
| **20:30–21:30** | Eval script, run E2B vs E4B, fix the single biggest failure pattern. | **Gate 2 (21:30):** numbers exist. Feature freeze. |
| **21:30–22:30** | Demo video with Wi-Fi off, screenshots, README, setup commands. | Repo is clean and runs from the README |
| **22:30–00:15** | Write the DEV post, embed numbers and video, publish. | Post live with `devchallenge` and `hf26challenge` tags |

**If the post is not done by 00:15:** stop, sleep, and publish tomorrow morning. Nothing in the build changes after 21:30, and the official cutoff is Oct 26 around 12:29 PM IST. That is the safety net, not the plan.

## 12. Risks and mitigations

| Risk | Impact | Mitigation |
|---|---|---|
| Large model downloads eat the afternoon | Lose 1–2 hours | Start downloads at minute 0; develop on E2B first |
| GGUF runtimes lack working audio | Easiest runtime unavailable | Transformers is the default; no time spent on llama.cpp unless a 10-minute test works |
| E4B too slow or out of memory on 6 GB | Demo lag | 4-bit, short context, offload; ship on E2B if needed and report it honestly |
| Poor Marathi / code-mixed ASR | Weak headline numbers | Try language values; report per-language results; state limits plainly |
| 30 s limit cuts sentences | Split or lost tasks | Pass 2 sees the full joined transcript |
| Invalid JSON | Crash | Pydantic + one retry |
| Wrong date resolution ("kal") | Trust loss | Reference time in prompt, `low_confidence` flag, user confirms in UI |
| Scope creep | Misses tonight | Hard freeze at 21:30; P1 only if ahead |
| Rule violation (old code, late commits) | Disqualification | New repo created today; credit all borrowed code; note any commits after the deadline |
| Name clash | Confusion | Quick GitHub/domain check for "Yaadi" before publishing; the name is trivially swappable |

## 13. Submission plan (DEV post)

Use the official Week 3 template. Sections:
1. **What I Built:** the effort it saves and who gets to be lazier.
2. **Demo:** video with Wi-Fi off, plus screenshots (a deployed link only if a .tech domain is actually used).
3. **Code:** GitHub repo embed.
4. **How I Built It:** pipeline diagram, Gemma 4 E4B/E2B, 30 s chunking, two-pass design, runtime choice.
5. **Why Does Open Innovation Matter?** concrete: offline, private audio never leaves the laptop, zero running cost, swapped E2B/E4B in one flag, honest comparison numbers.
6. **My Agent Session:** optional (DevRelay).
7. **The Lazy Payoff:** measured time-saved numbers.
8. **Prize Categories:** Best Use of Gemma (and .tech only if actually used).

Tags: `devchallenge`, `hf26challenge`. Writing quality is weighted most heavily, so protect the final 90 minutes for the post.

## 14. Repo structure

```
yaadi/
  README.md
  prd.md
  pyproject.toml
  yaadi/
    audio.py        # ffmpeg conversion, chunking
    model.py        # Gemma loading (Transformers, 4-bit)
    transcribe.py   # pass 1
    extract.py      # pass 2, schema, retry
    dates.py        # reference-time resolution
    export.py       # .ics / json
    cli.py
    server.py       # FastAPI
  web/index.html
  eval/
    notes/
    truth/
    run_eval.py
    results.md
```

## 15. Open questions (answer at the 16:15 gate)

- Does the processor expect 16 kHz mono, and does a 28 s clip decode cleanly?
- Best `{LANGUAGE}` value for code-mixed Hinglish in the ASR prompt?
- Does E4B 4-bit fit in 6 GB with a 750-token audio chunk plus the prompt?

## 16. Sources

- Hacktoberfest Week 3 "Slow and Steady" announcement: https://dev.to/devteam/join-the-hacktoberfest-open-source-ai-challenge-slow-and-steady-2850-in-prizes-across-21-3iee
- HF26 challenge hub (prompt, judging, categories, rules): https://dev.to/challenges/hf26
- Gemma audio understanding docs (30 s limit, 25 tokens/s, ASR prompt): https://ai.google.dev/gemma/docs/capabilities/audio
- Gemma 4 core docs (sizes, memory): https://ai.google.dev/gemma/docs/core
- Gemma 4 QAT announcement: https://blog.google/innovation-and-ai/technology/developers-tools/quantization-aware-training-gemma-4/
- Unsloth Gemma 4 run guide (audio limits, hardware): https://unsloth.ai/docs/models/gemma-4
- llama.cpp Gemma 4 support PR (initially no audio): https://github.com/ggml-org/llama.cpp/pull/21309
- Unsloth GGUF audio discussion: https://huggingface.co/unsloth/gemma-4-E2B-it-GGUF/discussions/1
