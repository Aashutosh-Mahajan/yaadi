"""Local FastAPI server: upload/record -> job -> reviewable tasks -> .ics / .json export."""
from __future__ import annotations

import os
import tempfile
import threading
import uuid
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse, JSONResponse, Response
from pydantic import BaseModel

from . import export, model, pipeline
from .schema import Task

WEB = Path(__file__).resolve().parent.parent / "web"
JOBS: dict[str, dict] = {}


def _warm():
    try:
        model.load()
    except Exception as e:  # surfaced via /api/health instead of crashing the server
        JOBS["_load_error"] = {"error": str(e)}


@asynccontextmanager
async def lifespan(_app: FastAPI):
    os.environ.setdefault("HF_HUB_OFFLINE", "1")  # inference never touches the network
    threading.Thread(target=_warm, daemon=True).start()
    yield


app = FastAPI(title="Yaadi", docs_url=None, redoc_url=None, lifespan=lifespan)


@app.get("/")
def index():
    return FileResponse(WEB / "index.html")


@app.get("/api/health")
def health():
    ready = model._state.get("model") is not None
    err = JOBS.get("_load_error", {}).get("error")
    return {"model": model.model_id(), "quant": os.environ.get("YAADI_QUANT", "4bit"),
            "ready": ready, "error": err, "offline": os.environ.get("HF_HUB_OFFLINE") == "1"}


def _worker(job_id: str, path: Path, lang: str | None):
    job = JOBS[job_id]
    try:
        job["result"] = pipeline.run(path, asr_lang=lang, progress=lambda m: job.update(stage=m)).model_dump()
        job["status"] = "done"
    except Exception as e:
        job.update(status="error", error=str(e))
    finally:
        path.unlink(missing_ok=True)


@app.post("/api/jobs")
async def create_job(file: UploadFile = File(...), lang: str | None = Form(None)):
    suffix = Path(file.filename or "note").suffix or ".webm"
    fd, tmp = tempfile.mkstemp(suffix=suffix, prefix="yaadi_")
    with os.fdopen(fd, "wb") as f:
        f.write(await file.read())
    job_id = uuid.uuid4().hex[:12]
    JOBS[job_id] = {"status": "running", "stage": "loading model"}
    threading.Thread(target=_worker, args=(job_id, Path(tmp), lang), daemon=True).start()
    return {"id": job_id}


@app.get("/api/jobs/{job_id}")
def get_job(job_id: str):
    job = JOBS.get(job_id)
    if job is None:
        raise HTTPException(404, "unknown job")
    return job


class Tasks(BaseModel):
    tasks: list[Task]


@app.post("/api/export/ics")
def export_ics(body: Tasks):
    return Response(export.to_ics(body.tasks), media_type="text/calendar",
                    headers={"Content-Disposition": 'attachment; filename="yaadi.ics"'})


@app.post("/api/export/json")
def export_json(body: Tasks):
    return JSONResponse([t.model_dump() for t in body.tasks],
                        headers={"Content-Disposition": 'attachment; filename="tasks.json"'})


@app.post("/api/export/md")
def export_md(body: Tasks):
    return Response(export.to_markdown(body.tasks), media_type="text/markdown",
                    headers={"Content-Disposition": 'attachment; filename="tasks.md"'})


def main():
    import argparse

    import uvicorn

    p = argparse.ArgumentParser(prog="yaadi-serve")
    p.add_argument("--model")
    p.add_argument("--quant", choices=["4bit", "8bit", "none"])
    p.add_argument("--port", type=int, default=8000)
    a = p.parse_args()
    if a.model:
        os.environ["YAADI_MODEL"] = a.model
    if a.quant:
        os.environ["YAADI_QUANT"] = a.quant
    uvicorn.run(app, host="127.0.0.1", port=a.port, log_level="warning")


if __name__ == "__main__":
    main()
