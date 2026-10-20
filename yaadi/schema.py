from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field


class Task(BaseModel):
    title: str
    due: str | None = None  # ISO 8601 with offset, e.g. 2026-10-21T10:00:00+05:30
    due_precision: Literal["datetime", "date", "none"] = "none"
    people: list[str] = Field(default_factory=list)
    source_quote: str = ""
    low_confidence: bool = False
    cue: str = Field(default="", exclude=True)  # model's short date/time words; used by dates.py, not exported
    done: bool = False  # UI state: ticked tasks are exported


class Extraction(BaseModel):
    language_detected: str = "unknown"
    tasks: list[Task] = Field(default_factory=list)


class Result(BaseModel):
    language_detected: str = "unknown"
    transcript: str = ""
    tasks: list[Task] = Field(default_factory=list)
    reference_time: str = ""
    timings: dict[str, float] = Field(default_factory=dict)
