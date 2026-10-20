"""Yaadi: offline voice note -> tasks + .ics, powered by Gemma 4."""
import os
from pathlib import Path

__version__ = "0.1.0"

# Keep model weights inside the project folder (same drive as the code), not in C:\Users\...
os.environ.setdefault("HF_HOME", str(Path(__file__).resolve().parent.parent / "models"))
