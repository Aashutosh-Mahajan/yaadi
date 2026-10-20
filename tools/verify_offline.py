"""Prove the pipeline makes no network calls: run it with every non-loopback socket connection blocked.

    python tools/verify_offline.py eval/notes/hindi_01.ogg [e2b|e4b]
Exits 0 and prints the tasks if inference succeeds with networking disabled; exits 1 if anything tries to connect out.
"""
import os
import socket
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
os.environ["YAADI_MODEL"] = sys.argv[2] if len(sys.argv) > 2 else "e4b"
os.environ.pop("HF_HUB_OFFLINE", None)  # deliberately NOT set: the block below must be what keeps us offline

attempts = []
_real_connect = socket.socket.connect


def guarded(self, address):
    host = address[0] if isinstance(address, tuple) else str(address)
    if host not in ("127.0.0.1", "::1", "localhost"):
        attempts.append(address)
        raise OSError(f"network blocked by verify_offline.py: {address}")
    return _real_connect(self, address)


socket.socket.connect = guarded
socket.getaddrinfo = lambda *a, **k: (_ for _ in ()).throw(OSError("DNS blocked by verify_offline.py"))

import yaadi  # noqa: E402,F401
from yaadi import pipeline  # noqa: E402

res = pipeline.run(sys.argv[1], ref="2026-10-20T09:00:00+05:30")
print("transcript:", res.transcript)
for t in res.tasks:
    print(" -", t.title, t.due)
print("outbound connection attempts:", attempts or "none")
sys.exit(1 if attempts else 0)
