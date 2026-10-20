"""One-time re-shard of a Gemma 4 checkpoint for Windows.

Why: the stock single-file checkpoints (10 GB E2B, 16 GB E4B) are read through memory maps, and on Windows
with this torch/transformers stack that read segfaults for E4B. This copies the bytes with plain file I/O into
~1 GB shards, and writes the per-layer embedding table (5.6 GB, a CPU-side lookup) to its own file `ple.safetensors`
that is *not* in the shard index, so transformers never touches it and `yaadi.model` loads it directly.

    python -m yaadi.prepare e4b        # writes models/prepared/gemma-4-E4B-it/  (~16 GB, no RAM needed)
"""
from __future__ import annotations

import json
import os
import shutil
import struct
import sys
from pathlib import Path

SHARD_BYTES = 1 * 1024**3
PLE_KEY = "model.language_model.embed_tokens_per_layer.weight"
COPY_BLOCK = 64 * 1024 * 1024


def prepared_dir(mid: str) -> Path:
    return Path(os.environ["HF_HOME"]) / "prepared" / mid.split("/")[-1]


def _write_shard(dst: Path, src, data_start: int, items: list[tuple[str, dict]]) -> None:
    header, pos = {}, 0
    for key, info in items:
        n = info["data_offsets"][1] - info["data_offsets"][0]
        header[key] = {"dtype": info["dtype"], "shape": info["shape"], "data_offsets": [pos, pos + n]}
        pos += n
    raw = json.dumps(header, separators=(",", ":")).encode()
    raw += b" " * (-len(raw) % 8)
    with open(dst, "wb") as out:
        out.write(struct.pack("<Q", len(raw)))
        out.write(raw)
        for _, info in items:
            a, b = info["data_offsets"]
            src.seek(data_start + a)
            left = b - a
            while left:
                chunk = src.read(min(COPY_BLOCK, left))
                if not chunk:
                    raise RuntimeError("unexpected end of source file")
                out.write(chunk)
                left -= len(chunk)


def prepare(mid: str) -> Path:
    from huggingface_hub import snapshot_download

    snap = Path(snapshot_download(mid, local_files_only=True))
    out = prepared_dir(mid)
    if (out / "model.safetensors.index.json").exists() and (out / "ple.safetensors").exists():
        return out
    out.mkdir(parents=True, exist_ok=True)
    for f in snap.iterdir():
        if f.suffix != ".safetensors" and f.is_file():
            shutil.copy2(f, out / f.name)

    src_path = snap / "model.safetensors"
    weight_map, total, shard_no = {}, 0, 0
    with open(src_path, "rb") as src:
        (n,) = struct.unpack("<Q", src.read(8))
        header = json.loads(src.read(n))
        header.pop("__metadata__", None)
        data_start = 8 + n
        items = sorted(header.items(), key=lambda kv: kv[1]["data_offsets"][0])

        _write_shard(out / "ple.safetensors", src, data_start, [(PLE_KEY, header[PLE_KEY])])
        print(f"wrote ple.safetensors ({header[PLE_KEY]['shape']})", flush=True)

        groups, cur, size = [], [], 0
        for k, info in items:
            if k == PLE_KEY:
                continue
            nbytes = info["data_offsets"][1] - info["data_offsets"][0]
            if cur and size + nbytes > SHARD_BYTES:
                groups.append(cur)
                cur, size = [], 0
            cur.append((k, info))
            size += nbytes
            total += nbytes
        if cur:
            groups.append(cur)
        for g in groups:
            shard_no += 1
            name = f"model-{shard_no:05d}-of-{len(groups):05d}.safetensors"
            _write_shard(out / name, src, data_start, g)
            weight_map.update({k: name for k, _ in g})
            print(f"wrote {name} ({shard_no}/{len(groups)})", flush=True)
    (out / "model.safetensors.index.json").write_text(
        json.dumps({"metadata": {"total_size": total}, "weight_map": weight_map}), encoding="utf-8")
    return out


if __name__ == "__main__":
    import yaadi  # noqa: F401  (sets HF_HOME to the project's models/ folder)

    ids = {"e2b": "google/gemma-4-E2B-it", "e4b": "google/gemma-4-E4B-it"}
    print(prepare(ids.get(sys.argv[1].lower(), sys.argv[1]) if len(sys.argv) > 1 else ids["e4b"]))
