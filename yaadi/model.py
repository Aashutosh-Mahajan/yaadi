"""Gemma 4 loading (Transformers, optional 4-bit) and a single generate() helper."""
from __future__ import annotations

import os
import threading

import torch

DEFAULT_MODEL = "google/gemma-4-E4B-it"
_lock = threading.Lock()  # one GPU, one generation at a time
_state: dict = {}

PLE = "model.language_model.embed_tokens_per_layer"


HUGE_BYTES = 3 * 1024**3


def _skip_huge_tensors() -> None:
    """Stop transformers from reading tensors over 3 GB (only the per-layer embedding table).

    Its mmap read segfaults on Windows for E4B (5.6 GB). We load that table ourselves in _pin_ple_to_cpu, so the
    loader gets a zero-memory stand-in of the right shape, which it then discards as a size mismatch."""
    from transformers import core_model_loading as cml

    if getattr(cml, "_yaadi_patched", False):
        return
    orig = cml._materialize_copy

    def patched(tensor, device=None, dtype=None):
        try:
            shape = tuple(tensor.get_shape())
        except Exception:
            shape = ()
        if len(shape) == 2 and shape[0] * shape[1] * 2 > HUGE_BYTES:
            return torch.zeros(1, shape[1], dtype=torch.bfloat16).expand(*shape)
        return orig(tensor, device, dtype)

    cml._materialize_copy = patched
    cml._yaadi_patched = True


def _read_safetensor(path: str, key: str):
    """Read one bf16 tensor with plain file I/O. safetensors' mmap path segfaults on Windows when it is
    reached from a worker thread (the server loads the model off the main thread)."""
    import json
    import struct

    with open(path, "rb") as fh:
        (n,) = struct.unpack("<Q", fh.read(8))
        header = json.loads(fh.read(n))
        info = header.get(key)
        if info is None:
            return None
        if info["dtype"] != "BF16":
            raise RuntimeError(f"{key}: expected BF16, found {info['dtype']}")
        start, end = info["data_offsets"]
        out = torch.empty(info["shape"], dtype=torch.bfloat16)
        raw = out.view(-1).view(torch.uint8).numpy()
        fh.seek(8 + n + start)
        mv, pos, block = memoryview(raw), 0, 256 * 1024 * 1024
        while pos < end - start:
            got = fh.readinto(mv[pos:min(pos + block, end - start)])
            if not got:
                raise RuntimeError("unexpected end of file")
            pos += got
        return out


def _pin_ple_to_cpu(model, src: str) -> None:
    """Keep Gemma 4's per-layer embedding table (4.7 GB E2B, 5.6 GB E4B) in CPU RAM.

    It is a plain lookup, so it does not need the GPU. Letting transformers/accelerate place it either
    copies it to the GPU on every forward pass or needs a second RAM copy while loading, so we read it
    straight from the safetensors file ourselves and run only that lookup on the CPU."""
    import glob
    import os

    from huggingface_hub import snapshot_download

    emb = model.get_submodule(PLE)
    folder = src if os.path.isdir(src) else snapshot_download(src, local_files_only=True)
    weight = None
    for f in sorted(glob.glob(os.path.join(folder, "*.safetensors"))):
        weight = _read_safetensor(f, PLE + ".weight")
        if weight is not None:
            break
    if weight is None:
        raise RuntimeError(f"{PLE}.weight not found in {folder}")
    emb.weight = torch.nn.Parameter(weight, requires_grad=False)
    emb.num_embeddings = weight.shape[0]
    emb._buffers["embed_scale"] = emb._buffers["embed_scale"].cpu()
    orig = emb.forward
    emb.forward = lambda ids: orig(ids.cpu()).to("cuda:0")


def model_id() -> str:
    m = os.environ.get("YAADI_MODEL", DEFAULT_MODEL)
    return {"e2b": "google/gemma-4-E2B-it", "e4b": "google/gemma-4-E4B-it"}.get(m.lower(), m)


def load(mid: str | None = None, quant: str | None = None):
    """Load (once) and return (processor, model). quant: 4bit | 8bit | none."""
    mid = mid or model_id()
    quant = (quant or os.environ.get("YAADI_QUANT", "4bit")).lower()
    key = (mid, quant)
    if _state.get("key") == key:
        return _state["processor"], _state["model"]
    from transformers import AutoModelForMultimodalLM, AutoProcessor, BitsAndBytesConfig

    kwargs: dict = {"dtype": torch.bfloat16}
    if torch.cuda.is_available():
        # Gemma 4's per-layer embedding tables (4.7 GB in E2B) are plain lookups: keep them in CPU RAM so
        # the transformer layers and audio tower fit in 6 GB of VRAM.
        kwargs["device_map"] = {"": 0}
        # Keep the audio/vision encoders and head at full precision; quantize only the language model.
        skip = ["model.audio_tower", "model.embed_audio", "model.vision_tower", "model.embed_vision", "lm_head"]
        if quant == "4bit":
            kwargs["quantization_config"] = BitsAndBytesConfig(
                load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_compute_dtype=torch.bfloat16,
                bnb_4bit_use_double_quant=True, llm_int8_skip_modules=skip)
        elif quant == "8bit":
            kwargs["quantization_config"] = BitsAndBytesConfig(load_in_8bit=True, llm_int8_skip_modules=skip)
    from .prepare import prepared_dir

    src = str(prepared_dir(mid)) if (prepared_dir(mid) / "model.safetensors.index.json").exists() else mid
    processor = AutoProcessor.from_pretrained(src)
    if torch.cuda.is_available():
        # Load with a 1-row placeholder for the huge per-layer embedding table; _pin_ple_to_cpu fills in the real one.
        from transformers import AutoConfig

        cfg = AutoConfig.from_pretrained(src)
        cfg.get_text_config().vocab_size_per_layer_input = 1
        kwargs.update(config=cfg, ignore_mismatched_sizes=True)
    _skip_huge_tensors()
    model = AutoModelForMultimodalLM.from_pretrained(src, **kwargs).eval()
    if torch.cuda.is_available():
        _pin_ple_to_cpu(model, src)
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()  # report inference peak, not the transient weight-loading spike
    _state.update(key=key, processor=processor, model=model)
    return processor, model


def generate(messages: list[dict], max_new_tokens: int = 512, temperature: float = 0.0) -> str:
    """Run one chat turn. Audio items in `messages` must hold 16 kHz float32 arrays."""
    processor, model = load()
    with _lock:
        inputs = processor.apply_chat_template(
            messages, tokenize=True, return_dict=True, return_tensors="pt",
            add_generation_prompt=True, enable_thinking=False,
        ).to(model.device)
        n_in = inputs["input_ids"].shape[-1]
        gen_kw = dict(max_new_tokens=max_new_tokens)
        gen_kw.update(do_sample=True, temperature=temperature) if temperature > 0 else gen_kw.update(do_sample=False)
        with torch.inference_mode():
            out = model.generate(**inputs, **gen_kw)
        text = processor.decode(out[0][n_in:], skip_special_tokens=True)
    return text.strip()


def loaded() -> bool:
    return _state.get("model") is not None


def peak_vram_gb() -> float:
    return torch.cuda.max_memory_allocated() / 1e9 if torch.cuda.is_available() else 0.0
