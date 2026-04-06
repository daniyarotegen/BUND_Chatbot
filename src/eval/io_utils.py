import json
from pathlib import Path

import faiss

from src.config import PATHS, RETR, MODELS, CHUNK, INF, FMT


def load_prompts(path):
    items = []

    if path.suffix.lower() == ".jsonl":
        for i, line in enumerate(path.read_text("utf-8").splitlines(), start=1):
            line = line.strip()
            if not line:
                continue
            obj = json.loads(line)
            pid = str(obj.get("id", i))
            p = (obj.get("prompt") or obj.get("q") or "").strip()
            if not p:
                continue
            obj["id"] = pid
            obj["prompt"] = p
            items.append(obj)
        return items

    n = 0
    for line in path.read_text("utf-8").splitlines():
        s = line.strip()
        if not s or s.startswith("#"):
            continue
        n += 1
        items.append({"id": str(n), "prompt": s})
    return items


def load_retrieval_assets():
    chunks = json.loads(PATHS.chunks_json.read_text("utf-8"))
    index = faiss.read_index(str(PATHS.faiss_index))
    return chunks, index


def write_meta(path, *, tag, prompt_set, prompts_file, modes,
               repeats, warmup, warmup_prompts, keepalive_thread):
    import os
    meta = {
        "tag": tag,
        "prompt_set": prompt_set,
        "prompts_file": str(prompts_file),
        "modes": modes,
        "repeats": repeats,
        "warmup": warmup,
        "warmup_prompts": warmup_prompts,
        "keepalive_thread": bool(keepalive_thread),
        "backend": os.getenv("BACKEND", "ollama"),
        "models": {
            "generator": getattr(MODELS, "generator", None),
            "embedding": getattr(MODELS, "embedding", None),
            "embedding_ollama": getattr(MODELS, "embedding_ollama", None),
        },
        "inference": {
            "temperature": getattr(INF, "temperature", None),
            "top_p": getattr(INF, "top_p", None),
            "repeat_penalty": getattr(INF, "repeat_penalty", getattr(INF, "repetition_penalty", None)),
            "num_predict": getattr(INF, "num_predict", getattr(INF, "max_tokens", None)),
            "seed": getattr(INF, "seed", None),
            "deterministic": getattr(INF, "deterministic", None),
        },
        "fmt": {
            "temperature": getattr(FMT, "temperature", None),
            "repeat_penalty": getattr(FMT, "repeat_penalty", getattr(FMT, "repetition_penalty", None)),
            "num_predict": getattr(FMT, "num_predict", getattr(FMT, "max_tokens", None)),
        },
        "chunking": {
            "size": getattr(CHUNK, "size", None),
            "overlap": getattr(CHUNK, "overlap", None),
            "min_chars": getattr(CHUNK, "min_chars", None),
        },
        "retrieval": {
            "top_k": getattr(RETR, "top_k", None),
            "max_ctx_chars": getattr(RETR, "max_ctx_chars", None),
        },
    }
    path.write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")