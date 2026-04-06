import time
import numpy as np
from sentence_transformers import SentenceTransformer
from src.config import BACKEND, MODELS, RETR, INF
import ollama as _ollama
_ollama_client = _ollama.Client(timeout=60)


class RetrieveFailed(Exception):
    def __init__(self, msg, attempts=0, variant="none", fallback_used=0):
        super().__init__(msg)
        self.stats = (attempts, variant, fallback_used)


def _embed_ollama(q):
    prompt = (q or "").strip()
    r = _ollama_client.embeddings(
        model=MODELS.embedding_ollama,
        prompt=prompt,
        options={"keep_alive": INF.keep_alive},
    )
    v = np.array(r["embedding"], dtype="float32")
    if not np.isfinite(v).all():
        raise RetrieveFailed("Non-finite embedding", 1, "orig", 0)
    return v, 1, "orig", 0

_st_model = None


def _get_st_model():
    global _st_model
    if _st_model is None:

        _st_model = SentenceTransformer(MODELS.embedding)
    return _st_model


def _embed_st(q):
    try:
        model = _get_st_model()
        v = model.encode(q, normalize_embeddings=False, convert_to_numpy=True).astype("float32")
        if not np.isfinite(v).all():
            raise ValueError("Non-finite embedding values")
        return v, 1, "sentence-transformers", 0
    except Exception as e:
        raise RetrieveFailed(str(e), attempts=1, variant="sentence-transformers", fallback_used=0)


def retrieve(q, index, chunks, k):
    t0 = time.perf_counter()

    if BACKEND == "vllm":
        qv, attempts, embed_variant, fallback_used = _embed_st(q)
    else:
        qv, attempts, embed_variant, fallback_used = _embed_ollama(q)

    t_embed = time.perf_counter() - t0

    if RETR.normalize:
        qv /= (np.linalg.norm(qv) + 1e-8)

    t1 = time.perf_counter()
    D, I = index.search(qv.reshape(1, -1), k)
    t_search = time.perf_counter() - t1

    ids    = [int(i)      for i in I[0]              if i >= 0]
    scores = [float(D[0][j]) for j, i in enumerate(I[0]) if i >= 0]

    ctx_parts = []
    total = 0
    sep = "\n\n---\n\n"

    for idx in ids:
        piece = (chunks[idx] or "").strip()
        if not piece:
            continue

        add = (len(sep) if ctx_parts else 0) + len(piece)

        if getattr(RETR, "max_ctx_chars", 0) and total + add > RETR.max_ctx_chars:
            if not ctx_parts:
                ctx_parts.append(piece[: RETR.max_ctx_chars])
            break

        if ctx_parts:
            total += len(sep)
        ctx_parts.append(piece)
        total += len(piece)

    ctx = sep.join(ctx_parts)
    return ctx, ids, scores, t_embed, t_search, attempts, embed_variant, fallback_used