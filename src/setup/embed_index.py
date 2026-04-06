import json, time, faiss, numpy as np, re
from pathlib import Path
from ollama import embeddings as ollama_embed
from src.config import PATHS, MODELS, RETR, INF, ensure_dirs

BAD_LOG = PATHS.out_dir / "bad_embed_chunks.jsonl"
BACKUP_CHUNKS = PATHS.out_dir / "chunks_full.json"
BACKUP_META = PATHS.out_dir / "chunks_meta_full.json"

def _sanitize_for_embed(s):
    s = (s or "").strip()
    if not s:
        return s
    s = re.sub(r"\s+", " ", s)
    s = s.replace("\u00A0", " ")
    return s.strip()

def safe_embed(text, max_tries=6):
    prompt = _sanitize_for_embed(text)
    if not prompt:
        return None, "empty after sanitization"

    try:
        r = ollama_embed(
            model=MODELS.embedding_ollama,
            prompt=prompt,
            options={"keep_alive": INF.keep_alive},
        )
        vec = np.array(r["embedding"], dtype="float32")
        if not np.isfinite(vec).all():
            return None, "non-finite embedding"
        if RETR.normalize:
            vec /= (np.linalg.norm(vec) + 1e-8)
        return vec, None
    except Exception as e:
        return None, str(e)

def main():
    ensure_dirs()
    if not PATHS.chunks_json.exists():
        return print("Missing chunks.json")

    chunks = json.loads(PATHS.chunks_json.read_text("utf-8"))
    meta = None
    if PATHS.meta_json.exists():
        meta = json.loads(PATHS.meta_json.read_text("utf-8"))

    if not chunks:
        return print("No chunks.")

    if not BACKUP_CHUNKS.exists():
        BACKUP_CHUNKS.write_text(json.dumps(chunks, ensure_ascii=False, indent=0), "utf-8")
    if meta and not BACKUP_META.exists():
        BACKUP_META.write_text(json.dumps(meta, ensure_ascii=False, indent=2), "utf-8")

    print(f"Embedding {len(chunks)} chunks with {MODELS.embedding_ollama}...")
    t0 = time.perf_counter()

    keep_chunks, keep_meta, vecs = [], [], []
    bad_count = 0

    BAD_LOG.parent.mkdir(parents=True, exist_ok=True)
    bad_f = open(BAD_LOG, "a", encoding="utf-8")

    for i, text in enumerate(chunks, 1):
        vec, err = safe_embed(text)
        if vec is None:
            bad_count += 1
            rec = {
                "i_1based": i,
                "i_0based": i - 1,
                "err": err,
                "snippet": (text or "")[:300],
                "meta": meta[i - 1] if meta and i - 1 < len(meta) else None,
            }
            bad_f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            if i % 50 == 0:
                bad_f.flush()
            continue

        vecs.append(vec)
        keep_chunks.append(text)
        if meta and i - 1 < len(meta):
            keep_meta.append(meta[i - 1])

        if i % 100 == 0:
            print(f"  … {i}/{len(chunks)} (kept={len(keep_chunks)}, bad={bad_count})")

    bad_f.close()

    if not vecs:
        return print("All embeddings failed. Check Ollama + model install.")

    embeddings = np.vstack(vecs)
    index = faiss.IndexFlatIP(embeddings.shape[1]) if RETR.normalize else faiss.IndexFlatL2(embeddings.shape[1])
    index.add(embeddings)
    faiss.write_index(index, str(PATHS.faiss_index))

    PATHS.chunks_json.write_text(json.dumps(keep_chunks, ensure_ascii=False, indent=0), "utf-8")
    if meta:
        PATHS.meta_json.write_text(json.dumps(keep_meta, ensure_ascii=False, indent=2), "utf-8")

    dt = time.perf_counter() - t0
    print(f"Saved index to {PATHS.faiss_index} in {dt:.2f}s")
    print(f"Kept {len(keep_chunks)} / {len(chunks)} chunks. Bad: {bad_count}.")
    if bad_count:
        print(f"Bad chunk log: {BAD_LOG}")

if __name__ == "__main__":
    main()