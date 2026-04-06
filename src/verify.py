import argparse, csv, json, os, re, time
from pathlib import Path
from collections import Counter

import faiss
import numpy as np
from ollama import embeddings as ollama_embed, chat

from src.config import PATHS, ensure_dirs, MODELS, RETR, INF

TOPN_EVIDENCE = int(os.getenv("VERIFIER_TOPN", "2"))
THRESH_LEX = float(os.getenv("VERIFIER_THRESH_LEX", "0.20"))
THRESH_SIM = float(os.getenv("VERIFIER_THRESH_SIM", "0.25"))
USE_JUDGE = os.getenv("VERIFIER_JUDGE", "0") == "1"

STOP = {
    "und", "oder", "der", "die", "das", "ein", "eine", "im", "in", "auf", "an", "am", "mit", "von",
    "für", "zu", "zum", "zur", "als", "ist", "sind", "werden", "wird", "dass", "den", "dem", "des",
    "bei", "aus", "über", "nach", "vor", "zwischen", "ohne", "nicht", "nur", "auch",
}


def toks(s):
    return [t for t in re.findall(r"[a-zäöüß]{4,}", (s or "").lower()) if t not in STOP]


def overlap_score(cell, chunk):
    ct = Counter(toks(cell))
    if not ct:
        return 0.0
    return sum((ct & Counter(toks(chunk))).values()) / max(1, sum(ct.values()))


def embed_text(text):
    text = (text or "").strip()
    if not text:
        return None

    text = text[:800]
    lower = text.lower()

    for prompt in (text, text + " ", lower, lower + " ", text[:400], lower[:400]):
        try:
            r = ollama_embed(model=MODELS.embedding_ollama, prompt=prompt, options={"keep_alive": INF.keep_alive})
            v = np.array(r["embedding"], dtype="float32")
            if not np.isfinite(v).all():
                time.sleep(0.2)
                continue
            if RETR.normalize:
                v /= (np.linalg.norm(v) + 1e-8)
            return v
        except Exception:
            time.sleep(0.2)
    return None


def chunk_vec(index, cid):
    v = np.array(index.reconstruct(int(cid)), dtype="float32")
    if RETR.normalize:
        v /= (np.linalg.norm(v) + 1e-8)
    return v


def sim_score(v_claim, v_chunk):
    return float(np.dot(v_claim, v_chunk)) if RETR.normalize else float(-np.linalg.norm(v_claim - v_chunk))


def pick_evidence_dense(cell, ctx_ids, faiss_index, topn=2):
    if not ctx_ids:
        return []
    v = embed_text(cell)
    if v is None:
        return []
    scored = []
    for cid in ctx_ids:
        try:
            scored.append((sim_score(v, chunk_vec(faiss_index, cid)), int(cid)))
        except Exception:
            continue
    scored.sort(reverse=True, key=lambda x: x[0])
    return scored[:topn]


def confidence_from(sim, lex, supported):
    if not supported:
        return 0.0
    return max(0.0, min(1.0, max((sim - THRESH_SIM) / (0.60 - THRESH_SIM + 1e-8), lex / THRESH_LEX)))


def judge_supported(cell, evidence_texts):
    ev = "\n\n---\n\n".join(evidence_texts[:TOPN_EVIDENCE])
    out = chat(
        model=MODELS.generator,
        messages=[
            {"role": "system", "content": "Du bist ein strenger Prüfer. Antworte NUR mit SUPPORTED oder NOT_SUPPORTED."},
            {"role": "user", "content": (
                "Aufgabe: Prüfe, ob die Aussage durch die Belege vollständig gedeckt ist.\n"
                "Regel: Wenn die Belege die Aussage nicht eindeutig stützen, antworte NOT_SUPPORTED.\n\n"
                f"Aussage:\n{cell}\n\nBelege:\n{ev}\n"
            )},
        ],
        options={
            "temperature": 0.0, "top_p": 1.0, "repeat_penalty": INF.repeat_penalty,
            "num_predict": 30, "keep_alive": INF.keep_alive,
            **({"seed": INF.seed} if INF.deterministic else {}),
        },
    )["message"]["content"]
    return "SUPPORTED" if (out or "").strip().upper().startswith("SUPPORTED") else "NOT_SUPPORTED"


def main():
    ap = argparse.ArgumentParser(description="Verify grounding of ZIM answers")
    ap.add_argument("--answers", required=True, help="Path to answers JSONL (CLI or eval output)")
    args = ap.parse_args()

    answers_path = Path(args.answers)
    if not answers_path.exists():
        raise SystemExit(f"File not found: {answers_path}")

    ensure_dirs()
    chunks = json.loads(PATHS.chunks_json.read_text("utf-8"))
    faiss_index = faiss.read_index(str(PATHS.faiss_index))

    out_dir = answers_path.parent
    stem = answers_path.stem.replace("_answers", "")
    out_csv = out_dir / f"{stem}_verification.csv"
    out_jsonl = out_dir / f"{stem}_verified.jsonl"

    with (open(out_csv, "w", encoding="utf-8", newline="") as fcsv,
          open(out_jsonl, "w", encoding="utf-8") as fjsonl,
          open(answers_path, "r", encoding="utf-8") as fin):

        w = csv.writer(fcsv)
        w.writerow(["ts", "q", "mode", "schema_mode", "cell_type", "row", "sim", "lex", "confidence", "evidence_ids", "supported", "judge"])

        for line in fin:
            rec = json.loads(line)
            zim = rec.get("zim") or {}
            q = rec.get("q") or rec.get("query") or ""
            ctx_ids = rec.get("ctx_ids") or []
            mode = rec.get("mode", "")
            schema_mode = rec.get("schema_mode", "")

            if not zim:
                continue

            ver = {k: [] for k in ["Ziele", "Inhalte", "Methoden"]}

            for cell_type in ver:
                for i, cell in enumerate(zim.get(cell_type) or []):
                    cell = "" if cell is None else str(cell).strip()

                    if not cell:
                        ver[cell_type].append({
                            "row": i, "sim": 0.0, "lex": 0.0,
                            "confidence": 0.0, "evidence_ids": [],
                            "supported": -1, "judge": "SKIPPED_EMPTY",
                        })
                        w.writerow([
                            time.strftime("%Y-%m-%d %H:%M:%S"), q, mode, schema_mode, cell_type, i,
                            "0.000", "0.000", "0.000",
                            json.dumps([]), -1, "SKIPPED_EMPTY",
                        ])
                        continue

                    dense_ev = pick_evidence_dense(cell, ctx_ids, faiss_index, topn=TOPN_EVIDENCE)
                    ev_ids = [cid for _, cid in dense_ev]
                    ev_texts = [chunks[cid] for cid in ev_ids if 0 <= cid < len(chunks)]

                    sim_best = float(dense_ev[0][0]) if dense_ev else 0.0
                    lex_best = max((overlap_score(cell, t) for t in ev_texts), default=0.0)

                    if USE_JUDGE and ev_texts and cell:
                        judge = judge_supported(cell, ev_texts)
                        supported = (judge == "SUPPORTED")
                    else:
                        judge = ""
                        supported = (sim_best >= THRESH_SIM) or (lex_best >= THRESH_LEX)

                    conf = confidence_from(sim_best, lex_best, supported)

                    ver[cell_type].append({
                        "row": i, "sim": round(sim_best, 3), "lex": round(lex_best, 3),
                        "confidence": round(conf, 3), "evidence_ids": ev_ids,
                        "supported": int(supported), "judge": judge,
                    })
                    w.writerow([
                        time.strftime("%Y-%m-%d %H:%M:%S"), q, mode, schema_mode, cell_type, i,
                        f"{sim_best:.3f}", f"{lex_best:.3f}", f"{conf:.3f}",
                        json.dumps(ev_ids), int(supported), judge,
                    ])

            rec2 = {**rec, "verification": {
                "method": "dense_similarity" + ("+judge" if USE_JUDGE else ""),
                "thresholds": {"sim": THRESH_SIM, "lex": THRESH_LEX},
                "topn": TOPN_EVIDENCE, "results": ver,
            }}
            fjsonl.write(json.dumps(rec2, ensure_ascii=False) + "\n")

    print(f"Wrote: {out_csv}")
    print(f"Wrote: {out_jsonl}")


if __name__ == "__main__":
    main()