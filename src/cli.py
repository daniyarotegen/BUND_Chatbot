import json
import time
import argparse
import os

from src.config import ensure_dirs, PATHS, RETR
from src.modes import run_nltf, run_single_stage
from src.llm_client import _start_keepalive
from src.eval.io_utils import load_retrieval_assets
from src.retrieval import retrieve, RetrieveFailed


def parse_args():
    ap = argparse.ArgumentParser(description="RAG CLI")
    ap.add_argument("--mode", choices=["fri", "cd", "nltf"], default=os.getenv("MODE", "cd"),
                    help="fri = Format-Restricting Instructions, cd = Constrained Decoding, nltf = Natural Language to Format")
    return ap.parse_args()


def load_meta():
    if PATHS.meta_json.exists():
        return json.loads(PATHS.meta_json.read_text("utf-8"))
    return None


def source_filenames(ctx_ids, meta):
    if not meta or not ctx_ids:
        return []
    seen = set()
    names = []
    for cid in ctx_ids:
        if 0 <= cid < len(meta):
            name = meta[cid].get("doc_id", "")
            if name and name not in seen:
                seen.add(name)
                names.append(name)
    return names


def main(mode):
    ensure_dirs()

    chunks, index = load_retrieval_assets()
    meta = load_meta()

    _start_keepalive()

    print(f"\nReady. Type 'exit' to quit.\nMode: {mode}\n")

    while True:
        q = input(">: ").strip()
        if not q:
            continue
        if q.lower() in {"exit", "quit"}:
            break

        t0 = time.perf_counter()

        try:
            ctx, ctx_ids, ctx_scores, *_ = retrieve(q, index, chunks, RETR.top_k)
        except RetrieveFailed as e:
            print(f"(Retrieval failed: {e})\n")
            continue

        res = run_nltf(q, ctx, print_output=True) if mode == "nltf" \
            else run_single_stage(mode, q, ctx, print_output=True)

        sources = source_filenames(ctx_ids, meta)
        if sources:
            print("Sources:")
            for name in sources:
                print(f"  - {name}")

        elapsed = time.perf_counter() - t0
        print(f"Generated in {elapsed:.1f}s\n")


if __name__ == "__main__":
    args = parse_args()
    main(args.mode)