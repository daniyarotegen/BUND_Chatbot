import argparse
import json
import tempfile
import subprocess
import sys
from pathlib import Path


def filter_last_repeat(answers_path, out_path):
    best = {}
    with open(answers_path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            rec = json.loads(line)
            if rec.get("phase") != "measure":
                continue
            key = (rec.get("mode", ""), str(rec.get("prompt_id", "")))
            best[key] = rec

    with open(out_path, "w", encoding="utf-8") as f:
        for rec in best.values():
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")

    return len(best)


def main():
    ap = argparse.ArgumentParser(description="Run verification on all answer files in a folder")
    ap.add_argument("--folder", required=True, help="Folder containing *_answers.jsonl files")
    args = ap.parse_args()

    folder = Path(args.folder)
    if not folder.is_dir():
        raise SystemExit(f"Not a directory: {folder}")

    answer_files = sorted(folder.glob("*_answers.jsonl"))
    if not answer_files:
        raise SystemExit(f"No *_answers.jsonl files found in {folder}")

    print(f"Found {len(answer_files)} answer files in {folder}\n")

    for af in answer_files:
        stem = af.stem.replace("_answers", "")
        filtered_path = folder / f"{stem}_last_rep.jsonl"

        n = filter_last_repeat(af, filtered_path)
        print(f"{'='*60}")
        print(f"File: {af.name}")
        print(f"Filtered to {n} records (last repeat per mode×prompt)")
        print(f"Running verification...")

        result = subprocess.run(
            [sys.executable, "-m", "src.verify", "--answers", str(filtered_path)],
            capture_output=True, text=True,
        )

        if result.stdout:
            print(result.stdout)
        if result.returncode != 0:
            print(f"  ERROR (exit {result.returncode}):")
            if result.stderr:
                print(f"  {result.stderr[:500]}")
        print()

    print("Done.")


if __name__ == "__main__":
    main()