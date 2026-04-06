import argparse
import json
from pathlib import Path


from src.config import PATHS, ensure_dirs, check_backend
from src.eval.io_utils import load_prompts, load_retrieval_assets, write_meta
from src.eval.progress import ProgressBar
from src.eval.records import open_csv_writer
from src.eval.runner import run_once
from src.llm_client import _start_keepalive


def parse_args():
    ap = argparse.ArgumentParser(description="Run non-interactive latency eval for fri/cd/nltf")
    ap.add_argument("--prompts", required=True, help="Path to .txt or .jsonl prompt file")
    ap.add_argument("--prompt_set", default="set", help="Name stored in logs (e.g., baseline_short, gt_leading)")
    ap.add_argument("--modes", nargs="+", default=["fri", "cd", "nltf"], choices=["fri", "cd", "nltf"])
    ap.add_argument("--repeats", type=int, default=3, help="How many times to run each prompt per mode")
    ap.add_argument("--warmup", type=int, default=5, help="Warm-up runs per mode (phase=warmup)")
    ap.add_argument("--warmup_prompts", type=int, default=1, help="How many prompts to cycle through during warm-up")
    ap.add_argument("--no_keepalive", action="store_true", help="Do not start keepalive ping thread")
    ap.add_argument("--out_dir", default=str(PATHS.out_dir / "eval"), help="Output dir for logs")
    ap.add_argument("--tag", default="run", help="Filename tag")
    ap.add_argument("--print_output", action="store_true", help="Print table/LLM raw during runs")
    ap.add_argument("--no_progress", action="store_true", help="Disable progress bar")
    ap.add_argument("--progress_lines", action="store_true", help="Print each progress update on a new line")

    return ap.parse_args()


def _calc_total_runs(modes, prompts_len, repeats, warmup):
    per_mode = max(0, int(warmup)) + max(0, int(prompts_len)) * max(0, int(repeats))
    return max(0, int(per_mode)) * len(modes)


def _build_suffix(mode_tag, phase, pid, rep, res, pid_w, rep_w, phase_w, mode_w):
    base = (
        f"{mode_tag:<{mode_w}} "
        f"{phase:<{phase_w}} "
        f"pid={pid:>{pid_w}} "
        f"rep={rep:>{rep_w}}"
    )
    row = (res or {}).get("row")
    if not row:
        return base

    total_s = float(row["t_total_ms"]) / 1000.0
    json_tag = "OK" if int(row["json_ok"]) else "FAIL"
    emb_ms = float(row.get("t_embed_ms", 0))
    search_ms = float(row.get("t_search_ms", 0))
    gen_s = float(row["t_gen_ms"]) / 1000.0
    parse_ms = float(row.get("t_parse_ms", 0))
    ttft_ms = float(row.get("ttft_ms", 0))
    tpot_ms = float(row.get("tpot_ms", 0))
    out_tokens = int(row.get("out_tokens", 0))
    gpu_mem = int(row.get("gpu_mem_used_mb", 0))
    gpu_total = int(row.get("gpu_mem_total_mb", 0))
    gpu_util = int(row.get("gpu_util_pct", 0))
    cpu_util = int(row.get("cpu_util_pct", 0))
    ram_used = int(row.get("ram_used_mb", 0))
    ram_total = int(row.get("ram_total_mb", 0))

    stage = (res or {}).get("stage_timings", {})
    if stage.get("t_gen_a") is not None:
        a_s = float(stage["t_gen_a"])
        b_s = float(stage.get("t_gen_b", 0))
        r_s = float(stage.get("t_gen_repairs", 0))
        repairs = int((res or {}).get("repairs", 0))
        gen_part = f"a={a_s:.1f}s b={b_s:.1f}s"
        if repairs > 0:
            gen_part += f" repair={repairs}({r_s:.1f}s)"
    else:
        gen_part = f"gen={gen_s:.1f}s"

    return (
        f"{base} | {total_s:>5.1f}s {json_tag:<4} | "
        f"emb={emb_ms:.0f}ms search={search_ms:.0f}ms {gen_part} parse={parse_ms:.0f}ms"
        f" | ttft={ttft_ms:.0f}ms tpot={tpot_ms:.1f}ms tok={out_tokens}"
        f" | gpu={gpu_mem}/{gpu_total}MB {gpu_util}% cpu={cpu_util}% ram={ram_used}/{ram_total}MB"
    )


def main():
    args = parse_args()
    ensure_dirs()

    check_backend()
    print(f"[eval] tag={args.tag} prompt_set={args.prompt_set} modes={args.modes} repeats={args.repeats} warmup={args.warmup}")
    print(f"[eval] prompts={args.prompts} out_dir={args.out_dir}")

    prompts_path = Path(args.prompts)
    prompts = load_prompts(prompts_path)

    pid_w = max(2, max(len(str(p.get("id", ""))) for p in prompts))
    rep_w = max(1, len(str(args.repeats)))
    phase_w = max(len("warmup"), len("measure"))
    mode_w = max(len(f"{m}_extended") for m in args.modes)

    def _mode_tag(mode, schema_mode):
        sm = (schema_mode or "").strip()
        if not sm:
            return mode
        if sm in ("base", "extended"):
            return f"{mode}_{sm}"
        return sm

    if not prompts:
        raise SystemExit(f"No prompts found in: {prompts_path}")

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    csv_path = out_dir / f"{args.tag}_latency.csv"
    jsonl_path = out_dir / f"{args.tag}_answers.jsonl"
    meta_path = out_dir / f"{args.tag}_meta.json"

    chunks, index = load_retrieval_assets()

    if not args.no_keepalive:
        _start_keepalive()

    total = _calc_total_runs(args.modes, len(prompts), args.repeats, args.warmup)
    bar = ProgressBar(total, enabled=(not args.no_progress), line_mode=args.progress_lines)

    with open(csv_path, "w", newline="", encoding="utf-8") as f_csv, open(jsonl_path, "w", encoding="utf-8") as f_jsonl:
        writer = open_csv_writer(f_csv)

        for mode in args.modes:
            w = max(0, int(args.warmup))
            wp = max(1, min(int(args.warmup_prompts), len(prompts)))

            for i in range(w):
                item = prompts[i % wp]
                pid = str(item.get("id", ""))
                q = (item.get("prompt") or "").strip()

                if args.print_output:
                    bar.clear_line()

                res = run_once(
                    mode=mode, q=q, index=index, chunks=chunks,
                    prompt_set=args.prompt_set, prompt_id=pid, rep=i + 1,
                    answers_f=f_jsonl, csv_writer=writer,
                    print_output=args.print_output, phase="warmup",
                )
                row = (res or {}).get("row")
                schema_mode = str(row.get("schema_mode", "")) if row else ""
                mode_tag = _mode_tag(mode, schema_mode)

                suffix = _build_suffix(mode_tag, "warmup", pid, i + 1, res,
                                       pid_w, rep_w, phase_w, mode_w)
                bar.update(1, suffix=suffix)

            for item in prompts:
                pid = str(item.get("id", ""))
                q = (item.get("prompt") or "").strip()

                for rep in range(1, args.repeats + 1):
                    if args.print_output:
                        bar.clear_line()

                    res = run_once(
                        mode=mode, q=q, index=index, chunks=chunks,
                        prompt_set=args.prompt_set, prompt_id=pid, rep=rep,
                        answers_f=f_jsonl, csv_writer=writer,
                        print_output=args.print_output, phase="measure",
                    )
                    row = (res or {}).get("row")
                    schema_mode = str(row.get("schema_mode", "")) if row else ""
                    mode_tag = _mode_tag(mode, schema_mode)

                    suffix = _build_suffix(mode_tag, "measure", pid, rep, res,
                                           pid_w, rep_w, phase_w, mode_w)
                    bar.update(1, suffix=suffix)

    bar.close()

    write_meta(
        meta_path,
        tag=args.tag,
        prompt_set=args.prompt_set,
        prompts_file=prompts_path,
        modes=args.modes,
        repeats=args.repeats,
        warmup=args.warmup,
        warmup_prompts=args.warmup_prompts,
        keepalive_thread=(not args.no_keepalive),
    )

    print(f"Wrote: {csv_path}")
    print(f"Wrote: {jsonl_path}")
    print(f"Wrote: {meta_path}")


if __name__ == "__main__":
    main()