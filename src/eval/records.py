import csv
import json

from src.eval.metrics import now_ts, lens, raw_format_stats, post_norm_stats
from src.zim_parser import json_default

CSV_FIELDS = [
    "ts", "phase", "prompt_set", "prompt_id", "rep", "mode",
    "retrieve_ok", "embed_error", "schema_mode",
    "q_len", "ctx_chars_raw", "ctx_chars", "prompt_chars", "out_chars", "out_lines", "out_tokens",
    "json_ok", "repairs",
    "rows_raw", "rows_raw_min", "empty_cells_raw", "missing_cells_raw", "empty_rate_raw",
    "empty_cells_norm", "total_cells_norm", "empty_rate_norm",
    "len_ziele", "len_inhalte", "len_methoden", "len_zeit", "len_material",
    "embed_attempts", "embed_variant", "embed_fallback_used",
    "t_embed_ms", "t_search_ms", "t_prompt_build_ms", "t_gen_ms",
    "t_parse_ms", "t_render_ms", "t_total_ms",
    "ttft_ms", "ttft_b_ms", "tpot_ms",
    "gpu_mem_used_mb", "gpu_mem_total_mb", "gpu_util_pct",
    "cpu_util_pct", "ram_used_mb", "ram_total_mb",
]


def open_csv_writer(f):
    writer = csv.DictWriter(f, fieldnames=CSV_FIELDS)
    writer.writeheader()
    return writer


def _base_row(*, phase, prompt_set, prompt_id, rep, mode, q,
              embed_attempts, embed_variant, embed_fallback_used,
              t_embed, t_search, t_total):
    return {
        "ts": now_ts(), "phase": phase, "prompt_set": prompt_set,
        "prompt_id": prompt_id, "rep": rep, "mode": mode,
        "q_len": len(q),
        "embed_attempts": embed_attempts, "embed_variant": embed_variant,
        "embed_fallback_used": embed_fallback_used,
        "t_embed_ms": round(t_embed * 1000, 1),
        "t_search_ms": round(t_search * 1000, 1),
        "t_total_ms": round(t_total * 1000, 1),
    }


def write_success_row(csv_writer, **kw):
    lns = lens(kw.get("zim") or {})
    raw_stats = raw_format_stats(kw.get("zim_raw"))
    norm_stats = post_norm_stats(kw.get("zim"))
    out = kw.get("out") or ""

    out_tokens = int(kw.get("out_tokens", 0))
    ttft = float(kw.get("ttft", 0))
    ttft_b = float(kw.get("ttft_b", 0))
    t_gen = float(kw.get("t_gen", 0))

    prefill_total = ttft + ttft_b
    if out_tokens > 1 and t_gen > prefill_total:
        tpot = (t_gen - prefill_total) / (out_tokens - 1)
    else:
        tpot = 0.0

    row = {
        **_base_row(**{k: kw[k] for k in
                       ("phase", "prompt_set", "prompt_id", "rep", "mode", "q",
                        "embed_attempts", "embed_variant", "embed_fallback_used",
                        "t_embed", "t_search", "t_total")}),
        "retrieve_ok": 1, "embed_error": "",
        "schema_mode": kw.get("schema_mode", ""),
        "ctx_chars_raw": int(kw.get("ctx_chars_raw", len(kw.get("ctx") or ""))),
        "ctx_chars": len(kw.get("ctx") or ""),
        "prompt_chars": int(kw.get("prompt_chars", 0)),
        "out_chars": len(out), "out_lines": out.count("\n"),
        "out_tokens": out_tokens,
        "json_ok": 1 if kw.get("zim") else 0,
        "repairs": kw.get("repairs", 0) if kw["mode"] == "nltf" else 0,
        **raw_stats, **norm_stats, **lns,
        "t_prompt_build_ms": round(kw["t_prompt_build"] * 1000, 1),
        "t_gen_ms": round(kw["t_gen"] * 1000, 1),
        "t_parse_ms": round(kw["t_parse"] * 1000, 1),
        "t_render_ms": round(kw["t_render"] * 1000, 1),
        "ttft_ms": round(ttft * 1000, 1),
        "ttft_b_ms": round(ttft_b * 1000, 1),
        "tpot_ms": round(tpot * 1000, 2),
        "gpu_mem_used_mb": int(kw.get("gpu_mem_used_mb", 0)),
        "gpu_mem_total_mb": int(kw.get("gpu_mem_total_mb", 0)),
        "gpu_util_pct": int(kw.get("gpu_util_pct", 0)),
        "cpu_util_pct": int(kw.get("cpu_util_pct", 0)),
        "ram_used_mb": int(kw.get("ram_used_mb", 0)),
        "ram_total_mb": int(kw.get("ram_total_mb", 0)),
    }
    csv_writer.writerow(row)
    return row


def write_success_record(answers_f, *, row, q, ctx_ids,
                         ctx_scores, schema_mode, out, out_nl,
                         repairs, zim, zim_raw, raw_stats,
                         norm_stats=None,
                         embed_attempts, embed_variant, embed_fallback_used,
                         streaming=None):
    rec = {
        **{k: row[k] for k in ("ts", "phase", "prompt_set", "prompt_id", "rep", "mode")},
        "query": q,
        "ctx_ids": list(map(int, ctx_ids)) if ctx_ids else [],
        "ctx_scores": [float(x) for x in (ctx_scores or [])],
        "ctx_chars_raw": row["ctx_chars_raw"],
        "ctx_chars": row["ctx_chars"],
        "schema_mode": schema_mode,
        "out_raw": out, "out_nl": out_nl,
        "repairs": repairs if row["mode"] == "nltf" else 0,
        "raw_format": raw_stats, "norm_format": norm_stats or {}, "zim": zim,
        "timings_ms": {
            f"t_{k}": row[f"t_{k}_ms"]
            for k in ("embed", "search", "prompt_build", "gen", "parse", "render", "total")
        },
        "embed": {"attempts": embed_attempts, "variant": embed_variant, "fallback_used": embed_fallback_used},
        "streaming": {
            "ttft_ms": row.get("ttft_ms", 0),
            "ttft_b_ms": row.get("ttft_b_ms", 0),
            "tpot_ms": row.get("tpot_ms", 0),
            "out_tokens": row.get("out_tokens", 0),
            **(streaming or {}),
        },
        "gpu": {
            "mem_used_mb": row.get("gpu_mem_used_mb", 0),
            "mem_total_mb": row.get("gpu_mem_total_mb", 0),
            "util_pct": row.get("gpu_util_pct", 0),
        },
        "system": {
            "cpu_util_pct": row.get("cpu_util_pct", 0),
            "ram_used_mb": row.get("ram_used_mb", 0),
            "ram_total_mb": row.get("ram_total_mb", 0),
        },
    }
    answers_f.write(json.dumps(rec, ensure_ascii=False, default=json_default) + "\n")
    answers_f.flush()