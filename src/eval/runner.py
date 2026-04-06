import time

from src.config import RETR
from src.eval.metrics import raw_format_stats, post_norm_stats

from src.eval.records import (
    write_success_row,
    write_success_record,
)
from src.modes import run_nltf, run_single_stage
from src.retrieval import RetrieveFailed, retrieve


import psutil


_nvml_ok = False
try:
    import pynvml
    pynvml.nvmlInit()
    _nvml_ok = True
except Exception:
    pass


def _system_stats():
    stats = {
        "gpu_mem_used_mb": 0, "gpu_mem_total_mb": 0, "gpu_util_pct": 0,
        "cpu_util_pct": 0, "ram_used_mb": 0, "ram_total_mb": 0,
    }

    if _nvml_ok:
        try:
            h = pynvml.nvmlDeviceGetHandleByIndex(0)
            mem = pynvml.nvmlDeviceGetMemoryInfo(h)
            util = pynvml.nvmlDeviceGetUtilizationRates(h)
            stats["gpu_mem_used_mb"] = round(mem.used / 1024 / 1024)
            stats["gpu_mem_total_mb"] = round(mem.total / 1024 / 1024)
            stats["gpu_util_pct"] = util.gpu
        except Exception:
            pass

    try:
        stats["cpu_util_pct"] = round(psutil.cpu_percent(interval=None))
        ram = psutil.virtual_memory()
        stats["ram_used_mb"] = round(ram.used / 1024 / 1024)
        stats["ram_total_mb"] = round(ram.total / 1024 / 1024)
    except Exception:
        pass

    return stats


def run_once(
    *,
    mode,
    q,
    index,
    chunks,
    prompt_set,
    prompt_id,
    rep,
    answers_f,
    csv_writer,
    print_output=False,
    phase="measure",
):

    t0 = time.perf_counter()

    ctx = ""
    ctx_ids = []
    ctx_scores = []
    embed_attempts = 0
    embed_variant = "none"
    embed_fallback_used = 0
    t_embed = 0.0
    t_search = 0.0

    try:
        ctx, ctx_ids, ctx_scores, t_embed, t_search, embed_attempts, embed_variant, embed_fallback_used = retrieve(
            q, index, chunks, RETR.top_k
        )
    except RetrieveFailed as e:
        print(f"[run_once] Retrieval failed (pid={prompt_id} rep={rep}): {e}")
        return None

    ctx_chars_raw = len(ctx)

    if mode == "nltf":
        res = run_nltf(q, ctx, print_output=print_output)
    else:
        res = run_single_stage(mode, q, ctx, print_output=print_output)

    gpu = _system_stats()

    out = res["out"]
    out_nl = res.get("out_nl")
    zim = res.get("zim")
    zim_raw = res.get("zim_raw")
    schema_mode = res.get("schema_mode", "")
    repairs = int(res.get("repairs", 0))
    prompt_chars = int(res.get("prompt_chars", 0))

    t_prompt_build = float(res["timings"]["t_prompt_build"])
    t_gen = float(res["timings"]["t_gen"])
    t_parse = float(res["timings"]["t_parse"])
    t_render = float(res["timings"]["t_render"])

    streaming = res.get("streaming", {})
    ttft = float(streaming.get("ttft", 0))
    ttft_b = float(streaming.get("ttft_b", 0))
    out_tokens = int(streaming.get("out_tokens", 0))

    t_total = time.perf_counter() - t0

    row = write_success_row(
        csv_writer,
        phase=phase,
        prompt_set=prompt_set,
        prompt_id=prompt_id,
        rep=rep,
        mode=mode,
        q=q,
        ctx=ctx,
        ctx_chars_raw=ctx_chars_raw,
        out=out,
        schema_mode=schema_mode,
        zim=zim,
        zim_raw=zim_raw,
        repairs=repairs,
        embed_attempts=embed_attempts,
        embed_variant=embed_variant,
        embed_fallback_used=embed_fallback_used,
        t_embed=t_embed,
        t_search=t_search,
        t_prompt_build=t_prompt_build,
        t_gen=t_gen,
        t_parse=t_parse,
        t_render=t_render,
        t_total=t_total,
        prompt_chars=prompt_chars,
        ttft=ttft,
        ttft_b=ttft_b,
        out_tokens=out_tokens,
        gpu_mem_used_mb=gpu["gpu_mem_used_mb"],
        gpu_mem_total_mb=gpu["gpu_mem_total_mb"],
        gpu_util_pct=gpu["gpu_util_pct"],
        cpu_util_pct=gpu["cpu_util_pct"],
        ram_used_mb=gpu["ram_used_mb"],
        ram_total_mb=gpu["ram_total_mb"],
    )

    raw_stats = raw_format_stats(zim_raw)
    norm_stats = post_norm_stats(zim)

    write_success_record(
        answers_f,
        row=row,
        q=q,
        ctx_ids=ctx_ids or [],
        ctx_scores=ctx_scores or [],
        schema_mode=schema_mode,
        out=out,
        out_nl=out_nl,
        repairs=repairs,
        zim=zim,
        zim_raw=zim_raw,
        raw_stats=raw_stats,
        norm_stats=norm_stats,
        embed_attempts=embed_attempts,
        embed_variant=embed_variant,
        embed_fallback_used=embed_fallback_used,
        streaming=streaming,
    )

    return {
        "retrieve_ok": 1, "json_ok": 1 if zim else 0,
        "schema_mode": schema_mode, "row": row,
        "repairs": repairs,
        "stage_timings": {
            k: v for k, v in res.get("timings", {}).items()
            if k.startswith("t_gen_")
        },
    }