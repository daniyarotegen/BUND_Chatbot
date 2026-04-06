from __future__ import annotations

import time
from typing import Any, Dict, Optional

from src.config import FMT, PROMPTS, NLTF_MAX_ROWS, NLTF_MAX_REPAIRS, ZIM_ROWS_MAX, ZIM_ROWS_MIN
from src.llm_client import ask_llm
from src.prompting import build_prompts_nltf, build_nltf_repair_prompt, build_prompt_and_schema
from src.zim_parser import parse_json, validate_zim_nltf, normalize_zim, render_zim


def run_nltf(q: str, ctx: str, *, print_output: bool = False) -> Dict[str, Any]:
    out = ""
    out_nl: Optional[str] = None
    zim = None
    zim_raw = None
    schema_mode = ""
    repairs = 0

    t_pb_s = time.perf_counter()
    wants_extended, prompt1, prompt2_tmpl = build_prompts_nltf(q, ctx)

    fmt_opts = {
        "temperature": FMT.temperature,
        "top_p": FMT.top_p,
        "repeat_penalty": FMT.repeat_penalty,
        "num_predict": (1200 if wants_extended else max(700, FMT.num_predict)),
    }
    if getattr(FMT, "deterministic", False):
        fmt_opts["seed"] = getattr(FMT, "seed", 42)

    t_prompt_build = time.perf_counter() - t_pb_s

    t_gen_a_s = time.perf_counter()
    res_a = ask_llm(PROMPTS.system, prompt1, schema=None, print_stream=print_output)
    out_nl = res_a["text"]
    t_gen_a = time.perf_counter() - t_gen_a_s
    ttft_a = res_a["ttft"]
    tokens_a = res_a["token_count"]

    prompt2 = prompt2_tmpl.format(nl_answer=out_nl)
    t_gen_b_s = time.perf_counter()
    res_b = ask_llm(PROMPTS.system, prompt2, schema=None, opts_override=fmt_opts)
    out = res_b["text"]
    t_gen_b = time.perf_counter() - t_gen_b_s
    ttft_b = res_b["ttft"]
    tokens_b = res_b["token_count"]

    t_parse_acc = 0.0
    t_gen_repairs = 0.0
    tokens_repairs = 0

    def _parse_and_validate(_out: str):
        nonlocal t_parse_acc
        t_ps = time.perf_counter()
        _zim_raw = parse_json(_out)
        _errors = (
            validate_zim_nltf(_zim_raw, wants_extended, max_rows=NLTF_MAX_ROWS)
            if _zim_raw is not None
            else ["JSON parse failed"]
        )
        t_parse_acc += time.perf_counter() - t_ps
        return _zim_raw, _errors

    zim_raw, errors = _parse_and_validate(out)

    repairs = 0
    while errors and repairs < NLTF_MAX_REPAIRS:
        repairs += 1
        rep_prompt = build_nltf_repair_prompt(out_nl or "", out or "", errors, wants_extended)

        t_rs = time.perf_counter()
        res_r = ask_llm(PROMPTS.system, rep_prompt, schema=None, opts_override=fmt_opts)
        out = res_r["text"]
        t_gen_repairs += time.perf_counter() - t_rs
        tokens_repairs += res_r["token_count"]

        zim_raw, errors = _parse_and_validate(out)

    t_ns = time.perf_counter()
    zim, schema_mode = normalize_zim(zim_raw, "nltf", wants_extended, max_rows=ZIM_ROWS_MAX, min_rows=ZIM_ROWS_MIN)
    t_parse_acc += time.perf_counter() - t_ns

    t_render_s = time.perf_counter()
    rendered = render_zim(zim, max_rows=None) if zim else f"LLM Raw:\n{out}"
    t_render = time.perf_counter() - t_render_s

    if print_output:
        print("\n" + rendered + "\n")

    t_gen = t_gen_a + t_gen_b + t_gen_repairs
    total_tokens = tokens_a + tokens_b + tokens_repairs

    return {
        "wants_extended": wants_extended,
        "schema_mode": schema_mode,
        "out": out,
        "out_nl": out_nl,
        "zim": zim,
        "zim_raw": zim_raw,
        "repairs": repairs,
        "rendered": rendered,
        "prompt_chars": len(prompt1 or "") + len(prompt2 or ""),
        "timings": {
            "t_prompt_build": t_prompt_build,
            "t_gen": t_gen,
            "t_parse": t_parse_acc,
            "t_render": t_render,
            "t_gen_a": t_gen_a,
            "t_gen_b": t_gen_b,
            "t_gen_repairs": t_gen_repairs,
        },
        "streaming": {
            "ttft": ttft_a,
            "ttft_a": ttft_a,
            "ttft_b": ttft_b,
            "out_tokens": total_tokens,
            "out_tokens_a": tokens_a,
            "out_tokens_b": tokens_b,
            "out_tokens_repairs": tokens_repairs,
        },
    }


def run_single_stage(mode: str, q: str, ctx: str, *, print_output: bool = False) -> Dict[str, Any]:
    assert mode in ("cd", "fri")

    out = ""
    zim = None
    zim_raw = None
    schema_mode = ""
    wants_extended = False

    t_pb_s = time.perf_counter()
    wants_extended, schema, prompt = build_prompt_and_schema(q, ctx, mode)
    schema_to_use = schema if mode == "cd" else None
    t_prompt_build = time.perf_counter() - t_pb_s

    t_gen_s = time.perf_counter()
    res_llm = ask_llm(PROMPTS.system, prompt, schema=schema_to_use, print_stream=print_output)
    out = res_llm["text"]
    t_gen = time.perf_counter() - t_gen_s

    t_parse_s = time.perf_counter()
    zim_raw = parse_json(out)
    zim, schema_mode = normalize_zim(zim_raw, mode, wants_extended, max_rows=ZIM_ROWS_MAX, min_rows=ZIM_ROWS_MIN)
    t_parse = time.perf_counter() - t_parse_s

    t_render_s = time.perf_counter()
    rendered = render_zim(zim, max_rows=ZIM_ROWS_MAX) if zim else f"LLM Raw:\n{out}"
    t_render = time.perf_counter() - t_render_s

    if print_output:
        print("\n" + rendered + "\n")

    return {
        "wants_extended": wants_extended,
        "schema_mode": schema_mode,
        "out": out,
        "out_nl": None,
        "zim": zim,
        "zim_raw": zim_raw,
        "repairs": 0,
        "rendered": rendered,
        "prompt_chars": len(prompt or ""),
        "timings": {
            "t_prompt_build": t_prompt_build,
            "t_gen": t_gen,
            "t_parse": t_parse,
            "t_render": t_render,
        },
        "streaming": {
            "ttft": res_llm["ttft"],
            "out_tokens": res_llm["token_count"],
        },
    }