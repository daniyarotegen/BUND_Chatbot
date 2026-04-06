from ollama import chat
import sys
import threading
import time

from src.config import INF, MODELS, BACKEND, VLLM

CHAT_LOCK = threading.Lock()


def _ask_ollama(sys_msg, prompt, schema, opts, print_stream):
    kwargs = {
        "model": MODELS.generator,
        "messages": [
            {"role": "system", "content": sys_msg},
            {"role": "user", "content": prompt},
        ],
        "options": opts,
        "stream": True,
    }
    if schema:
        kwargs["format"] = schema

    with CHAT_LOCK:
        t_start = time.perf_counter()
        ttft = None
        token_count = 0
        chunks = []

        for chunk in chat(**kwargs):
            t_now = time.perf_counter()
            piece = chunk["message"]["content"]

            if ttft is None and piece:
                ttft = t_now - t_start

            if piece:
                token_count += 1
                chunks.append(piece)

                if print_stream:
                    sys.stdout.write(piece)
                    sys.stdout.flush()

        t_gen = time.perf_counter() - t_start

        if print_stream:
            sys.stdout.write("\n")
            sys.stdout.flush()

    text = "".join(chunks)
    return {
        "text": text,
        "ttft": ttft if ttft is not None else t_gen,
        "token_count": token_count,
        "t_gen": t_gen,
    }


def _ask_vllm(sys_msg, prompt, schema, opts, print_stream):
    from openai import OpenAI

    client = OpenAI(base_url=VLLM.base_url, api_key=VLLM.api_key)

    kwargs = {
        "model": MODELS.generator,
        "messages": [
            {"role": "system", "content": sys_msg},
            {"role": "user", "content": prompt},
        ],
        "temperature": opts.get("temperature", INF.temperature),
        "top_p": opts.get("top_p", INF.top_p),
        "max_tokens": opts.get("num_predict", INF.num_predict),
        "stream": True,
        "stream_options": {"include_usage": True},
    }

    seed = opts.get("seed")
    if seed is not None:
        kwargs["seed"] = seed

    if schema:
        kwargs["extra_body"] = {"structured_outputs": {"json": schema}}

    with CHAT_LOCK:
        t_start = time.perf_counter()
        ttft = None
        token_count = 0
        chunks = []

        for chunk in client.chat.completions.create(**kwargs):
            t_now = time.perf_counter()

            if not chunk.choices:
                continue

            delta = chunk.choices[0].delta
            piece = delta.content or ""

            if ttft is None and piece:
                ttft = t_now - t_start

            if piece:
                token_count += 1
                chunks.append(piece)

                if print_stream:
                    sys.stdout.write(piece)
                    sys.stdout.flush()

        t_gen = time.perf_counter() - t_start

        if print_stream:
            sys.stdout.write("\n")
            sys.stdout.flush()

    text = "".join(chunks)
    return {
        "text": text,
        "ttft": ttft if ttft is not None else t_gen,
        "token_count": token_count,
        "t_gen": t_gen,
    }


def ask_llm(sys_msg, prompt, schema=None, opts_override=None, print_stream=False):
    opts = {
        "temperature": INF.temperature,
        "top_p": INF.top_p,
        "repeat_penalty": INF.repeat_penalty,
        "num_predict": INF.num_predict,
        "keep_alive": INF.keep_alive,
    }
    if getattr(INF, "deterministic", False):
        opts["seed"] = INF.seed
    if isinstance(opts_override, dict):
        opts.update({k: v for k, v in opts_override.items() if v is not None})

    if BACKEND == "vllm":
        return _ask_vllm(sys_msg, prompt, schema, opts, print_stream)
    return _ask_ollama(sys_msg, prompt, schema, opts, print_stream)


def _start_keepalive():
    def loop():
        while True:
            time.sleep(INF.keepalive_ping_secs)
            try:
                if BACKEND == "vllm":
                    from openai import OpenAI
                    OpenAI(base_url=VLLM.base_url, api_key=VLLM.api_key).models.list()
                else:
                    with CHAT_LOCK:
                        chat(
                            model=MODELS.generator,
                            messages=[{"role": "user", "content": "ping"}],
                            options={"keep_alive": INF.keep_alive},
                        )
            except Exception:
                pass

    threading.Thread(target=loop, daemon=True).start()