import re
import numpy as np
import json

ZIM_COLS = ["Ziele", "Inhalte", "Methoden", "Material", "Zeit"]
STR_COLS = ["Ziele", "Inhalte", "Methoden", "Material"]


def to_int(x) -> int:
    if x is None:
        return 0
    if isinstance(x, bool):
        return int(x)
    if isinstance(x, (int, np.integer)):
        return int(x)
    s = str(x).strip()
    return int(s) if s.isdigit() else 0


def as_int_strict(x):
    if isinstance(x, bool) or x is None:
        return None
    if isinstance(x, (int, np.integer)):
        return int(x)
    if isinstance(x, float) and float(x).is_integer():
        return int(x)
    s = str(x).strip()
    return int(s) if re.fullmatch(r"\d+", s) else None


def parse_json(text: str):
    def _strip_fences(s: str) -> str:
        s = (s or "").strip()
        s = re.sub(r"^```(json)?\s*", "", s, flags=re.I)
        s = re.sub(r"\s*```$", "", s, flags=re.S)
        return s.strip()

    def _extract_json_block(s: str) -> str:
        if not s:
            return s
        starts = [i for i in (s.find("{"), s.find("[")) if i != -1]
        if not starts:
            return s
        start = min(starts)
        end = max(s.rfind("}"), s.rfind("]"))
        return s[start:end + 1] if end > start else s[start:]

    s = _strip_fences(text)
    if not s:
        return None

    try:
        data = json.loads(s)
        if isinstance(data, dict):
            return data
    except Exception:
        pass

    block = _extract_json_block(s)
    if block and block != s:
        try:
            data = json.loads(block)
            if isinstance(data, dict):
                return data
        except Exception:
            pass

    return None


def validate_zim_nltf(zim_raw, wants_extended: bool, max_rows: int | None = None):
    if not isinstance(zim_raw, dict):
        return ["JSON is not an object"]

    required = {"Ziele", "Inhalte", "Methoden"} | ({"Zeit", "Material"} if wants_extended else set())
    errs: list[str] = []

    extra = set(zim_raw.keys()) - required
    if extra:
        errs.append(f"Extra keys: {sorted(extra)}")

    missing = required - set(zim_raw.keys())
    if missing:
        errs.append(f"Missing keys: {sorted(missing)}")

    for k in required:
        if k in zim_raw and not isinstance(zim_raw[k], list):
            errs.append(f"Key '{k}' is not a list")

    lists = [zim_raw[k] for k in required if isinstance(zim_raw.get(k), list)]
    if not lists:
        errs.append("No list columns found")
        return errs

    lengths = [len(lst) for lst in lists]
    if len(set(lengths)) != 1:
        errs.append(f"Arrays have different lengths: {sorted(set(lengths))}")

    n = max(lengths)
    if n < 1:
        errs.append("No rows (array length is 0)")
        return errs

    if max_rows is not None and n > max_rows:
        errs.append(f"Too many rows: {n} > {max_rows}")

    n_check = min(lengths)
    for i in range(n_check):
        for k in required:
            if not isinstance(zim_raw.get(k), list):
                continue
            v = zim_raw[k][i]
            if k == "Zeit":
                if as_int_strict(v) is None:
                    errs.append(f"Zeit[{i}] is not an integer minute value")
            elif not ("" if v is None else str(v)).strip():
                errs.append(f"{k}[{i}] is empty")

    return errs


def normalize_zim(zim_raw, mode: str, wants_extended: bool, max_rows: int = 9, min_rows: int = 5):
    base_label = "extended" if wants_extended else "base"
    fallback_mode = {"fri": "fri_base", "nltf": f"nltf_{base_label}", "cd": base_label}.get(mode, base_label)

    if not isinstance(zim_raw, dict):
        return None, fallback_mode

    zim = dict(zim_raw)

    for k in STR_COLS:
        if isinstance(zim.get(k), list):
            zim[k] = [("" if not isinstance(v, str) else v.strip()) for v in zim[k]]

    if isinstance(zim.get("Zeit"), list):
        zim["Zeit"] = [to_int(v) for v in zim["Zeit"]]

    if mode != "nltf":
        for k in ZIM_COLS:
            if isinstance(zim.get(k), list):
                fill = 0 if k == "Zeit" else ""
                if len(zim[k]) < min_rows:
                    zim[k] = (zim[k] + [fill] * min_rows)[:min_rows]
                elif len(zim[k]) > max_rows:
                    zim[k] = zim[k][:max_rows]
    elif max_rows:
        for k in ZIM_COLS:
            if isinstance(zim.get(k), list) and len(zim[k]) > max_rows:
                zim[k] = zim[k][:max_rows]

    has_time = isinstance(zim.get("Zeit"), list)
    has_mat = isinstance(zim.get("Material"), list)

    if mode == "fri":
        schema_mode = "fri_extended" if (has_time or has_mat) else "fri_base"
    elif mode == "nltf":
        schema_mode = f"nltf_{base_label}"
    else:
        schema_mode = base_label

    return zim, schema_mode


def render_zim(zim, max_rows=None):
    import shutil
    import textwrap

    if not isinstance(zim, dict):
        return "Invalid data"

    keys = [k for k in ZIM_COLS if isinstance(zim.get(k), list)]
    if not keys:
        return "Invalid data"

    n = min(len(zim[k]) for k in keys)
    if isinstance(max_rows, int) and max_rows > 0:
        n = min(n, max_rows)

    term_cols = shutil.get_terminal_size(fallback=(120, 20)).columns
    overhead = 3 * len(keys) + 1
    avail = max(20, term_cols - overhead)

    widths = {}
    if "Zeit" in keys:
        widths["Zeit"] = max(4, min(6, avail))

    remaining = [k for k in keys if k not in widths]
    remaining_avail = max(10, avail - sum(widths.values()))
    base_w = max(12, remaining_avail // max(1, len(remaining)))
    for k in remaining:
        widths[k] = base_w

    leftover = max(0, avail - sum(widths[k] for k in keys))
    widths[keys[-1]] += leftover
    for k in keys:
        widths[k] = max(widths[k], len(k))

    def wrap_cell(s, w):
        s = ("" if s is None else str(s)).strip()
        return textwrap.wrap(s, width=w, break_long_words=True, break_on_hyphens=False) or [""] if s else [""]

    def line(parts):
        return "| " + " | ".join(parts[k].ljust(widths[k]) for k in keys) + " |"

    header = line({k: k for k in keys})
    sep = "|" + "|".join("-" * (widths[k] + 2) for k in keys) + "|"
    out_lines = [header, sep]

    for i in range(n):
        wrapped = {k: wrap_cell(zim[k][i], widths[k]) for k in keys}
        row_h = max(len(wrapped[k]) for k in keys)
        for r in range(row_h):
            parts = {k: (wrapped[k][r] if r < len(wrapped[k]) else "") for k in keys}
            out_lines.append(line(parts))

    return "\n".join(out_lines)


def json_default(o):
    try:
        if isinstance(o, (np.integer,)):
            return int(o)
        if isinstance(o, (np.floating,)):
            return float(o)
    except Exception:
        pass
    return str(o)