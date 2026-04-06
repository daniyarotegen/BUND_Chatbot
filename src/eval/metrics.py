import time


def now_ts():
    return time.strftime("%Y-%m-%d %H:%M:%S")


def lens(zim):
    def ln(k):
        v = zim.get(k)
        return len(v) if isinstance(v, list) else 0

    return {
        "len_ziele": ln("Ziele"),
        "len_inhalte": ln("Inhalte"),
        "len_methoden": ln("Methoden"),
        "len_zeit": ln("Zeit"),
        "len_material": ln("Material"),
    }


def raw_format_stats(zim_raw):
    if not isinstance(zim_raw, dict):
        return {"rows_raw": 0, "rows_raw_min": 0, "empty_cells_raw": 0, "missing_cells_raw": 0, "empty_rate_raw": 0.0}

    keys = [k for k in ("Zeit", "Ziele", "Inhalte", "Methoden", "Material") if isinstance(zim_raw.get(k), list)]
    if not keys:
        return {"rows_raw": 0, "rows_raw_min": 0, "empty_cells_raw": 0, "missing_cells_raw": 0, "empty_rate_raw": 0.0}

    col_lengths = [len(zim_raw.get(k) or []) for k in keys]
    rows_raw = max(col_lengths)
    rows_raw_min = min(col_lengths)

    empty = 0
    missing = 0
    total = rows_raw * len(keys)

    for k in keys:
        arr = zim_raw.get(k) or []
        for v in arr:
            if v is None:
                empty += 1
            elif isinstance(v, str) and not v.strip():
                empty += 1
        missing += rows_raw - len(arr)

    empty_rate = (empty + missing) / total if total else 0.0
    return {
        "rows_raw": rows_raw,
        "rows_raw_min": rows_raw_min,
        "empty_cells_raw": empty,
        "missing_cells_raw": missing,
        "empty_rate_raw": round(empty_rate, 4),
    }


def post_norm_stats(zim):
    if not isinstance(zim, dict):
        return {"empty_cells_norm": 0, "total_cells_norm": 0, "empty_rate_norm": 0.0}

    keys = [k for k in ("Ziele", "Inhalte", "Methoden", "Material") if isinstance(zim.get(k), list)]
    if not keys:
        return {"empty_cells_norm": 0, "total_cells_norm": 0, "empty_rate_norm": 0.0}

    empty = 0
    total = 0
    for k in keys:
        for v in (zim.get(k) or []):
            total += 1
            if v is None:
                empty += 1
            elif isinstance(v, str) and not v.strip():
                empty += 1

    return {
        "empty_cells_norm": empty,
        "total_cells_norm": total,
        "empty_rate_norm": round(empty / total, 4) if total else 0.0,
    }