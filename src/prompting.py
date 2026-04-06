import copy
import re

from .config import ZIM_SCHEMA_EXTENDED, ZIM_SCHEMA_BASE, PROMPTS, ZIM_ROWS_MIN, ZIM_ROWS_MAX


def detect_wants_extended(q: str) -> bool:
    ql = (q or "").lower()

    if re.search(
        r"\b(\d+(?:\.\d+)?)\s*[-–—]?\s*(h|hr|hour|hours|min|mins|minute|minutes|minütig\w*|stunde|stunden|minuten)\b",
        ql,
    ):
        return True

    return any(k in ql for k in ["zeit", "dauer", "ablauf", "material"])


def extract_duration_minutes(q):
    ql = (q or "").lower()

    m = re.search(
        r"(\d+(?:\.\d+)?)\s*[-–—]?\s*(h|hr|hour|hours|stunde|stunden)\b", ql
    )
    if m:
        return int(float(m.group(1)) * 60)

    m = re.search(
        r"(\d+(?:\.\d+)?)\s*[-–—]?\s*(min|mins|minute|minutes|minütig\w*|minuten)\b", ql
    )
    if m:
        return int(float(m.group(1)))

    return None


def rows_for_duration(duration_min):
    if duration_min is None:
        return ZIM_ROWS_MIN
    if duration_min <= 60:
        return ZIM_ROWS_MIN
    elif duration_min <= 120:
        return min(ZIM_ROWS_MIN + 2, ZIM_ROWS_MAX)
    else:
        return ZIM_ROWS_MAX


def _override_schema(schema: dict, rows: int) -> dict:
    s = copy.deepcopy(schema)
    for prop in s.get("properties", {}).values():
        if prop.get("type") == "array":
            prop["minItems"] = rows
            prop["maxItems"] = rows
    return s


def _override_prompt(task: str, rows: int) -> str:
    task = re.sub(
        r"\d+\s+bis\s+\d+\s+Zeilen",
        f"genau {rows} Zeilen",
        task,
    )
    task = re.sub(
        r"Zwischen\s+\d+\s+und\s+\d+\s+Zeilen",
        f"Exakt {rows} Zeilen, nicht mehr, nicht weniger",
        task,
    )
    task = re.sub(
        r"zwischen\s+\d+\s+und\s+\d+\s+Einträge",
        f"exakt {rows} Einträge",
        task,
    )
    # Remove row guidance since we now have an exact count
    task = re.sub(
        r"- Zeilenanzahl passend zur Dauer wählen:.*?\n",
        "",
        task,
    )
    return task


def build_prompt_and_schema(q: str, ctx: str, mode: str):
    wants_extended = detect_wants_extended(q)
    schema = ZIM_SCHEMA_EXTENDED if wants_extended else ZIM_SCHEMA_BASE

    duration = extract_duration_minutes(q)
    rows = rows_for_duration(duration)

    schema = _override_schema(schema, rows)

    if mode == "cd":
        task = PROMPTS.task_cd_extended if wants_extended else PROMPTS.task_cd_base
    else:
        task = PROMPTS.task_fri_extended if wants_extended else PROMPTS.task_fri_base

    task = _override_prompt(task, rows)

    prompt = (
        f"Kontext:\n{ctx}\n\n"
        f"Aufgabe:\n{task}\n\n"
        f"Frage:\n{q}\n\n"
        f"Antwort:"
    )
    return wants_extended, schema, prompt


def build_prompts_nltf(q: str, ctx: str):
    wants_extended = detect_wants_extended(q)

    duration = extract_duration_minutes(q)
    rows = rows_for_duration(duration)

    if wants_extended:
        task1 = PROMPTS.task_nltf_1_extended
        task2 = PROMPTS.task_nltf_2_extended
    else:
        task1 = PROMPTS.task_nltf_1_base
        task2 = PROMPTS.task_nltf_2_base

    task1 = _override_prompt(task1, rows)

    prompt_stage1 = (
        f"Kontext:\n{ctx}\n\n"
        f"Aufgabe:\n{task1}\n\n"
        f"Frage:\n{q}\n\n"
        "Antwort:"
    )

    prompt_stage2_template = (
        f"{task2}\n\n"
        f"{PROMPTS.task_nltf_2_suffix}"
    )

    return wants_extended, prompt_stage1, prompt_stage2_template


def build_nltf_repair_prompt(nl_answer: str, bad_json: str, errors: list[str], wants_extended: bool):
    keys = "Zeit, Ziele, Inhalte, Methoden, Material" if wants_extended else "Ziele, Inhalte, Methoden"
    err_lines = "\n".join([f"- {e}" for e in (errors or ["Unknown error"])])
    return (
        "Repariere das JSON anhand der Fehlerliste.\n"
        f"Keys (exakt, keine Extras): {keys}\n"
        "Regeln:\n"
        "- Ausgabe: NUR JSON (keine Erklärungen, keine Code-Fences)\n"
        "- Alle Values sind Arrays\n"
        "- Alle Arrays haben exakt die gleiche Länge\n"
        "- Array-Länge entspricht der Anzahl der nummerierten Zeilen im Klartext\n"
        "- Keine leeren Strings\n"
        "- Zeit (falls vorhanden): Integer-Minuten\n\n"
        "Fehler:\n"
        f"{err_lines}\n\n"
        "Klartext-Antwort:\n"
        f"<<<{nl_answer}>>>\n\n"
        "Aktuelles (fehlerhaftes) JSON:\n"
        f"<<<{bad_json}>>>\n\n"
        "Gib NUR das reparierte JSON aus:"
    )