import re, json, fitz
import pandas as pd
from src.config import PATHS, CHUNK, ensure_dirs
from docx import Document
from docx.document import Document as _Document
from docx.oxml.text.paragraph import CT_P
from docx.oxml.table import CT_Tbl
from docx.table import Table
from docx.text.paragraph import Paragraph
from odf.opendocument import load
from odf.text import P
from odf.table import Table as OdfTable, TableRow, TableCell


def extract_pdf(path):
    with fitz.open(path) as doc:
        return "\n".join(page.get_text("text") for page in doc)


def extract_docx(path):
    doc = Document(path)
    parts = []

    parent_elm = doc.element.body
    for child in parent_elm.iterchildren():
        if isinstance(child, CT_P):
            text = Paragraph(child, doc).text.strip()
            if text:
                parts.append(text)
        elif isinstance(child, CT_Tbl):
            for row in Table(child, doc).rows:
                line = " | ".join(c.text.strip().replace("\n", " ") for c in row.cells)
                if line.replace("|", "").strip():
                    parts.append(line)

    return "\n\n".join(parts)


def extract_odt(path):
    doc = load(str(path))
    parts, seen = [], set()

    def _text(el):
        return "".join(n.data for n in el.childNodes if hasattr(n, "data")).strip()

    table_texts = set()
    for tbl in doc.getElementsByType(OdfTable):
        for row in tbl.getElementsByType(TableRow):
            for c in row.getElementsByType(TableCell):
                for p in c.getElementsByType(P):
                    t = _text(p)
                    if t:
                        table_texts.add(t)

    for p in doc.getElementsByType(P):
        t = _text(p)
        if t and t not in table_texts and t not in seen:
            parts.append(t)
            seen.add(t)

    for tbl in doc.getElementsByType(OdfTable):
        for row in tbl.getElementsByType(TableRow):
            cells = [" ".join(_text(p) for p in c.getElementsByType(P)).strip()
                     for c in row.getElementsByType(TableCell)]
            line = " | ".join(cells)
            if line.replace("|", "").strip() and line not in seen:
                parts.append(line)
                seen.add(line)

    return "\n\n".join(parts)


def _extract_sheet(path, engine):
    xls = pd.read_excel(path, sheet_name=None, engine=engine)
    parts = []
    for sheet, df in xls.items():
        if df.empty:
            continue
        df = df.dropna(how="all")
        rows = []
        for row in df.astype(object).values.tolist():
            cells = [("" if pd.isna(x) else str(x).strip()) for x in row]
            if any(cells):
                rows.append(" | ".join(cells))
        if rows:
            parts.append(f"# {sheet}\n" + "\n\n".join(rows))
    return "\n\n".join(parts)


def normalize_text(text):
    text = re.sub(r"[^\x09\x0A\x0D\x20-\x7E\u00A0-\uFFFF]", " ", text)
    text = re.sub(r"[ \t]+", " ", text.replace("\r\n", "\n").replace("\r", "\n"))
    return re.sub(r"\n{3,}", "\n\n", text).strip()


def chunk_text(text, size, min_chars, overlap=0):
    chunks = []
    paras = text.split("\n\n")
    buffer, buffer_len, buffer_start, current = [], 0, 0, 0
    buffer_para_offsets = []

    def flush_buffer():
        nonlocal buffer, buffer_len, buffer_start, buffer_para_offsets
        if buffer:
            chunk_str = "\n\n".join(buffer)
            if len(chunk_str) >= min_chars:
                chunks.append((buffer_start, buffer_start + len(chunk_str), chunk_str))

            if overlap > 0 and buffer:
                carry, carry_len = [], 0
                for p_text, p_off in reversed(list(zip(buffer, buffer_para_offsets))):
                    add = len(p_text) + (2 if carry else 0)
                    if carry_len + add > overlap:
                        break
                    carry.insert(0, p_text)
                    carry_len += add
                    new_start = p_off
                buffer = carry
                buffer_len = carry_len
                buffer_start = new_start if carry else current
                buffer_para_offsets = buffer_para_offsets[-len(carry):] if carry else []
            else:
                buffer, buffer_len = [], 0
                buffer_para_offsets = []

    for i, para in enumerate(paras):
        sep_len = 2 if i < len(paras) - 1 else 0

        if len(para) > size:
            flush_buffer()
            buffer, buffer_len, buffer_para_offsets = [], 0, []
            buffer_start = current
            j = 0
            while j < len(para):
                piece = para[j:j + size]
                if len(piece.strip()) >= min_chars:
                    chunks.append((current + j, current + j + len(piece), piece))
                j += max(1, size - overlap)
            current += len(para) + sep_len
            continue

        if buffer and (buffer_len + len(para) + sep_len > size):
            flush_buffer()

        if not buffer:
            buffer_start = current

        buffer_para_offsets.append(current)
        buffer.append(para)
        buffer_len += len(para) + sep_len
        current += len(para) + sep_len

    flush_buffer()
    return chunks


EXTRACTORS = {
    ".pdf": extract_pdf,
    ".docx": extract_docx,
    ".odt": extract_odt,
    ".txt": lambda p: p.read_text(encoding="utf-8", errors="ignore"),
    ".md": lambda p: p.read_text(encoding="utf-8", errors="ignore"),
    ".xlsx": lambda p: _extract_sheet(p, "openpyxl"),
    ".ods": lambda p: _extract_sheet(p, "odf"),
}


def main():
    ensure_dirs()
    all_chunks, meta = [], []
    files = sorted(f for ext in EXTRACTORS for f in PATHS.data_dir.rglob(f"*{ext}"))

    if not files:
        return print(f"No source files in {PATHS.data_dir}")

    print(f"Processing {len(files)} files...")
    for fp in files:
        try:
            clean = normalize_text(EXTRACTORS[fp.suffix.lower()](fp))
            if len(clean) < CHUNK.min_chars:
                continue

            spans = chunk_text(clean, CHUNK.size, CHUNK.min_chars, CHUNK.overlap)
            if not spans:
                continue

            for s, e, c in spans:
                all_chunks.append(c)
                meta.append({"doc_id": fp.name, "start": s, "end": e, "chars": len(c)})
            print(f"{fp.name}: {len(spans)} chunks")
        except Exception as e:
            print(f"Error {fp.name}: {e}")

    PATHS.chunks_json.write_text(json.dumps(all_chunks, ensure_ascii=False, indent=0), "utf-8")
    PATHS.meta_json.write_text(json.dumps(meta, ensure_ascii=False, indent=2), "utf-8")
    print(f"Saved {len(all_chunks)} chunks to {PATHS.chunks_json}")


if __name__ == "__main__":
    main()