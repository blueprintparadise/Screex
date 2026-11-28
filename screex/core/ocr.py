from __future__ import annotations

import unicodedata

_engines: dict = {}


def _get_engine(lang=None, threads=2):
    """Return a cached RapidOCR engine for (lang, threads). ``threads`` sets onnxruntime's
    intra-op thread count (2 is ~3.85x faster than the library default on typical CPUs);
    ``threads=0`` uses the library default. ``lang`` is accepted for forward compatibility
    (RapidOCR's default models are multilingual)."""
    key = f"{lang or 'default'}:{threads}"
    engine = _engines.get(key)
    if engine is None:
        from rapidocr_onnxruntime import RapidOCR
        if threads:
            try:
                engine = RapidOCR(intra_op_num_threads=int(threads))
            except TypeError:
                engine = RapidOCR()
        else:
            engine = RapidOCR()
        _engines[key] = engine
    return engine


def extract_text_boxes(
    bgr,
    lang: str | None = None,
    threads: int = 2,
    diagnostics: list[str] | None = None,
) -> list:
    """Return on-screen text as ``[{"text": str, "box": [x, y, w, h]}, ...]`` in reading
    order (top->bottom, left->right). ``box`` is the integer bounding rectangle of the
    detected text region (pixels). The vertical bucket is scaled to the frame height so
    reading order is stable across resolutions."""
    engine = _get_engine(lang, threads)
    try:
        result, _ = engine(bgr)
    except Exception as exc:
        if diagnostics is not None:
            diagnostics.append(f"OCR failed: {type(exc).__name__}: {exc}")
        return []
    if not result:
        return []

    height = bgr.shape[0] if hasattr(bgr, "shape") else 0
    # ~1.5% of frame height per line bucket (min 1px); groups words on the same line.
    bucket = max(1.0, height * 0.015) if height else 10.0

    def sort_key(item):
        box = item[0]  # 4 corner points [[x,y],...]
        ys = [p[1] for p in box]
        xs = [p[0] for p in box]
        return (round(min(ys) / bucket), min(xs))

    ordered = sorted(result, key=sort_key)
    out = []
    for item in ordered:
        text = str(item[1]).strip()
        if not text:
            continue
        pts = item[0]
        xs = [float(p[0]) for p in pts]
        ys = [float(p[1]) for p in pts]
        x0, y0 = int(min(xs)), int(min(ys))
        w, h = int(max(xs) - min(xs)), int(max(ys) - min(ys))
        out.append({"text": text, "box": [x0, y0, max(0, w), max(0, h)]})
    return out


def extract_text(
    bgr,
    lang: str | None = None,
    threads: int = 2,
    diagnostics: list[str] | None = None,
) -> list[str]:
    """Return on-screen text lines from a BGR frame, in reading order
    (top->bottom, left->right)."""
    return [
        d["text"]
        for d in extract_text_boxes(bgr, lang=lang, threads=threads, diagnostics=diagnostics)
    ]


def normalize_line(line: str) -> str:
    """Return case-folded Unicode words, keeping marks attached to their letters."""
    words = []
    word: list[str] = []
    for char in unicodedata.normalize("NFC", line.casefold()):
        if char.isalnum() or (word and unicodedata.category(char).startswith("M")):
            word.append(char)
        elif word:
            words.append("".join(word))
            word.clear()
    if word:
        words.append("".join(word))
    return " ".join(words)


def text_diff(prev_lines: list[str], cur_lines: list[str]) -> tuple[list[str], list[str]]:
    """Return (added, removed): lines present in cur but not prev, and vice versa.

    Comparison is on a normalized form so minor OCR noise (stray glyphs, casing,
    punctuation) does not spuriously flip a line into both added and removed. Original
    line text and order are preserved in the output, and duplicate lines are matched by
    count rather than collapsed."""
    from collections import Counter

    prev_norm = Counter(normalize_line(line) for line in prev_lines if normalize_line(line))
    cur_norm = Counter(normalize_line(line) for line in cur_lines if normalize_line(line))

    added: list[str] = []
    seen: Counter[str] = Counter()
    for line in cur_lines:
        n = normalize_line(line)
        if not n:
            continue
        seen[n] += 1
        if seen[n] > prev_norm.get(n, 0):
            added.append(line)

    removed: list[str] = []
    seen = Counter()
    for line in prev_lines:
        n = normalize_line(line)
        if not n:
            continue
        seen[n] += 1
        if seen[n] > cur_norm.get(n, 0):
            removed.append(line)

    return added, removed


def text_similarity(a_lines, b_lines) -> float:
    """Jaccard similarity (0..1) of two OCR line sets using normalized lines.
    Two empty texts are considered identical (1.0)."""
    a = {normalize_line(x) for x in a_lines if normalize_line(x)}
    b = {normalize_line(x) for x in b_lines if normalize_line(x)}
    if not a and not b:
        return 1.0
    if not a or not b:
        return 0.0
    inter = len(a & b)
    union = len(a | b)
    return inter / union if union else 1.0
