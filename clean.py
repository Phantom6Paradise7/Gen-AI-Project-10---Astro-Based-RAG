import re
import unicodedata


def clean_pages(pages):
    chars_before = sum(len(p["text"]) for p in pages)
    counts = {
        "Header & Footer": 0,
        "Page Number": 0,
        "Duplicate Text": 0,
        "Text Normalization": 0,
        "Whitespace": 0,
    }
    cleaned = []
    seen_lines = set()

    for p in pages:
        text = p["text"]

        text, n_hf = re.subn(r"ASTROLOGY,?\s*STARTUP CONCEPT,?\s*/\s*DEC\s*2026", "", text, flags=re.IGNORECASE)
        counts["Header & Footer"] += n_hf

        text, n_pg = re.subn(r"\b\d{2}\s*/\s*10\b", "", text)
        counts["Page Number"] += n_pg

        unique_lines = []
        for raw_line in text.splitlines():
            key = re.sub(r"\s+", " ", raw_line).strip()
            if not key:
                continue
            if len(key) > 20 and key.lower() in seen_lines:
                counts["Duplicate Text"] += 1
                continue
            seen_lines.add(key.lower())
            unique_lines.append(raw_line)
        text = "\n".join(unique_lines)

        norm_text = unicodedata.normalize("NFKC", text)
        n_norm = 1 if norm_text != text else 0
        text = norm_text
        text, n1 = re.subn(r"\bAl\b", "AI", text)
        text, n2 = re.subn(r"turn[şs]", "turns", text)
        text, n3 = re.subn(r"Q&As?;", lambda m: m.group(0)[:-1], text)
        text, n4 = re.subn(r"[•☑Π■◆►>|=~`^°¢_]+", " ", text)
        counts["Text Normalization"] += n_norm + n1 + n2 + n3 + n4

        text, n5 = re.subn(r"(\w+)-\s*\n\s*(\w+)", r"\1\2", text)
        text, n6 = re.subn(r"\s+", " ", text)
        counts["Whitespace"] += n5 + n6
        text = text.strip()

        cleaned.append({"page": p["page"], "text": text})

    chars_after = sum(len(p["text"]) for p in cleaned)
    methods_report = [
        ("Whitespace", "Rejoined hyphenated line breaks and collapsed redundant spaces", counts["Whitespace"]),
        ("Header & Footer", "Removed repeating slide deck footers", counts["Header & Footer"]),
        ("Page Number", "Removed 01/10-10/10 and spaced 01 / 10-10 / 10 page counters", counts["Page Number"]),
        ("Duplicate Text", "Deduplicated repeated lines across extracted pages", counts["Duplicate Text"]),
        ("Text Normalization", "Unicode NFKC, fixed OCR misreads ('Al'->'AI'), stripped symbols", counts["Text Normalization"]),
    ]

    sample_page = 2 if len(pages) >= 2 else 1
    before_sample = pages[sample_page - 1]["text"][:300].replace("\n", " ")
    after_sample = cleaned[sample_page - 1]["text"][:300]

    return cleaned, {
        "chars_before": chars_before,
        "chars_after": chars_after,
        "methods": methods_report,
        "sample_page": sample_page,
        "before_sample": before_sample,
        "after_sample": after_sample,
    }
