"""Offline step: turn the raw data into a searchable index.

    CSV  -> cleaned reports table (one row = one report = one search unit)
    PDFs -> page-aware text chunks with document key, PDF page number and section title
    both -> embedding vectors (multilingual model, local) saved as .npy

Run once:  python -m cirs_assistant.cli ingest
"""
import re

import numpy as np
import pandas as pd
from pypdf import PdfReader

from . import config
from .retrieval import embed_passages

# Section start pages (PDF page numbers, 1-based) taken from the documents' tables of
# contents and checked against the extracted text. A chunk gets the last section whose
# start page is <= its page. Hard-coded on purpose: transparent and easy to verify.
SECTIONS = {
    "WHO-MedSafety": [
        (1, "Front matter"),
        (5, "Abbreviations"),
        (6, "Preface"),
        (11, "Executive summary"),
        (12, "1. Introduction"),
        (13, "2. Medication factors"),
        (14, "2.1 Medications frequently considered as high-risk (high-alert)"),
        (18, "2.2 Other medications occasionally considered as high-risk"),
        (19, "2.3 Strategies to reduce harm from high-risk medications"),
        (21, "2.4 Potential actions to reduce medication-related harm due to medication factors"),
        (25, "3.1 Provider and patient factors: health care professionals"),
        (27, "3.2 Provider and patient factors: patients"),
        (28, "3.3 Strategies to reduce errors related to provider and patient factors"),
        (30, "4. Systems factors (4.1 influencing factors, 4.2 strategies)"),
        (32, "5. Implications for countries"),
        (33, "References"),
        (41, "Annex 1. Glossary"),
        (46, "Annexes 2-3"),
    ],
    "ICPS": [
        (1, "Front matter"),
        (3, "Executive Summary"),
        (5, "Chapter 1 - Background"),
        (7, "Chapter 2 - Conceptual Framework"),
        (14, "Chapter 3 - Key Concepts and Preferred Terms"),
        (25, "Chapter 4 - Practical Applications"),
        (26, "Acknowledgements"),
        (31, "Technical Annex 1 - Incident Type"),
        (47, "Technical Annex 1 - Patient Outcomes"),
        (48, "Technical Annex 1 - Patient Characteristics"),
        (49, "Technical Annex 1 - Incident Characteristics"),
        (90, "Technical Annex 1 - Contributing Factors/Hazards"),
        (96, "Technical Annex 1 - Mitigating Factors"),
        (97, "Technical Annex 1 - Detection"),
        (98, "Technical Annex 1 - Organizational Outcomes"),
        (99, "Technical Annex 1 - Ameliorating Actions"),
        (100, "Technical Annex 1 - Actions to Reduce Risk"),
        (101, "Technical Annex 2 - References and term definitions"),
    ],
}

SKIP_SECTIONS = {"References"}

# Repeated page furniture in the ICPS PDF that adds noise to every chunk.
_BOILERPLATE = [
    r"Page \d+ of \d+\s+January 2009",
    r"© WHO, 2009\.\s+All Rights Reserved\. WHO/IER/PSP/2010\.2",
    r"The International Classification for Patient Safety is not to be reproduced or published without the written consent of WHO\.",
    r"Please refer to the copyright notice \(http://www\.who\.int/about/copyright/en/\) for more information\.",
]


def section_for(doc: str, page: int) -> str:
    title = SECTIONS[doc][0][1]
    for start, name in SECTIONS[doc]:
        if page >= start:
            title = name
    return title


def _clean_text(text: str) -> str:
    for pat in _BOILERPLATE:
        text = re.sub(pat, " ", text)
    return re.sub(r"\s+", " ", text).strip()


def _normalise_severity(value) -> str | None:
    v = str(value).strip().upper() if pd.notna(value) else ""
    return v if v in {"I", "II", "III"} else None


def load_reports() -> pd.DataFrame:
    df = pd.read_csv(config.REPORTS_CSV, dtype=str, keep_default_na=False)
    df = df.rename(columns={
        "ID Meldung": "id",
        "Datum Eingang": "date_received",
        "Datum Meldung": "date_reported",
        "Ereignis": "event",
        "Massnahme getroffen": "measures_taken",
        "Massnahme geplant": "measures_planned",
        "Schweregrad": "severity",
    })
    for col in df.columns:
        df[col] = df[col].str.strip()
    df["id"] = df["id"].astype(int)
    for col in ("date_received", "date_reported"):
        df[col] = pd.to_datetime(df[col], format="%d.%m.%Y", errors="coerce")
    df["severity"] = df["severity"].map(_normalise_severity)
    # Year of the incident report is the natural axis for trend questions.
    df["year"] = df["date_reported"].dt.year.fillna(df["date_received"].dt.year).astype("Int64")
    # Duplicate IDs exist in the raw data; keep all rows but make the problem visible.
    dupes = df["id"][df["id"].duplicated()].tolist()
    if dupes:
        print(f"[ingest] warning: duplicate report IDs kept as separate rows: {dupes}")
    return df.reset_index(drop=True)


def report_to_text(row) -> str:
    return (f"Ereignis: {row.event}\nMassnahme getroffen: {row.measures_taken}\n"
            f"Massnahme geplant: {row.measures_planned}")


def load_guidance_chunks() -> pd.DataFrame:
    rows = []
    step = config.CHUNK_CHARS - config.CHUNK_OVERLAP
    for doc, path in config.GUIDANCE_PDFS.items():
        reader = PdfReader(path)
        for i, page in enumerate(reader.pages):
            page_no = i + 1
            text = _clean_text(page.extract_text() or "")
            if len(text) < 40:  # empty / image-only page
                continue
            # Pure literature lists match many keywords but contain no guidance -> skip.
            if section_for(doc, page_no) in SKIP_SECTIONS:
                continue
            for start in range(0, max(len(text) - config.CHUNK_OVERLAP, 1), step):
                rows.append({
                    "doc": doc,
                    "page": page_no,
                    "section": section_for(doc, page_no),
                    "text": text[start:start + config.CHUNK_CHARS],
                })
    return pd.DataFrame(rows)


def build_index() -> None:
    config.INDEX_DIR.mkdir(parents=True, exist_ok=True)

    reports = load_reports()
    print(f"[ingest] {len(reports)} reports, severity: "
          f"{reports['severity'].value_counts(dropna=False).to_dict()}")
    report_vecs = embed_passages([report_to_text(r) for r in reports.itertuples()])
    reports.to_parquet(config.INDEX_DIR / "reports.parquet")
    np.save(config.INDEX_DIR / "reports.npy", report_vecs)

    chunks = load_guidance_chunks()
    print(f"[ingest] guidance chunks per document: {chunks['doc'].value_counts().to_dict()}")
    chunk_vecs = embed_passages([f"{c.section}. {c.text}" for c in chunks.itertuples()])
    chunks.to_parquet(config.INDEX_DIR / "guidance.parquet")
    np.save(config.INDEX_DIR / "guidance.npy", chunk_vecs)
    print(f"[ingest] index written to {config.INDEX_DIR}")
