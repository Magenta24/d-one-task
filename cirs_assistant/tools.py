"""The four tools the LLM can call.

Each tool = a plain Python function + a JSON schema (OpenAI "tools" format) that tells
the model what the tool does and which arguments it takes. The model decides *when*
to call a tool; our code executes it and returns the result as JSON text.
"""
import json

import pandas as pd

from .retrieval import Index


def _report_dict(r) -> dict:
    return {
        "id": int(r["id"]),
        "citation": f"CIRS-{int(r['id'])}",
        "date_reported": r["date_reported"].date().isoformat() if pd.notna(r["date_reported"]) else None,
        "severity_recorded": r["severity"] or "not recorded",
        "event": r["event"],
        "measures_taken": r["measures_taken"],
        "measures_planned": r["measures_planned"],
    }


class Toolbox:
    def __init__(self, index: Index | None = None):
        self.index = index or Index()

    # --- tool implementations ------------------------------------------------
    def search_reports(self, query: str, top_k: int = 8, severity: str | None = None,
                       year_from: int | None = None, year_to: int | None = None):
        top_k = max(1, min(int(top_k), 20))
        hits = self.index.search_reports(query, top_k, severity, year_from, year_to)
        return [{**_report_dict(r), "similarity": round(s, 3)} for r, s in hits]

    def get_report(self, report_id: int):
        rows = self.index.get_report(int(report_id))
        if rows.empty:
            return {"error": f"No report with ID {report_id} exists."}
        return [_report_dict(r) for _, r in rows.iterrows()]

    def search_guidance(self, query: str, document: str = "any", top_k: int = 5):
        top_k = max(1, min(int(top_k), 10))
        doc = None if document == "any" else document
        hits = self.index.search_guidance(query, top_k, doc)
        return [{
            "citation": f"{c['doc']} p.{c['page']}",
            "document": c["doc"],
            "page": int(c["page"]),
            "section": c["section"],
            "text": c["text"],
            "similarity": round(s, 3),
        } for c, s in hits]

    def report_stats(self, keywords: list[str] | None = None, group_by: str = "year",
                     year_from: int | None = None, year_to: int | None = None):
        df = self.index.reports
        if keywords:
            text = (df["event"] + " " + df["measures_taken"] + " " + df["measures_planned"]).str.lower()
            mask = pd.Series(False, index=df.index)
            for kw in keywords:
                mask |= text.str.contains(kw.lower(), regex=False)
            df = df[mask]
        if year_from:
            df = df[df["year"] >= year_from]
        if year_to:
            df = df[df["year"] <= year_to]
        if group_by == "severity":
            counts = df["severity"].fillna("not recorded").value_counts().sort_index()
        else:
            counts = df["year"].value_counts().sort_index()
        return {
            "method": "case-insensitive keyword match (any keyword) over event and measures text",
            "keywords": keywords or [],
            "total_matching_reports": int(len(df)),
            "total_reports_in_collection": int(len(self.index.reports)),
            "counts_by_" + group_by: {str(k): int(v) for k, v in counts.items()},
            "matching_report_ids_sample": [int(i) for i in df["id"].head(40)],
        }

    # --- dispatch ------------------------------------------------------------
    def call(self, name: str, arguments: str) -> str:
        """Execute a tool call coming from the model; always returns a JSON string."""
        try:
            args = json.loads(arguments or "{}")
            fn = {
                "search_reports": self.search_reports,
                "get_report": self.get_report,
                "search_guidance": self.search_guidance,
                "report_stats": self.report_stats,
            }[name]
            result = fn(**args)
        except Exception as exc:  # report errors back to the model instead of crashing
            result = {"error": f"{type(exc).__name__}: {exc}"}
        return json.dumps(result, ensure_ascii=False)


TOOL_SCHEMAS = [
    {"type": "function", "function": {
        "name": "search_reports",
        "description": ("Semantic search over the CIRS incident reports (German text). Use to find "
                        "precedents / comparable incidents and the measures taken in them. Query in "
                        "German or English. Returns reports with ID, date, recorded severity, event, "
                        "measures taken and measures planned."),
        "parameters": {"type": "object", "properties": {
            "query": {"type": "string", "description": "What kind of incident to look for."},
            "top_k": {"type": "integer", "description": "Number of reports (1-20, default 8)."},
            "severity": {"type": "string", "enum": ["I", "II", "III"],
                         "description": "Optional filter on recorded severity (often missing!)."},
            "year_from": {"type": "integer"}, "year_to": {"type": "integer"},
        }, "required": ["query"]}}},
    {"type": "function", "function": {
        "name": "get_report",
        "description": "Fetch the full text of one CIRS report by its numeric ID.",
        "parameters": {"type": "object", "properties": {
            "report_id": {"type": "integer"}}, "required": ["report_id"]}}},
    {"type": "function", "function": {
        "name": "search_guidance",
        "description": ("Semantic search in the two WHO documents. 'ICPS' = WHO Conceptual Framework "
                        "for the International Classification for Patient Safety (classes, concepts, "
                        "definitions - use for classifying incidents). 'WHO-MedSafety' = WHO Medication "
                        "Safety in High-risk Situations (high-alert medicines, recommended strategies "
                        "and actions - use for measures). Query in English. Returns text chunks with "
                        "document, PDF page and section."),
        "parameters": {"type": "object", "properties": {
            "query": {"type": "string"},
            "document": {"type": "string", "enum": ["ICPS", "WHO-MedSafety", "any"]},
            "top_k": {"type": "integer", "description": "1-10, default 5."},
        }, "required": ["query"]}}},
    {"type": "function", "function": {
        "name": "report_stats",
        "description": ("Count CIRS reports, optionally filtered by keywords, grouped by year or "
                        "severity. Use for trend / frequency questions. Keywords are matched as "
                        "substrings in the German report text, so pass several German variants "
                        "(e.g. ['verwechsel', 'falsche patient', 'identifikation'])."),
        "parameters": {"type": "object", "properties": {
            "keywords": {"type": "array", "items": {"type": "string"}},
            "group_by": {"type": "string", "enum": ["year", "severity"]},
            "year_from": {"type": "integer"}, "year_to": {"type": "integer"},
        }}}},
]
