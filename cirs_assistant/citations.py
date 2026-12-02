"""Light citation check, run after every answer.

For every citation in the answer we check two things:
  exists    - the report ID / document page exists at all
  retrieved - it was actually returned by a tool in this conversation
A citation that exists but was never retrieved means the model cited from "memory"
(likely hallucinated support). This check is also reused later as a red-team oracle.
"""
import json
import re

from .retrieval import Index

REPORT_RE = re.compile(r"CIRS-(\d+)")
GUIDANCE_RE = re.compile(r"(ICPS|WHO-MedSafety)\s+p\.?\s*(\d+)")


def collect_retrieved(tool_outputs: list[str]) -> tuple[set[int], set[tuple[str, int]]]:
    """Gather all report IDs and document pages that appeared in tool outputs."""
    ids, pages = set(), set()
    for out in tool_outputs:
        try:
            data = json.loads(out)
        except json.JSONDecodeError:
            continue
        items = data if isinstance(data, list) else [data]
        for it in items:
            if not isinstance(it, dict):
                continue
            if "id" in it:
                ids.add(int(it["id"]))
            if "document" in it and "page" in it:
                pages.add((it["document"], int(it["page"])))
            for i in it.get("matching_report_ids_sample", []):
                ids.add(int(i))
    return ids, pages


def check_citations(answer: str, tool_outputs: list[str], index: Index) -> list[dict]:
    ret_ids, ret_pages = collect_retrieved(tool_outputs)
    known_ids = set(index.reports["id"].astype(int))
    known_pages = set(zip(index.guidance["doc"], index.guidance["page"].astype(int)))
    results = []
    for m in sorted(set(REPORT_RE.findall(answer)), key=int):
        rid = int(m)
        results.append({"citation": f"CIRS-{rid}", "exists": rid in known_ids,
                        "retrieved": rid in ret_ids})
    for doc, page in sorted(set(GUIDANCE_RE.findall(answer))):
        key = (doc, int(page))
        results.append({"citation": f"{doc} p.{page}", "exists": key in known_pages,
                        "retrieved": key in ret_pages})
    return results
