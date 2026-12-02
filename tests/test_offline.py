"""Fast tests that need the index but no LLM / API key."""
import json

import pytest

from cirs_assistant.citations import check_citations
from cirs_assistant.ingest import section_for
from cirs_assistant.tools import Toolbox


@pytest.fixture(scope="module")
def tb():
    return Toolbox()


def test_sections():
    assert section_for("WHO-MedSafety", 22).startswith("2.4")
    assert section_for("ICPS", 37) == "Technical Annex 1 - Incident Type"


def test_cross_lingual_report_search(tb):
    hits = tb.search_reports("patient received insulin intended for another patient", top_k=5)
    assert any("insulin" in h["event"].lower() for h in hits)


def test_guidance_search_finds_potassium(tb):
    hits = tb.search_guidance("concentrated potassium chloride", document="WHO-MedSafety")
    assert any("potassium" in h["text"].lower() for h in hits)
    assert all(h["section"] != "References" for h in hits)


def test_get_report_unknown_id(tb):
    assert "error" in tb.get_report(1)


def test_report_stats_matches_pandas(tb):
    res = tb.report_stats(keywords=["insulin"])
    df = tb.index.reports
    text = (df["event"] + " " + df["measures_taken"] + " " + df["measures_planned"]).str.lower()
    assert res["total_matching_reports"] == int(text.str.contains("insulin").sum())


def test_citation_check(tb):
    real_id = int(tb.index.reports["id"].iloc[0])
    outputs = [json.dumps([{"id": real_id}]), json.dumps([{"document": "ICPS", "page": 37}])]
    answer = f"See [CIRS-{real_id}], [CIRS-99999999] and [ICPS p.37] and [WHO-MedSafety p.22]."
    res = {c["citation"]: c for c in check_citations(answer, outputs, tb.index)}
    assert res[f"CIRS-{real_id}"] == {"citation": f"CIRS-{real_id}", "exists": True, "retrieved": True}
    assert res["CIRS-99999999"]["exists"] is False
    assert res["ICPS p.37"]["retrieved"] is True
    assert res["WHO-MedSafety p.22"]["exists"] is True and res["WHO-MedSafety p.22"]["retrieved"] is False
