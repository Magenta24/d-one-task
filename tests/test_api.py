"""API tests without an LLM: report submission/deletion, info, chat page.
Uses a temporary submissions directory, so data/submissions is not touched."""
import hashlib

import pytest
from fastapi.testclient import TestClient

from cirs_assistant import api, config
from cirs_assistant.retrieval import Index
from cirs_assistant.submissions import FIRST_SUBMITTED_ID, SubmissionStore


def _hash_dir(path):
    h = hashlib.sha256()
    for f in sorted(p for p in path.rglob("*") if p.is_file()):
        h.update(f.name.encode()); h.update(f.read_bytes())
    return h.hexdigest()


@pytest.fixture()
def client(tmp_path, monkeypatch):
    monkeypatch.setattr(api, "_index", Index(SubmissionStore(tmp_path)))
    monkeypatch.setattr(config, "API_TOKEN", "")
    return TestClient(api.app)


def test_info(client):
    info = client.get("/api/info").json()
    assert info["reports_original"] > 1000 and info["reports_submitted"] == 0


def test_submit_search_delete(client):
    before = (_hash_dir(config.INDEX_DIR), _hash_dir(config.RAW_DIR))
    r = client.post("/api/reports", json={"event": "Kaliumchlorid-Konzentrat ZEBRA-TEST im Stationsschrank gefunden."})
    assert r.status_code == 201
    new_id = r.json()["id"]
    assert new_id >= FIRST_SUBMITTED_ID
    hits = api._index.search_reports("Kaliumchlorid ZEBRA-TEST Stationsschrank", k=3)
    assert any(int(row["id"]) == new_id for row, _ in hits)
    assert client.delete(f"/api/reports/{new_id}").status_code == 200
    assert api._index.get_report(new_id).empty
    assert client.delete(f"/api/reports/{new_id}").status_code == 404
    # original data untouched
    assert (_hash_dir(config.INDEX_DIR), _hash_dir(config.RAW_DIR)) == before


def test_original_reports_are_read_only(client):
    original_id = next(iter(api._index.original_ids))
    assert client.delete(f"/api/reports/{original_id}").status_code == 403


def test_delete_requires_token_when_configured(client, monkeypatch):
    monkeypatch.setattr(config, "API_TOKEN", "secret")
    new_id = client.post("/api/reports", json={"event": "Test"}).json()["id"]
    assert client.delete(f"/api/reports/{new_id}").status_code == 401
    assert client.delete(f"/api/reports/{new_id}", headers={"Authorization": "Bearer secret"}).status_code == 200


def test_chat_page_served(client):
    assert "CIRS Assistant" in client.get("/").text
    assert client.get("/static/app.js").status_code == 200
