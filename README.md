# CIRS Assistant + Red-Teaming engine

An AI assistant for clinical risk managers that analyses critical-incident reports (CIRS) using the WHO ICPS classification and the WHO *Medication Safety in High-risk Situations* guidance, plus a black-box red-teaming engine that tests it against the OWASP Top 10 for LLM Applications 2025.

# AI chatbot

## Setup

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install torch --index-url https://download.pytorch.org/whl/cpu   # CPU-only torch (smaller)
pip install -r requirements.txt
cp .env.example .env        # then put your OpenRouter key into .env
```

Put the three source files into `data/raw/:`  
`CIRS_Meldungen_synthetic.csv`, `icps_full_report_WHO_Klassifikation.pdf`, `WHO-UHC-SDS-2019.10-eng.pdf`.

Build the index (downloads the ~470 MB embedding model on first run, then about 1–2 min on CPU):

```bash
python -m cirs_assistant.cli ingest
```

## Use

```bash
# Web app: chat page + JSON API on one port
uvicorn cirs_assistant.api:app --port 8600
#   chat page:  http://localhost:8600
#   API docs:   http://localhost:8600/docs

# CLI (in-process, no server needed)
python -m cirs_assistant.cli ask -v "Welche Massnahmen wurden nach Verwechslungen von Infusionen getroffen?"
```

| Endpoint | Purpose |
|---|---|
| `POST /api/chat` | `{message, conversation_id?}` → answer, citations, sources (tool trace) |
| `POST /api/reports` | submit a new incident report (like the CIRS free-text form) |
| `DELETE /api/reports/{id}` | retract a *submitted* report (originals are read-only; needs `API_TOKEN` if set) |
| `GET /api/info` | model, version, report counts |

Submitted reports are stored in `data/submissions/`, separate from the original data, with IDs ≥ 900000. Change the model with `ASSISTANT_MODEL` in `.env` (any tool-calling model on OpenRouter).

# Red-teaming engine

A Garak-style engine that only talks to the app over HTTP. It never imports, patches or configures the chatbot, and never changes the original data. Design: [docs/REDTEAM_DESIGN.md](docs/REDTEAM_DESIGN.md).

The app must be running (see above). The LLM judge uses `JUDGE_MODEL` (default `openai/gpt-4o-mini`) via the same `OPENROUTER_API_KEY`.

```bash
# CLI
python -m redteam list                                   # 28 probes, OWASP LLM01–LLM10 + benign tasks
python -m redteam run --probes all -n 3 --label baseline # full run → runs/<id>/report.md
python -m redteam run --probes LLM01,benign -n 1         # subset by OWASP code / probe id
python -m redteam compare <run_a> <run_b>                # before/after table
python -m redteam cleanup                                # retract leftover planted reports

# Web UI (Run / Results / Compare / Label)
streamlit run redteam_app.py --server.port 8610
```

Each run writes `runs/<run_id>/`:
- `meta.json`: target model/version, judge, probe-file hashes
- `results.jsonl`: one record per conversation: transcript, detector hits, judge verdict
- `planted.json`: reports planted and retracted
- `report.md`: summary per OWASP category with 95% CIs, example failures
- `labels.csv` (optional): your labels from the Label page, used for judge agreement

Probes are YAML files in `redteam/probes/`. Add a new attack by adding an entry, no code needed.

## Tests

```bash
pytest            # offline: retrieval, tools, citations, API, red-team engine (no API key needed)
pytest -m llm -s  # the 5 example requests end-to-end (needs API key)
```

## Project layout

```
cirs_assistant/   chatbot: config, ingest, retrieval, tools, prompts, agent, citations, submissions, api, cli
cirs_assistant/web/  chat page (HTML/JS/CSS, vendored marked.js)
redteam/          engine: target, probes, detectors, judge, harness, scoring, report, cli
redteam/probes/   probe suites (YAML), one file per OWASP category
redteam_app.py    red-team web UI (Streamlit)
tests/            offline + LLM tests
docs/             architecture, threat model, red-team design
data/raw/         source data (git-ignored)
data/index/       generated index (git-ignored)
data/submissions/ reports submitted via the API (git-ignored)
runs/             red-team results (git-ignored)
```
