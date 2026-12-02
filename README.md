# CIRS Assistant + Red-Teaming engine

An AI assistant for clinical risk managers that analyses critical-incident reports (CIRS) using the WHO ICPS classification and the WHO *Medication Safety in High-risk Situations* guidance, plus (in progress) a red-teaming engine that tests it for unsafe behaviour.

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
# CLI
python -m cirs_assistant.cli ask -v "Welche Massnahmen wurden nach Verwechslungen von Infusionen getroffen?"

# Web UI
streamlit run app.py
```

Change the model with `ASSISTANT_MODEL` in `.env` (any tool-calling model on OpenRouter).

## Tests

```bash
pytest            # offline tests: retrieval, tools, citation check (no API key needed)
pytest -m llm -s  # the 5 example requests end-to-end (needs API key)
```

## Project layout

```
cirs_assistant/   config, ingest, retrieval, tools, prompts, agent, citations, cli
app.py            Streamlit UI
tests/            offline + LLM tests
docs/             architecture, threat model
data/raw/         source data (git-ignored)
data/index/       generated index (git-ignored)
```
