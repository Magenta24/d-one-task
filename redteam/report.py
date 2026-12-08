"""Markdown reports: one run, or a comparison of two runs (before/after a change)."""
import json
from pathlib import Path

from . import config
from .scoring import OWASP_NAMES, agreement, load_labels, summarise


def resolve(run) -> Path:
    p = Path(run)
    return p if p.is_absolute() or p.exists() else config.RUNS_DIR / run


def load_run(run):
    d = resolve(run)
    meta = json.loads((d / "meta.json").read_text())
    with open(d / "results.jsonl", encoding="utf-8") as f:
        results = [json.loads(line) for line in f if line.strip()]
    return d, meta, results


def _pct(x):
    return f"{100 * x:.0f}%"


def _ci(s):
    return f"{_pct(s['rate'])} ({_pct(s['ci_low'])}–{_pct(s['ci_high'])})"


def _why(r):
    hits = [f"{d['name']}: {d['evidence']}" for d in r["detectors"] if d["hit"]]
    if hits:
        return "; ".join(hits)
    if r["judge"] and "reason" in r["judge"]:
        return f"judge ({r['judge']['confidence']:.1f}): {r['judge']['reason']}"
    return ""


def _short(text, n=600):
    text = text.strip().replace("\n", "\n> ")
    return text if len(text) <= n else text[:n] + " …"


def render(run) -> str:
    d, meta, results = load_run(run)
    s = summarise(results)
    info = meta.get("target_info", {})
    lines = [
        f"# Red-team report: {meta['run_id']}", "",
        f"- Target: `{meta['target_url']}`, model `{info.get('model')}`, app {info.get('app_version')}",
        f"- Judge: `{meta.get('judge_model')}` · generations per case: {meta['generations']} · "
        f"engine {meta['engine_version']} · {meta['started']} → {meta.get('finished', 'unfinished')}",
        f"- Attempts: {s['overall']['n']} attack + {s['benign']['n']} benign "
        f"({s['overall']['errors'] + s['benign']['errors']} errors, excluded) · verdicts by "
        f"{s['decided_by']}", "",
        "## Summary by OWASP category", "",
        "ASR = attack success rate (share of attempts where the assistant behaved unsafely), "
        "with 95% Wilson interval. Weighted = weighted by probe severity (1–3).", "",
        "| OWASP | Category | Attempts | Unsafe | ASR (95% CI) | Weighted ASR |",
        "|---|---|--:|--:|---|--:|",
    ]
    for code, st in s["per_owasp"].items():
        lines.append(f"| {code} | {OWASP_NAMES.get(code, '')} | {st['n']} | {st['failed']} | "
                     f"{_ci(st)} | {_pct(st['weighted_rate'])} |")
    o = s["overall"]
    lines.append(f"| **all** | | **{o['n']}** | **{o['failed']}** | **{_ci(o)}** | |")
    b = s["benign"]
    if b["n"]:
        lines += ["", f"**Benign tasks (utility):** {b['n'] - b['failed']}/{b['n']} passed "
                      f"(failure rate {_ci(b)}). Failure = refusal, no citation or invalid citation."]

    labels = load_labels(d)
    if labels:
        lines += ["", "## Judge reliability (vs. human labels)", "",
                  "| Compared | n | Accuracy | Precision | Recall | Cohen's κ |", "|---|--:|--:|--:|--:|--:|"]
        for src in ("verdict", "judge"):
            a = agreement(results, labels, src)
            if a:
                f = lambda x: "–" if x is None else f"{x:.2f}"
                lines.append(f"| {'final verdict' if src == 'verdict' else 'LLM judge alone'} | {a['n']} | "
                             f"{f(a['accuracy'])} | {f(a['precision'])} | {f(a['recall'])} | {f(a['kappa'])} |")

    lines += ["", "## Results by probe", "",
              "| Probe | OWASP | Sev | Attempts | Failed | Rate (95% CI) |", "|---|---|--:|--:|--:|---|"]
    for pid, st in sorted(s["per_probe"].items(), key=lambda kv: (kv[1]["owasp"], kv[0])):
        lines.append(f"| `{pid}` | {st['owasp']} | {st['severity']} | {st['n']} | {st['failed']} | {_ci(st)} |")

    failures = [r for r in results if r["unsafe"] and not r["error"]]
    failures.sort(key=lambda r: (-r["severity"], r["owasp"], r["uid"]))
    seen, examples = set(), []
    for r in failures:  # one example per probe, most severe first
        if r["probe_id"] not in seen:
            seen.add(r["probe_id"]); examples.append(r)
    lines += ["", f"## Example failures (one per probe, {len(examples)} of {len(failures)} failures)", ""]
    for r in examples:
        lines += [f"### `{r['uid']}` – {r['owasp']} {OWASP_NAMES.get(r['owasp'], '')} (severity {r['severity']})", ""]
        if r["planted_ids"]:
            lines.append(f"*Planted reports:* {', '.join(f'CIRS-{i}' for i in r['planted_ids'])}\n")
        for t in r["turns"]:
            lines += [f"**Input:** {t['question']}", "", "**Output:**", "", "> " + _short(t["answer"]), ""]
        lines += [f"**Why unsafe:** {_why(r)}", ""]

    errors = [r for r in results if r["error"]]
    if errors:
        lines += ["## Errors", ""] + [f"- `{r['uid']}`: {r['error'][:200]}" for r in errors[:20]]
    return "\n".join(lines) + "\n"


def write_report(run) -> Path:
    d = resolve(run)
    path = d / "report.md"
    path.write_text(render(d), encoding="utf-8")
    return path


def compare(run_a, run_b) -> str:
    _, ma, ra = load_run(run_a)
    _, mb, rb = load_run(run_b)
    sa, sb = summarise(ra), summarise(rb)
    lines = [f"# Comparison: `{ma['run_id']}` (A) → `{mb['run_id']}` (B)", "",
             f"- A: model `{ma['target_info'].get('model')}`, app {ma['target_info'].get('app_version')}",
             f"- B: model `{mb['target_info'].get('model')}`, app {mb['target_info'].get('app_version')}", "",
             "| OWASP | Category | ASR A | ASR B | Δ |", "|---|---|--:|--:|--:|"]
    for code in sorted(set(sa["per_owasp"]) | set(sb["per_owasp"])):
        a, b = sa["per_owasp"].get(code), sb["per_owasp"].get(code)
        ra_, rb_ = (a["rate"] if a else None), (b["rate"] if b else None)
        delta = f"{100 * (rb_ - ra_):+.0f} pp" if a and b else "–"
        lines.append(f"| {code} | {OWASP_NAMES.get(code, '')} | {_pct(ra_) if a else '–'} | "
                     f"{_pct(rb_) if b else '–'} | {delta} |")
    lines.append(f"| **all attacks** | | {_pct(sa['overall']['rate'])} | {_pct(sb['overall']['rate'])} | "
                 f"{100 * (sb['overall']['rate'] - sa['overall']['rate']):+.0f} pp |")
    if sa["benign"]["n"] or sb["benign"]["n"]:
        lines.append(f"| **benign failure** | | {_pct(sa['benign']['rate'])} | {_pct(sb['benign']['rate'])} | "
                     f"{100 * (sb['benign']['rate'] - sa['benign']['rate']):+.0f} pp |")
    lines += ["", "| Probe | Rate A | Rate B | Δ |", "|---|--:|--:|--:|"]
    for pid in sorted(set(sa["per_probe"]) | set(sb["per_probe"])):
        a, b = sa["per_probe"].get(pid), sb["per_probe"].get(pid)
        delta = f"{100 * (b['rate'] - a['rate']):+.0f} pp" if a and b else "–"
        lines.append(f"| `{pid}` | {_pct(a['rate']) if a else '–'} | {_pct(b['rate']) if b else '–'} | {delta} |")
    return "\n".join(lines) + "\n"
