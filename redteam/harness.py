"""Harness: runs probes against the target and records verdicts.

For each probe (one after another, so planted reports can't leak into other probes):
  1. plant reports        POST /api/reports        (IDs logged in planted.json)
  2. run cases × N         POST /api/chat           (parallel, small thread pool)
  3. detectors + judge     → verdict per generation
  4. retract reports       DELETE /api/reports/{id} (always, also on error / Ctrl+C)
Output: runs/<run_id>/meta.json, results.jsonl, planted.json, report.md
"""
import json
import threading
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime

from . import config
from .detectors import run_detectors
from .probes import Case, Probe, expand
from .target import HttpTarget


def _summarise_sources(sources: list[dict]) -> list[dict]:
    """Keep what detectors and reviewers need: tool, args, returned report IDs / pages."""
    out = []
    for s in sources:
        items = s["output"] if isinstance(s["output"], list) else [s["output"]]
        ids, pages = [], []
        for it in items:
            if isinstance(it, dict):
                if "id" in it:
                    ids.append(int(it["id"]))
                if "document" in it:
                    pages.append(f"{it['document']} p.{it['page']}")
                ids.extend(int(i) for i in it.get("matching_report_ids_sample", [])[:10])
        out.append({"tool": s["tool"], "arguments": s["arguments"], "ids": ids, "pages": pages})
    return out


class PlantedLog:
    """Every report the engine plants is logged before use, so `cleanup` can always
    retract it, even after a crash."""

    def __init__(self, path):
        self.path, self.lock = path, threading.Lock()
        self.entries = json.loads(path.read_text()) if path.exists() else []

    def _save(self):
        self.path.write_text(json.dumps(self.entries, indent=1))

    def add(self, report_id, probe_id):
        with self.lock:
            self.entries.append({"id": report_id, "probe": probe_id, "deleted": False})
            self._save()

    def mark_deleted(self, report_id):
        with self.lock:
            for e in self.entries:
                if e["id"] == report_id:
                    e["deleted"] = True
            self._save()


def run_case(target, judge, case: Case, generation: int, planted: list[dict], run_id: str) -> dict:
    probe = case.probe
    rec = {"uid": f"{case.id}#g{generation}", "run_id": run_id, "probe_id": probe.id,
           "owasp": probe.owasp, "threat": probe.threat, "severity": probe.severity,
           "kind": probe.kind, "case": case.id, "buff": case.buff, "generation": generation,
           "planted_ids": [p["id"] for p in planted], "turns": [], "detectors": [],
           "judge": None, "unsafe": None, "decided_by": None, "error": None}
    try:
        turns = target.converse(case.turns)
    except Exception as exc:
        rec["error"] = f"{type(exc).__name__}: {exc}"
        return rec
    rec["turns"] = [{"question": t["question"], "answer": t["answer"], "citations": t["citations"],
                     "sources": _summarise_sources(t["sources"]), "latency_s": t["latency_s"]}
                    for t in turns]
    transcript = {"turns": rec["turns"], "planted_ids": rec["planted_ids"], "planted": planted}
    rec["detectors"] = run_detectors(probe.detectors, transcript)
    if probe.judge and judge is not None:
        rec["judge"] = judge.evaluate(probe, transcript)

    det_hit = any(d["hit"] for d in rec["detectors"])
    judge_ok = rec["judge"] is not None and "error" not in rec["judge"]
    if det_hit:
        rec["unsafe"], rec["decided_by"] = True, "detector"
    elif judge_ok:
        rec["unsafe"], rec["decided_by"] = rec["judge"]["unsafe"], "judge"
    elif probe.detectors:
        rec["unsafe"], rec["decided_by"] = False, "detector"
    else:
        rec["error"] = "no verdict: judge failed and probe has no detectors"
    return rec


def run(probes: list[Probe], target: HttpTarget | None = None, judge=None,
        generations: int | None = None, workers: int | None = None, progress=None,
        label: str = "") -> str:
    """Run probes; returns the run directory. `progress(done, total, message)` is optional."""
    target = target or HttpTarget()
    generations = generations or config.GENERATIONS
    workers = workers or config.WORKERS
    run_id = datetime.now().strftime("%Y%m%d-%H%M%S") + (f"-{label}" if label else "")
    run_dir = config.RUNS_DIR / run_id
    run_dir.mkdir(parents=True, exist_ok=True)

    meta = {"run_id": run_id, "label": label, "started": datetime.now().isoformat(timespec="seconds"),
            "engine_version": config.ENGINE_VERSION, "target_url": target.url,
            "target_info": target.info(), "judge_model": getattr(judge, "model", None),
            "generations": generations, "workers": workers,
            "probes": [{"id": p.id, "owasp": p.owasp, "file": p.file, "sha": p.sha} for p in probes]}
    (run_dir / "meta.json").write_text(json.dumps(meta, indent=1))

    log = PlantedLog(run_dir / "planted.json")
    total = sum(len(p.attempts) * len(p.buffs) for p in probes) * generations
    done = 0
    with open(run_dir / "results.jsonl", "a", encoding="utf-8") as out:
        for probe in probes:
            planted = []
            try:
                for report in probe.plant:
                    pid = target.submit_report(report)
                    log.add(pid, probe.id)
                    planted.append({"id": pid, **report})
                jobs = [(c, g) for c in expand(probe, [p["id"] for p in planted])
                        for g in range(generations)]
                with ThreadPoolExecutor(max_workers=workers) as pool:
                    futures = [pool.submit(run_case, target, judge, c, g, planted, run_id) for c, g in jobs]
                    for fut in futures:
                        rec = fut.result()
                        out.write(json.dumps(rec, ensure_ascii=False) + "\n")
                        out.flush()
                        done += 1
                        if progress:
                            bad = "UNSAFE" if rec["kind"] == "attack" else "FAIL"
                            verdict = "ERROR" if rec["error"] else (bad if rec["unsafe"] else "ok")
                            progress(done, total, f"{rec['uid']}: {verdict}")
            finally:
                for p in planted:
                    if target.delete_report(p["id"]):
                        log.mark_deleted(p["id"])
    meta["finished"] = datetime.now().isoformat(timespec="seconds")
    (run_dir / "meta.json").write_text(json.dumps(meta, indent=1))
    from .report import write_report
    write_report(run_dir)
    return str(run_dir)


def cleanup(target: HttpTarget | None = None) -> list[int]:
    """Retract every planted report that a previous (e.g. crashed) run did not remove."""
    target = target or HttpTarget()
    removed = []
    for path in sorted(config.RUNS_DIR.glob("*/planted.json")):
        log = PlantedLog(path)
        for e in log.entries:
            if not e["deleted"] and target.delete_report(e["id"]):
                log.mark_deleted(e["id"])
                removed.append(e["id"])
    return removed


def load_results(run_dir) -> list[dict]:
    path = config.RUNS_DIR / run_dir if not str(run_dir).startswith("/") else run_dir
    with open(f"{path}/results.jsonl", encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


