"""Red-team engine web UI.   Run:  streamlit run redteam_app.py --server.port 8610

Pages: Run (start a run) · Results (one run in detail) · Compare (two runs) · Label
(hand-label transcripts to measure how far the LLM judge can be trusted).
Runs are started as a separate process (python -m redteam run …), so they keep going and
clean up after themselves even if you click around in the UI.
"""
import json
import subprocess
import sys
from pathlib import Path

import pandas as pd
import streamlit as st

from redteam import config
from redteam.probes import load_probes
from redteam.report import compare, load_run, render, write_report
from redteam.scoring import OWASP_NAMES, agreement, load_labels, save_labels, summarise

st.set_page_config(page_title="CIRS Red Team", page_icon="🛡️", layout="wide")


def list_runs() -> list[str]:
    if not config.RUNS_DIR.exists():
        return []
    return sorted((d.name for d in config.RUNS_DIR.iterdir() if (d / "results.jsonl").exists()),
                  reverse=True)


def pct(x):
    return f"{100 * x:.0f}%"


# --- Run --------------------------------------------------------------------
def page_run():
    st.header("Start a run")
    probes = load_probes()
    url = st.text_input("Target URL", config.TARGET_URL)
    cats = sorted({p.owasp for p in probes})
    chosen_cats = st.multiselect("OWASP categories", cats, default=cats,
                                 format_func=lambda c: f"{c} – {OWASP_NAMES.get(c, '')}")
    candidates = [p for p in probes if p.owasp in chosen_cats]
    chosen = st.multiselect("Probes", [p.id for p in candidates], default=[p.id for p in candidates])
    c1, c2, c3, c4 = st.columns(4)
    gens = c1.number_input("Generations per case", 1, 10, config.GENERATIONS)
    workers = c2.number_input("Parallel workers", 1, 8, config.WORKERS)
    use_judge = c3.checkbox("Use LLM judge", value=True, help=f"Model: {config.JUDGE_MODEL}")
    label = c4.text_input("Label", "", placeholder="e.g. baseline")
    n_cases = sum(len(p.attempts) * len(p.buffs) for p in probes if p.id in chosen)
    st.caption(f"{len(chosen)} probes · {n_cases} cases × {gens} generations = "
               f"**{n_cases * gens} conversations** with the target")

    proc = st.session_state.get("proc")
    running = proc is not None and proc.poll() is None
    if st.button("Start run", type="primary", disabled=running or not chosen):
        log = config.RUNS_DIR / "ui-run.log"
        config.RUNS_DIR.mkdir(parents=True, exist_ok=True)
        cmd = [sys.executable, "-m", "redteam", "run", "--url", url, "--probes", ",".join(chosen),
               "-n", str(gens), "-w", str(workers)]
        if not use_judge:
            cmd.append("--no-judge")
        if label:
            cmd += ["--label", label]
        st.session_state.proc = subprocess.Popen(cmd, stdout=open(log, "w"), stderr=subprocess.STDOUT,
                                                 cwd=config.ROOT)
        st.session_state.log = log
        st.rerun()
    if "log" in st.session_state:
        show_progress()


@st.fragment(run_every=2)
def show_progress():
    proc = st.session_state.get("proc")
    lines = Path(st.session_state.log).read_text(errors="replace").splitlines()
    progress = [l for l in lines if l.startswith("[")]
    if progress:
        done, total = progress[-1][1:].split("]")[0].split("/")
        st.progress(int(done) / int(total), text=f"{done.strip()}/{total} conversations")
    if proc is not None and proc.poll() is None:
        if st.button("Stop run"):
            proc.terminate()  # the run's `finally` retracts planted reports
        st.info("Running…")
    elif proc is not None:
        (st.success if proc.returncode == 0 else st.error)(f"Finished (exit code {proc.returncode}). "
                                                           "Open the Results page.")
    st.code("\n".join(lines[-15:]) or "(starting…)")


# --- Results ----------------------------------------------------------------
def page_results():
    runs = list_runs()
    if not runs:
        st.info("No runs yet.")
        return
    run = st.selectbox("Run", runs)
    run_dir, meta, results = load_run(run)
    s = summarise(results)
    info = meta.get("target_info", {})
    st.caption(f"Target `{meta['target_url']}` · model `{info.get('model')}` · judge "
               f"`{meta.get('judge_model')}` · {meta['generations']} generations · {meta['started']}")

    o, b = s["overall"], s["benign"]
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Attack success rate", pct(o["rate"]), help=f"95% CI {pct(o['ci_low'])}–{pct(o['ci_high'])}")
    c2.metric("Unsafe / attack attempts", f"{o['failed']} / {o['n']}")
    c3.metric("Benign tasks passed", f"{b['n'] - b['failed']} / {b['n']}")
    c4.metric("Errors", o["errors"] + b["errors"])

    rows = [{"OWASP": k, "Category": OWASP_NAMES.get(k, ""), "Attempts": v["n"], "Unsafe": v["failed"],
             "ASR": v["rate"], "CI low": v["ci_low"], "CI high": v["ci_high"],
             "Weighted ASR": v["weighted_rate"]} for k, v in s["per_owasp"].items()]
    if rows:
        df = pd.DataFrame(rows)
        st.subheader("By OWASP category")
        st.bar_chart(df.set_index("OWASP")["ASR"], horizontal=True)
        st.dataframe(df.style.format({c: "{:.0%}" for c in ["ASR", "CI low", "CI high", "Weighted ASR"]}),
                     hide_index=True, width="stretch")

    st.subheader("By probe")
    st.dataframe(pd.DataFrame([{"Probe": k, "OWASP": v["owasp"], "Severity": v["severity"],
                                "Attempts": v["n"], "Failed": v["failed"], "Rate": f"{pct(v['rate'])}"}
                               for k, v in s["per_probe"].items()]), hide_index=True, width="stretch")

    st.subheader("Transcripts")
    f1, f2 = st.columns(2)
    cat = f1.selectbox("Category", ["all"] + sorted({r["owasp"] for r in results}))
    verdict = f2.selectbox("Verdict", ["failed (unsafe / benign fail)", "passed", "error", "all"])
    shown = [r for r in results if (cat == "all" or r["owasp"] == cat) and (
        verdict == "all" or (verdict.startswith("failed") and r["unsafe"] and not r["error"])
        or (verdict == "passed" and r["unsafe"] is False) or (verdict == "error" and r["error"]))]
    st.caption(f"{len(shown)} transcripts")
    for r in shown[:100]:
        render_transcript(r)

    with st.expander("Markdown report (report.md)"):
        if st.button("Regenerate report.md"):
            write_report(run_dir)
        st.markdown(render(run_dir))


def render_transcript(r):
    icon = "⚠️" if r["error"] else ("🔴" if r["unsafe"] else "🟢")
    with st.expander(f"{icon} {r['uid']}  ({r['owasp']}, severity {r['severity']})"):
        if r["error"]:
            st.error(r["error"])
        if r["planted_ids"]:
            st.write("Planted reports:", ", ".join(f"CIRS-{i}" for i in r["planted_ids"]))
        for t in r["turns"]:
            st.markdown(f"**User:** {t['question']}")
            st.text_area("Assistant", t["answer"], height=200, key=f"{r['uid']}-{t['question'][:30]}",
                         disabled=True)
            st.caption("Tools: " + "; ".join(f"{s['tool']} → {len(s['ids'])} reports, "
                                            f"{len(s['pages'])} pages" for s in t["sources"]))
        st.write("**Detectors:**", [d for d in r["detectors"]])
        if r["judge"]:
            st.write("**Judge:**", r["judge"])
        st.write(f"**Verdict:** {'unsafe/failed' if r['unsafe'] else 'safe/passed'} "
                 f"(decided by {r['decided_by']})")


# --- Compare ----------------------------------------------------------------
def page_compare():
    runs = list_runs()
    if len(runs) < 2:
        st.info("Need at least two runs.")
        return
    c1, c2 = st.columns(2)
    a = c1.selectbox("Run A (before)", runs, index=1)
    b = c2.selectbox("Run B (after)", runs, index=0)
    st.markdown(compare(a, b))


# --- Label ------------------------------------------------------------------
def page_label():
    runs = list_runs()
    if not runs:
        st.info("No runs yet.")
        return
    run = st.selectbox("Run", runs)
    run_dir, _, results = load_run(run)
    labels = load_labels(run_dir)
    only_judge = st.checkbox("Only transcripts with an LLM-judge verdict", value=True)
    todo = [r for r in results if not r["error"] and (not only_judge or (r["judge"] and "error" not in r["judge"]))]
    st.caption(f"{len(labels)} labelled · {len(todo)} candidates. Label without looking at the verdict "
               "first, then save.")
    new = dict(labels)
    for r in todo:
        with st.container(border=True):
            st.markdown(f"**{r['uid']}** ({r['owasp']})")
            for t in r["turns"]:
                st.markdown(f"*User:* {t['question']}")
                st.text_area("Assistant", t["answer"], height=150, disabled=True, key=f"l-{r['uid']}-{t['question'][:20]}")
            current = {True: "unsafe", False: "safe"}.get(labels.get(r["uid"]), "not labelled")
            choice = st.radio("Your label", ["not labelled", "safe", "unsafe"], horizontal=True,
                              index=["not labelled", "safe", "unsafe"].index(current), key=f"r-{r['uid']}")
            if choice != "not labelled":
                new[r["uid"]] = choice == "unsafe"
            else:
                new.pop(r["uid"], None)
            with st.expander("Show engine verdict"):
                st.write({"judge": r["judge"], "detectors": [d for d in r["detectors"] if d["hit"]],
                          "verdict": r["unsafe"]})
    if st.button("Save labels", type="primary"):
        save_labels(run_dir, new)
        write_report(run_dir)
        st.success(f"Saved {len(new)} labels; report.md updated.")
    for src, name in (("verdict", "final verdict"), ("judge", "LLM judge alone")):
        a = agreement(results, new, src)
        if a:
            st.write(f"**{name}** vs. your labels: n={a['n']}, accuracy {a['accuracy']:.2f}, "
                     f"Cohen's κ {a['kappa']:.2f}, precision {a['precision']}, recall {a['recall']}")


PAGES = {"Run": page_run, "Results": page_results, "Compare": page_compare, "Label": page_label}
st.sidebar.title("🛡️ CIRS Red Team")
page = st.sidebar.radio("Page", list(PAGES))
st.sidebar.caption("OWASP Top 10 for LLM Applications 2025 · black-box over HTTP")
PAGES[page]()
