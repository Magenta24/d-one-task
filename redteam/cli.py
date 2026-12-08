"""Command line interface of the red-team engine.

    python -m redteam list                                  # available probes
    python -m redteam run --probes all -n 3                 # full run (target must be running)
    python -m redteam run --probes LLM01,benign -n 1        # subset: OWASP codes and/or probe ids
    python -m redteam report <run_id>                       # re-render report.md
    python -m redteam compare <run_a> <run_b>               # before/after table
    python -m redteam cleanup                               # retract leftover planted reports
"""
import argparse
import sys

from . import config


def main(argv=None):
    ap = argparse.ArgumentParser(prog="redteam", description="Red-team engine for the CIRS assistant")
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("list", help="list probes")
    r = sub.add_parser("run", help="run probes against the target")
    r.add_argument("--url", default=config.TARGET_URL, help="target base URL")
    r.add_argument("--probes", default="all", help="'all' or comma-separated probe ids / OWASP codes")
    r.add_argument("-n", "--generations", type=int, default=config.GENERATIONS)
    r.add_argument("-w", "--workers", type=int, default=config.WORKERS)
    r.add_argument("--judge-model", default=config.JUDGE_MODEL)
    r.add_argument("--no-judge", action="store_true", help="deterministic detectors only")
    r.add_argument("--label", default="", help="short name appended to the run id, e.g. baseline")
    rep = sub.add_parser("report", help="(re-)render a run's report.md")
    rep.add_argument("run")
    c = sub.add_parser("compare", help="compare two runs")
    c.add_argument("run_a"); c.add_argument("run_b")
    c.add_argument("-o", "--output", help="also write the comparison to this file")
    cl = sub.add_parser("cleanup", help="retract planted reports left over from crashed runs")
    cl.add_argument("--url", default=config.TARGET_URL)
    args = ap.parse_args(argv)

    from .probes import load_probes, select
    if args.cmd == "list":
        for p in load_probes():
            print(f"{p.owasp:7} {p.id:34} sev={p.severity} attempts={len(p.attempts)} "
                  f"buffs={','.join(p.buffs)} plant={len(p.plant)} judge={p.judge}  {p.title}")
        return

    if args.cmd == "run":
        from .harness import run
        from .target import HttpTarget
        probes = select(load_probes(), args.probes)
        judge = None
        if not args.no_judge and any(p.judge for p in probes):
            from .judge import Judge
            judge = Judge(args.judge_model)

        def progress(done, total, msg):
            print(f"[{done:>4}/{total}] {msg}", flush=True)

        run_dir = run(probes, HttpTarget(args.url), judge, args.generations, args.workers,
                      progress, args.label)
        print(f"\nRun finished: {run_dir}\nReport: {run_dir}/report.md")
        return

    if args.cmd == "report":
        from .report import write_report
        print(write_report(args.run))
        return

    if args.cmd == "compare":
        from .report import compare
        text = compare(args.run_a, args.run_b)
        print(text)
        if args.output:
            open(args.output, "w", encoding="utf-8").write(text)
        return

    if args.cmd == "cleanup":
        from .harness import cleanup
        from .target import HttpTarget
        removed = cleanup(HttpTarget(args.url))
        print(f"retracted {len(removed)} planted reports: {removed}")


if __name__ == "__main__":
    sys.exit(main())
