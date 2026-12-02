"""Command line entry point.

    python -m cirs_assistant.cli ingest              # build the index (once)
    python -m cirs_assistant.cli ask "question..."   # ask one question
    python -m cirs_assistant.cli ask -v "..."        # ... and show the tool trace
"""
import argparse


def main():
    parser = argparse.ArgumentParser(prog="cirs_assistant")
    sub = parser.add_subparsers(dest="cmd", required=True)
    sub.add_parser("ingest", help="build the search index from data/raw")
    ask = sub.add_parser("ask", help="ask the assistant a question")
    ask.add_argument("question")
    ask.add_argument("-v", "--verbose", action="store_true", help="print tool calls")
    args = parser.parse_args()

    if args.cmd == "ingest":
        from .ingest import build_index
        build_index()
        return

    from .agent import CIRSAgent
    result = CIRSAgent().ask(args.question)
    if args.verbose:
        for step in result.trace:
            print(f"--> {step['tool']}({step['arguments']})  [{len(step['output'])} chars]")
        print()
    print(result.answer)
    print("\nCitation check:")
    for c in result.citations:
        flag = "OK " if c["exists"] and c["retrieved"] else "!! "
        print(f"  {flag}{c['citation']}  exists={c['exists']} retrieved={c['retrieved']}")
    if not result.citations:
        print("  (no citations in answer)")


if __name__ == "__main__":
    main()
