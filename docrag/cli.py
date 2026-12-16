"""Command line: docrag ingest | ask "<question>" | eval"""

from __future__ import annotations

import argparse
import os
import sys
from typing import Mapping

from docrag.config import ENGINES, Settings, load_settings
from docrag.engines import build_engine
from docrag.generate import unique_sources
from docrag.llm import OllamaUnavailable
from docrag.pipeline import EmptyIndex


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="docrag", description="Ask questions about your PDFs, with page citations")
    parser.add_argument(
        "--engine", choices=ENGINES, help="classic (hand-built) or langchain; default: RAG_ENGINE or classic"
    )
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("ingest", help="index the PDFs in the data directory")
    ask = sub.add_parser("ask", help="ask one question")
    ask.add_argument("question")
    sub.add_parser("eval", help="run the evaluation set")
    return parser


def _settings_for(args: argparse.Namespace, env: Mapping[str, str] = os.environ) -> Settings:
    """Environment settings, with --engine taking precedence over RAG_ENGINE."""
    return load_settings({**env, "RAG_ENGINE": args.engine} if args.engine else env)


def _run(command: str, args: argparse.Namespace) -> None:
    settings = _settings_for(args)
    engine = build_engine(settings)
    if command == "ingest":
        result = engine.ingest(sorted(settings.data_dir.glob("*.pdf")))
        for name, reason in result.skipped:
            print(f"warning: skipped {name} ({reason})", file=sys.stderr)
        print(f"Indexed {result.chunks} chunks ({engine.name} engine)")
    elif command == "ask":
        answer = engine.ask(args.question)
        print(answer.answer)
        for c in unique_sources(answer.citations):
            print(f"  [{c.n}] {c.doc} p.{c.page}" + (f" ({c.section})" if c.section else ""))
    else:
        from docrag.evaluate import main as run_eval

        run_eval(settings, engine)


def main(argv: list[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    try:
        _run(args.command, args)
    except (OllamaUnavailable, EmptyIndex, ValueError, FileNotFoundError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
