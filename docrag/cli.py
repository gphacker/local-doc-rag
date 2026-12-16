"""Command line: docrag ingest | ask "<question>" | eval"""

from __future__ import annotations

import argparse
import sys

from docrag.config import load_settings
from docrag.generate import unique_sources
from docrag.ingest import ingest
from docrag.llm import OllamaClient, OllamaUnavailable
from docrag.pipeline import EmptyIndex, answer_question
from docrag.store import VectorStore


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="docrag", description="Ask questions about your PDFs, with page citations")
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("ingest", help="index the PDFs in the data directory")
    ask = sub.add_parser("ask", help="ask one question")
    ask.add_argument("question")
    sub.add_parser("eval", help="run the evaluation set")
    return parser


def _run(command: str, args: argparse.Namespace) -> None:
    settings = load_settings()
    llm = OllamaClient(settings.ollama_url, settings.chat_model, settings.embed_model)
    store = VectorStore(settings.db_dir, settings.collection)
    if command == "ingest":
        result = ingest(sorted(settings.data_dir.glob("*.pdf")), settings, llm, store)
        for name, reason in result.skipped:
            print(f"warning: skipped {name} ({reason})", file=sys.stderr)
        print(f"Indexed {result.chunks} chunks")
    elif command == "ask":
        answer = answer_question(args.question, settings, llm, store)
        print(answer.answer)
        for c in unique_sources(answer.citations):
            print(f"  [{c.n}] {c.doc} p.{c.page}" + (f" ({c.section})" if c.section else ""))
    else:
        from docrag.evaluate import main as run_eval

        run_eval(settings, llm, store)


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
