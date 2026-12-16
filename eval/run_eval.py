"""Run the evaluation: python eval/run_eval.py (same as `niop-rag eval`)."""

import sys

from niop_rag.cli import main

if __name__ == "__main__":
    sys.exit(main(["eval"]))
