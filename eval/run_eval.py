"""Run the evaluation: python eval/run_eval.py [--engine langchain] (same as `docrag eval`)."""

import sys

from docrag.cli import main

if __name__ == "__main__":
    sys.exit(main([*sys.argv[1:], "eval"]))
