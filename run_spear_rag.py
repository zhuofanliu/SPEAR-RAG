"""SPEAR-RAG main pipeline entry point.

Usage:
    python run_spear_rag.py --run_mode train --data <path> ...
"""

from config import build_arg_parser
from spear_rag.pipeline import run_pipeline


def main():
    run_pipeline(build_arg_parser().parse_args())


if __name__ == "__main__":
    main()
