#!/usr/bin/env python3

import argparse
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from project.model_loader import load_model
from project.validation import run_validation


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run translation smoke checks")
    parser.add_argument("--require-trained", action="append", default=[],
                        choices=["bible", "ministry"], help="Fail if this mode uses the mock backend")
    args = parser.parse_args()
    for mode in ("bible", "ministry"):
        backend = load_model(mode).backend_name
        print(f"Smoke test backend ({mode}): {backend}")
        if mode in args.require_trained and backend == "mock":
            parser.exit(1, f"{mode} needs a trained backend for this check.\n")
    results = run_validation()
    for result in results:
        status = "PASS" if result.passed else "FAIL"
        print(f"{status}: {result.name}: {result.details}")
    raise SystemExit(0 if all(result.passed for result in results) else 1)
