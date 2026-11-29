"""Measure warmed single-pair prediction latency for the local model."""

from __future__ import annotations

import sys
from pathlib import Path
from statistics import mean
from time import perf_counter

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.predict import predict


RESUME = (
    "PROFILE\nData engineer with Python and SQL experience\n\n"
    "SKILLS\nPython; SQL; pandas; TensorFlow\n\n"
    "EXPERIENCE\n5 years as a data engineer\n\n"
    "EDUCATION\nBachelor's degree in computer science"
)
JOB_DESCRIPTION = (
    "Data Engineer\nRole family: data and machine learning\n"
    "Minimum experience: 4 years.\n"
    "Required skills: Python, SQL and pandas.\n"
    "Preferred skills: TensorFlow.\n"
    "Education: bachelor's degree required."
)
BENCHMARK_CALLS = 20


def main() -> None:
    """Exclude model-loading and explanation initialization from warmed latency."""
    predict(RESUME, JOB_DESCRIPTION)
    elapsed = []
    for _ in range(BENCHMARK_CALLS):
        started = perf_counter()
        predict(RESUME, JOB_DESCRIPTION)
        elapsed.append((perf_counter() - started) * 1000)
    print(f"Calls after warm-up: {BENCHMARK_CALLS}")
    print(f"Mean latency: {mean(elapsed):.2f} ms")
    print(f"P95 latency: {np.percentile(elapsed, 95):.2f} ms")


if __name__ == "__main__":
    main()
