"""
04_benchmark_tempo_lung.py
=========================
Reproduces Figure 1 and the TEMPO LUNG (N=167) Phase 3 external validation
benchmark table, saving outputs to `figures/` and `results/results_summary.json`.

Usage (from repository root):
    python scripts/04_validate_tempo_lung.py
"""

import os
import sys

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from src.phase3_tempo_lung_validation import main

if __name__ == "__main__":
    main()
