"""
Shared path setup for the self-contained agent demo.

Every notebook's first code cell does:  from _setup import REPO
This puts the local code/ package and this folder on sys.path, so that:
  - from orchestrator.splitratio import run_split_ratio_solve   (real agent)
  - from invariants import check_report                          (flat checker)
both resolve, with no dependency on any sibling directory or installed package.
"""
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parent
for p in (REPO / "code", REPO):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))
