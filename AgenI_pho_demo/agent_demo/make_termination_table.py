#!/usr/bin/env python3
"""
Termination-paths summary table from all saved split-ratio / sensitivity runs.
Emits a LaTeX table (IEEE style) + prints it. Reads results/*.json.
Non-data structural fallback: if no runs are present, prints the schema-defined
set of termination reasons so the table can still be drafted.
"""
from _setup import REPO
import json
from pathlib import Path
from collections import Counter

RESULTS = REPO / "results"
rows = []
for p in sorted(RESULTS.glob("*.json")):
    try:
        r = json.loads(p.read_text())
    except Exception:
        continue
    if not isinstance(r, dict):
        continue  # e.g. phi_vs_gap.json is a list, not a report
    term = r.get("termination_reason")
    if term is None:
        continue
    rows.append({
        "file": p.name,
        "termination": term,
        "converged": r.get("converged"),
        "fell_back": r.get("fell_back_to_best_feasible"),
        "n_steps": len(r.get("steps", [])) or len(r.get("levels", [])),
        "llm_calls": r.get("llm_call_count"),
    })

if not rows:
    print("No runs with a termination_reason found in results/.")
    print("Known termination reasons (from schema): converged, depth_cap,")
    print("llm_declined, below_min_width, out_of_bounds, oscillation_cap.")
else:
    counts = Counter(r["termination"] for r in rows)
    print("Termination-path summary:")
    for k, v in counts.items():
        print(f"  {k}: {v}")
    # LaTeX (IEEE table)
    tex = REPO / "figures" / "table_terminations.tex"
    tex.parent.mkdir(exist_ok=True)
    lines = [
        r"\begin{table}[t]", r"\centering",
        r"\caption{Observed termination paths across agent runs.}",
        r"\label{tab:terminations}",
        r"\begin{tabular}{lcccc}", r"\hline",
        r"Termination & Converged & Fell back & Steps & LLM calls \\", r"\hline",
    ]
    for r in rows:
        lines.append(
            f"{r['termination'].replace('_',' ')} & "
            f"{'yes' if r['converged'] else 'no'} & "
            f"{'yes' if r['fell_back'] else 'no'} & "
            f"{r['n_steps']} & {r['llm_calls'] if r['llm_calls'] is not None else '-'} \\\\")
    lines += [r"\hline", r"\end{tabular}", r"\end{table}"]
    tex.write_text("\n".join(lines))
    print(f"\nwrote {tex}")
    print("\n".join(lines))
