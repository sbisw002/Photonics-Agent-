# AgenI_pho — self-contained live demo

Everything needed to run the real silicon-photonics design agent is in THIS
folder. Every notebook resolves its imports from here (`from _setup import
REPO`), so there is no dependency on any sibling directory, installed package,
or original repo checkout. Copy this folder anywhere and it works.

## What runs

The agent makes real MPB eigenmode solves (design) and real MEEP FDTD
simulations (validation), with an Ollama `qwen2.5:7b` LLM making the judgment
calls. Nothing is stubbed. Each notebook has a Preflight cell that STOPS if the
real stack is absent, so an instant result can never be mistaken for a real run.

## Folder contents

```
_setup.py                 path bootstrap (every notebook imports this first)
code/                     the real agent: orchestrator/ schemas/ specialists/
invariants.py             Task 1 invariant checker (flat, plain-importable)
invariants_splitratio.py  Task 2 invariant checker (flat, plain-importable)
run_single_geometry.py    GEOMETRIES definitions used by notebook 02
run_split_ratio.py        TARGETS definitions used by notebooks 03 and 05
build_notebooks.py        regenerates the notebooks (optional)
results/                  reports get saved here when you run the notebooks
01..05_*_LIVE.ipynb       the notebooks
```

## Run order

| # | Notebook | Needs |
|---|----------|-------|
| 01 | `01_verify_state_LIVE.ipynb` — readiness + a real FEM solve | MEEP |
| 02 | `02_sensitivity_LIVE.ipynb` — Task 1 sensitivity agent | MEEP + Ollama |
| 03 | `03_splitratio_LIVE.ipynb` — Task 2 split-ratio design | MEEP + Ollama |
| 04 | `04_fdtd_smoke_LIVE.ipynb` — FDTD specialist in isolation | MEEP |
| 05 | `05_full_pipeline_LIVE.ipynb` — **MPB design + FDTD validation** | MEEP + Ollama |

Run 01 → 05. The one that answers "can the agent do a full design job including
FDTD" is **05** — but run **04** first so any FDTD issue shows up cheaply.

## Setup

```bash
conda activate photonics-agent        # MEEP/MPB importable
ollama serve                          # another terminal (for 02, 03, 05)
ollama pull qwen2.5:7b                # once
pip install jupyter pydantic
cd <this folder>
jupyter notebook                      # open a notebook, Run All
```

IMPORTANT: open each notebook in a FRESH Jupyter tab. Jupyter keeps old cell
contents in an already-open notebook even after you replace the file, which
causes "same error again" confusion. Close the tab (or Kernel -> Restart) to
pick up the real cells.

## Requirements

See `requirements.txt`. The heavy ones (MEEP/MPB) come from your conda env, not
pip; `pip install -r requirements.txt` covers the rest.
