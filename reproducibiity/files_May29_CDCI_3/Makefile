# AgenI_pho developer targets.
#
# Three tiers, matching .github/workflows and REPRODUCIBILITY.md:
#
#   Tier 1 (free, no MEEP/Qwen) ...... make lint test typecheck
#   Tier 2 (local, full stack) ....... make verify test-full      [needs conda env]
#   Tier 3 (reproduce paper claims) .. make reproduce             [needs conda env + GPU]
#
# Tiers 2 and 3 require the `photonics-agent` conda environment activated,
# CUDA 12.2, MEEP/MPB, and Ollama serving qwen2.5:7b. Tier 1 needs only
# `pip install -r requirements-dev.txt`.

PYTHON ?= python3
PYTHONPATH_CODE = PYTHONPATH=code

.PHONY: help dev lint typecheck test test-termination redteam ci verify test-full reproduce reproduce-check clean

help:
	@echo "Tier 1 (free):        make lint | test | test-termination | redteam | typecheck | ci"
	@echo "Tier 2 (local):       make verify | test-full                (needs conda env)"
	@echo "Tier 3 (reproduce):   make reproduce                          (needs conda env + GPU)"
	@echo "Other:                make dev | clean"

dev:
	$(PYTHON) -m pip install -r requirements-dev.txt

# ---- Tier 1: free, runs anywhere, no MEEP / no Qwen --------------------------
lint:
	ruff check .

typecheck:
	-mypy        # advisory: configured in pyproject.toml, never fails the build

test:
	$(PYTHON) -m pytest tests/

# Deterministic coverage of the converged / depth_cap / llm_declined
# termination paths. Drives the REAL orchestrator loop, cross-checks, and
# guards, with a synthetic FEM solver and a scripted LLM standing in for the
# two heavy dependencies -- so it needs neither MEEP nor Ollama and runs on the
# free tier. (Already included in `make test`; this target runs just these.)
test-termination:
	$(PYTHON) -m pytest tests/test_termination_paths.py -v

# Adversarial red-team: drive the real orchestrator with a misbehaving LLM and
# a hostile FEM, and report which deterministic defenses caught each attack.
# Free tier (synthetic FEM + scripted LLM). The same scenarios run as
# regression tests in tests/test_adversarial.py (part of `make test`).
redteam:
	$(PYTHON) tools/redteam_agent.py

# What the free CI workflow runs.
ci: lint test

# ---- Tier 2: local full stack (needs photonics-agent env) --------------------
verify:
	$(PYTHON) verify_state.py

# End-to-end orchestrator tests against the real MEEP + Qwen stack.
test-full:
	$(PYTHON) test_sensitivity_orchestrator.py
	$(PYTHON) test_multistep_orchestrator.py

# ---- Tier 3: reproduce the paper's claims ------------------------------------
# Regenerate all three geometries from scratch, then assert every run satisfies
# the invariants. The generation needs MEEP + Qwen; the checking does not.
reproduce:
	./run_all_geometries.sh
	$(PYTHON) tools/check_invariants.py "logs/multistep_multistep_*.json"

# Check invariants on whatever run artifacts already exist (committed anchors by
# default). This is the part of Tier 3 that runs for free in CI.
reproduce-check:
	$(PYTHON) tools/check_invariants.py "logs/multistep_multistep_*.json"

clean:
	rm -rf .pytest_cache .mypy_cache .ruff_cache
	find . -type d -name __pycache__ -prune -exec rm -rf {} +
