# AgenI\_pho — An LLM-Orchestrated Directional-Coupler Design Agent

Companion code and data for the manuscript *"An LLM-Orchestrated Agent for
Directional-Coupler Design with Self-Consistent Eigenmode and FDTD Validation."*

A large language model (Qwen 2.5, 7B) **orchestrates** the design of a
silicon-on-insulator 2×2 directional coupler but performs **no physics itself**:
it proposes candidate geometries and judges convergence, while deterministic
solvers own every numerical quantity. A frequency-domain eigenmode solver (MPB)
supplies the coupling coefficient κ for design, and an independent
finite-difference time-domain solver (MEEP) validates each design. A closed-loop
phase correction then delivers the target split.

## What this repository contains

```
agent_demo/      self-contained agent: orchestrator, solver wrappers, notebooks,
                 figure tooling, and the real results behind the paper's figures
derivation/      LaTeX derivation of beta_c = pi (n_even - n_odd)/lambda
```

The `agent_demo/` folder is flat and self-contained: every module imports by
plain name via `_setup.py`, with no installed-package or sibling-directory
dependency.

## Reproducing the results

The agent requires a working **MPB + MEEP** install (with MPI) and an **Ollama**
server running Qwen 2.5 7B for the orchestration calls. With those present, from
inside `agent_demo/`:

| Step | Command | Produces |
|------|---------|----------|
| Sensitivity / convergence | run `02_sensitivity_LIVE.ipynb` | `results/sensitivity_*.json` |
| Calibration across gaps | `python measure_phi_vs_gap.py` | `results/phi_vs_gap.json` |
| Full design→validate→correct loop | run `05_full_pipeline_LIVE.ipynb` | `results/full_pipeline_*.json` |
| Paper figures | run `06_figures_JQE.ipynb` | `figures/*.pdf`, `*.png` |

The `results/` JSONs from our own runs are included, so `06_figures_JQE.ipynb`
regenerates the paper figures without re-running the solvers.

## Key result

Matching the dimensionality of the design and validation models reduces a 2.3×
discrepancy in κ to under 5%. The residual is a single constant lead-in phase,
φ = κ·L_extra, with L_extra = 2.837 ± 0.011 µm found invariant across a
factor-of-two range in κ. A closed-loop correction using the validated (κ, φ)
delivers a 50/50 split to an FDTD-measured cross fraction of 0.498 (target
0.500).

## Scope and limitations

**All results are self-consistent within a 2D effective-index model.** The
slab-projected eigenmode solve and the 2D FDTD agree by construction, and the
confirming FDTD uses the same 2D model the correction was fit against. The
reported 0.498 delivered split is therefore a statement of self-consistency
within that model, **not** a prediction of a fabricated three-dimensional
device. Extending the loop to full 3D eigenmode and 3D FDTD validation is the
natural next step and the prerequisite for any fabrication-accuracy claim.

## Software

- [MPB](https://github.com/NanoComp/mpb) — eigenmode solver (Johnson &
  Joannopoulos, *Opt. Express* **8**, 173–190, 2001)
- [MEEP](https://github.com/NanoComp/meep) — FDTD solver (Oskooi *et al.*,
  *Comput. Phys. Commun.* **181**, 687–702, 2010)
- [Ollama](https://ollama.com) running Qwen 2.5 7B for orchestration

Python dependencies are listed in `agent_demo/requirements.txt`.

## Citation

If you use this code, please cite the accompanying manuscript. See `derivation/`
and the paper's bibliography for the coupled-mode-theory references the method
builds on.

## License

See [LICENSE](LICENSE).
