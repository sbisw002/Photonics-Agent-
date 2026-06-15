#!/usr/bin/env python3
"""
Generate the LIVE notebooks for this self-contained agent demo.

Every notebook starts with `from _setup import REPO`, which puts the local
code/ package and this folder on sys.path. So all imports -- the real agent,
the solvers, and the flat invariant checkers -- resolve from THIS folder only,
with no sibling-directory or installed-package dependency.

Run:  python build_notebooks.py
"""
from pathlib import Path
import nbformat
from nbformat.v4 import new_notebook, new_markdown_cell, new_code_cell

HERE = Path(__file__).resolve().parent

BOOTSTRAP = '''\
# Self-contained bootstrap: puts THIS folder's code/ and checkers on the path.
from _setup import REPO
import sys, time, json
from pathlib import Path
from datetime import datetime
RESULTS = REPO / "results"; RESULTS.mkdir(exist_ok=True)
print("demo folder:", REPO)
'''


def preflight(need_ollama, need_fdtd):
    L = [
        "# Preflight: the real-vs-pretend gate. Stops if the real stack is absent.",
        "ok = True",
        "def _ok(l,d=''): print(f'  [OK]   {l}'+(f'  ({d})' if d else ''))",
        "def _bad(l,d=''):",
        "    global ok; ok=False; print(f'  [MISS] {l}'+(f'  -- {d}' if d else ''))",
        "print('Preflight:\\n')",
        "try:",
        "    import meep as mp",
        "    from meep import mpb  # noqa: F401",
        "    _ok('MEEP + MPB', getattr(mp,'__version__','?'))",
        "except Exception as e:",
        "    _bad('MEEP + MPB import', f'{type(e).__name__}: {e}')",
    ]
    if need_ollama:
        L += [
            "try:",
            "    import ollama",
            "    ms=[m.get('model') or m.get('name') for m in ollama.list().get('models',[])]",
            "    _ok('Ollama qwen2.5:7b','present') if any('qwen2.5:7b' in (m or '') for m in ms) \\",
            "        else _bad('Ollama qwen2.5:7b', f'not in {ms}; ollama pull qwen2.5:7b')",
            "except Exception as e:",
            "    _bad('Ollama reachable', f'{type(e).__name__}: {e}; is ollama serve up?')",
        ]
    L += [
        "if ok:",
        "    try:",
        "        from schemas.fem_schemas import FEMCrossSectionInput",
        "        from specialists.fem_modesolver import compute_fem_supermodes",
        "        t0=time.time()",
        "        r=compute_fem_supermodes(FEMCrossSectionInput(",
        "            waveguide_width_nm=500,waveguide_height_nm=220,gap_nm=200,wavelength_nm=1550))",
        "        assert r.kappa_per_um>0 and r.well_confined",
        "        _ok('Real MPB solve @ nominal', f'kappa={r.kappa_per_um:.4f}/um, {time.time()-t0:.1f}s')",
        "    except Exception as e:",
        "        _bad('Real MPB solve', f'{type(e).__name__}: {e}')",
    ]
    if need_fdtd:
        L += [
            "if ok:",
            "    try:",
            "        from specialists.fdtd_coupler import run_fdtd_coupler  # noqa: F401",
            "        _ok('FDTD specialist import','ready')",
            "    except Exception as e:",
            "        _bad('FDTD specialist import', f'{type(e).__name__}: {e}')",
        ]
    L += [
        "print()",
        "assert ok, 'Preflight failed: real stack not available. Refusing to fake a result.'",
        "print('Preflight PASSED -- real stack live.')",
    ]
    return "\n".join(L)


SAVE = '''\
def save_report(report, name):
    p = RESULTS / f"{name}_{datetime.now():%Y%m%d_%H%M%S}.json"
    p.write_text(report.model_dump_json(indent=2)); print(f"\\nsaved -> {p}"); return p
'''


def verify_state():
    return [
        new_markdown_cell("## Real readiness check + a real FEM solve"),
        new_code_cell(
            "from schemas.fem_schemas import FEMCrossSectionInput\n"
            "from specialists.fem_modesolver import compute_fem_supermodes\n"
            "for gap in (150, 200, 250):\n"
            "    t0=time.time()\n"
            "    r=compute_fem_supermodes(FEMCrossSectionInput(waveguide_width_nm=500,\n"
            "        waveguide_height_nm=220, gap_nm=gap, wavelength_nm=1550))\n"
            "    print(f'gap={gap}nm -> kappa={r.kappa_per_um:.4f}/um  n_even={r.n_eff_even:.4f} '\n"
            "          f'n_odd={r.n_eff_odd:.4f}  ({time.time()-t0:.1f}s)')\n"
            "print('\\nIf these took real seconds and kappa falls with gap, MPB is working.')"),
    ]


def sensitivity():
    return [
        new_markdown_cell("## Task 1: real multi-step sensitivity run"),
        new_code_cell(
            "from orchestrator.sensitivity import run_multistep_sensitivity_check\n"
            "from run_single_geometry import GEOMETRIES\n"
            "print('geometries:', list(GEOMETRIES.keys()))\n"
            "task = GEOMETRIES['widegap']\n"
            "t0=time.time()\n"
            "report = run_multistep_sensitivity_check(task, verbose=True)\n"
            "print(f'\\nTOTAL WALL TIME: {time.time()-t0:.1f} s')"),
        new_markdown_cell("## Inspect levels + validate invariants (flat import)"),
        new_code_cell(
            "print(f'termination: {report.termination_reason.value}, levels: {len(report.levels)}, "
            "LLM calls: {report.llm_call_count}')\n"
            "for L in report.levels:\n"
            "    a=L.assessment\n"
            "    print(f'  L{L.level}: gap [{L.range_min:.0f},{L.range_max:.0f}] "
            "rel_var={a.relative_variation*100:.1f}% verdict={a.verdict.value} refine={a.refinement_recommended}')\n"
            "from invariants import check_report   # resolves from THIS folder\n"
            "print('invariant violations:', check_report(report) or 'NONE -- all held')\n"
            "save_report(report, 'sensitivity_widegap')"),
    ]


def splitratio():
    return [
        new_markdown_cell("## Task 2: real split-ratio design (MPB)"),
        new_code_cell(
            "from orchestrator.splitratio import run_split_ratio_solve\n"
            "from run_split_ratio import TARGETS\n"
            "print('targets:', list(TARGETS.keys()))\n"
            "task = TARGETS['splitter_5050']\n"
            "t0=time.time()\n"
            "report = run_split_ratio_solve(task, verbose=True)\n"
            "print(f'\\nTOTAL WALL TIME: {time.time()-t0:.1f} s')"),
        new_markdown_cell("## Inspect trajectory + validate invariants"),
        new_code_cell(
            "print(f'termination: {report.termination_reason.value}, converged: {report.converged}')\n"
            "for s in report.steps:\n"
            "    print(f'  iter {s.iteration}: gap={s.gap_nm:.1f} kappa={s.kappa_per_um:.4f} "
            "L={s.length_um:.3f}um P={s.cross_fraction:.4f}')\n"
            "if report.converged:\n"
            "    print(f'SOLUTION gap={report.solution_gap_nm:.1f}nm L={report.solution_length_um:.3f}um "
            "P={report.solution_cross_fraction:.4f}')\n"
            "from invariants_splitratio import check_split_ratio_report\n"
            "print('invariant violations:', check_split_ratio_report(report) or 'NONE -- all held')\n"
            "save_report(report, 'splitratio_5050')"),
    ]


def fdtd_smoke():
    return [
        new_markdown_cell("## FDTD smoke test (run before the full pipeline)"),
        new_code_cell(
            "from schemas.fem_schemas import FEMCrossSectionInput\n"
            "from schemas.fdtd_schemas import FDTDCouplerInput\n"
            "from specialists.fdtd_coupler import run_fdtd_coupler\n"
            "cs=FEMCrossSectionInput(waveguide_width_nm=500,waveguide_height_nm=220,gap_nm=200,wavelength_nm=1550)\n"
            "print('Single run (gap=200nm, L=5um, 2D):')\n"
            "one=run_fdtd_coupler(FDTDCouplerInput(cross_section=cs,coupling_length_um=5.0,\n"
            "    dimensions=2,resolution=20), verbose=True)\n"
            "print(f'  through={one.through_fraction:.4f} cross={one.cross_fraction:.4f} "
            "transmission={one.total_transmission:.3f}')"),
        new_markdown_cell("## Length sweep -- the physical sanity check"),
        new_code_cell(
            "print(f\"{'L(um)':>7} {'cross':>8} {'through':>8} {'trans':>7}\")\n"
            "for L in (1.0,3.0,6.0,10.0):\n"
            "    r=run_fdtd_coupler(FDTDCouplerInput(cross_section=cs,coupling_length_um=L,\n"
            "        dimensions=2,resolution=20), verbose=False)\n"
            "    print(f'  {L:7.1f} {r.cross_fraction:8.4f} {r.through_fraction:8.4f} {r.total_transmission:7.3f}')\n"
            "print('\\nCross changing with L + high transmission = FDTD working.')"),
    ]


def full_pipeline():
    return [
        new_markdown_cell("## FULL PIPELINE: slab-2D MPB design -> FDTD sweep-fit validation"),
        new_code_cell(
            "from orchestrator.splitratio import run_split_ratio_solve\n"
            "from run_split_ratio import TARGETS\n"
            "task = TARGETS['splitter_5050']\n"
            "t0=time.time()\n"
            "# use_slab2d_design=True: design kappa in the SAME effective-index model\n"
            "# the FDTD uses, so the two agree (verified ~5%). Validation runs a\n"
            "# multi-length FDTD sweep and fits sin^2(kappa*L + phi) to separate\n"
            "# kappa from the constant phase offset.\n"
            "report = run_split_ratio_solve(task, verbose=True,\n"
            "    use_slab2d_design=True,\n"
            "    validate_with_fdtd=True, fdtd_dimensions=2, fdtd_resolution=20,\n"
            "    fdtd_sweep_fit=True, fdtd_n_sweep=5,\n"
            "    phi_lead_in_length_um=2.85,   # measured lead-in length (phi = kappa*L_extra)\n"
            "    confirm_corrected_with_fdtd=True)\n"
            "print(f'\\nTOTAL WALL TIME (design + FDTD sweep + confirm): {time.time()-t0:.1f} s')"),
        new_markdown_cell("## Headline: design kappa vs FDTD-fitted kappa"),
        new_code_cell(
            "print('DESIGN (slab-2D MPB):')\n"
            "print(f'  termination={report.termination_reason.value}, "
            "converged={report.converged}, fell_back={report.fell_back_to_best_feasible}')\n"
            "if report.solution_gap_nm is None:\n"
            "    print('  No feasible design; FDTD did not run.')\n"
            "    for s in report.steps:\n"
            "        print(f'    iter {s.iteration}: gap={s.gap_nm:.1f} L={s.length_um:.3f} "
            "P={s.cross_fraction:.4f}')\n"
            "else:\n"
            "    print(f'  gap={report.solution_gap_nm:.1f}nm  L={report.solution_length_um:.3f}um')\n"
            "    print(f'  design kappa = {report.solution_kappa_per_um:.4f}/um')\n"
            "    print(f'  predicted cross = {report.solution_cross_fraction:.4f}')\n"
            "    print('VALIDATION (FDTD sweep-fit):')\n"
            "    print(f'  measured cross @ design L = {report.fdtd_cross_fraction}')\n"
            "    print(f'  fitted kappa = {report.fdtd_kappa_per_um}')\n"
            "    print(f'  fitted phi   = {report.fdtd_phi_rad} rad')\n"
            "    print(f'  fitted m     = {report.fdtd_fit_m}')\n"
            "    print(f'  fit R^2      = {report.fdtd_fit_r2}')\n"
            "    print(f'  kappa ratio FDTD/design = {report.fdtd_vs_mpb_kappa_ratio}')\n"
            "    if report.fdtd_vs_mpb_kappa_ratio is not None:\n"
            "        dev = abs(report.fdtd_vs_mpb_kappa_ratio - 1.0)\n"
            "        print('  VALIDATION:', 'AGREE -- design validated' if dev < 0.1\n"
            "              else f'DISAGREE by {dev*100:.0f}% in kappa -- investigate')\n"
            "    if report.corrected_length_um is not None:\n"
            "        print('PHI-CORRECTION (deliver true target):')\n"
            "        print(f'  L_extra = {report.phi_lead_in_length_um:.3f} um')\n"
            "        print(f'  uncorrected L = {report.solution_length_um:.3f} um')\n"
            "        print(f'  corrected   L* = {report.corrected_length_um:.3f} um')\n"
            "        if report.corrected_confirm_cross_fraction is not None:\n"
            "            print(f'  FDTD @ L* cross = {report.corrected_confirm_cross_fraction:.4f} "
            "(target {task.target_cross_fraction:.4f}, err {report.corrected_confirm_abs_error:.4f})')\n"
            "save_report(report, 'full_pipeline_5050')"),
    ]


SPECS = {
    "01_verify_state_LIVE.ipynb": ("Environment + real FEM solve", False, False, verify_state),
    "02_sensitivity_LIVE.ipynb": ("Task 1: dimensional sensitivity", True, False, sensitivity),
    "03_splitratio_LIVE.ipynb": ("Task 2: split-ratio design", True, False, splitratio),
    "04_fdtd_smoke_LIVE.ipynb": ("FDTD smoke test", False, True, fdtd_smoke),
    "05_full_pipeline_LIVE.ipynb": ("Full pipeline: MPB design + FDTD validation", True, True, full_pipeline),
}


def build():
    for name, (title, need_ollama, need_fdtd, body) in SPECS.items():
        cells = [
            new_markdown_cell(
                f"# {title} — LIVE\n\n"
                "**Runs the real stack — nothing is stubbed.** Self-contained: every "
                "import resolves from this folder (`from _setup import REPO`). Requires "
                "the photonics-agent env (MEEP/MPB"
                + (", Ollama serving `qwen2.5:7b`" if need_ollama else "") + "). The "
                "Preflight cell stops if the real stack is absent. Expect minutes, not seconds."),
            new_markdown_cell("## Bootstrap + preflight"),
            new_code_cell(BOOTSTRAP),
            new_code_cell(preflight(need_ollama, need_fdtd)),
            new_code_cell(SAVE),
        ]
        cells += body()
        nb = new_notebook()
        nb["cells"] = cells
        nb["metadata"] = {"kernelspec": {"display_name": "Python 3", "language": "python",
                          "name": "python3"}, "language_info": {"name": "python"}}
        nbformat.write(nb, str(HERE / name))
        print(f"  built {name}")
    print(f"\n{len(SPECS)} notebooks written.")


if __name__ == "__main__":
    build()
