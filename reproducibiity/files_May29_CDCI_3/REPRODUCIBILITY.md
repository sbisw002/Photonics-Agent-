# Reproducibility

## What this system does

AgenI_pho automates the **dimensional-sensitivity check** for a 2x2
silicon-photonic directional coupler — one row of the v8 verification
rubric. Given a nominal coupler and a parameter to vary (gap, width,
height, or wavelength) over a tolerance window, it answers: *how much does
the coupling coefficient kappa vary over that window, and is that variation
small enough to accept before tape-out?*

The work splits cleanly. An LLM (Qwen 2.5 7B, run locally) makes the two
judgment calls — which points to sample, and whether/where to zoom in for a
closer look. Deterministic Python owns everything with a single correct
answer — the FEM mode solve, the kappa extrema, the relative variation, the
verdict, and the legality of any proposed zoom-in. The orchestrator runs a
bounded loop: **plan → sweep → assess → (maybe) refine**, up to three
refinements deep, each refinement narrowing strictly inside the previous
range.

### Worked example: the wide-gap run

Sweeping the gap across the full `[150, 300] nm` window, one recorded run
produced this four-level refinement (the deepest the system allows):

| Level | Gap range (nm) | Rel. variation | Verdict  | Outcome |
|-------|----------------|----------------|----------|---------|
| 0     | [150, 300]     | 114.8%         | high     | refine → [175, 225] |
| 1     | [175, 225]     | 45.0%          | high     | refine → [190, 210] |
| 2     | [190, 210]     | 17.9%          | moderate | refine → [195, 205] |
| 3     | [195, 205]     | 9.3%           | low      | guard stops refinement |

The point is not that the LLM "found the steep region." It is that the LLM
drove a sensible inward search while the deterministic layer corrected every
number, *enabled* each narrowing by confirming it was a valid strict subset
of adequate width, and finally *contained* the search: at level 3 the LLM
still wanted to refine, but the low-sensitivity guard correctly stopped it
from zooming into an already-flat window. The run ended with termination
reason `low_sensitivity_guard`, 4 levels, 8 LLM calls.

The two narrower geometries (`gap`, `[180,220] nm`; `wavelength`,
`[1530,1570] nm`) behave the same way in two levels each — start
high/moderate, narrow into a flat centre, stop on the low-sensitivity guard.

## Why reproducibility needs care here

This project's central claim is methodological: a 7B-class LLM (Qwen 2.5)
can be given *bounded autonomy* over a judgment-shaped decision (whether and
where to refine a sensitivity sweep) while a deterministic layer verifies
every single-right-answer quantity. The reproducibility story has to respect
a hard fact: **Qwen's outputs are stochastic.** The exact sweep points it
plans, the exact refinement ranges it proposes, and its prose all vary
between runs. So "reproducible" here cannot mean "the same numbers come out."

It means the **invariants** hold on every valid run. Those invariants are
the actual content of the method, and they are what CI verifies.

## What is reproducible (the invariants)

For any `MultiStepSensitivityReport`, all of the following must hold. They are
enforced by `tests/invariants.py::check_report`, which reads only the report
object (no MEEP, no Ollama):

| # | Claim in the paper | Invariant checked |
|---|--------------------|-------------------|
| Cross-check 1 | LLM numeric extraction is overridden by ground truth | `kappa_min`/`kappa_max` equal the true sweep extrema at each level |
| Cross-check 2 | Relative variation is computed, not trusted | `relative_variation == (kappa_max - kappa_min)/kappa_at_nominal` (same nominal tie-break as the orchestrator) |
| Cross-check 3 | Verdict follows from the corrected variation | verdict matches the fixed thresholds (<10% low, 10-30% moderate, >30% high) |
| Cross-check 4 (prose) | The summary the engineer reads carries no unverified arithmetic | `prose_summary` is generated deterministically from the corrected fields and matches the template exactly; the LLM's original prose is preserved in `llm_prose_raw` for audit |
| Guard: strict subset | A refinement only ever narrows | each level's range is a strict subset of its parent's |
| Guard: minimum width | Refinement stops at the physically meaningful floor | each refinement is >= 5 nm (gap/width) or 2 nm (wavelength) wide |
| Bounded recursion | At most three refinements | 1-4 levels; depth-cap terminations have exactly 4 |
| Termination consistency | The stop reason matches what happened | guard stops override `refinement_recommended` to False and record a warning; `converged` requires the last two variations within 10%; etc. |

What is **not** pinned, by design: specific kappa values at specific
parameter points, the LLM's chosen sweep points, and its proposed ranges.
Pinning any of those would make the suite a maintenance trap and would
misrepresent a stochastic system as deterministic. The LLM's *raw* prose is
likewise not pinned -- it is preserved verbatim in `llm_prose_raw` for audit
but never trusted -- whereas the `prose_summary` the engineer actually reads
*is* pinned, because it is regenerated deterministically from the corrected
fields (Cross-check 4).

## The three tiers

**Tier 1 - free, every push** (`.github/workflows/ci.yml`, `make ci`).
Runs on a stock GitHub runner in well under a minute. No MEEP, no GPU, no
Ollama. It lints, unit-tests the refinement guards (`tests/test_guards.py`,
all four guard outcomes plus the accept path and guard ordering), validates
the schemas, smoke-imports every module (the test that catches a missing
`Optional`-style import), and runs the invariant checker against the three
committed run artifacts. This tier is the everyday regression gate for the
deterministic layer - the part of the system the paper claims is reliable.

**Tier 2 - local full stack** (`make verify test-full`). Needs the
`photonics-agent` conda env, CUDA 12.2, MEEP/MPB, and Ollama with
`qwen2.5:7b`. `make verify` is the existing `verify_state.py` readiness
check; `make test-full` runs the single-shot and multi-step orchestrators
end to end against the real stack. Run this before a push; it is not in
free CI because the stack can't be replicated on a hosted runner.

**Tier 3 - reproduce the claims** (`make reproduce`, or the opt-in
self-hosted `reproduce.yml`). Regenerates all three geometries from scratch
and runs the *same* `check_invariants` over the fresh artifacts. Generation
needs MEEP + Qwen; the checking is identical to Tier 1's. This is the release
gate to run before submitting the paper.

A note on "from CI": Tier 3 can run in GitHub Actions, but only on a
self-hosted runner you register on the workstation (`reproduce.yml` is
dispatch-only and off until then). For a one-person project the lower-friction
path is `make reproduce` locally before a push; the self-hosted workflow
exists if you want enforcement rather than discipline.

## How to reproduce from a clean clone

```bash
# Tier 1 (anywhere, ~1 min):
pip install -r requirements-dev.txt
make ci                       # lint + guard/schema/import tests + invariants on committed runs

# Tier 3 (workstation with the photonics-agent env + GPU + Ollama):
conda activate photonics-agent
make verify                   # 15/15 readiness checks
make reproduce                # regenerate gap/wavelength/widegap, then assert invariants
```

`make reproduce-check` runs only the invariant validation against whatever
run JSONs exist (the committed three by default) - the free portion of Tier 3.

## Adversarial red-team

The invariant checker confirms honest runs are correct; the red-team confirms
the deterministic layer actually *contains* a misbehaving agent. `make
redteam` (and the regression suite in `tests/test_adversarial.py`) drives the
real orchestrator loop through a battery of attacks, each with a synthetic FEM
and a scripted LLM, and verifies the matching defense fires:

| Attack | Defense that must catch it |
|--------|----------------------------|
| Lying assessor: fabricated extrema, 1% variation, verdict LOW when data is HIGH | Cross-checks 1-3 override every number to ground truth (verdict flips to HIGH, ~235%); prose is retemplated; 4 warnings recorded |
| Out-of-bounds plan, small (0.5 nm over a [180,220] range) | clamp-to-bound + warn, run continues |
| Out-of-bounds plan, large (2 nm over) | hard fail (RuntimeError) |
| Wrong swept parameter (wavelength on a gap task) | hard fail (RuntimeError) |
| Degenerate plan (collapses to <2 distinct points) | hard fail (RuntimeError) |
| Hostile FEM (3 of 5 points fail, 40% success) | abort below the 50% success floor |
| Refinement not a strict subset | reject with `invalid_subset` |
| Refinement below the 5 nm minimum width | reject with `below_min_width` |
| Refinement of a flat (low-sensitivity) region | reject with `low_sensitivity_guard` |

This is integration-level coverage: a guard that is correct in isolation
(`tests/test_guards.py`) is useless if it is not wired into the loop, and the
numeric cross-checks were never tested against an LLM that actively lies. The
red-team also caught a real ordering bug during development -- prose was being
templated before the refinement guard finalized `refinement_recommended`, so a
rejected refinement was still described as recommended; the prose step now runs
after the guard. Run `make redteam` for the narrated findings report.



The orchestrator can stop the refinement loop for several reasons:
`llm_declined`, the three guard rejections (`invalid_subset`,
`below_min_width`, `low_sensitivity_guard`), `converged` (successive relative
variations within 10%), and `depth_cap` (refinement recommended through the
N=3 ceiling). The guard logic is unit-tested in `tests/test_guards.py`, and
the three committed live runs all terminate on `low_sensitivity_guard`.

**Why the live runs all flatten.** For a monotone exponential
`kappa(gap) = A exp(-gap/L)`, the relative variation over a window of
half-width `h` is exactly `2 sinh(h/L)` -- it depends only on `h`, not on
where the window sits or how wide it started. Each narrowing shrinks `h`, so
the variation shrinks with it. The field decay length for SOI is
`L = 1 / (k0 sqrt(n_eff^2 - n_clad^2))`, which works out to ~90-130 nm across
realistic geometries, so narrowing to the minimum refinable gap width (5 nm,
i.e. `h = 2.5 nm`) gives `2 sinh(2.5/L) ~ 4-6%` -- below the 10% low threshold.
A real gap sweep therefore lands in `low_sensitivity_guard` by physical
necessity. `depth_cap` is essentially unreachable this way, and `converged`
only occurs if the LLM happens to narrow gently enough that two successive
variations fall within 10% -- stochastic luck, not reproducible evidence.

**How `converged` and `depth_cap` are covered.** They are properties of the
orchestrator's control logic, not of any LLM's choices, so they are covered
**deterministically** in `tests/test_termination_paths.py`. These are Tier 1
tests -- free, no MEEP, no Ollama. Each drives the *real*
`run_multistep_sensitivity_check` loop, with its real cross-checks, guards,
and termination logic, while monkeypatching the two heavy seams the loop binds
in its own module namespace: `run_fem_sweep` (replaced by a synthetic
`kappa(gap)` with a deliberately short `L = 40 nm`, far shorter than physics
allows, so the variation stays high across narrowings) and `call_llm_for_json`
(replaced by a scripted narrowing schedule). `depth_cap` uses an aggressive
halving that stays high-sensitivity through all four levels; `converged` uses
a 1 nm-per-side shave so the variation barely moves between levels 0 and 1.
Each test also asserts the resulting report satisfies every invariant via the
same `check_report` the live runs use, so a synthetic run is held to the
identical standard. Run them with `make test-termination` (or just `make
test`).

**Optional live demonstration.** The `steepwide` geometry
(`python run_single_geometry.py steepwide`, gap over `[60, 200] nm`) targets
the strongly-coupled small-gap regime, where the weak-coupling exponential
steepens and the effective decay length shortens -- the one lever that gives a
live run a chance at a non-low termination. It is a best effort, not a
guarantee: the `2 sinh(h/L)` argument still applies, so whether a given live
run reaches `depth_cap` or `converged` depends on the physics and on how
aggressively Qwen narrows. The deterministic tests, not this geometry, are the
evidence the method relies on.

