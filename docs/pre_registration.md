# Pre-registration and amendments

## Frozen record

The repository retains the phase-3 pre-registration record at `configs/prereg/PREREG.json`. The registry in `configs/prereg/_registry.json` records the SHA-256 digest, byte size, and creation time for the pre-registration and amendment artifacts. The accompanying `amendments.log` gives a chronological record of code-hash changes and registered decisions.

The pre-registration is dated 29 October 2026 in the project records. The repository preserves the original JSON and the subsequent amendment files rather than rewriting the registered plan into a retrospective description.

## Amendment history

The amendment log records eight amendments:

| Record | Project-log description |
|---|---|
| Amendment 01 | Core run plan and compute-limited schedule |
| Amendment 02 | Convergence/fairness repeats and validation-only v2 screening |
| Amendment 03 | Combination step following the first v2 candidate selection |
| Amendment 04 | Confirmation of the selected v2 configuration |
| Amendment 05 | Additional seeds for selected models/datasets |
| Amendment 06 | Ablations, path-transfer experiments, recipe check, and baseline completion |
| Amendment 07 | Registered convergence-rule repeats |
| Amendment 08 | Additional convergence-rule repeats |

The exact scope, dates, hashes, and decision rules are in the corresponding `AMENDMENT_*.json` files and `configs/prereg/amendments.log`. These summaries are navigational descriptions, not substitutes for the underlying records.

## Interpretation

The final repository contains the initial pre-registration and its amendments together. Later amendments should not be interpreted as if they were part of the original 29 October plan. When citing the protocol, distinguish:

1. the initially frozen plan;
2. each dated amendment and the changes it records; and
3. the resulting executed run matrix and final analysis artifacts.

The run matrix and current job specifications are under `configs/queue/`; the generated analysis tables are under `results/tables/` and `results/paper_tables/`.
