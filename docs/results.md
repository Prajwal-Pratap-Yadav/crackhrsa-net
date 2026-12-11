# Results and manuscript table provenance

The files under `results/` are generated research artifacts. The repository cleanup does not rerun training or independently reproduce their reported values.

## Main summary

`results/paper_tables/P2_f1_summary.md` contains global and per-image F1 summaries across the four datasets. `results/tables/T1_main_benchmark.csv` contains the main benchmark metrics and per-seed values. The main global F1 summary uses the C1 checkpoint and the T_R1 threshold rule frozen on validation data.

## Manuscript-to-artifact map

| Manuscript item | Artifact source |
|---|---|
| Table I — datasets/annotation geometry | `data/splits_summary.json`; `results/tables/T20_annotation_geometry.csv` |
| Table II — master comparison | `results/paper_tables/P1_global_*.csv` |
| Tables III–IV — benchmark metrics and paired differences | `results/tables/T1_main_benchmark.csv`; `results/tables/T2_paired_differences.csv` |
| Table V — v2 selection | `configs/prereg/V2_SELECTION*.json`; `results/tables/T10b_v2_screening_on_test.csv` |
| Table VI — protocol offsets/consistency | `results/tables/T19_bridge_models.csv`; `results/paper_tables/P5_bridge_offsets.csv`; `results/paper_tables/P6_reported_consistency.csv` |
| Table VII — ablations and cost | `results/tables/T10_ablations.csv`; `tools/measure_cost.py` |
| Table VIII — photographs, external, and cross-dataset evaluation | `results/tables/T5_full_photographs.csv`; `results/tables/T6_external.csv`; `results/tables/T7_cross_dataset.csv` |
| Table IX — corruption evaluation | `results/tables/T8_corruptions.csv` |
| Table X — crack measurements | `results/tables/T11_measurements.csv` |
| Table XI — efficiency/cost | `results/tables/T13_efficiency.csv`; `results/paper_tables/P3_efficiency.csv` |
| Convergence and cap repeats | `results/tables/T14_convergence.csv`; `results/tables/T14b_cap_repeats.csv` |
| Threshold stability | `results/tables/T12_threshold_stability.csv` |

The publication-ready tables are available as CSV, Markdown, and/or LaTeX under `results/paper_tables/`.

## Comparability notes

- The primary re-evaluation rows use the study's validation-frozen operating-point protocol. Values quoted from earlier publications are reported values, not reruns under this study's protocol.
- The project includes a protocol audit at `results/paper_tables/P4_protocol_audit.md` and an internal-consistency analysis at `results/paper_tables/P6_reported_consistency.md`. Consult these before treating cross-paper numbers as directly comparable.
- The number of seeds differs across model/dataset entries. Always read the `n` column and per-seed values; do not assume every baseline has three seeds.
- Global and per-image aggregation are distinct conventions and are both reported. Do not mix them in a single comparison without explicitly labelling the convention.
- The repository's reported results are not a substitute for the underlying source data, trained weights, or an independent rerun.
