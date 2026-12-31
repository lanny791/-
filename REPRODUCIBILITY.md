# Reproducing the PACE comparisons

Use the [installation and data checks](README.md) first. Commands below assume the default output directory. Use a fresh output root for an independent run. Keep the code and configuration fixed across stages because the audit checks input and source fingerprints.

## 1. Reference jobs

```bash
python -m rehab run E1-m1 E1-m2 E1-m3 E1-m4 E1-m5 E1-m6 E2-et
python -m rehab ensemble
python -m rehab run E6-lodo-IRDS E6-lodo-KIMORE E6-lodo-UIPRMD
python -m rehab verify
python -m rehab run E3-film_none E3-head_task E3-inp_rel E8-params
```

The ensemble combines the neural and tree outputs with equal weights. E6 uses the original source tasks. The matched label-polarity comparison uses P2 below.

## 2. Matched comparisons and prediction heads

```bash
python -m rehab.supplement.run check --gpus 0,1
python -m rehab.supplement.run run --gpus 0,1 --threads 4
python -m rehab.supplement.run audit
python -m rehab.supplement.heads check
CUDA_VISIBLE_DEVICES=0 python -m rehab.supplement.heads run
python -m rehab.supplement.heads report
```

Use `--gpus 0` on a single GPU. The audit prints the report directory and records its name in `outputs/supplement/latest.json`. The head experiment reuses existing predictions and evaluates training seeds 0, 2 and 4.

## 3. Statistical comparisons and diagnostics

Obtain the published `accuracy_ensemble.csv` from Rehab-Pile. Set its path in the command below. Both commands require fresh destinations.

```bash
report=$(python -c "import json; print(json.load(open('outputs/supplement/latest.json'))['report'])")
python -m rehab.paired --metrics "outputs/supplement/reports/$report/task_metrics.csv" --baseline data/official_results/accuracy_ensemble.csv --out outputs/paired
python -m analysis.diagnostics --out outputs/diagnostics.json
```

| Manuscript | Inputs or outputs |
| --- | --- |
| Table 1 | Task metadata and test masks in the prepared data. Count each annotated task separately. |
| Table 2 | E1 configurations in `configs/jobs.json` and parameter counts from E8 |
| Table 3 | P0, `shared` versus `local` in the audit's `task_metrics.csv` |
| Table 4 | P2, `transfer_raw` versus `transfer_aligned` and `source_rules.csv` |
| Table 5 | `outputs/heads/tasks.csv` for protocol, task-specific and random heads |
| Table 6 | Seed-0 E1-m1 and E3 ablations |
| Table 7 | P1 tree arms and their fusion with shared or local networks, plus `outputs/paired/matched25.csv` |
| Table 8 | E8 parameter counts and per-member timing. Timing depends on hardware and the synthetic input shape. |
| Section 4.2.2 and Table B.1 | `outputs/paired/results.csv` and `tasks.csv`. Holm correction uses the ordered p-values in each comparison family. |
| Section 4.3.3 and Table B.3 | `outputs/diagnostics.json`, grouped by task |

Average valid folds within each task before taking the unweighted task mean. The classification analysis covers 39 tasks, including 35 movement quality tasks. The indirect comparison with published accuracies uses 25 tasks. Summarize regression errors within each dataset because the score scales differ.

## Reading the diagnostic output

The analysis reads the original six E1 predictions and the audited P0 and P1 jobs. It checks the audit and receipt hashes, supplementary prediction files and test indices. It requires no training. Metrics are averaged over folds and repetitions. Accuracy and balanced accuracy are fractions.

- `neural_*` uses the shared networks alone. `dataset_*` and `task_*` add trees trained with dataset-wide and task-wise participant exclusion, respectively. Compare `task_acc` with `dataset_acc` to count IRDS exercises that improve when the exclusion rule changes.
- `class_counts` counts labels in the task data. `task_class0_fraction` measures how often the fused prediction selects class 0. These distinguish class imbalance from prediction collapse in GGFV.
- `same_sign_larger_tree_error` is the mean fraction of test records for which the neural and tree residuals have the same nonzero sign and the tree residual has larger magnitude. The tree uses task-wise exclusion.
- For Table A.4, subtract the ordinary metric from its `normalized_` counterpart for each of `neural`, `dataset` and `task`. The alternative restricts the logits to valid classes before softmax. Use the `separate_` prefix for dataset-specific training. Multiply accuracy and balanced accuracy differences by 100 for percentage points.
- `training_sizes` and `test_sizes` list record counts by fold. They describe the neural training split and the published test masks.
