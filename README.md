# AP Digital Twin for Wi-Fi RTT/RSS Indoor Positioning

Machine/deep learning AP-link digital twin for Wi-Fi RSS/RTT indoor positioning using geometry, floor-plan features, and multi-scenario evaluation.

AP-Twin builds AP–RP link datasets, extracts geometry and floorplan features, and evaluates machine-learning and deep-learning models that predict Wi-Fi RSS and RTT. The study does not compare the learned predictors with propagation-equation or path-loss baselines.

## Related Publication

Hafiz M. Asif, Mahmoud Elsanhoury, Naser Tarhuni, and Waseem Iqbal, “AP-Twin: Predictive Indoor Wi-Fi RSS/RTT Data Using ML/DL Algorithms and Floorplan Features,” accepted for the 15th International Conference on Networks, Communication and Computing (ICNCC 2026), Kuala Lumpur, Malaysia, December 10–12, 2026. A DOI has not yet been assigned.

```bibtex
@inproceedings{asif2026aptwin,
  author    = {Asif, Hafiz M. and Elsanhoury, Mahmoud and Tarhuni, Naser and Iqbal, Waseem},
  title     = {{AP-Twin}: Predictive Indoor {Wi-Fi RSS/RTT} Data Using {ML/DL} Algorithms and Floorplan Features},
  booktitle = {{15th International Conference on Networks, Communication and Computing (ICNCC 2026), Kuala Lumpur, Malaysia, December 10–12, 2026}},
  year      = {2026},
  note      = {Accepted for publication}
}
```

For the repository itself, see [Software citation](#23-software-citation).

## Dataset Attribution

This repository uses two publicly available Wi-Fi RTT/RSS indoor positioning dataset batches released by Feng, Nguyen, and Luo. Both contain Wi-Fi Round-Trip Time (RTT) and Received Signal Strength (RSS) measurements with ground-truth reference positions.

- Batch 1 (DOI: `10.5281/zenodo.11558192`): Building, Office, and Apartment.
- Batch 2 (DOI: `10.5281/zenodo.11558792`): Lecture Theatre, Corridor, and Office2 (called Office in the second source dataset).

Please cite both source datasets and the associated Batch 1 journal article when using this repository or its results:

```bibtex
@dataset{feng2024wifi,
  author    = {Feng, Xu and Nguyen, Khuong An and Luo, Zhiyuan},
  title     = {WiFi RTT RSS dataset for indoor positioning},
  year      = {2024},
  publisher = {Zenodo},
  doi       = {10.5281/zenodo.11558192}
}

@dataset{feng2024wifi_batch2,
  author    = {Feng, Xu and Nguyen, Khuong An and Luo, Zhiyuan},
  title     = {{WiFi RSS \& RTT} dataset with different {LOS} conditions for indoor positioning},
  year      = {2024},
  publisher = {Zenodo},
  doi       = {10.5281/zenodo.11558792}
}

@article{feng2023wifi,
  title     = {WiFi round-trip time (RTT) fingerprinting: an analysis of the properties and the performance in non-line-of-sight environments},
  author    = {Feng, Xu and Nguyen, Khuong An and Luo, Zhiyuan},
  journal   = {Journal of Location Based Services},
  volume    = {17},
  number    = {4},
  pages     = {307--339},
  year      = {2023},
  publisher = {Taylor \& Francis},
  doi       = {10.1080/17489725.2023.2239748}
}

```

## 1. Scientific scope

The goal is to predict valid Wi-Fi Access Point to Reference Point measurements across six indoor scenarios.

The target variables are:

- **RSS**: Received Signal Strength, measured in dBm.
- **RTT**: Wi-Fi Round-Trip Time ranging estimate, represented in meters.

The input information includes:

- receiver coordinates,
- AP coordinates,
- AP-RP relative geometry,
- distance,
- LOS/NLOS indicators,
- wall-obstruction features,
- endpoint wall-context features,
- LAMS image-like floor-plan representations for the CNN branch.

The basic modeling idea is:

```text
AP position + RP position + geometry + floor-plan context  ->  RSS / RTT behavior
```

This is called an **AP digital twin** because the model learns how access points behave spatially across indoor reference points under different environmental layouts.

---

## 2. Six indoor scenarios

The benchmark contains six indoor scenarios from two dataset batches.

| Scenario | Batch | Coordinate block | General character |
|---|---:|---|---|
| `building` | batch 1 | floor | Large full-floor environment |
| `office` | batch 1 | office | Small mostly-LOS room |
| `apartment` | batch 1 | apartment | Small mixed LOS/NLOS apartment |
| `lecture_theatre` | batch 2 | lecture theatre | Large open/LOS-dominant environment |
| `corridor` | batch 2 | corridor | Long narrow NLOS-sensitive environment |
| `office2` | batch 2 | office | Medium mixed office environment |

The scenarios are deliberately diverse. This avoids evaluating the digital twin only in a single simple room and makes the benchmark more useful for cross-environment analysis.

---

## 3. Data protocol

The pipeline follows a strict train/validation/test protocol.

1. Keep the official train/test CSV files unchanged.
2. Detect structurally dead APs using training data only.
3. Convert wide scenario CSV files into long AP-link rows.
4. Exclude sentinel RSS/RTT values from regression targets.
5. Create validation data only from the official training split.
6. Use RP-level grouped validation to reduce repeated-scan leakage.
7. Fit all scalers on subtrain data only.
8. Validation data are used for early stopping, checkpoint selection, calibration, and representative-seed selection, where applicable.
9. Test metrics are used for descriptive performance comparison of the trained model variants across five fixed random seeds.
10. Report scenario-macro metrics as the primary metrics because the dataset is scenario-imbalanced.

Invalid placeholder values are treated as missing targets:

```text
RSS = -200 dBm
RTT = 100,000 mm
```

These values are not used as valid regression targets. Retained RTT values are converted from millimetres to metres for modelling.

---

## 4. Evaluation levels

The repository evaluates models at two levels.

### 4.1 Row level

Row-level evaluation uses deduplicated prediction records, retaining measurement variability across distinct records.

Deduplication uses the available identifiers and values and therefore does not necessarily preserve every independently acquired scan.

### 4.2 Geometry level

Geometry-level evaluation averages repeated measurements over each unique AP–RP link.

This level answers the question:

```text
How well does the model predict the average behavior of each AP-RP link?
```

Both levels are important:

- **Row level** summarizes prediction errors across the retained records.
- **Geometry level** measures the quality of the AP-link digital twin itself.

---

## 5. Feature schemes

The repository uses a controlled feature ladder.

### 5.1 Geometry-only feature scheme

```text
RX_x
RX_y
AP_x
AP_y
dx
dy
distance
LOS_flag
LOS_known
```

Explanation:

- `RX_x`, `RX_y`: receiver/reference point coordinates.
- `AP_x`, `AP_y`: access point coordinates.
- `dx`, `dy`: AP-RP displacement components.
- `distance`: Euclidean AP-RP distance.
- `LOS_flag`: whether the AP is listed in the input scan’s LOS annotation.
- `LOS_known`: whether the input CSV contains the LOS annotation column.

This feature scheme is used by the core geometry-only tabular models.

### 5.2 Wall-obstruction feature scheme

Additional features:

```text
wall_cross_count_total
wall_cross_count_internal
wall_cross_count_external
obstructed_path
```

Explanation:

- `wall_cross_count_total`: number of walls crossed by the AP-RP line segment.
- `wall_cross_count_internal`: number of internal walls crossed.
- `wall_cross_count_external`: number of external walls crossed.
- `obstructed_path`: binary indicator for whether the AP-RP path crosses at least one wall.

This feature scheme tests whether explicit floor-plan obstruction information improves RSS/RTT prediction.

### 5.3 Wall-context feature scheme

Additional endpoint-context features:

```text
AP_dist_nearest_wall
AP_dist_nearest_external_wall
AP_dist_nearest_internal_wall
RP_dist_nearest_wall
RP_dist_nearest_external_wall
RP_dist_nearest_internal_wall
AP_near_wall_1m
RP_near_wall_1m
```

Explanation:

- distance from the AP to the nearest wall,
- distance from the AP to the nearest external wall,
- distance from the AP to the nearest internal wall,
- distance from the RP to the nearest wall,
- distance from the RP to the nearest external wall,
- distance from the RP to the nearest internal wall,
- binary indicator for AP being near a wall,
- binary indicator for RP being near a wall.

This scheme adds local endpoint context around the AP and RP, not only the AP-RP line obstruction.

### 5.4 LAMS feature scheme

The CNN branch uses LAMS representations.

In this repository, **LAMS** refers to image-like AP-RP local spatial representations derived from floor-plan information. They are used to test whether an image-assisted branch can learn spatial propagation patterns that are not fully captured by tabular geometry features.

The LAMS branch is used by:

```text
training/train_cnn_lams.py
```

---

## 6. LOS/NLOS handling

The main feature set includes `LOS_flag` and `LOS_known`. These features come from the measurement dataset’s LOS annotations, not from inference using the vector floorplan.

---

## 7. Model families

The repository contains several model families.
*Important Remark:* Random Forest and XGBoost are treated as deterministic tabular regressors optimized for point prediction. They output predicted RSS/RTT values only and are therefore evaluated using point-error metrics such as RMSE, MAE, and P95. In contrast, the Gaussian MLP is formulated as a probabilistic regressor that predicts both the conditional mean and uncertainty. Therefore, it is trained using Gaussian negative log-likelihood and calibrated on the validation split. This distinction is intentional: RF/XGBoost serve as deterministic baselines, while the Gaussian MLP provides the calibrated probabilistic branch.

### 7.1 Random Forest

Script:

```text
training/train_rf.py
```

Purpose:

- classical machine learning baseline,
- geometry-only AP-link regression,
- multi-output prediction for RSS and RTT,
- useful as a strong non-neural reference model.

### 7.2 XGBoost

Script:

```text
training/train_xgboost.py
```

Purpose:

- strong tabular model family,
- compares geometry-only, wall-obstruction, and wall-context features,
- includes scenario-weighted variants,
- expected to be competitive for structured tabular AP-link data.

### 7.3 Gaussian MLP

Script:

```text
training/train_mlp.py
```

Purpose:

- neural tabular baseline,
- probabilistic output structure,
- validation-only calibration,
- includes raw pooled and scenario-weighted variants.

### 7.4 CNN/LAMS

Script:

```text
training/train_cnn_lams.py
```

Purpose:

- image-assisted floor-plan comparison family,
- tests whether LAMS representations help RSS/RTT prediction,
- includes LAMS-only and hybrid CNN variants.

### 7.5 GraphSAGE GNN

Script:

```text
training/train_gnn.py
```

Purpose:

- graph learning comparison,
- represents AP-RP relationships as graph edges,
- optional because it requires `torch_geometric`.

The GNN branch is optional. `training/train_gnn.py` requires `torch_geometric`. Omit that script to run the other model families without PyTorch Geometric.

---

## 8. Multi-seed protocol

The training scripts use a fixed multi-seed protocol:

```text
11, 22, 33, 44, 55
```

The purpose is to avoid relying on a single lucky or unlucky random run.

The reporting protocol is:

1. Train each stochastic model using the same fixed seed set.
2. Compute validation metrics for each seed.
3. Compute test metrics for each seed.
4. Report test mean ± standard deviation across seeds.
5. Use the validation-median seed only for representative CDF visualization.
6. Never select the best seed using test performance.

The representative seed is selected using validation scenario-macro RMSE. It is only used to choose one run for CDF visualization and selected-family plots.

Main claims should be based on the multi-seed mean ± standard deviation tables.

---

## 9. Metrics

The primary metric is:

```text
Scenario-macro RMSE
```

Secondary metrics are:

```text
Scenario-macro MAE
Scenario-macro P95
```

### 9.1 Why scenario-macro metrics?

The dataset is scenario-imbalanced. Some scenarios contain many more AP-link samples than others.

Micro metrics are computed over all samples at once and may be dominated by the largest scenario. Scenario-macro metrics first compute the metric separately per scenario, then average across scenarios.

This gives each scenario equal weight.

### 9.2 Metric definitions

| Metric | Meaning |
|---|---|
| RMSE | Root Mean Squared Error |
| MAE | Mean Absolute Error |
| P95 | 95th percentile absolute error |
| Scenario-macro | Average of scenario-wise metrics |
| Micro | Metric computed over all samples at once |

Bias and R² are not used for final ranking in the current multi-seed reporting layer.

---

## 10. Expected repository layout

```text
ap_locations/
    Floor+office+apartment_AP_coords.txt
    lecture theatre+office+corridor_AP_position.txt

data/
    first_batch/
        database_building_train.csv
        database_building_test.csv
        database_office_train.csv
        database_office_test.csv
        database_apartment_train.csv
        database_apartment_test.csv

    second_batch/
        database_lecture_theatre_train.csv
        database_lecture_theatre_test.csv
        database_corridor_train.csv
        database_corridor_test.csv
        database_office2_train.csv
        database_office2_test.csv

    build_dataset.py

floorplan_images/
    build_wall_features.py
    build_lams.py

training/
    common_training.py
    train_rf.py
    train_xgboost.py
    train_mlp.py
    train_cnn_lams.py
    train_gnn.py

performance_metrics/
    compute_metrics.py

plotting/
    plot_error_cdf.py

output_csvs/
    processed_features/
    predictions/
    audits/

models/
    saved_models/
    pretraining_setup/

results/
    tables/
    figures/
```

---

## 11. Running the pipeline

After [installing the dependencies](#21-dependencies), prepare the datasets and floorplan features from the repository root:

```bash
python data/build_dataset.py
python floorplan_images/build_wall_features.py
```

The dataset builder reads the AP coordinate files. For CNN/LAMS training, also run `python floorplan_images/build_lams.py` after building the wall features.

Run the included training scripts for the model families to be evaluated:

```bash
python training/train_rf.py
python training/train_xgboost.py
python training/train_mlp.py
python training/train_cnn_lams.py
```

For the optional GraphSAGE branch, install PyTorch Geometric and run `python training/train_gnn.py` after the wall features are available. When the selected training scripts have saved their predictions, run:

```bash
python performance_metrics/compute_metrics.py
python plotting/plot_error_cdf.py
```

---

## 12. Pipeline steps

| Step ID | Script | Purpose |
|---|---|---|
| `build_dataset` | `data/build_dataset.py` | Read AP coordinates and build AP-link row/geometry datasets |
| `build_wall_features` | `floorplan_images/build_wall_features.py` | Add wall and endpoint context features |
| `build_lams` | `floorplan_images/build_lams.py` | Build LAMS representations |
| `train_rf` | `training/train_rf.py` | Train Random Forest models |
| `train_xgboost` | `training/train_xgboost.py` | Train XGBoost models |
| `train_mlp` | `training/train_mlp.py` | Train Gaussian MLP models |
| `train_cnn_lams` | `training/train_cnn_lams.py` | Train CNN/LAMS models |
| `train_gnn` | `training/train_gnn.py` | Train optional GraphSAGE GNN |
| `compute_metrics` | `performance_metrics/compute_metrics.py` | Compute final metrics and multi-seed summaries |
| `plot_error_cdf` | `plotting/plot_error_cdf.py` | Generate final CDF figures |

---

## 13. Processed dataset outputs

`data/build_dataset.py` writes:

```text
output_csvs/processed_features/all_ap_link_table.csv
output_csvs/processed_features/dead_ap_report.csv
output_csvs/processed_features/scenario_load_summary.csv
output_csvs/processed_features/dataset_audit_summary.csv
output_csvs/processed_features/imbalance_report.csv

output_csvs/processed_features/row_train.csv
output_csvs/processed_features/row_val.csv
output_csvs/processed_features/row_test.csv

output_csvs/processed_features/geometry_train.csv
output_csvs/processed_features/geometry_val.csv
output_csvs/processed_features/geometry_test.csv
```

The row-level files contain repeated scan rows.

The geometry-level files contain unique AP-RP link records.

---

## 14. Wall-feature outputs

`floorplan_images/build_wall_features.py` writes wall-aware feature tables, including:

```text
row_train_wall_obstruction.csv
row_val_wall_obstruction.csv
row_test_wall_obstruction.csv

row_train_wall_context.csv
row_val_wall_context.csv
row_test_wall_context.csv

geometry_train_wall_obstruction.csv
geometry_val_wall_obstruction.csv
geometry_test_wall_obstruction.csv

geometry_train_wall_context.csv
geometry_val_wall_context.csv
geometry_test_wall_context.csv
```

These files are used mainly by wall-aware XGBoost variants and related feature-ladder comparisons.

---

## 15. LAMS outputs

`floorplan_images/build_lams.py` writes the image bank, RSS geometry tables, scalers, and metadata under `floorplan_images/lams/true_lams_40x40/`. RTT-specific tables, scalers, and metadata are written to its `rtt_lams_branch/` subdirectory.

---

## 16. Prediction outputs

Training scripts write prediction CSV files under:

```text
output_csvs/predictions/
```

The multi-seed convention is:

```text
*_seed11_*_test_predictions.csv
*_seed22_*_test_predictions.csv
*_seed33_*_test_predictions.csv
*_seed44_*_test_predictions.csv
*_seed55_*_test_predictions.csv
```

Representative prediction files use:

```text
*_representative_*_test_predictions.csv
```

Seed-specific files are used for mean ± standard deviation reporting.

Representative files are used for final CDF visualization.

---

## 17. Final metric outputs

`performance_metrics/compute_metrics.py` writes:

```text
results/tables/all_candidate_metrics_test.csv
results/tables/selected_best_model_per_family_test.csv
results/tables/detailed_micro_scenario_macro_metrics_test.csv
results/tables/prediction_file_audit.csv
results/tables/multiseed_prediction_file_audit.csv
results/tables/multiseed_test_metrics_all_seeds.csv
results/tables/multiseed_test_summary_mean_std.csv

output_csvs/predictions/_prediction_registry_long.csv
```

Key files:

| File | Meaning |
|---|---|
| `all_candidate_metrics_test.csv` | Metrics for all representative candidate models |
| `selected_best_model_per_family_test.csv` | Trained variant per family, level, and target with the lowest mean test scenario-macro RMSE across seeds |
| `detailed_micro_scenario_macro_metrics_test.csv` | Micro, scenario-wise, and scenario-macro details |
| `multiseed_test_metrics_all_seeds.csv` | Scenario-macro metrics for each seed |
| `multiseed_test_summary_mean_std.csv` | Mean ± std across seeds |
| `_prediction_registry_long.csv` | Normalized long-format prediction registry for plotting |

---

## 18. Final figure outputs

`plotting/plot_error_cdf.py` writes:

```text
results/figures/row_level_best_family_abs_error_cdf.png
results/figures/row_level_best_family_abs_error_cdf.pdf

results/figures/geometry_level_best_family_abs_error_cdf.png
results/figures/geometry_level_best_family_abs_error_cdf.pdf

results/tables/cdf_selected_models_used.csv
```

The CDF plots show absolute-error distributions from representative-seed test predictions. The per-family comparison ranks trained variants primarily by mean test scenario-macro RMSE across seeds. If the multi-seed selection table is unavailable, plotting falls back to candidate metrics from representative-seed test predictions. The two rankings need not agree. Quantitative summaries use multi-seed means and standard deviations; the test-ranked comparison is descriptive, not an independent evaluation of a model selected using those same results.

---

## 19. Rerunning analysis scripts

For an independent run, use a fresh working copy so that prediction files from earlier runs do not enter the new metrics and plots.

---

## 20. Important methodological notes

- The official train/test split is preserved.
- Validation is created only from training data.
- RP-level validation grouping is used to reduce repeated-scan leakage.
- Scalers are fitted on subtrain only.
- Test metrics are used for descriptive comparison, not for fitting, early stopping, checkpoint selection, calibration, or representative-seed selection.
- Scenario-macro RMSE is the primary ranking metric.
- Scenario-macro MAE and P95 are secondary metrics.
- Micro metrics are secondary because scenario sample counts are imbalanced.
- CNN/LAMS and GNN are evaluated as comparison families. Report the available results for each evaluated family.
- Conventional path-loss baselines are outside the scope of this comparison.

---

## 21. Dependencies

Install the required packages from the repository root:

```bash
python -m pip install -r requirements.txt
```

The optional GraphSAGE branch also requires `torch-geometric` (imported as `torch_geometric`).

---

## 22. Reproducibility notes

Each stage is a standalone script. Scripts communicate through saved CSV files, model files, metadata, and result tables. Training scripts check their required inputs, and the metric script records which prediction files it accepts or skips.

---

## 23. Software citation

Cite [AP Digital Twin for Wi-Fi RTT/RSS Indoor Positioning](https://github.com/mahmoud-elsanhoury/aptwin_wifi_rss_rtt) and include the commit SHA used in your analysis. Use `git rev-parse HEAD` to record the revision. Cite the source data separately using the references above.

---

## 24. Repository status

The repository supports:

- six-scenario AP-link dataset construction,
- row-level and geometry-level evaluation,
- geometry-only and floor-plan-aware feature schemes,
- Random Forest, XGBoost, Gaussian MLP, CNN/LAMS, and optional GraphSAGE GNN model families,
- fixed multi-seed training,
- scenario-macro metric reporting,
- representative-seed CDF visualization.
