# SurvCF($t$): Counterfactual Explanations for Survival Models on Time Series

[![Python](https://img.shields.io/badge/python-3.9+-blue.svg)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.0+-EE4C2C.svg)](https://pytorch.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

Reference implementation of **SurvCF($t$)**, a counterfactual generation
framework for discrete-time survival models trained on **censored
multivariate time series**. The framework returns minimal, sparse,
plausible perturbations of the last observation window that extend the
predicted Remaining Useful Life (RUL) of an industrial asset by a
user-specified amount.

This repository contains the reference C-MAPSS implementation used in the
accompanying paper. The full N-CMAPSS and Scania Component~X pipelines
follow the same three-stage design and can be adapted from the code here.

---

## Method overview

SurvCF($t$) is a **three-stage pipeline** that satisfies the four standard
counterfactual properties — *validity*, *proximity*, *sparsity*, and
*plausibility* — jointly:

| Stage | What it does | File location |
|---|---|---|
| **1. Gradient CF** | Adam optimization of a window-shaped perturbation against a composite RUL / proximity / smoothness / plausibility loss | `generate_counterfactual_v3` |
| **2. Growing Spheres sparsification** | Iteratively reverts editable features whose removal does not break the validity constraint | `growing_spheres_feature_selection` |
| **3. Plausibility scoring** | IsolationForest decision-function score on the training-window editable-feature distribution | `compute_plausibility_score` |

The survival backbone is a single-layer **LSTM** (hidden dim $32$) with a
linear-sigmoid head over $T_{\max}$ discrete-time bins, trained with the
standard discrete-time hazard NLL.

---

## Repository contents

```
SurvCF/
├── SurvCF_CMAPSS_GitHub.py       # Main pipeline: training + CF + interactive demo
├── Evaluate_SurvCF_GitHub.py     # Batch evaluator with target-RUL-improvement sweep
├── requirements.txt              # Python dependencies
└── README.md                     # Information
```

---

## Installation

```bash
git clone https://github.com/XaraKar/SurvCF.git
cd SurvCF
python3 -m venv .venv
source .venv/bin/activate                # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

### `requirements.txt`

```text
torch>=2.0
numpy>=1.23
pandas>=1.5
scikit-learn>=1.2
matplotlib>=3.6
seaborn>=0.12
```


---

## Setup — paths and features to configure

Before running, edit the placeholder paths and the editable-feature list
in **`SurvCF_CMAPSS_GitHub.py`**:

| Line / variable | What to set |
|---|---|
| `df = pd.read_csv("Address/to/the/data.csv", …)` | Absolute or relative path to the C-MAPSS `train_FD001.csv` (or compatible CSV with a `unit_number` and `time_in_cycles` column) |
| `MODEL_CACHE_FP = "address/to/the/model.pt"` | Where to cache the trained survival LSTM bundle |
| `CMAPSS_PLOT_DIR = "address/to/save/plots"` | Directory where PNG outputs are written |
| `editable_features = ["add the editable features"]` | List of feature column names the CF is allowed to perturb. |

> **Note**: The data CSV should contain a column named `label` whose
> per-engine maximum value equals `1` for engines that recorded a failure
> and `0` for right-censored engines.

The default training configuration is:

- `window = 20` readouts (sliding-window length $L$)
- `dt = 5` (discretization step in cycles)
- `n_splits = 5` GroupKFold cross-validation (grouped by `unit_number`)
- `epochs = 100`, `lr = 1e-4`, Adam optimiser
- `hidden_dim = 32`

To match the evaluator, also keep the **same `window` and `dt`** values
in the evaluator file.

---

## Usage

### Interactive demonstration

Run the main script to train the survival LSTM (or load the cached
version) and then explore counterfactuals one unit at a time:

```bash
python3 SurvCF_CMAPSS_GitHub.py
```

You will be prompted for a `unit_id`. The pipeline runs Steps 1 → 2 → 3 and produces five PNGs per request:

1. `*_plausibility.png` — IsolationForest score histogram + CF marker
2. `*_gs_sparse_profile.png` — per-feature mean $|\Delta|$ bar chart
3. `*_gs_editable_features.png` — original-vs-CF trajectory grid
4. `*_gs_heatmap.png` — three-panel heatmap (original, CF, $\Delta$)
5. `*_gs_W32_series.png` — full time series with the editable window
   highlighted, plus the conditional survival curves

Type `q` to exit the interactive loop.

### Batch evaluation across multiple RUL-improvement targets

Run the sweep evaluator to compute the four CF properties + RUL
improvement + per-engine runtime across all test engines at
$\{+5\%, +10\%, +20\%, +30\%, +50\%\}$ targets:

```bash
python3 Evaluate_SurvCF_GitHub.py
```



---

## Counterfactual properties reported

| Metric | Direction | Definition |
|---|---|---|
| **Validity** | ↑ | $1$ if predicted RUL of the CF reaches the user-specified target, else $0$ |
| **Proximity** | ↓ | Per-cell $L_2$ norm of the input perturbation in scaled feature space |
| **Sparsity (feature $L_0$)** | ↑ | Fraction of editable features the CF leaves untouched after Growing-Spheres pruning |
| **Plausibility** | ↑ | $1$ if the IsolationForest decision function on the CF's editable-feature mean is positive |
| **RUL improvement (%)** | ↑ | Relative change in predicted RUL between original and CF |

---

## Reproducing the paper results

1. Download `train_FD001.csv` from the C-MAPSS data archive (NASA PCoE
   repository) and place it at the path you set in
   `SurvCF_CMAPSS_GitHub.py`.
2. Run the main script once to train and cache the survival LSTM:
   ```bash
   python3 SurvCF_CMAPSS_GitHub.py
   ```
   (the first run trains; subsequent runs load the cache)
3. Run the evaluator:
   ```bash
   python3 Evaluate_SurvCF_GitHub.py
   ```
4. The sweep summary table prints to the terminal and is saved to
   `June5_cfsa_cmapss_sweep_summary.csv`.

---

## Adapting to other survival datasets

The framework is **dataset-agnostic** — the same three stages apply to
any censored multivariate time series. To port to a new dataset:

1. Provide a CSV (or DataFrame) with columns:
   - a unit identifier (default: `unit_number`)
   - a time index (default: `time_in_cycles`)
   - a `label` column with $1$ for observed failures, $0$ for censored
   - one column per sensor / control variable
2. Update `editable_features` to the subset the CF is allowed to perturb.
3. Adjust `window` and `dt` to suit the typical observation length and
   prediction horizon of the new dataset.
4. (Optional) Tune `lambda_rul`, `lambda_dist`, `lambda_plaus` and
   `step1_overshoot` if the dataset has tight CF headroom.

---

## Datasets

The framework is demonstrated on three public censored time series
benchmarks. Each must be downloaded from the original source — they
are **not** included in this repository.

### 1. C-MAPSS (NASA, simulated turbofan engines)

Single operating condition, single fault mode (FD001 sub-dataset
used in this code).

- **Primary source (NASA Open Data Portal)**:
  [https://data.nasa.gov/dataset/cmapss-jet-engine-simulated-data](https://data.nasa.gov/dataset/cmapss-jet-engine-simulated-data)
- **Mirror (Kaggle)**:
  [https://www.kaggle.com/datasets/palbha/cmapss-jet-engine-simulated-data](https://www.kaggle.com/datasets/palbha/cmapss-jet-engine-simulated-data)

After downloading, place `train_FD001.csv` at the path you set as
`Address/to/the/data.csv` in `SurvCF_CMAPSS_GitHub.py`.

> **Reference:** Saxena, A., Goebel, K., Simon, D., Eklund, N.
> *Damage Propagation Modeling for Aircraft Engine Run-to-Failure
> Simulation.* PHM 2008.

### 2. N-CMAPSS (NASA / ETH Zürich, real flight envelopes)

Run-to-failure trajectories under real flight conditions, distributed
as eight HDF5 sub-files (`DS01`–`DS08`). The code in this repository
uses the merged `DS01 + DS02 + DS03` subset.

- **NASA PCoE Prognostics Data Repository**:
  [https://www.nasa.gov/intelligent-systems-division/discovery-and-systems-health/pcoe/pcoe-data-set-repository/](https://www.nasa.gov/intelligent-systems-division/discovery-and-systems-health/pcoe/pcoe-data-set-repository/)

> **Reference:** Arias Chao, M., Kulkarni, C., Goebel, K., Fink, O.
> *Aircraft Engine Run-to-Failure Dataset under Real Flight
> Conditions for Prognostics and Diagnostics.* Data, 6(1):5, 2021.
> [https://doi.org/10.3390/data6010005](https://doi.org/10.3390/data6010005)

### 3. Scania Component X (real-world heavy-duty trucks)

Operational readouts from a fleet of heavy-duty trucks in regular
service, released anonymized by Scania in 2024.

- **SND (Swedish National Data Service) catalog entry**:
  [https://researchdata.se/en/catalogue/dataset/2024-34/3](https://researchdata.se/en/catalogue/dataset/2024-34/3)
- **Dataset paper (open access, *Scientific Data* 2025)**:
  [https://www.nature.com/articles/s41597-025-04802-6](https://www.nature.com/articles/s41597-025-04802-6)


> **Reference:** Scania Component~X dataset (publicly released 2024,
> SND catalogue entry [`2024-34/3`](https://researchdata.se/en/catalogue/dataset/2024-34/3)).


---

## Citation

will be announced later

---

## Contact

For questions, comments, or bug reports, please open an issue at
[github.com/XaraKar/SurvCF/issues](https://github.com/XaraKar/SurvCF/issues).


