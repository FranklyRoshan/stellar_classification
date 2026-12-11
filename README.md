# SDSS17 Stellar Classification Using Machine Learning and Deep Learning

An end-to-end, leakage-aware classification project on the SDSS17 stellar classification dataset. A single notebook (`main.ipynb`) covers data ingestion, quality audit, a two-stage EDA around a group-aware split, feature engineering, baselines, five candidate models, hyperparameter tuning, model selection, one final test evaluation, error analysis, interpretation, and artifact serialization.

## 1. Project Title

**SDSS17 Stellar Classification Using Machine Learning and Deep Learning**

## 2. Project Overview

The Sloan Digital Sky Survey (SDSS) records images and spectra of celestial objects. This project trains and compares classical machine learning models (Logistic Regression, Random Forest, XGBoost, KNN) and a residual neural network (MLP, PyTorch) that predict the class of an object from its photometric magnitudes, spectroscopic redshift, and sky coordinates.

The emphasis is on methodology: a group-aware train-test split, preprocessing fitted on training data only, a benchmark-then-tune protocol, selection on out-of-fold predictions, and a test set that is scored exactly once.

## 3. Problem Statement

Multi-class classification of each object into one of three categories (target column `class`):

| Class | Meaning |
|---|---|
| `STAR` | Stellar objects in the Milky Way |
| `GALAXY` | Galaxies |
| `QSO` | Quasi-stellar objects (quasars) |

The classes are imbalanced (3.14 : 1 between `GALAXY` and `QSO` after cleaning), so macro-averaged metrics are the primary criterion.

## 4. Dataset Information

| Item | Details |
|---|---|
| Source | SDSS Data Release 17, distributed on Kaggle as *Stellar Classification Dataset - SDSS17* (file `star_classification.csv`) |
| Size | 100,000 rows, 18 columns; 99,993 rows after cleaning |
| Target | `class` (`GALAXY` 59,443, `STAR` 21,592, `QSO` 18,958 after cleaning) |

| Feature group | Columns | Notes |
|---|---|---|
| Photometric magnitudes | `u`, `g`, `r`, `i`, `z` | Brightness in five filters; differences between adjacent bands (`u_g`, `g_r`, `r_i`, `i_z`) are color indices |
| Spectroscopic | `redshift` | Shift of the spectral lines; the strongest class signal in this project |
| Coordinates | `alpha`, `delta` | Right ascension (0 to 360 degrees, cyclic) and declination |
| Catalog identifiers | `obj_ID`, `spec_obj_ID` | Keys of the photometric object and of the spectrum; not physical properties |
| Observation metadata | `run_ID`, `rerun_ID`, `cam_col`, `field_ID`, `plate`, `MJD`, `fiber_ID` | Survey and observation bookkeeping |

**Limitations documented in the notebook**

- `obj_ID` is stored as `float64` and loses precision (78,053 unique values in 100,000 rows), so it cannot be used alone as an object key. The split uses (`obj_ID`, `alpha`, `delta`), which gives 99,992 object groups for 99,993 rows.
- Seven rows are measurement failures (one `-9999` sentinel row and six rows with a magnitude of 30 to 33) and are removed. `rerun_ID` is constant and is dropped.
- 13,724 rows have a negative redshift (13,682 `STAR`, 42 `GALAXY`). They are kept because they are consistent with small radial velocities.
- Identifiers and observation metadata correlate with the class (sampling artifacts) without describing the object, so they are excluded from modeling.
- `redshift` is a spectroscopic measurement. Models that use it classify objects that already have a spectrum; photometry-only use is limited to feature set A, which is much weaker.

## 5. Project Objectives

1. Audit and clean the dataset with domain-aware rules (sentinels, non-physical values, constants, identifiers).
2. Separate descriptive EDA from label-dependent analysis, and split the data at object level before any modeling decision.
3. Engineer astronomically meaningful features (color indices, symmetric-log redshift, cyclic right ascension) and justify the feature sets with training-data evidence.
4. Establish baselines, benchmark candidates under identical conditions, and tune only the shortlisted models.
5. Select the final machine learning model on out-of-fold development predictions and evaluate the final ML and DL models once on the untouched test set.
6. Compare ML and DL on accuracy, macro-F1, class-wise behavior, robustness, and cost; analyze errors; interpret both models.
7. Save models, preprocessing, and configuration so that the results can be reproduced and reused.

## 6. Technology Stack

| Area | Libraries |
|---|---|
| Data and statistics | pandas, NumPy, SciPy (`kruskal`, `gaussian_kde`, `binomtest`, `ttest_rel`), statsmodels (VIF, Holm correction) |
| Machine learning | scikit-learn (pipelines, `StratifiedGroupKFold`, `GridSearchCV`, `RandomizedSearchCV`, `DummyClassifier`, permutation importance), XGBoost |
| Deep learning | PyTorch, safetensors |
| Visualization | Plotly (`express`, `graph_objects`, subplots) |
| Serialization and configuration | joblib, python-dotenv, JSON, CSV, NPZ |
| Data sources | kaggle (API), mysql-connector-python (MySQL), Google Colab (Drive) |
| Environment | Jupyter Notebook, IPython |

## 7. Project Workflow

The notebook is organized in 22 chapters and follows this order:

| Stage | Chapters | What happens |
|---|---|---|
| Data ingestion | 02, 03 | Imports, `.env` configuration, source selection (`LOCAL`, `API`, `MYSQL`, `DRIVE`); the raw data is kept untouched |
| Data quality assessment | 04 | Structure, missing, duplicate, infinite, and blank checks, constant and identifier columns, sentinel values, domain validity |
| Data cleaning | 05 | Constant column dropped, non-physical rows removed, dtypes fixed, outlier policy (no removal), color indices |
| Descriptive EDA (Stage 1) | 06 | Summary statistics, class balance, histograms with KDE, feature-feature plots, initial Spearman correlation. No labels are used for decisions |
| Group-aware stratified split (Stage 2) | 07 | `StratifiedGroupKFold` (5 splits, first fold as test set, `random_state=42`): 79,994 training and 19,999 test rows, no object in both |
| Training-data EDA (Stage 3) | 08 | Class-wise distributions and outliers, Kruskal-Wallis with epsilon-squared and mutual information, class-wise correlation, VIF, feature decisions |
| Feature engineering and selection | 09 | Symmetric-log redshift, `sin`/`cos` of `alpha`, identifiers and metadata dropped, nested feature sets A, B, C |
| ML and DL data preparation | 10 | Label encoding, balanced class weights, grouped CV folds, a grouped validation split for the MLP, scalers fitted on training rows only, validation checks |
| Model development | 11 to 16 | Shared utilities, experiment tracker, dummy and Logistic Regression baselines, default benchmark, shortlist rule, then one chapter per candidate with a feature-set comparison |
| Hyperparameter tuning | 17 | Search only for shortlisted models, final fits, out-of-fold (or validation) evaluation |
| Model selection | 18 | Cluster bootstrap, McNemar test with Holm correction, fold-wise intervals, measured trade-offs, two-stage selection with a weight-sensitivity analysis |
| Final evaluation | 19 | One test evaluation of the baselines, the final ML model, and the final DL model; ML versus DL comparison; stress tests |
| Error analysis | 20 | Confusion pairs, misclassified samples, error rate versus redshift and brightness |
| Model interpretation | 21 | Coefficients, impurity and permutation importance, SHAP values, KNN vote confidence, MLP input gradients, conclusions |
| Reproducibility and artifacts | 22 | Saved models and tables, versions, seeds, data fingerprint, experiment log, manifest |

Leakage controls: the split happens before any label-dependent analysis, scalers and class weights use training rows only, cross-validation folds are grouped by object, the test set is scored once after all selections, and a sanity check asserts that no test predictions exist before the final evaluation.

## 8. Machine Learning and Deep Learning Models

| Model | Role in the project |
|---|---|
| Dummy classifier (prior and stratified) | Performance floor |
| Logistic Regression (multinomial, L2, balanced class weights, scaling in the pipeline) | Linear baseline and the most interpretable candidate |
| Random Forest | Tree ensemble on raw magnitudes, colors, and redshift; no scaling required |
| XGBoost (`multi:softprob`, class-balanced sample weights) | Gradient-boosted trees; early stopping fixes the number of rounds |
| K-Nearest Neighbors | Distance-based model on standardized, low-collinearity features |
| Residual / regularized MLP (PyTorch) | Deep learning candidate: residual blocks, batch normalization, dropout, AdamW weight decay, label smoothing, early stopping |

The MLP is first built as a plain network and then improved one technique at a time (a five-rung ladder), so each addition has to improve the validation macro-F1 to be kept.

## 9. Evaluation Metrics

Reported metrics: accuracy, balanced accuracy, macro precision, macro recall, **macro F1**, weighted F1, Matthews correlation coefficient, macro ROC-AUC (one-vs-rest), log loss, confusion matrices, and per-class classification reports. Selection uses grouped, stratified 5-fold cross-validation; the final comparison adds cluster-bootstrap intervals.

**Why macro F1.** The classes are imbalanced (`GALAXY` is about 59% of the data). Accuracy can look high for a model that neglects `QSO`. Macro F1 averages the per-class F1 scores with equal weight, so it penalizes weak minority-class precision or recall.

**Reference results of the executed run** (test set, scored once; values can differ slightly in another environment):

| Model | Accuracy | Macro F1 |
|---|---|---|
| Dummy (prior) | 0.5945 | 0.2486 |
| Logistic Regression (default baseline) | 0.9556 | 0.9502 |
| Final ML model: Random Forest | 0.9801 | 0.9769 |
| Final DL model: MLP | 0.9743 | 0.9709 |

On the test set the Random Forest leads the MLP by 0.0060 macro F1 (95% cluster-bootstrap interval 0.0042 to 0.0077); the MLP needs about one ninth of the inference time and a much smaller model file. Both models depend on the spectroscopic redshift: replacing it with the training median drops their macro F1 to about 0.46.

## 10. Repository Structure

Only the first three items are part of the project files. The rest is created by the notebook.

```text
.
├── main.ipynb                  # the complete project
├── README.md
├── requirements.txt
└── artifacts/                  # generated by the notebook
    ├── data/processed/         # cleaned data, train/test features, scalers, folds, label encoder
    ├── data/raw/               # SDSS17 raw dataset
    ├── data/sample             # synthetic sample data for batch classification in streamlit site
    └── models/                 # trained models, tables, summaries, manifest
```

## 11. Installation and Setup

Use a virtual environment and a recent Python 3 release (the executed run used Python 3.14.3).

```bash
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
jupyter notebook main.ipynb
```

`torch` can be installed from the CPU or CUDA wheels that fit your machine (see pytorch.org). The notebook uses a GPU if `torch.cuda.is_available()` and the CPU otherwise.

`requirements.txt` is unpinned on purpose. The versions of the executed run are listed at its top and in Section 15.

Optional packages: `kaggle` is imported only for `DATA_SOURCE = "API"` and `mysql-connector-python` only for `"MYSQL"`. Install them only if you use those sources.

## 12. Dataset Configuration

Select the source with the `DATA_SOURCE` constant in Section 2.3 of the notebook. Configuration values are read from a `.env` file in the project folder.

| `DATA_SOURCE` | Reads from | Variables |
|---|---|---|
| `LOCAL` | A CSV file on disk | `LOCAL_CSV_PATH` |
| `API` | Kaggle API download (looks for `star_classification.csv`) | `KAGGLE_USERNAME`, `KAGGLE_KEY`, `KAGGLE_DATASET_HANDLE` |
| `MYSQL` | A MySQL table | `MYSQL_USER`, `MYSQL_PASSWORD`, `MYSQL_HOST` (default `localhost`), `MYSQL_PORT` (default `3306`), `MYSQL_DATABASE`, `MYSQL_TABLE_NAME` |
| `DRIVE` | Google Drive inside Google Colab | `DRIVE_PATH` (default `/content/drive/MyDrive/star_classification.csv`) |

Example `.env` (replace the placeholders; never commit real credentials):

```dotenv
LOCAL_CSV_PATH=/path/to/star_classification.csv

KAGGLE_USERNAME=your_kaggle_username
KAGGLE_KEY=your_kaggle_api_key
KAGGLE_DATASET_HANDLE=<owner>/<dataset-name>

MYSQL_USER=your_user
MYSQL_PASSWORD=your_password
MYSQL_HOST=localhost
MYSQL_PORT=3306
MYSQL_DATABASE=your_database
MYSQL_TABLE_NAME=your_table

DRIVE_PATH=/content/drive/MyDrive/star_classification.csv
```

Google Colab: the `DRIVE` source mounts Drive with `google.colab`, which exists only in Colab. Upload the CSV to Drive, run the notebook in Colab, and set `DRIVE_PATH` if the file is elsewhere. Nothing needs to be pip-installed for it. In Colab, upload or define the variables of the other sources in the same way if you use them.

## 13. Execution Instructions

1. Install the requirements (Section 11) and create `.env` (Section 12).
2. Open `main.ipynb`, set `DATA_SOURCE` in Section 2.3, and select the Python kernel of your environment.
3. Run all cells from top to bottom (**Run All**). The cells depend on each other and must run in order.
4. Expect a long run on a CPU. In the executed run the Random Forest search took about 41 minutes (2,455 s) and the MLP search about 19 minutes (1,117 s). The search sizes are set in Section 2.3 (`RF_TUNING_ITERATIONS`, `MLP_TUNING_TRIALS`, and related constants).
5. Results and tables appear in the notebook; files are written to `artifacts/`.

The random seed is fixed (`RANDOM_STATE = 42`), but results can still differ slightly across library versions, hardware, and thread counts.

## 14. Model Artifacts

Everything below is written by the notebook.

| Location | Content | Format |
|---|---|---|
| `artifacts/data/processed/` | `stellar_cleaned.csv`, `train_features.csv`, `test_features.csv` | CSV |
| | `dl_<feature set>.npz`, `ml_targets_and_folds.npz` | NumPy archives (scaled DL arrays, labels, CV folds) |
| | `dl_scaler_<feature set>.joblib`, `label_encoder.joblib` | joblib |
| | `feature_engineering_config.json` | JSON |
| `artifacts/models/` | `logistic_regression.joblib`, `random_forest.joblib`, `knn.joblib` | joblib (scikit-learn objects; the Random Forest and KNN files are compressed) |
| | `xgboost_model.json` | XGBoost native JSON |
| | `mlp_residual.safetensors`, `mlp_scaler.joblib`, `mlp_config.json` | safetensors weights, scaler, and the configuration needed to rebuild the network |
| | `*_summary.json` | Parameters, feature set, and metrics of each model |
| | `*_importance.csv`, `*_tuning_results.csv`, `mlp_ladder_results.csv`, `mlp_training_history.csv`, `logistic_regression_coefficients.csv`, `knn_confidence.csv` | Interpretation and tuning tables |
| | `final_ml_selection.json`, `ml_selection_*.csv` | Selection decision and its evidence (bootstrap, McNemar, scorecard, tuning effect) |
| | `final_test_results.csv`, `final_ml_vs_dl_comparison.csv` | Final test metrics and comparison |
| | `experiment_log.csv` | Every logged experiment |
| | `final_model_manifest.json` | Final models, feature order, label mapping, test metrics, reproducibility record |

Each model artifact cell reloads the saved file and checks that it reproduces the predictions of the fitted model. To reuse a model, read `final_model_manifest.json` for the file names and the feature order.

## 15. Reproducibility

- **Seeds:** `RANDOM_STATE = 42` for NumPy, scikit-learn splits and searches, XGBoost, and PyTorch; the MLP uses fixed seeds 42, 43, and 44 for the seed-stability check.
- **Splits:** the test split is the first fold of a 5-split `StratifiedGroupKFold`; the 5 cross-validation folds and the 8-split MLP validation split are built from the training data with the same grouping and are saved to disk.
- **Environment of the executed run** (recorded by Section 22.6): Python 3.14.3, numpy 2.4.4, pandas 3.0.2, scikit-learn 1.9.1, xgboost 3.4.1, torch 2.14.1 (CPU), plotly 7.1.0.
- **Data fingerprint:** a SHA-256 hash of the raw DataFrame is stored in the reproducibility record and in the manifest, so a different input file can be detected.
- **Tracking:** `experiment_log` records the stage, model, feature set, configuration, and metrics of every benchmark, tuning, and evaluation step.

## 16. Limitations and Future Improvements

**Limitations**

- Every model needs the spectroscopic redshift. Without it the macro F1 falls sharply, and the photometry-only feature set is far weaker.
- The test set is a single object-level split of one catalog sample. The conclusions describe this catalog, not astrophysical causes, and feature importance is not causal.
- The Random Forest search is a single randomized search whose gain over the defaults was within the fold standard deviation. Only the shortlisted model was tuned, so the other models are untuned references.
- The MLP search used 10 random configurations, and the three seeds of the final network differ by up to 0.0024 in validation macro F1.
- The stress tests add independent noise per band and use simple imputation, which is a simplification of real survey errors.

**Possible improvements**

- A photometric-only model with dedicated features and more capacity, for surveys without spectra.
- Probability calibration and an abstention rule for uncertain `QSO` versus `GALAXY` cases, whose errors dominate the test set.
- A wider tuning budget and repeated validation for the MLP, and a gradient-boosting search if inference cost matters more than the small margin of the Random Forest.
- A check of the most confident misclassifications against the original SDSS spectra.

## 17. Author and References

**Author:** not recorded in the project files. Add your name and contact details here.

**References**

- fedesoriano. *Stellar Classification Dataset - SDSS17*. Kaggle, 2022.
- Abdurro'uf et al. (2022). The Seventeenth Data Release of the Sloan Digital Sky Surveys. *The Astrophysical Journal Supplement Series*, 259, 35.
- Pedregosa et al. (2011). Scikit-learn: Machine Learning in Python. *Journal of Machine Learning Research*, 12, 2825-2830.
- Chen & Guestrin (2016). XGBoost: A Scalable Tree Boosting System. *KDD '16*.
- Paszke et al. (2019). PyTorch: An Imperative Style, High-Performance Deep Learning Library. *NeurIPS 32*.
- Virtanen et al. (2020). SciPy 1.0: Fundamental Algorithms for Scientific Computing in Python. *Nature Methods*, 17, 261-272.
- Seabold & Perktold (2010). Statsmodels: Econometric and Statistical Modeling with Python. *Proceedings of the 9th Python in Science Conference*.
