# Stellar Classification (SDSS17): STAR, GALAXY, and QSO

A single, fully documented notebook (`main.ipynb`) that classifies astronomical objects from the Sloan Digital Sky Survey (SDSS DR17) into **STAR**, **GALAXY**, and **QSO** (quasar). It covers the whole workflow: data audit, cleaning, group-aware splitting, EDA, feature engineering, five candidate models (four classical machine learning models and one deep learning model), model selection, tuning, a one-time test evaluation, error analysis, and saved artifacts.

## Results

The test set is scored once, after every decision was made on the training data.

| Model | Test macro-F1 | Test accuracy |
|---|---:|---:|
| Dummy classifier (majority class) | 0.2486 | |
| Logistic Regression (default) | 0.9502 | |
| **Random Forest (tuned, final)** | **0.9769** | **0.9801** |

- Selected by grouped 5-fold cross-validation from five candidates and three feature sets: **Random Forest on feature set B** (five magnitudes, four color indices, and redshift), CV macro-F1 0.9754 before tuning.
- Cross-validated macro-F1 of the other candidates on their best feature set: XGBoost 0.9735, MLP 0.9697, KNN 0.9615, Logistic Regression 0.9519.
- The final model beats the default Logistic Regression by +0.0267 macro-F1 (95% cluster-bootstrap interval +0.0240 to +0.0294). Hyperparameter tuning added only +0.0008, which is within one fold standard deviation.
- Inference takes 29.17 ms per 1,000 rows for the final model and 1.52 ms for Logistic Regression.

**Limitation:** the model relies on the spectroscopic redshift, so it applies only to objects that already have a spectrum. A photometry-only feature set (A) reached a CV macro-F1 of at most 0.853 in the Random Forest comparison. These results describe predictive performance on this catalog, not astrophysical causes.

## Dataset

[Stellar Classification Dataset: SDSS17](https://www.kaggle.com/datasets/fedesoriano/stellar-classification-dataset-sdss17) on Kaggle, file `star_classification.csv`: 100,000 observations, 17 columns (photometric magnitudes `u, g, r, i, z`, `redshift`, sky position `alpha, delta`, survey identifiers, and the `class` label). Seven rows with sentinel magnitude values are removed, leaving 99,993 rows. The data is not included in this repository.

## Method in brief

- **Leakage control:** the 80/20 train-test split and all cross-validation folds are grouped by object (`obj_ID`, `alpha`, `delta`) and stratified by class. The test set is untouched until Section 19. Scalers, encoders, and statistics are fitted on training rows only.
- **Feature sets:** A = photometry (5 magnitudes + 4 colors), B = A + redshift, C = B + sky position. Deep learning and distance-based models use a low-collinearity representation (symmetric-log redshift, sin/cos of right ascension).
- **Model selection:** all candidates are scored on identical folds with default hyperparameters; a documented, deterministic rule picks one model and feature set. Only that model is tuned (30 random configurations x 5 folds).
- **Evaluation:** macro-F1 is the primary metric. The final model is compared with two baselines using a cluster bootstrap and McNemar's test, and stress-tested with photometric noise and missing bands or redshift.
- **Notebook map:** 01 overview, 02 setup, 03 ingestion, 04 data audit, 05 cleaning, 06 to 08 EDA and split, 09 to 10 features and data preparation, 11 to 16 candidate models, 17 tuning, 18 selection, 19 test evaluation, 20 error analysis, 21 interpretation, 22 artifacts.

## Setup

The recorded run used Python 3.14.3. Python 3.11 or newer should work but has not been tested.

```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
jupyter lab
```

Open `main.ipynb` and run all cells from the top.

## Data source configuration

`DATA_SOURCE` is set in Section 2.3 and accepts `LOCAL`, `API`, `MYSQL`, or `DRIVE`. The notebook default is `API` (Kaggle). Credentials and paths are read from a `.env` file in the project root (keep it out of version control):

```
# DATA_SOURCE = "LOCAL"
LOCAL_CSV_PATH=/path/to/star_classification.csv

# DATA_SOURCE = "API"
KAGGLE_USERNAME=your_username
KAGGLE_KEY=your_key
KAGGLE_DATASET_HANDLE=fedesoriano/stellar-classification-dataset-sdss17

# DATA_SOURCE = "MYSQL"
MYSQL_USER=...
MYSQL_PASSWORD=...
MYSQL_HOST=localhost
MYSQL_PORT=3306
MYSQL_DATABASE=...
MYSQL_TABLE_NAME=...

# DATA_SOURCE = "DRIVE" (Google Colab only)
DRIVE_PATH=/content/drive/MyDrive/star_classification.csv
```

The simplest route is to download the CSV manually, set `DATA_SOURCE = "LOCAL"`, and provide `LOCAL_CSV_PATH`. For `MYSQL`, also install `mysql-connector-python` (commented out in `requirements.txt`).

## Runtime

The slowest steps in the recorded CPU run were the Random Forest search (about 42 minutes), the MLP cross-validation (about 37 minutes), and the MLP improvement ladder. A GPU is used automatically for the MLP if PyTorch detects one. The seed is fixed (`RANDOM_STATE = 42`), but exact numbers can vary slightly across library versions and hardware.

## Outputs

The notebook creates these folders next to itself:

- `artifacts/data/processed/`: cleaned dataset, train and test feature tables, saved CV fold indices, label encoder, and feature-engineering config.
- `artifacts/models/`: the fitted Random Forest (`random_forest.joblib`), tuning results, feature importances, model-selection tables, development and test results, the experiment log, and `final_model_manifest.json` with versions, seeds, and a data fingerprint.

## Notes

- Only the model chosen in Section 16.4 gets a final fit and saved artifact. If a different model is selected on your run, the assertion in Section 17 stops the notebook by design.
