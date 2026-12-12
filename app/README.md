# Stellar classifier (SDSS17 Streamlit app)

A web app for the project in `main.ipynb`. Give it an object's brightness in five filters (u, g, r, i, z) and its
redshift, and it says whether the object is a Star, a Galaxy or a Quasar (QSO).

The five models from the notebook are the tabs under the title: **Random Forest, XGBoost, Logistic Regression, KNN, MLP**,
followed by an **About** tab that explains the project, the data, the feature sets and the test-set results.
The Random Forest scored best (test macro-F1 0.9769), so it is selected when the page opens.

## How the page works

- **Model tabs (above the model status panel, fused to it like a browser tab):** which model answers. Random Forest is selected first because it scored best.
- **Prediction type: Single / Batch switch (right end of the tab strip):** how you give data. Panels that do not apply are not drawn, and the
  others take their space, so every row of cards shares the full width and one height.
  - **Batch:** the model panel and the **Classify a file** panel. Upload a CSV with the columns the model needs
    (any other columns are ignored). Rows with missing values or a `-9999` brightness are skipped. Results appear below: the
    predicted classes chart (with the average confidence at its top right), plus a table of your inputs followed by
    `confidence`, one probability per class and `predicted_class` (last column). The file's own `class` column is not repeated in the table or the download. Skipped rows have blank predictions.
  - **Single** (default, the page opens in this mode): the model panel on top, then **Describe the object** (left) and **Verdict** (right) side by side, the same size. Type the values
    and read the class, the confidence and the probability of each class.
- **About tab:** a page of its own (no model is loaded and the Single / Batch switch is hidden). Its text is `templates/about.html`;
  the two result tables are filled from `stellar/notebook_results.py`, so they stay in sync with the notebook numbers.
- After a CSV is uploaded, the file chip has only its x (remove) button; Streamlit's "+" (add files) button is hidden.
- XGBoost and Logistic Regression were trained with the object's position on the sky, so on those two tabs two extra boxes
  appear (alpha, delta). The other three models do not use them.
- **Hyperparameters in the model status panel** are read from the `*summary.json` file(s) in `models/` (if a model has more than one
  summary file, all are read, `<model>_summary.json` first). A value missing from the summary falls back to the loaded model.
  What is shown: Random Forest: trees, max depth, min leaf size, criterion. XGBoost: trees, max depth, subsample, learning rate.
  Logistic Regression: C, class weight. KNN: neighbours, vote weights, distance. MLP: architecture (Residual), capacity (width × blocks),
  learning rate, dropout. The code is `stellar/models/hyperparams.py`.
- If a model's file is missing, only that tab says so. The other tabs keep working.

## Project structure

```
your-project/
├── main.ipynb
├── app.py                      entry point: page setup and the order of the sections
├── requirements.txt
├── .streamlit/config.toml      theme: pure black (dark) and pure white (light)
├── models/                     the files the notebook saved (see below)
├── data/test_features.csv      optional: example buttons use real test objects
│
├── stellar/                    Python code
│   ├── config.py               constants from the notebook (ranges, class names and colours)
│   ├── features.py             builds each model's input columns (colours, symmetric-log redshift, sin/cos of alpha)
│   ├── models/                 the five models behind one interface
│   │   ├── specs.py            the tab order and each model's files
│   │   ├── loading.py          find the models folder, check availability, load a model
│   │   ├── backends.py         scikit-learn and XGBoost wrappers
│   │   ├── hyperparams.py      reads the hyperparameter boxes from the *summary.json files
│   │   └── mlp_numpy.py        the residual MLP, run with NumPy (PyTorch is not needed)
│   ├── notebook_results.py     test-set results of each model (shown in the model status panel)
│   ├── examples.py             example objects and the session state for the inputs
│   ├── validation.py           out-of-range warnings, non-physical row check
│   ├── pipeline.py             classify a whole uploaded table
│   ├── charts.py               Plotly figures
│   ├── tables.py               banded (striped) rows for every table
│   ├── rendering.py            loads templates and CSS and sends them to Streamlit
│   └── views/                  one file per section of the page
│       ├── top_bar.py  model_tabs.py  mode_toggle.py  layout.py  about.py
│       ├── header.py  input_card.py  verdict_card.py  side_cards.py
│       └── batch.py  errors.py
│
├── templates/                  HTML and Markdown (Jinja templates, no Python in them)
└── assets/
    ├── style.css               all styling, in numbered sections
    └── icons/                  star.svg  galaxy.svg  qso.svg
```

Files the app reads from `models/` (all written by the notebook):

| Tab | Files |
|---|---|
| XGBoost | `xgboost_model.json`, `xgboost_summary.json` |
| Random Forest | `random_forest.joblib`, `random_forest_summary.json` |
| MLP | `mlp_residual.safetensors`, `mlp_scaler.joblib`, `mlp_config.json` |
| Logistic Regression | `logistic_regression.joblib`, `logistic_regression_summary.json` |
| KNN | `knn.joblib`, `knn_summary.json` |

The `*_summary.json` files tell the app exactly which input columns each model was trained on, so keep them next to the models.
The app also finds the notebook's original layout (`artifacts/models/`).

Where to change things:
- **Text on the page:** `templates/`.
- **Colours, spacing, fonts:** `assets/style.css`.
- **Class names, colours, descriptions:** `stellar/config.py`.
- **Tab order, default model, model descriptions:** `stellar/models/specs.py`.
- **Mode names or the default mode:** `stellar/config.py` (`MODE_PRELOADED`, `MODE_MANUAL`, `DEFAULT_MODE`; the default is Single).
- **Which hyperparameters are shown for each model:** `stellar/models/hyperparams.py`.
- **Card widths in each row:** the `.st-key-cards-...` rules in `assets/style.css`.

## Run it (Windows cmd)

Use **Python 3.12** (3.10 to 3.13 also work; very new releases such as 3.15 do not have full package support yet and the saved
models may fail to load). Put the whole folder next to `main.ipynb` (or put your `models/` folder inside it), then:

```
cd /d C:\path\to\your\folder
py -3.12 -m venv venv
venv\Scripts\activate
python --version
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
python -m streamlit run app.py
```

It opens at `http://localhost:8501`. Streamlit 1.51 or newer is needed for the light and dark themes.

`requirements.txt` pins scikit-learn to **1.9.1**, the version the models were trained with (recorded in each model's summary JSON
as `scikit_learn_version`). A different version can stop the models loading, with an error such as
`__cinit__() takes exactly 4 positional arguments`. If you retrain the models with another version, change that line.
If your models live somewhere else, set `STELLAR_MODEL_DIR` to that folder.

Mac / Linux: `python3 -m venv venv`, `source venv/bin/activate`, then the same pip and streamlit commands.

## Host it online (Streamlit Community Cloud)

- Push the whole project to GitHub, including the `models/` folder (check `.gitignore` does not exclude `*.joblib` or `*.json`)
  and the hidden `.streamlit/` folder.
- When deploying, set the main file to `app.py` and, under **Advanced settings**, set the **Python version to 3.12**.
  `requirements.txt` cannot set it. An app that is already deployed may need to be deleted and deployed again to change it.
- To lock every package to the versions that work on your PC, run `python -m pip freeze` in the working environment and copy
  the lines for streamlit, pandas, numpy, scikit-learn, plotly, joblib, jinja2, xgboost and safetensors into `requirements.txt`.
- After pushing a change, reboot the app from the host's menu so it reinstalls the packages.

## Light and dark mode

Open the **⋮ menu** (top right) and pick **System**, **Light** or **Dark**. Dark is pure black and light is pure white.
The colours are set in `.streamlit/config.toml`, so keep that folder when you share the project.

## Notes

- Every model **needs redshift**. The notebook showed that without it the macro-F1 falls to about 0.47.
- Without `test_features.csv`, the galaxy example uses real rows from the notebook. The star and quasar examples are typical
  values, not specific catalogue objects.
- KNN keeps the whole training set inside its file, so classifying a very large CSV with it is slow.
