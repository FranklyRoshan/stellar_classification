## Dataset Identity & Provenance

* **Dataset Name:** Stellar Classification Dataset – SDSS17 (`star_classification.csv`)
* **Primary Source:** Sloan Digital Sky Survey Data Release 17 (SDSS DR17; Abdurro'uf et al., *ApJS*, `arXiv:2112.02026`), curated by `fedesoriano`
* **License & Access:** Public Domain (SDSS DR17 open data policy)
* **Problem Formulation:** Supervised Multi-Class Tabular Classification (`GALAXY` vs. `STAR` vs. `QSO`)
* **Dimensions & Footprint:** 100,000 observations × 18 columns (17 candidate features + 1 categorical target label; ~16.76 MB uncompressed CSV)

---

## Target Class Distribution (`class`)

The target variable exhibits moderate class imbalance (~3.14:1 ratio between the majority `GALAXY` class and minority `QSO` class), requiring stratified train/validation/test splits and macro-averaged evaluation metrics alongside per-class precision/recall.

| Class Label | Astrophysical Object Type | Sample Count | Proportion | Integer Encoding |
| --- | --- | --- | --- | --- |
| **`GALAXY`** | Gravitationally bound systems of stars, gas, dust, and dark matter | 59,445 | 59.45% | `0` |
| **`STAR`** | Milky Way stellar point sources ($z \approx 0$) | 21,594 | 21.59% | `1` (or `2`) |
| **`QSO`** | Quasi-Stellar Objects (luminous active galactic nuclei / quasars) | 18,961 | 18.96% | `2` (or `1`) |
| **Total** | **All Spectroscopic Targets** | **100,000** | **100.00%** | — |

---

## Complete Feature Schema & Engineering Disposition

From an ML/DL engineering standpoint, the 17 input attributes divide strictly into **intrinsic physical measurements** (photometric fluxes and spectroscopic redshift), **celestial coordinates**, and **survey/instrument metadata**.

| # | Column Name | Dtype | Physical / Operational Definition | Domain / Range | ML / DL Engineering Disposition |
| --- | --- | --- | --- | --- | --- |
| 1 | `obj_ID` | `int64` / `float64` | Unique SDSS Catalog Archive Server (CAS) image object identifier | $\sim 1.2376 \times 10^{18}$ | **Drop** — Arbitrary database key; causes memorization/overfitting |
| 2 | `alpha` | `float64` | Right Ascension (RA) angle at J2000 equatorial epoch | $[0^\circ, 360^\circ]$ | **Optional / Ablate** — Sky position; minimal intrinsic class signal |
| 3 | `delta` | `float64` | Declination (Dec) angle at J2000 equatorial epoch | $[-18.8^\circ, 83.0^\circ]$ | **Optional / Ablate** — Sky position; minimal intrinsic class signal |
| 4 | `u` | `float64` | Ultraviolet filter apparent magnitude (SDSS *ugriz* system) | $[10.9, 32.8]$ *(1 outlier at `-9999`)* | **Keep (Core)** — High discriminatory power for hot stars & QSOs |
| 5 | `g` | `float64` | Green filter apparent magnitude (SDSS *ugriz* system) | $[10.5, 31.6]$ *(1 outlier at `-9999`)* | **Keep (Core)** — Core optical flux band |
| 6 | `r` | `float64` | Red filter apparent magnitude (SDSS *ugriz* system) | $[9.82, 29.6]$ | **Keep (Core)** — Core optical flux band |
| 7 | `i` | `float64` | Near-Infrared filter apparent magnitude (SDSS *ugriz* system) | $[9.47, 32.1]$ | **Keep (Core)** — Core optical/NIR flux band |
| 8 | `z` | `float64` | Infrared filter apparent magnitude (SDSS *ugriz* system) | $[9.61, 29.4]$ *(1 outlier at `-9999`)* | **Keep (Core)** — Core infrared flux band |
| 9 | `run_ID` | `int64` | Scan run number identifying the specific imaging drift-scan | $[109, 8162]$ | **Drop** — Survey acquisition metadata |
| 10 | `rerun_ID` | `int64` | Image processing pipeline version number | Constant (`301`) | **Drop** — Zero-variance constant feature |
| 11 | `cam_col` | `int64` | Camera column identifying the scanline within the run | $\{1, 2, 3, 4, 5, 6\}$ | **Drop** — Focal-plane hardware metadata |
| 12 | `field_ID` | `int64` | Field number identifying each sky field within a scanline | Positive integers | **Drop** — Survey tiling metadata |
| 13 | `spec_obj_ID` | `uint64` / `float64` | Unique 64-bit identifier for optical spectroscopic observations | $\sim 10^{17}$–$10^{18}$ | **Drop (Leakage)** — Encodes SDSS spectroscopic targeting program |
| 14 | `class` | `object` (`str`) | Ground-truth spectroscopic classification label | `GALAXY`, `STAR`, `QSO` | **Target Variable ($y$)** |
| 15 | `redshift` | `float64` | Spectroscopic redshift ($z = \Delta\lambda / \lambda_0$) | $\approx -0.01$ to $> 7.0$ | **Keep (Primary)** — Single strongest predictor (~60%+ tree gain) |
| 16 | `plate` | `int64` | Spectroscopic aluminum plug-plate identifier | Positive integers | **Drop (Leakage)** — Collinear with `spec_obj_ID` ($r \approx 0.97$) |
| 17 | `MJD` | `int64` | Modified Julian Date of spectroscopic observation | Temporal integer | **Drop** — Observation timestamp metadata |
| 18 | `fiber_ID` | `int64` | Optical fiber ID pointing light to the spectrograph focal plane | $[1, 1000]$ | **Drop** — Instrument hardware metadata |

---

## Data Quality, Multicollinearity & Leakage Audit

* **Sentinel Missing Values (`-9999.0`):** While `df.isna().sum()` reports zero `NaN` entries, the photometric bands `u`, `g`, and `z` contain a corrupted SDSS error sentinel value of `-9999.0` (affecting a single extreme anomalous record). Leaving `-9999.0` uncleaned severely distorts `StandardScaler`/`MinMaxScaler` statistics and gradient updates in neural networks; filter or impute sentinel values (`< 0` magnitudes) prior to fitting scalers.
* **Target Leakage via Survey Identifiers:** `spec_obj_ID` and `plate` exhibit near-linear collinearity ($r \approx 0.97$) and encode SDSS spectroscopic target-selection bitmasks (e.g., BOSS galaxy plates vs. eBOSS quasar plates). Including `spec_obj_ID`, `plate`, or `MJD` artificially inflates validation accuracy by allowing models to exploit survey scheduling rather than astrophysical properties.
* **Photometric Multicollinearity:** Adjacent filter bands (`u`, `g`, `r`, `i`, `z`) are strongly positively correlated because overall apparent brightness scales all five bands simultaneously. While tree ensembles handle this naturally, linear models and MLPs benefit from color-index transformations and feature scaling.
* **Zero-Variance & High-Cardinality Noise:** `rerun_ID` has a single unique value (`301`) across all 100,000 rows and carries zero mutual information.

---

## ML & DL Preprocessing & Modeling Blueprint

**Canonical Feature Set ($X_{\text{physics}}$):** Restrict baseline training to the 6 core physical features (`u`, `g`, `r`, `i`, `z`, `redshift`), optionally benchmarking an 8-feature variant adding spatial coordinates (`alpha`, `delta`).

**Domain-Driven Feature Engineering:**
* **Astronomical Color Indices:** Compute adjacent and broad-band flux differences ($u - g$, $g - r$, $r - i$, $i - z$, $u - r$), which isolate spectral energy distribution (SED) slope independent of object distance/apparent brightness.
* **Redshift Transformations:** Apply signed log scaling (`np.sign(z) * np.log1p(np.abs(z))`) alongside raw `redshift` to resolve fine-grained separation near $z \approx 0$ (separating Galactic `STAR` objects from low-$z$ `GALAXY` sources) while compressing long-tail high-$z$ `QSO` values.
* **Band Summary Statistics:** Compute row-wise mean magnitude, standard deviation across `u–z`, and UV-to-IR slope (`u - z`).


**Scaling & Normalization:**
* **Gradient Boosted Decision Trees (XGBoost, LightGBM, CatBoost):** No feature scaling required; natively invariant to monotonic transformations and handles remaining `GALAXY` vs. `QSO` boundary non-linearities, routinely achieving ~97.8%–98.2% accuracy.
* **Deep Learning (Tabular ResNet / MLP with SiLU/GELU, LayerNorm/BatchNorm, Dropout, or 1D-CNN over ordered `u-g-r-i-z` bands):** Apply `RobustScaler` or `QuantileTransformer` (fit strictly on `X_train` after removing `-9999` sentinels) so heavy-tailed magnitudes do not destabilize gradient norms.


**Validation & Imbalance Strategy:** Use 5-fold `StratifiedKFold` cross-validation. Prefer class-weighted cross-entropy loss (`class_weight='balanced'`) or focal loss over synthetic oversampling (SMOTE) during evaluation so synthetic interpolations in sparse high-redshift regions do not leak across validation folds, and track **Macro-F1**, **Balanced Accuracy**, and **Log-Loss** as primary selection metrics.