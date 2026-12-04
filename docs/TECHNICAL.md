# Technical documentation: IRAP (Intelligent Regression Analytics Pipeline)

> The friendly overview is in the [main README](../README.md). This page is the full technical reference.

A working implementation of the paper **“Model Management and Hyperparameter Optimization in Predictive
Regression Pipelines”** (ICoICI-2025, pp. 1598–1604). It provides:

* automated preprocessing,
* a meta-learning **Smart Adaptive Module** that recommends a regression algorithm,
* five regression models (Random Forest, Gradient Boosting, Linear Regression, ElasticNet, LSTM) tuned with **GridSearchCV**,
* MSE/MAE/R² evaluation,
* percentile **risk scoring**,
* model versioning and champion management,
* a historical-analysis feedback loop,
* a REST API and a React dashboard.

**Every dataset is real.** Nothing is synthetic or a dummy.

---

## 1. Feasibility analysis

| Paper element | Feasible? | How it is realised |
|---|---|---|
| Automated preprocessing of heterogeneous data | Yes | Type inference, ID/constant dropping, median/mode imputation, one-hot encoding, date expansion |
| Meta-learning model selection (Fig. 3) | Yes | 24 meta-features. The meta-knowledge base comes from real experiments on ~60 datasets. A Random-Forest meta-model is evaluated leave-one-*family*-out (near-duplicate series held out together) |
| Rule-based selection (Sec. V-C) | Yes | The three rules, implemented verbatim, plus two supporting rules from Sec. V-B |
| RF, GBR, LR, ElasticNet, LSTM | Yes | scikit-learn, plus TensorFlow/Keras for the LSTM (CPU) |
| GridSearchCV hyperparameter tuning | Yes | Every model, the LSTM included via a scikit-learn-compatible Keras wrapper |
| DL callbacks: Early Stopping, Model Checkpointing | Yes | `keras.callbacks.EarlyStopping(restore_best_weights)` + `ModelCheckpoint(.keras)` |
| Risk scoring → percentile calculation | Yes | Percentile of the prediction within the historical target distribution, with Low/Moderate/High/Critical bands. 90% prediction intervals are level-conditional split-conformal, and their coverage is validated on hold-out cases not used to build them |
| Historical analysis & evaluation (feedback arrow) | Yes | Run registry, drift check against earlier runs, and results written back into the meta-knowledge base, after which the meta-model retrains |
| Model persistence / deployment | Yes | Versioned artifacts (joblib / `.keras`), champion promotion and rollback, FastAPI serving |
| Case studies: healthcare, finance, energy | Yes, with **public** data | CDC ILINet, Yahoo Finance, Energy-Charts + Open-Meteo, UCI, OpenML (see §2) |
| Paper’s quoted case-study numbers (e.g. “30 % error reduction”) | **Not reproducible** | These figures are cited from other organisations’ private data. This project reports its **own measured results** instead (§6) |
| Federated learning, edge deployment, AutoML benchmarking (Sec. IV, future work) | Out of scope | Listed in the paper as related or future work, not as part of the system |

Hardware it was built and tested on: 16 CPU cores, about 3 GB RAM (WSL2), no GPU. Everything runs on CPU.

## 2. Real data sources (no API keys needed)

| Domain (paper) | Dataset id | Source | Task |
|---|---|---|---|
| Healthcare demand forecasting | `ilinet_nat`, `ilinet_hhs1…10` | CDC ILINet weekly weighted-ILI %, via the [Delphi Epidata API](https://cmu-delphi.github.io/delphi-epidata/) (2002 → present, live) | Next-week forecast |
| Healthcare (tabular) | `diabetes` | Efron et al. (2004), bundled with scikit-learn | Disease progression |
| Financial forecasting / risk | `sp500_vol`, `nifty_vol`, `dji_vol`, `nasdaq_vol`, `ftse_vol`, `n225_vol`, `jpm_vol`, `hdfcbank_vol` | Yahoo Finance daily prices (via `yfinance`, live) | 5-day-ahead realised volatility |
| Energy / smart grid (“European city”, Case C) | `grid_load_de`, `grid_load_fr/nl/at` | [Fraunhofer Energy-Charts](https://api.energy-charts.info/) national load + [Open-Meteo](https://open-meteo.com/) weather (live) | Next-day load (GW) |
| Energy (household) | `appliances_energy` | UCI #374, Candanedo et al. (2017) | Next-hour appliance energy |
| Energy (buildings) | `energy_efficiency` | UCI #242, Tsanas & Xifara (2012) | Heating load |
| Resource allocation, categorical-heavy | `ames_housing` | OpenML #42165, De Cock (2011) | Sale price |
| Meta-knowledge base | `openml_*` | [OpenML-CTR23](https://www.openml.org/s/353), a curated suite of 35 real regression datasets | — |

Data are cached as parquet in `data/raw/` with a JSON sidecar recording the fetch time. You can also upload your own CSV from the UI.

## 3. Architecture: diagram → code

**Fig. 2 (main pipeline)**, orchestrated by `backend/irap/pipeline.py`:

| Fig. 2 box | Code |
|---|---|
| Data Preprocessing | `preprocessing/profile.py`, `preprocessing/design.py` |
| Meta Features | `meta/features.py` |
| Smart Adaptive Module (choose preferred algorithm) | `meta/adaptive.py` (hybrid of `meta/meta_model.py` and `meta/rules.py`) |
| Standardization | `preprocessing/build.py` (scaler inside each CV fold); LSTM scaling in `models/lstm.py` |
| Model types: Ensemble / Deep learning / Linear | `models/repository.py`, `models/lstm.py` |
| Callbacks in DL (Early Stopping, Model Checkpointing) | `models/lstm.py` |
| Model evaluation metrics (MSE, MAE, R²) | `evaluation/metrics.py` |
| Hyperparameter Tuning → Grid Search with CV | `tuning/grid.py` |
| Risk Scoring → Percentile Calculation | `risk/scoring.py` |
| Historical Analysis & Evaluation (feedback) | `history/analysis.py`, `registry/store.py` |

* **Fig. 3 (meta-engine):** `meta/build_kb.py` computes meta-features and runs ML experiments to build the meta-knowledge base (SQLite tables `kb_datasets`, `kb_experiments`). `meta/meta_model.py` builds the meta-dataset and trains the meta-model. `meta/adaptive.py` is the suggestion engine.
* **Fig. 1 (bootstrap ensemble with averaging):** realised by the Random Forest. The run page shows every bootstrap tree’s prediction and their average (`serving.rf_explain`).

### Methodological safeguards

* **Model selection uses cross-validated MSE on the training split only.** The hold-out test set is used for reporting only, never for selection.
* **Time series:**
  * each sample is a forecast origin *t* with label *y(t+h)*, built from lag, rolling, exogenous and target-calendar features;
  * the LSTM sees the last *window* steps;
  * the split is chronological, with a purge gap of *h−1* samples;
  * CV uses `TimeSeriesSplit(gap=h−1)`;
  * tests verify there is no leakage.
* **Scaling is fitted inside each fold** (sklearn `Pipeline`). LSTM inputs are clipped, and near-constant channels are not rescaled.
* **Every time-series result is compared with the naive forecast** "same as *h* steps earlier", so a high R² on a smooth series cannot pass as skill.
* **Prediction intervals are calibrated separately for High/Critical forecasts.** Errors grow with the level. A single fixed-width band covered only 55–75% of real values in exactly those weeks.
* **The meta-learning evaluation holds near-duplicates out together.** The 11 ILINet series, 8 volatility series and 4 grid-load series are each held out as a group. Plain leave-one-dataset-out overstated accuracy by about 10 points.

## 4. Setup

```bash
# Backend (Python 3.12)
python3 -m venv ~/.venvs/irap            # a venv on the Linux filesystem is much faster than /mnt/c under WSL
~/.venvs/irap/bin/pip install -r backend/requirements.txt

# Frontend (Node 20+)
cd frontend && npm install
```

## 5. Usage

All backend commands run from `backend/`:

```bash
PY=~/.venvs/irap/bin/python

$PY -m irap.cli fetch --all            # download/cache every real dataset
$PY -m irap.cli kb build               # Fig. 3: build the meta-knowledge base + train the meta-model (~1–1.5 h, resumable)
$PY -m irap.cli kb eval                # leave-one-family-out evaluation of selection strategies
$PY -m irap.cli recommend grid_load_de # Smart Adaptive Module recommendation
$PY -m irap.cli run ilinet_nat         # full Fig. 2 pipeline (all models, full grids)
$PY -m irap.cli run ames_housing --algorithms auto   # train only the top-2 recommended models
$PY -m irap.cli report                 # write RESULTS.md (all numbers computed from the registry)
$PY -m irap.cli recalibrate            # recompute risk intervals of trained models from stored hold-out predictions
$PY -m irap.cli serve                  # REST API on http://127.0.0.1:8000  (docs at /docs)
```

Dashboard (development): `cd frontend && npm run dev`, then open http://127.0.0.1:5173. Requests to `/api` are proxied to port 8000.

Dashboard (single process): `cd frontend && npm run build`, then run `irap.cli serve`, which serves `frontend/dist` at http://127.0.0.1:8000.

**Two views.** The dashboard opens in a **simple view** written for non-specialists:
* Home: what the system does, the live flu forecast, and every dataset as a plain question, graded Excellent / Good / Fair / Hard to predict.
* Flu Surge Warning.
* Datasets: Forecast, Which model won, The data.
* How it works: the Fig. 2 pipeline in 7 everyday steps.

Jargon (R², percentile, cross-validation, the simple-guess baseline) has hover explanations. The **Technical details** switch at the bottom of the menu reveals everything else:
* the technical overview, pipeline runs and meta-learning pages;
* all metrics (MSE/RMSE/MAE/CV R²);
* the data profile, the advanced training options and the model versions.

Add `?technical=1` or `?technical=0` to any URL to open it in a given view. The design follows progressive disclosure (show the essentials first, keep details one click away).

Tests: `cd backend && $PY -m pytest`. These use only real, offline data: the scikit-learn diabetes set and statsmodels’ Mauna Loa CO₂ series.

### REST API (main endpoints)

| Method | Path | Purpose |
|---|---|---|
| GET | `/api/datasets` · `/api/datasets/{id}/preview` · `/profile` | Catalog, data preview, meta-features + recommendation |
| POST | `/api/datasets/{id}/refresh` · `/api/datasets/upload` | Pull the latest real data · register a CSV |
| POST / GET | `/api/runs` · `/api/runs/{id}` | Launch a pipeline run (background worker) · live stage status |
| GET / POST | `/api/models?dataset_id=` · `/api/models/{id}/promote` | Model registry · champion promotion / rollback |
| GET | `/api/forecast/{dataset_id}` | Champion forecast + percentile risk + interval (time series) |
| POST | `/api/predict/{dataset_id}` | Champion prediction + risk (tabular). Fields left out get typical values (median / most frequent), listed in `filled_with_typical` |
| GET | `/api/summary` | One plain-language row per featured dataset: champion, quality grade, improvement vs the naive forecast |
| GET | `/api/models/{id}/rf-explain` | Fig. 1 bootstrap-tree view |
| GET | `/api/history/{dataset_id}` | Historical analysis and drift status |
| GET / POST | `/api/meta/kb` · `/api/meta/model` · `/api/meta/build` · `/api/meta/retrain` | Meta-knowledge base and meta-model |

## 6. Showcase use case: Flu Surge Early Warning

Dashboard → **Flu Surge Warning** (`/flu`), API `GET /api/usecases/flu-surge`, code `backend/irap/usecases/flu.py`.

It turns the champion CDC ILINet forecast into a weekly bulletin a hospital capacity planner can act on:

* next week's forecast in plain words and real units (% of outpatient visits that are influenza-like illness), with a likely range;
* the risk level (Low / Moderate / High / Critical), with its thresholds in real units;
* this season compared with last season and a typical season;
* an example action checklist for the current level;
* a backtest on four unseen flu seasons: average error, improvement over the naive "next week = this week" guess, surge weeks caught and false alarms;
* a glossary and data provenance;
* a "Print bulletin" button.

Every number is computed from the live data and the persisted model. "Refresh from CDC" pulls the newest week.

## 7. Measured results

See **[RESULTS.md](../RESULTS.md)**, which the evaluation script generates from the database after the knowledge base and featured runs complete.

## 8. Validation findings and limitations (honest notes)

These findings come from a correctness audit. Each one was found, measured and fixed or disclosed. The numbers are in [RESULTS.md](../RESULTS.md).

* **The paper's rules (Sec. V-C) rarely pick the best model on real data.** They pick it about 5% of the time. The temporal rule sends every time series to the LSTM, but the LSTM won on only 1 of 61 datasets: tuned linear and boosted models with lag features generalise better on series of a few thousand points. Blending the rules 70/30 into the meta-model lowered accuracy. The deployed Smart Adaptive Module therefore lets the meta-model rank the algorithms and uses the rules to explain the data profile, break ties and cover the cold start.
* **The meta-model ties a strong default but does not beat it.** Under leave-one-family-out evaluation (61 datasets, 41 independent families), the learned recommender reaches about 46% top-1 (67% top-2) with mean regret ≈ 0.017. Always choosing Gradient Boosting gives 47.5% and 0.0165. More, and more diverse, datasets would be needed for meta-learning to add value. This does not affect deployed models: every run trains all eligible models and selects by cross-validation.
* **Model selection is by cross-validation, not by the test set,** so the champion is sometimes not the best model on the test set (e.g. ILINet: ElasticNet selected, Gradient Boosting best on test by 0.013 R²). This is intended: choosing by the test set would bias the reported scores.
* **Some problems are barely predictable,** and the system says so instead of hiding it:
  * appliances energy beats the naive forecast by only 0.5% in mean absolute error;
  * NIFTY volatility reaches only R² ≈ 0.03;
  * the forest-fires dataset (OpenML) has R² ≈ 0 for every model.
* **NIFTY's interval under-covers in High-volatility periods** (58% instead of 90%), because there are too few such periods in its hold-out data to calibrate on. The dashboard flags intervals whose validated coverage is below 80%.
* **The flu forecast is a nowcast.** CDC publishes with a one-to-two-week delay, so "next reported week" can already lie in the past on the calendar. The bulletin states this explicitly.
* **The deployed models are not refitted on the most recent data:** each is trained on its training split. The flu model learned from 2003–2022 and was tested on 2022–2026. Refitting on all data before deployment would be a reasonable production step, but then no hold-out estimate would remain for it.
* **The LSTM runs on CPU with modest grids** to fit the hardware budget. Larger grids and GPUs may change its ranking.
* **Live sources can change or rate-limit:** Delphi, Yahoo, Energy-Charts and Open-Meteo. Fetchers retry with back-off, and cached data keep the system usable offline.

## Project structure

```
backend/irap/      config, data/ (sources + catalog), preprocessing/, meta/, models/, tuning/,
                   evaluation/, risk/, registry/, history/, pipeline.py, serving.py, jobs.py, api/, cli.py
backend/tests/     pytest suite (real offline data)
frontend/src/      React + TypeScript dashboard (simple: Home, Flu Surge, Datasets, Dataset detail, How it works; technical: Overview, Runs, Run detail, Meta-learning)
data/raw/          cached real datasets          artifacts/   SQLite registry, model artifacts, meta-model
```
