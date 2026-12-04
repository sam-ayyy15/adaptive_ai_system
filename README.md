<div align="center">

<img src="docs/assets/header.svg" alt="Adaptive AI System: prediction models that pick themselves, and say how far to trust them" width="100%"/>

<br/>

![Python](https://img.shields.io/badge/Python-3.12-3776AB?style=for-the-badge&logo=python&logoColor=white)
![FastAPI](https://img.shields.io/badge/FastAPI-backend-009688?style=for-the-badge&logo=fastapi&logoColor=white)
![React](https://img.shields.io/badge/React-19-20232a?style=for-the-badge&logo=react&logoColor=61DAFB)
![scikit-learn](https://img.shields.io/badge/scikit--learn-models-F7931E?style=for-the-badge&logo=scikitlearn&logoColor=white)
![TensorFlow](https://img.shields.io/badge/TensorFlow-LSTM-FF6F00?style=for-the-badge&logo=tensorflow&logoColor=white)
![Real data](https://img.shields.io/badge/data-100%25%20real-22c55e?style=for-the-badge)

**Give it real data → it builds 5 prediction models → tests them fairly → keeps the best → tells you the answer in plain words, with a risk level and an honest range.**

[What it does](#-what-it-does) · [See it](#-see-it-in-action) · [How it works](#-how-it-works) · [Results](#-results-on-8-real-world-questions) · [Run it](#-run-it-yourself) · [Technical docs](docs/TECHNICAL.md)

</div>

---

## 💡 What it does

Choosing a prediction model is usually guesswork: *"Is this a job for a neural network? A decision tree? A simple line?"*
This system removes the guesswork:

| | |
|---|---|
| 📥 **Real data in** | Pulls live public data: CDC flu reports, stock prices, German electricity demand, house sales and more. No made-up numbers. |
| 🏁 **Five models compete** | Random Forest, Gradient Boosting, Linear Regression, ElasticNet and an LSTM neural network are each tuned and **tested on data they have never seen**. |
| 🏆 **The most reliable one wins** | It is saved as the "champion". Older versions are kept, so you can always roll back. |
| 🚦 **An answer you can act on** | The forecast becomes a risk level (**Low → Moderate → High → Critical**) plus a "likely range" that was checked against past mistakes. |

It is a full implementation of the research paper *"Model Management and Hyperparameter Optimization in Predictive Regression Pipelines"* (ICoICI-2025).

---

## 🎬 See it in action

<div align="center">
<img src="docs/demo.gif" alt="Dashboard tour: home, flu warning, forecast, model comparison, house-price prediction, technical view" width="92%"/>
<br/><sub>Home → Flu Surge Warning → Forecast → Which model won → House-price prediction → Technical view</sub>
</div>

The dashboard has two views:

* **Simple view** (default): plain questions, plain answers. Anyone can follow it.
* **Technical view**: one switch away. It shows every metric, every training run and the meta-learning engine.

---

## 🩺 The showcase: Flu Surge Early Warning

**The question:** *"How busy will doctors be with flu next week?"* Hospitals need to know 1–2 weeks ahead to plan staff, beds and medicine.

<div align="center">
<img src="docs/assets/risk.svg" alt="Next week's flu forecast is at the 93rd percentile: Critical risk" width="100%"/>
</div>

The system reads the CDC's weekly flu data and forecasts next week. It then compares that forecast with nearly 20 years of history (2003–2022) and gives a hospital-style action checklist. In a backtest over 241 weeks it was **28% more accurate than the simple guess "next week = this week"** and caught **102 of 107** real surge weeks.

<sub>Numbers as of 3 Dec 2026. They change every week as new CDC data arrives.</sub>

---

## ⚙️ How it works

<div align="center">
<img src="docs/assets/pipeline.svg" alt="Pipeline: collect, clean, profile, compete, pick, score risk, remember" width="100%"/>
</div>

1. **Collect**: download the latest real data from public sources.
2. **Clean**: fill gaps, turn categories into numbers, put everything on the same scale. For time series, add "what happened last week / last year" as inputs.
3. **Profile**: measure 24 traits of the data (size, seasonality, how strongly inputs move together) and suggest which models usually suit it. The suggestions come from what worked on 61 earlier real datasets.
4. **Compete**: train all five models. Each tries many settings, scored only on parts of the past it did not learn from.
5. **Pick**: the best one becomes the champion. It then sits a final exam on the most recent data, which no model ever saw.
6. **Score risk**: rank the forecast against history (higher than 90% of the past = Critical) and attach a likely range.
7. **Remember**: save every run and version, warn if quality drifts, and feed results back into step 3.

<div align="center">
<img src="docs/assets/models.svg" alt="Five models compete on the US flu forecast" width="100%"/>
</div>

---

## 📊 Results on 8 real-world questions

Every score is measured on recent data **the models never saw during training**.

| Question | Data source | How good? | Ups & downs explained¹ | vs simple guess² |
|---|---|:-:|:-:|:-:|
| How busy will doctors be with flu next week? | CDC (live) | 🟢 Excellent | **95%** | 28% better |
| How much electricity will Germany need tomorrow? | Energy-Charts + Open-Meteo (live) | 🟢 Excellent | **92%** | 64% better |
| How much heating will a building design need? | UCI | 🟢 Excellent | **100%** | — |
| What is a fair sale price for this house? | OpenML (Ames) | 🟢 Excellent | **91%** | — |
| How much will a diabetes patient's condition worsen? | scikit-learn | 🟡 Fair | **46%** | — |
| How much energy will a household's appliances use next hour? | UCI | 🟡 Fair | **44%** | about the same |
| How turbulent will the US stock market be (next 5 days)? | Yahoo Finance (live) | 🔴 Hard to predict | **25%** | 22% better |
| How turbulent will the Indian stock market be (next 5 days)? | Yahoo Finance (live) | 🔴 Hard to predict | **3%** | 15% better |

<sub>¹ R² on unseen data, shown as a percentage: 100% = perfect, 0% = no better than always guessing the average.
² Average error compared with "the next value equals the latest one". Only meaningful for time series.</sub>

Some questions are genuinely hard (stock-market turbulence is mostly random). The system **says so** instead of hiding it.

---

## 🔍 What we learned (honest findings)

* **Fixed rules are a poor way to choose a model.** The paper suggests rules like *"time series → neural network"*. Tested on 61 real datasets, those rules picked the best model only **5%** of the time.
* **Learning from experience works better, but only modestly.** A model trained on past experiments picked the best one **46%** of the time. That is about as good as always choosing Gradient Boosting (**48%**). So the system **trains and fairly tests every model** instead of trusting any single rule.
* **Ranges must be checked, not assumed.** A plain "90% range" was right only 75% of the time during flu surges. Separate ranges for normal and high-risk periods brought this up to **91%**. When a range still falls short (Indian stock market: 58%), the dashboard shows a warning.

<details>
<summary><b>More detail</b></summary>

<br/>

Model selection always uses cross-validation on the training data. The final test set is used only for reporting, so the published scores are not "tuned to the test".

Time series are split by date: the last 20% is locked away until the final exam.

All numbers come from [RESULTS.md](RESULTS.md), which is generated from the model registry (`python -m irap.cli report`). Nothing in it is hand-typed.

</details>

---

## 🚀 Run it yourself

**You need:** Python 3.12, Node.js 20+, and about 3 GB of free RAM. No API keys.

```bash
git clone https://github.com/sam-ayyy15/adaptive_ai_system.git
cd adaptive_ai_system

# 1. Install
python3 -m venv ~/.venvs/irap
~/.venvs/irap/bin/pip install -r backend/requirements.txt
(cd frontend && npm install)

# 2. Get real data and train (from backend/)
cd backend
~/.venvs/irap/bin/python -m irap.cli fetch --all       # download every dataset
~/.venvs/irap/bin/python -m irap.cli run ilinet_nat    # train the flu forecaster (~3 min)
cd ..

# 3. Start the API + dashboard
./start.sh      # then open http://127.0.0.1:5173
```

<details>
<summary><b>More commands</b></summary>

<br/>

Run these from `backend/` with the venv's Python:

```bash
python -m irap.cli run grid_load_de      # train any other dataset (see: python -m irap.cli --help)
python -m irap.cli kb build              # build the "learn from experience" knowledge base (61 datasets, ~1 h, resumable)
python -m irap.cli kb eval               # test how well each model-choosing strategy works
python -m irap.cli report                # regenerate RESULTS.md
python -m pytest -q tests                # run the test suite
```

The REST API documentation is at http://127.0.0.1:8000/docs while the server runs. The full guide is in [docs/TECHNICAL.md](docs/TECHNICAL.md).

</details>

---

## 🧰 Built with

| Part | Tools |
|---|---|
| Models | scikit-learn (Random Forest, Gradient Boosting, Linear Regression, ElasticNet, GridSearchCV) · TensorFlow/Keras (LSTM with early stopping) |
| Backend | Python · FastAPI · SQLite model registry · pandas |
| Frontend | React 19 · TypeScript · Vite · Tailwind CSS · Recharts · TanStack Query |
| Data | Delphi Epidata (CDC) · Yahoo Finance · Fraunhofer Energy-Charts · Open-Meteo · UCI · OpenML |

<details>
<summary><b>Project structure</b></summary>

```
backend/irap/
  data/            real-data downloaders (CDC, Yahoo, Energy-Charts, Open-Meteo, UCI, OpenML)
  preprocessing/   cleaning, encoding, scaling, time-series features
  meta/            data profiling, paper rules, knowledge base, model recommender
  models/          the five models (+ LSTM with callbacks)
  tuning/          grid search with cross-validation
  evaluation/      MSE / MAE / R² and the "simple guess" benchmark
  risk/            percentile risk levels and checked likely ranges
  registry/        model versions, champion, rollback
  history/         drift checks and the feedback loop
  usecases/flu.py  the Flu Surge Early Warning bulletin
  api/main.py      REST API
backend/tests/     automated tests
frontend/src/      dashboard (simple + technical views)
docs/              technical documentation, screenshots, README graphics
RESULTS.md         every measured number, generated from the registry
```

</details>

---

## 📚 Data credits

All data is public and real:

* [CDC ILINet via Delphi Epidata](https://cmu-delphi.github.io/delphi-epidata/)
* [Yahoo Finance](https://finance.yahoo.com/) (via `yfinance`)
* [Fraunhofer Energy-Charts](https://api.energy-charts.info/)
* [Open-Meteo](https://open-meteo.com/)
* [UCI Machine Learning Repository](https://archive.ics.uci.edu/)
* [OpenML](https://www.openml.org/)
* the scikit-learn diabetes dataset (Efron et al., 2004)

Datasets are downloaded on your machine and are not stored in this repository.

<div align="center">
<br/>
<sub>Based on <i>"Model Management and Hyperparameter Optimization in Predictive Regression Pipelines"</i>, ICoICI-2025.</sub>
</div>
