# Measured results

Generated 2026-12-03 07:37 from `artifacts/irap.db` by `python -m irap.cli report`. All datasets are real. Metrics are on hold-out test splits (chronological for time series), and models were selected by cross-validated MSE on the training split.

## 1. Pipeline runs on the featured datasets (latest completed run, full grids)

### US Influenza-Like Illness (CDC ILINet, national) (`ilinet_nat`)

Source: Delphi Epidata API. Samples: 966 train / 242 test. Target `wili`, horizon 1 step(s).

| Model | Test R² | MSE | RMSE | MAE | CV R² | Best hyperparameters |
|---|---|---|---|---|---|---|
| Gradient Boosting Regressor | 0.9662 | 0.08592 | 0.2931 | 0.1802 | 0.9453 | learning_rate=0.1, max_depth=2, n_estimators=100 |
| Linear Regression | 0.9549 | 0.1149 | 0.3389 | 0.1805 | 0.9452 | fit_intercept=True |
| Random Forest Regressor | 0.9537 | 0.118 | 0.3435 | 0.1942 | 0.9292 | max_depth=10, min_samples_leaf=1, n_estimators=100 |
| ElasticNet ★ | 0.9536 | 0.1181 | 0.3436 | 0.1834 | 0.9466 | alpha=0.001, l1_ratio=0.9 |
| LSTM | 0.93 | 0.1783 | 0.4222 | 0.2644 | 0.8646 | lookback=13, units=32 |

★ = selected by CV. Smart Adaptive Module recommended **Gradient Boosting Regressor** (hybrid); it ranked 1 of 5 on the test set. Rules fired: temporal_dependency.
Naive benchmark ("same as 1 step(s) earlier"): MAE 0.2547, R² 0.924. Selected model MAE 0.1839, **+27.8%** vs naive.
90% prediction interval (level-conditional split conformal): validated coverage on unseen hold-out cases 92.6% overall, 91.4% when the forecast is High/Critical (a single fixed-width band would give 75.2%).
Latest forecast for 2026-11-22: **4.298**, 93rd percentile of history → **Critical** risk (at run time).

### Diabetes Disease Progression (Efron et al., 2004) (`diabetes`)

Source: scikit-learn bundled dataset. Samples: 353 train / 89 test. Target `disease_progression`.

| Model | Test R² | MSE | RMSE | MAE | CV R² | Best hyperparameters |
|---|---|---|---|---|---|---|
| Gradient Boosting Regressor | 0.4819 | 2745 | 52.39 | 42.59 | 0.4053 | learning_rate=0.05, max_depth=2, n_estimators=100 |
| ElasticNet ★ | 0.4599 | 2861 | 53.49 | 43.01 | 0.4733 | alpha=0.1, l1_ratio=0.1 |
| Linear Regression | 0.4526 | 2900 | 53.85 | 42.79 | 0.4704 | fit_intercept=False |
| Random Forest Regressor | 0.4432 | 2950 | 54.32 | 43.74 | 0.3888 | max_depth=10, min_samples_leaf=3, n_estimators=300 |

★ = selected by CV. Smart Adaptive Module recommended **Gradient Boosting Regressor** (hybrid); it ranked 1 of 4 on the test set. Rules fired: strong_numeric_correlation.
90% prediction interval (level-conditional split conformal): validated coverage on unseen hold-out cases 91.0% overall, 100.0% when the forecast is High/Critical (a single fixed-width band would give 100.0%).

### S&P 500 Realised Volatility (financial risk) (`sp500_vol`)

Source: Yahoo Finance. Samples: 4,362 train / 1,092 test. Target `rv5`, horizon 5 step(s).

| Model | Test R² | MSE | RMSE | MAE | CV R² | Best hyperparameters |
|---|---|---|---|---|---|---|
| Gradient Boosting Regressor | 0.2593 | 58.39 | 7.641 | 4.863 | 0.2483 | learning_rate=0.05, max_depth=2, n_estimators=100 |
| ElasticNet ★ | 0.2538 | 58.82 | 7.669 | 4.922 | 0.3568 | alpha=1.0, l1_ratio=0.9 |
| Random Forest Regressor | 0.2235 | 61.21 | 7.824 | 5.081 | 0.1604 | max_depth=10, min_samples_leaf=3, n_estimators=300 |
| LSTM | 0.2225 | 61.29 | 7.829 | 4.983 | 0.2913 | lookback=30, units=32 |
| Linear Regression | 0.2161 | 61.79 | 7.861 | 5.044 | 0.3274 | fit_intercept=True |

★ = selected by CV. Smart Adaptive Module recommended **ElasticNet** (hybrid); it ranked 2 of 5 on the test set. Rules fired: temporal_dependency, missing_values.
Naive benchmark ("same as 5 step(s) earlier"): MAE 6.353, R² -0.219. Selected model MAE 4.925, **+22.5%** vs naive.
90% prediction interval (level-conditional split conformal): validated coverage on unseen hold-out cases 89.3% overall, 88.5% when the forecast is High/Critical (a single fixed-width band would give 64.2%).
Latest forecast for 2026-12-09: **19.77**, 78th percentile of history → **High** risk (at run time).

### NIFTY 50 Realised Volatility (financial risk) (`nifty_vol`)

Source: Yahoo Finance. Samples: 3,456 train / 865 test. Target `rv5`, horizon 5 step(s).

| Model | Test R² | MSE | RMSE | MAE | CV R² | Best hyperparameters |
|---|---|---|---|---|---|---|
| ElasticNet ★ | 0.03375 | 44.69 | 6.685 | 4.34 | 0.1891 | alpha=0.1, l1_ratio=0.1 |
| Linear Regression | 0.02475 | 45.11 | 6.716 | 4.366 | 0.1775 | fit_intercept=True |
| LSTM | 0.01575 | 45.52 | 6.747 | 4.378 | 0.1771 | lookback=15, units=32 |
| Gradient Boosting Regressor | -0.01068 | 46.74 | 6.837 | 4.458 | 0.04264 | learning_rate=0.1, max_depth=2, n_estimators=100 |
| Random Forest Regressor | -0.06726 | 49.36 | 7.026 | 4.618 | -0.0807 | max_depth=20, min_samples_leaf=3, n_estimators=300 |

★ = selected by CV. Smart Adaptive Module recommended **ElasticNet** (hybrid); it ranked 1 of 5 on the test set. Rules fired: temporal_dependency, missing_values.
Naive benchmark ("same as 5 step(s) earlier"): MAE 5.131, R² -0.434. Selected model MAE 4.355, **+15.1%** vs naive.
90% prediction interval (level-conditional split conformal): validated coverage on unseen hold-out cases 88.9% overall, 58.3% when the forecast is High/Critical (a single fixed-width band would give 58.3%).
Latest forecast for 2026-12-06: **16.22**, 67th percentile of history → **Moderate** risk (at run time).

### Germany Daily Electricity Load + Weather (smart grid) (`grid_load_de`)

Source: Energy-Charts API + Open-Meteo. Samples: 2,314 train / 579 test. Target `load_gw`, horizon 1 step(s).

| Model | Test R² | MSE | RMSE | MAE | CV R² | Best hyperparameters |
|---|---|---|---|---|---|---|
| Gradient Boosting Regressor | 0.9247 | 3.272 | 1.809 | 1.258 | 0.8641 | learning_rate=0.05, max_depth=3, n_estimators=300 |
| Random Forest Regressor | 0.9236 | 3.321 | 1.822 | 1.283 | 0.8534 | max_depth=None, min_samples_leaf=1, n_estimators=300 |
| ElasticNet | 0.9194 | 3.503 | 1.872 | 1.272 | 0.888 | alpha=0.001, l1_ratio=0.9 |
| Linear Regression ★ | 0.9193 | 3.509 | 1.873 | 1.274 | 0.888 | fit_intercept=True |
| LSTM | 0.9165 | 3.63 | 1.905 | 1.314 | 0.8456 | lookback=14, units=64 |

★ = selected by CV. Smart Adaptive Module recommended **Gradient Boosting Regressor** (hybrid); it ranked 1 of 5 on the test set. Rules fired: temporal_dependency.
Naive benchmark ("same as 1 step(s) earlier"): MAE 3.512, R² 0.423. Selected model MAE 1.273, **+63.8%** vs naive.
90% prediction interval (level-conditional split conformal): validated coverage on unseen hold-out cases 91.2% overall, 92.2% when the forecast is High/Critical (a single fixed-width band would give 93.5%).
Latest forecast for 2026-12-02: **66.56**, 97th percentile of history → **Critical** risk (at run time).

### Appliances Energy Use, Low-Energy House (UCI) (`appliances_energy`)

Source: UCI ML Repository #374. Samples: 2,497 train / 625 test. Target `appliances_wh`, horizon 1 step(s).

| Model | Test R² | MSE | RMSE | MAE | CV R² | Best hyperparameters |
|---|---|---|---|---|---|---|
| ElasticNet | 0.4458 | 8.964e+04 | 299.4 | 175.6 | 0.3937 | alpha=0.1, l1_ratio=0.9 |
| Gradient Boosting Regressor ★ | 0.4365 | 9.114e+04 | 301.9 | 188.2 | 0.43 | learning_rate=0.05, max_depth=2, n_estimators=100 |
| Linear Regression | 0.4314 | 9.197e+04 | 303.3 | 180.1 | 0.002108 | fit_intercept=True |
| Random Forest Regressor | 0.4017 | 9.678e+04 | 311.1 | 205.3 | 0.4235 | max_depth=None, min_samples_leaf=3, n_estimators=300 |
| LSTM | 0.2499 | 1.213e+05 | 348.3 | 259.7 | 0.2079 | lookback=12, units=32 |

★ = selected by CV. Smart Adaptive Module recommended **ElasticNet** (hybrid); it ranked 1 of 5 on the test set. Rules fired: temporal_dependency.
Naive benchmark ("same as 1 step(s) earlier"): MAE 188.9, R² 0.224. Selected model MAE 188.1, **+0.5%** vs naive.
90% prediction interval (level-conditional split conformal): validated coverage on unseen hold-out cases 91.0% overall, 91.8% when the forecast is High/Critical (a single fixed-width band would give 78.0%).
Latest forecast for 2016-05-27: **691.1**, 77th percentile of history → **High** risk (at run time).

### Building Energy Efficiency — Heating Load (UCI) (`energy_efficiency`)

Source: UCI ML Repository #242. Samples: 614 train / 154 test. Target `heating_load`.

| Model | Test R² | MSE | RMSE | MAE | CV R² | Best hyperparameters |
|---|---|---|---|---|---|---|
| Gradient Boosting Regressor ★ | 0.9983 | 0.1765 | 0.4202 | 0.2762 | 0.9984 | learning_rate=0.1, max_depth=5, n_estimators=300 |
| Random Forest Regressor | 0.9977 | 0.2399 | 0.4898 | 0.3536 | 0.9972 | max_depth=None, min_samples_leaf=1, n_estimators=300 |
| Linear Regression | 0.9122 | 9.153 | 3.025 | 2.182 | 0.9128 | fit_intercept=True |
| ElasticNet | 0.9121 | 9.161 | 3.027 | 2.183 | 0.9128 | alpha=0.001, l1_ratio=0.9 |

★ = selected by CV. Smart Adaptive Module recommended **Gradient Boosting Regressor** (hybrid); it ranked 1 of 4 on the test set. Rules fired: strong_numeric_correlation.
90% prediction interval (level-conditional split conformal): validated coverage on unseen hold-out cases 89.0% overall, 85.7% when the forecast is High/Critical (a single fixed-width band would give 85.7%).

### Ames House Prices (resource valuation) (`ames_housing`)

Source: OpenML #42165. Samples: 1,168 train / 292 test. Target `SalePrice`.

| Model | Test R² | MSE | RMSE | MAE | CV R² | Best hyperparameters |
|---|---|---|---|---|---|---|
| Gradient Boosting Regressor ★ | 0.9053 | 7.265e+08 | 2.695e+04 | 1.672e+04 | 0.8789 | learning_rate=0.05, max_depth=3, n_estimators=300 |
| Random Forest Regressor | 0.8873 | 8.644e+08 | 2.94e+04 | 1.755e+04 | 0.8487 | max_depth=None, min_samples_leaf=1, n_estimators=300 |
| Linear Regression | 0.8693 | 1.002e+09 | 3.166e+04 | 2.081e+04 | -1.06 | fit_intercept=True |
| ElasticNet | 0.8288 | 1.313e+09 | 3.624e+04 | 2.013e+04 | 0.7788 | alpha=1.0, l1_ratio=0.5 |

★ = selected by CV. Smart Adaptive Module recommended **Gradient Boosting Regressor** (hybrid); it ranked 1 of 4 on the test set. Rules fired: categorical_majority, missing_values.
90% prediction interval (level-conditional split conformal): validated coverage on unseen hold-out cases 92.5% overall, 95.5% when the forecast is High/Critical (a single fixed-width band would give 63.6%).

## 2. Meta-learning: leave-one-family-out evaluation of model selection

Meta-dataset: 61 real datasets in 41 independent families. Near-duplicate series (11 ILINet series, 8 volatility series, 4 national grid loads) are held out together, otherwise their twins leak into the meta-model's training data. Best-algorithm counts: Random Forest Regressor 9, Gradient Boosting Regressor 29, Linear Regression 15, ElasticNet 7, LSTM 1.

| Strategy | Top-1 accuracy | Mean R² regret | Median R² regret | Plain LODO top-1 (leaky) |
|---|---|---|---|---|
| Smart Adaptive Module (as deployed: meta-model ranks, rules break ties) | 45.9% | 0.0173 | 0.0035 | 55.7% |
| Meta-model only | 45.9% | 0.0173 | 0.0035 | 55.7% |
| Meta-model + paper rules, 70/30 blend | 36.1% | 0.0356 | 0.0180 | 50.8% |
| Paper rules only (Sec. V-C) | 4.9% | 0.1035 | 0.0435 | 4.9% |
| Always Random Forest | 14.8% | 0.0348 | 0.0205 | 14.8% |
| Always Gradient Boosting | 47.5% | 0.0165 | 0.0015 | 47.5% |
| Always ElasticNet | 11.5% | 0.1168 | 0.0258 | 11.5% |

Regret = R² of the best algorithm on the held-out dataset minus R² of the chosen one (a failed model counts as R² −1 at worst).

**Interpretation.** The paper's rules alone pick the best algorithm 5% of the time; the best model is in their top two 25% of the time. Blending the rules into the meta-model lowers accuracy, so the deployed module uses them only to explain and break ties. The learned module reaches 46% top-1 (67% top-2), about the same as always choosing Gradient Boosting (48%, regret 0.0165 vs 0.0173): with this many independent dataset families, meta-learning matches but does not beat the strongest single default. Every pipeline run trains all eligible models and selects by cross-validation, so a wrong recommendation never changes the deployed model.

## 3. Meta-knowledge base (hold-out R² of every algorithm)

| Dataset | Domain | Rows | Random Forest Regressor | Gradient Boosting Regressor | Linear Regression | ElasticNet | LSTM |
|---|---|---|---|---|---|---|---|
| Moneyball | Benchmark (OpenML-CTR23) | 1,232 | 0.922 | 0.930 | **0.942** | 0.940 | n/a |
| QSAR_fish_toxicity | Benchmark (OpenML-CTR23) | 908 | **0.583** | 0.567 | 0.564 | 0.564 | n/a |
| abalone | Benchmark (OpenML-CTR23) | 4,177 | 0.542 | 0.524 | **0.548** | 0.540 | n/a |
| airfoil_self_noise | Benchmark (OpenML-CTR23) | 1,503 | 0.933 | **0.934** | 0.558 | 0.557 | n/a |
| auction_verification | Benchmark (OpenML-CTR23) | 2,043 | 0.992 | **0.997** | 0.633 | 0.633 | n/a |
| brazilian_houses | Benchmark (OpenML-CTR23) | 5,000 | 0.766 | **0.773** | 0.700 | 0.630 | n/a |
| california_housing | Benchmark (OpenML-CTR23) | 5,000 | 0.766 | **0.788** | 0.653 | 0.652 | n/a |
| cars | Benchmark (OpenML-CTR23) | 804 | 0.956 | **0.962** | 0.924 | 0.924 | n/a |
| concrete_compressive_strength | Benchmark (OpenML-CTR23) | 1,030 | 0.873 | **0.922** | 0.628 | 0.627 | n/a |
| cps88wages | Benchmark (OpenML-CTR23) | 5,000 | 0.097 | **0.361** | 0.324 | 0.324 | n/a |
| cpu_activity | Benchmark (OpenML-CTR23) | 5,000 | 0.977 | **0.981** | 0.709 | 0.712 | n/a |
| diamonds | Benchmark (OpenML-CTR23) | 5,000 | 0.961 | **0.969** | 0.914 | 0.911 | n/a |
| fifa | Benchmark (OpenML-CTR23) | 5,000 | **0.754** | 0.719 | 0.367 | 0.369 | n/a |
| forest_fires | Benchmark (OpenML-CTR23) | 517 | -0.017 | -0.045 | **0.016** | 0.000 | n/a |
| fps_benchmark | Benchmark (OpenML-CTR23) | 5,000 | 0.977 | **0.990** | 0.954 | 0.946 | n/a |
| geographical_origin_of_music | Benchmark (OpenML-CTR23) | 1,059 | **0.308** | 0.303 | 0.230 | 0.222 | n/a |
| grid_stability | Benchmark (OpenML-CTR23) | 5,000 | 0.865 | **0.925** | 0.650 | 0.483 | n/a |
| health_insurance | Benchmark (OpenML-CTR23) | 5,000 | 0.374 | **0.400** | 0.364 | 0.364 | n/a |
| kin8nm | Benchmark (OpenML-CTR23) | 5,000 | 0.693 | **0.721** | 0.465 | 0.458 | n/a |
| kings_county | Benchmark (OpenML-CTR23) | 5,000 | 0.839 | **0.864** | 0.695 | 0.695 | n/a |
| miami_housing | Benchmark (OpenML-CTR23) | 5,000 | 0.909 | **0.925** | 0.691 | 0.690 | n/a |
| naval_propulsion_plant | Benchmark (OpenML-CTR23) | 5,000 | **0.990** | 0.987 | 0.845 | -0.001 | n/a |
| physiochemical_protein | Benchmark (OpenML-CTR23) | 5,000 | **0.537** | 0.495 | 0.283 | 0.283 | n/a |
| pumadyn32nh | Benchmark (OpenML-CTR23) | 5,000 | **0.655** | 0.632 | 0.174 | 0.150 | n/a |
| red_wine | Benchmark (OpenML-CTR23) | 1,599 | **0.517** | 0.450 | 0.403 | 0.400 | n/a |
| sarcos | Benchmark (OpenML-CTR23) | 5,000 | 0.934 | **0.958** | 0.929 | 0.928 | n/a |
| socmob | Benchmark (OpenML-CTR23) | 1,156 | 0.883 | **0.898** | 0.774 | 0.775 | n/a |
| solar_flare | Benchmark (OpenML-CTR23) | 1,066 | -0.119 | 0.022 | 0.137 | **0.140** | n/a |
| space_ga | Benchmark (OpenML-CTR23) | 3,107 | 0.632 | **0.711** | 0.537 | 0.450 | n/a |
| student_performance_por | Benchmark (OpenML-CTR23) | 649 | 0.162 | 0.157 | 0.160 | **0.200** | n/a |
| superconductivity | Benchmark (OpenML-CTR23) | 5,000 | 0.887 | **0.887** | 0.746 | 0.735 | n/a |
| video_transcoding | Benchmark (OpenML-CTR23) | 5,000 | 0.935 | **0.947** | 0.523 | 0.522 | n/a |
| wave_energy | Benchmark (OpenML-CTR23) | 5,000 | 0.618 | **0.704** | 0.484 | 0.483 | n/a |
| white_wine | Benchmark (OpenML-CTR23) | 4,898 | **0.552** | 0.479 | 0.265 | 0.260 | n/a |
| AT Daily Electricity Load + Weather (Vienna) | Energy | 2,894 | 0.921 | 0.928 | **0.929** | 0.924 | 0.916 |
| Appliances Energy Use, Low-Energy House (UCI) | Energy | 3,122 | 0.402 | 0.437 | 0.431 | **0.446** | 0.250 |
| Building Energy Efficiency — Heating Load (UCI) | Energy | 768 | 0.998 | **0.998** | 0.912 | 0.912 | n/a |
| FR Daily Electricity Load + Weather (Paris) | Energy | 2,886 | **0.965** | 0.964 | 0.963 | 0.964 | 0.949 |
| Germany Daily Electricity Load + Weather (smart grid) | Energy | 2,893 | 0.924 | **0.925** | 0.919 | 0.919 | 0.917 |
| NL Daily Electricity Load + Weather (Amsterdam) | Energy | 2,893 | 0.865 | 0.883 | **0.908** | 0.903 | 0.794 |
| Dow Jones Realised Volatility | Finance | 4,966 | 0.054 | 0.044 | 0.051 | **0.076** | 0.068 |
| FTSE 100 Realised Volatility | Finance | 4,966 | -0.173 | **-0.024** | -0.080 | -0.050 | -0.094 |
| HDFC Bank Realised Volatility | Finance | 4,636 | 0.035 | 0.080 | **0.082** | 0.078 | 0.067 |
| JPMorgan Chase Realised Volatility | Finance | 4,966 | -0.137 | -0.115 | -0.070 | **-0.054** | -0.099 |
| NASDAQ Composite Realised Volatility | Finance | 4,966 | 0.179 | 0.188 | 0.202 | **0.212** | 0.182 |
| NIFTY 50 Realised Volatility (financial risk) | Finance | 4,325 | -0.067 | -0.011 | 0.025 | **0.034** | 0.016 |
| Nikkei 225 Realised Volatility | Finance | 4,966 | 0.077 | 0.149 | 0.184 | 0.170 | **0.186** |
| S&P 500 Realised Volatility (financial risk) | Finance | 5,458 | 0.223 | **0.259** | 0.216 | 0.254 | 0.223 |
| CDC ILINet — HHS Region 1 | Healthcare | 1,208 | 0.883 | 0.889 | **0.938** | 0.927 | 0.879 |
| CDC ILINet — HHS Region 10 | Healthcare | 1,208 | 0.898 | 0.879 | **0.917** | 0.911 | 0.838 |
| CDC ILINet — HHS Region 2 | Healthcare | 1,208 | 0.899 | 0.914 | **0.938** | 0.928 | 0.909 |
| CDC ILINet — HHS Region 3 | Healthcare | 1,208 | 0.923 | 0.927 | **0.940** | 0.934 | 0.924 |
| CDC ILINet — HHS Region 4 | Healthcare | 1,208 | 0.912 | 0.927 | **0.936** | 0.923 | 0.835 |
| CDC ILINet — HHS Region 5 | Healthcare | 1,208 | 0.910 | 0.929 | **0.939** | 0.935 | 0.888 |
| CDC ILINet — HHS Region 6 | Healthcare | 1,208 | 0.900 | 0.910 | **0.921** | 0.916 | 0.904 |
| CDC ILINet — HHS Region 7 | Healthcare | 1,208 | 0.913 | **0.916** | 0.914 | 0.911 | 0.897 |
| CDC ILINet — HHS Region 8 | Healthcare | 1,208 | 0.922 | 0.912 | **0.936** | 0.930 | 0.910 |
| CDC ILINet — HHS Region 9 | Healthcare | 1,208 | 0.887 | 0.870 | **0.939** | 0.931 | 0.844 |
| Diabetes Disease Progression (Efron et al., 2004) | Healthcare | 442 | 0.443 | **0.482** | 0.453 | 0.460 | n/a |
| US Influenza-Like Illness (CDC ILINet, national) | Healthcare | 1,208 | 0.954 | **0.966** | 0.955 | 0.954 | 0.930 |
| Ames House Prices (resource valuation) | Real estate / resource allocation | 1,460 | 0.887 | **0.905** | 0.869 | 0.829 | n/a |
