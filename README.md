# Does the Toss Decision Matter? Statistical and Predictive Analysis of IPL Match Outcomes (2008–2025)

After winning the toss, an IPL captain chooses to **bat** or **field** first. This project uses 18 seasons of ball-by-ball data
(1,146 decided matches) to ask:
- whether that choice changes the chance of winning;
- whether the answer changed after the 2023 **Impact Player** rule;
- whether pre-match information can predict the winners of *future* seasons;
- once the match is under way, **how win probability moves ball by ball, and which factors drive it** (a live model explained with SHAP).

The 2026 season is held out and used once as a final check.

**Workflow:** data sourcing and validation → exploratory analysis → hypothesis testing → leakage-free feature engineering
(including player ratings from ball-by-ball data) → season-by-season modelling against baselines → one-time holdout test → ball-by-ball live win-probability model with SHAP explanations.

![Win rate by decision and era](reports/figures/03_win_rate_by_decision_and_era.png)

## Key findings

| Question | Answer | Evidence |
|---|---|---|
| Does winning the toss help? | **No detectable edge** | Toss winner won 51.6% (95% CI 48.7–54.5%), binomial p = 0.30 |
| After winning the toss, is fielding better than batting? | **Yes, over 2008–2025** | 54.4% vs 46.2%: **+8.2 pts (CI +2.1 to +14.3)**, χ² p = 0.008, permutation p = 0.009 |
| …or is it just the trend toward fielding over time? | **Not the trend** | Within-season Cochran–Mantel–Haenszel OR = 1.35, p = 0.022 |
| …or stronger teams, home ground, form? | **Holds after controls** | Logistic regression with Elo, home, form, head-to-head, venue and season: **OR 1.40 (1.07–1.83)**, LR test p = 0.014 |
| Did the Impact Player rule (2023) change it? | **Unclear** | Controlled OR 1.56 before 2023 vs 0.84 in 2023–25 (interaction p = 0.085, not significant). In 2026, fielding won 58% vs 17% for batting, but only 12 toss winners chose to bat |
| Did the game change? | **Yes: scoring jumped** | Mean first-innings total 160 (2008–17) → 168 (2018–22) → **191 (2025)**. 200+ totals in 46% of 2025 innings |
| Do some venues favour batting first? | **No evidence** | 13 venue tests; none significant after Benjamini–Hochberg correction |
| Can we predict future winners before the match? | **No, not reliably** | Across 973 walk-forward test matches, no model reliably beats the base rate. The best model's 2011–17 edge (AUC 0.58) fell to AUC 0.51 on 2018–25. Ball-by-ball player ratings of the playing XIs didn't help |
| Why is prediction so hard? | **Team strength doesn't persist** | Correlation between a team's win rate in consecutive seasons: r = +0.14 (2009–17), −0.10 (2018–25), neither significant |
| Can the winner be predicted *during* the match? | **Yes, especially in the chase** | Live logistic model, 2026 holdout: chase AUC **0.95** (log loss 0.315 vs 0.684 base rate); first innings AUC 0.70 |
| What drives live win probability? | **Required rate and runs needed vs par; wickets; balls left** | SHAP: in the chase, the required-rate features together take about 40% of the attribution. In the first innings, runs vs par (32%) and wickets in hand (25%) lead. Pre-match team strength and the toss add no reliable out-of-sample value |

> **Summary.** Choosing to field first has been associated with roughly an 8-point higher win probability over 18 seasons,
> robust to era, team strength and home advantage. Whether that still holds in the high-scoring Impact Player era is
> statistically unresolved. Match winners are close to unpredictable before the first ball: auctions reshuffle squads and T20
> outcomes are noisy. Once play starts, the match state is highly predictive. The required rate and wickets in hand dominate, and
> pre-match strength adds little. The data is observational (pitch, dew and weather are unobserved), so these are adjusted associations,
> not causal effects.

## Data
- **[Cricsheet](https://cricsheet.org)** IPL ball-by-ball JSON, 2008–2026 (1,243 matches). It is downloaded by `src/ipl_toss/cricsheet.py` and read without extracting.
  - `data/raw/ipl_matches_cricsheet.csv`: one row per match (toss, result, margins, venue, innings totals, stage).
  - `data/raw/ipl_player_match_stats.csv`: one row per player per match (balls faced, runs, balls bowled, runs conceded, wickets).
- **Cross-validation:** all 636 matches from 2008–2017 agree **100%** with the original Kaggle file (`data/raw/kaggle_matches_2008_2017.csv`) on toss winner, decision and match winner.
- **Cleaning:**
  - franchise renames merged (Delhi Daredevils → Capitals, Kings XI → Punjab Kings, RCB Bangalore → Bengaluru);
  - ground renames merged (Feroz Shah Kotla → Arun Jaitley Stadium, and others);
  - home grounds are season-aware, and seasons played at neutral venues (2009, 2020–22) get no home advantage;
  - ties and washouts are excluded from tests and models;
  - every toss decision is checked against who actually batted first.

Cricsheet data is licensed under the [Open Data Commons Attribution License (ODC-By 1.0)](https://opendatacommons.org/licenses/by/1-0/).

## Approach

### 1. Data understanding and EDA — [notebook 01](notebooks/01_data_understanding_and_eda.ipynb)
Data quality, cleaning decisions, season and era trends, scoring inflation, decision vs result by era, team habits and strength,
season-to-season persistence, and venue chase rates with Wilson confidence intervals. Each pattern becomes a hypothesis for notebook 02.

| | |
|---|---|
| ![Season trends](reports/figures/01_season_trends.png) | ![Scoring](reports/figures/02_first_innings_scores.png) |

### 2. Hypothesis testing — [notebook 02](notebooks/02_hypothesis_testing.ipynb)
- **Tests:**
  - exact binomial;
  - Pearson χ² and a permutation test;
  - Cochran–Mantel–Haenszel (stratified by season);
  - logistic regression with a likelihood-ratio test, fitted by my own IRLS implementation (unit-tested against scikit-learn);
  - a decision × era interaction test;
  - Fisher exact tests with Benjamini–Hochberg FDR correction.
- **Conventions:** α = 0.05, fixed in advance; every p-value is reported with an effect size and a 95% CI.

| | |
|---|---|
| ![Odds ratios](reports/figures/11_odds_ratios.png) | ![Effect by era](reports/figures/12_decision_effect_by_era.png) |

### 3. Feature engineering and modelling — [notebook 03](notebooks/03_feature_engineering_and_modelling.ipynb)
- **Pre-match features, computed only from earlier matches:**
  - Elo team strength;
  - recent form;
  - head-to-head record;
  - season-aware home advantage;
  - venue chase rate (shrunk toward the league average);
  - **playing-XI strength**: each player's past batting and bowling run rates from ball-by-ball data, shrunk toward the league average and decayed by season. XIs are exchanged at the toss, so this is valid pre-decision information.
- **Leakage checks:** unit tests change a single result or player line and confirm that no earlier feature changes.
- **Walk-forward evaluation:** train on seasons before *s*, test on *s*, for 2011–2025 (973 matches).
  - **Metrics:** log loss (primary), Brier score, AUC, accuracy, calibration.
  - **Checks on gains:** paired bootstrap CIs and McNemar's test.
- **Holdout:** 2026 was evaluated once, after every modelling decision was fixed.

| Model | AUC 2011–17 | AUC 2018–25 | Log loss 2011–25 | AUC 2026 holdout |
|---|---|---|---|---|
| Base rate | 0.48 | 0.46 | 0.694 | 0.50 |
| Toss decision only | 0.53 | 0.51 | 0.692 | 0.62 |
| Elo only | 0.54 | 0.50 | 0.693 | 0.53 |
| Playing-XI strength only | 0.53 | 0.48 | 0.694 | 0.48 |
| **Logistic: decision + Elo + home** | **0.58** | 0.51 | **0.692** | 0.62 |
| Logistic: all 7 features | 0.55 | 0.51 | 0.699 | 0.64 |
| Gradient boosting: all features | 0.50 | 0.50 | 0.706 | 0.52 |

![Model comparison](reports/figures/13_model_comparison.png)

- **No model beat the base rate reliably.** On 2011–2025 every model's bootstrap CI for log-loss improvement includes zero, except gradient boosting, which is reliably *worse*.
- **Simple models beat the complex one:** the 3-feature logistic regression is right on significantly more matches than gradient boosting (McNemar p = 0.001).
- **The 2026 holdout favoured models that use the toss decision,** but with 72 matches only the decision-only model's gain has a CI that excludes zero.

### 4. Live win probability and what drives it — [notebook 04](notebooks/04_live_win_probability.ipynb)
- **Data:**
  - the match state after every delivery: about 286,000 states from 1,185 complete 20-over matches;
  - one model per innings, predicting P(batting side wins) in the first innings and P(chasing side wins) in the chase;
  - **split by season:** tune on ≤2021 with validation on 2022–23; test on 2024–25 (refit on ≤2023); **2026 holdout** (refit on ≤2025, scored once);
  - every CI resamples **whole matches**, because states within a match are correlated.
- **Features relative to par:** scoring rose from a par of about 160 to about 190. Runs, run rates and targets are divided by a
  leakage-free par score: the league par from the previous 60 matches, adjusted for each venue. Without this, a tree model trained
  on older seasons can't extrapolate to modern totals.
- **Models:**
  - base rate;
  - logistic regression;
  - XGBoost with monotone constraints, on raw runs, on par-scaled match state, and with pre-match context (Elo, playing-XI strength, home, venue, toss).

| Model (log loss / AUC) | Chase, test 2024–25 | Chase, **holdout 2026** | 1st innings, test 2024–25 | 1st innings, **holdout 2026** |
|---|---|---|---|---|
| Base rate | 0.696 / — | 0.684 / — | 0.695 / — | 0.676 / — |
| XGBoost, raw runs (no par scaling) | 0.458 / 0.877 | 0.363 / 0.947 | **0.601** / 0.745 | 0.693 / 0.689 |
| **Logistic, par-scaled match state (final)** | **0.405 / 0.903** | **0.315 / 0.953** | 0.606 / 0.741 | **0.634 / 0.701** |
| XGBoost, par-scaled match state | 0.417 / 0.895 | 0.350 / 0.925 | 0.612 / 0.733 | 0.650 / 0.692 |
| XGBoost, match state + pre-match context | 0.419 / 0.894 | 0.364 / 0.914 | 0.607 / 0.724 | 0.673 / 0.664 |

- **Chase:** the simple par-scaled logistic model was best on both periods. On 2026 it beat both par-scaled XGBoost models with
  CIs that exclude zero.
- **First innings:** raw-run XGBoost tied for best on 2024–25 but fell **below the base rate on 2026**, which is the extrapolation failure.
- **Disclosure:** par scaling was introduced after the raw-run model underperformed on 2024–25. The 2026 holdout is the clean test.

**What drives the prediction (SHAP, with an out-of-sample check):**
1. **Chase:** required rate vs par (21%) and runs needed vs par (20%), then balls left, target size and wickets in hand. Losing
   wickets costs up to −2 log-odds, while keeping them helps only modestly. "Needing 60 off 36" is 83% with 8 wickets in hand,
   47% with 5 and 14% with 2.
2. **First innings:** runs vs par (32%) and wickets in hand (25%). Wickets and balls left lead in the powerplay; from the middle
   overs onward, runs vs par takes over (about 40%).
3. **SHAP shows what a model uses, not what helps.** In the first innings, pre-match context gets 55% of the SHAP attribution but
   29% of the permutation importance on test data. The context model was no better than logistic regression without context on
   2024–25, and the worst par-scaled model on 2026. In the chase, context gets 19% of SHAP and 4% of the permutation importance.
   **The toss** is close to irrelevant once play starts (2–3% of SHAP, about 0 permutation importance).

| | |
|---|---|
| ![Model comparison](reports/figures/16_wp_model_comparison.png) | ![SHAP importance](reports/figures/18_wp_shap_importance.png) |
| ![SHAP beeswarm, chase](reports/figures/19_wp_shap_beeswarm_chase.png) | ![SHAP vs permutation](reports/figures/20_wp_shap_vs_permutation_inn1.png) |
| ![Chase win-probability surface](reports/figures/22_wp_chase_surface.png) | ![IPL 2025 final](reports/figures/23_wp_2025_final.png) |

### 5. Bat-or-field tool
`recommend.py` fits the controlled model on all matches through 2026, with separate decision effects before and since 2023. It applies the current-era effect and makes a recommendation only when that effect's 95% CI excludes no effect.

```text
$ python recommend.py --team "Mumbai Indians" --opponent "Chennai Super Kings" --venue "Wankhede Stadium, Mumbai"
Mumbai Indians won the toss vs Chennai Super Kings at Wankhede Stadium, Mumbai (Mumbai), season 2027
Elo gap: -8   home advantage: +1
  P(win |   bat) = 48.7%
  P(win | field) = 56.3%
Effect of fielding first since 2023: odds ratio 1.36 (95% CI 0.98-1.89)
Recommendation: EITHER (NO SIGNIFICANT DIFFERENCE)
```

### 6. Audit of the original coursework model
The first version of this project predicted the **toss decision** rather than the **result**, using a random split. On later seasons it scored **55.5% vs 81.5% for always predicting "field"**. The original code is kept in [`legacy/`](legacy/).

## How to run

```bash
python -m venv .venv && .venv\Scripts\activate      # Windows (macOS/Linux: source .venv/bin/activate)
pip install -r requirements.txt

python run_all.py --download      # fetch Cricsheet, rebuild data/raw/*.csv, all figures, reports/results.json + winprob_results.json
python run_all.py --notebooks     # also re-execute the four notebooks
python tests/test_pipeline.py     # 15 correctness tests (or: pytest)
python recommend.py --team "Mumbai Indians" --opponent "Chennai Super Kings" --venue "Wankhede Stadium, Mumbai"
```

## Project structure

```
├── data/
│   ├── raw/
│   │   ├── ipl_matches_cricsheet.csv       # 1,243 matches, 2008-2026 (built from Cricsheet)
│   │   ├── ipl_player_match_stats.csv      # 27,909 player-match rows
│   │   └── kaggle_matches_2008_2017.csv    # original coursework data (cross-check + audit)
│   ├── external/cricsheet/                 # downloaded zip (git-ignored)
│   └── processed/                          # generated features + predictions (git-ignored)
├── notebooks/
│   ├── 01_data_understanding_and_eda.ipynb
│   ├── 02_hypothesis_testing.ipynb
│   ├── 03_feature_engineering_and_modelling.ipynb
│   └── 04_live_win_probability.ipynb
├── src/ipl_toss/
│   ├── cricsheet.py     # download + parse ball-by-ball JSON (matches, players, ball states), cross-check vs Kaggle
│   ├── config.py        # paths, eras, renames, season-aware home grounds
│   ├── data.py          # quality report, cleaning, validation
│   ├── eda.py           # summary tables with Wilson/t CIs, persistence analysis
│   ├── features.py      # leakage-free Elo/form/h2h/home/venue + playing-XI player ratings
│   ├── stats_tests.py   # binomial, chi2, permutation, CMH, IRLS logistic + LR tests, Fisher + BH
│   ├── modeling.py      # baselines, models, walk-forward CV, bootstrap, holdout
│   ├── winprob.py       # live win probability: ball states, par scores, models, SHAP + permutation importance
│   ├── plots.py         # 23 figures
│   ├── audit.py         # re-evaluation of the original model
│   └── recommend.py     # bat/field CLI
├── tests/test_pipeline.py
├── reports/figures/ · reports/results.json · reports/winprob_results.json   # every number in this README
├── references/          # citation list (papers not redistributed)
├── legacy/              # original coursework code and outputs
├── run_all.py · recommend.py · requirements.txt
```

## Limitations and next steps
- **Observational data:** captains see the pitch, dew and weather; the data doesn't. Effects are adjusted associations, not causal estimates.
- **Small era samples:** 2023–25 has 214 matches and only 52 decisions to bat, so the post-2023 effect is imprecise.
- **Simple player ratings:** no batting position, match phase or venue adjustment.
- **Live model:**
  - the two innings models disagree at the innings break (mean gap 6.5 points, driven by wickets lost in the first innings);
  - the model doesn't know who is batting or bowling;
  - rain-affected and tied matches are excluded.
- **Next steps:** reconcile the innings break, add ratings for the batters and bowlers currently involved, and model the Impact Player era separately once more seasons exist.

## Tech
Python · pandas · NumPy · SciPy · scikit-learn · XGBoost · SHAP · matplotlib · Jupyter
