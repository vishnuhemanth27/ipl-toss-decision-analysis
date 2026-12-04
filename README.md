# Does the Toss Decision Matter? Statistical and Predictive Analysis of IPL Match Outcomes (2008–2025)

After winning the toss, an IPL captain chooses to **bat** or **field** first. This project uses 18 seasons of ball-by-ball data
(1,146 decided matches) to ask:
- whether that choice changes the chance of winning;
- whether the answer changed after the 2023 **Impact Player** rule;
- whether pre-match information can predict the winners of *future* seasons.

The 2026 season is held out and used once as a final check.

**Workflow:** data sourcing and validation → exploratory analysis → hypothesis testing → leakage-free feature engineering
(including player ratings from ball-by-ball data) → season-by-season modelling against baselines → one-time holdout test.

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

> **Summary.** Choosing to field first has been associated with roughly an 8-point higher win probability over 18 seasons,
> robust to era, team strength and home advantage. Whether that still holds in the high-scoring Impact Player era is
> statistically unresolved. Match winners are close to unpredictable before the first ball: auctions reshuffle squads and T20
> outcomes are noisy. The data is observational (pitch, dew and weather are unobserved), so these are adjusted associations, not causal effects.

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

### 4. Bat-or-field tool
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

### 5. Audit of the original coursework model
The first version of this project predicted the **toss decision** rather than the **result**, using a random split. On later seasons it scored **55.5% vs 81.5% for always predicting "field"**. The original code is kept in [`legacy/`](legacy/).

## How to run

```bash
python -m venv .venv && .venv\Scripts\activate      # Windows (macOS/Linux: source .venv/bin/activate)
pip install -r requirements.txt

python run_all.py --download      # fetch Cricsheet, rebuild data/raw/*.csv, all figures and reports/results.json
python run_all.py --notebooks     # also re-execute the three notebooks
python tests/test_pipeline.py     # 10 correctness tests (or: pytest)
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
│   └── 03_feature_engineering_and_modelling.ipynb
├── src/ipl_toss/
│   ├── cricsheet.py     # download + parse ball-by-ball JSON, cross-check vs Kaggle
│   ├── config.py        # paths, eras, renames, season-aware home grounds
│   ├── data.py          # quality report, cleaning, validation
│   ├── eda.py           # summary tables with Wilson/t CIs, persistence analysis
│   ├── features.py      # leakage-free Elo/form/h2h/home/venue + playing-XI player ratings
│   ├── stats_tests.py   # binomial, chi2, permutation, CMH, IRLS logistic + LR tests, Fisher + BH
│   ├── modeling.py      # baselines, models, walk-forward CV, bootstrap, holdout
│   ├── plots.py         # 15 figures
│   ├── audit.py         # re-evaluation of the original model
│   └── recommend.py     # bat/field CLI
├── tests/test_pipeline.py
├── reports/figures/ · reports/results.json   # every number in this README
├── references/          # citation list (papers not redistributed)
├── legacy/              # original coursework code and outputs
├── run_all.py · recommend.py · requirements.txt
```

## Limitations and next steps
- **Observational data:** captains see the pitch, dew and weather; the data doesn't. Effects are adjusted associations, not causal estimates.
- **Small era samples:** 2023–25 has 214 matches and only 52 decisions to bat, so the post-2023 effect is imprecise.
- **Simple player ratings:** no batting position, match phase or venue adjustment.
- **Next step:** a **ball-by-ball live win-probability model** (logistic → gradient boosting → GRU) on Cricsheet deliveries, where in-match state is strongly predictive.

## Tech
Python · pandas · NumPy · SciPy · scikit-learn · matplotlib · Jupyter
