"""Walk-forward (season-by-season) evaluation of match-outcome models.

Target: did the toss winner win the match?  Train on every season before s, test on season s.
"""
import numpy as np
import pandas as pd
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, brier_score_loss, log_loss, roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from . import config

# Chosen a priori from cricket knowledge: team strength, home ground, toss decision.
CORE_FEATURES = ["chose_field", "elo_diff", "home_diff"]
ALL_FEATURES = ["chose_field", "elo_diff", "form_diff", "h2h_a", "home_diff", "venue_edge_for_choice", "xi_margin"]
FINAL_MODEL = "Logistic (3 features)"


def model_specs() -> dict:
    """name -> (feature list, unfitted estimator factory). Ordered from simplest to most complex."""
    return {
        "Base rate": (["chose_field"], lambda: DummyClassifier(strategy="prior")),
        "Toss decision only": (["chose_field"], lambda: LogisticRegression()),
        "Elo only": (["elo_diff"], lambda: make_pipeline(StandardScaler(), LogisticRegression())),
        "Playing-XI strength only": (["xi_margin"], lambda: make_pipeline(StandardScaler(), LogisticRegression())),
        "Logistic (3 features)": (CORE_FEATURES, lambda: make_pipeline(
            StandardScaler(), LogisticRegression(C=0.5, max_iter=1000))),
        "Logistic (7 features)": (ALL_FEATURES, lambda: make_pipeline(
            StandardScaler(), LogisticRegression(C=0.5, max_iter=1000))),
        "Gradient boosting": (ALL_FEATURES, lambda: HistGradientBoostingClassifier(
            max_depth=2, learning_rate=0.03, max_iter=150, min_samples_leaf=30,
            l2_regularization=1.0, random_state=config.SEED)),
    }


def walk_forward(feat: pd.DataFrame, specs: dict | None = None,
                 first_test_season: int = config.FIRST_TEST_SEASON) -> pd.DataFrame:
    """Return one row per test match with every model's predicted P(toss winner wins)."""
    specs = specs or model_specs()
    a = feat[feat["is_analysis"]]
    out = []
    for season in sorted(a["season"].unique()):
        if season < first_test_season:
            continue
        train, test = a[a["season"] < season], a[a["season"] == season]
        pred = test[["id", "season", "era", "toss_winner", "opponent", "venue", "chose_field",
                     "toss_winner_won"]].copy()
        for name, (cols, make) in specs.items():
            model = make().fit(train[cols], train["toss_winner_won"])
            pred[name] = model.predict_proba(test[cols])[:, 1]
        out.append(pred)
    return pd.concat(out, ignore_index=True)


def score(preds: pd.DataFrame, models: list[str]) -> pd.DataFrame:
    y = preds["toss_winner_won"]
    rows = {}
    for m in models:
        p = preds[m]
        rows[m] = {"log_loss": log_loss(y, p, labels=[0, 1]), "brier": brier_score_loss(y, p),
                   "auc": roc_auc_score(y, p), "accuracy": accuracy_score(y, p >= 0.5)}
    return pd.DataFrame(rows).T


def per_season_log_loss(preds: pd.DataFrame, models: list[str]) -> pd.DataFrame:
    return pd.DataFrame({
        m: preds.groupby("season").apply(
            lambda g: log_loss(g["toss_winner_won"], g[m], labels=[0, 1]), include_groups=False)
        for m in models})


def paired_bootstrap(preds: pd.DataFrame, model: str, reference: str,
                     n_boot: int = 10_000, seed: int = config.SEED) -> dict:
    """95% CI for mean log-loss(model) - log-loss(reference) over the same test matches.

    Negative = model is better. If the CI contains 0, the improvement is not distinguishable from noise.
    """
    y = preds["toss_winner_won"].to_numpy()

    def per_match(p):
        p = np.clip(p, 1e-12, 1 - 1e-12)
        return -(y * np.log(p) + (1 - y) * np.log(1 - p))

    d = per_match(preds[model].to_numpy()) - per_match(preds[reference].to_numpy())
    rng = np.random.default_rng(seed)
    boots = d[rng.integers(0, len(d), size=(n_boot, len(d)))].mean(axis=1)
    lo, hi = np.percentile(boots, [2.5, 97.5])
    return {"model": model, "reference": reference, "mean_diff": d.mean(), "ci": (lo, hi),
            "p_better": float((boots < 0).mean())}


def score_by_period(preds: pd.DataFrame, models: list[str], split: int = 2017) -> pd.DataFrame:
    """Log loss / AUC / accuracy for test seasons up to `split` vs after it."""
    parts = {f"{preds['season'].min()}-{split}": preds[preds["season"] <= split],
             f"{split + 1}-{preds['season'].max()}": preds[preds["season"] > split]}
    return pd.concat({k: score(v, models)[["log_loss", "auc", "accuracy"]] for k, v in parts.items()}, axis=1)


def holdout(feat_all: pd.DataFrame, season: int = config.HOLDOUT_SEASON, specs: dict | None = None) -> pd.DataFrame:
    """Train every model on all seasons before `season` and score it once on `season`."""
    return walk_forward(feat_all[feat_all["season"] <= season], specs, first_test_season=season)


def fit_final(feat: pd.DataFrame, name: str = FINAL_MODEL):
    """Fit one model on every analysis match (used by the recommender)."""
    cols, make = model_specs()[name]
    a = feat[feat["is_analysis"]]
    return make().fit(a[cols], a["toss_winner_won"]), cols
