"""Correctness checks. Run with `pytest` or `python tests/test_pipeline.py`."""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from sklearn.linear_model import LogisticRegression  # noqa: E402

from ipl_toss import config, data, features, modeling, stats_tests  # noqa: E402

DF = data.load_clean()


def test_cleaning_merges_aliases_and_sorts():
    teams = set(DF["team1"]) | set(DF["team2"])
    assert not set(config.TEAM_ALIASES) & teams
    assert not set(config.VENUE_ALIASES) & set(DF["venue"])
    assert DF["date"].is_monotonic_increasing
    assert DF["city"].notna().all()
    assert DF["season"].max() == config.LAST_ANALYSIS_SEASON  # holdout season kept out by default


def test_cricsheet_agrees_with_original_kaggle_file():
    from ipl_toss import cricsheet
    r = cricsheet.cross_check(data.load_kaggle(), data.load_raw())
    assert r["paired"] == r["kaggle_rows"]
    assert min(r["toss_winner_agreement"], r["toss_decision_agreement"], r["winner_agreement"]) == 1.0


def test_home_advantage_rules():
    assert config.is_home("Mumbai Indians", "Mumbai", 2019)
    assert not config.is_home("Mumbai Indians", "Mumbai", 2022)          # neutral (Maharashtra-only) season
    assert config.is_home("Rajasthan Royals", "Ahmedabad", 2014)
    assert not config.is_home("Rajasthan Royals", "Ahmedabad", 2023)     # Gujarat Titans' ground by then


def test_player_ratings_use_only_past_matches():
    feat_a, _ = features.build_features(DF)
    players = features.load_players()
    k = 500
    match_id = DF.loc[k, "id"]
    changed = players.copy()
    changed.loc[changed["id"] == match_id, "runs_scored"] += 50
    feat_b, _ = features.build_features(DF, changed)
    assert np.allclose(feat_a.loc[:k, "xi_margin"], feat_b.loc[:k, "xi_margin"])
    assert not np.allclose(feat_a.loc[k + 1:, "xi_margin"], feat_b.loc[k + 1:, "xi_margin"])


def test_toss_perspective_columns_are_consistent():
    assert (DF["opponent"] != DF["toss_winner"]).all()
    assert (DF["bat_first"] != DF["bat_second"]).all()
    field = DF["chose_field"] == 1
    assert (DF.loc[field, "bat_second"] == DF.loc[field, "toss_winner"]).all()


def test_features_do_not_use_the_current_or_future_results():
    """Flipping the result of match k must not change features of matches 0..k."""
    feat_a, _ = features.build_features(DF)
    k = 300
    changed = DF.copy()
    row = changed.loc[k]
    changed.loc[k, "winner"] = row["opponent"] if row["winner"] == row["toss_winner"] else row["toss_winner"]
    feat_b, _ = features.build_features(changed)
    cols = ["elo_diff", "form_diff", "h2h_a", "venue_chase_rate"]
    assert np.allclose(feat_a.loc[:k, cols], feat_b.loc[:k, cols])
    assert not np.allclose(feat_a.loc[k + 1:, cols], feat_b.loc[k + 1:, cols])


def test_elo_is_zero_sum_within_a_season():
    state = features.LeagueState()
    first = DF[DF["season"] == DF["season"].min()]
    for r in first.itertuples(index=False):
        state.start_season(r.season)
        state.update(r.toss_winner, r.opponent, r.venue, r.winner, r.bat_second)
    total = sum(state.rating.values())
    assert abs(total - config.ELO_START * len(state.rating)) < 1e-6


def test_irls_matches_sklearn_unpenalised():
    rng = np.random.default_rng(0)
    X = rng.normal(size=(400, 3))
    y = (rng.random(400) < 1 / (1 + np.exp(-(0.3 + X @ [1.0, -0.5, 0.2])))).astype(int)
    beta, se, _ = stats_tests.irls_logit(np.column_stack([np.ones(400), X]), y)
    sk = LogisticRegression(C=1e10, max_iter=10_000).fit(X, y)
    assert np.allclose(beta, np.r_[sk.intercept_, sk.coef_.ravel()], atol=1e-4)
    assert (se > 0).all()


def test_benjamini_hochberg_known_values():
    p = [0.01, 0.04, 0.03, 0.20]
    assert np.allclose(stats_tests.benjamini_hochberg(p), [0.04, 0.0533333, 0.0533333, 0.20], atol=1e-6)


def test_walk_forward_never_trains_on_test_season():
    feat, _ = features.build_features(DF)
    seen = []
    spec = {"probe": (["chose_field"], lambda: _Probe(seen))}
    preds = modeling.walk_forward(feat, spec)
    assert preds["season"].min() == config.FIRST_TEST_SEASON
    for train_max, test_season in seen:
        assert train_max < test_season


class _Probe:
    """Fake estimator that records the seasons it was trained and tested on."""

    def __init__(self, log):
        self.log = log

    def fit(self, X, y):
        self.train_max = int(DF.loc[X.index, "season"].max())  # feature table keeps DF's row index
        return self

    def predict_proba(self, X):
        self.log.append((self.train_max, int(DF.loc[X.index, "season"].min())))
        return np.full((len(X), 2), 0.5)


if __name__ == "__main__":
    tests = [v for k, v in dict(globals()).items() if k.startswith("test_")]
    for t in tests:
        t()
        print(f"PASS {t.__name__}")
    print(f"{len(tests)} tests passed")
