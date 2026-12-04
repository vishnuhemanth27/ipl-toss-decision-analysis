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


# ----------------------------------------------------------------------------- live win probability
_WP = {}


def _wp():
    """Ball states are built once (downloads the Cricsheet zip on first use if it is missing)."""
    if not _WP:
        import pandas as pd
        from ipl_toss import winprob
        states, ctx = winprob.load_states()
        _WP.update(wp=winprob, states=states, ctx=ctx.reset_index(drop=True),
                   balls=pd.read_csv(config.DATA_PROCESSED / "ball_states.csv.gz"))
    return _WP


def test_ball_state_parser_counts_legal_balls_wickets_and_skips_super_overs():
    from ipl_toss import cricsheet
    ball = lambda total, **kw: {"batter": "a", "bowler": "b", "runs": {"batter": total, "extras": 0, "total": total}, **kw}
    doc = {"innings": [
        {"team": "A", "overs": [{"over": 0, "deliveries": [
            ball(1),
            {**ball(1), "extras": {"wides": 1}},                                    # not a legal ball
            ball(0, wickets=[{"player_out": "a", "kind": "bowled"}]),
            ball(0, wickets=[{"player_out": "c", "kind": "retired hurt"}]),       # not a wicket
        ]}]},
        {"team": "B", "target": {"runs": 3, "overs": 20}, "overs": []},
        {"team": "A", "super_over": True, "overs": [{"over": 0, "deliveries": [ball(6)]}]},
    ]}
    rows = cricsheet.parse_ball_states("1", doc)
    first = [r for r in rows if r["innings"] == 1]
    assert len(first) == 5                                  # state before ball 1 + one per delivery
    assert (first[-1]["legal_balls"], first[-1]["runs"], first[-1]["wickets"]) == (3, 2, 1)
    second = [r for r in rows if r["innings"] == 2]
    assert len(second) == 1 and second[0]["target_runs"] == 3
    assert {r["innings"] for r in rows} == {1, 2}           # super over ignored


def test_ball_states_reproduce_every_innings_total():
    b, raw = _wp()["balls"], data.load_raw().set_index("id")
    totals = b.groupby(["id", "innings"])["runs"].max().unstack()
    m = raw[["first_innings_runs", "second_innings_runs"]].join(totals, how="inner")
    assert len(m) == len(raw)
    one, two = m.dropna(subset=[1]), m.dropna(subset=[2])
    assert (one[1] == one["first_innings_runs"]).all()
    assert (two[2] == two["second_innings_runs"]).all()


def test_par_scores_use_only_earlier_matches():
    wp, ctx = _wp()["wp"], _wp()["ctx"]
    usable = ctx["usable"] & ctx["first_innings_runs"].notna()
    rng = np.random.default_rng(0)
    for i in rng.choice(len(ctx), size=40, replace=False):
        past = ctx.loc[:i - 1]
        prior = past.loc[usable.loc[:i - 1], "first_innings_runs"].tail(wp.LEAGUE_PAR_WINDOW)
        expected = prior.mean() if len(prior) else 160.0
        assert abs(ctx.loc[i, "league_par"] - expected) < 1e-9


def test_states_are_clean_and_labels_complementary():
    s = _wp()["states"]
    one, two = s[1], s[2]
    assert (two["runs_needed"] > 0).all() and (two["wickets_left"] > 0).all() and (two["balls_left"] > 0).all()
    assert one["balls_left"].between(0, 120).all()
    assert one.groupby("id")["label"].nunique().max() == 1 and two.groupby("id")["label"].nunique().max() == 1
    l1, l2 = one.groupby("id")["label"].first(), two.groupby("id")["label"].first()
    common = l1.index.intersection(l2.index)
    assert len(common) > 1000 and ((l1[common] + l2[common]) == 1).all()


def test_final_chase_model_is_monotone_in_runs_needed_and_wickets():
    wp, s = _wp()["wp"], _wp()["states"]
    cols, make = wp.model_specs(2)[wp.FINAL]
    d = s[2][s[2]["season"] <= config.LAST_ANALYSIS_SEASON]
    m = make().fit(d[cols], d["label"])
    hi, lo = wp.chase_surface(m, cols, 190, 8), wp.chase_surface(m, cols, 190, 2)
    assert (hi.diff(axis=0).iloc[1:] <= 1e-9).all().all()     # more runs needed -> lower P(win)
    assert (hi.to_numpy() >= lo.to_numpy() - 1e-9).all()      # more wickets in hand -> higher P(win)


if __name__ == "__main__":
    tests = [v for k, v in dict(globals()).items() if k.startswith("test_")]
    for t in tests:
        t()
        print(f"PASS {t.__name__}")
    print(f"{len(tests)} tests passed")
