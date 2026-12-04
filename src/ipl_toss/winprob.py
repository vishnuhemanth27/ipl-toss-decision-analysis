"""Live (ball-by-ball) win-probability models.

Two models, one per innings, each scoring the match state after every delivery:
  innings 1: P(batting team wins)  from runs, wickets, balls left, recent scoring, par score
  innings 2: P(chasing team wins)  from runs needed, balls left, wickets in hand, required rate

Context features (pre-match, leakage-free): par scores (league + venue, adjusted for scoring
inflation), Elo gap, playing-XI strength, home advantage, toss.

Data: full 20-over matches with a normal result (no ties, washouts or rain-revised targets).
Split by season: hyperparameters tuned with train <= 2021 / validation 2022-23; test 2024-2025
(models refit on <= 2023); final holdout 2026 (models refit on <= 2025, scored once).
"""
import numpy as np
import pandas as pd
from sklearn.dummy import DummyClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, log_loss, roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier

from . import config, cricsheet, data, features

TUNE_TRAIN_LAST, VAL_SEASONS, TEST_SEASONS = 2021, (2022, 2023), (2024, 2025)
# Chosen by `tune()` (grid + early stopping on the 2022-23 validation seasons; see notebook 04).
# "raw" = the same model on unscaled features, kept to show why par-relative features are needed.
XGB_PARAMS = {
    1: {"learning_rate": 0.03, "max_depth": 2, "min_child_weight": 20, "n_estimators": 960},
    2: {"learning_rate": 0.03, "max_depth": 2, "min_child_weight": 200, "n_estimators": 971},
}
XGB_PARAMS_RAW = {
    1: {"learning_rate": 0.03, "max_depth": 2, "min_child_weight": 200, "n_estimators": 556},
    2: {"learning_rate": 0.10, "max_depth": 3, "min_child_weight": 20, "n_estimators": 240},
}
LEAGUE_PAR_WINDOW = 60      # previous N first-innings totals define the league par score
VENUE_PRIOR = 10            # pseudo-matches shrinking each venue's offset toward 0
PHASES = [(0, 36, "Powerplay (overs 1-6)"), (36, 90, "Middle (7-15)"), (90, 121, "Death (16-20)")]

# Scoring rose sharply after 2022, so run-based features are expressed relative to the par score
# (a 2025 chase of 230 then looks like a 2015 chase of 190). Trees cannot extrapolate beyond the
# training range; ratios keep new-era states inside it.
CONTEXT = ["venue_offset", "elo_diff", "xi_margin", "home_diff", "won_toss"]
STATE = {
    1: ["ahead_of_par", "projected_ratio", "wickets_left", "balls_left", "crr_ratio", "last30_ratio", "wkts_last_30"],
    2: ["req_ratio", "rrr_ratio", "balls_left", "wickets_left", "crr_ratio", "last30_ratio", "wkts_last_30",
        "target_ratio"],
}
STATE_RAW = {
    1: ["runs", "wickets_left", "balls_left", "crr", "runs_last_30", "wkts_last_30", "projected_vs_par"],
    2: ["runs_needed", "balls_left", "wickets_left", "rrr", "crr", "runs_last_30", "wkts_last_30", "target_vs_par"],
}
LOGIT = {
    1: ["ahead_of_par", "projected_ratio", "wickets_left", "balls_left", "wkts_x_balls"],
    2: ["log_req_ratio", "log_balls_left", "wickets_left", "rrr_ratio", "wkts_x_balls", "target_ratio"],
}
MONOTONE = {  # +1: higher value never lowers win probability; -1: never raises it
    1: {"ahead_of_par": 1, "projected_ratio": 1, "wickets_left": 1, "runs": 1, "projected_vs_par": 1},
    2: {"req_ratio": -1, "rrr_ratio": -1, "wickets_left": 1, "runs_needed": -1, "rrr": -1},
}
LABELS = {
    "ahead_of_par": "Runs ahead of par so far", "projected_ratio": "Projected score / par", "wickets_left": "Wickets in hand",
    "balls_left": "Balls left", "crr_ratio": "Run rate / par rate", "last30_ratio": "Last-30-ball scoring / par",
    "wkts_last_30": "Wickets in last 30 balls", "req_ratio": "Runs needed / par for balls left",
    "rrr_ratio": "Required rate / par rate", "target_ratio": "Target / par score", "venue_offset": "Venue par vs league",
    "elo_diff": "Elo gap (team strength)", "xi_margin": "Playing-XI strength gap", "home_diff": "Home advantage",
    "won_toss": "Won the toss", "runs": "Runs scored", "crr": "Current run rate", "runs_last_30": "Runs in last 30 balls",
    "projected_vs_par": "Projected score vs par", "runs_needed": "Runs needed", "rrr": "Required run rate",
    "target_vs_par": "Target vs par score", "wkts_x_balls": "Wickets in hand x balls left",
    "log_req_ratio": "log(runs needed / par for balls left)", "log_balls_left": "log(balls left + 1)",
}


# ----------------------------------------------------------------------------- data
def match_context(last_season: int = config.HOLDOUT_SEASON) -> pd.DataFrame:
    """One row per match: label, par scores and pre-match features from the batting-first side."""
    df = data.clean(data.load_raw(), last_season=last_season)
    feat, _ = features.build_features(df)
    sign = np.where(feat["bat_first"] == feat["toss_winner"], 1.0, -1.0)
    ctx = pd.DataFrame({
        "id": feat["id"], "season": feat["season"], "date": feat["date"], "venue": feat["venue"],
        "stage": feat["stage"], "bat_first": feat["bat_first"], "bat_second": feat["bat_second"],
        "winner": feat["winner"], "first_innings_runs": feat["first_innings_runs"],
        "bat_first_won": (feat["winner"] == feat["bat_first"]).astype(int),
        "elo_bf": sign * feat["elo_diff"], "xi_bf": sign * feat["xi_margin"],
        "home_bf": sign * feat["home_diff"], "bf_won_toss": (sign > 0).astype(int),
        "usable": feat["is_analysis"] & (feat["dl_applied"] == 0),
    })
    league, venue_par = [], []
    hist, venue_dev = [], {}
    for r in ctx.itertuples(index=False):           # chronological: only earlier matches are used
        recent = hist[-LEAGUE_PAR_WINDOW:]
        lp = float(np.mean(recent)) if recent else 160.0
        s, n = venue_dev.get(r.venue, (0.0, 0))
        league.append(lp)
        venue_par.append(lp + s / (n + VENUE_PRIOR))
        if r.usable and pd.notna(r.first_innings_runs):
            hist.append(r.first_innings_runs)
            venue_dev[r.venue] = (s + r.first_innings_runs - lp, n + 1)
    ctx["league_par"], ctx["venue_par"] = league, venue_par
    return ctx


def build_states(balls: pd.DataFrame, ctx: pd.DataFrame) -> dict[int, pd.DataFrame]:
    """Feature tables for innings 1 and 2 (terminal, already-decided states removed)."""
    full = balls.groupby("id")["target_overs"].max()
    keep = ctx[ctx["usable"]].set_index("id").join(full.rename("target_overs_m"))
    keep = keep[keep["target_overs_m"] == 20]
    b = balls[balls["id"].isin(keep.index)].merge(keep.reset_index(), on="id", how="left")

    g = b.groupby(["id", "innings"])
    b["balls_left"] = (120 - b["legal_balls"]).clip(lower=0)   # one 2010 innings has a 7-ball over (121 legal)
    b["wickets_left"] = 10 - b["wickets"]
    b["runs_last_30"] = b["runs"] - g["runs"].shift(30).fillna(0)
    b["wkts_last_30"] = b["wickets"] - g["wickets"].shift(30).fillna(0)
    par_rate = b["venue_par"] / 20
    b["crr"] = np.where(b["legal_balls"] > 0, b["runs"] * 6 / b["legal_balls"].clip(lower=1), par_rate)
    b["wkts_x_balls"] = b["wickets_left"] * b["balls_left"] / 120

    b["crr_ratio"] = b["crr"] / par_rate
    b["last30_ratio"] = b["runs_last_30"] / (par_rate * 5)
    b["venue_offset"] = b["venue_par"] - b["league_par"]
    b["log_balls_left"] = np.log1p(b["balls_left"])

    out = {}
    one = b[b["innings"] == 1].copy()
    projected = one["runs"] + one["crr"] * one["balls_left"] / 6
    one["projected_vs_par"] = projected - one["venue_par"]
    one["projected_ratio"] = projected / one["venue_par"]
    one["ahead_of_par"] = (one["runs"] - one["venue_par"] * one["legal_balls"] / 120) / one["venue_par"]
    one["elo_diff"], one["xi_margin"], one["home_diff"] = one["elo_bf"], one["xi_bf"], one["home_bf"]
    one["won_toss"] = one["bf_won_toss"]
    one["label"] = one["bat_first_won"]
    out[1] = one

    two = b[b["innings"] == 2].copy()
    two["runs_needed"] = two["target_runs"] - two["runs"]
    two = two[(two["runs_needed"] > 0) & (two["wickets_left"] > 0) & (two["balls_left"] > 0)].copy()
    two["rrr"] = (two["runs_needed"] * 6 / two["balls_left"]).clip(upper=36)
    two["target_vs_par"] = two["target_runs"] - 1 - two["venue_par"]
    two_par_rate = two["venue_par"] / 20
    two["req_ratio"] = two["runs_needed"] / (two_par_rate * two["balls_left"] / 6)
    two["rrr_ratio"] = two["rrr"] / two_par_rate
    two["target_ratio"] = (two["target_runs"] - 1) / two["venue_par"]
    two["log_req_ratio"] = np.log(two["req_ratio"].clip(lower=0.01))
    two["elo_diff"], two["xi_margin"], two["home_diff"] = -two["elo_bf"], -two["xi_bf"], -two["home_bf"]
    two["won_toss"] = 1 - two["bf_won_toss"]
    two["label"] = 1 - two["bat_first_won"]
    out[2] = two
    for k in out:
        out[k]["phase"] = pd.cut(out[k]["legal_balls"], [p[0] - 1 for p in PHASES] + [121],
                                 labels=[p[2] for p in PHASES])
    return out


def load_states(rebuild: bool = False) -> tuple[dict[int, pd.DataFrame], pd.DataFrame]:
    path = config.DATA_PROCESSED / "ball_states.csv.gz"
    if rebuild or not path.exists():
        config.DATA_PROCESSED.mkdir(parents=True, exist_ok=True)
        cricsheet.download()                       # no-op if the zip is already there
        cricsheet.extract_ball_states().to_csv(path, index=False)
    balls = pd.read_csv(path)
    ctx = match_context()
    return build_states(balls, ctx), ctx


# ----------------------------------------------------------------------------- models
def model_specs(innings: int) -> dict:
    mono = lambda cols: tuple(MONOTONE[innings].get(c, 0) for c in cols)

    def xgb(cols, base):
        def make(params=None):
            p = {**base[innings], **(params or {})}
            return XGBClassifier(subsample=0.8, colsample_bytree=0.8, reg_lambda=5.0,
                                 monotone_constraints=mono(cols), eval_metric="logloss", tree_method="hist",
                                 random_state=config.SEED, n_jobs=-1, **p)
        return make

    state, raw, logit = STATE[innings], STATE_RAW[innings], LOGIT[innings]
    return {
        "Base rate": (["balls_left"], lambda params=None: DummyClassifier(strategy="prior")),
        "XGBoost (raw runs, no par scaling)": (raw, xgb(raw, XGB_PARAMS_RAW)),
        "Logistic (match state)": (logit, lambda params=None: make_pipeline(
            StandardScaler(), LogisticRegression(max_iter=2000))),
        "XGBoost (match state)": (state, xgb(state, XGB_PARAMS)),
        "XGBoost (state + context)": (state + CONTEXT, xgb(state + CONTEXT, XGB_PARAMS)),
    }


def tune(states: dict, innings: int, grid=None) -> pd.DataFrame:
    """Grid search with early stopping: train <= 2021, validate on 2022-23 (state-only XGBoost)."""
    import itertools
    d = states[innings]
    tr, va = d[d["season"] <= TUNE_TRAIN_LAST], d[d["season"].isin(VAL_SEASONS)]
    cols, make = model_specs(innings)["XGBoost (match state)"]
    grid = grid or {"learning_rate": [0.03, 0.1], "max_depth": [2, 3, 5], "min_child_weight": [20, 200]}
    rows = []
    for values in itertools.product(*grid.values()):
        params = dict(zip(grid, values))
        m = make({**params, "n_estimators": 3000, "early_stopping_rounds": 150})
        m.fit(tr[cols], tr["label"], eval_set=[(va[cols], va["label"])], verbose=False)
        rows.append({**params, "trees": m.best_iteration + 1, "val_log_loss": m.best_score})
    return pd.DataFrame(rows).sort_values("val_log_loss").reset_index(drop=True)


def fit_and_predict(states: dict, innings: int, train_until: int, test_seasons):
    """Refit every model on seasons <= train_until and predict the test seasons."""
    d = states[innings]
    train, test = d[d["season"] <= train_until], d[d["season"].isin(test_seasons)]
    preds = test[["id", "season", "innings", "legal_balls", "phase", "label"]].copy()
    models = {}
    for name, (cols, make) in model_specs(innings).items():
        m = make().fit(train[cols], train["label"])
        preds[name] = m.predict_proba(test[cols])[:, 1]
        models[name] = (m, cols)
    return preds, models


def score(preds: pd.DataFrame, models: list[str], by: str | None = None) -> pd.DataFrame:
    def one(p):
        y = p["label"]
        return pd.DataFrame({m: {"log_loss": log_loss(y, p[m], labels=[0, 1]), "brier": brier_score_loss(y, p[m]),
                                 "auc": roc_auc_score(y, p[m]) if y.nunique() > 1 else np.nan}
                             for m in models}).T
    if by is None:
        return one(preds)
    return pd.concat({k: one(g) for k, g in preds.groupby(by, observed=True)}, axis=0)


def match_bootstrap(preds: pd.DataFrame, model: str, reference: str, n_boot: int = 2000,
                    seed: int = config.SEED) -> dict:
    """95% CI for the log-loss difference, resampling whole matches (states within a match are correlated)."""
    y = preds["label"].to_numpy()
    ll = lambda p: -(y * np.log(np.clip(p, 1e-12, 1)) + (1 - y) * np.log(np.clip(1 - p, 1e-12, 1)))
    d = pd.DataFrame({"id": preds["id"].to_numpy(),
                      "diff": ll(preds[model].to_numpy()) - ll(preds[reference].to_numpy())})
    per = d.groupby("id")["diff"].agg(["sum", "size"])
    s, n = per["sum"].to_numpy(), per["size"].to_numpy()
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(per), size=(n_boot, len(per)))
    boots = s[idx].sum(axis=1) / n[idx].sum(axis=1)
    lo, hi = np.percentile(boots, [2.5, 97.5])
    return {"model": model, "reference": reference, "mean_diff": float(s.sum() / n.sum()), "ci": (float(lo), float(hi))}


# ----------------------------------------------------------------------------- explanation
def shap_values(model, X: pd.DataFrame) -> pd.DataFrame:
    """Exact TreeSHAP contributions (log-odds scale) from XGBoost's native implementation."""
    import xgboost as xgb
    contrib = model.get_booster().predict(xgb.DMatrix(X), pred_contribs=True)
    return pd.DataFrame(contrib[:, :-1], columns=X.columns, index=X.index)


def importance(sv: pd.DataFrame) -> pd.DataFrame:
    imp = sv.abs().mean().sort_values(ascending=False)
    out = pd.DataFrame({"mean_abs_shap": imp, "share": imp / imp.sum()})
    out["group"] = np.where(out.index.isin(CONTEXT), "pre-match context", "live match state")
    out["label"] = [LABELS.get(c, c) for c in out.index]
    return out


def permutation_importance(model, X: pd.DataFrame, y: pd.Series, n_repeats: int = 5,
                           seed: int = config.SEED) -> pd.DataFrame:
    """Out-of-sample importance: rise in test log loss when one feature's values are shuffled.

    Unlike SHAP (how much the model *uses* a feature), this measures how much the feature *helps
    predict new matches*. A feature the model leans on but that does not generalise scores ~0 or below.
    """
    rng = np.random.default_rng(seed)
    base = log_loss(y, model.predict_proba(X)[:, 1])
    rows = {}
    for col in X.columns:
        rises = []
        for _ in range(n_repeats):
            Xp = X.copy()
            Xp[col] = rng.permutation(Xp[col].to_numpy())
            rises.append(log_loss(y, model.predict_proba(Xp)[:, 1]) - base)
        rows[col] = {"log_loss_increase": float(np.mean(rises)), "sd": float(np.std(rises))}
    out = pd.DataFrame(rows).T.sort_values("log_loss_increase", ascending=False)
    out["group"] = np.where(out.index.isin(CONTEXT), "pre-match context", "live match state")
    out["label"] = [LABELS.get(c, c) for c in out.index]
    return out


def importance_by_phase(sv: pd.DataFrame, phase: pd.Series) -> pd.DataFrame:
    t = sv.abs().groupby(phase.to_numpy(), observed=True).mean()
    return t.div(t.sum(axis=1), axis=0)


def match_curve(states: dict, models: dict, match_id: int) -> pd.DataFrame:
    """P(batting-first team wins) through a whole match, from the two innings models."""
    rows = []
    for inn in (1, 2):
        m, cols = models[inn]
        d = states[inn][states[inn]["id"] == match_id]
        p = m.predict_proba(d[cols])[:, 1]
        rows.append(pd.DataFrame({"innings": inn, "legal_balls": d["legal_balls"].to_numpy(),
                                  "delivery": d["delivery"].to_numpy(),
                                  "p_bat_first": p if inn == 1 else 1 - p,
                                  "wicket": d["ball_wicket"].to_numpy(), "runs": d["runs"].to_numpy(),
                                  "wickets": d["wickets"].to_numpy()}))
    return pd.concat(rows, ignore_index=True)


FINAL = "Logistic (match state)"   # best or tied on 2024-25; fixed before the 2026 holdout was scored


def chase_surface(model, cols, par: float, wickets_left: int, target_ratio: float = 1.0) -> pd.DataFrame:
    """P(chasing team wins) over a grid of runs needed x balls left, for a par-sized target."""
    need = np.arange(1, 121)
    balls = np.arange(1, 121)
    R, B = np.meshgrid(need, balls, indexing="ij")
    par_rate = par / 20
    rrr = np.clip(R * 6 / B, None, 36)
    X = pd.DataFrame({
        "log_req_ratio": np.log(np.clip(R / (par_rate * B / 6), 0.01, None)).ravel(),
        "log_balls_left": np.log1p(B).ravel(), "wickets_left": wickets_left,
        "rrr_ratio": (rrr / par_rate).ravel(), "wkts_x_balls": (wickets_left * B / 120).ravel(),
        "target_ratio": target_ratio})
    p = model.predict_proba(X[cols])[:, 1].reshape(R.shape)
    return pd.DataFrame(p, index=pd.Index(need, name="runs_needed"), columns=pd.Index(balls, name="balls_left"))


def run(states: dict | None = None, ctx: pd.DataFrame | None = None) -> dict:
    """Full win-probability study: test 2024-25, explanations, 2026 holdout, example match curves."""
    if states is None:
        states, ctx = load_states()
    out = {"states": {k: {"matches": int(v["id"].nunique()), "rows": len(v)} for k, v in states.items()}}
    test_models, preds, hold_preds = {}, {}, {}
    for k in (1, 2):
        names = list(model_specs(k))
        p, models = fit_and_predict(states, k, 2023, TEST_SEASONS)
        preds[k], test_models[k] = p, models
        te = states[k][states[k]["season"].isin(TEST_SEASONS)]
        m_ctx, c_ctx = models["XGBoost (state + context)"]
        m_st, c_st = models["XGBoost (match state)"]
        sv = shap_values(m_st, te[c_st])
        sv_ctx = shap_values(m_ctx, te[c_ctx])
        hp, hmodels = fit_and_predict(states, k, config.LAST_ANALYSIS_SEASON, (config.HOLDOUT_SEASON,))
        hold_preds[k] = hp
        out[k] = {
            "scores": score(p, names), "scores_by_phase": score(p, names, by="phase"),
            "bootstrap_vs_final": {m: match_bootstrap(p, m, FINAL) for m in names if m != FINAL},
            "shap_state": importance(sv), "shap_by_phase": importance_by_phase(sv, te["phase"]),
            "shap_context_model": importance(sv_ctx),
            "permutation_context_model": permutation_importance(m_ctx, te[c_ctx], te["label"]),
            "shap_values": sv, "shap_X": te[c_st],
            "holdout_scores": score(hp, names),
            "test_matches": int(p["id"].nunique()), "holdout_matches": int(hp["id"].nunique()),
            "final_model_2025": hmodels[FINAL],
        }
    out["preds"], out["holdout_preds"], out["test_models"] = preds, hold_preds, test_models
    finals = ctx[ctx["stage"].eq("Final") & ctx["season"].isin([2025, config.HOLDOUT_SEASON])].set_index("season")
    out["finals"] = finals
    out["curve_2025_final"] = match_curve(states, {k: test_models[k][FINAL] for k in (1, 2)}, int(finals.loc[2025, "id"]))
    out["curve_2026_final"] = match_curve(states, {k: out[k]["final_model_2025"] for k in (1, 2)},
                                          int(finals.loc[config.HOLDOUT_SEASON, "id"]))
    return out
