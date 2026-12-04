"""Summary tables used in the exploratory analysis notebook."""
import numpy as np
import pandas as pd
from scipy import stats

from . import config


def wilson_ci(k, n, alpha=config.ALPHA):
    """Wilson score interval for a proportion (better than k/n +- 1.96 SE for small n)."""
    k, n = np.asarray(k, float), np.asarray(n, float)
    z = stats.norm.ppf(1 - alpha / 2)
    p = np.divide(k, n, out=np.full_like(k, np.nan), where=n > 0)
    denom = 1 + z**2 / n
    centre = (p + z**2 / (2 * n)) / denom
    half = z * np.sqrt(p * (1 - p) / n + z**2 / (4 * n**2)) / denom
    return centre - half, centre + half


def _rate_table(g: pd.core.groupby.DataFrameGroupBy, col: str) -> pd.DataFrame:
    t = g[col].agg(wins="sum", matches="count")
    t["rate"] = t["wins"] / t["matches"]
    t["ci_low"], t["ci_high"] = wilson_ci(t["wins"], t["matches"])
    return t


def season_summary(df: pd.DataFrame) -> pd.DataFrame:
    a = df[df["is_analysis"]]
    out = pd.DataFrame({
        "matches": df.groupby("season").size(),
        "field_share": df.groupby("season")["chose_field"].mean(),
        "toss_winner_win_rate": a.groupby("season")["toss_winner_won"].mean(),
        "chasing_win_rate": a.groupby("season")["chasing_team_won"].mean(),
        "avg_first_innings": a[a["dl_applied"] == 0].groupby("season")["first_innings_runs"].mean(),
    })
    return out.round(3)


def outcome_by_decision(df: pd.DataFrame) -> pd.DataFrame:
    a = df[df["is_analysis"]]
    return _rate_table(a.groupby("toss_decision"), "toss_winner_won").round(3)


def era_summary(df: pd.DataFrame) -> pd.DataFrame:
    a = df[df["is_analysis"]]
    g = a.groupby("era", sort=False)
    out = pd.DataFrame({
        "seasons": g["season"].agg(lambda s: f"{s.min()}-{s.max()}"),
        "matches": g.size(),
        "field_share": g["chose_field"].mean(),
        "toss_winner_win_rate": g["toss_winner_won"].mean(),
        "chasing_win_rate": g["chasing_team_won"].mean(),
        "avg_first_innings": a[a["dl_applied"] == 0].groupby("era", sort=False)["first_innings_runs"].mean(),
    })
    return out.round(3)


def decision_by_era(df: pd.DataFrame) -> pd.DataFrame:
    a = df[df["is_analysis"]]
    return _rate_table(a.groupby(["era", "toss_decision"], sort=False), "toss_winner_won").round(3)


def scoring_by_season(df: pd.DataFrame) -> pd.DataFrame:
    """First-innings totals per season (rain-shortened matches excluded)."""
    a = df[df["is_analysis"] & (df["dl_applied"] == 0)]
    g = a.groupby("season")["first_innings_runs"]
    out = pd.DataFrame({"mean": g.mean(), "sd": g.std(), "n": g.size()})
    half = stats.t.ppf(0.975, out["n"] - 1) * out["sd"] / np.sqrt(out["n"])
    out["ci_low"], out["ci_high"] = out["mean"] - half, out["mean"] + half
    out["share_200_plus"] = a.assign(t=a["first_innings_runs"] >= 200).groupby("season")["t"].mean()
    return out.round(2)


def team_season_win_rates(df: pd.DataFrame) -> pd.DataFrame:
    """Each team's win rate per season next to its win rate in the previous season."""
    a = df[df["has_winner"]]
    long = pd.concat([a[["season", "team1", "winner"]].rename(columns={"team1": "team"}),
                      a[["season", "team2", "winner"]].rename(columns={"team2": "team"})])
    long["won"] = long["team"] == long["winner"]
    w = long.groupby(["team", "season"])["won"].agg(win_rate="mean", matches="size").reset_index()
    w["prev_win_rate"] = w.groupby("team")["win_rate"].shift()
    w["prev_season"] = w.groupby("team")["season"].shift()
    w = w[w["prev_season"] == w["season"] - 1].copy()   # consecutive seasons only
    w["period"] = np.where(w["season"] <= 2017, "2009-17", "2018-25")
    return w


def strength_persistence(df: pd.DataFrame) -> pd.DataFrame:
    """Does a good season predict a good next season? Pearson r with 95% CI, by period."""
    w = team_season_win_rates(df)
    rows = {}
    for period, g in w.groupby("period"):
        r = stats.pearsonr(g["prev_win_rate"], g["win_rate"])
        ci = r.confidence_interval(0.95)
        rows[period] = {"team_seasons": len(g), "r": r.statistic, "ci_low": ci.low, "ci_high": ci.high,
                        "p_value": r.pvalue}
    return pd.DataFrame(rows).T.round(3)


def team_table(df: pd.DataFrame) -> pd.DataFrame:
    a = df[df["is_analysis"]]
    played = pd.concat([df["team1"], df["team2"]]).value_counts()
    won = df["winner"].value_counts()
    t = pd.DataFrame({
        "seasons": pd.concat([df[["team1", "season"]].rename(columns={"team1": "team"}),
                              df[["team2", "season"]].rename(columns={"team2": "team"})])
                     .groupby("team")["season"].nunique(),
        "matches": played,
        "win_rate": (won / played),
        "tosses_won": df["toss_winner"].value_counts(),
        "field_share_after_toss": df.groupby("toss_winner")["chose_field"].mean(),
        "win_rate_after_winning_toss": a.groupby("toss_winner")["toss_winner_won"].mean(),
    })
    t["toss_win_share"] = t["tosses_won"] / t["matches"]
    t.index = [config.TEAM_SHORT.get(i, i) for i in t.index]
    return t.sort_values("matches", ascending=False).round(3)


def venue_table(df: pd.DataFrame, min_matches: int = 30) -> pd.DataFrame:
    a = df[df["is_analysis"]]
    t = pd.DataFrame({
        "matches": a.groupby("venue").size(),
        "field_share": a.groupby("venue")["chose_field"].mean(),
        "chasing_win_rate": a.groupby("venue")["chasing_team_won"].mean(),
        "toss_winner_win_rate": a.groupby("venue")["toss_winner_won"].mean(),
    })
    t = t[t["matches"] >= min_matches].sort_values("matches", ascending=False)
    k = (t["chasing_win_rate"] * t["matches"]).round()
    t["chase_ci_low"], t["chase_ci_high"] = wilson_ci(k, t["matches"])
    return t.round(3)


def margin_summary(df: pd.DataFrame) -> pd.DataFrame:
    a = df[df["is_analysis"]]
    runs = a.loc[a["win_by_runs"] > 0, "win_by_runs"]
    wkts = a.loc[a["win_by_wickets"] > 0, "win_by_wickets"]
    return pd.DataFrame({
        "batting_first_wins (by runs)": runs.describe(),
        "chasing_wins (by wickets)": wkts.describe(),
    }).round(2)
