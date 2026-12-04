"""Bat or field? Win probability for both choices under the current (Impact Player) era.

Usage (from the project root):
    python recommend.py --team "Mumbai Indians" --opponent "Chennai Super Kings" --venue "Wankhede Stadium, Mumbai"

Model: logistic regression on every match with a normal result (2008 to the latest season), with
team strength (Elo), home advantage, and a separate toss-decision effect for before / from 2023.
The 2023+ effect is the one applied, and its 95% CI is printed so the advice is never stronger than the data.
"""
import argparse

import numpy as np
import pandas as pd
from scipy import stats

from . import config, data, features
from .stats_tests import irls_logit

IMPACT_ERA = 2023
COLS = ["field_before_2023", "field_from_2023", "elo_diff", "home_diff"]


def _design(d: pd.DataFrame) -> np.ndarray:
    post = (d["season"] >= IMPACT_ERA).astype(float)
    X = pd.DataFrame({"const": 1.0,
                      "field_before_2023": d["chose_field"] * (1 - post),
                      "field_from_2023": d["chose_field"] * post,
                      "elo_diff": d["elo_diff"] / 100,
                      "home_diff": d["home_diff"]})
    return X.to_numpy(float)


def fit(last_season: int = config.HOLDOUT_SEASON):
    df = data.load_clean(last_season=last_season)
    feat, state = features.build_features(df)
    a = feat[feat["is_analysis"]]
    beta, se, _ = irls_logit(_design(a), a["toss_winner_won"].to_numpy())
    return df, state, beta, se


def recommend(team: str, opponent: str, venue: str, city: str | None = None,
              season: int = config.HOLDOUT_SEASON + 1) -> dict:
    df, state, beta, se = fit()
    known_teams = set(df["team1"]) | set(df["team2"])
    team, opponent = (config.TEAM_ALIASES.get(t, t) for t in (team, opponent))
    for t in (team, opponent):
        if t not in known_teams:
            raise SystemExit(f"Unknown team {t!r}. Choose from: {sorted(known_teams)}")
    venue = config.VENUE_ALIASES.get(venue, venue)
    if venue not in set(df["venue"]):
        raise SystemExit(f"Unknown venue {venue!r}. Choose from: {sorted(set(df['venue']))}")
    city = city or df.loc[df["venue"] == venue, "city"].mode().iat[0]

    state.start_season(season)
    base = state.features(team, opponent, venue, city, season)
    options = []
    for decision, field in (("bat", 0), ("field", 1)):
        x = pd.DataFrame([{"season": season, "chose_field": field, **base}])
        p = float(1 / (1 + np.exp(-_design(x) @ beta))[0])
        options.append({"decision": decision, "p_win": p})

    i = 1 + COLS.index("field_from_2023")
    z = stats.norm.ppf(0.975)
    or_ci = (float(np.exp(beta[i] - z * se[i])), float(np.exp(beta[i] + z * se[i])))
    significant = not (or_ci[0] <= 1 <= or_ci[1])
    best = max(options, key=lambda o: o["p_win"])["decision"]
    return {"team": team, "opponent": opponent, "venue": venue, "city": city, "season": season,
            "elo_diff": base["elo_diff"], "home_diff": base["home_diff"], "options": options,
            "field_or_current_era": float(np.exp(beta[i])), "field_or_ci": or_ci,
            "recommendation": best if significant else "either (no significant difference)"}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--team", required=True, help="team that won the toss")
    ap.add_argument("--opponent", required=True)
    ap.add_argument("--venue", required=True)
    ap.add_argument("--city", help="defaults to the venue's usual city")
    args = ap.parse_args(argv)

    r = recommend(args.team, args.opponent, args.venue, args.city)
    print(f"\n{r['team']} won the toss vs {r['opponent']} at {r['venue']} ({r['city']}), season {r['season']}")
    print(f"Elo gap: {r['elo_diff']:+.0f}   home advantage: {r['home_diff']:+d}")
    for o in r["options"]:
        print(f"  P(win | {o['decision']:>5}) = {o['p_win']:.1%}")
    lo, hi = r["field_or_ci"]
    print(f"Effect of fielding first since 2023: odds ratio {r['field_or_current_era']:.2f} (95% CI {lo:.2f}-{hi:.2f})")
    print(f"Recommendation: {r['recommendation'].upper()}")
    print("Note: observational data; an adjusted association, not a guaranteed causal effect.")


if __name__ == "__main__":
    main()
