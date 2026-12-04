"""Hypothesis tests on the effect of the toss and the toss decision.

All tests use matches with a normal result (`is_analysis`), seen from the toss winner's side.
"""
import numpy as np
import pandas as pd
from scipy import stats

from . import config


# ---------------------------------------------------------------- helpers
def irls_logit(X: np.ndarray, y: np.ndarray, max_iter: int = 100, tol: float = 1e-10):
    """Unpenalised logistic regression by Newton-Raphson / IRLS.

    Returns (beta, standard_errors, log_likelihood). X must include an intercept column.
    """
    X = np.asarray(X, float)
    y = np.asarray(y, float)
    beta = np.zeros(X.shape[1])
    for _ in range(max_iter):
        p = 1 / (1 + np.exp(-X @ beta))
        W = p * (1 - p)
        H = X.T @ (X * W[:, None])
        step = np.linalg.solve(H, X.T @ (y - p))
        beta += step
        if np.max(np.abs(step)) < tol:
            break
    p = np.clip(1 / (1 + np.exp(-X @ beta)), 1e-12, 1 - 1e-12)
    H = X.T @ (X * (p * (1 - p))[:, None])
    se = np.sqrt(np.diag(np.linalg.inv(H)))
    loglik = float(np.sum(y * np.log(p) + (1 - y) * np.log(1 - p)))
    return beta, se, loglik


def benjamini_hochberg(pvals) -> np.ndarray:
    p = np.asarray(pvals, float)
    n = len(p)
    order = np.argsort(p)
    ranked = p[order] * n / np.arange(1, n + 1)
    adj = np.minimum.accumulate(ranked[::-1])[::-1]
    out = np.empty(n)
    out[order] = np.minimum(adj, 1)
    return out


def _analysis(df):
    return df[df["is_analysis"]]


# ---------------------------------------------------------------- tests
def test_toss_advantage(df) -> dict:
    """H0: P(toss winner wins) = 0.5. Exact binomial test."""
    a = _analysis(df)
    k, n = int(a["toss_winner_won"].sum()), len(a)
    res = stats.binomtest(k, n, 0.5)
    ci = res.proportion_ci(confidence_level=1 - config.ALPHA, method="wilson")
    return {"test": "Exact binomial", "n": n, "wins": k, "rate": k / n,
            "ci": (ci.low, ci.high), "p_value": res.pvalue}


def decision_table(df) -> np.ndarray:
    """2x2 table: rows = [field, bat], cols = [toss winner won, lost]."""
    a = _analysis(df)
    f = a["chose_field"] == 1
    w = a["toss_winner_won"] == 1
    return np.array([[(f & w).sum(), (f & ~w).sum()], [(~f & w).sum(), (~f & ~w).sum()]])


def test_decision_chi2(df) -> dict:
    """H0: win rate after choosing to field = win rate after choosing to bat."""
    t = decision_table(df)
    chi2, p, _, expected = stats.chi2_contingency(t, correction=False)
    n1, n2 = t.sum(axis=1)
    p1, p2 = t[0, 0] / n1, t[1, 0] / n2
    se = np.sqrt(p1 * (1 - p1) / n1 + p2 * (1 - p2) / n2)
    z = stats.norm.ppf(1 - config.ALPHA / 2)
    odds_ratio = (t[0, 0] * t[1, 1]) / (t[0, 1] * t[1, 0])
    return {"test": "Pearson chi-square (2x2)", "table": t.tolist(), "field_rate": p1, "bat_rate": p2,
            "diff": p1 - p2, "diff_ci": (p1 - p2 - z * se, p1 - p2 + z * se), "odds_ratio": odds_ratio,
            "chi2": chi2, "p_value": p, "min_expected": float(expected.min())}


def test_decision_permutation(df, n_perm: int = 10_000, seed: int = config.SEED) -> dict:
    """Same H0 without distributional assumptions: shuffle the decision labels."""
    a = _analysis(df)
    y = a["toss_winner_won"].to_numpy()
    f = a["chose_field"].to_numpy().astype(bool)
    obs = y[f].mean() - y[~f].mean()
    rng = np.random.default_rng(seed)
    null = np.empty(n_perm)
    for i in range(n_perm):
        s = rng.permutation(f)
        null[i] = y[s].mean() - y[~s].mean()
    p = (np.sum(np.abs(null) >= abs(obs)) + 1) / (n_perm + 1)
    return {"test": "Permutation (two-sided)", "observed_diff": obs, "p_value": p,
            "n_perm": n_perm, "null": null}


def test_cmh_by_season(df) -> dict:
    """Cochran-Mantel-Haenszel: is the decision effect present *within* seasons?

    Controls for the league-wide drift toward fielding first.
    """
    a = _analysis(df)
    num = den = 0.0
    dev = var = 0.0
    for _, g in a.groupby("season"):
        t = decision_table(g)
        n = t.sum()
        if n < 2:
            continue
        A, B, C, D = t.ravel()
        num += A * D / n
        den += B * C / n
        r1, r2 = A + B, C + D
        c1, c2 = A + C, B + D
        dev += A - r1 * c1 / n
        var += r1 * r2 * c1 * c2 / (n**2 * (n - 1))
    chi2 = dev**2 / var
    crude = test_decision_chi2(df)["odds_ratio"]
    return {"test": "Cochran-Mantel-Haenszel (strata = season)", "mh_odds_ratio": num / den,
            "crude_odds_ratio": crude, "chi2": chi2, "p_value": stats.chi2.sf(chi2, 1)}


CONTROL_COLS = ["elo_diff", "form_diff", "h2h_a", "home_diff", "venue_chase_rate"]


def test_decision_with_controls(feat: pd.DataFrame) -> dict:
    """Logistic regression: win ~ field + team strength + form + h2h + home + venue + season effects.

    Likelihood-ratio test for the `field` coefficient. `feat` = output of features.build_features.
    """
    a = feat[feat["is_analysis"]].copy()
    a["elo_diff"] = a["elo_diff"] / 100  # odds ratio per 100 Elo points
    season_d = pd.get_dummies(a["season"], prefix="s", drop_first=True, dtype=float)
    base = pd.concat([pd.Series(1.0, index=a.index, name="const"), a[CONTROL_COLS], season_d], axis=1)
    full = pd.concat([base.iloc[:, :1], a[["chose_field"]].astype(float), base.iloc[:, 1:]], axis=1)
    y = a["toss_winner_won"].to_numpy()
    b_full, se_full, ll_full = irls_logit(full.to_numpy(), y)
    _, _, ll_base = irls_logit(base.to_numpy(), y)
    lr = 2 * (ll_full - ll_base)
    z = stats.norm.ppf(1 - config.ALPHA / 2)
    coefs = pd.DataFrame({"coef": b_full, "se": se_full}, index=full.columns)
    coefs["odds_ratio"] = np.exp(coefs["coef"])
    coefs["or_ci_low"] = np.exp(coefs["coef"] - z * coefs["se"])
    coefs["or_ci_high"] = np.exp(coefs["coef"] + z * coefs["se"])
    coefs["p_value"] = 2 * stats.norm.sf(np.abs(coefs["coef"] / coefs["se"]))
    return {"test": "Logistic regression + likelihood-ratio test", "n": len(a), "lr_stat": lr,
            "p_value": stats.chi2.sf(lr, 1), "field_or": coefs.loc["chose_field", "odds_ratio"],
            "field_or_ci": (coefs.loc["chose_field", "or_ci_low"], coefs.loc["chose_field", "or_ci_high"]),
            "coefficients": coefs}


def decision_effect_by_era(feat: pd.DataFrame) -> pd.DataFrame:
    """Controlled odds ratio for choosing to field, estimated separately in each era."""
    rows = {}
    for era, g in feat.groupby("era", sort=False):
        r = test_decision_with_controls(g)
        rows[era] = {"matches": r["n"], "field_or": r["field_or"], "or_ci_low": r["field_or_ci"][0],
                     "or_ci_high": r["field_or_ci"][1], "p_value": r["p_value"]}
    return pd.DataFrame(rows).T.astype(float)


def test_impact_era_interaction(feat: pd.DataFrame, first_season: int = 2023) -> dict:
    """Did the decision effect change when the Impact Player rule arrived (2023)?

    Same controlled logistic model on all seasons, plus chose_field x (season >= 2023).
    H0: interaction = 0 (fielding first has the same effect before and after).
    """
    a = feat[feat["is_analysis"]].copy()
    a["elo_diff"] = a["elo_diff"] / 100
    a["field_x_impact"] = a["chose_field"] * (a["season"] >= first_season)
    season_d = pd.get_dummies(a["season"], prefix="s", drop_first=True, dtype=float)
    base = pd.concat([pd.Series(1.0, index=a.index, name="const"),
                      a[["chose_field"] + CONTROL_COLS].astype(float), season_d], axis=1)
    full = pd.concat([base, a[["field_x_impact"]].astype(float)], axis=1)
    y = a["toss_winner_won"].to_numpy()
    b, se, ll_full = irls_logit(full.to_numpy(), y)
    _, _, ll_base = irls_logit(base.to_numpy(), y)
    lr = 2 * (ll_full - ll_base)
    i_f, i_x = list(full.columns).index("chose_field"), list(full.columns).index("field_x_impact")
    z = stats.norm.ppf(1 - config.ALPHA / 2)
    return {"test": "Logistic regression with field x (season >= 2023) interaction, LR test",
            "field_or_before_2023": float(np.exp(b[i_f])),
            "field_or_from_2023": float(np.exp(b[i_f] + b[i_x])),
            "ratio_of_ors": float(np.exp(b[i_x])),
            "ratio_ci": (float(np.exp(b[i_x] - z * se[i_x])), float(np.exp(b[i_x] + z * se[i_x]))),
            "lr_stat": lr, "p_value": float(stats.chi2.sf(lr, 1))}


def test_by_venue(df, min_matches: int = 30) -> pd.DataFrame:
    """Per-venue Fisher exact tests of field vs bat, with Benjamini-Hochberg correction."""
    a = _analysis(df)
    rows = []
    for venue, g in a.groupby("venue"):
        if len(g) < min_matches:
            continue
        t = decision_table(g)
        if (t.sum(axis=1) == 0).any():
            continue
        _, p = stats.fisher_exact(t)
        rows.append({"venue": venue, "matches": len(g),
                     "field_win_rate": t[0, 0] / t[0].sum(), "bat_win_rate": t[1, 0] / t[1].sum(),
                     "p_value": p})
    out = pd.DataFrame(rows).sort_values("p_value")
    out["p_bh"] = benjamini_hochberg(out["p_value"])
    out["significant_after_bh"] = out["p_bh"] < config.ALPHA
    return out.reset_index(drop=True)


def test_chasing_advantage(df) -> dict:
    """H0: the chasing side wins half the time (is fielding first good because chasing is easier?)."""
    a = _analysis(df)
    k, n = int(a["chasing_team_won"].sum()), len(a)
    res = stats.binomtest(k, n, 0.5)
    ci = res.proportion_ci(confidence_level=1 - config.ALPHA, method="wilson")
    return {"test": "Exact binomial", "n": n, "chasing_wins": k, "rate": k / n,
            "ci": (ci.low, ci.high), "p_value": res.pvalue}


def mcnemar_exact(correct_a: np.ndarray, correct_b: np.ndarray) -> dict:
    """Exact McNemar test for two classifiers scored on the same matches."""
    a, b = np.asarray(correct_a, bool), np.asarray(correct_b, bool)
    only_a, only_b = int((a & ~b).sum()), int((~a & b).sum())
    n = only_a + only_b
    p = stats.binomtest(only_a, n, 0.5).pvalue if n else 1.0
    return {"only_a_correct": only_a, "only_b_correct": only_b, "p_value": p}
