"""Figures for the notebooks and README. Every function returns the figure and can save it."""
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import FixedLocator, FuncFormatter, NullFormatter
import pandas as pd
from sklearn.calibration import calibration_curve

from . import config

BLUE, ORANGE, GREY, GREEN = "#2a6fdb", "#e8762c", "#8a8f98", "#2e9e6a"
ERA_COLORS = [BLUE, GREEN, ORANGE]
plt.rcParams.update({"figure.dpi": 110, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.grid": True, "grid.alpha": 0.25, "font.size": 10})


def _save(fig, name):
    if name:
        config.FIGURES.mkdir(parents=True, exist_ok=True)
        fig.savefig(config.FIGURES / f"{name}.png", dpi=150, bbox_inches="tight")
    return fig


def _plain_log_axis(ax, ticks=(0.25, 0.5, 0.75, 1, 1.5, 2, 3, 5)):
    lo, hi = ax.get_xlim()
    ax.xaxis.set_major_locator(FixedLocator([t for t in ticks if lo <= t <= hi]))
    ax.xaxis.set_major_formatter(FuncFormatter(lambda x, _: f"{x:g}"))
    ax.xaxis.set_minor_formatter(NullFormatter())


def _shade_eras(ax, last=config.LAST_ANALYSIS_SEASON):
    for (lo, hi, name), c in zip(config.ERAS, ERA_COLORS):
        hi = min(hi, last)
        ax.axvspan(lo - 0.5, hi + 0.5, color=c, alpha=0.06, lw=0)
        ax.text((lo + hi) / 2, 1.0, name, transform=ax.get_xaxis_transform(), ha="center", va="bottom",
                fontsize=8, color=c)


def season_trends(season: pd.DataFrame, name="01_season_trends"):
    fig, ax = plt.subplots(figsize=(10, 4.2))
    _shade_eras(ax)
    ax.plot(season.index, season["field_share"], "o-", color=BLUE, label="Toss winner chose to field")
    ax.plot(season.index, season["chasing_win_rate"], "s--", color=ORANGE, label="Chasing team won")
    ax.plot(season.index, season["toss_winner_win_rate"], "^:", color=GREY, label="Toss winner won")
    ax.axhline(0.5, color="black", lw=0.8)
    ax.set_ylim(0.2, 0.95)
    ax.set_xticks(season.index, [str(s)[2:] for s in season.index])
    ax.set_xlabel("Season (20xx)")
    ax.set_ylabel("Share of matches")
    ax.legend(loc="upper left", frameon=False, ncol=3, fontsize=9)
    fig.suptitle("Fielding first became the default choice after winning the toss", y=1.04)
    return _save(fig, name)


def scoring_trend(scoring: pd.DataFrame, name="02_first_innings_scores"):
    fig, ax = plt.subplots(figsize=(10, 3.8))
    _shade_eras(ax)
    ax.errorbar(scoring.index, scoring["mean"], yerr=[scoring["mean"] - scoring["ci_low"],
                scoring["ci_high"] - scoring["mean"]], fmt="o-", color=BLUE, ecolor=GREY, capsize=3)
    ax.set_xticks(scoring.index, [str(s)[2:] for s in scoring.index])
    ax.set_xlabel("Season (20xx)")
    ax.set_ylabel("Mean first-innings total (95% CI)")
    ax2 = ax.twinx()
    ax2.bar(scoring.index, scoring["share_200_plus"], color=ORANGE, alpha=0.25, width=0.6)
    ax2.set_ylabel("Share of 200+ totals (bars)", color=ORANGE)
    ax2.set_ylim(0, 1)
    ax2.grid(False)
    fig.suptitle("Scoring jumped in the Impact Player era", y=1.04)
    return _save(fig, name)


def decision_by_era(table: pd.DataFrame, name="03_win_rate_by_decision_and_era"):
    eras = list(dict.fromkeys(table.index.get_level_values(0)))
    fig, ax = plt.subplots(figsize=(8, 4.2))
    w = 0.36
    for j, (dec, color) in enumerate([("bat", ORANGE), ("field", BLUE)]):
        sub = table.xs(dec, level=1).reindex(eras)
        x = np.arange(len(eras)) + (j - 0.5) * w
        ax.bar(x, sub["rate"], w, color=color, label=f"Chose to {dec}")
        ax.errorbar(x, sub["rate"], yerr=[sub["rate"] - sub["ci_low"], sub["ci_high"] - sub["rate"]],
                    fmt="none", ecolor="black", capsize=4)
        for xi, (r, n) in zip(x, zip(sub["rate"], sub["matches"])):
            ax.text(xi, 0.03, f"{r:.0%}\nn={n}", ha="center", color="white", fontsize=8, fontweight="bold")
    ax.axhline(0.5, color="black", lw=0.8, ls="--")
    ax.set_xticks(np.arange(len(eras)), eras)
    ax.set_ylim(0, 0.8)
    ax.set_ylabel("Toss winner's match win rate (95% CI)")
    ax.legend(frameon=False, loc="upper right")
    ax.set_title("The fielding-first edge was clear before 2023 and is uncertain since")
    return _save(fig, name)


def team_toss_behaviour(teams: pd.DataFrame, name="04_team_toss_behaviour"):
    t = teams[teams["matches"] >= 60]
    fig, ax = plt.subplots(figsize=(6.5, 4.5))
    ax.scatter(t["field_share_after_toss"], t["win_rate"], s=t["matches"], color=BLUE, alpha=0.6)
    for team, r in t.iterrows():
        ax.annotate(team, (r["field_share_after_toss"], r["win_rate"]), xytext=(5, 4), textcoords="offset points")
    ax.axhline(0.5, color="black", lw=0.8)
    ax.set_xlabel("Share of won tosses where the team chose to field")
    ax.set_ylabel("Overall match win rate")
    ax.set_title("Fielding-first habit vs team success (size = matches)")
    return _save(fig, name)


def venue_chasing(venues: pd.DataFrame, name="05_venue_chasing"):
    v = venues.sort_values("chasing_win_rate")
    fig, ax = plt.subplots(figsize=(8, 5.5))
    y = np.arange(len(v))
    ax.errorbar(v["chasing_win_rate"], y,
                xerr=[v["chasing_win_rate"] - v["chase_ci_low"], v["chase_ci_high"] - v["chasing_win_rate"]],
                fmt="o", color=BLUE, ecolor=GREY, capsize=3)
    ax.axvline(0.5, color="black", lw=0.8)
    ax.set_yticks(y, [f"{n.split(',')[0][:34]} ({m})" for n, m in zip(v.index, v["matches"])])
    ax.set_xlabel("Chasing team's win rate (95% CI)")
    ax.set_title("Venues (30+ matches): most intervals overlap 50%")
    return _save(fig, name)


def margins(df: pd.DataFrame, name="06_win_margins"):
    a = df[df["is_analysis"]]
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.6))
    axes[0].hist(a.loc[a["win_by_runs"] > 0, "win_by_runs"], bins=30, color=ORANGE)
    axes[0].set_title("Batting-first wins: margin in runs")
    axes[0].set_xlabel("Runs")
    axes[1].hist(a.loc[a["win_by_wickets"] > 0, "win_by_wickets"], bins=np.arange(0.5, 11), color=BLUE)
    axes[1].set_title("Chasing wins: margin in wickets")
    axes[1].set_xlabel("Wickets")
    for ax in axes:
        ax.set_ylabel("Matches")
    return _save(fig, name)


def strength_persistence(w: pd.DataFrame, persistence: pd.DataFrame, name="07_strength_persistence"):
    fig, axes = plt.subplots(1, 2, figsize=(9.5, 4), sharex=True, sharey=True)
    for ax, (period, g), c in zip(axes, w.groupby("period"), [BLUE, ORANGE]):
        ax.scatter(g["prev_win_rate"], g["win_rate"], color=c, alpha=0.6)
        k = np.polyfit(g["prev_win_rate"], g["win_rate"], 1)
        xs = np.linspace(0.1, 0.9, 10)
        ax.plot(xs, np.polyval(k, xs), color="black", lw=1)
        r = persistence.loc[period]
        ax.set_title(f"{period}: r = {r['r']:+.2f} (95% CI {r['ci_low']:+.2f} to {r['ci_high']:+.2f})", fontsize=10)
        ax.set_xlabel("Win rate, previous season")
    axes[0].set_ylabel("Win rate, this season")
    fig.suptitle("A team's previous season barely predicts its next one", y=1.03)
    return _save(fig, name)


def elo_over_time(hist: pd.DataFrame, name="08_elo_ratings"):
    fig, ax = plt.subplots(figsize=(10, 4.5))
    for team, g in hist.groupby("team"):
        if g["season"].max() < 2025:
            continue
        ax.plot(g["date"], g["elo"], lw=1.1, label=config.TEAM_SHORT.get(team, team))
    ax.axhline(config.ELO_START, color="black", lw=0.8)
    ax.set_ylabel("Elo rating")
    ax.set_title("Team strength (Elo) of the current ten franchises")
    ax.legend(ncol=5, frameon=False, fontsize=8, loc="lower left")
    return _save(fig, name)


def feature_correlations(feat: pd.DataFrame, cols, name="09_feature_correlations"):
    a = feat[feat["is_analysis"]]
    c = a[cols + ["toss_winner_won"]].corr()
    fig, ax = plt.subplots(figsize=(7, 5.6))
    im = ax.imshow(c, cmap="RdBu_r", vmin=-1, vmax=1)
    ax.set_xticks(range(len(c)), c.columns, rotation=45, ha="right")
    ax.set_yticks(range(len(c)), c.columns)
    for i in range(len(c)):
        for j in range(len(c)):
            ax.text(j, i, f"{c.iat[i, j]:.2f}", ha="center", va="center", fontsize=8)
    fig.colorbar(im, ax=ax, shrink=0.8)
    ax.set_title("Correlation of pre-match features")
    ax.grid(False)
    return _save(fig, name)


def permutation_null(perm: dict, name="10_permutation_test"):
    fig, ax = plt.subplots(figsize=(7, 3.8))
    ax.hist(perm["null"], bins=50, color=GREY)
    ax.axvline(perm["observed_diff"], color=BLUE, lw=2, label=f"Observed: {perm['observed_diff']:+.3f}")
    ax.axvline(-perm["observed_diff"], color=BLUE, lw=1, ls="--")
    ax.set_xlabel("Win-rate gap (field - bat) after shuffling decisions")
    ax.set_ylabel("Shuffles")
    ax.set_title(f"Permutation test, 2008-{config.LAST_ANALYSIS_SEASON}: p = {perm['p_value']:.3f}")
    ax.legend(frameon=False)
    return _save(fig, name)


def odds_ratios(coefs: pd.DataFrame, name="11_odds_ratios"):
    c = coefs.loc[[i for i in coefs.index if i != "const" and not i.startswith("s_")]].iloc[::-1]
    fig, ax = plt.subplots(figsize=(7, 3.8))
    y = np.arange(len(c))
    for yi, (_, r) in zip(y, c.iterrows()):
        color = BLUE if r["p_value"] < config.ALPHA else GREY
        ax.errorbar(r["odds_ratio"], yi, xerr=[[r["odds_ratio"] - r["or_ci_low"]], [r["or_ci_high"] - r["odds_ratio"]]],
                    fmt="o", color=color, ecolor=color, capsize=4)
    ax.axvline(1, color="black", lw=0.8)
    ax.set_xscale("log")
    labels = {"chose_field": "Chose to field", "elo_diff": "Elo gap (+100)", "form_diff": "Form gap",
              "h2h_a": "Head-to-head", "home_diff": "Home advantage", "venue_chase_rate": "Venue chase rate"}
    ax.set_yticks(y, [labels.get(i, i) for i in c.index])
    _plain_log_axis(ax, (0.05, 0.1, 0.25, 0.5, 1, 2, 4, 8))
    ax.set_xlabel("Odds ratio for the toss winner winning (95% CI, log scale)")
    ax.set_title(f"Controlled logistic regression, 2008-{config.LAST_ANALYSIS_SEASON} (blue = p < 0.05)")
    return _save(fig, name)


def decision_or_by_era(by_era: pd.DataFrame, name="12_decision_effect_by_era"):
    fig, ax = plt.subplots(figsize=(7, 3))
    y = np.arange(len(by_era))[::-1]
    for yi, (era, r), c in zip(y, by_era.iterrows(), ERA_COLORS):
        ax.errorbar(r["field_or"], yi, xerr=[[r["field_or"] - r["or_ci_low"]], [r["or_ci_high"] - r["field_or"]]],
                    fmt="o", color=c, ecolor=c, capsize=4)
        ax.text(r["or_ci_high"] * 1.05, yi, f"OR {r['field_or']:.2f}, p = {r['p_value']:.3f}", va="center", fontsize=8)
    ax.axvline(1, color="black", lw=0.8)
    ax.set_xscale("log")
    ax.set_yticks(y, [f"{e} (n={int(n)})" for e, n in zip(by_era.index, by_era["matches"])])
    _plain_log_axis(ax)
    ax.set_xlabel("Odds ratio for choosing to field (controlled, 95% CI, log scale)")
    ax.set_title("Effect of fielding first, by era")
    return _save(fig, name)


def model_comparison(by_period: pd.DataFrame, name="13_model_comparison"):
    periods = list(dict.fromkeys(by_period.columns.get_level_values(0)))
    models = list(by_period.index)
    fig, axes = plt.subplots(1, 2, figsize=(11, 4), sharey=True)
    y = np.arange(len(models))[::-1]
    for ax, metric, ref, lim, label in [(axes[0], "log_loss", np.log(2), (0.67, 0.72), "Log loss (lower is better)"),
                                        (axes[1], "auc", 0.5, (0.42, 0.62), "ROC AUC (higher is better)")]:
        for j, (p, c) in enumerate(zip(periods, [BLUE, ORANGE])):
            ax.barh(y + (0.5 - j) * 0.38, by_period[(p, metric)], 0.38, color=c, label=f"Test seasons {p}")
        ax.axvline(ref, color="black", lw=0.8, ls="--")
        ax.set_xlim(*lim)
        ax.set_xlabel(label + "; dashed = coin flip")
    axes[0].set_yticks(y, models)
    axes[0].legend(frameon=False, fontsize=9, loc="upper center", bbox_to_anchor=(1.05, 1.12), ncol=2)
    fig.suptitle("Walk-forward results: the small pre-2018 edge does not survive into 2018-2025", y=1.06)
    return _save(fig, name)


def calibration(preds: pd.DataFrame, models, name="14_calibration"):
    fig, ax = plt.subplots(figsize=(5, 5))
    for m, color in zip(models, [BLUE, ORANGE, GREY]):
        t, p = calibration_curve(preds["toss_winner_won"], preds[m], n_bins=6, strategy="quantile")
        ax.plot(p, t, "o-", color=color, label=m)
    ax.plot([0.2, 0.8], [0.2, 0.8], "k--", lw=0.8)
    ax.set_xlim(0.2, 0.8)
    ax.set_ylim(0.2, 0.8)
    ax.set_xlabel("Predicted win probability")
    ax.set_ylabel("Observed win rate")
    ax.set_title("Calibration (walk-forward predictions)")
    ax.legend(frameon=False, fontsize=8)
    return _save(fig, name)


def original_audit(audit: dict, name="15_original_model_audit"):
    rs, ts = audit["random_split"], audit["time_split_2016_17"]
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.6), sharey=True)
    axes[0].bar(["Majority class", "Original LR"], [rs["majority_baseline"], rs["lr_accuracy"]], color=[GREY, BLUE])
    axes[0].set_title("Random 80/20 split (original)")
    axes[1].bar(["Always 'field'", "Original LR"], [ts["always_field_baseline"], ts["lr_accuracy"]],
                color=[GREY, ORANGE])
    axes[1].set_title("Train <=2015, test 2016-17")
    for ax in axes:
        ax.set_ylim(0, 1)
        for p in ax.patches:
            ax.text(p.get_x() + p.get_width() / 2, p.get_height() + 0.02, f"{p.get_height():.1%}", ha="center")
    axes[0].set_ylabel("Accuracy predicting bat/field")
    fig.suptitle("Original coursework model vs simple baselines", y=1.02)
    return _save(fig, name)
