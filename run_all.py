"""Reproduce every table, figure and number in the README with one command:

    python run_all.py              # pipeline only (about 2 minutes)
    python run_all.py --download   # first fetch Cricsheet data and rebuild data/raw/*.csv
    python run_all.py --notebooks  # also re-execute the three notebooks in place
"""
import argparse
import json
import subprocess
import sys
import warnings
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "src"))
warnings.filterwarnings("ignore", category=FutureWarning)

from ipl_toss import audit, config, cricsheet, data, eda, features, modeling, plots  # noqa: E402
from ipl_toss import stats_tests as st  # noqa: E402

FEATURE_COLS = ["chose_field", "elo_diff", "form_diff", "h2h_a", "home_diff", "venue_chase_rate", "xi_margin"]


def _jsonable(o):
    if isinstance(o, dict):
        return {str(k): _jsonable(v) for k, v in o.items() if k not in ("null", "coefficients")}
    if isinstance(o, (list, tuple)):
        return [_jsonable(v) for v in o]
    if hasattr(o, "item"):
        return o.item()
    return o


def main(download: bool = False, run_notebooks: bool = False) -> dict:
    if download or not config.DATA_RAW.exists():
        cricsheet.main()
    raw = data.load_raw()
    df = data.clean(raw)                                   # 2008 .. LAST_ANALYSIS_SEASON
    config.DATA_PROCESSED.mkdir(parents=True, exist_ok=True)

    # 1. Data understanding + EDA
    season = eda.season_summary(df)
    teams = eda.team_table(df)
    venues = eda.venue_table(df)
    w = eda.team_season_win_rates(df)
    persistence = eda.strength_persistence(df)
    plots.season_trends(season)
    plots.scoring_trend(eda.scoring_by_season(df))
    plots.decision_by_era(eda.decision_by_era(df))
    plots.team_toss_behaviour(teams)
    plots.venue_chasing(venues)
    plots.margins(df)
    plots.strength_persistence(w, persistence)

    # 2. Features
    feat, _ = features.build_features(df)
    feat.to_csv(config.DATA_PROCESSED / "matches_with_features.csv", index=False)
    plots.elo_over_time(features.elo_history(df))
    plots.feature_correlations(feat, FEATURE_COLS)

    # 3. Hypothesis tests
    perm = st.test_decision_permutation(df)
    controlled = st.test_decision_with_controls(feat)
    by_era = st.decision_effect_by_era(feat)
    tests = {
        "toss_advantage": st.test_toss_advantage(df),
        "chasing_advantage": st.test_chasing_advantage(df),
        "decision_chi2": st.test_decision_chi2(df),
        "decision_permutation": perm,
        "decision_cmh_by_season": st.test_cmh_by_season(df),
        "decision_with_controls": controlled,
        "impact_era_interaction": st.test_impact_era_interaction(feat),
    }
    chi2_by_era = {era: st.test_decision_chi2(g) for era, g in df.groupby("era", sort=False)}
    by_venue = st.test_by_venue(df)
    plots.permutation_null(perm)
    plots.odds_ratios(controlled["coefficients"])
    plots.decision_or_by_era(by_era)

    # 4. Modelling (walk-forward by season, 2011 .. LAST_ANALYSIS_SEASON)
    preds = modeling.walk_forward(feat)
    names = list(modeling.model_specs())
    scores = modeling.score(preds, names)
    by_period = modeling.score_by_period(preds, names)
    preds.to_csv(config.DATA_PROCESSED / "walk_forward_predictions.csv", index=False)
    plots.model_comparison(by_period)
    plots.calibration(preds, [modeling.FINAL_MODEL, "Logistic (7 features)", "Gradient boosting"])
    boot = {n: modeling.paired_bootstrap(preds, n, "Base rate") for n in names[1:]}
    late = preds[preds["season"] > 2017].reset_index(drop=True)
    boot_late = {n: modeling.paired_bootstrap(late, n, "Base rate") for n in names[1:]}
    ok = lambda m: (preds[m] >= 0.5) == preds["toss_winner_won"]
    mcnemar = st.mcnemar_exact(ok(modeling.FINAL_MODEL), ok("Gradient boosting"))

    # 5. Final, one-time check on the held-out season
    df_all = data.clean(raw, last_season=config.HOLDOUT_SEASON)
    feat_all, _ = features.build_features(df_all)
    hold = modeling.holdout(feat_all)
    hold_scores = modeling.score(hold, names)
    hold_boot = {n: modeling.paired_bootstrap(hold, n, "Base rate") for n in names[1:]}
    hold_df = df_all[df_all["season"] == config.HOLDOUT_SEASON]
    hold_desc = {"matches": int(hold_df["is_analysis"].sum()),
                 "field_share": float(hold_df["chose_field"].mean()),
                 "decision": st.test_decision_chi2(hold_df),
                 "chasing": st.test_chasing_advantage(hold_df),
                 "avg_first_innings": float(hold_df.loc[hold_df["is_analysis"] & (hold_df["dl_applied"] == 0),
                                                        "first_innings_runs"].mean())}

    # 6. Audit of the original coursework model (Kaggle data, 2008-2017)
    orig = audit.audit_original(data.load_kaggle())
    plots.original_audit(orig)

    results = {
        "data_quality": data.quality_report(raw),
        "kaggle_cross_check": cricsheet.cross_check(data.load_kaggle(), raw),
        "era_summary": eda.era_summary(df).to_dict(orient="index"),
        "strength_persistence": persistence.to_dict(orient="index"),
        "tests": tests,
        "decision_chi2_by_era": chi2_by_era,
        "decision_effect_by_era": by_era.to_dict(orient="index"),
        "venue_tests": by_venue.to_dict(orient="records"),
        "controlled_coefficients": controlled["coefficients"].round(4).to_dict(orient="index"),
        "model_scores": scores.round(4).to_dict(orient="index"),
        "model_scores_by_period": {f"{p}|{m}": v for (p, m), v in by_period.round(4).to_dict().items()},
        "test_matches": len(preds),
        "bootstrap_vs_base_rate": boot,
        "bootstrap_vs_base_rate_2018_on": boot_late,
        "mcnemar_final_vs_gbm": mcnemar,
        "holdout_season": config.HOLDOUT_SEASON,
        "holdout_scores": hold_scores.round(4).to_dict(orient="index"),
        "holdout_description": hold_desc,
        "holdout_bootstrap_vs_base_rate": hold_boot,
        "original_model_audit": orig,
    }
    (config.REPORTS / "results.json").write_text(json.dumps(_jsonable(results), indent=2))
    _print_summary(results, scores, by_period, hold_scores, by_era)

    # 7. Live (ball-by-ball) win probability
    results["winprob"] = run_winprob()

    if run_notebooks:
        for nb in sorted((ROOT / "notebooks").glob("*.ipynb")):
            print(f"executing {nb.name} ...")
            subprocess.run([sys.executable, "-m", "jupyter", "nbconvert", "--to", "notebook", "--execute",
                            "--inplace", str(nb)], check=True, cwd=nb.parent)
    return results


def run_winprob() -> dict:
    from ipl_toss import winprob as wp
    r = wp.run()
    labels = wp.LABELS
    plots.wp_model_comparison({k: r[k]["scores_by_phase"] for k in (1, 2)})
    plots.wp_calibration(r["preds"], [wp.FINAL, "XGBoost (match state)", "XGBoost (raw runs, no par scaling)"])
    plots.wp_shap_importance({k: r[k]["shap_state"] for k in (1, 2)})
    plots.wp_shap_beeswarm(r[2]["shap_values"], r[2]["shap_X"], labels)
    plots.wp_shap_vs_permutation(r[1]["shap_context_model"], r[1]["permutation_context_model"],
                                 "First innings, XGBoost with pre-match context", name="20_wp_shap_vs_permutation_inn1")
    plots.wp_shap_vs_permutation(r[2]["shap_context_model"], r[2]["permutation_context_model"],
                                 "Chase, XGBoost with pre-match context", name="20_wp_shap_vs_permutation_chase")
    plots.wp_importance_by_phase({k: r[k]["shap_by_phase"] for k in (1, 2)}, labels)
    par = round(float(r["finals"].loc[2025, "league_par"]))   # league par going into the 2025 final
    m, cols = r[2]["final_model_2025"]
    plots.wp_chase_surface({w: wp.chase_surface(m, cols, par, w) for w in (8, 5, 2)}, par)
    for season, key in ((2025, "curve_2025_final"), (config.HOLDOUT_SEASON, "curve_2026_final")):
        f = r["finals"].loc[season]
        short = lambda t: config.TEAM_SHORT.get(t, t)
        info = {"bat_first": f["bat_first"], "winner": f["winner"],
                "title": f"IPL {season} final: {short(f['bat_first'])} {int(f['first_innings_runs'])} vs "
                         f"{short(f['bat_second'])}, won by {short(f['winner'])}"
                         + (" (holdout season)" if season == config.HOLDOUT_SEASON else " (test season)")}
        plots.wp_match_curve(r[key], info, name=f"23_wp_{season}_final")

    summary = {"states": r["states"], "finals": r["finals"][["id", "bat_first", "bat_second", "winner"]].to_dict(orient="index")}
    for k in (1, 2):
        summary[f"innings_{k}"] = {
            "test_matches": r[k]["test_matches"], "holdout_matches": r[k]["holdout_matches"],
            "test_scores": r[k]["scores"].round(4).to_dict(orient="index"),
            "test_log_loss_by_phase": {f"{ph}|{m}": v for (ph, m), v in
                                       r[k]["scores_by_phase"]["log_loss"].round(4).to_dict().items()},
            "bootstrap_vs_final": r[k]["bootstrap_vs_final"],
            "holdout_scores": r[k]["holdout_scores"].round(4).to_dict(orient="index"),
            "shap_state_share": r[k]["shap_state"]["share"].round(4).to_dict(),
            "shap_by_phase": r[k]["shap_by_phase"].round(4).to_dict(orient="index"),
            "shap_context_model_share": r[k]["shap_context_model"]["share"].round(4).to_dict(),
            "permutation_context_model": r[k]["permutation_context_model"]["log_loss_increase"].round(5).to_dict(),
        }
    (config.REPORTS / "winprob_results.json").write_text(json.dumps(_jsonable(summary), indent=2, default=str))
    print("\n=== Live win probability ===")
    for k in (1, 2):
        print(f"Innings {k}: test 2024-25 ({summary[f'innings_{k}']['test_matches']} matches)")
        print(r[k]["scores"].round(4).to_string())
        print(f"Holdout {config.HOLDOUT_SEASON}:")
        print(r[k]["holdout_scores"].round(4).to_string())
    return summary


def _print_summary(r, scores, by_period, hold_scores, by_era):
    t = r["tests"]
    print(f"\n=== Hypothesis tests, 2008-{config.LAST_ANALYSIS_SEASON} (alpha = 0.05) ===")
    print(f"Toss winner wins match:   {t['toss_advantage']['rate']:.1%}  p = {t['toss_advantage']['p_value']:.3f}")
    print(f"Chasing team wins:        {t['chasing_advantage']['rate']:.1%}  p = {t['chasing_advantage']['p_value']:.3f}")
    c = t["decision_chi2"]
    print(f"Field vs bat win rate:    {c['field_rate']:.1%} vs {c['bat_rate']:.1%}  "
          f"diff {c['diff']:+.1%} [{c['diff_ci'][0]:+.1%}, {c['diff_ci'][1]:+.1%}]  p = {c['p_value']:.3f}")
    print(f"Permutation test:         p = {t['decision_permutation']['p_value']:.3f}")
    print(f"Within-season (CMH):      OR = {t['decision_cmh_by_season']['mh_odds_ratio']:.2f}  "
          f"p = {t['decision_cmh_by_season']['p_value']:.3f}")
    w = t["decision_with_controls"]
    print(f"With controls (LR test):  OR = {w['field_or']:.2f} [{w['field_or_ci'][0]:.2f}, {w['field_or_ci'][1]:.2f}]"
          f"  p = {w['p_value']:.3f}")
    i = t["impact_era_interaction"]
    print(f"Impact-era interaction:   OR before {i['field_or_before_2023']:.2f}, from 2023 {i['field_or_from_2023']:.2f}, "
          f"ratio {i['ratio_of_ors']:.2f} [{i['ratio_ci'][0]:.2f}, {i['ratio_ci'][1]:.2f}]  p = {i['p_value']:.3f}")
    print("\nControlled decision effect by era:")
    print(by_era.round(3).to_string())
    print("\nTeam strength persistence (prev season -> this season win rate):")
    print(r["strength_persistence"])
    print(f"\n=== Walk-forward models ({r['test_matches']} test matches) ===")
    print(scores.round(4).to_string())
    print(by_period.round(4).to_string())
    print(f"\n=== Holdout season {config.HOLDOUT_SEASON} (evaluated once) ===")
    print(hold_scores.round(4).to_string())
    h = r["holdout_description"]
    print(f"field share {h['field_share']:.1%}; field {h['decision']['field_rate']:.1%} vs bat "
          f"{h['decision']['bat_rate']:.1%} (p = {h['decision']['p_value']:.3f}); chasing won "
          f"{h['chasing']['rate']:.1%}; avg first innings {h['avg_first_innings']:.1f}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--download", action="store_true", help="re-download Cricsheet data first")
    ap.add_argument("--notebooks", action="store_true", help="also re-execute notebooks/*.ipynb")
    a = ap.parse_args()
    main(a.download, a.notebooks)
