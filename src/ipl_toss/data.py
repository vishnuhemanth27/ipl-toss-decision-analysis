"""Load, validate and clean the IPL match table (built from Cricsheet by `cricsheet.py`)."""
import numpy as np
import pandas as pd

from . import config


def load_raw(path=config.DATA_RAW) -> pd.DataFrame:
    return pd.read_csv(path)


def load_kaggle(path=config.DATA_KAGGLE) -> pd.DataFrame:
    return pd.read_csv(path)


def quality_report(raw: pd.DataFrame) -> dict:
    """Facts about the raw table that the cleaning step has to handle."""
    teams = set(raw["team1"]) | set(raw["team2"])
    return {
        "rows": len(raw),
        "seasons": (int(raw["season"].min()), int(raw["season"].max())),
        "matches_per_season": raw["season"].value_counts().sort_index().to_dict(),
        "missing_by_column": {c: int(n) for c, n in raw.isna().sum().items() if n},
        "duplicate_ids": int(raw["id"].duplicated().sum()),
        "result_counts": raw["result"].value_counts().to_dict(),
        "dl_applied": int(raw["dl_applied"].sum()),
        "raw_team_names": len(teams),
        "team_names_renamed": sorted(t for t in teams if t in config.TEAM_ALIASES),
        "raw_venue_names": raw["venue"].nunique(),
        "venue_names_merged": sorted(v for v in set(raw["venue"]) if v in config.VENUE_ALIASES),
    }


def clean(raw: pd.DataFrame, last_season: int = config.LAST_ANALYSIS_SEASON) -> pd.DataFrame:
    """Return one row per match up to `last_season`, chronologically sorted, with derived toss columns.

    Derived columns (all from the toss winner's point of view):
      opponent, chose_field, bat_first, bat_second, toss_winner_won, chasing_team_won, era, is_analysis
    `is_analysis` marks matches with a normal result (no ties/super overs, no washouts);
    hypothesis tests and models use only these.
    """
    df = raw[raw["season"] <= last_season].copy()
    for col in ["team1", "team2", "toss_winner", "winner"] + (["bat_first_team"] if "bat_first_team" in df else []):
        df[col] = df[col].replace(config.TEAM_ALIASES)
    df["venue"] = df["venue"].replace(config.VENUE_ALIASES)
    df["city"] = df["city"].fillna(df["venue"].map(config.VENUE_CITY_FALLBACK)).replace(config.CITY_ALIASES)
    df["date"] = pd.to_datetime(df["date"])
    df = df.drop(columns=["umpire3"], errors="ignore")
    df = df.sort_values(["date", "id"]).reset_index(drop=True)

    _validate(df)

    tw = df["toss_winner"]
    df["opponent"] = np.where(tw == df["team1"], df["team2"], df["team1"])
    df["chose_field"] = (df["toss_decision"] == "field").astype(int)
    df["bat_first"] = np.where(df["chose_field"] == 1, df["opponent"], tw)
    df["bat_second"] = np.where(df["chose_field"] == 1, tw, df["opponent"])
    df["has_winner"] = df["winner"].notna()
    df["toss_winner_won"] = (tw == df["winner"]).astype(int)
    df["chasing_team_won"] = (df["winner"] == df["bat_second"]).astype(int)
    df["era"] = df["season"].map(config.era_of)
    df["is_analysis"] = df["result"].eq("normal")
    return df


def _validate(df: pd.DataFrame) -> None:
    assert df["id"].is_unique, "duplicate match ids"
    assert df["toss_decision"].isin(["bat", "field"]).all(), "unexpected toss_decision value"
    assert (df["toss_winner"].eq(df["team1"]) | df["toss_winner"].eq(df["team2"])).all(), \
        "toss winner is not one of the two teams"
    has_w = df["winner"].notna()
    assert (df.loc[has_w, "winner"].eq(df.loc[has_w, "team1"])
            | df.loc[has_w, "winner"].eq(df.loc[has_w, "team2"])).all(), "winner is not one of the two teams"
    assert df["city"].notna().all(), "missing city after fallback"
    if "bat_first_team" in df:  # toss decision must agree with who actually batted first
        ok = df["bat_first_team"].isna() | (
            (df["toss_decision"] == "bat") == (df["bat_first_team"] == df["toss_winner"]))
        assert ok.all(), f"{(~ok).sum()} matches where the toss decision contradicts the batting order"


def load_clean(path=config.DATA_RAW, last_season: int = config.LAST_ANALYSIS_SEASON) -> pd.DataFrame:
    return clean(load_raw(path), last_season)
