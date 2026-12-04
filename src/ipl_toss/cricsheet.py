"""Build the match-level table from Cricsheet's IPL ball-by-ball archive.

    python -m ipl_toss.cricsheet            # download (if missing) + write data/raw/ipl_matches_cricsheet.csv

Source: https://cricsheet.org/downloads/ipl_json.zip (data licensed under ODC-By 1.0, see LICENSE.txt in the zip).
The zip is read in memory and never extracted. Names are written exactly as Cricsheet gives them;
`data.clean` does all renaming.
"""
import json
import urllib.request
import zipfile
from pathlib import Path

import pandas as pd

from . import config

URL = "https://cricsheet.org/downloads/ipl_json.zip"


def download(dest: Path = config.CRICSHEET_ZIP, url: str = URL, force: bool = False) -> Path:
    dest.parent.mkdir(parents=True, exist_ok=True)
    if force or not dest.exists():
        req = urllib.request.Request(url, headers={"User-Agent": "ipl-toss-analysis/1.0"})
        with urllib.request.urlopen(req, timeout=120) as r:
            dest.write_bytes(r.read())
    return dest


def _innings_runs(innings: dict) -> int:
    return sum(d["runs"]["total"] for over in innings.get("overs", []) for d in over["deliveries"])


def parse_match(match_id: str, doc: dict) -> dict:
    info = doc["info"]
    out = info["outcome"]
    t1, t2 = info["teams"]
    result = out.get("result", "normal")            # normal | tie | no result
    winner = out.get("winner") or out.get("eliminator")  # ties: super-over winner
    by = out.get("by", {})
    regular = [i for i in doc.get("innings", []) if not i.get("super_over")]
    first = regular[0] if regular else {}
    second = regular[1] if len(regular) > 1 else {}
    umpires = info.get("officials", {}).get("umpires", [])
    return {
        "id": int(match_id),
        "season": int(info["dates"][0][:4]),          # Cricsheet labels some seasons '2007/08', '2020/21'
        "date": info["dates"][0],
        "city": info.get("city"),
        "venue": info["venue"],
        "stage": info.get("event", {}).get("stage", "League"),
        "team1": t1,
        "team2": t2,
        "toss_winner": info["toss"]["winner"],
        "toss_decision": info["toss"]["decision"],
        "result": result,
        "dl_applied": int(out.get("method") == "D/L"),
        "winner": winner,
        "win_by_runs": by.get("runs", 0),
        "win_by_wickets": by.get("wickets", 0),
        "bat_first_team": first.get("team"),
        "first_innings_runs": _innings_runs(first) if first else None,
        "second_innings_runs": _innings_runs(second) if second else None,
        "player_of_match": (info.get("player_of_match") or [None])[0],
        "umpire1": umpires[0] if umpires else None,
        "umpire2": umpires[1] if len(umpires) > 1 else None,
    }


NOT_BOWLER_WICKETS = {"run out", "retired hurt", "retired out", "obstructing the field"}


def parse_player_stats(match_id: str, doc: dict) -> list[dict]:
    """One row per player per match: everyone in the listed squad (the playing XI, plus the
    Impact Player substitute from 2023), with batting and bowling totals from regular innings."""
    info = doc["info"]
    stats = {}
    for team, players in info["players"].items():
        for p in players:
            stats[p] = {"id": int(match_id), "team": team, "player": p, "balls_faced": 0, "runs_scored": 0,
                        "dismissed": 0, "balls_bowled": 0, "runs_conceded": 0, "wickets": 0}
    for inn in doc.get("innings", []):
        if inn.get("super_over"):
            continue
        for over in inn.get("overs", []):
            for d in over["deliveries"]:
                extras = d.get("extras", {})
                bat, bowl = stats.get(d["batter"]), stats.get(d["bowler"])
                if bat is not None and "wides" not in extras:
                    bat["balls_faced"] += 1
                    bat["runs_scored"] += d["runs"]["batter"]
                if bowl is not None:
                    bowl["runs_conceded"] += d["runs"]["batter"] + extras.get("wides", 0) + extras.get("noballs", 0)
                    if "wides" not in extras and "noballs" not in extras:
                        bowl["balls_bowled"] += 1
                for w in d.get("wickets", []):
                    if w["player_out"] in stats:
                        stats[w["player_out"]]["dismissed"] += 1
                    if bowl is not None and w["kind"] not in NOT_BOWLER_WICKETS:
                        bowl["wickets"] += 1
    return list(stats.values())


def extract(zip_path: Path = config.CRICSHEET_ZIP) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return (match table, player-match table)."""
    rows, players = [], []
    with zipfile.ZipFile(zip_path) as z:
        for name in z.namelist():
            if name.endswith(".json") and "/" not in name:
                doc = json.loads(z.read(name))
                rows.append(parse_match(name[:-5], doc))
                players.extend(parse_player_stats(name[:-5], doc))
    matches = pd.DataFrame(rows).sort_values(["date", "id"]).reset_index(drop=True)
    return matches, pd.DataFrame(players)


def extract_matches(zip_path: Path = config.CRICSHEET_ZIP) -> pd.DataFrame:
    return extract(zip_path)[0]


def parse_ball_states(match_id: str, doc: dict) -> list[dict]:
    """Match state before the first ball and after every delivery of both regular innings.

    Columns: id, innings (1/2), batting_team, delivery (sequence no.), legal_balls, runs, wickets,
    ball_runs, ball_wicket, target_runs, target_overs (2nd innings only).
    """
    rows = []
    regular = [i for i in doc.get("innings", []) if not i.get("super_over")]
    for n, inn in enumerate(regular[:2], start=1):
        tgt = inn.get("target", {})
        base = {"id": int(match_id), "innings": n, "batting_team": inn["team"],
                "target_runs": tgt.get("runs"), "target_overs": tgt.get("overs")}
        legal = runs = wkts = seq = 0
        rows.append({**base, "delivery": 0, "legal_balls": 0, "runs": 0, "wickets": 0,
                     "ball_runs": 0, "ball_wicket": 0})
        for over in inn.get("overs", []):
            for d in over["deliveries"]:
                seq += 1
                extras = d.get("extras", {})
                if "wides" not in extras and "noballs" not in extras:
                    legal += 1
                r = d["runs"]["total"]
                w = sum(1 for x in d.get("wickets", []) if x["kind"] != "retired hurt")
                runs += r
                wkts += w
                rows.append({**base, "delivery": seq, "legal_balls": legal, "runs": runs, "wickets": wkts,
                             "ball_runs": r, "ball_wicket": w})
    return rows


def extract_ball_states(zip_path: Path = config.CRICSHEET_ZIP) -> pd.DataFrame:
    rows = []
    with zipfile.ZipFile(zip_path) as z:
        for name in z.namelist():
            if name.endswith(".json") and "/" not in name:
                rows.extend(parse_ball_states(name[:-5], json.loads(z.read(name))))
    return pd.DataFrame(rows)


def cross_check(kaggle: pd.DataFrame, cricsheet: pd.DataFrame) -> dict:
    """Agreement between the Kaggle file and Cricsheet on overlapping seasons (2008-2017).

    Matches are paired on (date, unordered pair of teams) after team-name cleaning.
    """
    alias = config.TEAM_ALIASES

    def keyed(d):
        d = d.copy()
        for c in ["team1", "team2", "toss_winner", "winner"]:
            d[c] = d[c].replace(alias)
        d["key"] = pd.to_datetime(d["date"]).dt.strftime("%Y-%m-%d") + "|" + \
            d[["team1", "team2"]].apply(lambda r: "|".join(sorted(r)), axis=1)
        return d.set_index("key")

    k = keyed(kaggle)
    c = keyed(cricsheet[cricsheet["season"] <= kaggle["season"].max()])
    both = k.join(c, how="inner", lsuffix="_k", rsuffix="_c")
    agree = lambda col: float((both[f"{col}_k"].fillna("-") == both[f"{col}_c"].fillna("-")).mean())
    return {"kaggle_rows": len(k), "cricsheet_rows": len(c), "paired": len(both),
            "toss_winner_agreement": agree("toss_winner"), "toss_decision_agreement": agree("toss_decision"),
            "winner_agreement": agree("winner")}


def main():
    zp = download()
    df, players = extract(zp)
    config.DATA_RAW.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(config.DATA_RAW, index=False)
    players.to_csv(config.DATA_PLAYERS, index=False)
    print(f"wrote {len(df)} matches ({df['season'].min()}-{df['season'].max()}) to {config.DATA_RAW}")
    print(f"wrote {len(players)} player-match rows to {config.DATA_PLAYERS}")


if __name__ == "__main__":
    main()
