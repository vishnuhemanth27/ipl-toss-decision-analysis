"""Leakage-free pre-match features.

Every feature for a match is computed from matches played *before* it. The same
`LeagueState` object is replayed match by match to build the training table and,
after the last match, to score a hypothetical new match in `recommend.py`.
"""
from collections import defaultdict, deque

import numpy as np
import pandas as pd

from . import config

MODEL_FEATURES = ["chose_field", "elo_diff", "form_diff", "h2h_a", "home_diff", "venue_chase_rate"]


class LeagueState:
    def __init__(self):
        self.rating: dict[str, float] = {}
        self.season = None
        self.recent = defaultdict(lambda: deque(maxlen=config.FORM_WINDOW))
        self.h2h = defaultdict(lambda: [0, 0])     # (team, opp) -> [wins, games]
        self.venue = defaultdict(lambda: [0, 0])   # venue -> [chasing wins, games]
        self.league_chase = [0, 0]

    # -- season boundary -------------------------------------------------
    def start_season(self, season: int) -> None:
        if season != self.season:
            c, s0 = config.ELO_SEASON_CARRY, config.ELO_START
            self.rating = {t: s0 + c * (r - s0) for t, r in self.rating.items()}
            self.season = season

    # -- features --------------------------------------------------------
    def elo(self, team: str) -> float:
        return self.rating.get(team, config.ELO_START)

    def form(self, team: str) -> float:
        r = self.recent[team]
        return (sum(r) + 1) / (len(r) + 2)  # shrunk toward 0.5 when few matches

    def venue_chase_rate(self, venue: str) -> float:
        lw, lg = self.league_chase
        league = (lw + 1) / (lg + 2)
        vw, vg = self.venue[venue]
        m = config.VENUE_PRIOR_STRENGTH
        return (vw + m * league) / (vg + m)

    def features(self, team: str, opp: str, venue: str, city: str, season: int) -> dict:
        w, g = self.h2h[(team, opp)]
        home = lambda t: int(config.is_home(t, city, season))
        return {
            "elo_a": self.elo(team),
            "elo_b": self.elo(opp),
            "elo_diff": self.elo(team) - self.elo(opp),
            "form_diff": self.form(team) - self.form(opp),
            "h2h_a": (w + 1) / (g + 2),
            "home_diff": home(team) - home(opp),
            "venue_chase_rate": self.venue_chase_rate(venue),
            "venue_prior_matches": self.venue[venue][1],
        }

    # -- update after the result is known ----------------------------------
    def update(self, team: str, opp: str, venue: str, winner, bat_second: str) -> None:
        if not isinstance(winner, str):  # washout: nothing to learn
            return
        a_won = int(winner == team)
        ra, rb = self.elo(team), self.elo(opp)
        expected = 1.0 / (1.0 + 10 ** ((rb - ra) / 400))
        delta = config.ELO_K * (a_won - expected)
        self.rating[team], self.rating[opp] = ra + delta, rb - delta
        self.recent[team].append(a_won)
        self.recent[opp].append(1 - a_won)
        self.h2h[(team, opp)][0] += a_won
        self.h2h[(team, opp)][1] += 1
        self.h2h[(opp, team)][0] += 1 - a_won
        self.h2h[(opp, team)][1] += 1
        chase_won = int(winner == bat_second)
        self.venue[venue][0] += chase_won
        self.venue[venue][1] += 1
        self.league_chase[0] += chase_won
        self.league_chase[1] += 1


class PlayerRatings:
    """Per-player batting and bowling rates from past deliveries, shrunk toward the league rate.

    A team's rating for a match uses that match's playing XI (known at the toss):
      batting  = mean runs-per-ball of its 7 most-used batters
      bowling  = mean runs-conceded-per-ball of its 5 most-used bowlers (higher = worse)
    """

    def __init__(self):
        self.bat = defaultdict(lambda: np.zeros(2))   # player -> [balls faced, runs]
        self.bowl = defaultdict(lambda: np.zeros(2))  # player -> [balls bowled, runs conceded]
        self.league_bat = np.zeros(2)
        self.league_bowl = np.zeros(2)
        self.season = None

    def start_season(self, season: int) -> None:
        if season != self.season and self.season is not None:
            d = config.PLAYER_SEASON_DECAY
            for table in (self.bat, self.bowl):
                for v in table.values():
                    v *= d
            self.league_bat *= d
            self.league_bowl *= d
        self.season = season

    @staticmethod
    def _rate(v, league, k=config.PLAYER_PRIOR_BALLS):
        prior = league[1] / league[0] if league[0] else 1.25
        return (v[1] + k * prior) / (v[0] + k)

    def team(self, players: list[str]) -> tuple[float, float]:
        batters = sorted(players, key=lambda p: -self.bat[p][0] if p in self.bat else 0)[:config.XI_TOP_BATTERS]
        bowlers = sorted(players, key=lambda p: -self.bowl[p][0] if p in self.bowl else 0)[:config.XI_TOP_BOWLERS]
        bat = np.mean([self._rate(self.bat[p], self.league_bat) if p in self.bat else self._rate(np.zeros(2), self.league_bat)
                       for p in batters])
        bowl = np.mean([self._rate(self.bowl[p], self.league_bowl) if p in self.bowl else self._rate(np.zeros(2), self.league_bowl)
                        for p in bowlers])
        return float(bat), float(bowl)

    def features(self, xi_a: list[str], xi_b: list[str]) -> dict:
        bat_a, bowl_a = self.team(xi_a)
        bat_b, bowl_b = self.team(xi_b)
        # expected runs per 20 overs: A batting vs B's attack, minus B batting vs A's attack
        return {"xi_bat_a": bat_a, "xi_bowl_a": bowl_a, "xi_bat_b": bat_b, "xi_bowl_b": bowl_b,
                "xi_margin": 60 * ((bat_a + bowl_b) - (bat_b + bowl_a))}

    def update(self, rows: pd.DataFrame) -> None:
        for r in rows.itertuples(index=False):
            if r.balls_faced:
                self.bat[r.player] += (r.balls_faced, r.runs_scored)
                self.league_bat += (r.balls_faced, r.runs_scored)
            if r.balls_bowled:
                self.bowl[r.player] += (r.balls_bowled, r.runs_conceded)
                self.league_bowl += (r.balls_bowled, r.runs_conceded)


def load_players(path=config.DATA_PLAYERS) -> pd.DataFrame:
    p = pd.read_csv(path)
    p["team"] = p["team"].replace(config.TEAM_ALIASES)
    return p


def build_features(df: pd.DataFrame, players: pd.DataFrame | None = None
                   ) -> tuple[pd.DataFrame, LeagueState]:
    """Return `df` with pre-match features (toss winner = team A) and the final league state.

    `players` = player-match table (default: load from data/raw); its XI-based features are added
    when available. The returned state carries the player ratings as `state.players`.
    """
    if players is None and config.DATA_PLAYERS.exists():
        players = load_players()
    by_match = {k: g for k, g in players.groupby("id")} if players is not None else {}
    state = LeagueState()
    state.players = PlayerRatings()
    rows = []
    for r in df.itertuples(index=False):
        state.start_season(r.season)
        state.players.start_season(r.season)
        row = {"id": r.id, **state.features(r.toss_winner, r.opponent, r.venue, r.city, r.season)}
        mp = by_match.get(r.id)
        if mp is not None:
            xi = {t: g["player"].tolist() for t, g in mp.groupby("team")}
            row.update(state.players.features(xi.get(r.toss_winner, []), xi.get(r.opponent, [])))
            state.players.update(mp)
        rows.append(row)
        state.update(r.toss_winner, r.opponent, r.venue, r.winner, r.bat_second)
    out = df.merge(pd.DataFrame(rows), on="id", how="left", validate="one_to_one")
    out["venue_edge_for_choice"] = np.where(
        out["chose_field"] == 1, out["venue_chase_rate"], 1 - out["venue_chase_rate"])
    return out, state


def elo_history(df: pd.DataFrame) -> pd.DataFrame:
    """Long table of each team's rating after every match (for plotting)."""
    state = LeagueState()
    rows = []
    for r in df.itertuples(index=False):
        state.start_season(r.season)
        state.update(r.toss_winner, r.opponent, r.venue, r.winner, r.bat_second)
        for t in (r.toss_winner, r.opponent):
            rows.append({"date": r.date, "season": r.season, "team": t, "elo": state.elo(t)})
    return pd.DataFrame(rows)
