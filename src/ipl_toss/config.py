"""Project-wide paths and constants. Change values here, not inside the modules."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
CRICSHEET_ZIP = ROOT / "data" / "external" / "cricsheet" / "ipl_json.zip"   # downloaded, not committed
DATA_RAW = ROOT / "data" / "raw" / "ipl_matches_cricsheet.csv"             # built from the zip
DATA_PLAYERS = ROOT / "data" / "raw" / "ipl_player_match_stats.csv"         # built from the zip
DATA_KAGGLE =ROOT / "data" / "raw" / "kaggle_matches_2008_2017.csv"       # original coursework data
DATA_PROCESSED = ROOT / "data" / "processed"
REPORTS = ROOT / "reports"
FIGURES = REPORTS / "figures"

SEED = 42
ALPHA = 0.05

# Study period. The newest season is held back and used once, at the very end, as a final test.
FIRST_SEASON = 2008
LAST_ANALYSIS_SEASON = 2025
HOLDOUT_SEASON = 2026

# Eras used in the analysis
ERAS = [(2008, 2017, "2008-17"), (2018, 2022, "2018-22"), (2023, 2100, "2023+ (Impact Player)")]

# Elo team-strength rating
ELO_START = 1500.0
ELO_K = 20.0
ELO_SEASON_CARRY = 0.75  # at a new season, ratings shrink 25% back toward 1500

# Other pre-match features
FORM_WINDOW = 10          # last N matches for recent form
VENUE_PRIOR_STRENGTH = 10  # pseudo-matches used to shrink small venues toward the league chase rate

# Player ratings from ball-by-ball data (playing XIs are exchanged at the toss, so they are pre-decision info)
PLAYER_SEASON_DECAY = 0.6   # at a new season, past player stats are down-weighted by this factor
PLAYER_PRIOR_BALLS = 60     # shrink each player's rate toward the league rate by this many pseudo-balls
XI_TOP_BATTERS = 7
XI_TOP_BOWLERS = 5

# Walk-forward evaluation: train on all seasons before s, test on season s
FIRST_TEST_SEASON = 2011

# --- Cleaning maps --------------------------------------------------------
# Renamed franchises are merged so their ratings and history carry over.
# Deccan Chargers -> Sunrisers and Gujarat Lions -> Gujarat Titans are different franchises and stay separate.
TEAM_ALIASES = {
    "Rising Pune Supergiants": "Rising Pune Supergiant",
    "Delhi Daredevils": "Delhi Capitals",
    "Kings XI Punjab": "Punjab Kings",
    "Royal Challengers Bangalore": "Royal Challengers Bengaluru",
}

# Same ground under different names (sponsorship renames, city suffixes, spelling).
VENUE_ALIASES = {
    "Feroz Shah Kotla, Delhi": "Arun Jaitley Stadium, Delhi",
    "Feroz Shah Kotla": "Arun Jaitley Stadium, Delhi",
    "Arun Jaitley Stadium": "Arun Jaitley Stadium, Delhi",
    "M Chinnaswamy Stadium, Bangalore": "M Chinnaswamy Stadium, Bengaluru",
    "M Chinnaswamy Stadium": "M Chinnaswamy Stadium, Bengaluru",
    "MA Chidambaram Stadium": "MA Chidambaram Stadium, Chennai",
    "MA Chidambaram Stadium, Chepauk": "MA Chidambaram Stadium, Chennai",
    "Punjab Cricket Association Stadium, Mohali, Chandigarh": "PCA IS Bindra Stadium, Mohali",
    "Punjab Cricket Association IS Bindra Stadium, Mohali, Chandigarh": "PCA IS Bindra Stadium, Mohali",
    "Punjab Cricket Association Stadium, Mohali": "PCA IS Bindra Stadium, Mohali",
    "Punjab Cricket Association IS Bindra Stadium, Mohali": "PCA IS Bindra Stadium, Mohali",
    "Sardar Patel Stadium, Motera, Ahmedabad": "Narendra Modi Stadium, Ahmedabad",
    "Subrata Roy Sahara Stadium, Pune": "Maharashtra Cricket Association Stadium, Pune",
    "Rajiv Gandhi International Stadium, Uppal": "Rajiv Gandhi International Stadium, Hyderabad",
    "Dubai International Cricket Stadium": "Dubai International Cricket Stadium, Dubai",
    "Sharjah Cricket Stadium": "Sharjah Cricket Stadium, Sharjah",
}
VENUE_CITY_FALLBACK = {
    "Dubai International Cricket Stadium, Dubai": "Dubai",
    "Sharjah Cricket Stadium, Sharjah": "Sharjah",
}
CITY_ALIASES = {"Bangalore": "Bengaluru", "Chandigarh": "Mohali", "New Chandigarh": "Mohali",
                "Navi Mumbai": "Mumbai"}

# Home cities per franchise: city -> (first season, last season) it was a home ground.
_ALL = (2008, 2100)
HOME_GROUNDS = {
    "Chennai Super Kings": {"Chennai": _ALL},
    "Mumbai Indians": {"Mumbai": _ALL},
    "Royal Challengers Bengaluru": {"Bengaluru": _ALL},
    "Kolkata Knight Riders": {"Kolkata": _ALL},
    "Delhi Capitals": {"Delhi": _ALL, "Raipur": (2013, 2016), "Visakhapatnam": (2024, 2100)},
    "Punjab Kings": {"Mohali": _ALL, "Dharamsala": _ALL, "Indore": (2017, 2018)},
    "Rajasthan Royals": {"Jaipur": _ALL, "Ahmedabad": (2010, 2015), "Guwahati": (2023, 2100)},
    "Deccan Chargers": {"Hyderabad": _ALL, "Cuttack": _ALL, "Visakhapatnam": _ALL},
    "Sunrisers Hyderabad": {"Hyderabad": _ALL, "Visakhapatnam": (2013, 2016)},
    "Kochi Tuskers Kerala": {"Kochi": _ALL, "Indore": _ALL},
    "Pune Warriors": {"Pune": _ALL},
    "Rising Pune Supergiant": {"Pune": _ALL, "Visakhapatnam": _ALL},
    "Gujarat Lions": {"Rajkot": _ALL, "Kanpur": _ALL},
    "Gujarat Titans": {"Ahmedabad": _ALL},
    "Lucknow Super Giants": {"Lucknow": _ALL},
}
# Seasons played at neutral venues by design (no home advantage for anyone).
NEUTRAL_SEASONS = {2009, 2020, 2021, 2022}

TEAM_SHORT = {
    "Chennai Super Kings": "CSK", "Mumbai Indians": "MI", "Royal Challengers Bengaluru": "RCB",
    "Kolkata Knight Riders": "KKR", "Delhi Capitals": "DC", "Punjab Kings": "PBKS",
    "Rajasthan Royals": "RR", "Deccan Chargers": "DCH", "Sunrisers Hyderabad": "SRH",
    "Kochi Tuskers Kerala": "KTK", "Pune Warriors": "PWI", "Rising Pune Supergiant": "RPS",
    "Gujarat Lions": "GL", "Gujarat Titans": "GT", "Lucknow Super Giants": "LSG",
}


def is_home(team: str, city: str, season: int) -> bool:
    if season in NEUTRAL_SEASONS:
        return False
    span = HOME_GROUNDS.get(team, {}).get(city)
    return bool(span and span[0] <= season <= span[1])


def era_of(season: int) -> str:
    for lo, hi, name in ERAS:
        if lo <= season <= hi:
            return name
    raise ValueError(season)
