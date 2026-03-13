#!/usr/bin/env python3
# tournament_odds_cli.py — FULL FIXED VERSION
# Includes:
#  - one-row-per-match support
#  - correctly filtered group fixtures
#  - exact DFS mathematical Q/E calculation
#  - safe percentage clipping
#  - Q/E printed correctly on 'out'
#  - fractional/decimal/american odds
#  - Monte Carlo simulation engine
#  - group tie-breaks

import argparse
import os
import sys
import math
from itertools import combinations
from typing import Dict, List, Tuple, Set

import numpy as np
import pandas as pd
from fractions import Fraction

# --------------------
# CONFIG CONSTANTS
# --------------------


from datetime import datetime

H2H_WEIGHTS = {}
CURRENT_SEASON = datetime.now().year
LAST_SEASON = CURRENT_SEASON - 1

#RECENCY_WEIGHTS = {
#    LAST_SEASON: 1.0,
#    LAST_SEASON - 1: 0.7,
#    LAST_SEASON - 2: 0.5,
#}

FORM_LAST_N = 5
#H2H_PRIORITY = (0.60, 0.25, 0.15)

def compute_h2h_recency_weights(seasons, decay=0.7):
    """
    Compute recency weights for H2H:
    newest season → weight 1.0
    next → decay
    next → decay^2
    ...
    """
    seasons = sorted(seasons, reverse=True)
    weights = {}
    for i, s in enumerate(seasons):
        weights[s] = decay ** i
    return weights

BETA_GROUP = {
    'intercept': 0.0,
    'rating': 1.00,
    'hist': 0.30,
    'winpct': 0.50,
    'form': 0.80,
    'h2h': 0.20,
    'home': 0.20
}

BETA_KO = {
    'intercept': 0.0,
    'rating': 1.00,
    'hist': 0.40,
    'winpct': 0.50,
    'form': 0.90,
    'h2h': 0.35,
    'home': 0.20
}

FRACTIONAL_STYLE = 'precise'   # can be 'precise' or 'simple'

# --------------------
# BASIC HELPERS
# --------------------

def sigmoid(x: float) -> float:
    return 1.0 / (1.0 + np.exp(-x))

#def recency_weight(season: int) -> float:
#    return RECENCY_WEIGHTS.get(int(season), 0.4)

RECENCY_WEIGHTS = {}   # now global but filled dynamically

def recency_weight(season: int) -> float:
    return RECENCY_WEIGHTS.get(int(season), 0.0)

# --------------------
# PROGRESS BAR
# --------------------

def progress_bar(iteration: int, total: int, bar_len: int = 40):
    pct = iteration / max(1, total)
    filled = int(bar_len * pct)
    bar = "█" * filled + "─" * (bar_len - filled)
    sys.stdout.write(f"\rProgress: [{bar}] {pct*100:6.2f}% ({iteration}/{total})")
    sys.stdout.flush()

# --------------------
# ODDS FORMATTERS
# --------------------

def prob_to_decimal(p: float) -> float:
    return float("inf") if p <= 0 else 1.0 / p

def prob_to_fractional_precise(p: float) -> str:
    """
    Convert probability to fractional odds with support up to 100,000,000/1.
    """
    # Allow extreme longshots without infinity
    LONGSHOT_MAX = 1_000_000   # your new upper bound

    if p <= 0.0:
        return f"{LONGSHOT_MAX}/1"    # instead of ∞/1

    if p >= 1.0:
        return "1/0"  # or "1/∞" if you prefer, but never needed in your use case

    # fractional odds = (1-p)/p
    x = (1.0 - p) / p

    # Convert to Fraction with a large denominator limit
    frac = Fraction(x).limit_denominator(LONGSHOT_MAX)

    num, den = frac.numerator, frac.denominator

    # If it exceeds the maximum visible odds, cap it
    if num / den > LONGSHOT_MAX:
        num = LONGSHOT_MAX
        den = 1

    # Avoid degenerate zero numerator
    num = max(1, num)

    # Reduce ratio (Fraction already ensures reduced form)
    return f"{num}/{den}"

def prob_to_fractional_simple(p: float) -> str:
    if p <= 0.0:
        return "∞/1"
    if p >= 1.0:
        return "1/∞"
    x = (1.0 - p) / p
    dens = [1,2,3,4,5,6,7,8,9,10,12,14,16,20,25,50]
    best = None
    best_err = float("inf")
    for den in dens:
        num = max(1, round(x * den))
        val = num / den
        err = abs(val - x)
        if err < best_err:
            g = math.gcd(num, den)
            best = (num // g, den // g)
            best_err = err
    n, d = best
    return f"{n}/{d}"

def prob_to_american(p: float) -> str:
    if p <= 0:
        return "+∞"
    if p >= 1:
        return "-∞"
    if p < 0.5:
        return f"+{int(round((1.0 - p) / p * 100))}"
    return f"-{int(round(p / (1.0 - p) * 100))}"

def format_prob(p: float, fmt: str) -> str:
    fmt = (fmt or "percent").lower()
    if fmt == "percent":
        return f"{p*100:.2f}%"
    elif fmt == "decimal":
        d = prob_to_decimal(p)
        return "∞" if d == float("inf") else f"{d:.2f}"
    elif fmt == "fractional":
        return prob_to_fractional_simple(p) if FRACTIONAL_STYLE == "simple" else prob_to_fractional_precise(p)
    elif fmt == "american":
        return prob_to_american(p)
    return f"{p*100:.2f}%"

# --------------------
# TEMPLATE GENERATION
# --------------------

def init_templates():
    if not os.path.exists("teams.csv"):
        teams = pd.DataFrame({
            "team": [
                "A_Team1","A_Team2","A_Team3","A_Team4","A_Team5","A_Team6",
                "B_Team1","B_Team2","B_Team3","B_Team4","B_Team5","B_Team6"
            ],
            "group": ["A"]*6 + ["B"]*6,
            "rating": [90,85,78,72,66,60, 92,86,79,73,67,61],
            "home_advantage": [5]*12
        })
        teams.to_csv("teams.csv", index=False)

    if not os.path.exists("fixtures.csv"):
        teams = pd.read_csv("teams.csv")
        rows = []
        for g in ["A","B"]:
            gteams = teams[teams["group"] == g]["team"].tolist()
            for a,b in combinations(gteams, 2):
                rows.append({
                    "match_id": f"{g}_{a}_vs_{b}",
                    "group": g,
                    "stage": "Group",
                    "team_a": a,
                    "team_b": b,
                    "venue": "Neutral",
                    "nr_prob": 0.0
                })
        pd.DataFrame(rows).to_csv("fixtures.csv", index=False)

    if not os.path.exists("historical.csv"):
        teams = pd.read_csv("teams.csv")["team"].tolist()
        rows=[]
        for t in teams:
            rows += [
                {"team":t,"season":2025,"finish":"Group","games_played":8,"wins":4},
                {"team":t,"season":2024,"finish":"Group","games_played":8,"wins":4},
                {"team":t,"season":2023,"finish":"Group","games_played":8,"wins":4},   
                {"team":t, "season": CURRENT_SEASON,
                 "finish":"InProgress", "games_played":0, "wins":0}
            ]
        pd.DataFrame(rows).to_csv("historical.csv", index=False)

    if not os.path.exists("recent_results.csv"):
        pd.DataFrame(columns=["date","season","stage","round","team","opponent","result","method"]).to_csv("recent_results.csv", index=False)

    if not os.path.exists("head_to_head.csv"):
        teams = pd.read_csv("teams.csv")["team"].tolist()
        rows=[]
        for a in teams:
            for b in teams:
                if a == b: continue
                rows.append({"team_a": a, "team_b": b, "games":0, "wins_a":0})
        pd.DataFrame(rows).to_csv("head_to_head.csv", index=False)

    print("Templates ready.")
    
# --------------------
# DATA → FEATURES
# --------------------

def load_data():
    teams = pd.read_csv("teams.csv")
    fixtures = pd.read_csv("fixtures.csv")
    hist = pd.read_csv("historical.csv")
    results = pd.read_csv("recent_results.csv")

    # Load H2H fallback if exists
    h2h_fallback = (
        pd.read_csv("head_to_head.csv")
        if os.path.exists("head_to_head.csv")
        else pd.DataFrame()
    )

    # -------------
    # Normalisation helper
    # -------------
    def normalize(df, cols):
        for c in cols:
            df[c] = df[c].astype(str).str.strip()
        return df

    # -------------
    # Normalise ALL team names and critical fields
    # -------------
    teams = normalize(teams, ["team"])

    # FIX: fixtures must have clean GROUP (uppercase) and STAGE (lowercase)
    fixtures = normalize(fixtures, ["team_a", "team_b", "group", "stage"])
    fixtures["group"] = fixtures["group"].str.upper()
    fixtures["stage"] = fixtures["stage"].str.lower()

    # FIX: results must have clean team/opponent/stage
    results = normalize(results, ["team", "opponent", "stage"])
    results["stage"] = results["stage"].str.lower()

    # FIX: h2h fallback also needs normalisation
    h2h_fallback = normalize(h2h_fallback, ["team_a", "team_b"])

    # -------------
    # Process results
    # -------------
    if len(results):
        results["date"] = pd.to_datetime(results["date"])
        results["season"] = results["season"].astype(int)

    # -------------
    # Integrate current-season matches into hist
    # -------------
    cur = results[results["season"] == CURRENT_SEASON]

    if len(cur):
        # Wins
        wins = cur[cur["result"] == "W"].groupby("team").size().rename("wins")

        # Games played (one-row-per-match)
        rows = []
        for _, r in cur.iterrows():

            # Correct NR skip logic (lowercase "group")
            if r["stage"] != "group" and r["result"] == "NR":
                continue

            rows.append({"team": r["team"]})
            rows.append({"team": r["opponent"]})

        # games played counts
        if len(rows):
            gp = (
                pd.DataFrame(rows)
                .groupby("team")
                .size()
                .rename("games_played")
            )
        else:
            gp = pd.Series([], dtype="int64")

        # Merge into hist
        hist_current = (
            pd.DataFrame({"team": teams["team"]})
            .merge(gp.reset_index(), on="team", how="left")
            .merge(wins.reset_index(), on="team", how="left")
            .fillna({"games_played": 0, "wins": 0})
        )

        hist_current["season"] = CURRENT_SEASON
        hist_current["finish"] = "InProgress"

        # Remove old 2026 rows, replace with updated ones
        hist = hist[~((hist["season"] == 2026) &
                      (hist["team"].isin(hist_current["team"])))]
        hist = pd.concat(
            [hist, hist_current[["team", "season", "finish", "games_played", "wins"]]],
            ignore_index=True
        )

    return teams, fixtures, hist, results, h2h_fallback

def compute_dynamic_recency_weights(hist: pd.DataFrame, decay: float = 0.7):
    """
    Create recency weights automatically:
      newest season → weight = 1.0
      next → 1.0 * decay
      next → 1.0 * decay^2
      etc.
    """
    seasons = sorted(hist["season"].unique(), reverse=True)
    weights = {}
    for i, season in enumerate(seasons):
        weights[season] = decay ** i
    return weights

def build_features(teams: pd.DataFrame, hist: pd.DataFrame, results: pd.DataFrame) -> pd.DataFrame:
    """
    Create normalized features:
      - hist_score: recency-weighted competition finish score
      - hist_win_pct: global smoothed W/L (Jeffreys prior)
      - form_score: last-N form with smoothing
      - rating_n, hist_score_n, hist_win_pct_n, form_score_n: tanh-normalized
    """
    finish_points = {"Winner": 5, "RunnerUp": 4, "Semi": 3, "Quarter": 2, "Group": 1}
    hist = hist.copy()
    hist["finish_score"] = hist["finish"].map(finish_points)

    # Recency-weighted finish score
    hist_finish = hist.dropna(subset=["finish_score"]).copy()
    hist_finish["w"] = hist_finish["season"].apply(recency_weight)
    hist_finish["ws"] = hist_finish["finish_score"] * hist_finish["w"]
    agg_finish_tmp = (
        hist_finish[["team", "ws", "w"]]
        .groupby("team", as_index=False)
        .agg(ws_sum=("ws", "sum"), w_sum=("w", "sum"))
    )
    agg_finish_tmp["hist_score"] = np.where(
        agg_finish_tmp["w_sum"] > 0,
        agg_finish_tmp["ws_sum"] / agg_finish_tmp["w_sum"],
        1.0
    )
    agg_finish = agg_finish_tmp[["team", "hist_score"]]

    # Overall historical W/L with Jeffreys prior (+2 / +4)
    wl_totals = (
        hist[["team", "wins", "games_played"]]
        .groupby("team", as_index=False)
        .agg(wins_sum=("wins", "sum"), games_sum=("games_played", "sum"))
    )
    wl_totals["hist_win_pct"] = (wl_totals["wins_sum"] + 2) / (wl_totals["games_sum"] + 4)
    agg_wl = wl_totals[["team", "hist_win_pct"]]

    # Recent form (last N across results file) — NR neutral
    N = FORM_LAST_N
    if len(results):
        # Exclude NR so they don't count as a game in the last-N window
        no_nr = results[results["result"] != "NR"].copy()

        if len(no_nr):
            lastN = no_nr.sort_values("date").groupby("team").tail(N)

            recent_wins = (
                lastN[lastN["result"] == "W"]
                .groupby("team").size()
                .rename("recent_wins")
            )
            recent_games = (
                lastN.groupby("team").size()
                .rename("recent_games")
            )

            form = (
                pd.DataFrame({"team": teams["team"]})
                .merge(recent_wins.reset_index(), on="team", how="left")
                .merge(recent_games.reset_index(), on="team", how="left")
                .fillna({"recent_wins": 0, "recent_games": 0})
            )
        else:
            # No non-NR results at all → baseline
            form = pd.DataFrame({"team": teams["team"], "recent_wins": 0, "recent_games": 0})
    else:
        # No results file rows → baseline
        form = pd.DataFrame({"team": teams["team"], "recent_wins": 0, "recent_games": 0})

    # Smoothed form score (Jeffreys)
    form["form_score"] = (form["recent_wins"] + 1) / (form["recent_games"] + 2)

    # Merge all
    feat = (
        teams
        .merge(agg_finish, on="team", how="left")
        .merge(agg_wl, on="team", how="left")
        .merge(form[["team", "form_score"]], on="team", how="left")
    )
    feat[["hist_score", "hist_win_pct", "form_score"]] = feat[["hist_score", "hist_win_pct", "form_score"]].fillna(0.5)

    # Normalize columns with tanh
    for col in ["rating", "hist_score", "hist_win_pct", "form_score"]:
        arr = feat[col].astype(float).values
        mu = arr.mean()
        sd = arr.std() if arr.std() > 1e-9 else 1.0
        feat[col + "_n"] = np.tanh((arr - mu) / sd)

    return feat

# --------------------
# H2H MODEL
# --------------------

def to_directed_results(results: pd.DataFrame) -> pd.DataFrame:
    """
    Convert one-row-per-match results into directed edges for H2H stats:
      - W: a_win=1 for (team -> opponent), 0 for reverse
      - NR: a_win=0.5 for both directions (neutral evidence)
    """
    if not len(results):
        return pd.DataFrame(columns=["season", "stage", "team_a", "team_b", "a_win"])

    rows = []
    for _, r in results.iterrows():
        if r["result"] == "W":
            rows.append({"season": int(r["season"]), "stage": r["stage"], "team_a": r["team"], "team_b": r["opponent"], "a_win": 1.0})
            rows.append({"season": int(r["season"]), "stage": r["stage"], "team_a": r["opponent"], "team_b": r["team"], "a_win": 0.0})
        elif r["result"] == "NR":
            rows.append({"season": int(r["season"]), "stage": r["stage"], "team_a": r["team"], "team_b": r["opponent"], "a_win": 0.5})
            rows.append({"season": int(r["season"]), "stage": r["stage"], "team_a": r["opponent"], "team_b": r["team"], "a_win": 0.5})
    return pd.DataFrame(rows)


def pair_rate(rows: pd.DataFrame, alpha: float = 2.0) -> float:
    """
    Smoothed H2H win probability advantage for 'team_a' over 'team_b', centered at 0.
    With Jeffreys-like prior alpha.
    """
    if rows is None or len(rows) == 0:
        return 0.0
    wins = float(rows["a_win"].sum())
    games = float(len(rows))
    p = (wins + alpha) / (games + 2 * alpha)
    return float(p - 0.5)


def h2h_priority(a, b, res_dir, h2h_fallback):
    global H2H_WEIGHTS

    # collect rows matching pair
    rows = res_dir[(res_dir["team_a"] == a) & (res_dir["team_b"] == b)]

    if len(rows) == 0:
        # fallback logic unchanged
        ...
        return 0.0

    # dynamic seasonal weighting
    seasons = sorted(rows["season"].unique(), reverse=True)
    total_weight = 0
    weighted_signal = 0

    for s in seasons:
        w = H2H_WEIGHTS.get(s, 0)
        r = rows[rows["season"] == s]
        pair_sig = pair_rate(r)
        weighted_signal += w * pair_sig
        total_weight += w

    # if all weights were zero, return neutral
    if total_weight == 0:
        return 0.0

    return weighted_signal / total_weight


# --------------------
# GROUP COMPLETION (ONE-ROW-PER-MATCH AWARE)
# --------------------

def detect_groups_complete(results: pd.DataFrame, teams: pd.DataFrame) -> tuple[bool, dict]:
    """
    Returns:
      complete: bool — True if *every* team in its group has played (group_size-1) matches
      points: dict(team -> points) computed from results (2 for W, 1 for NR)
    Notes:
      - Works with one-row-per-match results file.
      - Does NOT require fixtures; infers matches from team/opponent pairs.
    """
    if not len(results):
        return False, {}

    cur = results[results["season"] == CURRENT_SEASON]
    if not len(cur):
        return False, {}

    # Build per-team group size
    team_to_group = {r["team"]: r["group"] for _, r in teams.iterrows()}
    group_sizes = {}
    for g in teams["group"].unique():
        group_sizes[g] = int((teams["group"] == g).sum())
    # expected matches each team should play
    expected = {t: (group_sizes[team_to_group[t]] - 1) for t in teams["team"]}

    counts = {t: 0 for t in teams["team"]}
    points = {t: 0 for t in teams["team"]}
    seen = set()

    for _, r in cur.iterrows():
        if str(r["stage"]).lower() != "group":
            continue
        a = r["team"]; b = r["opponent"]
        key = tuple(sorted([a, b]))
        # count each match once but credit both teams a played match
        if key not in seen:
            seen.add(key)
            counts[a] += 1
            counts[b] += 1
        # assign points from the one recorded row
        if r["result"] == "W":
            points[a] += 2
        elif r["result"] == "NR":
            points[a] += 1
            points[b] += 1

    # complete if every team has at least group_size-1 played
    complete = all(counts[t] >= expected[t] for t in counts)
    return complete, points

# --------------------
# EXACT MATHEMATICAL Q/E (DFS OVER REMAINING FIXTURES)
# --------------------

def apply_position_locks(points, group_teams, locks, tie_break, rating_map, nrr_map):
    """
    Return group ranking applying:
    1) NRR tie-break
    2) rating/random fallback
    3) position locks
    """

    # 1. Rank normally (NRR-aware)
    raw_rank = rank_group_from_points(points, group_teams, tie_break, rating_map, nrr_map)

    # 2. Apply locks
    final = []
    for team in raw_rank:
        pos = raw_rank.index(team) + 1
        allowed = locks[team]["allowed_positions"]

        # if this rank is allowed for this team, keep it
        if pos in allowed:
            final.append(team)

    return final

def compute_position_locks(
    teams: pd.DataFrame,
    fixtures: pd.DataFrame,
    results: pd.DataFrame,
    rain_prob: float = 0.0
):
    """
    Computes mathematically possible finishing positions for each team
    using the same DFS method as compute_math_status, but extended to
    record min/max finishing position across ALL completions.

    Returns:
        {
          group_letter: {
             team: {
               "min_pos": int,
               "max_pos": int,
               "allowed_positions": set([1,2,3,4,...]),
               "locked_seed": int or None,
             }
          }
        }
    """

    _, cur_points = detect_groups_complete(results, teams)

    group_map = {row["team"]: row["group"] for _, row in teams.iterrows()}
    groups = sorted(pd.unique(teams["group"].astype(str)))

    # Identify already-played fixtures
    played_keys = set()
    for _, r in results.iterrows():
        if str(r.get("stage", "")).strip().lower() == "group":
            played_keys.add(tuple(sorted([r["team"], r["opponent"]])))

    def remaining_group_matches(g):
        fx = fixtures[
            (fixtures["stage"].astype(str).str.strip().str.lower() == "group") &
            (fixtures["group"].astype(str).str.strip().str.upper() == g.upper())
        ]
        rem = []
        for _, f in fx.iterrows():
            a, b = f["team_a"], f["team_b"]
            key = tuple(sorted([a, b]))
            if key not in played_keys:
                rem.append((a, b))
        return rem

    def rank_bounds(points_snapshot, group_teams):
        """
        Returns {team: (best_rank, worst_rank)} using tie blocks.
        """
        buckets = {}
        for t in group_teams:
            buckets.setdefault(points_snapshot.get(t, 0), []).append(t)
        pts_sorted = sorted(buckets.keys(), reverse=True)

        bounds = {}
        placed_before = 0
        for p in pts_sorted:
            tie = buckets[p]
            best_rank = placed_before + 1
            worst_rank = placed_before + len(tie)
            for t in tie:
                bounds[t] = (best_rank, worst_rank)
            placed_before += len(tie)
        return bounds

    locks = {}

    for g in groups:
        gteams = [t for t in teams["team"] if group_map[t] == g]
        rem = remaining_group_matches(g)

        min_pos = {t: float("inf") for t in gteams}
        max_pos = {t: -float("inf") for t in gteams}

        if not rem:
            # Only one scenario remains
            rb = rank_bounds(cur_points, gteams)
            for t in gteams:
                mn, mx = rb[t]
                min_pos[t] = mn
                max_pos[t] = mx

        else:
            def dfs(idx, pts):
                if idx == len(rem):
                    rb = rank_bounds(pts, gteams)
                    for t in gteams:
                        mn, mx = rb[t]
                        if mn < min_pos[t]: min_pos[t] = mn
                        if mx > max_pos[t]: max_pos[t] = mx
                    return

                a, b = rem[idx]

                # A beats B
                pts[a] += 2
                dfs(idx+1, pts)
                pts[a] -= 2

                # B beats A
                pts[b] += 2
                dfs(idx+1, pts)
                pts[b] -= 2

                # NR if rain_prob > 0
                if rain_prob > 0:
                    pts[a] += 1
                    pts[b] += 1
                    dfs(idx+1, pts)
                    pts[a] -= 1
                    pts[b] -= 1

            dfs(0, cur_points.copy())

        # Build output structure
        grp = {}
        for t in gteams:
            mn = int(min_pos[t])
            mx = int(max_pos[t])
            allowed = set(range(mn, mx+1))

            grp[t] = {
                "min_pos": mn,
                "max_pos": mx,
                "allowed_positions": allowed,
                "locked_seed": mn if mn == mx else None
            }
        locks[g] = grp

    return locks

def compute_math_status(teams: pd.DataFrame, fixtures: pd.DataFrame, results: pd.DataFrame, rain_prob=0.0):
    """
    Determine mathematically qualified (Q) and eliminated (E) teams via exhaustive
    enumeration of remaining *group* fixtures, per group.

    Tie-aware cutoff logic at the DFS leaf:
      Let p4 = 4th-highest points, p5 = 5th-highest points in the scenario.
      For a team with score s:
        - if s > p4: guaranteed inside top-4 (in this scenario)
        - if s < p5: guaranteed outside top-4 (in this scenario)
        - else (s in [p5, p4]):
            * if p5 < p4 and s == p4: guaranteed inside (fifth is strictly lower)
            * if p5 < p4 and s == p5: guaranteed outside (strictly below cutoff)
            * if p5 == p4: true 4th/5th tie → ambiguous (counts as both in and out)

    A team is marked:
      - Q if it is inside in every completion (can_finish_top4=True and can_finish_outside=False)
      - E if it is outside in every completion (can_finish_top4=False and can_finish_outside=True)
      - otherwise neither.
    """

    # --- Current points from played group matches (one-row-per-match aware)
    _, cur_points = detect_groups_complete(results, teams)

    # Build map: team -> group
    group_map = {row["team"]: row["group"] for _, row in teams.iterrows()}
    groups = sorted(pd.unique(teams["group"].astype(str)))

    # Played match keys as unordered pairs (team names must already be canonicalised)
    played_keys = set()
    for _, r in results.iterrows():
        if str(r.get("stage", "")).strip().lower() == "group":
            played_keys.add(tuple(sorted([r["team"], r["opponent"]])))

    qualified, eliminated = set(), set()

    # Helper: classify one scenario with tie-aware cutoff (updates in/out maps)
    def classify_scenario(points_snapshot: dict, group_teams: list[str],
                          mark_in: dict, mark_out: dict):
        # Snapshot scores for this group
        scores = [points_snapshot.get(t, 0) for t in group_teams]
        scores_sorted = sorted(scores, reverse=True)

        n = len(group_teams)
        # p4 and p5 (use -inf for p5 if group has <5 teams)
        p4 = scores_sorted[min(3, n - 1)]  # 4th place points (or last if <4)
        p5 = scores_sorted[4] if n >= 5 else float("-inf")

        # Tie-aware rules
        for t in group_teams:
            s = points_snapshot.get(t, 0)
            if s > p4:
                mark_in[t] = True
            elif s < p5:
                mark_out[t] = True
            else:
                # s in [p5, p4]
                if p5 < p4:
                    if s == p4:
                        mark_in[t] = True   # tied at cutoff but fifth is strictly lower → guaranteed inside
                    else:
                        mark_out[t] = True  # s == p5 < p4 → strictly below cutoff
                else:
                    # True 4th/5th tie → ambiguous; mark both
                    mark_in[t] = True
                    mark_out[t] = True

    # Process each group independently
    for g in groups:
        group_teams = [t for t in teams["team"] if group_map[t] == g]

        # Remaining fixtures for THIS group only (robust to stray spaces/case)
        group_fixtures = fixtures[
            (fixtures["stage"].astype(str).str.strip().str.lower() == "group") &
            (fixtures["group"].astype(str).str.strip().str.upper() == str(g).upper())
        ]

        remaining_matches = []
        for _, f in group_fixtures.iterrows():
            a, b = f["team_a"], f["team_b"]
            key = tuple(sorted([a, b]))
            if key not in played_keys:
                remaining_matches.append((a, b))

        # If no matches remain, classify once based on cur_points and continue
        if not remaining_matches:
            in_map  = {t: False for t in group_teams}
            out_map = {t: False for t in group_teams}
            classify_scenario(cur_points, group_teams, in_map, out_map)
            for t in group_teams:
                if in_map[t] and not out_map[t]:
                    qualified.add(t)
                elif out_map[t] and not in_map[t]:
                    eliminated.add(t)
            continue

        # Otherwise, exhaustive enumeration of remaining matches (W/L only; NR optional)
        can_finish_top4     = {t: False for t in group_teams}
        can_finish_outside  = {t: False for t in group_teams}

        def dfs(idx: int, pts: dict, prob: float):
            # Leaf node: classify scenario with probability weight
            if idx == len(remaining_matches):
                # Only mark scenarios that have non-zero probability
                if prob > 0:
                    classify_scenario(pts, group_teams, can_finish_top4, can_finish_outside)
                return

            a, b = remaining_matches[idx]

            # P(A beats B)
            p_win = (1 - rain_prob) / 2
            pts[a] = pts.get(a, 0) + 2
            dfs(idx + 1, pts, prob * p_win)
            pts[a] -= 2

            # P(B beats A)
            pts[b] = pts.get(b, 0) + 2
            dfs(idx + 1, pts, prob * p_win)
            pts[b] -= 2

            # P(NR)
            if rain_prob > 0:
                pts[a] += 1
                pts[b] += 1
                dfs(idx + 1, pts, prob * rain_prob)
                pts[a] -= 1
                pts[b] -= 1

        dfs(0, cur_points.copy(), prob=1.0)

        # Translate feasibility maps to Q/E
        for t in group_teams:
            if can_finish_top4[t] and not can_finish_outside[t]:
                qualified.add(t)      # always inside
            elif can_finish_outside[t] and not can_finish_top4[t]:
                eliminated.add(t)     # always outside
            # else: both True → undecided; neither True → shouldn't happen

    return qualified, eliminated

# --------------------
# MATCH PROBABILITY MODEL
# --------------------

def match_prob(
    a: str, b: str, stage: str, venue: str,
    feat_map: Dict[str, pd.Series],
    res_dir: pd.DataFrame,
    h2h_fallback: pd.DataFrame
) -> float:
    """
    Logistic model combining:
      - rating_n, hist_score_n, hist_win_pct_n, form_score_n
      - directional H2H signal
      - home advantage
    """
    A = feat_map[a]; B = feat_map[b]
    beta = BETA_GROUP if str(stage).strip().lower() == "group" else BETA_KO

    dr = A["rating_n"]      - B["rating_n"]
    dh = A["hist_score_n"]  - B["hist_score_n"]
    dw = A["hist_win_pct_n"]- B["hist_win_pct_n"]
    df = A["form_score_n"]  - B["form_score_n"]

    dh2h = h2h_priority(a, b, res_dir, h2h_fallback)

    home = 0.0
    if venue == a:
        home = 1.0
    elif venue == b:
        home = -1.0

    logit = (
        beta["intercept"]
        + beta["rating"] * dr
        + beta["hist"]   * dh
        + beta["winpct"] * dw
        + beta["form"]   * df
        + beta["h2h"]    * dh2h
        + beta["home"]   * home
    )
    return float(sigmoid(logit))

# --------------------
# GROUP RANKING (TIE-BREAK)
# --------------------

def load_nrr_file(path="nrr.txt"):
    nrr_map = {}
    if not os.path.exists(path):
        return nrr_map
    with open(path, "r") as f:
        for line in f:
            if ":" in line:
                team, val = line.split(":", 1)
                nrr_map[team.strip()] = float(val.strip())
            elif "," in line:
                team, val = line.split(",", 1)
                nrr_map[team.strip()] = float(val.strip())
    return nrr_map

def rank_group_from_points(points, group_teams, tie_break, rating_map, nrr_map=None):
    if nrr_map is None:
        nrr_map = {}

    # bucket teams by points
    by_pts = {}
    for t in group_teams:
        by_pts.setdefault(points.get(t, 0), []).append(t)

    ranking = []
    for pts in sorted(by_pts.keys(), reverse=True):
        tied = by_pts[pts]

        if len(tied) == 1:
            ranking += tied
            continue

        # ---- NRR first ----
        if all(t in nrr_map for t in tied):
            ranked = sorted(tied, key=lambda x: nrr_map[x], reverse=True)
            ranking += ranked
            continue

        # ---- rating ----
        if tie_break == "rating":
            ranked = sorted(tied, key=lambda x: rating_map[x], reverse=True)
            ranking += ranked
            continue

        # ---- random fallback ----
        ranking += list(np.random.default_rng().permutation(tied))

    return ranking
    
# --------------------
# TOURNAMENT SIMULATION
# --------------------

def get_knockout_winner(team_a, team_b, results):
    # columns have already been cleaned
    r = results[
        (results["stage"] == "knockout") &
        (results["round"].isin(["quarter", "quarterfinal", "qf", "semi", "semi-final", "final"])) &
        (
            ((results["team"] == team_a) & (results["opponent"] == team_b)) |
            ((results["team"] == team_b) & (results["opponent"] == team_a))
        )
    ]

    if r.empty:
        return None  # no real result

    row = r.iloc[0]
    if row["result"] == "W":
        return row["team"]
    if row["result"] == "L":
        return row["opponent"]
    return None

def load_nrr_map(path="nrr.txt"):
    nrr_map = {}
    try:
        with open(path) as f:
            for line in f:
                if ":" in line:
                    team, val = line.split(":")
                    nrr_map[team.strip()] = float(val.strip())
    except FileNotFoundError:
        print("NRR file not found:", path)
    return nrr_map

def compute_knockout_status(qfs, results):
    """
    Compute mathematical knockout Q/E for:
      - semi-finals (Q_SF, E_SF)
      - final (Q_F, E_F)
      - champion (Q_W, E_W)
    """

    # ---------- helper: real knockout winner ----------
    def real_winner(a, b):
        r = results[
            (results["stage"] == "knockout") &
            (results["round"].isin(["quarter","quarterfinal","qf","semi","semi-final","final"])) &
            (
                ((results["team"] == a) & (results["opponent"] == b)) |
                ((results["team"] == b) & (results["opponent"] == a))
            )
        ]
        if r.empty:
            return None
        row = r.iloc[0]
        if row["result"] == "W":
            return row["team"]
        if row["result"] == "L":
            return row["opponent"]
        return None

    # collect all teams
    teams = set()
    for a, b in qfs:
        teams.add(a)
        teams.add(b)

    # feasibility trackers
    can_sf  = {t: False for t in teams}
    miss_sf = {t: False for t in teams}

    can_f   = {t: False for t in teams}
    miss_f  = {t: False for t in teams}

    can_w   = {t: False for t in teams}
    miss_w  = {t: False for t in teams}

    # ---------- DFS over QFs ----------
    def dfs_qf(i, qf_winners):
        if i < 4:
            a, b = qfs[i]
            rw = real_winner(a, b)

            if rw is not None:
                winner = rw
                loser  = b if rw == a else a
                can_sf[winner] = True
                miss_sf[loser] = True
                dfs_qf(i+1, qf_winners + [winner])
            else:
                # branch both ways
                for winner in (a, b):
                    loser = b if winner == a else a
                    can_sf[winner] = True
                    miss_sf[loser] = True
                    dfs_qf(i+1, qf_winners + [winner])
            return

        # ---------- build semifinals ----------
        sf1 = (qf_winners[0], qf_winners[2])
        sf2 = (qf_winners[3], qf_winners[1])

        # ---------- DFS semis ----------
        def dfs_sf(i, sf_winners):
            if i == 2:
                # ---------- final ----------
                a, b = sf_winners
                rw = real_winner(a, b)
                if rw:
                    can_f[a] = True
                    can_f[b] = True
                    can_w[rw] = True
                    miss_w[b if rw == a else a] = True
                else:
                    can_f[a] = True
                    can_f[b] = True
                    can_w[a] = True
                    miss_w[b] = True
                    can_w[b] = True
                    miss_w[a] = True
                return

            # process SF match
            a, b = sf1 if i == 0 else sf2
            rw = real_winner(a, b)

            if rw:
                can_f[rw] = True
                other = b if rw == a else a
                miss_f[other] = True
                dfs_sf(i+1, sf_winners + [rw])
            else:
                # both branches
                can_f[a] = True
                miss_f[b] = True
                dfs_sf(i+1, sf_winners + [a])

                can_f[b] = True
                miss_f[a] = True
                dfs_sf(i+1, sf_winners + [b])

        dfs_sf(0, [])

    dfs_qf(0, [])

    # ---------- convert to Q/E ----------
    out = {}
    for t in teams:
        out[t] = {
            "Q_SF": can_sf[t] and not miss_sf[t],
            "E_SF": miss_sf[t] and not can_sf[t],
            "Q_F":  can_f[t] and not miss_f[t],
            "E_F":  miss_f[t] and not can_f[t],
            "Q_W":  can_w[t] and not miss_w[t],
            "E_W":  miss_w[t] and not can_w[t],
        }
    return out

def simulate(
    teams: pd.DataFrame,
    fixtures: pd.DataFrame,
    feat: pd.DataFrame,
    results: pd.DataFrame,
    h2h_fallback: pd.DataFrame,
    n_iters: int,
    tie_break: str,
    show_progress: bool = False,
    use_ko_fixtures: bool = False,
    rain_prob: float = 0.0,   # <-- ensure this is in the signature
) -> pd.DataFrame:
    
    # --------------------------------------------------------
    # CLEAN RESULTS — do this BEFORE anything else uses it
    # --------------------------------------------------------
    results["stage"] = results["stage"].astype(str).str.strip().str.lower()
    results["round"] = results["round"].astype(str).str.strip().str.lower()
    results["team"] = results["team"].astype(str).str.strip()
    results["opponent"] = results["opponent"].astype(str).str.strip()

    """
    Monte Carlo tournament simulation with optional KO fixture override.
    If --use-ko-fixtures is given and fixtures.csv contains 4 Knockout/Quarter rows,
    Quarter-Finals will be read from fixtures.csv instead of using the A1/B4 template.
    """

    rng = np.random.default_rng(9876)


    # --------------------------------------------------------
    # LOAD NRR
    # --------------------------------------------------------
    nrr_map = load_nrr_map()

    teams_list = teams["team"].tolist()
    group_map   = {row["team"]: row["group"] for _, row in teams.iterrows()}
    rating_map  = {row["team"]: float(row["rating"]) for _, row in teams.iterrows()}

    
    feat_map = {row["team"]: row for _, row in feat.iterrows()}
    res_dir  = to_directed_results(results)

    qualify = {t: 0 for t in teams_list}
    semi    = {t: 0 for t in teams_list}
    final   = {t: 0 for t in teams_list}
    champ   = {t: 0 for t in teams_list}
    
    
    qualified_groups = set()
    eliminated_groups = set()
    
    qualified_sf   = set()
    eliminated_sf  = set()

    qualified_f    = set()
    eliminated_f   = set()

    qualified_w    = set()
    eliminated_w   = set()
    
    feat_map = {row["team"]: row for _, row in feat.iterrows()}
    res_dir  = to_directed_results(results)
    
    pos_locks = compute_position_locks(teams, fixtures, results, rain_prob)

    # -------------------------------
    # Build QF pairs from fixtures.csv
    # -------------------------------
    def build_qf_pairs_from_fixtures(A_ranks, B_ranks):
        fx = fixtures.copy()

        if "stage" in fx.columns:
            fx["stage"] = fx["stage"].astype(str).str.strip().str.lower()
        if "round" in fx.columns:
            fx["round"] = fx["round"].astype(str).str.strip().str.lower()

        # Filter rows that look like QF Knockout rows
        if "round" in fx.columns:
            qf_rows = fx[(fx["stage"] == "knockout") &
                         (fx["round"].isin(["quarter", "quarterfinal", "qf"]))]
        else:
            qf_rows = fx[fx["stage"] == "knockout"]

        if len(qf_rows) != 4:
            return None

        seeds = {
            "A1": A_ranks[0], "A2": A_ranks[1], "A3": A_ranks[2], "A4": A_ranks[3],
            "B1": B_ranks[0], "B2": B_ranks[1], "B3": B_ranks[2], "B4": B_ranks[3],
        }

        def resolve(name):
            key = str(name).strip().upper()
            return seeds.get(key, key.lower())  # fallback to literal; canonical lowercase

        pairs = []
        for _, r in qf_rows.iterrows():
            a = resolve(r["team_a"])
            b = resolve(r["team_b"])
            pairs.append((a, b))

        return pairs if len(pairs) == 4 else None

    # Semifinal template
    def semi_pairs(qw):
        return [(qw[0], qw[2]), (qw[3], qw[1])]

    step = max(1, n_iters // 100)

    # Use one-row-per-match aware points from current results
    groups_done, points_done = detect_groups_complete(results, teams)

    # Build the set of ALREADY played group match keys (unordered pairs)
    played_keys = set()
    if len(results):
        cur = results[(results["season"] == 2026) & (results["stage"].str.lower() == "group")]
        for _, rr in cur.iterrows():
            played_keys.add(tuple(sorted([rr["team"], rr["opponent"]])))

    # --------------------
    # Monte Carlo loop
    # --------------------
    for i in range(1, n_iters + 1):
        if show_progress and (i % step == 0 or i == n_iters):
            progress_bar(i, n_iters)

        # ------------------------
        # GROUP STAGE
        # ------------------------
        # Always start from current real points; then simulate only remaining fixtures
        points = points_done.copy()

        group_fx = fixtures[fixtures["stage"] == "group"]

        for _, r in group_fx.iterrows():
            a = r["team_a"]
            b = r["team_b"]
            key = tuple(sorted([a, b]))

            # Skip fixtures that have been played (present in results)
            if key in played_keys:
                continue

            venue = r["venue"]
            nrp   = float(r["nr_prob"])

            # Rain-based NR (global)
            if rng.random() < rain_prob:
                points[a] = points.get(a, 0) + 1
                points[b] = points.get(b, 0) + 1
                continue

            # Fixture-specific NR (per CSV)
            if rng.random() < nrp:
                points[a] = points.get(a, 0) + 1
                points[b] = points.get(b, 0) + 1
                continue

            # Normal result
            p_a = match_prob(a, b, "Group", venue, feat_map, res_dir, h2h_fallback)
            winner = a if rng.random() < p_a else b
            points[winner] = points.get(winner, 0) + 2


        # ------------------------
        # RANK GROUPS
        # ------------------------
        A_group = [t for t in teams_list if group_map[t] == "A"]
        B_group = [t for t in teams_list if group_map[t] == "B"]

        # PRE-LOCK POSITION SEEDS
        A_ranks = apply_position_locks(points, A_group, pos_locks["A"], tie_break, rating_map, nrr_map)
        B_ranks = apply_position_locks(points, B_group, pos_locks["B"], tie_break, rating_map, nrr_map)
        
        #print("A_ranks:", A_ranks)
        #print("B_ranks:", B_ranks)

        # All group qualifiers
        for t in A_ranks[:4] + B_ranks[:4]:
            qualify[t] += 1

        # ------------------------
        # QUARTER-FINALS
        # ------------------------
        if use_ko_fixtures:
            qfs = build_qf_pairs_from_fixtures(A_ranks, B_ranks)
        else:
            qfs = None

        if qfs is None:
            qfs = [
                (A_ranks[0], B_ranks[3]),
                (A_ranks[1], B_ranks[2]),
                (B_ranks[1], A_ranks[2]),
                (B_ranks[0], A_ranks[3]),
            ]

        ko_math = compute_knockout_status(qfs, results)

        for t, st in ko_math.items():
            if st["Q_SF"]: qualified_sf.add(t)
            if st["E_SF"]: eliminated_sf.add(t)

            if st["Q_F"]: qualified_f.add(t)
            if st["E_F"]: eliminated_f.add(t)

            if st["Q_W"]: qualified_w.add(t)
            if st["E_W"]: eliminated_w.add(t)

        qf_winners = []
        for a, b in qfs:

            #print("LOOKUP:", a, b, get_knockout_winner(a, b, results))

            # ---- NEW: Use home venue from fixtures here ----
            # Find fixture row matching team_a/team_b in QF template
            fx_row = fixtures[
                (fixtures["team_a"] == a) &
                (fixtures["team_b"] == b) &
                (fixtures["stage"].str.lower() == "knockout")
            ]

            if len(fx_row):
                venue = fx_row.iloc[0]["venue"]        # e.g. "Holyhead"
            else:
                venue = "Neutral"                      # Fallback if missing

            # ----- NEW: check if actual QF result exists -----
            real_winner = get_knockout_winner(a, b, results)

            if real_winner is not None:
                # Lock the winner
                qf_winners.append(real_winner)
                semi[real_winner] += 1
                continue  # skip simulation for this fixture

            # Otherwise simulate as normal
            p_a = match_prob(a, b, "Knockout", venue, feat_map, res_dir, h2h_fallback)
            w = a if rng.random() < p_a else b
            qf_winners.append(w)
            semi[w] += 1

        # ------------------------
        # SEMI-FINALS
        # ------------------------
        sfs = semi_pairs(qf_winners)
        sf_winners = []
        for a, b in sfs:
            real_winner = get_knockout_winner(a, b, results)
            if real_winner is not None:
                sf_winners.append(real_winner)
                final[real_winner] += 1
                continue

            p_a = match_prob(a, b, "Knockout", "Neutral", feat_map, res_dir, h2h_fallback)
            w = a if rng.random() < p_a else b
            sf_winners.append(w)
            final[w] += 1

        # ------------------------
        # FINAL
        # ------------------------
        a, b = sf_winners

        real_winner = get_knockout_winner(a, b, results)
        if real_winner is not None:
            champion = real_winner
            champ[champion] += 1
        else:
            p_a = match_prob(a, b, "Knockout", "Neutral", feat_map, res_dir, h2h_fallback)
            champion = a if rng.random() < p_a else b
            champ[champion] += 1

    if show_progress:
        sys.stdout.write("\n")
        sys.stdout.flush()

    # ------------------------
    # BUILD RESULTS TABLE
    # ------------------------
    res = pd.DataFrame({
        "team": teams_list,
        "qualify_pct": [100 * qualify[t] / n_iters for t in teams_list],
        "semi_pct":    [100 * semi[t]    / n_iters for t in teams_list],
        "final_pct":   [100 * final[t]   / n_iters for t in teams_list],
        "win_pct":     [100 * champ[t]   / n_iters for t in teams_list],
    })

    res = res.sort_values("win_pct", ascending=False)
    return (
        res,
        qualified_sf,
        eliminated_sf,
        qualified_f,
        eliminated_f,
        qualified_w,
        eliminated_w,
    )
    
# --------------------
# PRINT HELPERS (Q/E, CLIPPING, CSV)
# --------------------

def print_mode(
    res,
    mode,
    odds_format,
    show_percent,
    n_iters,
    export_csv,
    qualified,
    eliminated,
    qualified_sf=None,
    eliminated_sf=None,
    qualified_f=None,
    eliminated_f=None,
    qualified_w=None,
    eliminated_w=None
):
    """
    Prints qualification/semis/final/winner odds.
    Applies:
      - clipping of simulation artefacts (no fake 100% unless Q)
      - Q/E overrides
      - CSV export
    """

    df = res.copy()

    # -------------
    # Clip simulation outputs to avoid 0/100 artefacts when Monte Carlo is small
    # -------------
    eps = 1.0 / max(1, n_iters)

    if qualified is None:
        qualified = set()
    if eliminated is None:
        eliminated = set()

    def clip_prob(row, col):
        team = row["team"]
        p = row[col] / 100.0

        # Mathematically locked teams keep exact 0 or 100
        if team in qualified or team in eliminated:
            return p

        # Otherwise clip to avoid misleading artefacts
        return min(1 - eps, max(eps, p))

    for col in ["qualify_pct", "semi_pct", "final_pct", "win_pct"]:
        if col in df.columns:
            df[col] = df.apply(lambda r: 100.0 * clip_prob(r, col), axis=1)

    # -------------
    # Apply odds formatting (greatly simplified by helper)
    # AND collect final output table "out"
    # -------------

    def fmt_column(col):
        probs = df[col] / 100.0
        df[col + "_odds"] = [format_prob(p, odds_format) for p in probs]
        if show_percent:
            df[col] = [f"{v:.2f}%" for v in df[col]]
        else:
            df.drop(columns=[col], inplace=True)

    if mode == "qualification":
        df = df.sort_values("qualify_pct", ascending=False)
        fmt_column("qualify_pct")
        out = df[["team", "qualify_pct_odds"] + (["qualify_pct"] if show_percent else [])]

    elif mode == "semis":
        df = df.sort_values("semi_pct", ascending=False)
        fmt_column("semi_pct")
        out = df[["team", "semi_pct_odds"] + (["semi_pct"] if show_percent else [])]

    elif mode == "winners":
        df = df.sort_values("win_pct", ascending=False)
        fmt_column("win_pct")
        out = df[["team", "win_pct_odds"] + (["win_pct"] if show_percent else [])]

    else:  # full table
        df = df.sort_values("win_pct", ascending=False)
        for col in ["qualify_pct", "semi_pct", "final_pct", "win_pct"]:
            fmt_column(col)
        out = df[
            [
                "team",
                "qualify_pct_odds", "semi_pct_odds", "final_pct_odds", "win_pct_odds"
            ]
            + (["qualify_pct", "semi_pct", "final_pct", "win_pct"] if show_percent else [])
        ]

    # --------------------
    # Q/E OVERRIDES (APPLIED TO *out*, NOT df)
    # --------------------
    if mode in ("qualification", "full"):
        
        # 2b. For mathematically eliminated teams, force all later-stage probs to 0
        for t in eliminated:
            # Force 0% for semi/final/win if those columns exist
            for col in ["semi_pct", "final_pct", "win_pct"]:
                # percentage column (if shown)
                if show_percent and col in out.columns:
                    out.loc[out["team"] == t, col] = "0.00%"

                # convert to odds column name
                odds_col = col.replace("_pct", "_odds")
                if odds_col in out.columns:
                    out.loc[out["team"] == t, odds_col] = format_prob(0.0, odds_format)

        # --------------------
        # Q/E OVERRIDES (GROUP + KNOCKOUT)
        # --------------------

        # -----------------------------------------------------
        # GROUP-STAGE Q/E (existing behaviour, unchanged)
        # -----------------------------------------------------
        if qualified:
            for t in qualified:
                out.loc[out["team"] == t, "qualify_pct_odds"] = "Q"
                if show_percent:
                    out.loc[out["team"] == t, "qualify_pct"] = "Q"

        if eliminated:
            for t in eliminated:
                mask = out["team"] == t

                # Set E in all pct/odds columns
                for col in ["qualify_pct_odds", "semi_pct_odds", "final_pct_odds", "win_pct_odds"]:
                    if col in out.columns:
                        out.loc[mask, col] = "E"

                if show_percent:
                    for col in ["qualify_pct", "semi_pct", "final_pct", "win_pct"]:
                        if col in out.columns:
                            out.loc[mask, col] = "E"


        # =====================================================
        #  KNOCKOUT Q/E (CASCADE LOGIC)
        # =====================================================

        # ---------- Guaranteed Champion (Q-W) ----------
        if qualified_w:
            for t in qualified_w:
                out.loc[out["team"] == t, "win_pct_odds"] = "Q-W"
                if show_percent:
                    out.loc[out["team"] == t, "win_pct"] = "Q-W"

                # Cascade upward
                out.loc[out["team"] == t, "final_pct_odds"] = "Q-F"
                out.loc[out["team"] == t, "semi_pct_odds"]  = "Q-SF"
                if show_percent:
                    out.loc[out["team"] == t, "final_pct"] = "Q-F"
                    out.loc[out["team"] == t, "semi_pct"]  = "Q-SF"


        # ---------- Guaranteed Finalist (Q-F) ----------
        if qualified_f:
            for t in qualified_f:
                out.loc[out["team"] == t, "final_pct_odds"] = "Q-F"
                if show_percent:
                    out.loc[out["team"] == t, "final_pct"] = "Q-F"

                # Cascade upward
                out.loc[out["team"] == t, "semi_pct_odds"] = "Q-SF"
                if show_percent:
                    out.loc[out["team"] == t, "semi_pct"] = "Q-SF"


        # ---------- Guaranteed Semi-Finalist (Q-SF) ----------
        if qualified_sf:
            for t in qualified_sf:
                out.loc[out["team"] == t, "semi_pct_odds"] = "Q-SF"
                if show_percent:
                    out.loc[out["team"] == t, "semi_pct"] = "Q-SF"



        # =====================================================
        #  KNOCKOUT ELIMINATION CASCADE
        # =====================================================

        # ---------- Eliminated at QF (E-SF) ----------
        if eliminated_sf:
            for t in eliminated_sf:
                # E-SF cascades downward to final + winner
                for col in ["semi_pct_odds", "final_pct_odds", "win_pct_odds"]:
                    out.loc[out["team"] == t, col] = "E-SF"

                if show_percent:
                    for col in ["semi_pct", "final_pct", "win_pct"]:
                        out.loc[out["team"] == t, col] = "E-SF"


        # ---------- Eliminated at SF (E-F) ----------
        if eliminated_f:
            for t in eliminated_f:
                out.loc[out["team"] == t, "final_pct_odds"] = "E-F"
                out.loc[out["team"] == t, "win_pct_odds"]  = "E-F"

                if show_percent:
                    out.loc[out["team"] == t, "final_pct"] = "E-F"
                    out.loc[out["team"] == t, "win_pct"]  = "E-F"


        # ---------- Eliminated at Final (E-W) ----------
        if eliminated_w:
            for t in eliminated_w:
                out.loc[out["team"] == t, "win_pct_odds"] = "E-W"
                if show_percent:
                    out.loc[out["team"] == t, "win_pct"] = "E-W"

        # 3. Do NOT convert 100% simulation results to Q
        #    Only adjust percentages for non-Q/E teams
        for idx, row in out.iterrows():
            t = row["team"]
            if t in qualified or t in eliminated:
                continue  # already Q or E, do nothing

            # For non-qualified teams:
            # If simulation gave 100%, leave "100.00%" intact.
            # If simulation gave 0%, leave "0.00%" intact.
            # No replacement with Q/E.
            pass

    # --------------------
    # CSV EXPORT
    # --------------------
    
    if export_csv:
        # Make a full CSV snapshot (keep df logic)
        csv_df = res.copy()
        sort_col = {
            "qualification": "qualify_pct",
            "semis": "semi_pct",
            "winners": "win_pct",
            "full": "win_pct"
        }[mode]

        csv_df = csv_df.sort_values(sort_col, ascending=False)

        # Compute odds
        for col in ["qualify_pct", "semi_pct", "final_pct", "win_pct"]:
            probs = csv_df[col] / 100.0
            csv_df[col.replace("_pct", "_odds")] = [format_prob(p, odds_format) for p in probs]

        # Always use exactly 2 DP (as strings)
        for pctcol in ["qualify_pct", "semi_pct", "final_pct", "win_pct"]:
            csv_df[pctcol] = csv_df[pctcol].map(lambda v: f"{v:.5f}")

        # Select final export columns
        if mode == "qualification":
            csv_out = csv_df[["team", "qualify_pct", "qualify_odds"]]
        elif mode == "semis":
            csv_out = csv_df[["team", "semi_pct", "semi_odds"]]
        elif mode == "winners":
            csv_out = csv_df[["team", "win_pct", "win_odds"]]
        else:
            csv_out = csv_df[
                [
                    "team", "qualify_pct", "semi_pct",
                    "final_pct", "win_pct",
                    "qualify_odds", "semi_odds", "final_odds", "win_odds"
                ]
            ]

        # ------------------------------------
        # APPLY Q/E OVERRIDES (GROUP + KNOCKOUT)
        # ------------------------------------

        # ---- GROUP-STAGE Q ----
        if qualified:
            for t in qualified:
                # group qualification
                csv_out.loc[csv_out["team"] == t, "qualify_pct"] = "100.00"
                csv_out.loc[csv_out["team"] == t, "qualify_odds"] = "Q"

        # ---- GROUP-STAGE E ----
        if eliminated:
            for t in eliminated:
                mask = csv_out["team"] == t

                # percentages forced to zero
                for col in ["qualify_pct", "semi_pct", "final_pct", "win_pct"]:
                    if col in csv_out.columns:
                        csv_out.loc[mask, col] = "0.00"

                # odds forced to E
                for col in ["qualify_odds", "semi_odds", "final_odds", "win_odds"]:
                    if col in csv_out.columns:
                        csv_out.loc[mask, col] = "E"


        # ---- KO: SEMI-FINAL Q/E ----
        if qualified_sf:
            for t in qualified_sf:
                if "semi_pct" in csv_out.columns:
                    csv_out.loc[csv_out["team"] == t, "semi_pct"] = "100.00"
                if "semi_odds" in csv_out.columns:
                    csv_out.loc[csv_out["team"] == t, "semi_odds"] = "Q-SF"

        if eliminated_sf:
            for t in eliminated_sf:
                mask = csv_out["team"] == t
                
                
                # percentages forced to zero
                for col in ["semi_pct", "final_pct", "win_pct"]:
                    if col in csv_out.columns:
                        csv_out.loc[mask, col] = "0.00"

                # odds forced to E
                for col in ["semi_odds", "final_odds", "win_odds"]:
                    if col in csv_out.columns:
                        csv_out.loc[mask, col] = "E"
                #if "semi_pct" in csv_out.columns:
                    #csv_out.loc[mask, "semi_pct"] = "0.00"
                #if "semi_odds" in csv_out.columns:
                    #csv_out.loc[mask, "semi_odds"] = "E-SF"


        # ---- KO: FINAL Q/E ----
        if qualified_f:
            for t in qualified_f:
                if "final_pct" in csv_out.columns:
                    csv_out.loc[csv_out["team"] == t, "final_pct"] = "100.00"
                if "final_odds" in csv_out.columns:
                    csv_out.loc[csv_out["team"] == t, "final_odds"] = "Q-F"

        if eliminated_f:
            for t in eliminated_f:
                mask = csv_out["team"] == t
                
                for col in ["final_pct", "win_pct"]:
                    if col in csv_out.columns:
                        csv_out.loc[mask, col] = "0.00"

                # odds forced to E
                for col in ["final_odds", "win_odds"]:
                    if col in csv_out.columns:
                        csv_out.loc[mask, col] = "E"
                #if "final_pct" in csv_out.columns:
                #    csv_out.loc[mask, "final_pct"] = "0.00"
                #if "final_odds" in csv_out.columns:
                #    csv_out.loc[mask, "final_odds"] = "E-F"


        # ---- KO: WINNER Q/E ----
        if qualified_w:
            for t in qualified_w:
                if "win_pct" in csv_out.columns:
                    csv_out.loc[csv_out["team"] == t, "win_pct"] = "100.00"
                if "win_odds" in csv_out.columns:
                    csv_out.loc[csv_out["team"] == t, "win_odds"] = "Q-W"

        if eliminated_w:
            for t in eliminated_w:
                mask = csv_out["team"] == t
                if "win_pct" in csv_out.columns:
                    csv_out.loc[mask, "win_pct"] = "0.00"
                if "win_odds" in csv_out.columns:
                    csv_out.loc[mask, "win_odds"] = "E-W"

        csv_out.to_csv(export_csv, index=False)
        print(f"Saved CSV to: {export_csv}")

    # --------------------
    # FINAL PRINT
    # --------------------
    print(out.to_string(index=False))
    print(f"\nIterations: {n_iters}")


# --------------------
# SINGLE MATCH ODDS
# --------------------

def print_single_match(
    team_a: str,
    team_b: str,
    stage: str,
    venue: str,
    teams: pd.DataFrame,
    feat: pd.DataFrame,
    results: pd.DataFrame,
    h2h_fallback: pd.DataFrame,
    odds_format: str,
    show_percent: bool,
    export_csv: str | None
):
    feat_map = {row["team"]: row for _, row in feat.iterrows()}
    res_dir = to_directed_results(results)

    for t in (team_a, team_b):
        if t not in feat_map:
            raise ValueError(f"Team '{t}' not found in teams.csv.")

    if stage not in ("Group", "Knockout"):
        raise ValueError("stage must be 'Group' or 'Knockout'")

    if venue not in ("Neutral", team_a, team_b):
        raise ValueError("venue must be 'Neutral' or one of the two teams")

    p = match_prob(team_a, team_b, stage, venue, feat_map, res_dir, h2h_fallback)

    a_odds = format_prob(p, odds_format)
    b_odds = format_prob(1 - p, odds_format)

    a_pct = f"{100.0*p:.2f}%"
    b_pct = f"{100.0*(1 - p):.2f}%"

    print(f"{team_a} vs {team_b} | stage={stage} | venue={venue}")
    if show_percent:
        print(f"Odds: {team_a} {a_odds} ({a_pct})  |  {team_b} {b_odds} ({b_pct})")
    else:
        print(f"Odds: {team_a} {a_odds}  |  {team_b} {b_odds}")

    if export_csv:
        pd.DataFrame({
            "team": [team_a, team_b],
            "win_prob": [p, 1 - p],
            "odds": [a_odds, b_odds],
            "percent": [a_pct, b_pct] if show_percent else [None, None]
        }).to_csv(export_csv, index=False)
        print(f"Saved CSV to: {export_csv}")
        
# --------------------
# MAIN ENTRYPOINT
# --------------------

def main():
    parser = argparse.ArgumentParser(description="Print tournament odds or single match odds to screen.")

    parser.add_argument("--init-templates", action="store_true",
                        help="Create editable CSV templates.")

    parser.add_argument("--iters", type=int, default=20000,
                        help="Monte Carlo iterations (default 20000).")

    parser.add_argument("--mode", type=str, default="full",
                        choices=["qualification", "semis", "winners", "full", "match"],
                        help="Which odds to print.")

    parser.add_argument("--tie-break", type=str, default="random",
                        choices=["rating", "random"],
                        help="Tie-break for equal points in groups.")

    parser.add_argument("--match", type=str, default="",
                        help='Format: "Team A vs Team B"')

    parser.add_argument("--stage", type=str, default="Group",
                        help="Single match: Group or Knockout.")

    parser.add_argument("--venue", type=str, default="Neutral",
                        help="Single match venue: Neutral or a team name.")

    parser.add_argument("--odds-format", type=str, default="percent",
                        choices=["percent", "decimal", "fractional", "american"],
                        help="Output odds format.")

    parser.add_argument("--fractional-style", type=str, default="precise",
                        choices=["precise", "simple"],
                        help="Fractional odds style.")

    parser.add_argument("--show-percent", action="store_true",
                        help="Also show the percentage alongside odds.")

    parser.add_argument("--progress", action="store_true",
                        help="Show a progress bar during simulation.")
                        
    parser.add_argument(
    "--use-ko-fixtures",
    action="store_true",
    help="Use Quarter-Final pairings from fixtures.csv (stage=Knockout) if available; otherwise fall back to seeded bracket.")                    

    parser.add_argument("--rain-prob", type=float, default=0.0,
        help="Rain probability for each group match (0.05 = 5%). Knockouts ignore rain.")

    parser.add_argument("--export-csv", type=str, default="",
                        help="Path to export CSV (optional).")

    args = parser.parse_args()

    global FRACTIONAL_STYLE
    FRACTIONAL_STYLE = args.fractional_style

    if args.init_templates:
        init_templates()

    
    teams, fixtures, hist, results, h2h_fallback = load_data()

    # build dynamic recency weights from available seasons
    global RECENCY_WEIGHTS
    RECENCY_WEIGHTS = compute_dynamic_recency_weights(hist, decay=0.7)

    global H2H_WEIGHTS

    # Build H2H recency weights from all seasons present in results
    all_h2h_seasons = sorted(results["season"].unique())
    H2H_WEIGHTS = compute_h2h_recency_weights(all_h2h_seasons, decay=0.7)

    feat = build_features(teams, hist, results)


    export_csv = args.export_csv.strip() or None

    # If user wants a single match
    if args.mode == "match":
        if not args.match or " vs " not in args.match:
            raise ValueError('Provide --match "Team A vs Team B"')

        a, b = [s.strip() for s in args.match.split(" vs ", 1)]
        print_single_match(
            a, b,
            args.stage,
            args.venue,
            teams,
            feat,
            results,
            h2h_fallback,
            args.odds_format,
            args.show_percent,
            export_csv
        )
        return

    # -----------------------------
    # 1. SIMULATE TOURNAMENT
    # -----------------------------
    (
        res,
        qualified_sf,
        eliminated_sf,
        qualified_f,
        eliminated_f,
        qualified_w,
        eliminated_w,
    ) = simulate(
        teams,
        fixtures,
        feat,
        results,
        h2h_fallback,
        n_iters=args.iters,
        tie_break=args.tie_break,
        show_progress=args.progress,
        use_ko_fixtures=args.use_ko_fixtures,
        rain_prob=args.rain_prob,
    )

    # -----------------------------
    # 2. GROUP-STAGE Q/E (MATH)
    # -----------------------------
    qualified_groups, eliminated_groups = compute_math_status(teams, fixtures, results, args.rain_prob)

    # -----------------------------
    # 3. PRINT TABLE (with all Q/E)
    # -----------------------------
    print_mode(
        res,
        args.mode,
        args.odds_format,
        args.show_percent,
        args.iters,
        export_csv,
        qualified_groups,
        eliminated_groups,
        qualified_sf,
        eliminated_sf,
        qualified_f,
        eliminated_f,
        qualified_w,
        eliminated_w
    )

if __name__ == "__main__":
    main()
    
# --------------------
# OPTIONAL UTILITIES
# --------------------

def add_status_column(out: pd.DataFrame, qualified: set[str] | None, eliminated: set[str] | None) -> pd.DataFrame:
    """
    Optional helper: returns a copy of 'out' with a 'status' column:
      - 'Q' for mathematically qualified
      - 'E' for mathematically eliminated
      - '' otherwise
    Not called by default. Use if you want an explicit status column in output/CSV.
    """
    if out is None or "team" not in out.columns:
        return out

    q = qualified or set()
    e = eliminated or set()

    out2 = out.copy()
    out2["status"] = ""

    if len(q):
        out2.loc[out2["team"].isin(q), "status"] = "Q"
    if len(e):
        # do not overwrite 'Q' if both sets accidentally overlap
        mask = out2["team"].isin(e) & (out2["status"] == "")
        out2.loc[mask, "status"] = "E"

    return out2


# Example (not executed; for reference only):
# Inside print_mode(), just before final print/export:
#     out = add_status_column(out, qualified, eliminated)
# That will include a new 'status' column in the printed table and CSV (if you add it to the csv_out columns).

