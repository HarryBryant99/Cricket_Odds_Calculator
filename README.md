# Virtual Cricket Odds CLI (v2)

This CLI prints **tournament odds** or **single match odds** for your virtual cricket tournament.
It supports **partial simulations** (skip played fixtures), **in-memory head-to-head updates**, **automatic refresh of 2026 historical stats** from `recent_results.csv`, and **optional knockout fixtures** supplied in `fixtures.csv`.

---

## ✅ Highlights
- **Deduplication of results**: Avoids double counting if both perspectives are logged.
- **Historical refresh**: Recomputes and **persists** `historical.csv` (2026 `games_played`/`wins`) from `recent_results.csv`.
- **In-memory H2H**: Uses fresh results immediately; falls back to `head_to_head.csv` only when no recent data exists for a pair.
- **Partial simulation**: Starts from actual group points and **skips fixtures already played**.
- **Optional KO fixtures**: Provide QF/SF/Final rows in `fixtures.csv` and run with `--use-ko-fixtures` to **use your bracket** instead of generating it.
- **Odds formats**: percent, decimal, fractional (precise/simple), and American; CSV export; progress bar.

---

## CSV Inputs
Place these beside the script.

### `teams.csv`
```
team,group,rating,home_advantage
Swansea,A,87,5
Bala,A,80,5
```

### `fixtures.csv`
Group matches:
```
match_id,group,stage,round,team_a,team_b,venue,nr_prob
A_Swansea_vs_Bala,A,Group,,Swansea,Bala,Neutral,0.05
```
Optional **Knockout** matches (use with `--use-ko-fixtures`):
```
match_id,group,stage,round,team_a,team_b,venue,nr_prob
QF1_A1_vs_B4,,Knockout,QF1,Swansea,Bala,Neutral,0.00
QF2_A2_vs_B3,,Knockout,QF2,A_Team2,B_Team3,Neutral,0.00
QF3_B2_vs_A3,,Knockout,QF3,B_Team2,A_Team3,Neutral,0.00
QF4_B1_vs_A4,,Knockout,QF4,B_Team1,A_Team4,Neutral,0.00
SF1_W_QF1_vs_W_QF3,,Knockout,SF1,Swansea,B_Team2,Neutral,0.00
SF2_W_QF4_vs_W_QF2,,Knockout,SF2,B_Team1,A_Team2,Neutral,0.00
Final_W_SF1_vs_W_SF2,,Knockout,Final,Swansea,B_Team1,Neutral,0.00
```

### `historical.csv`
```
team,season,finish,games_played,wins
Swansea,2025,Group,5,2
Swansea,2024,Group,5,2
Swansea,2023,Semi,7,3
Swansea,2026,InProgress,0,0
```

### `recent_results.csv`
Winner-perspective rows (`result=W`), or washouts (`NR`) for groups:
2026‑03‑10,2026,Knockout,Quarter,Holyhead,Tylwch,W,Normal
```
date,season,stage,round,team,opponent,result,method
2026-01-05,2026,Group,,Swansea,Bala,W,Normal
```

### `head_to_head.csv` (fallback, optional)
```
team_a,team_b,games,wins_a
Swansea,Bala,6,4
Bala,Swansea,6,2
```

---

## Installation
- Python **3.9+**
- `pip install pandas numpy`

---

## Usage

### Generate templates (optional)
```bash
python tournament_odds_cli.py --init-templates
```

### Tournament odds – early tournament (KO unknown)
KO bracket generated automatically from group ranks each iteration.
```bash
python tournament_odds_cli.py --mode full --iters 50000 --progress   --odds-format fractional --fractional-style simple --show-percent   --export-csv odds.csv
```

### Tournament odds – later tournament (KO known)
Provide KO rows in `fixtures.csv` and enable the flag:
```bash
python tournament_odds_cli.py --mode full --iters 50000 --progress --use-ko-fixtures   --odds-format fractional --fractional-style simple --show-percent   --export-csv odds.csv --rain-prob 0.05

python tournament_odds_cli.py --mode full --iters 1000000 --progress --use-ko-fixtures   --odds-format fractional --fractional-style precise --show-percent   --export-csv odds.csv --rain-prob 0.05
```

### Single match odds
```bash
python tournament_odds_cli.py --mode match --match "Swansea vs Bala" --stage Group --venue Neutral   --odds-format fractional --fractional-style simple --show-percent
```

# Print pretty table with nice headers
python .\pretty_print_odds.py --in odds.csv --iters 1000

# Also save a formatted CSV
python .\pretty_print_odds.py --in odds.csv --out odds_pretty.csv --iters 1000


---

## Model details
- **Ratings** (1–100, fixed) are baseline strength.
- **Historical finish score**: Winner=5, RunnerUp=4, Semi=3, Quarter=2, Group=1 with recency weighting; 2026 `InProgress` doesn’t affect finish score.
- **Long-run win%** uses all seasons incl. 2026 to date (Laplace smoothing).
- **Recent form** uses last 5 matches (smoothed).
- **H2H priority** (2026 > past KO > overall) with smoothing; uses `head_to_head.csv` only when no recent H2H exists.
- **Home advantage** when `venue` equals a team; KO defaults to `Neutral` unless you specify otherwise in KO fixtures.
- **Washouts** (`nr_prob`) apply to **group** sims only (KO always produces a winner).

---

## Notes & tips
- Enter **one row per played match** in `recent_results.csv` (winner perspective). Do not add both `W` and `L` rows.
- Team strings must match across all files.
- When you log all 5 group matches per team, the sim effectively **starts from final group points** and runs only KO (or consumes KO fixtures directly with `--use-ko-fixtures`).
- If you add KO results to `recent_results.csv` (e.g., `stage=Knockout, round=SF`), they immediately influence H2H; if you want the model to **force** known KO outcomes (no simulation), we can add a flag.
