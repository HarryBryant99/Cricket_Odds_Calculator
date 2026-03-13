#!/usr/bin/env python3
"""
pretty_print_odds_capless.py (boxed output, nice headers, right-aligned odds & %, no cap)

Usage:
  python pretty_print_odds_capless.py --in odds.csv --out odds_pretty.csv --iters 500
"""

import argparse
import math
import pandas as pd

# === CONFIG ===
# Change this if you want a different absolute floor for zero-probability outcomes.
LONGSHOT_FLOOR = (1_000_000, 1)  # for example

# The maximum visible price you want; odds are capped to this display ceiling.
DISPLAY_CAP = (1_000_000, 1)

def _cap_fraction(num: int, den: int, cap: tuple[int,int]) -> tuple[int,int]:
    cap_num, cap_den = cap
    # if num/den > cap_num/cap_den
    if num * cap_den > cap_num * den:
        return cap_num, cap_den
    return num, den

# --- bookmaker ladder (no cap) ---
ODDS_ON = [
    (1,20), (1,16), (1,14), (1,12),
    (1,10),(1,9),(1,8),(2,15),(1,7),(2,13),(1,6),(2,11),(3,16),(1,5),(2,9),(3,13),
    (4,17),(2,7),(3,10),(1,3),(4,11),(7,20),(2,5),(9,20),(4,9),(1,2),(8,15),(4,7),
    (8,13),(4,6),(7,10),(3,4),(4,5),(5,6),(10,11),
    (4,9), (2,5), (8,15), (4,7), (8,13), (4,6), (7,10), (8,11), (5,6), (10,11),
]
EVENS = [(1,1)]
SHORTS = [
    (11,10),(6,5),(13,10),(7,5),(8,5),(3,2),(17,10),(13,8),(7,4),(9,5),(2,1),
    (11,5),(5,2),(13,5),(11,4),(3,1),(10,3),(7,2),(4,1),(9,2),(5,1),(11,2),(6,1)
]
LONGS = [
    (7,1),(8,1),(9,1),(10,1),(11,1),(12,1),(14,1),(16,1),(18,1),(20,1),(22,1),
    (25,1),(28,1),(33,1),(40,1),(45,1),(50,1),(66,1),(80,1),(100,1),(125,1),
    (150,1),(200,1),(250,1),(300,1),(400,1),(500,1),(600,1),(700,1),(800,1),(900,1),
    (1000,1),
    (1500,1),(2000,1),(2500,1),(3000,1),(4000,1),(5000,1),
    (7500,1),(10000,1),(15000,1),(20000,1),(25000,1),
    (30000,1),(40000,1),(50000,1),
    (75000,1),(100000,1),
    (200000,1),(300000,1),(400000,1),(500000,1),
    (750000,1),(1000000,1)
]

LADDER = ODDS_ON + EVENS + SHORTS + LONGS
_vals = sorted(set((num/den, num, den) for num,den in LADDER), key=lambda t: t[0])
LADDER = [(num, den) for _, num, den in _vals]

ODDS_COLS = ['qualify_odds','semi_odds','final_odds','win_odds']
PCT_COLS  = ['qualify_pct','semi_pct','final_pct','win_pct']

NICE_HEADERS = {
    'team': 'Team',
    'qualify_odds': 'Qualify Odds',
    'semi_odds': 'Semi Odds',
    'final_odds': 'Final Odds',
    'win_odds': 'Winner Odds',
    'qualify_pct': 'Qualify %',
    'semi_pct': 'Semi %',
    'final_pct': 'Final %',
    'win_pct': 'Win %'
}

# === UTILITIES ===

def _format_fraction(num: int, den: int) -> str:
    g = math.gcd(num, den)
    num //= g; den //= g
    return "EVS" if (num == 1 and den == 1) else f"{num}/{den}"

def _sanitize_infinite_token(s: str):
    ss = s.strip().upper()
    if "∞" in ss or ss in ("INF","INFINITY","∞/1","1/∞","1/INF","INF/1"):
        num, den = LONGSHOT_FLOOR
        return _format_fraction(num, den)
    return None

def parse_fractional_to_prob(s: str):
    s = s.strip().upper()
    if s in ('EVS','EVEN','EVENS','1/1'):
        return 0.5
    if "/" in s:
        try:
            num, den = s.split("/", 1)
            num = num.replace(",", "").strip()
            den = den.replace(",", "").strip()
            x = float(num) / float(den)
            return 1.0 / (1.0 + x)
        except Exception:
            return None
    return None

def parse_percent_to_prob(val) -> float | None:
    """Accept '99.40%' or numeric percent (e.g., 99.4) or None; return probability in [0,1] or None."""
    if val is None or (isinstance(val, float) and pd.isna(val)):
        return None
    if isinstance(val, str):
        s = val.strip()
        if s.endswith('%'):
            s = s[:-1].strip()
        try:
            return float(s) / 100.0
        except Exception:
            return None
    try:
        # assume it's already a percent number like 99.4
        return float(val) / 100.0
    except Exception:
        return None

def prob_to_fractional_bookmaker(val) -> str:
    # If it's a string, parse probability regardless of commas/spaces
    if isinstance(val, str):
        if val.endswith('%'):
            return val  # already a percentage string; leave it
        fix = _sanitize_infinite_token(val)
        if fix is not None:
            return fix
        p = parse_fractional_to_prob(val)
        if p is None:
            # non-parsable string → leave it unchanged
            return val
    else:
        p = float(val)

    # Zero or negative prob → floor odds
    if p <= 0.0:
        num, den = LONGSHOT_FLOOR
        return _format_fraction(num, den)

    # Clamp to avoid 1.0 → infinity
    eps = 1e-12
    p = max(min(p, 1 - eps), eps)

    # implied fractional odds
    x = (1.0 - p) / p

    # nearest ladder price
    best = None; best_err = float('inf')
    for num, den in LADDER:
        valf = num / den
        err = abs(valf - x)
        if err < best_err:
            best = (num, den); best_err = err

    num, den = best
    num, den = _cap_fraction(num, den, DISPLAY_CAP)
    return _format_fraction(num, den)

# --- dataframe formatting with floor logic ---
def format_df(df: pd.DataFrame, iters: int | None = None) -> pd.DataFrame:
    """
    Format odds and percentages for pretty printing.
    If `iters` is provided (>0), then for any metric where pct == 0% but odds are not 'E'/'Q',
    we floor the probability to 1/iters to compute a more meaningful longshot price.
    """
    out = df.copy()

    # 1) Canonicalize odds columns via bookmaker ladder (for non-overridden rows)
    # We'll further adjust zeros below using pct + iters
    for col in ODDS_COLS:
        if col in out.columns:
            out[col] = [prob_to_fractional_bookmaker(v) for v in out[col]]

    # 2) If we have iters and pct columns, apply the minimum floor for zeros (non-E)
    if iters and iters > 0:
        floor_p = 1.0 / float(iters)
        # Map odds col -> pct col name prefix
        pairs = [
            ("qualify_odds", "qualify_pct"),
            ("semi_odds",    "semi_pct"),
            ("final_odds",   "final_pct"),
            ("win_odds",     "win_pct"),
        ]
        for odds_col, pct_col in pairs:
            if odds_col not in out.columns or pct_col not in out.columns:
                continue
            for i in range(len(out)):
                cur_odds = str(out.at[i, odds_col])  # existing odds string like '499/1' or 'Q' or 'E'
                pct_val = out.at[i, pct_col]

                # Keep Q/E as-is
                if isinstance(cur_odds, str) and cur_odds.strip().upper() in ("Q", "E"):
                    continue
                # If pct is Q/E string, also keep
                if isinstance(pct_val, str) and pct_val.strip().upper() in ("Q", "E"):
                    continue

                p = parse_percent_to_prob(pct_val)
                if p is None:
                    continue

                if p == 0.0:
                    # Floor to 1/iters if zero but not eliminated
                    out.at[i, odds_col] = prob_to_fractional_bookmaker(floor_p)
                # else: leave the canonicalized odds already computed

    # 3) Format percentage columns to 2dp with '%' if they are numeric
    # --- ALWAYS FORMAT PERCENTAGES TO 2dp, EVEN IF THEY ARE STRINGS ---
# --- ALWAYS FORMAT PERCENTAGES TO 2dp, AND SHOW 'Q' / 'E' IF PRESENT ---
    for pct in ['qualify_pct','semi_pct','final_pct','win_pct']:
        if pct in out.columns:
            new_vals = []
            for val in out[pct]:

                # Pass Q/E straight through
                if isinstance(val, str) and val.strip().upper() in ("Q", "E"):
                    new_vals.append(val.strip().upper())
                    continue

                # Convert "xx.xx%" → float
                if isinstance(val, str):
                    s = val.strip()
                    if s.endswith("%"):
                        s = s[:-1].strip()
                    try:
                        p = float(s)
                        new_vals.append(f"{p:.2f}%")
                        continue
                    except:
                        new_vals.append(val)
                        continue

                # Convert numeric → format
                try:
                    p = float(val)
                    new_vals.append(f"{p:.2f}%")
                except:
                    new_vals.append(str(val))

            out[pct] = new_vals

    return out

# --- boxed printing ---
def _box_line(widths, left, mid, right, junction):
    parts = []
    for w in widths:
        parts.append("─" * w)
    return left + mid.join(parts) + right

def print_table_boxed(df: pd.DataFrame):
    cols = ['team'] + [c for c in ODDS_COLS if c in df.columns]
    pct_cols = []
    for pct in PCT_COLS:
        if pct in df.columns:
            pct_cols.append(pct)
            cols.append(pct)

    header = [NICE_HEADERS.get(c, c) for c in cols]
    rows = [[str(r[c]) for c in cols] for _, r in df.iterrows()]

    widths = [
        max(len(h), max((len(row[i]) for row in rows), default=0))
        for i, h in enumerate(header)
    ]

    right_align_cols = set(ODDS_COLS) | set(pct_cols)

    top = _box_line(widths, '┌', '┬', '┐', '┬')
    sep = _box_line(widths, '├', '┼', '┤', '┼')
    bot = _box_line(widths, '└', '┴', '┘', '┴')

    def fmt_row(vals):
        cells = []
        for i, v in enumerate(vals):
            col = cols[i]; w = widths[i]
            if col in right_align_cols:
                cells.append(v.rjust(w))
            else:
                cells.append(v.ljust(w))
        return "│" + "│".join(cells) + "│"

    print(top)
    print(fmt_row(header))
    print(sep)
    for row in rows:
        print(fmt_row(row))
    print(bot)

# --- main ---
def main():
    ap = argparse.ArgumentParser(description="Pretty-print odds CSV using bookmaker-style fractional prices (no cap).")
    ap.add_argument("--in", dest="in_csv", required=True, help="Input odds CSV.")
    ap.add_argument("--out", dest="out_csv", default="", help="Output CSV path (optional).")
    ap.add_argument("--iters", type=int, default=0,
                    help="Simulation iterations; if > 0, use 1/iters as the minimum non-zero probability for odds when % is 0 (except for 'E').")
    args = ap.parse_args()

    df = pd.read_csv(args.in_csv)

    # Normalize column names so we reliably detect odds/pct fields
    df.columns = (
        df.columns
            .str.strip()
            .str.replace("\ufeff", "", regex=False)
    )

    # ----------------------------
    # NEW: Sort by win %, final %, semi %, qualify %
    # ----------------------------
    if all(col in df.columns for col in ["win_pct", "final_pct", "semi_pct", "qualify_pct"]):
        df = df.sort_values(
            by=["win_pct", "final_pct", "semi_pct", "qualify_pct"],
            ascending=[False, False, False, False],
            ignore_index=True
        )

    pretty = format_df(df, iters=args.iters)

    if args.out_csv.strip():
        pretty.to_csv(args.out_csv, index=False)
        print(f"Saved pretty CSV to: {args.out_csv}")

    print_table_boxed(pretty)

if __name__ == "__main__":
    main()