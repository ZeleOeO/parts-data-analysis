from __future__ import annotations
import sys
import textwrap

import pandas as pd

CSV_PATH = sys.argv[1] if len(sys.argv) > 1 else "parts_sample.csv"
W = 72

ID_COLUMNS = {"placement_id", "id", "uuid", "row_id"}
HIGH_CARDINALITY_THRESHOLD = 50
TOP_N_VALUES = 20


def banner(title: str, char: str = "═") -> None:
    print(f"\n\n{char * W}")
    print(f"  {title}")
    print(f"{char * W}")


def sub_banner(title: str) -> None:
    print(f"\n  {'─' * (W - 4)}")
    print(f"  {title}")
    print(f"  {'─' * (W - 4)}")


def bar(fraction: float, width: int = 26) -> str:
    filled = round(fraction * width)
    return "█" * filled + "░" * (width - filled)


def pct(n: int, total: int) -> str:
    return f"{n / total:.1%}" if total else "—"


def quality_flag(fraction: float) -> str:
    if fraction >= 0.8:
        return "[GOOD]"
    if fraction >= 0.4:
        return "[FAIR]"
    return "[POOR]"


def detect_separator(path: str) -> str:
    with open(path, "r", encoding="utf-8") as f:
        first_line = f.readline()
    return "|" if "|" in first_line else ","


def load(path: str) -> pd.DataFrame:
    sep = detect_separator(path)
    df = pd.read_csv(path, sep=sep, skipinitialspace=True, na_filter=False, dtype=str)
    for col in df.columns:
        df[col] = df[col].str.strip()
    return df


def classify_column(series: pd.Series, total: int) -> dict:
    n_unique = series.nunique(dropna=False)
    n_empty = int((series == "").sum())
    n_filled = total - n_empty
    fill_rate = n_filled / total if total else 0

    try:
        numeric = pd.to_numeric(series[series != ""], errors="coerce")
        is_numeric = numeric.notna().mean() > 0.8
    except Exception:
        is_numeric = False

    return {
        "n_unique": n_unique,
        "n_empty": n_empty,
        "n_filled": n_filled,
        "fill_rate": fill_rate,
        "is_numeric": is_numeric,
        "is_high_cardinality": n_unique > HIGH_CARDINALITY_THRESHOLD,
    }


def section_schema(df: pd.DataFrame) -> None:
    banner("COLUMN SCHEMA & FILL RATES")

    total = len(df)
    print(f"\n  Rows: {total:,}    Columns: {df.shape[1]}\n")
    print(f"  {'Column':<28} {'Unique':>7} {'Filled':>8} {'Empty':>7}  Fill%   Type        Bar")
    print(f"  {'─' * 80}")

    for col in df.columns:
        info = classify_column(df[col], total)
        is_id = col.lower() in ID_COLUMNS
        type_label = "ID" if is_id else ("numeric" if info["is_numeric"] else "text")
        if info["is_high_cardinality"] and not is_id:
            type_label += " (hi-card)"
        flag = quality_flag(info["fill_rate"]) if not is_id else "  "
        print(
            f"  {col:<28} {info['n_unique']:>7,} {info['n_filled']:>8,} {info['n_empty']:>7,}  "
            f"{info['fill_rate']:>5.1%}  {type_label:<14}  {bar(info['fill_rate'], 18)}  {flag}"
        )


def section_value_distributions(df: pd.DataFrame) -> None:
    total = len(df)

    for col in df.columns:
        if col.lower() in ID_COLUMNS:
            continue

        info = classify_column(df[col], total)
        counts = df[col].value_counts(dropna=False).head(TOP_N_VALUES)
        n_unique = info["n_unique"]

        banner(f"COLUMN: {col.upper()}", char="─")
        print(f"\n  Unique values  : {n_unique:,}")
        print(f"  Filled rows    : {info['n_filled']:,}  ({pct(info['n_filled'], total)})")
        print(f"  Empty rows     : {info['n_empty']:,}  ({pct(info['n_empty'], total)})")

        if info["is_numeric"] and info["n_filled"] > 0:
            numeric = pd.to_numeric(df[col][df[col] != ""], errors="coerce").dropna()
            if not numeric.empty:
                print(f"\n  Numeric stats:")
                print(f"    Min    : {numeric.min():,.4g}")
                print(f"    Max    : {numeric.max():,.4g}")
                print(f"    Mean   : {numeric.mean():,.4g}")
                print(f"    Median : {numeric.median():,.4g}")
                print(f"    Std    : {numeric.std():,.4g}")

        if info["is_high_cardinality"]:
            print(f"\n  ⚠  High cardinality ({n_unique:,} unique values) — showing top {TOP_N_VALUES}")
        else:
            print(f"\n  Showing all {min(n_unique, TOP_N_VALUES)} value(s):")

        print(f"\n  {'Value':<35} {'Count':>8}  {'Share':>8}  Bar")
        print(f"  {'─' * 72}")

        for val, count in counts.items():
            display = "(empty)" if val == "" else textwrap.shorten(str(val), width=33)
            flag = quality_flag(count / total) if count / total >= 0.01 else ""
            print(
                f"  {display:<35} {count:>8,}  {pct(count, total):>8}  "
                f"{bar(count / total, 22)}  {flag}"
            )

        if n_unique > TOP_N_VALUES:
            shown = counts.sum()
            remaining = total - shown
            print(f"\n  … {n_unique - TOP_N_VALUES:,} more values covering {remaining:,} rows  ({pct(remaining, total)})")


def section_summary(df: pd.DataFrame) -> None:
    banner("SUMMARY")

    total = len(df)
    n_cols = df.shape[1]
    shown_cols = [c for c in df.columns if c.lower() not in ID_COLUMNS]

    fully_empty_cols = [c for c in shown_cols if (df[c] == "").all()]
    low_fill_cols = [
        c for c in shown_cols
        if 0 < (df[c] == "").sum() / total <= 0.5
    ]
    high_fill_cols = [
        c for c in shown_cols
        if (df[c] != "").sum() / total >= 0.9
    ]

    print(f"""
  ┌──────────────────────────────────────────────────────────┐
  │  Total rows               : {total:>8,}                     │
  │  Columns (incl. ID cols)  : {n_cols:>8,}                     │
  │  Fully empty columns      : {len(fully_empty_cols):>8,}                     │
  │  Low fill (<50%) columns  : {len(low_fill_cols):>8,}                     │
  │  High fill (>90%) columns : {len(high_fill_cols):>8,}                     │
  └──────────────────────────────────────────────────────────┘
""")

    if fully_empty_cols:
        print(f"  Fully empty columns: {', '.join(fully_empty_cols)}")
    if low_fill_cols:
        print(f"  Low fill (<50%)    : {', '.join(low_fill_cols)}")


def main() -> None:
    print(f"\n{'═' * W}")
    print(f"  Luminovo · Column Value Distribution Analysis")
    print(f"  File: {CSV_PATH}")
    print(f"{'═' * W}")

    df = load(CSV_PATH)

    section_schema(df)
    section_value_distributions(df)
    section_summary(df)


if __name__ == "__main__":
    main()
