from __future__ import annotations
import sys

import pandas as pd

CSV_PATH = sys.argv[1] if len(sys.argv) > 1 else "parts_sample.csv"
W = 72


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


def load(path: str) -> pd.DataFrame:
    df = pd.read_csv(path, dtype=str).fillna("")
    df["manufacturer_name"] = df["manufacturer_name"].str.strip()
    return df


def build_cooccurrence_groups(df: pd.DataFrame) -> list[set[str]]:
    mpn_mfr_map = (
        df.groupby("mpn")["manufacturer_name"]
        .apply(lambda s: set(s.dropna().str.strip().unique()))
    )

    groups: list[set[str]] = []
    used: set[str] = set()

    for mpn_mfrs in mpn_mfr_map:
        overlap = mpn_mfrs & used
        if not overlap:
            groups.append(set(mpn_mfrs))
            used.update(mpn_mfrs)
        else:
            new = mpn_mfrs - used
            for group in groups:
                if group & mpn_mfrs:
                    group.update(new)
                    break
            else:
                if new:
                    groups.append(new)
            used.update(new)

    return [g for g in groups if g]


def section_overview(df: pd.DataFrame) -> None:
    banner("MANUFACTURER NAME ANALYSIS")

    total = len(df)
    mfr_counts = df["manufacturer_name"].value_counts()
    n_unique = len(mfr_counts)
    n_empty = int((df["manufacturer_name"] == "").sum())

    print(f"""
  Total rows             : {total:,}
  Unique mfr name strings: {n_unique:,}  (raw, includes spelling variants)
  Rows with empty name   : {n_empty:,}  ({pct(n_empty, total)})
""")


def section_frequency(df: pd.DataFrame) -> None:
    sub_banner("MANUFACTURER NAME FREQUENCY (all names, sorted by occurrence)")

    total = len(df)
    mfr_counts = df["manufacturer_name"].value_counts()

    print(f"\n  {'Manufacturer name':<38} {'Rows':>8}  {'Share':>8}  Bar")
    print(f"  {'─' * 74}")

    for name, count in mfr_counts.items():
        display = str(name)[:36] if name else "(empty)"
        flag = quality_flag(count / total)
        print(
            f"  {display:<38} {count:>8,}  {pct(count, total):>8}  "
            f"{bar(count / total, 22)}  {flag}"
        )


def section_cooccurrence_groups(df: pd.DataFrame) -> None:
    banner("MANUFACTURER CO-OCCURRENCE GROUPS (linked via shared MPNs)")

    total = len(df)
    mfr_counts = df["manufacturer_name"].value_counts()
    groups = build_cooccurrence_groups(df)

    multi_groups = sorted(
        [g for g in groups if len(g) > 1],
        key=lambda g: -sum(mfr_counts.get(m, 0) for m in g),
    )
    solo_groups = [g for g in groups if len(g) == 1]

    print(f"\n  Total co-occurrence groups : {len(groups):,}")
    print(f"  Groups with >1 name        : {len(multi_groups):,}  (likely spelling variants)")
    print(f"  Singleton groups           : {len(solo_groups):,}  (no shared MPNs with others)\n")

    if multi_groups:
        sub_banner("MULTI-NAME GROUPS — PROBABLE SPELLING VARIANTS")
        print(f"\n  {'Canonical (most common)':<32} {'Variants':>8}  {'Group rows':>11}  Variant names")
        print(f"  {'─' * 80}")

        for group in multi_groups:
            sorted_names = sorted(group, key=lambda m: -mfr_counts.get(m, 0))
            canonical = sorted_names[0]
            variants = sorted_names[1:]
            group_rows = sum(mfr_counts.get(m, 0) for m in group)
            variant_str = ", ".join(f"{v!r} ({mfr_counts.get(v, 0):,})" for v in variants)
            print(
                f"  {canonical:<32} {len(group):>8,}  {group_rows:>11,}  {variant_str}"
            )


def section_non_canonical(df: pd.DataFrame) -> None:
    banner("NON-CANONICAL NAME IMPACT")

    total = len(df)
    mfr_counts = df["manufacturer_name"].value_counts()
    groups = build_cooccurrence_groups(df)

    non_canonical_rows = 0
    non_canonical_names: list[tuple[str, str, int]] = []

    for group in groups:
        if len(group) <= 1:
            continue
        sorted_names = sorted(group, key=lambda m: -mfr_counts.get(m, 0))
        canonical = sorted_names[0]
        for variant in sorted_names[1:]:
            cnt = mfr_counts.get(variant, 0)
            non_canonical_rows += cnt
            non_canonical_names.append((variant, canonical, cnt))

    non_canonical_names.sort(key=lambda x: -x[2])

    print(f"\n  Rows using a non-canonical name : {non_canonical_rows:,}  ({pct(non_canonical_rows, total)})")
    print(f"  Distinct non-canonical strings  : {len(non_canonical_names):,}\n")

    if non_canonical_names:
        print(f"  {'Variant (non-canonical)':<35} {'→ Canonical':<28} {'Rows':>8}")
        print(f"  {'─' * 72}")
        for variant, canonical, cnt in non_canonical_names:
            print(f"  {variant:<35} → {canonical:<28} {cnt:>8,}")


def section_coverage_by_mfr(df: pd.DataFrame) -> None:
    if "fields_filled" not in df.columns:
        if all(c in df.columns for c in ("package", "mounting", "pin_count")):
            MISSING = {"n/a", "na", "?", "nan", "none", "tbd", "unknown", ""}
            for col in ("package", "mounting", "pin_count"):
                df[f"{col}_missing"] = df[col].apply(
                    lambda v: pd.isna(v) or str(v).strip().lower() in MISSING
                )
            df["fields_filled"] = sum(
                (~df[f"{col}_missing"]).astype(int)
                for col in ("package", "mounting", "pin_count")
            )
        else:
            return

    sub_banner("ATTRIBUTE COVERAGE BY MANUFACTURER (> 10 rows)")

    mfr = (
        df.groupby("manufacturer_name")
        .agg(
            rows=("placement_id", "count"),
            full=("fields_filled", lambda x: (x == 3).sum()),
        )
        .query("rows > 10")
        .sort_values("rows", ascending=False)
    )
    mfr["full_pct"] = mfr["full"] / mfr["rows"]

    print(f"\n  {'Manufacturer':<35} {'Rows':>8}  {'Covered':>8}  {'Coverage':>9}  Bar")
    print(f"  {'─' * 72}")

    for mfr_name, r in mfr.iterrows():
        flag = quality_flag(r["full_pct"])
        print(
            f"  {str(mfr_name):<35} {int(r['rows']):>8,}  {int(r['full']):>8,}  "
            f"{r['full_pct']:>8.1%}  {bar(r['full_pct'], 20)}  {flag}"
        )


def main() -> None:
    print(f"\n{'═' * W}")
    print(f"  Luminovo · Manufacturer Name Analysis")
    print(f"  File: {CSV_PATH}")
    print(f"{'═' * W}")

    df = load(CSV_PATH)

    section_overview(df)
    section_frequency(df)
    section_cooccurrence_groups(df)
    section_non_canonical(df)
    section_coverage_by_mfr(df)

    banner("SUMMARY")
    total = len(df)
    mfr_counts = df["manufacturer_name"].value_counts()
    groups = build_cooccurrence_groups(df)

    non_canonical_rows = 0
    for group in groups:
        if len(group) <= 1:
            continue
        sorted_names = sorted(group, key=lambda m: -mfr_counts.get(m, 0))
        for variant in sorted_names[1:]:
            non_canonical_rows += mfr_counts.get(variant, 0)

    print(f"""
  ┌──────────────────────────────────────────────────────────┐
  │  Total rows               : {total:>8,}                     │
  │  Unique mfr name strings  : {len(mfr_counts):>8,}                     │
  │  Co-occurrence groups     : {len(groups):>8,}                     │
  │  Probable variant groups  : {sum(1 for g in groups if len(g) > 1):>8,}                     │
  │  Rows using non-canonical : {non_canonical_rows:>8,}   {pct(non_canonical_rows, total):>7}        │
  └──────────────────────────────────────────────────────────┘
""")


if __name__ == "__main__":
    main()
