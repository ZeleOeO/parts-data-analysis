from __future__ import annotations
import sys
from collections import defaultdict

import pandas as pd

CSV_PATH = sys.argv[1] if len(sys.argv) > 1 else "parts_sample.csv"

ATTR_FIELDS = ["package", "mounting", "pin_count"]
MISSING_VALUES = {"n/a", "na", "?", "nan", "none", "tbd", "unknown", ""}

W = 70


def banner(title: str, char: str = "═") -> None:
    print(f"\n\n{char * W}")
    print(f"  {title}")
    print(f"{char * W}")


def sub_banner(title: str) -> None:
    print(f"\n  {'─' * (W - 4)}")
    print(f"  {title}")
    print(f"  {'─' * (W - 4)}")


def bar(fraction: float, width: int = 24) -> str:
    filled = round(fraction * width)
    return "█" * filled + "░" * (width - filled)


def pct(n: int, total: int) -> str:
    return f"{n / total:.1%}" if total else "—"


def status(fraction: float) -> str:
    if fraction >= 0.9:
        return "[GOOD]"
    if fraction >= 0.5:
        return "[FAIR]"
    return "[POOR]"


def is_missing(val) -> bool:
    return pd.isna(val) or str(val).strip().lower() in MISSING_VALUES


def load(path: str) -> pd.DataFrame:
    df = pd.read_csv(path, dtype=str)
    for f in ATTR_FIELDS:
        df[f"{f}_missing"] = df[f].apply(is_missing)
    df["fields_filled"] = sum(~df[f"{f}_missing"] for f in ATTR_FIELDS)
    return df


def build_lookup(df: pd.DataFrame) -> tuple[dict, set]:
    covered = df[df["fields_filled"] == 3]
    lookup: dict[str, dict] = {}
    conflicts: set[str] = set()
    for mpn, group in covered.groupby("mpn"):
        combos = group[ATTR_FIELDS].drop_duplicates()
        if len(combos) == 1:
            lookup[str(mpn)] = combos.iloc[0].to_dict()
        else:
            conflicts.add(str(mpn))
    return lookup, conflicts


def propagate(df: pd.DataFrame, lookup: dict) -> pd.DataFrame:
    df = df.copy()
    for f in ATTR_FIELDS:
        df[f"{f}_original"] = df[f]

    sources = []
    field_gains: dict[str, int] = defaultdict(int)

    for idx, row in df.iterrows():
        if row["fields_filled"] == 3:
            sources.append("original")
            continue
        mpn = str(row["mpn"])
        if mpn not in lookup:
            sources.append("unresolvable")
            continue
        attrs = lookup[mpn]
        changed = False
        for f in ATTR_FIELDS:
            if row[f"{f}_missing"]:
                df.at[idx, f] = attrs[f]
                field_gains[f] += 1
                changed = True
        sources.append("mpn_propagation" if changed else "original")

    df["enrichment_source"] = sources

    for f in ATTR_FIELDS:
        df[f"{f}_missing"] = df[f].apply(is_missing)
    df["fields_filled"] = sum(~df[f"{f}_missing"] for f in ATTR_FIELDS)

    return df, field_gains


def section_lookup(lookup: dict, conflicts: set) -> None:
    banner("MPN GROUND TRUTH LOOKUP")
    print(f"""
  Consistent MPNs (used as ground truth)  : {len(lookup):,}
  Conflicting MPNs (skipped — ambiguous)  : {len(conflicts):,}
""")
    if conflicts:
        sub_banner("CONFLICTING MPNs (SKIPPED)")
        for mpn in sorted(conflicts):
            print(f"    {mpn}")


def section_coverage_delta(df_before: pd.DataFrame, df_after: pd.DataFrame) -> None:
    banner("COVERAGE BEFORE vs AFTER PROPAGATION")
    total = len(df_before)
    before = int((df_before["fields_filled"] == 3).sum())
    after = int((df_after["fields_filled"] == 3).sum())
    gained = after - before

    print(f"""
  Total rows        : {total:,}

  Before  : {before:>7,}  ({pct(before, total)})  {bar(before / total)}
  After   : {after:>7,}  ({pct(after, total)})  {bar(after / total)}
  Gained  : +{gained:>6,}  (+{pct(gained, total)})
""")


def section_field_gains(field_gains: dict, total: int) -> None:
    sub_banner("GAINS PER ATTRIBUTE FIELD")
    print(f"\n  {'Field':<15} {'Rows Filled':>11}  {'Share of total':>14}  Bar")
    print(f"  {'─' * 58}")
    for f in ATTR_FIELDS:
        n = field_gains.get(f, 0)
        print(f"  {f:<15} {n:>11,}  {pct(n, total):>14}  {bar(n / total, 20)}")


def section_source_breakdown(df_after: pd.DataFrame) -> None:
    sub_banner("ENRICHMENT SOURCE BREAKDOWN")
    total = len(df_after)
    counts = df_after["enrichment_source"].value_counts()

    labels = {
        "original": "Original (already full)",
        "mpn_propagation": "Filled via MPN propagation",
        "unresolvable": "Unresolvable (no match found)",
    }
    print(f"\n  {'Source':<35} {'Rows':>7}  {'Share':>7}  Bar")
    print(f"  {'─' * 66}")
    for key, label in labels.items():
        n = int(counts.get(key, 0))
        print(f"  {label:<35} {n:>7,}  {pct(n, total):>7}  {bar(n / total, 18)}")


def section_tenant_delta(df_before: pd.DataFrame, df_after: pd.DataFrame) -> None:
    if "tenant_id" not in df_before.columns:
        return
    banner("COVERAGE CHANGE BY TENANT")

    tenants = df_before["tenant_id"].unique()
    print(f"\n  {'Tenant':<14} {'Rows':>5}  {'Before':>7} {'After':>7} {'Gained':>7}  Before Bar           After Bar")
    print(f"  {'─' * W}")

    for tid in sorted(tenants):
        mask = df_before["tenant_id"] == tid
        n = int(mask.sum())
        b = int((df_before.loc[mask, "fields_filled"] == 3).sum())
        a = int((df_after.loc[mask, "fields_filled"] == 3).sum())
        g = a - b
        print(
            f"  {str(tid):<14} {n:>5,}  {pct(b, n):>7} {pct(a, n):>7} {f'+{pct(g, n)}':>7}  "
            f"{bar(b / n, 16)}  {bar(a / n, 16)}"
        )


def section_manufacturer_delta(df_before: pd.DataFrame, df_after: pd.DataFrame) -> None:
    if "manufacturer_name" not in df_before.columns:
        return
    banner("COVERAGE CHANGE BY MANUFACTURER (> 10 rows)")

    mfr_before = (
        df_before.groupby("manufacturer_name")
        .agg(rows=("placement_id", "count"), full_b=("fields_filled", lambda x: (x == 3).sum()))
    )
    mfr_after = (
        df_after.groupby("manufacturer_name")["fields_filled"]
        .apply(lambda x: (x == 3).sum())
        .rename("full_a")
    )
    mfr = mfr_before.join(mfr_after).query("rows > 10")
    mfr["before_pct"] = mfr["full_b"] / mfr["rows"]
    mfr["after_pct"] = mfr["full_a"] / mfr["rows"]
    mfr["gained"] = mfr["full_a"] - mfr["full_b"]
    mfr = mfr.sort_values("gained", ascending=False)

    print(f"\n  {'Manufacturer':<32} {'Rows':>5}  {'Before':>7} {'After':>7} {'Gained':>7}  Before          After")
    print(f"  {'─' * W}")

    for name, r in mfr.iterrows():
        n = int(r["rows"])
        gained_str = f"+{int(r['gained']):,}" if r["gained"] > 0 else str(int(r["gained"]))
        print(
            f"  {str(name):<32} {n:>5,}  {r['before_pct']:>6.1%} {r['after_pct']:>7.1%} {gained_str:>7}  "
            f"{bar(r['before_pct'], 13)}  {bar(r['after_pct'], 13)}"
        )


def section_unresolvable(df_after: pd.DataFrame) -> None:
    sub_banner("UNRESOLVABLE ROWS (no MPN in ground truth)")

    unres = df_after[
        (df_after["fields_filled"] < 3) & (df_after["enrichment_source"] == "unresolvable")
    ]
    total_unres = len(unres)

    if total_unres == 0:
        print("\n  All rows were resolved.")
        return

    print(f"\n  {total_unres:,} rows remain uncovered (MPN not found in ground truth)\n")

    by_mfr = unres["manufacturer_name"].value_counts().head(20)
    print(f"  {'Manufacturer':<35} {'Rows':>6}")
    print(f"  {'─' * 44}")
    for mfr, cnt in by_mfr.items():
        print(f"  {str(mfr):<35} {cnt:>6,}")


def section_sample_changes(df_before: pd.DataFrame, df_after: pd.DataFrame) -> None:
    sub_banner("SAMPLE PROPAGATED ROWS (up to 15)")

    changed_mask = df_after["enrichment_source"] == "mpn_propagation"
    sample = df_after[changed_mask].head(15)

    if sample.empty:
        print("\n  No rows were propagated.")
        return

    print(f"\n  {'MPN':<16} {'Manufacturer':<22} {'pkg before':<14} {'pkg after':<14} {'Fields before':>13}")
    print(f"  {'─' * 82}")
    for idx, r in sample.iterrows():
        pkg_b = str(df_before.at[idx, "package"])
        pkg_a = str(r["package"])
        mfr = str(r["manufacturer_name"])[:20]
        f_before = int(df_before.at[idx, "fields_filled"])
        print(f"  {str(r['mpn']):<16} {mfr:<22} {pkg_b:<14} {pkg_a:<14} {f_before:>13}")


def section_summary(df_before: pd.DataFrame, df_after: pd.DataFrame, lookup: dict, conflicts: set) -> None:
    banner("SUMMARY SCORECARD", char="═")
    total = len(df_before)
    before = int((df_before["fields_filled"] == 3).sum())
    after = int((df_after["fields_filled"] == 3).sum())
    gained = after - before
    propagated = int((df_after["enrichment_source"] == "mpn_propagation").sum())
    unresolvable = int((df_after["enrichment_source"] == "unresolvable").sum())

    print(f"""
  ┌─────────────────────────────────────────────────────────────────┐
  │  PROPAGATION SUMMARY                                            │
  │                                                                 │
  │  Total rows                      : {total:>8,}                  │
  │  Ground truth MPNs               : {len(lookup):>8,}                  │
  │  Conflicting MPNs (skipped)      : {len(conflicts):>8,}                  │
  │                                                                 │
  │  Coverage before                 : {before:>8,}   {pct(before, total):>7}           │
  │  Coverage after                  : {after:>8,}   {pct(after, total):>7}  {status(after / total)}  │
  │  Net gain                        : {f'+{gained:,}':>8}   {f'+{pct(gained, total)}':>7}           │
  │                                                                 │
  │  Rows enriched via propagation   : {propagated:>8,}                  │
  │  Rows unresolvable               : {unresolvable:>8,}                  │
  └─────────────────────────────────────────────────────────────────┘
""")


def main() -> None:
    print(f"\n{'═' * W}")
    print(f"  Luminovo · MPN Attribute Propagation Fix")
    print(f"  File: {CSV_PATH}")
    print(f"{'═' * W}")

    df_before = load(CSV_PATH)
    total = len(df_before)
    print(f"\n  Loaded {total:,} rows, {df_before.shape[1]} columns")

    lookup, conflicts = build_lookup(df_before)
    df_after, field_gains = propagate(df_before, lookup)

    section_lookup(lookup, conflicts)
    section_coverage_delta(df_before, df_after)
    section_field_gains(field_gains, total)
    section_source_breakdown(df_after)
    section_tenant_delta(df_before, df_after)
    section_manufacturer_delta(df_before, df_after)
    section_unresolvable(df_after)
    section_sample_changes(df_before, df_after)
    section_summary(df_before, df_after, lookup, conflicts)


if __name__ == "__main__":
    main()
