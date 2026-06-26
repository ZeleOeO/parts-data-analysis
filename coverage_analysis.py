from __future__ import annotations
import sys
import re
import textwrap
from collections import defaultdict

import pandas as pd

CSV_PATH = sys.argv[1] if len(sys.argv) > 1 else "parts_sample.csv"

ATTR_FIELDS = ["package", "mounting", "pin_count"]
MISSING_SENTINELS = {"n/a", "na", "?", "nan", "none", "tbd", "unknown", ""}

JUNK_MPN_PATTERNS = {
    "Placeholder (TBD / N/A / ?)": r"^(tbd|n/?a|\?|unknown|xxx+)$",
    "Suspiciously short (< 3 chars)": r"^.{1,2}$",
    "Pure numeric": r"^\d+$",
    "Generic descriptor": r"^(resistor|capacitor|diode|transistor|ic|component)$",
}

PACKAGE_RE = re.compile(
    r"\b(0201|0402|0603|0805|1206|2010|2512"
    r"|SOT-?\d+|SOIC-?\d+|SOP-?\d+|TSSOP-?\d+|SSOP-?\d+"
    r"|QFN-?\d+|QFP-?\d+|TQFP-?\d+|LQFP-?\d+"
    r"|BGA-?\d+|LGA-?\d+"
    r"|DIP-?\d+|PDIP-?\d+"
    r"|TO-\d+[A-Z]*|DO-\d+|SOD-\d+"
    r"|SMD|SMT|THT|THD)\b",
    re.IGNORECASE,
)

W = 70


def banner(title: str, char: str = "═") -> None:
    print(f"\n\n{char * W}")
    print(f"  {title}")
    print(f"{char * W}")


def sub_banner(title: str) -> None:
    print(f"\n  {'─' * (W - 4)}")
    print(f"  {title}")
    print(f"  {'─' * (W - 4)}")


def bar(fraction: float, width: int = 30) -> str:
    filled = round(fraction * width)
    return "█" * filled + "░" * (width - filled)


def pct(n: int, total: int) -> str:
    return f"{n / total:.1%}" if total else "—"


def quality_flag(fraction: float) -> str:
    if fraction >= 0.9:
        return "[GOOD]"
    if fraction >= 0.5:
        return "[FAIR]"
    return "[POOR]"


def is_missing(val) -> bool:
    return pd.isna(val) or str(val).strip().lower() in MISSING_SENTINELS


def load_and_prepare(path: str) -> pd.DataFrame:
    df = pd.read_csv(path, dtype=str)
    for col in ATTR_FIELDS:
        df[f"{col}_missing"] = df[col].apply(is_missing)
    df["fields_filled"] = sum(
        (~df[f"{col}_missing"]).astype(int) for col in ATTR_FIELDS
    )
    return df


def section_overview(df: pd.DataFrame) -> None:
    banner("DATASET OVERVIEW")
    total = len(df)
    n_cols = df.shape[1]
    n_tenants = df["tenant_id"].nunique() if "tenant_id" in df.columns else "—"
    n_mpns = df["mpn"].nunique() if "mpn" in df.columns else "—"
    n_mfrs = df["manufacturer_name"].nunique() if "manufacturer_name" in df.columns else "—"

    print(f"""
  Rows              : {total:,}
  Columns           : {n_cols}
  Unique tenants    : {n_tenants}
  Unique MPNs       : {n_mpns:,} (raw)
  Unique mfr names  : {n_mfrs:,} (raw, may include spelling variants)
  Attribute fields  : {', '.join(ATTR_FIELDS)}
""")


def section_fill_rates(df: pd.DataFrame) -> None:
    total = len(df)
    banner("PER-FIELD FILL RATES")

    for col in ATTR_FIELDS:
        missing_n = int(df[f"{col}_missing"].sum())
        filled_n = total - missing_n
        raw = df[col].fillna("").str.strip().str.lower().value_counts()
        blank = int(raw.get("", 0))
        na_explicit = sum(v for k, v in raw.items() if k in MISSING_SENTINELS and k != "")
        flag = quality_flag(filled_n / total)

        print(f"""
  {flag}  {col.upper()}
     Filled    {filled_n:>8,}  {pct(filled_n, total):>7}  {bar(filled_n / total)}
     Missing   {missing_n:>8,}  {pct(missing_n, total):>7}
       ├ blank string    : {blank:,}
       └ explicit N/A    : {na_explicit:,}""")

        top_values = (
            df[col]
            .dropna()
            .loc[~df[f"{col}_missing"]]
            .str.strip()
            .value_counts()
            .head(5)
        )
        if not top_values.empty:
            print(f"     Top filled values:")
            for val, cnt in top_values.items():
                print(f"       {str(val):<25} {cnt:>5,}  ({pct(cnt, filled_n)})")


def section_coverage_tiers(df: pd.DataFrame) -> None:
    total = len(df)
    banner("COVERAGE TIERS")

    tier_labels = {
        0: "Fully uncovered  (0/3)",
        1: "Partial          (1/3)",
        2: "Partial          (2/3)",
        3: "Fully covered    (3/3)",
    }
    tier_counts = df["fields_filled"].value_counts().sort_index()

    print()
    for tier, count in tier_counts.items():
        label = tier_labels[tier]
        flag = quality_flag(count / total) if tier == 3 else ""
        print(f"  {label:<25} {count:>7,}  {pct(count, total):>7}  {bar(count / total, 28)}  {flag}")

    fully = int((df["fields_filled"] == 3).sum())
    partial = int(df["fields_filled"].between(1, 2).sum())
    uncov = int((df["fields_filled"] == 0).sum())

    print(f"""
  ─────────────────────────────────────────────────────────────
  Effective coverage (all 3 fields)   : {pct(fully, total)} of all rows
  At-risk rows (0 or 1 field only)    : {uncov + int((df["fields_filled"] == 1).sum()):,}
""")


def section_partial_enrichment(df: pd.DataFrame) -> None:
    banner("PARTIAL ENRICHMENT — FIELD COMBINATION BREAKDOWN")

    partial = df[df["fields_filled"].between(1, 2)].copy()
    if partial.empty:
        print("\n  No partially-enriched rows found.")
        return

    partial["combo"] = partial.apply(
        lambda r: " + ".join(f for f in ATTR_FIELDS if not r[f"{f}_missing"]),
        axis=1,
    )
    combo_counts = partial["combo"].value_counts()
    total_partial = len(partial)

    print(f"\n  {total_partial:,} rows are partially enriched  ({pct(total_partial, len(df))} of dataset)\n")
    print(f"  {'Field combination':<35} {'Rows':>7}  {'Share of partial':>16}  Bar")
    print(f"  {'─' * 70}")
    for combo, cnt in combo_counts.items():
        print(
            f"  {combo:<35} {cnt:>7,}  {pct(cnt, total_partial):>16}  {bar(cnt / total_partial, 20)}"
        )

    sub_banner("MISSING FIELD CO-OCCURRENCE MATRIX")
    print(f"\n  Rows missing both package+pin_count  : {int((df['package_missing'] & df['pin_count_missing']).sum()):,}")
    print(f"  Rows missing both package+mounting   : {int((df['package_missing'] & df['mounting_missing']).sum()):,}")
    print(f"  Rows missing both mounting+pin_count : {int((df['mounting_missing'] & df['pin_count_missing']).sum()):,}")
    print(f"  Rows missing all 3 fields            : {int((df['fields_filled'] == 0).sum()):,}")


def section_tenant_coverage(df: pd.DataFrame) -> None:
    if "tenant_id" not in df.columns:
        return

    banner("COVERAGE BY TENANT")
    total = len(df)

    tenant = (
        df.groupby("tenant_id")
        .agg(
            rows=("placement_id", "count"),
            full=("fields_filled", lambda x: (x == 3).sum()),
            partial=("fields_filled", lambda x: x.between(1, 2).sum()),
            none=("fields_filled", lambda x: (x == 0).sum()),
            pkg_filled=("package_missing", lambda x: (~x).sum()),
            mnt_filled=("mounting_missing", lambda x: (~x).sum()),
            pin_filled=("pin_count_missing", lambda x: (~x).sum()),
        )
    )
    tenant["full_pct"] = tenant["full"] / tenant["rows"]
    tenant["partial_pct"] = tenant["partial"] / tenant["rows"]
    tenant["none_pct"] = tenant["none"] / tenant["rows"]
    tenant = tenant.sort_values("full_pct", ascending=False)

    print(f"\n  {'Tenant':<14} {'Rows':>6}  {'Full':>6} {'Partial':>8} {'None':>6}  Coverage  pkg    mnt    pin    Status")
    print(f"  {'─' * W}")

    for tid, r in tenant.iterrows():
        flag = quality_flag(r["full_pct"])
        pkg_p = pct(int(r["pkg_filled"]), int(r["rows"]))
        mnt_p = pct(int(r["mnt_filled"]), int(r["rows"]))
        pin_p = pct(int(r["pin_filled"]), int(r["rows"]))
        print(
            f"  {str(tid):<14} {int(r['rows']):>6,}  "
            f"{int(r['full']):>6,} {int(r['partial']):>8,} {int(r['none']):>6,}  "
            f"{r['full_pct']:>7.1%}  {pkg_p:>5}  {mnt_p:>5}  {pin_p:>5}  {flag}"
        )


def section_manufacturer_fragmentation(df: pd.DataFrame) -> None:
    if "mpn" not in df.columns or "manufacturer_name" not in df.columns:
        return

    banner("MANUFACTURER NAME FRAGMENTATION")

    mpn_mfr = df.groupby("mpn")["manufacturer_name"].apply(
        lambda s: sorted(s.dropna().str.strip().unique().tolist())
    )
    fragmented = mpn_mfr[mpn_mfr.apply(len) > 1]

    print(f"\n  MPNs seen under more than one manufacturer spelling: {len(fragmented):,}")

    if not fragmented.empty:
        sub_banner(f"TOP FRAGMENTED MPNs (showing up to 15)")
        print(f"\n  {'MPN':<20} {'Variants':>8}  Names")
        print(f"  {'─' * 60}")
        for mpn, names in fragmented.sort_values(key=lambda s: -s.apply(len)).head(15).items():
            names_str = ", ".join(str(n) for n in names[:4])
            if len(names) > 4:
                names_str += f"  (+{len(names) - 4} more)"
            print(f"  {str(mpn):<20} {len(names):>8}  {names_str}")

    sub_banner("COVERAGE PER MANUFACTURER (> 10 rows, worst first)")
    mfr_cov = (
        df.groupby("manufacturer_name")
        .agg(
            rows=("placement_id", "count"),
            covered=("fields_filled", lambda x: (x == 3).sum()),
        )
        .assign(pct=lambda d: d["covered"] / d["rows"])
        .query("rows > 10")
        .sort_values("pct")
    )

    print(f"\n  {'Manufacturer':<35} {'Rows':>6}  {'Covered':>8}  {'Coverage':>9}  Bar")
    print(f"  {'─' * 68}")
    for mfr, r in mfr_cov.iterrows():
        flag = "[ZERO]" if r["pct"] == 0 else quality_flag(r["pct"])
        print(
            f"  {str(mfr):<35} {int(r['rows']):>6,}  {int(r['covered']):>8,}  "
            f"{r['pct']:>8.1%}  {bar(r['pct'], 20)}  {flag}"
        )

    return mfr_cov


def section_mpn_validity(df: pd.DataFrame) -> None:
    if "mpn" not in df.columns:
        return

    banner("MPN VALIDITY")
    total = len(df)

    print()
    for label, pattern in JUNK_MPN_PATTERNS.items():
        mask = df["mpn"].fillna("").str.strip().str.lower().str.match(pattern)
        n = int(mask.sum())
        print(f"  {label:<45} {n:>6,}  ({pct(n, total)})")

    mpn_freq = df["mpn"].value_counts()
    singletons = int((mpn_freq == 1).sum())
    duplicates = int((mpn_freq > 1).sum())
    max_freq_mpn = mpn_freq.idxmax()
    max_freq = int(mpn_freq.max())

    print(f"\n  {'MPN singleton (appears exactly once)':<45} {singletons:>6,}  ({pct(singletons, total)})")
    print(f"  {'MPN seen in multiple rows':<45} {duplicates:>6,}")
    print(f"\n  Most frequent MPN  : {max_freq_mpn!r}  ({max_freq:,} rows)")

    sub_banner("MPN FREQUENCY DISTRIBUTION")
    buckets = [(1, 1), (2, 5), (6, 10), (11, 50), (51, 200), (201, 9999999)]
    for lo, hi in buckets:
        mask = (mpn_freq >= lo) & (mpn_freq <= hi)
        cnt = int(mask.sum())
        label = f"{lo}" if lo == hi else (f"{lo}–{hi}" if hi < 9999999 else f"{lo}+")
        print(f"  Frequency {label:<10}  {cnt:>6,} distinct MPNs  {bar(cnt / len(mpn_freq), 20)}")


def section_description_mining(df: pd.DataFrame) -> None:
    if "description" not in df.columns:
        return

    banner("DESCRIPTION MINING POTENTIAL")

    uncov = df[df["fields_filled"] == 0].copy()
    if uncov.empty:
        print("\n  No fully-uncovered rows.")
        return

    uncov["pkg_hints"] = (
        uncov["description"]
        .fillna("")
        .apply(lambda d: sorted(set(m.upper() for m in PACKAGE_RE.findall(d))) or None)
    )
    uncov["pkg_hint_str"] = uncov["pkg_hints"].apply(
        lambda v: ", ".join(v) if v else None
    )

    recoverable = uncov["pkg_hints"].notna()
    n_recov = int(recoverable.sum())
    n_uncov = len(uncov)

    print(f"""
  Fully uncovered rows              : {n_uncov:,}
  With package hint in description  : {n_recov:,}  ({pct(n_recov, n_uncov)} of uncovered)
  Still unrecoverable               : {n_uncov - n_recov:,}  ({pct(n_uncov - n_recov, n_uncov)} of uncovered)
""")

    hint_freq: dict[str, int] = defaultdict(int)
    for hints in uncov.loc[recoverable, "pkg_hints"]:
        for h in hints:
            hint_freq[h] += 1

    sub_banner("MOST COMMON PACKAGE HINTS FOUND IN DESCRIPTIONS")
    print(f"\n  {'Package token':<20} {'Rows':>6}  Bar")
    print(f"  {'─' * 44}")
    for pkg, cnt in sorted(hint_freq.items(), key=lambda x: -x[1])[:20]:
        print(f"  {pkg:<20} {cnt:>6,}  {bar(cnt / n_recov, 24)}")

    sample = uncov[recoverable][
        ["mpn", "manufacturer_name", "description", "pkg_hint_str"]
    ].head(10)

    sub_banner("SAMPLE RECOVERABLE ROWS")
    print(f"\n  {'MPN':<16} {'Manufacturer':<26} {'Hints':<20}  Description excerpt")
    print(f"  {'─' * 90}")
    for _, r in sample.iterrows():
        excerpt = textwrap.shorten(str(r["description"]), width=45) if pd.notna(r["description"]) else ""
        print(
            f"  {str(r['mpn']):<16} {str(r['manufacturer_name']):<26} "
            f"{str(r['pkg_hint_str']):<20}  {excerpt}"
        )


def section_partial_by_manufacturer(df: pd.DataFrame) -> None:
    if "manufacturer_name" not in df.columns:
        return

    banner("PARTIAL COVERAGE BREAKDOWN BY MANUFACTURER (> 10 rows)")

    mfr = (
        df.groupby("manufacturer_name")
        .agg(
            total=("placement_id", "count"),
            full=("fields_filled", lambda x: (x == 3).sum()),
            partial=("fields_filled", lambda x: x.between(1, 2).sum()),
            none=("fields_filled", lambda x: (x == 0).sum()),
            pkg=("package_missing", lambda x: (~x).sum()),
            mnt=("mounting_missing", lambda x: (~x).sum()),
            pin=("pin_count_missing", lambda x: (~x).sum()),
        )
        .query("total > 10")
        .sort_values("total", ascending=False)
    )

    for col in ("full", "partial", "none", "pkg", "mnt", "pin"):
        mfr[f"{col}_pct"] = mfr[col] / mfr["total"]

    print(f"\n  {'Manufacturer':<30} {'Rows':>5}  {'Full':>7} {'Part':>7} {'None':>7}  pkg    mnt    pin   Status")
    print(f"  {'─' * W}")

    for mfr_name, r in mfr.iterrows():
        flag = "[POOR]" if r["full_pct"] == 0 and r["partial_pct"] == 0 else quality_flag(r["full_pct"])
        print(
            f"  {str(mfr_name):<30} {int(r['total']):>5,}  "
            f"{r['full_pct']:>6.1%} {r['partial_pct']:>7.1%} {r['none_pct']:>7.1%}  "
            f"{r['pkg_pct']:>4.1%}  {r['mnt_pct']:>4.1%}  {r['pin_pct']:>4.1%}  {flag}"
        )


def section_filtered_coverage(df: pd.DataFrame) -> None:
    banner("FILTERED COVERAGE (EXCLUDING SKIPPED/PLACEHOLDER DATA)")
    df_no_t4 = df[df["tenant_id"] != "tenant_04"]
    total_no_t4 = len(df_no_t4)
    fully_no_t4 = int((df_no_t4["fields_filled"] == 3).sum())
    partial_no_t4 = int(df_no_t4["fields_filled"].between(1, 2).sum())
    uncov_no_t4 = int((df_no_t4["fields_filled"] == 0).sum())
    na_mask = df[ATTR_FIELDS].apply(lambda s: s.str.lower().isin({"n/a", "na"})).any(axis=1)
    df_no_na = df[~na_mask]
    total_no_na = len(df_no_na)
    fully_no_na = int((df_no_na["fields_filled"] == 3).sum())
    partial_no_na = int(df_no_na["fields_filled"].between(1, 2).sum())
    uncov_no_na = int((df_no_na["fields_filled"] == 0).sum())
    print(f"\n  Scenario A: Excluding tenant_04 entirely ({total_no_t4:,} rows remaining)")
    print(f"    Fully Covered   : {fully_no_t4:>8,}  ({pct(fully_no_t4, total_no_t4)})  {bar(fully_no_t4 / total_no_t4, 20)}")
    print(f"    Partially Filled: {partial_no_t4:>8,}  ({pct(partial_no_t4, total_no_t4)})  {bar(partial_no_t4 / total_no_t4, 20)}")
    print(f"    Fully Uncovered : {uncov_no_t4:>8,}  ({pct(uncov_no_t4, total_no_t4)})  {bar(uncov_no_t4 / total_no_t4, 20)}")
    print(f"\n  Scenario B: Excluding any rows with explicit 'N/A' placeholders ({total_no_na:,} rows remaining)")
    print(f"    Fully Covered   : {fully_no_na:>8,}  ({pct(fully_no_na, total_no_na)})  {bar(fully_no_na / total_no_na, 20)}")
    print(f"    Partially Filled: {partial_no_na:>8,}  ({pct(partial_no_na, total_no_na)})  {bar(partial_no_na / total_no_na, 20)}")
    print(f"    Fully Uncovered : {uncov_no_na:>8,}  ({pct(uncov_no_na, total_no_na)})  {bar(uncov_no_na / total_no_na, 20)}")


def section_filtered_manufacturer_coverage(df: pd.DataFrame) -> None:
    if "manufacturer_name" not in df.columns:
        return

    banner("FILTERED COVERAGE BY MANUFACTURER (EXCLUDING N/A ROWS, > 10 rows)")

    na_mask = df[ATTR_FIELDS].apply(lambda s: s.str.lower().isin({"n/a", "na"})).any(axis=1)
    df_filtered = df[~na_mask].copy()

    mfr = (
        df_filtered.groupby("manufacturer_name")
        .agg(
            total=("placement_id", "count"),
            full=("fields_filled", lambda x: (x == 3).sum()),
            partial=("fields_filled", lambda x: x.between(1, 2).sum()),
            none=("fields_filled", lambda x: (x == 0).sum()),
        )
        .query("total > 10")
        .sort_values("total", ascending=False)
    )

    for col in ("full", "partial", "none"):
        mfr[f"{col}_pct"] = mfr[col] / mfr["total"]

    print(f"\n  {'Manufacturer':<30} {'Rows':>5}  {'Full':>7} {'Part':>7} {'None':>7}  Coverage Bar  Status")
    print(f"  {'─' * W}")

    for mfr_name, r in mfr.iterrows():
        flag = quality_flag(r["full_pct"])
        pct_bar = bar(r["full_pct"], 15)
        print(
            f"  {str(mfr_name):<30} {int(r['total']):>5,}  "
            f"{r['full_pct']:>6.1%} {r['partial_pct']:>7.1%} {r['none_pct']:>7.1%}  "
            f"{pct_bar}  {flag}"
        )


def section_summary(df: pd.DataFrame, mfr_cov: pd.DataFrame | None, fragmented: pd.Series | None, recoverable_n: int) -> None:
    total = len(df)
    fully = int((df["fields_filled"] == 3).sum())
    partial = int(df["fields_filled"].between(1, 2).sum())
    uncov = int((df["fields_filled"] == 0).sum())
    zero_mfr = int((mfr_cov["pct"] == 0).sum()) if mfr_cov is not None else "—"
    frag_n = len(fragmented) if fragmented is not None else "—"

    banner("SUMMARY SCORECARD", char="═")
    print(f"""
  ┌─────────────────────────────────────────────────────────────────┐
  │  COVERAGE                                                       │
  │                                                                 │
  │  Total placements         : {total:>8,}                        │
  │  Fully covered  (3/3)     : {fully:>8,}   {pct(fully, total):>7}  {quality_flag(fully / total)}  │
  │  Partially (1–2/3)        : {partial:>8,}   {pct(partial, total):>7}                  │
  │  Fully uncovered (0/3)    : {uncov:>8,}   {pct(uncov, total):>7}                  │
  │                                                                 │
  │  DATA QUALITY SIGNALS                                           │
  │                                                                 │
  │  Mfr names (>10 rows) with 0% coverage  : {zero_mfr!s:<8}               │
  │  MPNs seen under >1 manufacturer name   : {frag_n!s:<8}               │
  │  Recoverable via description mining     : {recoverable_n:<8,}               │
  └─────────────────────────────────────────────────────────────────┘
""")


def main() -> None:
    print(f"\n{'═' * W}")
    print(f"  Luminovo · Parts Data Coverage Analysis")
    print(f"  File: {CSV_PATH}")
    print(f"{'═' * W}")

    df = load_and_prepare(CSV_PATH)
    total = len(df)
    print(f"\n  Loaded {total:,} rows, {df.shape[1]} columns")

    section_overview(df)
    section_fill_rates(df)
    section_coverage_tiers(df)
    section_partial_enrichment(df)
    section_tenant_coverage(df)

    mfr_cov = section_manufacturer_fragmentation(df)

    mpn_mfr = df.groupby("mpn")["manufacturer_name"].apply(
        lambda s: sorted(s.dropna().str.strip().unique().tolist())
    )
    fragmented = mpn_mfr[mpn_mfr.apply(len) > 1]

    section_mpn_validity(df)

    uncov = df[df["fields_filled"] == 0].copy()
    if "description" in df.columns:
        uncov["pkg_hints"] = (
            uncov["description"]
            .fillna("")
            .apply(lambda d: sorted(set(m.upper() for m in PACKAGE_RE.findall(d))) or None)
        )
        recoverable_n = int(uncov["pkg_hints"].notna().sum())
    else:
        recoverable_n = 0

    section_description_mining(df)
    section_partial_by_manufacturer(df)
    section_filtered_coverage(df)
    section_filtered_manufacturer_coverage(df)
    section_summary(df, mfr_cov, fragmented, recoverable_n)


if __name__ == "__main__":
    main()
