from __future__ import annotations
import sys
import textwrap

import pandas as pd

CSV_PATH = sys.argv[1] if len(sys.argv) > 1 else "parts_sample.csv"

W = 72

MANUFACTURER_ALIASES: dict[str, str] = {
    "SGS-Thomson": "STMicroelectronics",
    "ST": "STMicroelectronics",
    "ST Micro": "STMicroelectronics",
    "STMicro": "STMicroelectronics",
    "STMicroelectronics": "STMicroelectronics",
    "STMicroelectronics N.V.": "STMicroelectronics",
    "TI": "Texas Instruments",
    "Texas Instr.": "Texas Instruments",
    "Texas Instruments": "Texas Instruments",
    "Texas Instruments Inc": "Texas Instruments",
    "Texas": "Texas Instruments",
    "Murata": "Murata",
    "Murata Manufacturing": "Murata",
    "muRata": "Murata",
    "YAGEO Corp": "Yageo",
    "Yageo": "Yageo",
    "Vishay": "Vishay",
    "Vishay Intertechnology": "Vishay",
    "Nexperia": "Nexperia",
    "Acme Components": "Acme",
    "Acme": "Acme",
    "Generic": "Generic",
    "Shenzhen Trading Co": "Shenzhen",
    "Shenzhen": "Shenzhen",
    "Shenzen": "Shenzhen",
    "OEM Parts": "OEM",
    "OEM": "OEM",
}

CANONICAL_VARIANTS: dict[str, list[str]] = {}
for _alias, _canonical in MANUFACTURER_ALIASES.items():
    CANONICAL_VARIANTS.setdefault(_canonical, []).append(_alias)


def banner(title: str, char: str = "═") -> None:
    print(f"\n\n{char * W}")
    print(f"  {title}")
    print(f"{char * W}")


def sub_banner(title: str) -> None:
    print(f"\n  {'─' * (W - 4)}")
    print(f"  {title}")
    print(f"  {'─' * (W - 4)}")


def bar(fraction: float, width: int = 28) -> str:
    filled = round(fraction * width)
    return "█" * filled + "░" * (width - filled)


def pct(n: int, total: int) -> str:
    return f"{n / total:.1%}" if total else "—"


def quality_flag(fraction: float) -> str:
    if fraction >= 0.75:
        return "[GOOD]"
    if fraction >= 0.35:
        return "[FAIR]"
    return "[POOR]"


def classify(row: pd.Series) -> str:
    manuf = row["manufacturer_name"].strip()
    pkg = row["package"].strip()
    desc = row["description"].strip()

    missing = []
    if not manuf:
        missing.append("manufacturer")
    if not pkg:
        missing.append("package")
    if not desc:
        missing.append("description")
    if missing:
        return "empty"

    canonical = MANUFACTURER_ALIASES.get(manuf)
    if canonical is None:
        return "unknown_mfr"

    variants = CANONICAL_VARIANTS[canonical]
    desc_lower = desc.lower()
    has_manuf = any(v.lower() in desc_lower for v in variants)
    has_pkg = pkg.lower() in desc_lower

    if has_manuf and has_pkg:
        return "consistent"
    if has_manuf or has_pkg:
        return "partial"
    return "inconsistent"


def load(path: str) -> pd.DataFrame:
    df = pd.read_csv(path, dtype=str).fillna("")
    for col in df.columns:
        if df[col].dtype == object:
            df[col] = df[col].str.strip()
    return df


def section_overview(df: pd.DataFrame, status: pd.Series) -> None:
    banner("DESCRIPTION ↔ FIELD CONSISTENCY ANALYSIS")
    total = len(df)
    counts = status.value_counts()

    order = ["consistent", "partial", "inconsistent", "unknown_mfr", "empty"]
    labels = {
        "consistent": "Consistent      (manuf + pkg in desc)",
        "partial": "Partial         (manuf OR pkg in desc)",
        "inconsistent": "Inconsistent    (neither found in desc)",
        "unknown_mfr": "Unknown mfr     (not in alias map)",
        "empty": "Empty           (missing field(s))",
    }

    print(f"\n  Total rows : {total:,}\n")
    print(f"  {'Category':<42} {'Rows':>7}  {'Share':>7}  Bar")
    print(f"  {'─' * 68}")

    for key in order:
        cnt = int(counts.get(key, 0))
        flag = quality_flag(cnt / total) if key == "consistent" else ""
        print(
            f"  {labels[key]:<42} {cnt:>7,}  {pct(cnt, total):>7}  "
            f"{bar(cnt / total, 22)}  {flag}"
        )


def section_missing_field_breakdown(df: pd.DataFrame) -> None:
    sub_banner("MISSING FIELD BREAKDOWN (rows classified as 'empty')")

    empty_rows = df[
        (df["manufacturer_name"] == "") |
        (df["package"] == "") |
        (df["description"] == "")
    ]
    total = len(df)
    n_empty = len(empty_rows)

    print(f"\n  Rows with at least one missing field : {n_empty:,}  ({pct(n_empty, total)})\n")

    combos: dict[str, int] = {}
    for _, r in empty_rows.iterrows():
        parts = []
        if not r["manufacturer_name"]:
            parts.append("manufacturer")
        if not r["package"]:
            parts.append("package")
        if not r["description"]:
            parts.append("description")
        key = " + ".join(parts)
        combos[key] = combos.get(key, 0) + 1

    print(f"  {'Missing fields':<40} {'Rows':>7}  {'Share of empty':>14}")
    print(f"  {'─' * 64}")
    for combo, cnt in sorted(combos.items(), key=lambda x: -x[1]):
        print(f"  {combo:<40} {cnt:>7,}  {pct(cnt, n_empty):>14}")


def section_manufacturer_coverage(df: pd.DataFrame, status: pd.Series) -> None:
    sub_banner("CONSISTENCY BY MANUFACTURER (known, > 5 rows)")

    df2 = df.copy()
    df2["_status"] = status
    df2["_canonical"] = df2["manufacturer_name"].map(MANUFACTURER_ALIASES)

    mfr = (
        df2.dropna(subset=["_canonical"])
        .groupby("_canonical")
        .agg(
            rows=("placement_id", "count"),
            consistent=("_status", lambda x: (x == "consistent").sum()),
            partial=("_status", lambda x: (x == "partial").sum()),
            inconsistent=("_status", lambda x: (x == "inconsistent").sum()),
        )
        .query("rows > 5")
        .sort_values("rows", ascending=False)
    )
    mfr["consist_pct"] = mfr["consistent"] / mfr["rows"]

    print(f"\n  {'Canonical Name':<28} {'Rows':>6}  {'OK':>7} {'Part':>7} {'Bad':>7}  Consist%  Bar")
    print(f"  {'─' * 72}")
    for name, r in mfr.iterrows():
        flag = quality_flag(r["consist_pct"])
        print(
            f"  {str(name):<28} {int(r['rows']):>6,}  "
            f"{int(r['consistent']):>7,} {int(r['partial']):>7,} {int(r['inconsistent']):>7,}  "
            f"{r['consist_pct']:>7.1%}  {bar(r['consist_pct'], 18)}  {flag}"
        )


def section_samples(df: pd.DataFrame, status: pd.Series) -> None:
    df2 = df.copy()
    df2["_status"] = status
    display_cols = ["placement_id", "mpn", "manufacturer_name", "package", "description"]

    categories = [
        ("consistent", "CONSISTENT ROWS", 8),
        ("partial", "PARTIAL MATCH ROWS", 8),
        ("inconsistent", "INCONSISTENT ROWS", 12),
        ("unknown_mfr", "UNKNOWN MANUFACTURER ROWS", 8),
        ("empty", "EMPTY / MISSING FIELD ROWS", 8),
    ]

    for key, title, limit in categories:
        sub_banner(title)
        subset = df2[df2["_status"] == key]
        total_cat = len(subset)

        if total_cat == 0:
            print(f"\n  None.")
            continue

        print(f"\n  {total_cat:,} rows total  (showing up to {limit})\n")
        print(f"  {'ID':<14} {'MPN':<16} {'Manufacturer':<22} {'Package':<14}  Description")
        print(f"  {'─' * 88}")

        for _, r in subset.head(limit).iterrows():
            excerpt = textwrap.shorten(r["description"], width=38) if r["description"] else "—"
            print(
                f"  {str(r.get('placement_id', '')):<14} {str(r['mpn']):<16} "
                f"{str(r['manufacturer_name']):<22} {str(r['package']):<14}  {excerpt}"
            )

        if total_cat > limit:
            print(f"\n  … and {total_cat - limit:,} more rows")


def main() -> None:
    print(f"\n{'═' * W}")
    print(f"  Luminovo · Description Consistency Analysis")
    print(f"  File: {CSV_PATH}")
    print(f"{'═' * W}")

    df = load(CSV_PATH)
    status = df.apply(classify, axis=1)

    section_overview(df, status)
    section_missing_field_breakdown(df)
    section_manufacturer_coverage(df, status)
    section_samples(df, status)

    banner("SUMMARY")
    total = len(df)
    consistent_n = int((status == "consistent").sum())
    partial_n = int((status == "partial").sum())
    incon_n = int((status == "inconsistent").sum())
    unknown_n = int((status == "unknown_mfr").sum())
    empty_n = int((status == "empty").sum())

    print(f"""
  ┌──────────────────────────────────────────────────────────┐
  │  Total rows              : {total:>8,}                     │
  │  Consistent              : {consistent_n:>8,}   {pct(consistent_n, total):>7}  [OK]  │
  │  Partial match           : {partial_n:>8,}   {pct(partial_n, total):>7}        │
  │  Inconsistent            : {incon_n:>8,}   {pct(incon_n, total):>7}        │
  │  Unknown manufacturer    : {unknown_n:>8,}   {pct(unknown_n, total):>7}        │
  │  Missing field(s)        : {empty_n:>8,}   {pct(empty_n, total):>7}        │
  └──────────────────────────────────────────────────────────┘
""")


if __name__ == "__main__":
    main()
