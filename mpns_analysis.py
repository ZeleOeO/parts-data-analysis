from __future__ import annotations
import sys
from typing import NamedTuple

import pandas as pd

CSV_PATH = sys.argv[1] if len(sys.argv) > 1 else "parts_sample.csv"

ATTR_FIELDS = ("package", "mounting", "pin_count")
W = 72


class MpnProfile(NamedTuple):
    status: str
    package: str
    mounting: str
    pin_count: str
    pkg_variants: frozenset[str]
    mnt_variants: frozenset[str]
    pin_variants: frozenset[str]
    row_count: int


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
    if fraction >= 0.8:
        return "[GOOD]"
    if fraction >= 0.4:
        return "[FAIR]"
    return "[POOR]"


def load(path: str) -> pd.DataFrame:
    df = pd.read_csv(path, dtype=str).fillna("")
    for col in ATTR_FIELDS:
        df[col] = df[col].str.strip()
    return df


def build_mpn_profiles(df: pd.DataFrame) -> dict[str, MpnProfile]:
    profiles: dict[str, MpnProfile] = {}

    for mpn, group in df.groupby("mpn"):
        row_count = len(group)
        field_variants: dict[str, frozenset[str]] = {}

        for field in ATTR_FIELDS:
            non_empty = frozenset(v for v in group[field] if v)
            field_variants[field] = non_empty

        pkg_variants = field_variants["package"]
        mnt_variants = field_variants["mounting"]
        pin_variants = field_variants["pin_count"]

        is_consistent = (
            len(pkg_variants) <= 1
            and len(mnt_variants) <= 1
            and len(pin_variants) <= 1
        )

        pkg = next(iter(pkg_variants), "")
        mnt = next(iter(mnt_variants), "")
        pin = next(iter(pin_variants), "")

        status = "consistent" if is_consistent else "inconsistent"

        profiles[str(mpn)] = MpnProfile(
            status=status,
            package=pkg,
            mounting=mnt,
            pin_count=pin,
            pkg_variants=pkg_variants,
            mnt_variants=mnt_variants,
            pin_variants=pin_variants,
            row_count=row_count,
        )

    return profiles


def section_overview(profiles: dict[str, MpnProfile], total_rows: int) -> None:
    banner("MPN ATTRIBUTE CONSISTENCY ANALYSIS")

    consistent = {m: p for m, p in profiles.items() if p.status == "consistent"}
    inconsistent = {m: p for m, p in profiles.items() if p.status == "inconsistent"}
    total_mpns = len(profiles)

    fully_empty = {
        m: p for m, p in consistent.items()
        if not p.package and not p.mounting and not p.pin_count
    }
    fully_filled = {
        m: p for m, p in consistent.items()
        if p.package and p.mounting and p.pin_count
    }
    partial_fill = {
        m: p for m, p in consistent.items()
        if m not in fully_empty and m not in fully_filled
    }

    print(f"""
  Total rows in dataset          : {total_rows:,}
  Distinct MPNs                  : {total_mpns:,}

  {'Category':<40} {'MPNs':>8}  {'Share':>8}  Bar""")
    print(f"  {'─' * 68}")

    rows_consistent = sum(p.row_count for p in consistent.values())
    rows_inconsistent = sum(p.row_count for p in inconsistent.values())

    for label, subset, row_n in [
        ("Consistent (all non-empty values agree)", consistent, rows_consistent),
        ("  └ fully filled (all 3 fields present)", fully_filled, None),
        ("  └ partially filled (1–2 fields)", partial_fill, None),
        ("  └ all empty (no attribute data)", fully_empty, None),
        ("Inconsistent (conflicting values exist)", inconsistent, rows_inconsistent),
    ]:
        cnt = len(subset)
        flag = quality_flag(cnt / total_mpns) if "Consistent" in label and "─" not in label else ""
        row_note = f"  [{row_n:,} rows]" if row_n is not None else ""
        print(
            f"  {label:<45} {cnt:>5,}  {pct(cnt, total_mpns):>8}  "
            f"{bar(cnt / total_mpns, 18)}  {flag}{row_note}"
        )


def section_consistent_groups(profiles: dict[str, MpnProfile]) -> None:
    banner("CONSISTENT MPN GROUPS BY ATTRIBUTE TRIPLET")

    consistent = {m: p for m, p in profiles.items() if p.status == "consistent"}
    triplet_groups: dict[tuple[str, str, str], list[str]] = {}

    for mpn, profile in consistent.items():
        key = (profile.package, profile.mounting, profile.pin_count)
        triplet_groups.setdefault(key, []).append(mpn)

    sorted_groups = sorted(triplet_groups.items(), key=lambda x: -len(x[1]))
    total_consistent = len(consistent)

    print(f"\n  {len(sorted_groups):,} distinct attribute triplets across {total_consistent:,} consistent MPNs\n")
    print(f"  {'Package':<18} {'Mounting':<12} {'Pin count':<12} {'MPNs':>6}  Bar")
    print(f"  {'─' * 64}")

    for (pkg, mnt, pin), mpns in sorted_groups[:40]:
        pkg_d = pkg or "(empty)"
        mnt_d = mnt or "(empty)"
        pin_d = pin or "(empty)"
        n = len(mpns)
        preview = ", ".join(mpns[:5]) + (f"  +{n - 5}" if n > 5 else "")
        print(
            f"  {pkg_d:<18} {mnt_d:<12} {pin_d:<12} {n:>6,}  {bar(n / total_consistent, 16)}"
        )
        print(f"      MPNs: {preview}")

    if len(sorted_groups) > 40:
        print(f"\n  … {len(sorted_groups) - 40} more triplet groups not shown")


def section_inconsistencies(profiles: dict[str, MpnProfile]) -> None:
    banner("INCONSISTENT MPNs — CONFLICTING ATTRIBUTE VALUES")

    inconsistent = {m: p for m, p in profiles.items() if p.status == "inconsistent"}

    if not inconsistent:
        print("\n  [OK] No inconsistencies found — all MPNs have uniform attribute values.")
        return

    conflict_types: dict[str, int] = {}
    for profile in inconsistent.values():
        parts = []
        if len(profile.pkg_variants) > 1:
            parts.append("package")
        if len(profile.mnt_variants) > 1:
            parts.append("mounting")
        if len(profile.pin_variants) > 1:
            parts.append("pin_count")
        key = " + ".join(parts)
        conflict_types[key] = conflict_types.get(key, 0) + 1

    total_incon = len(inconsistent)
    print(f"\n  {total_incon:,} MPNs have at least one conflicting attribute\n")

    sub_banner("CONFLICT TYPE BREAKDOWN")
    print(f"\n  {'Conflicting fields':<35} {'MPNs':>7}  {'Share':>8}")
    print(f"  {'─' * 52}")
    for ctype, cnt in sorted(conflict_types.items(), key=lambda x: -x[1]):
        print(f"  {ctype:<35} {cnt:>7,}  {pct(cnt, total_incon):>8}")

    sub_banner(f"DETAIL — ALL INCONSISTENT MPNs  ({total_incon:,})")
    print(f"\n  {'MPN':<22} {'Rows':>5}  {'package':<30} {'mounting':<20} {'pin_count'}")
    print(f"  {'─' * 90}")

    for mpn, profile in sorted(inconsistent.items(), key=lambda x: -x[1].row_count):
        def fmt_variants(vs: frozenset[str]) -> str:
            if not vs:
                return "(all empty)"
            return " | ".join(sorted(vs))

        print(
            f"  {mpn:<22} {profile.row_count:>5,}  "
            f"{fmt_variants(profile.pkg_variants):<30} "
            f"{fmt_variants(profile.mnt_variants):<20} "
            f"{fmt_variants(profile.pin_variants)}"
        )


def section_fill_coverage(profiles: dict[str, MpnProfile], total_rows: int) -> None:
    banner("ATTRIBUTE FILL COVERAGE ACROSS CONSISTENT MPNs")

    consistent = [p for p in profiles.values() if p.status == "consistent"]
    n = len(consistent)

    field_stats = {
        "package": sum(1 for p in consistent if p.package),
        "mounting": sum(1 for p in consistent if p.mounting),
        "pin_count": sum(1 for p in consistent if p.pin_count),
    }
    all_three = sum(1 for p in consistent if p.package and p.mounting and p.pin_count)
    none_of_three = sum(1 for p in consistent if not p.package and not p.mounting and not p.pin_count)

    print(f"\n  Consistent MPNs : {n:,}\n")
    print(f"  {'Field':<20} {'Filled MPNs':>12}  {'Coverage':>9}  Bar")
    print(f"  {'─' * 58}")

    for field, filled in field_stats.items():
        flag = "[GOOD]" if filled / n >= 0.8 else ("[FAIR]" if filled / n >= 0.4 else "[POOR]")
        print(
            f"  {field:<20} {filled:>12,}  {pct(filled, n):>9}  "
            f"{bar(filled / n, 22)}  {flag}"
        )

    print(f"\n  All 3 fields filled   : {all_three:,}  ({pct(all_three, n)} of consistent MPNs)")
    print(f"  No fields filled      : {none_of_three:,}  ({pct(none_of_three, n)} of consistent MPNs)")


def main() -> None:
    print(f"\n{'═' * W}")
    print(f"  Luminovo · MPN Attribute Grouping & Consistency")
    print(f"  File: {CSV_PATH}")
    print(f"{'═' * W}")

    df = load(CSV_PATH)
    total_rows = len(df)
    profiles = build_mpn_profiles(df)

    section_overview(profiles, total_rows)
    section_fill_coverage(profiles, total_rows)
    section_consistent_groups(profiles)
    section_inconsistencies(profiles)

    banner("SUMMARY")
    consistent_n = sum(1 for p in profiles.values() if p.status == "consistent")
    inconsistent_n = sum(1 for p in profiles.values() if p.status == "inconsistent")
    total_mpns = len(profiles)

    print(f"""
  ┌──────────────────────────────────────────────────────────┐
  │  Distinct MPNs            : {total_mpns:>8,}                     │
  │  Consistent               : {consistent_n:>8,}   {pct(consistent_n, total_mpns):>7}  [OK]  │
  │  Inconsistent             : {inconsistent_n:>8,}   {pct(inconsistent_n, total_mpns):>7}  [BAD] │
  └──────────────────────────────────────────────────────────┘
""")


if __name__ == "__main__":
    main()
