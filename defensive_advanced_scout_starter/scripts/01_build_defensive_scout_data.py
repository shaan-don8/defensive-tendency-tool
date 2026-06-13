from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd
import nflreadpy as nfl

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from defensive_scout_core import (  # noqa: E402
    add_derived_fields,
    build_season_audit,
    data_dictionary,
    exact_personnel_rows,
    merge_sources,
    value_count_rows,
)


PROCESSED_DIR = ROOT / "data" / "processed"
AUDIT_DIR = ROOT / "data" / "audit"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Build one-season-at-a-time defensive scouting tables."
    )
    parser.add_argument(
        "--seasons",
        nargs="+",
        type=int,
        default=[2022, 2023, 2024, 2025],
        help="NFL seasons to build. Default: 2022 2023 2024 2025",
    )
    return parser.parse_args()


def load_one_season(season: int):
    print(f"\n[{season}] Downloading play-by-play...")
    pbp = nfl.load_pbp(season)

    print(f"[{season}] Downloading participation...")
    participation = nfl.load_participation(season)

    print(f"[{season}] Downloading FTN charting...")
    ftn = nfl.load_ftn_charting(season)

    return pbp, participation, ftn


def join_failure_sample(frame: pd.DataFrame) -> pd.DataFrame:
    keep = [
        "nflverse_game_id",
        "play_id",
        "season",
        "week",
        "posteam",
        "defteam",
        "play_type",
        "down",
        "ydstogo",
        "participation_joined",
        "ftn_joined",
        "desc",
    ]
    keep = [column for column in keep if column in frame.columns]
    mask = frame["is_scrimmage_play"] & (
        ~frame["participation_joined"] | ~frame["ftn_joined"]
    )
    return frame.loc[mask, keep].head(250).copy()


def main() -> None:
    args = parse_args()
    PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
    AUDIT_DIR.mkdir(parents=True, exist_ok=True)

    audits: list[dict[str, object]] = []
    value_counts: list[dict[str, object]] = []
    exact_personnel_frames: list[pd.DataFrame] = []

    for season in args.seasons:
        pbp, participation, ftn = load_one_season(season)

        print(f"[{season}] Joining sources and deriving defensive scouting fields...")
        merged, diagnostics = merge_sources(pbp, participation, ftn)
        normalized = add_derived_fields(merged)

        output_path = (
            PROCESSED_DIR
            / f"defensive_scout_play_level_normalized_{season}.parquet"
        )
        normalized.to_parquet(output_path, index=False)

        failures = join_failure_sample(normalized)
        failures.to_csv(AUDIT_DIR / f"join_failures_{season}.csv", index=False)

        audits.append(build_season_audit(normalized, season, diagnostics))
        value_counts.extend(value_count_rows(normalized, season))
        exact_personnel_frames.append(exact_personnel_rows(normalized, season))

        print(f"[{season}] Wrote {output_path.name:,}")
        print(
            f"[{season}] Rows={len(normalized):,} | "
            f"scrimmage={int(normalized['is_scrimmage_play'].sum()):,} | "
            f"dropbacks={int(normalized['is_dropback'].sum()):,}"
        )

        # Release one season before loading the next.
        del pbp, participation, ftn, merged, normalized, failures

    audit_by_season = pd.DataFrame(audits).sort_values("season")
    audit_by_season.to_csv(AUDIT_DIR / "audit_by_season.csv", index=False)

    pd.DataFrame(value_counts).sort_values(
        ["season", "field", "count"],
        ascending=[True, True, False],
    ).to_csv(AUDIT_DIR / "audit_value_counts.csv", index=False)

    pd.concat(exact_personnel_frames, ignore_index=True).sort_values(
        ["season", "count"],
        ascending=[True, False],
    ).to_csv(AUDIT_DIR / "audit_exact_defense_personnel.csv", index=False)

    data_dictionary().to_csv(
        AUDIT_DIR / "defensive_scout_data_dictionary.csv",
        index=False,
    )

    print("\nBuild complete.")
    print(f"Review: {AUDIT_DIR / 'audit_by_season.csv'}")
    print(f"Review: {AUDIT_DIR / 'audit_value_counts.csv'}")
    print(f"Review: {AUDIT_DIR / 'audit_exact_defense_personnel.csv'}")


if __name__ == "__main__":
    main()
