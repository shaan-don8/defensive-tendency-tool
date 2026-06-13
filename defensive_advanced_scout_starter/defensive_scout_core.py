from __future__ import annotations

import re
from typing import Iterable

import numpy as np
import pandas as pd


PBP_COLUMNS = [
    "game_id",
    "play_id",
    "season",
    "week",
    "season_type",
    "posteam",
    "defteam",
    "home_team",
    "away_team",
    "play_type",
    "down",
    "ydstogo",
    "yardline_100",
    "qtr",
    "game_seconds_remaining",
    "score_differential",
    "epa",
    "success",
    "yards_gained",
    "pass_attempt",
    "rush_attempt",
    "qb_dropback",
    "sack",
    "complete_pass",
    "interception",
    "no_play",
    "desc",
]

PARTICIPATION_COLUMNS = [
    "nflverse_game_id",
    "play_id",
    "possession_team",
    "offense_formation",
    "offense_personnel",
    "defenders_in_box",
    "defense_personnel",
    "number_of_pass_rushers",
    "was_pressure",
    "time_to_throw",
    "route",
    "defense_man_zone_type",
    "defense_coverage_type",
]

FTN_COLUMNS = [
    "nflverse_game_id",
    "nflverse_play_id",
    "season",
    "week",
    "starting_hash",
    "qb_location",
    "n_offense_backfield",
    "is_no_huddle",
    "is_motion",
    "is_play_action",
    "is_screen_pass",
    "is_rpo",
    "is_trick_play",
    "n_blitzers",
    "n_pass_rushers",
]


def to_pandas(frame) -> pd.DataFrame:
    """Convert Polars or pandas input to a pandas DataFrame."""
    if isinstance(frame, pd.DataFrame):
        return frame.copy()
    if hasattr(frame, "to_pandas"):
        return frame.to_pandas()
    raise TypeError(f"Unsupported dataframe type: {type(frame)!r}")


def select_existing(frame: pd.DataFrame, desired: Iterable[str]) -> pd.DataFrame:
    """Select available columns while preserving the requested order."""
    desired = list(desired)
    available = [column for column in desired if column in frame.columns]
    return frame.loc[:, available].copy()


def require_columns(frame: pd.DataFrame, required: Iterable[str], label: str) -> None:
    """Raise a clear error when a required key is absent."""
    missing = sorted(set(required) - set(frame.columns))
    if missing:
        raise KeyError(f"{label} is missing required columns: {missing}")


def nullable_bool_from_condition(
    source: pd.Series,
    condition: pd.Series,
) -> pd.Series:
    """Return a nullable boolean: True/False when source exists, NA otherwise."""
    result = pd.Series(pd.NA, index=source.index, dtype="boolean")
    known = source.notna()
    result.loc[known] = condition.loc[known].astype(bool)
    return result


def extract_personnel_count(raw: object, position: str) -> float:
    """Extract counts from strings such as '4 DL, 2 LB, 5 DB'."""
    if raw is None or pd.isna(raw):
        return np.nan
    match = re.search(rf"(\d+)\s*{re.escape(position)}\b", str(raw).upper())
    return float(match.group(1)) if match else np.nan


def parse_defensive_personnel(frame: pd.DataFrame) -> pd.DataFrame:
    """Add exact and simplified defensive personnel labels."""
    output = frame.copy()
    raw = output.get("defense_personnel", pd.Series(pd.NA, index=output.index))
    output["defense_personnel_exact"] = raw.astype("string")

    for position in ("DL", "LB", "DB"):
        output[f"n_{position.lower()}"] = raw.map(
            lambda value, pos=position: extract_personnel_count(value, pos)
        )

    db = output["n_db"]
    family = pd.Series("UNKNOWN", index=output.index, dtype="string")
    family.loc[db.notna() & (db <= 4)] = "BASE"
    family.loc[db == 5] = "NICKEL"
    family.loc[db == 6] = "DIME"
    family.loc[db >= 7] = "QUARTER_PLUS"
    output["defense_personnel_family"] = family
    return output


def parse_offensive_personnel(frame: pd.DataFrame) -> pd.DataFrame:
    """Add offensive RB / TE counts and standard personnel code."""
    output = frame.copy()
    raw = output.get("offense_personnel", pd.Series(pd.NA, index=output.index))

    output["n_rb"] = raw.map(lambda value: extract_personnel_count(value, "RB"))
    output["n_te"] = raw.map(lambda value: extract_personnel_count(value, "TE"))
    output["n_wr"] = raw.map(lambda value: extract_personnel_count(value, "WR"))

    valid = output["n_rb"].notna() & output["n_te"].notna()
    code = pd.Series(pd.NA, index=output.index, dtype="string")
    code.loc[valid] = (
        output.loc[valid, "n_rb"].astype(int).astype(str)
        + output.loc[valid, "n_te"].astype(int).astype(str)
    )
    output["offense_personnel_code"] = code
    return output


def normalize_qb_location(series: pd.Series) -> pd.Series:
    mapping = {
        "U": "UNDER_CENTER",
        "S": "SHOTGUN",
        "P": "PISTOL",
    }
    upper = series.astype("string").str.upper()
    return upper.map(mapping).fillna(upper)


def distance_group(series: pd.Series) -> pd.Series:
    values = pd.to_numeric(series, errors="coerce")
    return pd.cut(
        values,
        bins=[-np.inf, 2, 5, 8, np.inf],
        labels=["1-2", "3-5", "6-8", "9+"],
    ).astype("string")


def down_group(series: pd.Series) -> pd.Series:
    values = pd.to_numeric(series, errors="coerce")
    mapping = {1: "1ST", 2: "2ND", 3: "3RD", 4: "4TH"}
    return values.map(mapping).astype("string")


def merge_sources(
    pbp_raw,
    participation_raw,
    ftn_raw,
) -> tuple[pd.DataFrame, dict[str, int]]:
    """Join one season of PBP, participation, and FTN charting."""
    pbp = select_existing(to_pandas(pbp_raw), PBP_COLUMNS)
    participation = select_existing(to_pandas(participation_raw), PARTICIPATION_COLUMNS)
    ftn = select_existing(to_pandas(ftn_raw), FTN_COLUMNS)

    require_columns(pbp, ["game_id", "play_id"], "PBP")
    require_columns(participation, ["nflverse_game_id", "play_id"], "participation")
    require_columns(ftn, ["nflverse_game_id", "nflverse_play_id"], "FTN charting")

    pbp = pbp.rename(columns={"game_id": "nflverse_game_id"})
    participation = participation.rename(
        columns={"number_of_pass_rushers": "participation_n_pass_rushers"}
    )
    ftn = ftn.rename(
        columns={
            "nflverse_play_id": "play_id",
            "n_pass_rushers": "ftn_n_pass_rushers",
        }
    )

    keys = ["nflverse_game_id", "play_id"]
    diagnostics = {
        "pbp_duplicate_keys": int(pbp.duplicated(keys).sum()),
        "participation_duplicate_keys": int(participation.duplicated(keys).sum()),
        "ftn_duplicate_keys": int(ftn.duplicated(keys).sum()),
    }

    pbp = pbp.drop_duplicates(keys, keep="last")
    participation = participation.drop_duplicates(keys, keep="last")
    ftn = ftn.drop_duplicates(keys, keep="last")

    participation["participation_joined"] = True
    ftn["ftn_joined"] = True

    merged = pbp.merge(participation, on=keys, how="left", validate="one_to_one")
    merged = merged.merge(
        ftn,
        on=keys,
        how="left",
        suffixes=("", "_ftn"),
        validate="one_to_one",
    )

    merged["participation_joined"] = merged["participation_joined"].fillna(False)
    merged["ftn_joined"] = merged["ftn_joined"].fillna(False)

    if "ftn_n_pass_rushers" not in merged:
        merged["ftn_n_pass_rushers"] = np.nan
    if "participation_n_pass_rushers" not in merged:
        merged["participation_n_pass_rushers"] = np.nan

    merged["n_pass_rushers"] = merged["ftn_n_pass_rushers"].combine_first(
        merged["participation_n_pass_rushers"]
    )

    diagnostics["merged_rows"] = len(merged)
    return merged, diagnostics


def add_derived_fields(frame: pd.DataFrame) -> pd.DataFrame:
    """Build the first defensive tendency fields."""
    output = frame.copy()

    for column in [
        "pass_attempt",
        "rush_attempt",
        "qb_dropback",
        "no_play",
        "n_blitzers",
        "n_pass_rushers",
        "defenders_in_box",
    ]:
        if column not in output:
            output[column] = np.nan

    output["is_no_play"] = pd.to_numeric(output["no_play"], errors="coerce").fillna(0).eq(1)
    output["is_scrimmage_play"] = (
        output.get("play_type", pd.Series(pd.NA, index=output.index))
        .astype("string")
        .isin(["run", "pass"])
        & output.get("posteam", pd.Series(pd.NA, index=output.index)).notna()
        & output.get("defteam", pd.Series(pd.NA, index=output.index)).notna()
        & ~output["is_no_play"]
    )
    output["is_dropback"] = (
        output["is_scrimmage_play"]
        & pd.to_numeric(output["qb_dropback"], errors="coerce").fillna(0).eq(1)
    )
    output["is_run_play"] = (
        output["is_scrimmage_play"]
        & pd.to_numeric(output["rush_attempt"], errors="coerce").fillna(0).eq(1)
    )
    output["is_pass_attempt"] = (
        output["is_scrimmage_play"]
        & pd.to_numeric(output["pass_attempt"], errors="coerce").fillna(0).eq(1)
    )

    output["is_blitz"] = nullable_bool_from_condition(
        output["n_blitzers"],
        pd.to_numeric(output["n_blitzers"], errors="coerce").gt(0),
    )
    output["is_multi_blitz"] = nullable_bool_from_condition(
        output["n_blitzers"],
        pd.to_numeric(output["n_blitzers"], errors="coerce").ge(2),
    )
    output["is_four_man_rush"] = nullable_bool_from_condition(
        output["n_pass_rushers"],
        pd.to_numeric(output["n_pass_rushers"], errors="coerce").eq(4),
    )
    output["is_five_plus_rush"] = nullable_bool_from_condition(
        output["n_pass_rushers"],
        pd.to_numeric(output["n_pass_rushers"], errors="coerce").ge(5),
    )
    output["is_three_or_fewer_rush"] = nullable_bool_from_condition(
        output["n_pass_rushers"],
        pd.to_numeric(output["n_pass_rushers"], errors="coerce").le(3),
    )
    output["is_sim_pressure_proxy"] = (
        output["n_blitzers"].notna()
        & output["n_pass_rushers"].notna()
        & pd.to_numeric(output["n_blitzers"], errors="coerce").ge(1)
        & pd.to_numeric(output["n_pass_rushers"], errors="coerce").le(4)
    ).astype("boolean")

    output["is_light_box"] = nullable_bool_from_condition(
        output["defenders_in_box"],
        pd.to_numeric(output["defenders_in_box"], errors="coerce").le(6),
    )
    output["is_standard_box"] = nullable_bool_from_condition(
        output["defenders_in_box"],
        pd.to_numeric(output["defenders_in_box"], errors="coerce").eq(7),
    )
    output["is_heavy_box"] = nullable_bool_from_condition(
        output["defenders_in_box"],
        pd.to_numeric(output["defenders_in_box"], errors="coerce").ge(8),
    )

    if "qb_location" not in output:
        output["qb_location"] = pd.NA
    output["qb_location_group"] = normalize_qb_location(output["qb_location"])

    if "ydstogo" not in output:
        output["ydstogo"] = np.nan
    if "down" not in output:
        output["down"] = np.nan
    output["distance_group"] = distance_group(output["ydstogo"])
    output["down_group"] = down_group(output["down"])

    output = parse_defensive_personnel(output)
    output = parse_offensive_personnel(output)

    output["box_structure"] = pd.Series("UNKNOWN", index=output.index, dtype="string")
    output.loc[output["is_light_box"].fillna(False), "box_structure"] = "LIGHT_6_OR_FEWER"
    output.loc[output["is_standard_box"].fillna(False), "box_structure"] = "STANDARD_7"
    output.loc[output["is_heavy_box"].fillna(False), "box_structure"] = "HEAVY_8_PLUS"

    return output


def present_rate(frame: pd.DataFrame, column: str, mask: pd.Series) -> float:
    denominator = int(mask.sum())
    if denominator == 0 or column not in frame:
        return np.nan
    return float(frame.loc[mask, column].notna().mean())


def true_rate(frame: pd.DataFrame, column: str, mask: pd.Series) -> float:
    denominator = int(mask.sum())
    if denominator == 0 or column not in frame:
        return np.nan
    values = frame.loc[mask, column].dropna()
    return float(values.mean()) if len(values) else np.nan


def build_season_audit(
    frame: pd.DataFrame,
    season: int,
    diagnostics: dict[str, int],
) -> dict[str, object]:
    scrimmage = frame["is_scrimmage_play"]
    dropbacks = frame["is_dropback"]
    runs = frame["is_run_play"]

    audit = {
        "season": season,
        "rows": len(frame),
        "scrimmage_plays": int(scrimmage.sum()),
        "dropbacks": int(dropbacks.sum()),
        "run_plays": int(runs.sum()),
        "participation_join_rate_scrimmage": float(frame.loc[scrimmage, "participation_joined"].mean()),
        "ftn_join_rate_scrimmage": float(frame.loc[scrimmage, "ftn_joined"].mean()),
        "ftn_join_rate_dropbacks": float(frame.loc[dropbacks, "ftn_joined"].mean()),
        "coverage_type_present_dropbacks": present_rate(frame, "defense_coverage_type", dropbacks),
        "man_zone_present_dropbacks": present_rate(frame, "defense_man_zone_type", dropbacks),
        "defense_personnel_present_scrimmage": present_rate(frame, "defense_personnel", scrimmage),
        "box_count_present_scrimmage": present_rate(frame, "defenders_in_box", scrimmage),
        "pass_rushers_present_dropbacks": present_rate(frame, "n_pass_rushers", dropbacks),
        "blitzers_present_dropbacks": present_rate(frame, "n_blitzers", dropbacks),
        "qb_location_present_scrimmage": present_rate(frame, "qb_location_group", scrimmage),
        "qb_location_present_dropbacks": present_rate(frame, "qb_location_group", dropbacks),
        "blitz_rate_when_labeled": true_rate(frame, "is_blitz", dropbacks),
        "four_man_rush_rate_when_labeled": true_rate(frame, "is_four_man_rush", dropbacks),
        "light_box_rate_when_labeled": true_rate(frame, "is_light_box", scrimmage),
        "heavy_box_rate_when_labeled": true_rate(frame, "is_heavy_box", scrimmage),
    }
    audit.update(diagnostics)
    return audit


def value_count_rows(frame: pd.DataFrame, season: int) -> list[dict[str, object]]:
    fields_and_masks = {
        "defense_man_zone_type": frame["is_dropback"],
        "defense_coverage_type": frame["is_dropback"],
        "qb_location_group": frame["is_scrimmage_play"],
        "n_blitzers": frame["is_dropback"],
        "n_pass_rushers": frame["is_dropback"],
        "box_structure": frame["is_scrimmage_play"],
        "defense_personnel_family": frame["is_scrimmage_play"],
        "offense_personnel_code": frame["is_scrimmage_play"],
    }

    rows: list[dict[str, object]] = []
    for field, mask in fields_and_masks.items():
        if field not in frame:
            continue
        counts = (
            frame.loc[mask, field]
            .astype("string")
            .fillna("<NA>")
            .value_counts(dropna=False)
        )
        total = int(counts.sum())
        for value, count in counts.items():
            rows.append(
                {
                    "season": season,
                    "field": field,
                    "value": value,
                    "count": int(count),
                    "share": float(count / total) if total else np.nan,
                }
            )
    return rows


def exact_personnel_rows(frame: pd.DataFrame, season: int) -> pd.DataFrame:
    mask = frame["is_scrimmage_play"]
    values = (
        frame.loc[mask, "defense_personnel_exact"]
        .astype("string")
        .fillna("<NA>")
        .value_counts(dropna=False)
        .rename_axis("defense_personnel_exact")
        .reset_index(name="count")
    )
    values.insert(0, "season", season)
    values["share"] = values["count"] / values["count"].sum()
    return values


def data_dictionary() -> pd.DataFrame:
    rows = [
        ("is_scrimmage_play", "Derived", "Run or pass play with offense and defense teams present; no-play rows excluded."),
        ("is_dropback", "PBP", "Quarterback dropback indicator on eligible scrimmage plays."),
        ("defense_man_zone_type", "Participation", "Direct man-versus-zone label."),
        ("defense_coverage_type", "Participation", "Direct coverage-family label."),
        ("defenders_in_box", "Participation", "Number of defenders in the box at the snap."),
        ("is_light_box", "Derived", "Defenders in box <= 6."),
        ("is_standard_box", "Derived", "Defenders in box == 7."),
        ("is_heavy_box", "Derived", "Defenders in box >= 8."),
        ("defense_personnel_exact", "Participation", "Raw defensive personnel string."),
        ("defense_personnel_family", "Derived", "BASE <= 4 DB; NICKEL = 5 DB; DIME = 6 DB; QUARTER_PLUS >= 7 DB."),
        ("n_blitzers", "FTN charting", "Number of blitzers."),
        ("is_blitz", "Derived", "n_blitzers > 0."),
        ("is_multi_blitz", "Derived", "n_blitzers >= 2."),
        ("n_pass_rushers", "FTN charting / Participation", "FTN pass-rusher count when available; participation value used as fallback."),
        ("is_four_man_rush", "Derived", "n_pass_rushers == 4."),
        ("is_five_plus_rush", "Derived", "n_pass_rushers >= 5."),
        ("is_three_or_fewer_rush", "Derived", "n_pass_rushers <= 3."),
        ("is_sim_pressure_proxy", "Derived", "Proxy only: at least one blitzer and no more than four total pass rushers."),
        ("qb_location_group", "FTN charting", "Quarterback pre-snap alignment normalized to UNDER_CENTER, SHOTGUN, or PISTOL."),
        ("offense_personnel_code", "Participation", "Standard RB-TE personnel code parsed from offense_personnel."),
        ("down_group", "PBP", "1ST, 2ND, 3RD, or 4TH."),
        ("distance_group", "PBP", "Distance buckets: 1-2, 3-5, 6-8, 9+."),
    ]
    return pd.DataFrame(rows, columns=["field", "source", "definition"])
