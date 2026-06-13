# =============================================================================
# Defensive Advanced Scouting Tool
# Standalone Streamlit App — Version 1.2
#
# Tabs:
# - Overview
# - Identity Metrics
# - Situational Adjustments
# - Context Explorer
# - Personnel Splits
# - Methodology
#
# The app loads only compact files from app_data/.
# It does not load raw nflverse files or normalized play-level Parquet files.
# =============================================================================

from __future__ import annotations

from html import escape
from pathlib import Path

import pandas as pd
import streamlit as st


# =============================================================================
# 0. Page configuration
# =============================================================================

st.set_page_config(
    page_title="Defensive Advanced Scouting",
    page_icon="🛡️",
    layout="wide",
)


# =============================================================================
# 1. Paths and required app-data files
# =============================================================================

ROOT_DIR = Path(__file__).resolve().parent
APP_DATA_DIR = ROOT_DIR / "app_data"

TABLE_PATHS = {
    "identity_metrics": APP_DATA_DIR / "defensive_app_identity_metrics.parquet",
    "identity_cards": APP_DATA_DIR / "defensive_app_identity_cards.parquet",
    "contextual_interactions": APP_DATA_DIR / "defensive_app_contextual_interactions.parquet",
    "contextual_shift_cards": APP_DATA_DIR / "defensive_app_contextual_shift_cards.parquet",
    "contextual_shift_summary": APP_DATA_DIR / "defensive_app_contextual_shift_summary.parquet",
    "team_report_index": APP_DATA_DIR / "defensive_app_team_report_index.parquet",
    "season_metadata": APP_DATA_DIR / "defensive_app_season_metadata.parquet",
    "exact_personnel_packages": APP_DATA_DIR / "defensive_app_exact_personnel_packages.parquet",
}

REQUIRED_COLUMNS = {
    "identity_metrics": {
        "season", "defteam", "family", "metric", "label", "unit",
        "identity_team_snaps", "identity_shrunk_team_value",
        "identity_league_value", "identity_shrunk_deviation",
        "identity_z", "identity_absolute_z", "identity_tier",
        "identity_tier_rank", "signal_group", "headline",
    },
    "identity_cards": {
        "season", "defteam", "family", "metric", "label", "unit",
        "identity_team_snaps", "identity_shrunk_team_value",
        "identity_league_value", "identity_shrunk_deviation",
        "identity_z", "identity_absolute_z", "identity_tier",
        "identity_tier_rank", "signal_group", "headline",
    },
    "contextual_interactions": {
        "season", "defteam", "split_name", "split_value", "family",
        "metric", "label", "unit", "team_snaps", "team_value",
        "league_snaps", "league_value", "shrunk_deviation",
        "identity_shrunk_deviation", "shrunk_contextual_residual",
        "residual_z", "residual_absolute_z", "interaction_tier",
        "interaction_tier_rank", "signal_group", "headline",
    },
    "contextual_shift_cards": {
        "season", "defteam", "split_name", "split_value", "family",
        "metric", "label", "unit", "team_snaps",
        "shrunk_contextual_residual", "residual_z", "residual_absolute_z",
        "interaction_tier", "interaction_tier_rank", "signal_group",
        "headline",
    },
    "contextual_shift_summary": {
        "season", "defteam", "split_name", "split_value", "family",
        "metric", "label", "unit", "team_snaps",
        "shrunk_contextual_residual", "residual_z", "residual_absolute_z",
        "interaction_tier", "interaction_tier_rank", "signal_group",
        "headline",
    },
    "team_report_index": {
        "season", "defteam", "coverage_support_level",
        "coverage_alert_supported", "identity_cards",
        "contextual_shift_cards", "strong_contextual_shift_cards",
    },
    "season_metadata": {
        "season", "coverage_support_level", "coverage_alert_supported",
        "teams", "regular_scrimmage_plays", "regular_dropbacks",
        "identity_cards", "contextual_shift_summary_cards",
    },
    "exact_personnel_packages": {
        "season", "defteam", "context_type", "context_value",
        "defense_personnel_family", "defense_personnel_grouped",
        "team_snaps", "team_total_snaps", "team_share",
        "league_snaps", "league_total_snaps", "league_share",
        "raw_deviation",
    },
}


# =============================================================================
# 2. Cached data loading and validation
# =============================================================================

@st.cache_data(show_spinner=False)
def load_parquet(path: str) -> pd.DataFrame:
    parquet_path = Path(path)
    if not parquet_path.exists():
        raise FileNotFoundError(f"Required app-data file was not found: {parquet_path}")
    return pd.read_parquet(parquet_path)


@st.cache_data(show_spinner=False)
def load_app_tables() -> dict[str, pd.DataFrame]:
    return {
        table_name: load_parquet(str(path))
        for table_name, path in TABLE_PATHS.items()
    }


def validate_table_schema(
    table_name: str,
    dataframe: pd.DataFrame,
) -> None:
    missing = sorted(REQUIRED_COLUMNS[table_name] - set(dataframe.columns))
    if missing:
        raise KeyError(f"{table_name} is missing required columns: {missing}")


def validate_unique(
    table_name: str,
    dataframe: pd.DataFrame,
    key_columns: list[str],
) -> None:
    duplicates = int(dataframe.duplicated(key_columns).sum())
    if duplicates:
        raise ValueError(
            f"{table_name} contains {duplicates:,} duplicate rows on {key_columns}."
        )


try:
    TABLES = load_app_tables()

    for table_name, dataframe in TABLES.items():
        validate_table_schema(table_name, dataframe)

    validate_unique(
        "team_report_index",
        TABLES["team_report_index"],
        ["season", "defteam"],
    )
except Exception as exc:
    st.error("The compact app-data layer could not be loaded.")
    st.exception(exc)
    st.stop()


IDENTITY_METRICS = TABLES["identity_metrics"].copy()
IDENTITY_CARDS = TABLES["identity_cards"].copy()
CONTEXTUAL_INTERACTIONS = TABLES["contextual_interactions"].copy()
CONTEXTUAL_SHIFT_CARDS = TABLES["contextual_shift_cards"].copy()
CONTEXTUAL_SHIFT_SUMMARY = TABLES["contextual_shift_summary"].copy()
TEAM_REPORT_INDEX = TABLES["team_report_index"].copy()
SEASON_METADATA = TABLES["season_metadata"].copy()
EXACT_PERSONNEL_PACKAGES = TABLES["exact_personnel_packages"].copy()


# =============================================================================
# 3. Readable labels and formatting helpers
# =============================================================================

SIGNAL_GROUP_LABELS = {
    "MAN_ZONE_IDENTITY": "Man / Zone Identity",
    "COVERAGE_MIX": "Coverage Mix",
    "BLITZ_VOLUME": "Blitz Volume",
    "SIM_PRESSURE": "Simulated Pressure",
    "RUSH_COUNT_STRUCTURE": "Rush Count Structure",
    "BOX_STRUCTURE": "Box Structure",
    "PERSONNEL_MIX": "Personnel Mix",
}

FAMILY_LABELS = {
    "COVERAGE_STRUCTURE": "Coverage Structure",
    "COVERAGE_MIX": "Coverage Mix",
    "PRESSURE": "Pressure",
    "BOX": "Box Structure",
    "DEFENSE_PERSONNEL": "Defensive Personnel",
}

SPLIT_LABELS = {
    "OFFENSE_PERSONNEL": "Offensive Personnel",
    "QB_LOCATION": "QB Location",
    "BACKFIELD_STRUCTURE": "Backfield Structure",
    "MOTION": "Motion",
    "SITUATION": "Situation",
}

TIER_ORDER = {
    "STRONG": 0,
    "WATCH": 1,
    "BALANCED": 2,
    "SUPPRESS": 3,
}


def readable_token(value: object) -> str:
    if pd.isna(value):
        return "—"
    return str(value).replace("_", " ").title()


def readable_signal_group(value: object) -> str:
    return SIGNAL_GROUP_LABELS.get(str(value), readable_token(value))


def readable_family(value: object) -> str:
    return FAMILY_LABELS.get(str(value), readable_token(value))


def readable_split(value: object) -> str:
    return SPLIT_LABELS.get(str(value), readable_token(value))


def readable_split_value(split_name: object, split_value: object) -> str:
    if pd.isna(split_value):
        return "—"

    split_name = str(split_name)
    split_value = str(split_value)

    if split_name == "OFFENSE_PERSONNEL":
        return f"{split_value} Personnel"

    return readable_token(split_value)


def format_value(value: float, unit: str) -> str:
    if pd.isna(value):
        return "—"
    if unit == "rate":
        return f"{value:.1%}"
    return f"{value:.2f}"


def format_deviation(value: float, unit: str) -> str:
    if pd.isna(value):
        return "—"
    if unit == "rate":
        return f"{100 * value:+.1f} pp"
    return f"{value:+.2f}"


def format_z(value: float) -> str:
    if pd.isna(value):
        return "—"
    return f"{value:+.2f}"


def dataframe_to_csv_bytes(dataframe: pd.DataFrame) -> bytes:
    return dataframe.to_csv(index=False).encode("utf-8")


def ensure_valid_state(
    key: str,
    options: list,
    default=None,
) -> None:
    if not options:
        return

    if default not in options:
        default = options[0]

    if (
        key not in st.session_state
        or st.session_state[key] not in options
    ):
        st.session_state[key] = default


def top_sorted(
    dataframe: pd.DataFrame,
    rank_column: str,
    score_column: str,
) -> pd.DataFrame:
    if dataframe.empty:
        return dataframe.copy()

    return (
        dataframe
        .sort_values(
            [rank_column, score_column],
            ascending=[False, False],
        )
        .copy()
    )


# =============================================================================
# 4. Styling and reusable visual components
# =============================================================================

st.markdown(
    """
    <style>
        .block-container {
            padding-top: 1.35rem;
            padding-bottom: 2.2rem;
        }

        .scouting-card {
            border: 1px solid rgba(128, 128, 128, 0.30);
            border-radius: 0.70rem;
            padding: 0.90rem 1rem;
            margin-bottom: 0.75rem;
        }

        .card-tier {
            font-size: 0.72rem;
            font-weight: 700;
            letter-spacing: 0.08rem;
            opacity: 0.78;
        }

        .card-group {
            font-size: 1.02rem;
            font-weight: 700;
            margin-top: 0.18rem;
        }

        .card-headline {
            font-size: 0.94rem;
            margin-top: 0.36rem;
        }

        .card-footnote {
            font-size: 0.78rem;
            opacity: 0.75;
            margin-top: 0.38rem;
        }

        .support-note {
            font-size: 0.84rem;
            opacity: 0.80;
        }
    </style>
    """,
    unsafe_allow_html=True,
)


def render_identity_card(row: pd.Series) -> None:
    group = escape(readable_signal_group(row["signal_group"]))
    tier = escape(str(row["identity_tier"]))
    label = escape(str(row["label"]))
    deviation = escape(
        format_deviation(row["identity_shrunk_deviation"], row["unit"])
    )
    team_value = escape(
        format_value(row["identity_shrunk_team_value"], row["unit"])
    )
    league_value = escape(
        format_value(row["identity_league_value"], row["unit"])
    )
    snaps = int(row["identity_team_snaps"])
    z_score = escape(format_z(row["identity_z"]))

    st.markdown(
        f"""
        <div class="scouting-card">
            <div class="card-tier">{tier}</div>
            <div class="card-group">{group}</div>
            <div class="card-headline">
                <strong>{label}</strong> is <strong>{deviation}</strong>
                versus the selected season's league baseline.
            </div>
            <div class="card-footnote">
                Team: {team_value}
                &nbsp; | &nbsp;
                League: {league_value}
                &nbsp; | &nbsp;
                Snaps: {snaps:,}
                &nbsp; | &nbsp;
                Z-score: {z_score}
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_shift_card(row: pd.Series) -> None:
    group = escape(readable_signal_group(row["signal_group"]))
    tier = escape(str(row["interaction_tier"]))
    label = escape(str(row["label"]))
    context = escape(
        f"{readable_split(row['split_name'])}: "
        f"{readable_split_value(row['split_name'], row['split_value'])}"
    )
    residual = escape(
        format_deviation(row["shrunk_contextual_residual"], row["unit"])
    )
    snaps = int(row["team_snaps"])
    z_score = escape(format_z(row["residual_z"]))

    st.markdown(
        f"""
        <div class="scouting-card">
            <div class="card-tier">{tier}</div>
            <div class="card-group">{group}</div>
            <div class="card-headline">
                <strong>{label}</strong> shifts <strong>{residual}</strong>
                beyond the defense's normal identity when
                <strong>{context}</strong>.
            </div>
            <div class="card-footnote">
                Team snaps in context: {snaps:,}
                &nbsp; | &nbsp;
                Residual z-score: {z_score}
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


# =============================================================================
# 5. Sidebar filters with persistent state
# =============================================================================

available_seasons = sorted(
    TEAM_REPORT_INDEX["season"].dropna().astype(int).unique().tolist(),
    reverse=True,
)

ensure_valid_state(
    key="selected_season",
    options=available_seasons,
    default=max(available_seasons),
)

st.sidebar.title("Report Filters")

selected_season = st.sidebar.selectbox(
    "Season",
    options=available_seasons,
    key="selected_season",
)

season_index = (
    TEAM_REPORT_INDEX.loc[
        TEAM_REPORT_INDEX["season"].eq(selected_season)
    ]
    .copy()
)

available_teams = sorted(
    season_index["defteam"].dropna().astype(str).unique().tolist()
)

ensure_valid_state(
    key="selected_team",
    options=available_teams,
    default="DET",
)

selected_team = st.sidebar.selectbox(
    "Defense",
    options=available_teams,
    key="selected_team",
)

selected_index_row = (
    season_index.loc[
        season_index["defteam"].eq(selected_team)
    ]
    .iloc[0]
)

coverage_support_level = str(
    selected_index_row["coverage_support_level"]
)

coverage_alert_supported = bool(
    selected_index_row["coverage_alert_supported"]
)

st.sidebar.markdown("---")
st.sidebar.caption(
    "Default view: regular-season film only. Each defense is compared "
    "against the league baseline from the selected season."
)

if coverage_alert_supported:
    st.sidebar.success("Coverage alerts: full support")
else:
    st.sidebar.warning("Coverage alerts: limited support in 2022")


# =============================================================================
# 6. Filter the selected team-season report
# =============================================================================

selected_identity_metrics = (
    IDENTITY_METRICS.loc[
        IDENTITY_METRICS["season"].eq(selected_season)
        & IDENTITY_METRICS["defteam"].eq(selected_team)
    ]
    .copy()
)

selected_identity_cards = top_sorted(
    IDENTITY_CARDS.loc[
        IDENTITY_CARDS["season"].eq(selected_season)
        & IDENTITY_CARDS["defteam"].eq(selected_team)
    ],
    rank_column="identity_tier_rank",
    score_column="identity_absolute_z",
)

selected_shift_summary = top_sorted(
    CONTEXTUAL_SHIFT_SUMMARY.loc[
        CONTEXTUAL_SHIFT_SUMMARY["season"].eq(selected_season)
        & CONTEXTUAL_SHIFT_SUMMARY["defteam"].eq(selected_team)
    ],
    rank_column="interaction_tier_rank",
    score_column="residual_absolute_z",
)

selected_shift_cards = top_sorted(
    CONTEXTUAL_SHIFT_CARDS.loc[
        CONTEXTUAL_SHIFT_CARDS["season"].eq(selected_season)
        & CONTEXTUAL_SHIFT_CARDS["defteam"].eq(selected_team)
    ],
    rank_column="interaction_tier_rank",
    score_column="residual_absolute_z",
)

selected_context_interactions = (
    CONTEXTUAL_INTERACTIONS.loc[
        CONTEXTUAL_INTERACTIONS["season"].eq(selected_season)
        & CONTEXTUAL_INTERACTIONS["defteam"].eq(selected_team)
    ]
    .copy()
)

selected_exact_personnel = (
    EXACT_PERSONNEL_PACKAGES.loc[
        EXACT_PERSONNEL_PACKAGES["season"].eq(selected_season)
        & EXACT_PERSONNEL_PACKAGES["defteam"].eq(selected_team)
    ]
    .copy()
)

selected_season_metadata = (
    SEASON_METADATA.loc[
        SEASON_METADATA["season"].eq(selected_season)
    ]
    .iloc[0]
)


# =============================================================================
# 7. Table builders
# =============================================================================

def prepare_identity_table(dataframe: pd.DataFrame) -> pd.DataFrame:
    output = dataframe.copy()

    output["Family"] = output["family"].map(readable_family)
    output["Metric"] = output["label"]
    output["Team Snaps"] = output["identity_team_snaps"].astype(int)
    output["Team"] = output.apply(
        lambda row: format_value(
            row["identity_shrunk_team_value"],
            row["unit"],
        ),
        axis=1,
    )
    output["League"] = output.apply(
        lambda row: format_value(
            row["identity_league_value"],
            row["unit"],
        ),
        axis=1,
    )
    output["Deviation"] = output.apply(
        lambda row: format_deviation(
            row["identity_shrunk_deviation"],
            row["unit"],
        ),
        axis=1,
    )
    output["Z-Score"] = output["identity_z"].map(format_z)
    output["Tier"] = output["identity_tier"]

    return output[
        [
            "Family",
            "Metric",
            "Team Snaps",
            "Team",
            "League",
            "Deviation",
            "Z-Score",
            "Tier",
        ]
    ]


def prepare_shift_table(dataframe: pd.DataFrame) -> pd.DataFrame:
    output = dataframe.copy()

    output["Context Family"] = output["split_name"].map(readable_split)
    output["Context"] = output.apply(
        lambda row: readable_split_value(
            row["split_name"],
            row["split_value"],
        ),
        axis=1,
    )
    output["Signal Group"] = output["signal_group"].map(readable_signal_group)
    output["Metric"] = output["label"]
    output["Team Snaps"] = output["team_snaps"].astype(int)
    output["True Residual"] = output.apply(
        lambda row: format_deviation(
            row["shrunk_contextual_residual"],
            row["unit"],
        ),
        axis=1,
    )
    output["Residual Z"] = output["residual_z"].map(format_z)
    output["Tier"] = output["interaction_tier"]

    return output[
        [
            "Tier",
            "Context Family",
            "Context",
            "Signal Group",
            "Metric",
            "Team Snaps",
            "True Residual",
            "Residual Z",
        ]
    ]


def prepare_context_explorer_table(dataframe: pd.DataFrame) -> pd.DataFrame:
    output = dataframe.copy()

    output["Family"] = output["family"].map(readable_family)
    output["Metric"] = output["label"]
    output["Team Snaps"] = output["team_snaps"].astype(int)
    output["Team"] = output.apply(
        lambda row: format_value(row["team_value"], row["unit"]),
        axis=1,
    )
    output["League"] = output.apply(
        lambda row: format_value(row["league_value"], row["unit"]),
        axis=1,
    )
    output["Context vs League"] = output.apply(
        lambda row: format_deviation(row["shrunk_deviation"], row["unit"]),
        axis=1,
    )
    output["Overall Identity"] = output.apply(
        lambda row: format_deviation(
            row["identity_shrunk_deviation"],
            row["unit"],
        ),
        axis=1,
    )
    output["True Residual"] = output.apply(
        lambda row: format_deviation(
            row["shrunk_contextual_residual"],
            row["unit"],
        ),
        axis=1,
    )
    output["Residual Z"] = output["residual_z"].map(format_z)
    output["Tier"] = output["interaction_tier"]

    return output[
        [
            "Family",
            "Metric",
            "Team Snaps",
            "Team",
            "League",
            "Context vs League",
            "Overall Identity",
            "True Residual",
            "Residual Z",
            "Tier",
        ]
    ]


def prepare_personnel_family_table(dataframe: pd.DataFrame) -> pd.DataFrame:
    if dataframe.empty:
        return pd.DataFrame()

    team_total = float(dataframe["team_total_snaps"].iloc[0])
    league_total = float(dataframe["league_total_snaps"].iloc[0])

    grouped = (
        dataframe
        .groupby(
            "defense_personnel_family",
            dropna=False,
        )
        .agg(
            team_snaps=("team_snaps", "sum"),
            league_snaps=("league_snaps", "sum"),
        )
        .reset_index()
    )

    grouped["Team Share"] = grouped["team_snaps"] / team_total
    grouped["League Share"] = grouped["league_snaps"] / league_total
    grouped["Deviation"] = grouped["Team Share"] - grouped["League Share"]

    grouped["Personnel Family"] = (
        grouped["defense_personnel_family"]
        .map(readable_token)
    )
    grouped["Team Snaps"] = grouped["team_snaps"].astype(int)
    grouped["Team Share"] = grouped["Team Share"].map(lambda value: f"{value:.1%}")
    grouped["League Share"] = grouped["League Share"].map(lambda value: f"{value:.1%}")
    grouped["Deviation"] = grouped["Deviation"].map(
        lambda value: f"{100 * value:+.1f} pp"
    )

    return grouped[
        [
            "Personnel Family",
            "Team Snaps",
            "Team Share",
            "League Share",
            "Deviation",
        ]
    ]


def prepare_exact_personnel_table(dataframe: pd.DataFrame) -> pd.DataFrame:
    output = dataframe.copy()

    output["Personnel Family"] = output["defense_personnel_family"].map(
        readable_token
    )
    output["Exact Package"] = output["defense_personnel_grouped"]
    output["Team Snaps"] = output["team_snaps"].astype(int)
    output["Team Share"] = output["team_share"].map(lambda value: f"{value:.1%}")
    output["League Share"] = output["league_share"].map(lambda value: f"{value:.1%}")
    output["Deviation"] = output["raw_deviation"].map(
        lambda value: f"{100 * value:+.1f} pp"
    )

    return output[
        [
            "Personnel Family",
            "Exact Package",
            "Team Snaps",
            "Team Share",
            "League Share",
            "Deviation",
        ]
    ]


# =============================================================================
# 8. Page header and support badges
# =============================================================================

st.title("🛡️ Defensive Advanced Scouting")
st.caption(
    "Standalone defensive game-planning dashboard: persistent identities, "
    "true contextual adjustments, exploratory splits, and personnel detail."
)

header_1, header_2, header_3, header_4, header_5 = st.columns(5)

header_1.metric("Defense", selected_team)
header_2.metric("Season", str(selected_season))
header_3.metric("Identity Cards", int(selected_index_row["identity_cards"]))
header_4.metric(
    "Contextual Shifts",
    int(selected_index_row["contextual_shift_cards"]),
)
header_5.metric(
    "Strong Shifts",
    int(selected_index_row["strong_contextual_shift_cards"]),
)

support_1, support_2, support_3 = st.columns(3)

support_1.info(f"Coverage support: **{coverage_support_level}**")
support_2.info(
    "Regular-season scrimmage plays: "
    f"**{int(selected_season_metadata['regular_scrimmage_plays']):,}**"
)
support_3.info(
    "Regular-season dropbacks: "
    f"**{int(selected_season_metadata['regular_dropbacks']):,}**"
)

if not coverage_alert_supported:
    st.warning(
        "2022 coverage alerts are intentionally suppressed. Personnel, "
        "pressure, rush-count, and box-structure metrics remain supported. "
        "The underlying 2022 coverage labels are retained for research but "
        "are not promoted into scouting cards because missingness is "
        "systematically concentrated on sacks and scrambles."
    )


# =============================================================================
# 9. Navigation tabs
# =============================================================================

(
    overview_tab,
    identity_tab,
    shifts_tab,
    explorer_tab,
    personnel_tab,
    methodology_tab,
) = st.tabs(
    [
        "Overview",
        "Identity Metrics",
        "Situational Adjustments",
        "Context Explorer",
        "Personnel Splits",
        "Methodology",
    ]
)


# =============================================================================
# 10. Overview redesign
# =============================================================================

with overview_tab:
    st.subheader(f"{selected_team} Defensive Game-Planning Summary")
    st.write(
        "The overview separates persistent defensive identity from true "
        "situational adjustments. Identity cards describe what the defense "
        "generally does. Situational cards describe where the defense changes "
        "beyond its normal baseline."
    )

    with st.popover("How should I read this report?"):
        st.markdown(
            """
            **Defensive Identity** captures persistent league-relative tendencies.

            **Situational Adjustments** remove that persistent identity and show
            where a defense changes its behavior in a specific context.

            A contextual shift is therefore more informative than a raw split:
            it indicates a behavior change beyond what the defense normally does.
            """
        )

    identity_column, shift_column = st.columns(2)

    with identity_column:
        st.markdown("### Defensive Identity")

        if selected_identity_cards.empty:
            st.info("No strong or watch-level identity cards were generated.")
        else:
            for _, row in selected_identity_cards.head(5).iterrows():
                render_identity_card(row)

    with shift_column:
        st.markdown("### True Situational Adjustments")

        if selected_shift_summary.empty:
            st.info("No strong or watch-level contextual shifts were generated.")
        else:
            for _, row in selected_shift_summary.head(5).iterrows():
                render_shift_card(row)

    st.markdown("---")
    st.markdown("### Data Support")

    data_1, data_2, data_3, data_4 = st.columns(4)

    data_1.metric("Coverage Support", coverage_support_level)
    data_2.metric("Teams", int(selected_season_metadata["teams"]))
    data_3.metric(
        "Regular-Season Plays",
        f"{int(selected_season_metadata['regular_scrimmage_plays']):,}",
    )
    data_4.metric(
        "Regular-Season Dropbacks",
        f"{int(selected_season_metadata['regular_dropbacks']):,}",
    )


# =============================================================================
# 11. Identity Metrics tab
# =============================================================================

with identity_tab:
    st.subheader(f"{selected_team} Full Defensive Identity Table")
    st.write(
        "This table preserves balanced metrics as well as strong and "
        "watch-level tendencies. Use the filters to isolate coverage, pressure, "
        "box structure, or personnel."
    )

    family_options = sorted(
        selected_identity_metrics["family"].dropna().astype(str).unique().tolist()
    )

    tier_options = [
        tier
        for tier in ["STRONG", "WATCH", "BALANCED", "SUPPRESS"]
        if tier in selected_identity_metrics["identity_tier"].dropna().unique()
    ]

    identity_filter_1, identity_filter_2 = st.columns(2)

    with identity_filter_1:
        selected_identity_families = st.multiselect(
            "Metric families",
            options=family_options,
            default=family_options,
            format_func=readable_family,
            key="identity_metric_families",
        )

    with identity_filter_2:
        selected_identity_tiers = st.multiselect(
            "Identity tiers",
            options=tier_options,
            default=tier_options,
            key="identity_metric_tiers",
        )

    identity_table_source = (
        selected_identity_metrics.loc[
            selected_identity_metrics["family"].isin(selected_identity_families)
            & selected_identity_metrics["identity_tier"].isin(selected_identity_tiers)
        ]
        .sort_values(
            ["family", "identity_absolute_z"],
            ascending=[True, False],
        )
        .copy()
    )

    identity_display = prepare_identity_table(identity_table_source)

    st.dataframe(
        identity_display,
        hide_index=True,
        use_container_width=True,
    )

    st.download_button(
        "Download identity table",
        data=dataframe_to_csv_bytes(identity_display),
        file_name=f"{selected_team}_{selected_season}_defensive_identity.csv",
        mime="text/csv",
    )


# =============================================================================
# 12. Situational Adjustments tab
# =============================================================================

with shifts_tab:
    st.subheader(f"{selected_team} True Situational Adjustments")
    st.write(
        "These rows identify where the defense changes materially beyond its "
        "persistent identity. The residual is the contextual tendency after "
        "subtracting the defense's overall league-relative baseline."
    )

    with st.popover("What is a true contextual residual?"):
        st.markdown(
            """
            A raw contextual split can repeat a team's overall identity.

            The **true contextual residual** removes that baseline:

            `contextual deviation − overall identity deviation`

            This isolates the contexts in which the defense changes behavior
            beyond what it normally does.
            """
        )

    show_all_shift_cards = st.toggle(
        "Show all deduplicated context-bucket cards",
        value=False,
        help=(
            "The default table uses the concise primary-context summary. "
            "Enable this to inspect secondary contexts as well."
        ),
    )

    shift_source = (
        selected_shift_cards
        if show_all_shift_cards
        else selected_shift_summary
    )

    shift_family_options = sorted(
        shift_source["split_name"].dropna().astype(str).unique().tolist()
    )

    shift_tier_options = [
        tier
        for tier in ["STRONG", "WATCH"]
        if tier in shift_source["interaction_tier"].dropna().unique()
    ]

    shift_filter_1, shift_filter_2 = st.columns(2)

    with shift_filter_1:
        selected_shift_families = st.multiselect(
            "Context families",
            options=shift_family_options,
            default=shift_family_options,
            format_func=readable_split,
            key="shift_context_families",
        )

    with shift_filter_2:
        selected_shift_tiers = st.multiselect(
            "Shift tiers",
            options=shift_tier_options,
            default=shift_tier_options,
            key="shift_tiers",
        )

    filtered_shift_source = (
        shift_source.loc[
            shift_source["split_name"].isin(selected_shift_families)
            & shift_source["interaction_tier"].isin(selected_shift_tiers)
        ]
        .copy()
    )

    shift_display = prepare_shift_table(filtered_shift_source)

    if shift_display.empty:
        st.info("No contextual shifts match the selected filters.")
    else:
        st.dataframe(
            shift_display,
            hide_index=True,
            use_container_width=True,
        )

    st.download_button(
        "Download situational-adjustment table",
        data=dataframe_to_csv_bytes(shift_display),
        file_name=f"{selected_team}_{selected_season}_situational_adjustments.csv",
        mime="text/csv",
    )


# =============================================================================
# 13. Context Explorer tab
# =============================================================================

with explorer_tab:
    st.subheader(f"{selected_team} Context Explorer")
    st.write(
        "Select one offensive presentation or game situation to inspect every "
        "available defensive response metric. The table separates the split's "
        "league-relative result from the defense's overall identity and the "
        "remaining true residual."
    )

    with st.popover("How are the Context Explorer columns different?"):
        st.markdown(
            """
            **Context vs League** compares the defense with the league in the
            selected context.

            **Overall Identity** shows the defense's persistent league-relative
            tendency for the same metric.

            **True Residual** subtracts overall identity from the contextual
            result. This is the most useful column for identifying a genuine
            situational change.
            """
        )

    explorer_split_options = sorted(
        selected_context_interactions["split_name"]
        .dropna()
        .astype(str)
        .unique()
        .tolist()
    )

    ensure_valid_state(
        key="explorer_split_name",
        options=explorer_split_options,
        default="SITUATION",
    )

    explorer_filter_1, explorer_filter_2 = st.columns(2)

    with explorer_filter_1:
        selected_explorer_split = st.selectbox(
            "Context family",
            options=explorer_split_options,
            format_func=readable_split,
            key="explorer_split_name",
        )

    explorer_value_options = sorted(
        selected_context_interactions.loc[
            selected_context_interactions["split_name"].eq(
                selected_explorer_split
            ),
            "split_value",
        ]
        .dropna()
        .astype(str)
        .unique()
        .tolist()
    )

    ensure_valid_state(
        key="explorer_split_value",
        options=explorer_value_options,
        default=explorer_value_options[0] if explorer_value_options else None,
    )

    with explorer_filter_2:
        selected_explorer_value = st.selectbox(
            "Context value",
            options=explorer_value_options,
            format_func=lambda value: readable_split_value(
                selected_explorer_split,
                value,
            ),
            key="explorer_split_value",
        )

    explorer_source = (
        selected_context_interactions.loc[
            selected_context_interactions["split_name"].eq(
                selected_explorer_split
            )
            & selected_context_interactions["split_value"].astype(str).eq(
                str(selected_explorer_value)
            )
        ]
        .copy()
    )

    explorer_family_options = sorted(
        explorer_source["family"].dropna().astype(str).unique().tolist()
    )

    selected_explorer_families = st.multiselect(
        "Metric families",
        options=explorer_family_options,
        default=explorer_family_options,
        format_func=readable_family,
        key="explorer_metric_families",
    )

    explorer_source = (
        explorer_source.loc[
            explorer_source["family"].isin(selected_explorer_families)
        ]
        .sort_values(
            ["family", "residual_absolute_z"],
            ascending=[True, False],
        )
        .copy()
    )

    explorer_display = prepare_context_explorer_table(explorer_source)

    st.dataframe(
        explorer_display,
        hide_index=True,
        use_container_width=True,
    )

    st.download_button(
        "Download context-explorer table",
        data=dataframe_to_csv_bytes(explorer_display),
        file_name=(
            f"{selected_team}_{selected_season}_"
            f"{selected_explorer_split}_{selected_explorer_value}.csv"
        ),
        mime="text/csv",
    )


# =============================================================================
# 14. Personnel Splits tab
# =============================================================================

with personnel_tab:
    st.subheader(f"{selected_team} Defensive Personnel Splits")
    st.write(
        "The primary view summarizes base, nickel, dime, and quarter-plus "
        "usage. The detailed view shows exact DL-LB-DB packages. Interpret "
        "DL-versus-LB detail cautiously because edge-player labels can vary "
        "across teams and source eras."
    )

    with st.popover("Why separate simplified and exact personnel views?"):
        st.markdown(
            """
            **Simplified personnel families** use defensive-back count:
            base, nickel, dime, and quarter-plus. This is the most stable lens.

            **Exact packages** preserve DL-LB-DB detail. They add football
            context, but edge defenders may be labeled differently across
            teams and source eras. Treat exact packages as descriptive detail,
            not a perfect front classification.
            """
        )

    personnel_context_mode = st.radio(
        "Personnel context",
        options=["OVERALL", "OFFENSE_PERSONNEL"],
        format_func=lambda value: (
            "Overall"
            if value == "OVERALL"
            else "By offensive personnel"
        ),
        horizontal=True,
        key="personnel_context_mode",
    )

    if personnel_context_mode == "OVERALL":
        personnel_context_value = "OVERALL"
    else:
        personnel_value_options = sorted(
            selected_exact_personnel.loc[
                selected_exact_personnel["context_type"].eq(
                    "OFFENSE_PERSONNEL"
                ),
                "context_value",
            ]
            .dropna()
            .astype(str)
            .unique()
            .tolist()
        )

        ensure_valid_state(
            key="personnel_context_value",
            options=personnel_value_options,
            default="11",
        )

        personnel_context_value = st.selectbox(
            "Offensive personnel",
            options=personnel_value_options,
            format_func=lambda value: f"{value} Personnel",
            key="personnel_context_value",
        )

    personnel_source = (
        selected_exact_personnel.loc[
            selected_exact_personnel["context_type"].eq(
                personnel_context_mode
            )
            & selected_exact_personnel["context_value"].astype(str).eq(
                str(personnel_context_value)
            )
        ]
        .copy()
    )

    if personnel_source.empty:
        st.info("No personnel rows are available for the selected context.")
    else:
        st.markdown("### Simplified Personnel Families")

        family_display = prepare_personnel_family_table(personnel_source)

        st.dataframe(
            family_display,
            hide_index=True,
            use_container_width=True,
        )

        st.markdown("### Exact DL-LB-DB Packages")

        minimum_package_snaps = st.slider(
            "Minimum team snaps for exact-package table",
            min_value=1,
            max_value=max(1, int(personnel_source["team_snaps"].max())),
            value=min(10, max(1, int(personnel_source["team_snaps"].max()))),
            key="minimum_exact_package_snaps",
        )

        exact_source = (
            personnel_source.loc[
                personnel_source["team_snaps"].ge(minimum_package_snaps)
            ]
            .sort_values(
                ["team_share", "team_snaps"],
                ascending=[False, False],
            )
            .copy()
        )

        exact_display = prepare_exact_personnel_table(exact_source)

        st.dataframe(
            exact_display,
            hide_index=True,
            use_container_width=True,
        )

        personnel_download = (
            exact_display.copy()
            if not exact_display.empty
            else prepare_exact_personnel_table(personnel_source)
        )

        st.download_button(
            "Download personnel-split table",
            data=dataframe_to_csv_bytes(personnel_download),
            file_name=(
                f"{selected_team}_{selected_season}_"
                f"{personnel_context_mode}_{personnel_context_value}_"
                "personnel_packages.csv"
            ),
            mime="text/csv",
        )


# =============================================================================
# 15. Methodology tab
# =============================================================================

with methodology_tab:
    st.subheader("Methodology")

    st.markdown(
        """
        ### Defensive identity

        Defensive identity metrics summarize how frequently a defense uses a
        structure relative to the same-season league baseline.

        Examples include man coverage rate, Cover 1 rate, blitz rate,
        four-man rush rate, light-box rate, heavy-box rate, and base,
        nickel, or dime-plus personnel rates.

        ### True situational adjustments

        A raw split can repeat a team's persistent identity. The situational
        layer therefore calculates a residual:

        `contextual deviation − overall identity deviation`

        This separates persistent defensive style from a meaningful change in
        a specific offensive presentation or game situation.

        ### Shrinkage

        Team tendencies are partially pooled toward the same-season league
        baseline. Contextual residuals are also shrunk toward zero. This reduces
        the prominence of unstable small-sample differences while preserving
        meaningful signals.

        ### Season-specific baselines

        Every report uses the selected season's league baseline rather than a
        pooled historical baseline. This prevents league-wide changes from
        being mistaken for individual defensive identity.

        ### 2022 coverage limitation

        Personnel, box-count, and FTN pressure metrics have full 2022 support.
        Coverage alerts are intentionally suppressed for 2022 because missing
        coverage labels are systematically concentrated on sacks and scrambles.
        Raw labels remain preserved in the normalized development tables.

        ### Simulated-pressure proxy

        The simulated-pressure field is deliberately labeled as a proxy. It
        identifies dropbacks with at least one recorded blitzer and four or
        fewer total rushers. It is useful for scouting but should not be treated
        as a perfect classification of pressure design.

        ### Personnel interpretation

        Base, nickel, dime, and quarter-plus classifications are the primary
        personnel lens. Exact DL-LB-DB packages provide deeper descriptive
        detail. DL-versus-LB classifications may vary across systems because
        edge defenders can be labeled differently by team and source era.
        """
    )


# =============================================================================
# 16. Footer
# =============================================================================

st.markdown("---")
st.caption(
    "Defensive Advanced Scouting Tool v1.2 | Standalone defensive "
    "game-planning dashboard | Regular-season baselines by default"
)
