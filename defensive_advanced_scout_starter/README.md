# Defensive Advanced Scouting Tool — Phase 1 Data Build

This is the first data-layer build for a defensive counterpart to the offensive advanced scouting tool.

## What this phase does

The script downloads nflverse play-by-play, participation, and FTN charting data one season at a time; joins them at the play level; derives the first defensive tendency fields; and exports audit files before any Streamlit application logic is written.

The one-season-at-a-time design is intentional. It avoids loading a large multi-season play-level dataframe into memory and keeps the development pipeline compatible with a later lightweight Streamlit deployment.

## Data layers

- `load_pbp()`: game context, offense and defense teams, down, distance, EPA, play type.
- `load_participation()`: defenders in box, defensive personnel, pass rushers, man-zone label, coverage family.
- `load_ftn_charting()`: quarterback location, motion, play action, RPO, blitzers, pass rushers.

## Install and run on Windows

```bat
conda activate ds_clean
cd C:\Users\shaan\defensive_advanced_scout_starter
pip install -r requirements.txt
python scripts\01_build_defensive_scout_data.py --seasons 2022 2023 2024 2025
```

You can also double-click `run_build.bat` after activating the environment in a terminal.

## Outputs

Processed play-level tables:

```text
data/processed/defensive_scout_play_level_normalized_2022.parquet
data/processed/defensive_scout_play_level_normalized_2023.parquet
data/processed/defensive_scout_play_level_normalized_2024.parquet
data/processed/defensive_scout_play_level_normalized_2025.parquet
```

Audit outputs:

```text
data/audit/audit_by_season.csv
data/audit/audit_value_counts.csv
data/audit/audit_exact_defense_personnel.csv
data/audit/defensive_scout_data_dictionary.csv
data/audit/join_failures_<season>.csv
```

## First review checkpoint

After the build completes, share:

```text
data/audit/audit_by_season.csv
data/audit/audit_value_counts.csv
data/audit/audit_exact_defense_personnel.csv
```

The next phase should only begin after reviewing label coverage, null rates, and package formats.
