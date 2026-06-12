from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import pandas as pd


MATCHES_FILE = "group_stage_v1_3_environment_adjusted_predictions.csv"
CHAMPIONS_FILE = "champion_probabilities_v1_3_environment.csv"
STAGES_FILE = "team_stage_probabilities_v1_3_environment.csv"
UPSET_RISKS_FILE = "top20_environment_upset_risk_matches.csv"
PROBABILITY_CHANGES_FILE = "top20_matches_largest_probability_change.csv"
CHAMPION_CHANGES_FILE = "champion_probability_change_vs_exp15.csv"
SCORE_DISTRIBUTIONS_FILE = "group_stage_score_distribution_long.csv"


@dataclass(frozen=True)
class DataBundle:
    matches: pd.DataFrame
    champions: pd.DataFrame
    stage_probabilities: pd.DataFrame
    upset_risks: pd.DataFrame
    probability_changes: pd.DataFrame
    champion_changes: pd.DataFrame
    score_distributions: pd.DataFrame


def _read_csv(data_dir: Path, file_name: str) -> pd.DataFrame:
    path = data_dir / file_name
    if not path.exists():
        raise FileNotFoundError(f"Missing packaged data file: {path}")
    return pd.read_csv(path)


def load_data_bundle(data_dir: Path) -> DataBundle:
    matches = _read_csv(data_dir, MATCHES_FILE).sort_values("match_id").reset_index(drop=True)
    champions = _read_csv(data_dir, CHAMPIONS_FILE).sort_values("P_Champion", ascending=False).reset_index(drop=True)
    stages = _read_csv(data_dir, STAGES_FILE).sort_values("P_Champion", ascending=False).reset_index(drop=True)
    upset_risks = _read_csv(data_dir, UPSET_RISKS_FILE).sort_values("upset_risk_score", ascending=False).reset_index(drop=True)
    probability_changes = _read_csv(data_dir, PROBABILITY_CHANGES_FILE).sort_values(
        "max_abs_probability_change",
        ascending=False,
    ).reset_index(drop=True)
    champion_changes = _read_csv(data_dir, CHAMPION_CHANGES_FILE).sort_values(
        "delta_P_Champion",
        ascending=False,
    ).reset_index(drop=True)
    score_distributions = _read_csv(data_dir, SCORE_DISTRIBUTIONS_FILE).sort_values(
        ["match_id", "probability"],
        ascending=[True, False],
    ).reset_index(drop=True)
    return DataBundle(
        matches=matches,
        champions=champions,
        stage_probabilities=stages,
        upset_risks=upset_risks,
        probability_changes=probability_changes,
        champion_changes=champion_changes,
        score_distributions=score_distributions,
    )


def format_percent(value: object, digits: int = 2) -> str:
    number = pd.to_numeric(value, errors="coerce")
    if pd.isna(number):
        return "-"
    return f"{float(number) * 100:.{digits}f}%"


def score_pie_data(score_distributions: pd.DataFrame, match_id: int, top_n: int = 8) -> pd.DataFrame:
    match_scores = score_distributions[score_distributions["match_id"].astype(int) == int(match_id)].copy()
    if match_scores.empty:
        return pd.DataFrame(columns=["score", "probability", "probability_pct"])
    match_scores["probability"] = pd.to_numeric(match_scores["probability"], errors="coerce").fillna(0.0)
    match_scores = match_scores.sort_values("probability", ascending=False).reset_index(drop=True)
    top_scores = match_scores.head(top_n)[["score", "probability"]].copy()
    remainder = float(match_scores.iloc[top_n:]["probability"].sum())
    if remainder > 0:
        top_scores = pd.concat(
            [
                top_scores,
                pd.DataFrame([{"score": "Other scores", "probability": remainder}]),
            ],
            ignore_index=True,
        )
    top_scores["probability_pct"] = top_scores["probability"].map(format_percent)
    return top_scores


def result_label(value: object) -> str:
    labels = {
        "HomeWin": "主队胜",
        "Draw": "平局",
        "AwayWin": "客队胜",
    }
    text = str(value)
    return labels.get(text, text)


def risk_tier(score: object) -> str:
    number = pd.to_numeric(score, errors="coerce")
    if pd.isna(number):
        return "未知"
    if float(number) >= 0.42:
        return "高风险"
    if float(number) >= 0.34:
        return "中风险"
    return "低风险"


def all_teams(matches: pd.DataFrame) -> list[str]:
    teams = pd.concat([matches["home_team"], matches["away_team"]], ignore_index=True).dropna().astype(str)
    return sorted(teams.unique().tolist())


def stadium_distribution(matches: pd.DataFrame) -> pd.DataFrame:
    columns = ["stadium", "city", "country", "latitude", "longitude", "altitude_m"]
    stadiums = (
        matches.groupby(columns, dropna=False)
        .agg(match_count=("match_id", "count"))
        .reset_index()
        .sort_values(["country", "city", "stadium"])
        .reset_index(drop=True)
    )
    stadiums["latitude"] = pd.to_numeric(stadiums["latitude"], errors="coerce")
    stadiums["longitude"] = pd.to_numeric(stadiums["longitude"], errors="coerce")
    stadiums["altitude_m"] = pd.to_numeric(stadiums["altitude_m"], errors="coerce")
    stadiums = stadiums.dropna(subset=["latitude", "longitude"]).reset_index(drop=True)
    country_colors = {
        "United States": [26, 83, 255, 205],
        "Mexico": [0, 158, 96, 210],
        "Canada": [220, 38, 38, 210],
    }
    stadiums["color"] = stadiums["country"].map(country_colors).apply(lambda value: value or [15, 23, 42, 200])
    stadiums["marker_radius"] = 65000 + stadiums["match_count"].astype(float) * 18000
    stadiums["map_label"] = stadiums["stadium"] + " (" + stadiums["match_count"].astype(str) + ")"
    return stadiums


def filter_matches(
    matches: pd.DataFrame,
    group: str = "全部",
    team: str = "全部",
    confidence: str = "全部",
) -> pd.DataFrame:
    filtered = matches.copy()
    if group != "全部":
        filtered = filtered[filtered["group"].astype(str) == group]
    if team != "全部":
        team_mask = (filtered["home_team"].astype(str) == team) | (filtered["away_team"].astype(str) == team)
        filtered = filtered[team_mask]
    if confidence != "全部":
        filtered = filtered[filtered["confidence_level_v13_env"].astype(str) == confidence]
    if "match_id" in filtered.columns:
        filtered = filtered.sort_values("match_id")
    return filtered.reset_index(drop=True)


def display_matches(matches: pd.DataFrame) -> pd.DataFrame:
    columns = [
        "match_id",
        "group",
        "date",
        "home_team",
        "away_team",
        "predicted_result_v13_env",
        "P_HomeWin_v13_env",
        "P_Draw_v13_env",
        "P_AwayWin_v13_env",
        "most_likely_score",
        "venue",
        "hist5_weather_stress_class",
        "confidence_level_v13_env",
    ]
    table = matches[columns].copy()
    table["predicted_result_v13_env"] = table["predicted_result_v13_env"].map(result_label)
    for column in ["P_HomeWin_v13_env", "P_Draw_v13_env", "P_AwayWin_v13_env"]:
        table[column] = table[column].map(format_percent)
    return table.rename(
        columns={
            "match_id": "场次",
            "group": "小组",
            "date": "日期",
            "home_team": "主队",
            "away_team": "客队",
            "predicted_result_v13_env": "v1.3判断",
            "P_HomeWin_v13_env": "主胜",
            "P_Draw_v13_env": "平局",
            "P_AwayWin_v13_env": "客胜",
            "most_likely_score": "最可能比分",
            "venue": "场馆",
            "hist5_weather_stress_class": "天气压力",
            "confidence_level_v13_env": "置信度",
        }
    )


def match_option(row: pd.Series) -> str:
    return f"{int(row['match_id']):02d} | {row['group']}组 | {row['home_team']} vs {row['away_team']} | {row['date']}"


def probability_bar_data(row: pd.Series) -> pd.DataFrame:
    return pd.DataFrame(
        {
            "结果": ["主队胜", "平局", "客队胜"],
            "v1.2": [row["P_HomeWin_v12"], row["P_Draw_v12"], row["P_AwayWin_v12"]],
            "v1.3环境增强": [row["P_HomeWin_v13_env"], row["P_Draw_v13_env"], row["P_AwayWin_v13_env"]],
        }
    ).set_index("结果")
