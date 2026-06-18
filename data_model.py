from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import pandas as pd


UPSET_RISKS_FILE = "top20_environment_upset_risk_matches.csv"
SCORE_DISTRIBUTIONS_FILE = "group_stage_score_distribution_long.csv"


@dataclass(frozen=True)
class VersionConfig:
    key: str
    label: str
    description: str
    data_date: str
    matches_file: str
    champions_file: str
    stages_file: str
    probability_changes_file: str
    champion_changes_file: str
    match_suffix: str
    comparison_label: str
    benchmark_champion_column: str
    benchmark_champion_label: str


VERSION_CONFIGS: dict[str, VersionConfig] = {
    "v1_3": VersionConfig(
        key="v1_3",
        label="v1.3 环境增强赛前版",
        description="赛前基线：v1.2 融合结果叠加环境、天气、旅途和休息修正。",
        data_date="2026-06-03",
        matches_file="group_stage_v1_3_environment_adjusted_predictions.csv",
        champions_file="champion_probabilities_v1_3_environment.csv",
        stages_file="team_stage_probabilities_v1_3_environment.csv",
        probability_changes_file="top20_matches_largest_probability_change.csv",
        champion_changes_file="champion_probability_change_vs_exp15.csv",
        match_suffix="v13_env",
        comparison_label="v1.3环境增强",
        benchmark_champion_column="P_Champion_exp15_base",
        benchmark_champion_label="前版夺冠",
    ),
    "v1_4_round1_live": VersionConfig(
        key="v1_4_round1_live",
        label="v1.4 首轮后更新版",
        description="首轮后更新：前 24 场按实际赛果锁定，剩余小组赛加入收缩后的表现信号和停赛修正。",
        data_date="2026-06-18",
        matches_file="group_stage_v1_4_round1_live_predictions.csv",
        champions_file="champion_probabilities_v1_4_round1_live.csv",
        stages_file="team_stage_probabilities_v1_4_round1_live.csv",
        probability_changes_file="top20_matches_largest_probability_change_vs_v13.csv",
        champion_changes_file="champion_probability_change_vs_v13.csv",
        match_suffix="v14_live",
        comparison_label="v1.4首轮后",
        benchmark_champion_column="P_Champion_v13_env",
        benchmark_champion_label="v1.3夺冠",
    ),
}
DEFAULT_VERSION_KEY = "v1_3"


@dataclass(frozen=True)
class DataBundle:
    version_key: str
    version_label: str
    version_description: str
    data_date: str
    config: VersionConfig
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


def _confidence_from_probability(value: object) -> str:
    number = pd.to_numeric(value, errors="coerce")
    if pd.isna(number):
        return "未知"
    if float(number) >= 0.62:
        return "High"
    if float(number) >= 0.48:
        return "Medium"
    return "Low"


def _prepare_matches(matches: pd.DataFrame, config: VersionConfig) -> pd.DataFrame:
    prepared = matches.copy()
    if config.match_suffix == "v14_live":
        if "confidence_level_v14_live" not in prepared.columns:
            prepared["confidence_level_v14_live"] = prepared["max_probability_v14_live"].map(_confidence_from_probability)
        if "actual_score" not in prepared.columns:
            home = pd.to_numeric(prepared.get("actual_home_score"), errors="coerce")
            away = pd.to_numeric(prepared.get("actual_away_score"), errors="coerce")
            prepared["actual_score"] = ""
            completed = home.notna() & away.notna()
            prepared.loc[completed, "actual_score"] = (
                home.loc[completed].astype(int).astype(str) + "-" + away.loc[completed].astype(int).astype(str)
            )
    return prepared


def _normalize_probability_changes(probability_changes: pd.DataFrame, config: VersionConfig) -> pd.DataFrame:
    normalized = probability_changes.copy()
    live_change_column = f"max_abs_probability_change_{config.match_suffix}_vs_v13"
    if "max_abs_probability_change" not in normalized.columns and live_change_column in normalized.columns:
        normalized["max_abs_probability_change"] = normalized[live_change_column]
    sort_column = "max_abs_probability_change" if "max_abs_probability_change" in normalized.columns else normalized.columns[-1]
    return normalized.sort_values(sort_column, ascending=False).reset_index(drop=True)


def load_data_bundle(data_dir: Path, version_key: str = DEFAULT_VERSION_KEY) -> DataBundle:
    if version_key not in VERSION_CONFIGS:
        available = ", ".join(sorted(VERSION_CONFIGS))
        raise ValueError(f"Unknown data version {version_key!r}. Available versions: {available}")

    config = VERSION_CONFIGS[version_key]
    matches = _prepare_matches(
        _read_csv(data_dir, config.matches_file).sort_values("match_id").reset_index(drop=True),
        config,
    )
    champions = _read_csv(data_dir, config.champions_file).sort_values("P_Champion", ascending=False).reset_index(drop=True)
    stages = _read_csv(data_dir, config.stages_file).sort_values("P_Champion", ascending=False).reset_index(drop=True)
    upset_risks = _read_csv(data_dir, UPSET_RISKS_FILE).sort_values("upset_risk_score", ascending=False).reset_index(drop=True)
    probability_changes = _normalize_probability_changes(_read_csv(data_dir, config.probability_changes_file), config)
    champion_changes = _read_csv(data_dir, config.champion_changes_file).sort_values(
        "delta_P_Champion",
        ascending=False,
    ).reset_index(drop=True)
    score_distributions = _read_csv(data_dir, SCORE_DISTRIBUTIONS_FILE).sort_values(
        ["match_id", "probability"],
        ascending=[True, False],
    ).reset_index(drop=True)
    return DataBundle(
        version_key=config.key,
        version_label=config.label,
        version_description=config.description,
        data_date=config.data_date,
        config=config,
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


def model_suffix(matches_or_row: pd.DataFrame | pd.Series) -> str:
    columns = set(matches_or_row.columns if isinstance(matches_or_row, pd.DataFrame) else matches_or_row.index)
    if "P_HomeWin_v14_live" in columns:
        return "v14_live"
    return "v13_env"


def model_label(matches_or_row: pd.DataFrame | pd.Series) -> str:
    suffix = model_suffix(matches_or_row)
    return "v1.4首轮后" if suffix == "v14_live" else "v1.3环境增强"


def model_columns(matches_or_row: pd.DataFrame | pd.Series) -> dict[str, str]:
    suffix = model_suffix(matches_or_row)
    return {
        "home": f"P_HomeWin_{suffix}",
        "draw": f"P_Draw_{suffix}",
        "away": f"P_AwayWin_{suffix}",
        "prediction": f"predicted_result_{suffix}",
        "max_probability": f"max_probability_{suffix}",
        "confidence": f"confidence_level_{suffix}",
    }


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
    columns = model_columns(filtered)
    if group != "全部":
        filtered = filtered[filtered["group"].astype(str) == group]
    if team != "全部":
        team_mask = (filtered["home_team"].astype(str) == team) | (filtered["away_team"].astype(str) == team)
        filtered = filtered[team_mask]
    if confidence != "全部":
        filtered = filtered[filtered[columns["confidence"]].astype(str) == confidence]
    if "match_id" in filtered.columns:
        filtered = filtered.sort_values("match_id")
    return filtered.reset_index(drop=True)


def display_matches(matches: pd.DataFrame) -> pd.DataFrame:
    columns_map = model_columns(matches)
    columns = [
        "match_id",
        "group",
        "date",
        "home_team",
        "away_team",
        columns_map["prediction"],
        columns_map["home"],
        columns_map["draw"],
        columns_map["away"],
        "most_likely_score",
        "venue",
        "hist5_weather_stress_class",
        columns_map["confidence"],
    ]
    if "match_status" in matches.columns:
        columns.insert(5, "match_status")
    if "actual_score" in matches.columns:
        columns.insert(6, "actual_score")
    table = matches[columns].copy()
    table[columns_map["prediction"]] = table[columns_map["prediction"]].map(result_label)
    for column in [columns_map["home"], columns_map["draw"], columns_map["away"]]:
        table[column] = table[column].map(format_percent)
    prediction_label = "v1.4判断" if model_suffix(matches) == "v14_live" else "v1.3判断"
    return table.rename(
        columns={
            "match_id": "场次",
            "group": "小组",
            "date": "日期",
            "home_team": "主队",
            "away_team": "客队",
            "match_status": "状态",
            "actual_score": "实际比分",
            columns_map["prediction"]: prediction_label,
            columns_map["home"]: "主胜",
            columns_map["draw"]: "平局",
            columns_map["away"]: "客胜",
            "most_likely_score": "最可能比分",
            "venue": "场馆",
            "hist5_weather_stress_class": "天气压力",
            columns_map["confidence"]: "置信度",
        }
    )


def match_option(row: pd.Series) -> str:
    return f"{int(row['match_id']):02d} | {row['group']}组 | {row['home_team']} vs {row['away_team']} | {row['date']}"


def probability_bar_data(row: pd.Series) -> pd.DataFrame:
    data = {
        "结果": ["主队胜", "平局", "客队胜"],
        "v1.2": [row["P_HomeWin_v12"], row["P_Draw_v12"], row["P_AwayWin_v12"]],
        "v1.3环境增强": [row["P_HomeWin_v13_env"], row["P_Draw_v13_env"], row["P_AwayWin_v13_env"]],
    }
    if "P_HomeWin_v14_live" in row.index:
        data["v1.4首轮后"] = [row["P_HomeWin_v14_live"], row["P_Draw_v14_live"], row["P_AwayWin_v14_live"]]
    return pd.DataFrame(data).set_index("结果")
