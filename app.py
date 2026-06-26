from __future__ import annotations

from pathlib import Path

import pandas as pd
import pydeck as pdk
import streamlit as st

from data_model import (
    VERSION_CONFIGS,
    build_daily_pipeline_snapshot,
    all_teams,
    display_matches,
    filter_matches,
    format_daily_pipeline_table,
    format_percent,
    format_update_history,
    format_odds_watchlist,
    load_data_bundle,
    match_option,
    model_columns,
    model_label,
    probability_bar_data,
    result_label,
    risk_tier,
    stadium_distribution,
)


BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
ASSET_DIR = BASE_DIR / "assets"


st.set_page_config(
    page_title="World Cup Predictor",
    page_icon="⚽",
    layout="wide",
    initial_sidebar_state="expanded",
)


@st.cache_data(show_spinner=False)
def get_data(version_key: str, cache_version: str = "score-distribution-v3") -> object:
    _ = cache_version
    return load_data_bundle(DATA_DIR, version_key=version_key)


def inject_style() -> None:
    st.markdown(
        """
        <style>
        .main .block-container {
            padding-top: 1.6rem;
            padding-bottom: 2rem;
            max-width: 1320px;
        }
        h1, h2, h3 {
            letter-spacing: 0;
        }
        .hero {
            border-left: 5px solid #0f766e;
            padding: 0.25rem 0 0.25rem 1rem;
            margin-bottom: 1rem;
        }
        .hero h1 {
            font-size: 2rem;
            margin-bottom: 0.25rem;
        }
        .hero p {
            color: #475569;
            font-size: 1rem;
            margin: 0;
        }
        .metric-row {
            display: grid;
            grid-template-columns: repeat(4, minmax(0, 1fr));
            gap: 0.75rem;
            margin: 0.7rem 0 1rem 0;
        }
        .metric-tile {
            border: 1px solid #dbe4ea;
            border-radius: 8px;
            padding: 0.85rem 0.95rem;
            background: #f8fafc;
        }
        .metric-label {
            color: #64748b;
            font-size: 0.82rem;
            margin-bottom: 0.25rem;
        }
        .metric-value {
            color: #0f172a;
            font-size: 1.35rem;
            font-weight: 700;
        }
        .note {
            color: #64748b;
            font-size: 0.9rem;
        }
        @media (max-width: 900px) {
            .metric-row {
                grid-template-columns: repeat(2, minmax(0, 1fr));
            }
        }
        @media (max-width: 560px) {
            .metric-row {
                grid-template-columns: 1fr;
            }
            .hero h1 {
                font-size: 1.55rem;
            }
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


def metric_tiles(items: list[tuple[str, str]]) -> None:
    tiles = "".join(
        f"<div class='metric-tile'><div class='metric-label'>{label}</div><div class='metric-value'>{value}</div></div>"
        for label, value in items
    )
    st.markdown(f"<div class='metric-row'>{tiles}</div>", unsafe_allow_html=True)


def build_score_pie_data(score_distributions: pd.DataFrame, match_id: int, top_n: int = 8) -> pd.DataFrame:
    match_scores = score_distributions[score_distributions["match_id"].astype(int) == int(match_id)].copy()
    if match_scores.empty:
        return pd.DataFrame(columns=["score", "probability", "probability_pct"])
    match_scores["probability"] = pd.to_numeric(match_scores["probability"], errors="coerce").fillna(0.0)
    match_scores = match_scores.sort_values("probability", ascending=False).reset_index(drop=True)
    pie_data = match_scores.head(top_n)[["score", "probability"]].copy()
    remainder = float(match_scores.iloc[top_n:]["probability"].sum())
    if remainder > 0:
        pie_data = pd.concat(
            [pie_data, pd.DataFrame([{"score": "Other scores", "probability": remainder}])],
            ignore_index=True,
        )
    pie_data["probability_pct"] = pie_data["probability"].map(format_percent)
    return pie_data


def score_distribution_source(data) -> pd.DataFrame:
    if hasattr(data, "score_distributions"):
        return data.score_distributions
    path = DATA_DIR / "group_stage_score_distribution_long.csv"
    if not path.exists():
        return pd.DataFrame(columns=["match_id", "score", "probability"])
    return pd.read_csv(path)


def show_score_distribution(data, match_id: int) -> None:
    pie_data = build_score_pie_data(score_distribution_source(data), match_id=match_id, top_n=8)
    if pie_data.empty:
        st.info("暂无该场比赛的比分概率分布数据。")
        return

    st.subheader("比分概率分布")
    chart_col, table_col = st.columns([1.15, 1])
    with chart_col:
        st.vega_lite_chart(
            pie_data,
            {
                "mark": {"type": "arc", "innerRadius": 58, "tooltip": True},
                "encoding": {
                    "theta": {"field": "probability", "type": "quantitative", "stack": True},
                    "color": {
                        "field": "score",
                        "type": "nominal",
                        "legend": {"title": "比分", "orient": "right"},
                    },
                    "tooltip": [
                        {"field": "score", "type": "nominal", "title": "比分"},
                        {"field": "probability_pct", "type": "nominal", "title": "概率"},
                    ],
                },
                "view": {"stroke": None},
                "height": 330,
            },
            use_container_width=True,
        )
    with table_col:
        score_table = pie_data.copy()
        score_table["probability"] = score_table["probability"].map(lambda value: f"{float(value) * 100:.2f}%")
        st.dataframe(
            score_table.rename(
                columns={
                    "score": "比分",
                    "probability": "概率",
                    "probability_pct": "概率标签",
                }
            )[["比分", "概率"]],
            hide_index=True,
            use_container_width=True,
            height=330,
        )


def page_header(data) -> None:
    st.markdown(
        f"""
        <div class="hero">
            <h1>World Cup Predictor {data.version_label}</h1>
            <p>{data.version_description}</p>
        </div>
        """,
        unsafe_allow_html=True,
    )


def show_overview(data) -> None:
    matches = data.matches
    columns = model_columns(matches)
    stadiums = stadium_distribution(matches)
    top_champion = data.champions.iloc[0]
    high_risk_count = int((data.upset_risks["upset_risk_score"] >= 0.42).sum())
    biggest_change = data.probability_changes.iloc[0]
    draw_leader = matches.sort_values(columns["draw"], ascending=False).iloc[0]
    metric_tiles(
        [
            ("小组赛比赛", f"{len(matches)} 场"),
            ("承办场馆", f"{len(stadiums)} 座"),
            ("最高夺冠概率", f"{top_champion['team']} {format_percent(top_champion['P_Champion'])}"),
            ("高爆冷风险", f"{high_risk_count} 场"),
        ]
    )

    left, right = st.columns([1.05, 1])
    with left:
        st.subheader("冠军概率前十")
        chart_data = data.champions.head(10).set_index("team")["P_Champion"]
        st.bar_chart(chart_data, height=330)
    with right:
        st.subheader("美加墨 16 座承办场馆")
        view_state = pdk.ViewState(latitude=39.8, longitude=-98.5, zoom=2.25, pitch=25, bearing=0)
        scatter_layer = pdk.Layer(
            "ScatterplotLayer",
            data=stadiums,
            get_position="[longitude, latitude]",
            get_radius="marker_radius",
            get_fill_color="color",
            get_line_color=[255, 255, 255, 230],
            line_width_min_pixels=1.5,
            stroked=True,
            filled=True,
            pickable=True,
            opacity=0.88,
        )
        text_layer = pdk.Layer(
            "TextLayer",
            data=stadiums,
            get_position="[longitude, latitude]",
            get_text="map_label",
            get_size=13,
            get_color=[15, 23, 42, 235],
            get_angle=0,
            get_text_anchor='"middle"',
            get_alignment_baseline='"bottom"',
            get_pixel_offset=[0, -14],
            pickable=False,
        )
        tooltip = {
            "html": (
                "<b>{stadium}</b><br/>"
                "{city}, {country}<br/>"
                "承办小组赛：{match_count} 场<br/>"
                "海拔：{altitude_m} m"
            ),
            "style": {
                "backgroundColor": "#0f172a",
                "color": "white",
                "fontSize": "12px",
                "borderRadius": "6px",
                "padding": "8px",
            },
        }
        deck = pdk.Deck(
            layers=[scatter_layer, text_layer],
            initial_view_state=view_state,
            map_style="light",
            tooltip=tooltip,
        )
        st.pydeck_chart(deck, use_container_width=True, height=350)
        st.caption("蓝色：美国；红色：加拿大；绿色：墨西哥。点越大表示承办小组赛场次越多。")

    st.subheader(f"{model_label(matches)} 重点信号")
    signals = pd.DataFrame(
        [
            {
                "类型": "最大概率变化",
                "比赛": f"{biggest_change['home_team']} vs {biggest_change['away_team']}",
                "数值": format_percent(biggest_change["max_abs_probability_change"]),
                "说明": biggest_change["environment_adjustment_reason"],
            },
            {
                "类型": "最高平局概率",
                "比赛": f"{draw_leader['home_team']} vs {draw_leader['away_team']}",
                "数值": format_percent(draw_leader[columns["draw"]]),
                "说明": draw_leader["environment_adjustment_reason"],
            },
            {
                "类型": "最高爆冷风险",
                "比赛": f"{data.upset_risks.iloc[0]['home_team']} vs {data.upset_risks.iloc[0]['away_team']}",
                "数值": f"{data.upset_risks.iloc[0]['upset_risk_score']:.3f}",
                "说明": data.upset_risks.iloc[0]["reason"],
            },
        ]
    )
    st.dataframe(signals, hide_index=True, use_container_width=True)


def show_matches(data) -> None:
    matches = data.matches
    columns = model_columns(matches)
    groups = ["全部"] + sorted(matches["group"].dropna().astype(str).unique().tolist())
    teams = ["全部"] + all_teams(matches)
    confidence_levels = ["全部"] + sorted(matches[columns["confidence"]].dropna().astype(str).unique().tolist())

    col_group, col_team, col_conf = st.columns(3)
    with col_group:
        group = st.selectbox("小组", groups)
    with col_team:
        team = st.selectbox("球队", teams)
    with col_conf:
        confidence = st.selectbox("置信度", confidence_levels)

    filtered = filter_matches(matches, group=group, team=team, confidence=confidence)
    st.dataframe(display_matches(filtered), hide_index=True, use_container_width=True, height=360)

    if filtered.empty:
        st.warning("当前筛选条件下没有比赛。")
        return

    option_lookup = {match_option(row): idx for idx, row in filtered.iterrows()}
    selected = st.selectbox("比赛详情", list(option_lookup.keys()))
    row = filtered.loc[option_lookup[selected]]
    st.subheader(f"{row['home_team']} vs {row['away_team']}")
    metric_tiles(
        [
            (f"{model_label(row)} 判断", result_label(row[columns["prediction"]])),
            ("主胜", format_percent(row[columns["home"]])),
            ("平局", format_percent(row[columns["draw"]])),
            ("客胜", format_percent(row[columns["away"]])),
        ]
    )

    chart_col, info_col = st.columns([1, 1])
    with chart_col:
        st.caption(f"v1.2、v1.3 与 {model_label(row)} 概率对比")
        st.bar_chart(probability_bar_data(row), height=320)
    with info_col:
        details = pd.DataFrame(
            [
                ("最可能比分", row["most_likely_score"]),
                ("预期总进球", f"{row['expected_total_goals']:.2f}"),
                ("小于 2.5 球", format_percent(row["P_Under_2_5"])),
                ("场馆", row["venue"]),
                ("天气压力", row["hist5_weather_stress_class"]),
                ("体感热指数", f"{row['hist5_estimated_heat_index_c']:.1f}°C"),
                ("海拔", f"{row['altitude_m']:.0f} m"),
                ("环境修正", row["environment_adjustment_reason"]),
            ],
            columns=["指标", "值"],
        )
        st.dataframe(details, hide_index=True, use_container_width=True, height=320)

    show_score_distribution(data, int(row["match_id"]))


def show_risks(data) -> None:
    st.subheader("环境爆冷风险榜")
    risk_table = data.upset_risks.copy()
    risk_table["风险等级"] = risk_table["upset_risk_score"].map(risk_tier)
    risk_table["平局概率"] = risk_table["P_Draw_v13_env"].map(format_percent)
    risk_table["弱势方环境胜率"] = risk_table["underdog_env_win_prob"].map(format_percent)
    st.dataframe(
        risk_table[
            [
                "match_id",
                "group",
                "home_team",
                "away_team",
                "venue",
                "风险等级",
                "upset_risk_score",
                "弱势方环境胜率",
                "平局概率",
                "hist5_weather_stress_class",
                "reason",
            ]
        ].rename(
            columns={
                "match_id": "场次",
                "group": "小组",
                "home_team": "主队",
                "away_team": "客队",
                "venue": "场馆",
                "upset_risk_score": "风险分",
                "hist5_weather_stress_class": "天气压力",
                "reason": "原因",
            }
        ),
        hide_index=True,
        use_container_width=True,
        height=470,
    )

    image_path = ASSET_DIR / "11_环境爆冷风险前20.png"
    if image_path.exists():
        st.image(str(image_path), use_container_width=True)


def show_tournament(data) -> None:
    tab_champion, tab_stage, tab_delta = st.tabs(["冠军概率", "阶段晋级", "版本变化"])
    with tab_champion:
        st.bar_chart(data.champions.head(20).set_index("team")["P_Champion"], height=420)
        champion_table = data.champions.copy()
        champion_table["P_Champion"] = champion_table["P_Champion"].map(format_percent)
        st.dataframe(
            champion_table.rename(columns={"team": "球队", "group": "小组", "P_Champion": "夺冠概率"}),
            hide_index=True,
            use_container_width=True,
        )
    with tab_stage:
        stage = data.stage_probabilities.copy()
        for column in ["P_R32", "P_R16", "P_QF", "P_SF", "P_Final", "P_Champion", "P_ThirdPlace"]:
            stage[column] = stage[column].map(format_percent)
        st.dataframe(
            stage.rename(
                columns={
                    "team": "球队",
                    "group": "小组",
                    "P_R32": "32强",
                    "P_R16": "16强",
                    "P_QF": "八强",
                    "P_SF": "四强",
                    "P_Final": "决赛",
                    "P_Champion": "冠军",
                    "P_ThirdPlace": "季军",
                }
            ),
            hide_index=True,
            use_container_width=True,
            height=500,
        )
    with tab_delta:
        delta = data.champion_changes.copy()
        current_column = "P_Champion_v14_live" if data.version_key == "v1_4_round1_live" else "P_Champion_v13_env"
        benchmark_column = data.config.benchmark_champion_column
        for column in [current_column, benchmark_column, "delta_P_Champion"]:
            delta[column] = delta[column].map(format_percent)
        st.dataframe(
            delta[
                ["team", "group", current_column, benchmark_column, "delta_P_Champion"]
            ].rename(
                columns={
                    "team": "球队",
                    "group": "小组",
                    current_column: f"{model_label(data.matches)}夺冠",
                    benchmark_column: data.config.benchmark_champion_label,
                    "delta_P_Champion": "变化",
                }
            ),
            hide_index=True,
            use_container_width=True,
            height=500,
        )


def show_daily_pipeline(data) -> None:
    snapshot = build_daily_pipeline_snapshot(data, DATA_DIR)
    st.subheader("每日自动流水线")
    metric_tiles(
        [
            ("数据版本", snapshot.version_label),
            ("数据日期", snapshot.data_date),
            ("已入库赛果", f"{snapshot.completed_matches} 场"),
            ("待预测比赛", f"{snapshot.remaining_matches} 场"),
        ]
    )

    latest = snapshot.latest_status
    status_text = str(latest.get("status", "unknown"))
    finished_at = str(latest.get("finished_at", ""))
    pushed = "是" if str(latest.get("pushed_to_online", False)).lower() == "true" else "否"
    metric_tiles(
        [
            ("最近更新状态", status_text),
            ("最近完成时间", finished_at or "-"),
            ("线上同步", pushed),
            ("记录条数", f"{len(snapshot.update_history)} 条"),
        ]
    )

    st.markdown("#### 赛果入库 → 模型更新 → 赔率对照 → 投注风险提示")
    st.dataframe(format_daily_pipeline_table(snapshot.steps), hide_index=True, use_container_width=True, height=260)

    odds_tab, risk_tab, history_tab = st.tabs(["赔率对照", "投注风险提示", "更新记录"])
    with odds_tab:
        st.caption("市场赔率可通过 web_app/data/odds_snapshot.csv 接入；未接入时先展示模型公平赔率，作为每日录入模板。")
        odds_table = format_odds_watchlist(snapshot.odds_watchlist)
        if odds_table.empty:
            st.info("当前没有未赛场次需要对照。")
        else:
            st.dataframe(odds_table, hide_index=True, use_container_width=True, height=430)
    with risk_tab:
        alerts = format_odds_watchlist(snapshot.risk_alerts)
        if alerts.empty:
            st.info("当前没有风险提示。")
        else:
            st.dataframe(alerts, hide_index=True, use_container_width=True, height=430)
            st.caption("风险提示用于识别模型不确定、平局偏高、赔率缺失或模型/市场分歧较大的比赛，不构成投注建议。")
    with history_tab:
        history = format_update_history(snapshot.update_history)
        if history.empty:
            st.info("还没有发布到网站的数据更新记录。")
        else:
            st.dataframe(history, hide_index=True, use_container_width=True, height=360)
            st.caption(str(latest.get("message", "")))


def show_data_notes(data) -> None:
    st.subheader("发布包内容")
    files = pd.DataFrame(
        [
            ("小组赛预测", data.config.matches_file, len(data.matches)),
            ("冠军概率", data.config.champions_file, len(data.champions)),
            ("阶段晋级概率", data.config.stages_file, len(data.stage_probabilities)),
            ("环境爆冷风险", "top20_environment_upset_risk_matches.csv", len(data.upset_risks)),
            ("概率变化最大比赛", data.config.probability_changes_file, len(data.probability_changes)),
            ("冠军概率版本变化", data.config.champion_changes_file, len(data.champion_changes)),
            ("小组赛比分概率分布", "group_stage_score_distribution_long.csv", len(data.score_distributions)),
        ],
        columns=["内容", "文件", "行数"],
    )
    st.dataframe(files, hide_index=True, use_container_width=True)
    st.markdown(
        f"""
        <p class="note">
        当前版本：{data.version_label}。比分概率分布仍沿用 v1.3 赛前分布；v1.4 中已完赛场次的胜平负概率按实际赛果锁定。
        本发布包不包含完整训练数据库，也不覆盖冻结的 v1.0 基础模型文件。
        </p>
        """,
        unsafe_allow_html=True,
    )


def main() -> None:
    inject_style()
    version_options = {config.label: key for key, config in VERSION_CONFIGS.items()}
    selected_label = st.sidebar.selectbox("数据版本", list(version_options.keys()), index=1)
    data = get_data(version_options[selected_label])
    page_header(data)

    view = st.sidebar.radio(
        "视图",
        ["每日流水线", "总览", "小组赛", "爆冷风险", "冠军与晋级", "数据说明"],
        label_visibility="collapsed",
    )
    st.sidebar.markdown(f"**版本**  \n{data.version_label}")
    st.sidebar.markdown(f"**数据日期**  \n{data.data_date}")

    if view == "每日流水线":
        show_daily_pipeline(data)
    elif view == "总览":
        show_overview(data)
    elif view == "小组赛":
        show_matches(data)
    elif view == "爆冷风险":
        show_risks(data)
    elif view == "冠军与晋级":
        show_tournament(data)
    else:
        show_data_notes(data)


if __name__ == "__main__":
    main()
