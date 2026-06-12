# World Cup Predictor v1.3 Web App

这是一个可分享部署的 Streamlit 交互网页，展示 World Cup Predictor v1.3 环境增强结果。

首页包含 16 座美加墨承办体育馆的交互式分布图。点位来自预测数据表中的真实经纬度，点大小按小组赛承办场次变化，颜色按主办国区分。

## 本地运行

在项目根目录执行：

```powershell
cd web_app
python -m pip install -r requirements.txt
python -m streamlit run app.py
```

浏览器打开终端显示的本地地址，通常是：

```text
http://localhost:8501
```

## 分享部署

推荐使用 Streamlit Community Cloud：

1. 新建一个公开或私有 GitHub 仓库。
2. 上传 `web_app/` 目录内的全部文件。
3. 在 Streamlit Community Cloud 创建新应用。
4. App file 填写 `app.py`。
5. 部署完成后，把生成的网址发给别人即可。

## 发布包内容

本目录只包含展示 v1.3 结果所需的数据表和图像资产：

- `data/group_stage_v1_3_environment_adjusted_predictions.csv`
- `data/champion_probabilities_v1_3_environment.csv`
- `data/team_stage_probabilities_v1_3_environment.csv`
- `data/top20_environment_upset_risk_matches.csv`
- `data/top20_matches_largest_probability_change.csv`
- `data/champion_probability_change_vs_exp15.csv`
- `data/group_stage_score_distribution_long.csv`
- `data/group_stage_score_distribution_top10.csv`
- `assets/*.png`

本发布包不包含完整训练数据库，也不包含冻结基础模型文件。

## 版本口径

- v1.0 是冻结的基础胜平负模型。
- v1.1 是比分模型模块。
- v1.2 是多模型融合系统。
- v1.3 是在 v1.2 小组赛预测结果上叠加环境、天气、旅途和休息修正的展示版本。
