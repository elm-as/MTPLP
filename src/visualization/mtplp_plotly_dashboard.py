"""Standalone HTML5 Plotly pricing dashboard for MTPLP."""

from __future__ import annotations

from pathlib import Path

import plotly.graph_objects as go
from plotly.subplots import make_subplots

from src.core.mtplp_config import PlotThemeConfig
from src.core.mtplp_contracts import MtplpVisualizationPayload


def generate_mtplp_dashboard(payload: MtplpVisualizationPayload, theme: PlotThemeConfig, output_path: Path) -> Path:
    """Build a self-contained dashboard: Lorenz curves, double-lift chart, and market loss ratios."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    evaluation = payload.evaluation
    fig = make_subplots(
        rows=1,
        cols=3,
        subplot_titles=("Ordered Lorenz curves", "Double lift: LightGBM / GLM ratio deciles", "Loss ratio of business won"),
    )
    colors = (theme.slate, theme.teal, theme.amber)
    for (name, curve), color in zip(evaluation.lorenz_df.groupby("model_name", sort=False), colors):
        fig.add_trace(go.Scatter(x=curve["exposure_share"], y=curve["loss_share"], name=name, line={"color": color}), row=1, col=1)
    lift = evaluation.double_lift_df
    for column, label, color in (
        ("observed_losses_per_year", "Observed", theme.crimson),
        ("glm_premium_per_year", "GLM premium", theme.slate),
        ("gbm_premium_per_year", "LightGBM premium", theme.teal),
    ):
        fig.add_trace(go.Scatter(x=lift["bin"] + 1, y=lift[column], name=label, mode="lines+markers", line={"color": color}), row=1, col=2)
    market = evaluation.market_rows
    fig.add_trace(
        go.Bar(
            x=[f"{r.insurer_tariff} vs {r.competitor_tariff}" for r in market],
            y=[r.loss_ratio_pct for r in market],
            text=[f"share {r.market_share_pct:.1f}%" for r in market],
            marker_color=theme.navy,
            name="Loss ratio %",
        ),
        row=1,
        col=3,
    )
    fig.update_layout(
        title="MTPLP: French Motor TPL Pricing, GLM vs LightGBM Tariffs & Adverse Selection",
        paper_bgcolor=theme.page_bg,
        plot_bgcolor=theme.surface_bg,
        height=600,
        font={"family": "Inter, Segoe UI, sans-serif", "color": theme.navy},
    )
    fig.write_html(output_path, include_plotlyjs="cdn")
    return output_path
