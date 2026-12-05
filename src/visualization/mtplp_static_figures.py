"""300 DPI static Matplotlib figures for MTPLP frequency fit, tariff ranking, and market adverse selection."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from src.core.mtplp_config import PlotThemeConfig
from src.core.mtplp_contracts import MtplpVisualizationPayload
from src.modeling.claim_frequency_models import GBM_NAME, GLM_NAME

FIGURE_FILES: tuple[str, ...] = (
    "mtplp_frequency_effects.png",
    "mtplp_lorenz_double_lift.png",
    "mtplp_market_adverse_selection.png",
)


def _style_axis(ax: plt.Axes, theme: PlotThemeConfig) -> None:
    """Apply clean actuarial-report styling."""
    ax.set_facecolor(theme.surface_bg)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(True, linestyle="--", linewidth=0.6, alpha=0.45, color="#CBD5E1")


def _save(fig: plt.Figure, theme: PlotThemeConfig, out_path: Path) -> None:
    """Tight-layout, save at report DPI, and release memory."""
    fig.tight_layout()
    fig.savefig(out_path, dpi=theme.dpi, bbox_inches="tight")
    plt.close(fig)


def _plot_frequency_effects(payload: MtplpVisualizationPayload, theme: PlotThemeConfig, out_path: Path) -> None:
    """Deviance explained under both split designs, and partial dependence of driver age and bonus-malus."""
    rows = payload.predictions.frequency_rows
    fig, axes = plt.subplots(1, 3, figsize=(17.0, 5.0), facecolor=theme.page_bg)
    labels = [f"{r.model_name}\n{r.split_name}" for r in rows]
    colors = [theme.slate if r.model_name == GLM_NAME else theme.teal for r in rows]
    bars = axes[0].bar(np.arange(len(rows)), [r.deviance_explained_pct for r in rows], color=colors, width=0.6)
    for bar, row in zip(bars, rows):
        note = f"{row.deviance_explained_pct:.2f}%" + (f"\n{row.best_iteration} trees" if row.best_iteration else "")
        axes[0].text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.08, note, ha="center", fontsize=8)
    axes[0].set_xticks(np.arange(len(rows)))
    axes[0].set_xticklabels(labels, fontsize=7.5)
    axes[0].set_ylabel("Poisson deviance explained on test (%)")
    axes[0].set_title("Claim Frequency: Grouped vs Random Split", fontweight="bold", color=theme.navy)
    curves = payload.predictions.effect_curves
    for ax, factor in zip(axes[1:], ("DrivAge", "BonusMalus")):
        subset = curves[curves["factor"] == factor]
        ax.step(subset["value"], subset[GLM_NAME], where="mid", color=theme.slate, linewidth=2.0, label=GLM_NAME)
        ax.plot(subset["value"], subset[GBM_NAME], color=theme.teal, linewidth=2.0, label=GBM_NAME)
        ax.set_xlabel(factor)
        ax.set_ylabel("Average predicted claims per policy-year")
        ax.set_title(f"Partial Dependence: {factor}", fontweight="bold", color=theme.navy)
        ax.legend(frameon=False, fontsize=8)
    for ax in axes:
        _style_axis(ax, theme)
    _save(fig, theme, out_path)


def _plot_lorenz_and_double_lift(payload: MtplpVisualizationPayload, theme: PlotThemeConfig, out_path: Path) -> None:
    """Ordered Lorenz curves with Gini, and the LightGBM-vs-GLM double-lift chart."""
    evaluation = payload.evaluation
    colors = (theme.slate, theme.teal, theme.amber)
    gini = {r.model_name: r.gini for r in evaluation.premium_rows}
    fig, axes = plt.subplots(1, 2, figsize=(14.0, 5.2), facecolor=theme.page_bg)
    for (name, curve), color in zip(evaluation.lorenz_df.groupby("model_name", sort=False), colors):
        axes[0].plot(curve["exposure_share"], curve["loss_share"], color=color, linewidth=2.0, label=f"{name} (Gini {gini[name]:.3f})")
    axes[0].plot([0, 1], [0, 1], color="#CBD5E1", linestyle=":", label="No ranking")
    axes[0].set_xlabel("Cumulative share of exposure (safest first)")
    axes[0].set_ylabel("Cumulative share of losses")
    axes[0].set_title("Ordered Lorenz Curves (test policies)", fontweight="bold", color=theme.navy)
    axes[0].legend(frameon=False, fontsize=8)
    lift = evaluation.double_lift_df
    x_pos = lift["bin"] + 1
    axes[1].plot(x_pos, lift["observed_losses_per_year"], color=theme.crimson, marker="o", linewidth=2.2, label="Observed losses")
    axes[1].plot(x_pos, lift["glm_premium_per_year"], color=theme.slate, marker="s", linewidth=1.8, label="GLM premium")
    axes[1].plot(x_pos, lift["gbm_premium_per_year"], color=theme.teal, marker="^", linewidth=1.8, label="LightGBM premium")
    axes[1].set_xlabel("Decile of LightGBM / GLM premium ratio")
    axes[1].set_ylabel("EUR per policy-year")
    axes[1].set_title("Double-Lift Chart: Which Tariff Tracks the Losses?", fontweight="bold", color=theme.navy)
    axes[1].legend(frameon=False, fontsize=8)
    for ax in axes:
        _style_axis(ax, theme)
    _save(fig, theme, out_path)


def _plot_market(payload: MtplpVisualizationPayload, theme: PlotThemeConfig, out_path: Path) -> None:
    """Loss ratio and market share of each insurer in the three head-to-head markets."""
    rows = payload.evaluation.market_rows
    portfolio_lr = 100 / payload.evaluation.premium_rows[0].predicted_to_observed_losses
    fig, ax = plt.subplots(figsize=(12.0, 5.2), facecolor=theme.page_bg)
    palette = {"GLM": theme.slate, "LightGBM (P": theme.teal, "LightGBM T": theme.amber}
    positions = np.array([0, 1, 3, 4, 6, 7], dtype=float)
    for pos, row in zip(positions, rows):
        color = next(c for prefix, c in palette.items() if row.insurer_tariff.startswith(prefix))
        ax.bar(pos, row.loss_ratio_pct, color=color, width=0.8)
        ax.text(pos, row.loss_ratio_pct + 1.5, f"LR {row.loss_ratio_pct:.1f}%\nshare {row.market_share_pct:.1f}%", ha="center", fontsize=8)
    ax.axhline(portfolio_lr, color=theme.crimson, linestyle="--", linewidth=1.2, label=f"Whole test portfolio {portfolio_lr:.1f}%")
    ax.set_xticks(positions)
    ax.set_xticklabels([r.insurer_tariff.replace(" (", "\n(") for r in rows], fontsize=7.5)
    ax.set_ylim(0, 1.15 * max(r.loss_ratio_pct for r in rows))
    ax.set_ylabel("Loss ratio of business won (%)")
    ax.set_title("Two-Insurer Market: Each Policyholder Buys the Cheaper Balanced Tariff", fontweight="bold", color=theme.navy)
    ax.legend(frameon=False, fontsize=8, loc="upper right")
    _style_axis(ax, theme)
    _save(fig, theme, out_path)


def render_mtplp_figures(payload: MtplpVisualizationPayload, theme: PlotThemeConfig, images_dir: Path) -> tuple[Path, ...]:
    """Render all MTPLP static figures at 300 DPI and return their paths."""
    images_dir.mkdir(parents=True, exist_ok=True)
    renderers = (_plot_frequency_effects, _plot_lorenz_and_double_lift, _plot_market)
    paths = tuple(images_dir / name for name in FIGURE_FILES)
    for renderer, path in zip(renderers, paths):
        renderer(payload, theme, path)
    return paths
