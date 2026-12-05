"""Ordered Lorenz / Gini, decile loss ratios, double-lift chart, and the two-insurer adverse-selection market."""

from __future__ import annotations

import numpy as np
import pandas as pd

from src.core.mtplp_config import MtplpModelConfig
from src.core.mtplp_contracts import MarketRow, MtplpEvaluationReport, PremiumRow, TariffDataset, TariffPredictions
from src.modeling.pure_premium_models import GBM_TARIFF, GLM_TARIFF, TWEEDIE_TARIFF

MARKET_PAIRS: tuple[tuple[str, str], ...] = ((GLM_TARIFF, GBM_TARIFF), (GLM_TARIFF, TWEEDIE_TARIFF), (GBM_TARIFF, TWEEDIE_TARIFF))


def compute_ordered_lorenz(rate: np.ndarray, outcome: tuple[np.ndarray, np.ndarray]) -> tuple[np.ndarray, np.ndarray, float]:
    """Ordered Lorenz curve and Gini of a tariff (Frees, Meyers and Cummings, 2011).

    Args:
        rate: predicted premium per policy-year, used only to order policies from safest to riskiest.
        outcome: (exposure, observed losses) per policy.

    Returns:
        Cumulative exposure share, cumulative loss share, and Gini = 1 - 2 x area under the curve.
        A tariff that ranks risks perfectly has a high Gini; a random ranking has Gini 0.
    """
    exposure, losses = outcome
    order = np.argsort(rate, kind="stable")
    cum_exposure = np.concatenate([[0.0], np.cumsum(exposure[order]) / exposure.sum()])
    cum_losses = np.concatenate([[0.0], np.cumsum(losses[order]) / losses.sum()])
    area = float(np.sum(0.5 * (cum_losses[1:] + cum_losses[:-1]) * np.diff(cum_exposure)))
    return cum_exposure, cum_losses, 1.0 - 2.0 * area


def assign_exposure_bins(sort_key: np.ndarray, exposure: np.ndarray, n_bins: int) -> np.ndarray:
    """Bin index 0..n_bins-1 per policy so every bin carries about the same exposure."""
    order = np.argsort(sort_key, kind="stable")
    cum_share = np.cumsum(exposure[order]) / exposure.sum()
    bins = np.empty(len(sort_key), dtype=int)
    bins[order] = np.minimum((cum_share * n_bins).astype(int), n_bins - 1)
    return bins


def _premium_row(name: str, rate: np.ndarray, outcome: tuple[np.ndarray, np.ndarray]) -> PremiumRow:
    """Gini, overall balance, and loss ratio of the cheapest and most expensive exposure deciles."""
    exposure, losses = outcome
    _, _, gini = compute_ordered_lorenz(rate, outcome)
    premium = rate * exposure
    bins = assign_exposure_bins(rate, exposure, 10)
    by_bin = pd.DataFrame({"bin": bins, "premium": premium, "losses": losses}).groupby("bin").sum()
    ratios = by_bin["losses"] / by_bin["premium"]
    return PremiumRow(
        model_name=name,
        gini=round(gini, 4),
        predicted_to_observed_losses=round(float(premium.sum() / losses.sum()), 4),
        top_decile_loss_ratio_pct=round(100 * float(ratios.iloc[-1]), 2),
        bottom_decile_loss_ratio_pct=round(100 * float(ratios.iloc[0]), 2),
    )


def build_double_lift_table(rates: dict[str, np.ndarray], outcome: tuple[np.ndarray, np.ndarray]) -> pd.DataFrame:
    """Double-lift chart: policies sorted by LightGBM / GLM premium ratio, observed vs both predictions per bin."""
    exposure, losses = outcome
    ratio = rates[GBM_TARIFF] / rates[GLM_TARIFF]
    table = pd.DataFrame(
        {
            "bin": assign_exposure_bins(ratio, exposure, 10),
            "exposure": exposure,
            "glm_premium": rates[GLM_TARIFF] * exposure,
            "gbm_premium": rates[GBM_TARIFF] * exposure,
            "observed_losses": losses,
        }
    ).groupby("bin").sum()
    for column in ("glm_premium", "gbm_premium", "observed_losses"):
        table[f"{column}_per_year"] = table[column] / table["exposure"]
    table["gbm_to_glm_ratio"] = table["gbm_premium"] / table["glm_premium"]
    return table.reset_index().round(4)


def simulate_two_insurer_market(pair: tuple[str, str], rates: dict[str, np.ndarray], outcome: tuple[np.ndarray, np.ndarray]) -> tuple[MarketRow, MarketRow]:
    """Every policyholder buys the cheaper of two balanced tariffs; loss ratio of what each insurer wins.

    Both tariffs collect the same total premium on validation, so any loss-ratio gap comes
    only from which risks each insurer attracts (adverse selection).
    """
    exposure, losses = outcome
    first, second = pair
    first_premium, second_premium = rates[first] * exposure, rates[second] * exposure
    first_wins = first_premium <= second_premium
    rows = []
    for name, other, won, premium in ((first, second, first_wins, first_premium), (second, first, ~first_wins, second_premium)):
        rows.append(
            MarketRow(
                insurer_tariff=name,
                competitor_tariff=other,
                market_share_pct=round(100 * float(exposure[won].sum() / exposure.sum()), 2),
                premium_won=round(float(premium[won].sum()), 0),
                losses_won=round(float(losses[won].sum()), 0),
                loss_ratio_pct=round(100 * float(losses[won].sum() / premium[won].sum()), 2),
            )
        )
    return rows[0], rows[1]


def build_lorenz_frame(rates: dict[str, np.ndarray], outcome: tuple[np.ndarray, np.ndarray], points: int) -> pd.DataFrame:
    """Lorenz curves of every tariff, down-sampled to `points` positions for plotting."""
    frames = []
    for name, rate in rates.items():
        cum_exposure, cum_losses, _ = compute_ordered_lorenz(rate, outcome)
        keep = np.unique(np.linspace(0, len(cum_exposure) - 1, points).astype(int))
        frames.append(pd.DataFrame({"model_name": name, "exposure_share": cum_exposure[keep], "loss_share": cum_losses[keep]}))
    return pd.concat(frames, ignore_index=True)


def build_mtplp_evaluation_report(dataset: TariffDataset, predictions: TariffPredictions, model: MtplpModelConfig) -> MtplpEvaluationReport:
    """Score all tariffs on test policies against capped losses re-loaded for large claims."""
    test = dataset.frame.iloc[dataset.grouped.test_idx]
    exposure = test["Exposure"].to_numpy()
    losses = test["CappedAmount"].to_numpy() * dataset.large_claim_load
    outcome = (exposure, losses)
    rates = predictions.pure_premium
    market = tuple(row for pair in MARKET_PAIRS for row in simulate_two_insurer_market(pair, rates, outcome))
    return MtplpEvaluationReport(
        premium_rows=tuple(_premium_row(name, rate, outcome) for name, rate in rates.items()),
        market_rows=market,
        lorenz_df=build_lorenz_frame(rates, outcome, model.lorenz_points),
        double_lift_df=build_double_lift_table(rates, outcome),
        test_exposure_years=round(float(exposure.sum()), 1),
        test_capped_losses=round(float(losses.sum()), 0),
    )
