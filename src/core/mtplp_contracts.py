"""Immutable domain contracts and custom exception for MTPLP."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd


class MtplpDataError(ValueError):
    """Raised when freMTPL2 tables are missing or fail schema checks."""


@dataclass(frozen=True)
class PortfolioAudit:
    """Counts removed or corrected while reconciling the frequency and severity tables."""

    raw_policies: int
    raw_claim_records: int
    orphan_claim_records: int
    policies_without_amounts: int
    claim_counts_capped: int
    exposures_capped: int
    clean_policies: int
    clean_claims: int
    risk_profiles: int
    policies_sharing_profile_pct: float


@dataclass(frozen=True)
class SplitIndices:
    """Train / validation / test row positions of one split design."""

    name: str
    train_idx: np.ndarray
    valid_idx: np.ndarray
    test_idx: np.ndarray


@dataclass(frozen=True)
class TariffDataset:
    """Clean policy-level frame with grouped and naive random splits.

    `grouped` keeps every policy of an identical rating profile on one side of each split;
    `random` ignores the profiles, as most public notebooks do.
    """

    frame: pd.DataFrame
    audit: PortfolioAudit
    grouped: SplitIndices
    random: SplitIndices
    large_claim_cap: float
    large_claim_load: float


@dataclass(frozen=True)
class FrequencyRow:
    """Out-of-sample claim-frequency fit of one model under one split design."""

    model_name: str
    split_name: str
    test_poisson_deviance: float
    deviance_explained_pct: float
    predicted_to_observed_claims: float
    best_iteration: int


@dataclass(frozen=True)
class TariffPredictions:
    """Test-set predictions on the grouped split and the frequency leakage comparison."""

    frequency: dict[str, np.ndarray]
    severity: dict[str, np.ndarray]
    pure_premium: dict[str, np.ndarray]
    frequency_rows: tuple[FrequencyRow, ...]
    severity_deviance: dict[str, float]
    calibration_factors: dict[str, float]
    effect_curves: pd.DataFrame


@dataclass(frozen=True)
class PremiumRow:
    """Ranking power and calibration of one pure-premium tariff on the test set."""

    model_name: str
    gini: float
    predicted_to_observed_losses: float
    top_decile_loss_ratio_pct: float
    bottom_decile_loss_ratio_pct: float


@dataclass(frozen=True)
class MarketRow:
    """Outcome for one insurer when policyholders buy the cheaper of two tariffs."""

    insurer_tariff: str
    competitor_tariff: str
    market_share_pct: float
    premium_won: float
    losses_won: float
    loss_ratio_pct: float


@dataclass(frozen=True)
class MtplpEvaluationReport:
    """Tariff ranking metrics, double-lift table, and two-insurer market simulation."""

    premium_rows: tuple[PremiumRow, ...]
    market_rows: tuple[MarketRow, ...]
    lorenz_df: pd.DataFrame
    double_lift_df: pd.DataFrame
    test_exposure_years: float
    test_capped_losses: float


@dataclass(frozen=True)
class MtplpVisualizationPayload:
    """Read-only bundle consumed by static PNG figures and the Plotly dashboard."""

    dataset: TariffDataset
    predictions: TariffPredictions
    evaluation: MtplpEvaluationReport
