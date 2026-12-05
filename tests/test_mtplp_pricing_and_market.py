"""Tests for MTPLP claim reconciliation, risk-profile grouping, GLM design, Lorenz / Gini, and market simulation."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.core.mtplp_config import MtplpModelConfig
from src.evaluation.tariff_evaluation import assign_exposure_bins, compute_ordered_lorenz, simulate_two_insurer_market
from src.features.portfolio_reconciliation import (
    build_grouped_and_random_splits,
    build_risk_profile_id,
    cap_counts_and_exposure,
    compute_capped_losses,
    reconcile_policies_and_claims,
)
from src.features.rating_factor_design import encode_glm_design, fit_glm_design_spec

MODEL = MtplpModelConfig()


def _policies() -> pd.DataFrame:
    """Four policies; policies 1 and 2 share a rating profile, policy 3 claims twice, policy 4 has no payment."""
    return pd.DataFrame(
        {
            "IDpol": [1, 2, 3, 4],
            "ClaimNb": [0, 1, 2, 1],
            "Exposure": [0.5, 1.2, 1.0, 0.3],
            "Area": ["A", "A", "C", "F"],
            "VehPower": [5, 5, 12, 7],
            "VehAge": [0, 0, 15, 4],
            "DrivAge": [30, 30, 19, 75],
            "BonusMalus": [50, 50, 190, 80],
            "VehBrand": ["B1", "B1", "B12", "B2"],
            "VehGas": ["Diesel", "Diesel", "Regular", "Regular"],
            "Density": [100, 100, 5000, 27000],
            "Region": ["R11", "R11", "R24", "R93"],
        }
    )


def _claims() -> pd.DataFrame:
    """Payments for policies 2 and 3, plus one orphan payment for an unknown policy."""
    return pd.DataFrame({"IDpol": [2, 3, 3, 99], "ClaimAmount": [1200.0, 500.0, 80_000.0, 10.0]})


def test_reconciliation_drops_orphans_and_unpaid_claims() -> None:
    """Orphan payments are ignored and a policy whose claim has no payment is removed."""
    frame, counts = reconcile_policies_and_claims(_policies(), _claims())
    assert counts == {"orphan_claim_records": 1, "policies_without_amounts": 1}
    assert frame["IDpol"].tolist() == [1, 2, 3]
    assert frame.loc[frame["IDpol"] == 3, "ClaimAmount"].item() == pytest.approx(80_500.0)


def test_caps_do_not_mutate_input() -> None:
    """Exposure is capped at one year on a copy, and the frequency is claims per capped year."""
    policies = _policies()
    capped, counts = cap_counts_and_exposure(policies, MODEL)
    assert counts["exposures_capped"] == 1
    assert policies["Exposure"].max() == pytest.approx(1.2)
    assert capped["Frequency"].iloc[1] == pytest.approx(1.0)


def test_identical_profiles_share_an_id_and_never_straddle_the_split() -> None:
    """Policies with identical rating factors get one id and stay on one side of the grouped split."""
    ids = build_risk_profile_id(_policies())
    assert ids[0] == ids[1] and len(set(ids)) == 3
    groups = np.repeat(np.arange(500), 4)
    grouped, naive = build_grouped_and_random_splits(groups, MODEL)
    sides = [set(groups[idx]) for idx in (grouped.train_idx, grouped.valid_idx, grouped.test_idx)]
    assert not (sides[0] & sides[2]) and not (sides[0] & sides[1]) and not (sides[1] & sides[2])
    assert len(naive.test_idx) == pytest.approx(0.2 * len(groups), abs=2)


def test_large_claims_are_capped_per_claim() -> None:
    """Each payment is capped individually before summing per policy."""
    capped = compute_capped_losses(_claims(), pd.Series([1, 2, 3]), 10_000.0)
    assert capped.tolist() == [0.0, 1200.0, 10_500.0]


def test_glm_design_handles_unseen_levels_with_fixed_columns() -> None:
    """A design spec fitted on training rows encodes any frame into the same columns."""
    policies = _policies()
    spec = fit_glm_design_spec(policies.iloc[:3])
    train_design = encode_glm_design(policies.iloc[:3], spec)
    new_design = encode_glm_design(policies.iloc[3:], spec)
    assert list(train_design.columns) == list(new_design.columns)
    assert np.isfinite(new_design.to_numpy()).all()


def test_gini_is_zero_for_constant_and_positive_for_perfect_ranking() -> None:
    """A flat tariff has no ranking power; ranking by the true loss gives a positive Gini."""
    exposure = np.ones(100)
    losses = np.where(np.arange(100) % 10 == 9, 1000.0, 0.0)
    _, _, flat = compute_ordered_lorenz(np.ones(100), (exposure, losses))
    _, _, perfect = compute_ordered_lorenz(losses, (exposure, losses))
    assert abs(flat) < 0.1
    assert perfect == pytest.approx(0.9, abs=0.02)


def test_exposure_bins_are_balanced() -> None:
    """Every decile carries about the same exposure."""
    exposure = np.random.default_rng(0).uniform(0.1, 1.0, 1000)
    bins = assign_exposure_bins(np.arange(1000), exposure, 10)
    shares = pd.Series(exposure).groupby(bins).sum() / exposure.sum()
    assert shares.between(0.09, 0.11).all()


def test_market_sends_underpriced_risks_to_the_cruder_tariff() -> None:
    """A flat tariff wins the risky policies a risk-based tariff prices higher, and its loss ratio suffers."""
    exposure = np.ones(4)
    losses = np.array([50.0, 50.0, 250.0, 250.0])
    rates = {"flat": np.full(4, 150.0), "risk": np.array([50.0, 50.0, 250.0, 250.0])}
    flat_row, risk_row = simulate_two_insurer_market(("flat", "risk"), rates, (exposure, losses))
    assert flat_row.market_share_pct == pytest.approx(50.0)
    assert flat_row.loss_ratio_pct == pytest.approx(500.0 / 3.0, abs=0.01)
    assert risk_row.loss_ratio_pct == pytest.approx(100.0)
