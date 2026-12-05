"""Policy / claim reconciliation, rating-profile groups, grouped and random splits, large-claim capping."""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.model_selection import GroupShuffleSplit, ShuffleSplit

from src.core.mtplp_config import RATING_FACTORS, MtplpModelConfig
from src.core.mtplp_contracts import PortfolioAudit, SplitIndices, TariffDataset


def reconcile_policies_and_claims(frequency: pd.DataFrame, severity: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, int]]:
    """Attach claim amounts to policies and drop policies whose claim count has no matching payments.

    Args:
        frequency: one row per policy with `ClaimNb` and `Exposure`.
        severity: one row per claim payment (`IDpol`, `ClaimAmount`).

    Returns:
        Policies whose `ClaimNb` equals their number of payment records, with `ClaimRecords`
        and `ClaimAmount` (total paid), plus the counts of removed records.
    """
    orphan = ~severity["IDpol"].isin(frequency["IDpol"])
    paid = severity.loc[~orphan].groupby("IDpol")["ClaimAmount"].agg(ClaimAmount="sum", ClaimRecords="count")
    frame = frequency.merge(paid, left_on="IDpol", right_index=True, how="left")
    frame[["ClaimAmount", "ClaimRecords"]] = frame[["ClaimAmount", "ClaimRecords"]].fillna(0.0)
    consistent = frame["ClaimNb"] == frame["ClaimRecords"]
    counts = {"orphan_claim_records": int(orphan.sum()), "policies_without_amounts": int((~consistent).sum())}
    return frame.loc[consistent].reset_index(drop=True), counts


def cap_counts_and_exposure(frame: pd.DataFrame, model: MtplpModelConfig) -> tuple[pd.DataFrame, dict[str, int]]:
    """Cap claim counts and exposures at the actuarial-literature limits (4 claims, 1 policy-year)."""
    capped = frame.copy()
    counts = {
        "claim_counts_capped": int((capped["ClaimNb"] > model.claim_count_cap).sum()),
        "exposures_capped": int((capped["Exposure"] > model.exposure_cap).sum()),
    }
    capped["ClaimNb"] = capped["ClaimNb"].clip(upper=model.claim_count_cap)
    capped["Exposure"] = capped["Exposure"].clip(upper=model.exposure_cap)
    capped["Frequency"] = capped["ClaimNb"] / capped["Exposure"]
    return capped, counts


def build_risk_profile_id(frame: pd.DataFrame) -> np.ndarray:
    """Integer id shared by all policies with identical rating factors.

    Identical profiles are often the same driver whose contract was split into several
    policy lines, so they must never sit on both sides of a train / test split.
    """
    return frame.groupby(list(RATING_FACTORS), sort=False, observed=True).ngroup().to_numpy()


def _split_three_ways(splitter_pair: tuple[object, object], n_rows: int, groups: np.ndarray | None) -> tuple[np.ndarray, ...]:
    """Apply an outer (test) then inner (validation) splitter, returning sorted positions."""
    outer, inner = splitter_pair
    positions = np.arange(n_rows)
    rest, test = next(outer.split(positions, groups=groups))
    inner_groups = None if groups is None else groups[rest]
    train_pos, valid_pos = next(inner.split(rest, groups=inner_groups))
    return np.sort(rest[train_pos]), np.sort(rest[valid_pos]), np.sort(test)


def build_grouped_and_random_splits(groups: np.ndarray, model: MtplpModelConfig) -> tuple[SplitIndices, SplitIndices]:
    """Grouped split (profiles kept together) and the naive random split with identical shares."""
    inner_share = model.valid_share / (1.0 - model.test_share)
    grouped_pair = (
        GroupShuffleSplit(n_splits=1, test_size=model.test_share, random_state=model.seed),
        GroupShuffleSplit(n_splits=1, test_size=inner_share, random_state=model.seed + 1),
    )
    random_pair = (
        ShuffleSplit(n_splits=1, test_size=model.test_share, random_state=model.seed),
        ShuffleSplit(n_splits=1, test_size=inner_share, random_state=model.seed + 1),
    )
    grouped = SplitIndices("grouped by risk profile", *_split_three_ways(grouped_pair, len(groups), groups))
    naive = SplitIndices("random policies", *_split_three_ways(random_pair, len(groups), None))
    return grouped, naive


def compute_capped_losses(severity: pd.DataFrame, policy_ids: pd.Series, cap: float) -> pd.Series:
    """Total paid per policy with each individual claim capped at `cap` (0 for claim-free policies)."""
    capped = severity.assign(Capped=severity["ClaimAmount"].clip(upper=cap)).groupby("IDpol")["Capped"].sum()
    return policy_ids.map(capped).fillna(0.0)


def build_tariff_dataset(tables: tuple[pd.DataFrame, pd.DataFrame], model: MtplpModelConfig) -> TariffDataset:
    """Reconcile, cap, group, split, and cap large claims at the training-claim quantile.

    The large-claim cap and the loading that spreads the excess back over all policies are
    estimated on training policies only.
    """
    frequency, severity = tables
    reconciled, removed = reconcile_policies_and_claims(frequency, severity)
    frame, capped_counts = cap_counts_and_exposure(reconciled, model)
    frame["RiskProfile"] = build_risk_profile_id(frame)
    grouped, naive = build_grouped_and_random_splits(frame["RiskProfile"].to_numpy(), model)
    train_ids = frame["IDpol"].iloc[grouped.train_idx]
    train_claims = severity.loc[severity["IDpol"].isin(train_ids), "ClaimAmount"]
    cap = float(train_claims.quantile(model.large_claim_quantile))
    frame["CappedAmount"] = compute_capped_losses(severity, frame["IDpol"], cap).to_numpy()
    train_rows = frame.iloc[grouped.train_idx]
    load = float(train_rows["ClaimAmount"].sum() / train_rows["CappedAmount"].sum())
    profile_sizes = frame["RiskProfile"].map(frame["RiskProfile"].value_counts())
    audit = PortfolioAudit(
        raw_policies=int(len(frequency)),
        raw_claim_records=int(len(severity)),
        orphan_claim_records=removed["orphan_claim_records"],
        policies_without_amounts=removed["policies_without_amounts"],
        claim_counts_capped=capped_counts["claim_counts_capped"],
        exposures_capped=capped_counts["exposures_capped"],
        clean_policies=int(len(frame)),
        clean_claims=int(frame["ClaimNb"].sum()),
        risk_profiles=int(frame["RiskProfile"].nunique()),
        policies_sharing_profile_pct=round(100 * float((profile_sizes > 1).mean()), 2),
    )
    return TariffDataset(frame=frame, audit=audit, grouped=grouped, random=naive, large_claim_cap=cap, large_claim_load=load)
