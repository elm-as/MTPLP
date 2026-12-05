"""GLM design matrix (actuarial binning, train-fitted scaling) and raw LightGBM feature frame."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from src.core.mtplp_config import CATEGORICAL_FACTORS, DRIVER_AGE_BINS, RATING_FACTORS

AREA_CODES: dict[str, int] = {"A": 1, "B": 2, "C": 3, "D": 4, "E": 5, "F": 6}
CONTINUOUS_TERMS: tuple[str, ...] = ("AreaCode", "LogBonusMalus", "LogDensity")
BINNED_TERMS: tuple[str, ...] = ("VehPowerBand", "VehAgeBand", "DrivAgeBand", "VehBrand", "VehGas", "Region")


@dataclass(frozen=True)
class GlmDesignSpec:
    """Training-set levels and scaling of every GLM term, frozen so any frame is encoded identically."""

    levels: dict[str, tuple[str, ...]]
    means: dict[str, float]
    stds: dict[str, float]


def build_glm_terms(frame: pd.DataFrame) -> pd.DataFrame:
    """Classic French-MTPL GLM terms: banded power, vehicle and driver age; log bonus-malus and density.

    Bands follow Noll, Salzmann and Wüthrich (2018): vehicle power capped at 9, vehicle age
    0 / 1-10 / 11+, seven driver-age bands, bonus-malus capped at 150.
    """
    terms = pd.DataFrame(index=frame.index)
    terms["AreaCode"] = frame["Area"].map(AREA_CODES).astype(float)
    terms["LogBonusMalus"] = np.log(frame["BonusMalus"].clip(upper=150).astype(float))
    terms["LogDensity"] = np.log(frame["Density"].astype(float))
    terms["VehPowerBand"] = frame["VehPower"].clip(upper=9).astype(int).astype(str)
    terms["VehAgeBand"] = pd.cut(frame["VehAge"], bins=[-1, 0, 10, 1000], labels=["new", "1-10", "11+"]).astype(str)
    terms["DrivAgeBand"] = pd.cut(frame["DrivAge"], bins=list(DRIVER_AGE_BINS)).astype(str)
    for column in ("VehBrand", "VehGas", "Region"):
        terms[column] = frame[column].astype(str)
    return terms


def fit_glm_design_spec(train_frame: pd.DataFrame) -> GlmDesignSpec:
    """Learn category levels and continuous-term scaling from training policies only."""
    terms = build_glm_terms(train_frame)
    levels = {term: tuple(sorted(terms[term].unique())) for term in BINNED_TERMS}
    means = {term: float(terms[term].mean()) for term in CONTINUOUS_TERMS}
    stds = {term: float(terms[term].std()) for term in CONTINUOUS_TERMS}
    return GlmDesignSpec(levels=levels, means=means, stds=stds)


def encode_glm_design(frame: pd.DataFrame, spec: GlmDesignSpec) -> pd.DataFrame:
    """Standardized continuous terms plus reference-coded dummies (first level of each factor dropped)."""
    terms = build_glm_terms(frame)
    blocks = [((terms[t] - spec.means[t]) / spec.stds[t]).rename(t) for t in CONTINUOUS_TERMS]
    for term in BINNED_TERMS:
        categorical = pd.Categorical(terms[term], categories=spec.levels[term])
        blocks.append(pd.get_dummies(categorical, prefix=term, drop_first=True, dtype=float).set_index(frame.index))
    return pd.concat(blocks, axis=1)


def build_gbm_frame(frame: pd.DataFrame) -> pd.DataFrame:
    """Raw rating factors, with categorical factors as pandas categories for native LightGBM splits."""
    features = frame[list(RATING_FACTORS)].copy()
    for column in CATEGORICAL_FACTORS:
        features[column] = features[column].astype("category")
    return features
