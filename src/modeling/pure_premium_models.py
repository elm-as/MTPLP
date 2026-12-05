"""Gamma severity models, frequency x severity and direct Tweedie pure premiums, calibrated on validation."""

from __future__ import annotations

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.linear_model import GammaRegressor
from sklearn.metrics import mean_gamma_deviance

from src.core.mtplp_config import MtplpModelConfig
from src.core.mtplp_contracts import TariffDataset, TariffPredictions
from src.features.rating_factor_design import build_gbm_frame, encode_glm_design, fit_glm_design_spec
from src.modeling.claim_frequency_models import (
    GBM_NAME,
    GLM_NAME,
    FittedGlm,
    WeightedTarget,
    compute_partial_dependence,
    fit_frequency_pair,
    fit_weighted_booster,
)

GLM_TARIFF = "GLM (Poisson x Gamma)"
GBM_TARIFF = "LightGBM (Poisson x Gamma)"
TWEEDIE_TARIFF = "LightGBM Tweedie (direct)"


def _claim_positions(frame: pd.DataFrame, positions: np.ndarray) -> np.ndarray:
    """Subset of positions whose policy has at least one paid claim."""
    return positions[frame["ClaimRecords"].to_numpy()[positions] > 0]


def fit_severity_models(dataset: TariffDataset, model: MtplpModelConfig) -> tuple[FittedGlm, lgb.Booster, dict[str, float]]:
    """Gamma GLM and LightGBM on mean capped claim size per policy, weighted by number of claims."""
    frame, split = dataset.frame, dataset.grouped
    severity = (frame["CappedAmount"] / frame["ClaimRecords"].clip(lower=1)).to_numpy()
    data = WeightedTarget(build_gbm_frame(frame), severity, frame["ClaimRecords"].to_numpy())
    train_pos, valid_pos, test_pos = (_claim_positions(frame, p) for p in (split.train_idx, split.valid_idx, split.test_idx))
    spec = fit_glm_design_spec(frame.iloc[train_pos])
    glm = GammaRegressor(alpha=model.glm_alpha, solver="newton-cholesky", max_iter=300)
    glm.fit(encode_glm_design(frame.iloc[train_pos], spec), severity[train_pos], sample_weight=data.weight[train_pos])
    fitted_glm = FittedGlm(estimator=glm, spec=spec)
    booster = fit_weighted_booster(data, (train_pos, valid_pos), ("gamma", model))
    target, weight = severity[test_pos], data.weight[test_pos]
    train_mean = float(np.average(severity[train_pos], weights=data.weight[train_pos]))
    deviance = {
        "Null (training mean)": float(mean_gamma_deviance(target, np.full(len(target), train_mean), sample_weight=weight)),
        "Gamma GLM": float(mean_gamma_deviance(target, fitted_glm.predict_frame(frame.iloc[test_pos]), sample_weight=weight)),
        "LightGBM Gamma": float(
            mean_gamma_deviance(target, booster.predict(data.features.iloc[test_pos], num_iteration=booster.best_iteration), sample_weight=weight)
        ),
    }
    return fitted_glm, booster, {k: round(v, 5) for k, v in deviance.items()}


def fit_tweedie_booster(dataset: TariffDataset, model: MtplpModelConfig) -> lgb.Booster:
    """Direct pure-premium LightGBM: capped loss per policy-year, Tweedie objective, exposure weights."""
    frame, split = dataset.frame, dataset.grouped
    rate = (frame["CappedAmount"] / frame["Exposure"]).to_numpy()
    data = WeightedTarget(build_gbm_frame(frame), rate, frame["Exposure"].to_numpy())
    return fit_weighted_booster(data, (split.train_idx, split.valid_idx), ("tweedie", model))


def _rates_for_rows(models: dict[str, object], rows: pd.DataFrame, load: float) -> dict[str, np.ndarray]:
    """Loaded pure-premium rate per policy-year of every tariff for the given policies."""
    features = build_gbm_frame(rows)
    freq_glm, freq_gbm, sev_glm, sev_gbm, tweedie = (models[k] for k in ("freq_glm", "freq_gbm", "sev_glm", "sev_gbm", "tweedie"))
    return {
        GLM_TARIFF: freq_glm.predict_frame(rows) * sev_glm.predict_frame(rows) * load,
        GBM_TARIFF: freq_gbm.predict(features, num_iteration=freq_gbm.best_iteration)
        * sev_gbm.predict(features, num_iteration=sev_gbm.best_iteration)
        * load,
        TWEEDIE_TARIFF: tweedie.predict(features, num_iteration=tweedie.best_iteration) * load,
    }


def calibrate_to_validation(valid_rates: dict[str, np.ndarray], valid_rows: pd.DataFrame, load: float) -> dict[str, float]:
    """Factor per tariff that makes total validation premium equal total loaded validation losses (balance)."""
    observed = float(valid_rows["CappedAmount"].sum() * load)
    exposure = valid_rows["Exposure"].to_numpy()
    return {name: observed / float((rate * exposure).sum()) for name, rate in valid_rates.items()}


def build_effect_curves(fitted: tuple[FittedGlm, lgb.Booster], test: pd.DataFrame, model: MtplpModelConfig) -> pd.DataFrame:
    """Partial-dependence curves of driver age and bonus-malus for the GLM and LightGBM frequency models."""
    sample = test.sample(n=min(4000, len(test)), random_state=model.seed)
    grids = (("DrivAge", np.arange(18, 91, 2)), ("BonusMalus", np.arange(50, 151, 5)))
    return pd.concat([compute_partial_dependence(fitted, sample, grid) for grid in grids], ignore_index=True)


def build_tariff_predictions(dataset: TariffDataset, model: MtplpModelConfig) -> TariffPredictions:
    """Fit every frequency, severity and Tweedie model and return calibrated test-set predictions.

    The grouped split drives all tariffs; the random split only re-fits the frequency pair to
    measure how much optimism duplicated risk profiles add to out-of-sample scores.
    """
    frame, split = dataset.frame, dataset.grouped
    freq_glm, freq_gbm, grouped_rows = fit_frequency_pair(dataset, split, model)
    _, _, random_rows = fit_frequency_pair(dataset, dataset.random, model)
    sev_glm, sev_gbm, severity_deviance = fit_severity_models(dataset, model)
    models = {"freq_glm": freq_glm, "freq_gbm": freq_gbm, "sev_glm": sev_glm, "sev_gbm": sev_gbm, "tweedie": fit_tweedie_booster(dataset, model)}
    valid, test = frame.iloc[split.valid_idx], frame.iloc[split.test_idx]
    factors = calibrate_to_validation(_rates_for_rows(models, valid, dataset.large_claim_load), valid, dataset.large_claim_load)
    test_rates = _rates_for_rows(models, test, dataset.large_claim_load)
    test_features = build_gbm_frame(test)
    return TariffPredictions(
        frequency={GLM_NAME: freq_glm.predict_frame(test), GBM_NAME: freq_gbm.predict(test_features, num_iteration=freq_gbm.best_iteration)},
        severity={"Gamma GLM": sev_glm.predict_frame(test), "LightGBM Gamma": sev_gbm.predict(test_features, num_iteration=sev_gbm.best_iteration)},
        pure_premium={name: rate * factors[name] for name, rate in test_rates.items()},
        frequency_rows=grouped_rows + random_rows,
        severity_deviance=severity_deviance,
        calibration_factors={k: round(v, 4) for k, v in factors.items()},
        effect_curves=build_effect_curves((freq_glm, freq_gbm), test, model),
    )
