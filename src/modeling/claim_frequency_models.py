"""Exposure-weighted Poisson GLM and LightGBM frequency models, and the grouped-vs-random split comparison."""

from __future__ import annotations

from dataclasses import dataclass

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.linear_model import GammaRegressor, PoissonRegressor
from sklearn.metrics import mean_poisson_deviance

from src.core.mtplp_config import MtplpModelConfig
from src.core.mtplp_contracts import FrequencyRow, SplitIndices, TariffDataset
from src.features.rating_factor_design import GlmDesignSpec, build_gbm_frame, encode_glm_design, fit_glm_design_spec

GLM_NAME = "Poisson GLM"
GBM_NAME = "LightGBM Poisson"


@dataclass(frozen=True)
class WeightedTarget:
    """Feature frame, per-row target, and per-row weight sharing one row order."""

    features: pd.DataFrame
    target: np.ndarray
    weight: np.ndarray


@dataclass(frozen=True)
class FittedGlm:
    """A scikit-learn GLM with the design spec needed to encode new policies."""

    estimator: PoissonRegressor | GammaRegressor
    spec: GlmDesignSpec

    def predict_frame(self, frame: pd.DataFrame) -> np.ndarray:
        """Predict the mean response for raw policy rows."""
        return self.estimator.predict(encode_glm_design(frame, self.spec))


def fit_weighted_booster(data: WeightedTarget, rows: tuple[np.ndarray, np.ndarray], task: tuple[str, MtplpModelConfig]) -> lgb.Booster:
    """LightGBM with a log-link objective (`poisson`, `gamma` or `tweedie`), early-stopped on validation deviance.

    Args:
        data: features, target (rate or mean severity) and weights (exposure or claim count).
        rows: (training positions, validation positions) in `data`.
        task: (objective name, model configuration).

    Returns:
        Booster truncated at its best validation iteration.
    """
    objective, model = task
    params = {
        "objective": objective,
        "learning_rate": model.lgbm_learning_rate,
        "num_leaves": model.lgbm_num_leaves,
        "min_child_samples": model.lgbm_min_child_samples,
        "feature_fraction": 0.8,
        "bagging_fraction": 0.8,
        "bagging_freq": 1,
        "lambda_l2": 1.0,
        "seed": model.seed,
        "verbose": -1,
    }
    if objective == "tweedie":
        params["tweedie_variance_power"] = model.tweedie_power
    train_pos, valid_pos = rows
    train = lgb.Dataset(data.features.iloc[train_pos], data.target[train_pos], weight=data.weight[train_pos])
    valid = lgb.Dataset(data.features.iloc[valid_pos], data.target[valid_pos], weight=data.weight[valid_pos], reference=train)
    return lgb.train(
        params, train, num_boost_round=model.lgbm_max_rounds, valid_sets=[valid], callbacks=[lgb.early_stopping(200, verbose=False)]
    )


def fit_poisson_glm(frame: pd.DataFrame, train_idx: np.ndarray, model: MtplpModelConfig) -> FittedGlm:
    """Exposure-weighted Poisson GLM on claim frequency (equivalent to a log-exposure offset)."""
    train = frame.iloc[train_idx]
    spec = fit_glm_design_spec(train)
    estimator = PoissonRegressor(alpha=model.glm_alpha, solver="newton-cholesky", max_iter=300)
    estimator.fit(encode_glm_design(train, spec), train["Frequency"], sample_weight=train["Exposure"])
    return FittedGlm(estimator=estimator, spec=spec)


def _frequency_row(names: tuple[str, str], predicted: np.ndarray, context: tuple[pd.DataFrame, float, int]) -> FrequencyRow:
    """Test Poisson deviance, deviance explained over the training mean, and claim balance."""
    model_name, split_name = names
    test, train_mean, best_iteration = context
    deviance = mean_poisson_deviance(test["Frequency"], predicted, sample_weight=test["Exposure"])
    null = mean_poisson_deviance(test["Frequency"], np.full(len(test), train_mean), sample_weight=test["Exposure"])
    return FrequencyRow(
        model_name=model_name,
        split_name=split_name,
        test_poisson_deviance=round(float(deviance), 6),
        deviance_explained_pct=round(100 * float(1 - deviance / null), 3),
        predicted_to_observed_claims=round(float((predicted * test["Exposure"]).sum() / test["ClaimNb"].sum()), 4),
        best_iteration=best_iteration,
    )


def fit_frequency_pair(dataset: TariffDataset, split: SplitIndices, model: MtplpModelConfig) -> tuple[FittedGlm, lgb.Booster, tuple[FrequencyRow, ...]]:
    """Fit GLM and LightGBM frequency models on one split and score its test policies."""
    frame = dataset.frame
    data = WeightedTarget(build_gbm_frame(frame), frame["Frequency"].to_numpy(), frame["Exposure"].to_numpy())
    glm = fit_poisson_glm(frame, split.train_idx, model)
    booster = fit_weighted_booster(data, (split.train_idx, split.valid_idx), ("poisson", model))
    train = frame.iloc[split.train_idx]
    train_mean = float(train["ClaimNb"].sum() / train["Exposure"].sum())
    test = frame.iloc[split.test_idx]
    glm_pred = glm.predict_frame(test)
    gbm_pred = booster.predict(data.features.iloc[split.test_idx], num_iteration=booster.best_iteration)
    rows = (
        _frequency_row((GLM_NAME, split.name), glm_pred, (test, train_mean, 0)),
        _frequency_row((GBM_NAME, split.name), gbm_pred, (test, train_mean, int(booster.best_iteration))),
    )
    return glm, booster, rows


def compute_partial_dependence(fitted: tuple[FittedGlm, lgb.Booster], sample: pd.DataFrame, grid: tuple[str, np.ndarray]) -> pd.DataFrame:
    """Average predicted frequency when one rating factor is set to each grid value for every sampled policy."""
    glm, booster = fitted
    factor, values = grid
    records = []
    for value in values:
        modified = sample.assign(**{factor: value})
        glm_mean = float(glm.predict_frame(modified).mean())
        gbm_mean = float(booster.predict(build_gbm_frame(modified), num_iteration=booster.best_iteration).mean())
        records.append({"factor": factor, "value": float(value), GLM_NAME: glm_mean, GBM_NAME: gbm_mean})
    return pd.DataFrame.from_records(records)
