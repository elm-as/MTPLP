"""End-to-end CLI orchestrator for MTPLP: Motor TPL Pricing, GLM vs LightGBM Tariffs & Adverse Selection."""

from __future__ import annotations

from dataclasses import asdict
import json
from pathlib import Path

from src.core.mtplp_config import MtplpPipelineConfig
from src.core.mtplp_contracts import MtplpVisualizationPayload
from src.evaluation.tariff_evaluation import build_mtplp_evaluation_report
from src.features.portfolio_reconciliation import build_tariff_dataset
from src.ingestion.fremtpl2_loader import load_fremtpl2_tables
from src.modeling.pure_premium_models import GBM_TARIFF, GLM_TARIFF, TWEEDIE_TARIFF, build_tariff_predictions
from src.visualization.mtplp_plotly_dashboard import generate_mtplp_dashboard
from src.visualization.mtplp_static_figures import FIGURE_FILES, render_mtplp_figures


def _serialize_results(payload: MtplpVisualizationPayload, config: MtplpPipelineConfig) -> dict:
    """Serialize data audit, frequency / severity fit, tariff ranking, and market simulation."""
    dataset, predictions, evaluation = payload.dataset, payload.predictions, payload.evaluation
    premium = {r.model_name: r for r in evaluation.premium_rows}
    glm_vs_gbm = evaluation.market_rows[:2]
    grouped = {r.model_name: r for r in predictions.frequency_rows if r.split_name == dataset.grouped.name}
    return {
        "project": "MTPLP",
        "dataset": {
            "source": "freMTPL2freq + freMTPL2sev (OpenML 41214 / 41215, R package CASdatasets)",
            **asdict(dataset.audit),
            "train_policies": int(len(dataset.grouped.train_idx)),
            "valid_policies": int(len(dataset.grouped.valid_idx)),
            "test_policies": int(len(dataset.grouped.test_idx)),
            "test_exposure_years": evaluation.test_exposure_years,
            "large_claim_cap_eur": round(dataset.large_claim_cap, 2),
            "large_claim_load": round(dataset.large_claim_load, 4),
        },
        "primary_kpis": {
            "glm_frequency_deviance_explained_pct": grouped["Poisson GLM"].deviance_explained_pct,
            "gbm_frequency_deviance_explained_pct": grouped["LightGBM Poisson"].deviance_explained_pct,
            "glm_gini": premium[GLM_TARIFF].gini,
            "gbm_gini": premium[GBM_TARIFF].gini,
            "tweedie_gini": premium[TWEEDIE_TARIFF].gini,
            "glm_insurer_loss_ratio_pct": glm_vs_gbm[0].loss_ratio_pct,
            "glm_insurer_market_share_pct": glm_vs_gbm[0].market_share_pct,
            "gbm_insurer_loss_ratio_pct": glm_vs_gbm[1].loss_ratio_pct,
            "test_portfolio_loss_ratio_pct": round(100 / premium[GLM_TARIFF].predicted_to_observed_losses, 2),
        },
        "frequency": [asdict(r) for r in predictions.frequency_rows],
        "severity_test_gamma_deviance": predictions.severity_deviance,
        "calibration_factors": predictions.calibration_factors,
        "tariffs": [asdict(r) for r in evaluation.premium_rows],
        "market": [asdict(r) for r in evaluation.market_rows],
        "double_lift": evaluation.double_lift_df.to_dict(orient="records"),
        "hyperparameters": asdict(config.model),
        "figures": list(FIGURE_FILES),
    }


def execute_mtplp_pipeline(config: MtplpPipelineConfig) -> dict:
    """Run all six MTPLP stages and export JSON, PNG, and HTML artifacts."""
    print("[1/6] Loading freMTPL2 policy (678,013) and claim (26,639) tables...")
    tables = load_fremtpl2_tables(config.paths)

    print("[2/6] Reconciling claims, capping counts / exposure, grouping identical risk profiles, splitting...")
    dataset = build_tariff_dataset(tables, config.model)

    print("[3/6] Fitting Poisson GLM / LightGBM (grouped and random splits), Gamma severity and Tweedie...")
    predictions = build_tariff_predictions(dataset, config.model)

    print("[4/6] Lorenz / Gini, double lift and two-insurer market simulation on test policies...")
    evaluation = build_mtplp_evaluation_report(dataset, predictions, config.model)

    print("[5/6] Rendering 300 DPI static PNGs & interactive Plotly dashboard...")
    payload = MtplpVisualizationPayload(dataset=dataset, predictions=predictions, evaluation=evaluation)
    render_mtplp_figures(payload, config.theme, config.paths.images_dir)
    generate_mtplp_dashboard(payload, config.theme, config.paths.dashboard_html_path)

    print("[6/6] Serializing artifacts/results.json...")
    results = _serialize_results(payload, config)
    config.paths.artifacts_dir.mkdir(parents=True, exist_ok=True)
    config.paths.results_json_path.write_text(json.dumps(results, indent=2), encoding="utf-8")
    return results


def main() -> None:
    """CLI entrypoint for MTPLP."""
    config = MtplpPipelineConfig.create_default(Path(__file__).resolve().parent)
    kpis = execute_mtplp_pipeline(config)["primary_kpis"]
    print(
        f"Completed MTPLP | Gini GLM={kpis['glm_gini']:.4f} LightGBM={kpis['gbm_gini']:.4f} Tweedie={kpis['tweedie_gini']:.4f} "
        f"| GLM insurer LR={kpis['glm_insurer_loss_ratio_pct']:.1f}% vs LightGBM {kpis['gbm_insurer_loss_ratio_pct']:.1f}%"
    )


if __name__ == "__main__":
    main()
