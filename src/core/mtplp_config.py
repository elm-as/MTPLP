"""Frozen configuration dataclasses and actuarial constants for MTPLP."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

FREQUENCY_COLUMNS: tuple[str, ...] = (
    "IDpol", "ClaimNb", "Exposure", "Area", "VehPower", "VehAge", "DrivAge",
    "BonusMalus", "VehBrand", "VehGas", "Density", "Region",
)
SEVERITY_COLUMNS: tuple[str, ...] = ("IDpol", "ClaimAmount")
RATING_FACTORS: tuple[str, ...] = (
    "Area", "VehPower", "VehAge", "DrivAge", "BonusMalus", "VehBrand", "VehGas", "Density", "Region",
)
CATEGORICAL_FACTORS: tuple[str, ...] = ("Area", "VehBrand", "VehGas", "Region")
DRIVER_AGE_BINS: tuple[int, ...] = (17, 20, 25, 30, 40, 50, 70, 101)


@dataclass(frozen=True)
class MtplpPathConfig:
    """Filesystem paths for the freMTPL2 tables, artifacts, and figures."""

    project_root: Path
    raw_dir: Path
    artifacts_dir: Path
    images_dir: Path
    frequency_arff_path: Path
    severity_arff_path: Path
    results_json_path: Path
    dashboard_html_path: Path


@dataclass(frozen=True)
class MtplpModelConfig:
    """Data-cleaning caps, grouped split shares, GLM / LightGBM settings, and large-claim treatment."""

    claim_count_cap: int = 4
    exposure_cap: float = 1.0
    test_share: float = 0.20
    valid_share: float = 0.15
    large_claim_quantile: float = 0.995
    glm_alpha: float = 1e-4
    lgbm_learning_rate: float = 0.03
    lgbm_num_leaves: int = 31
    lgbm_min_child_samples: int = 400
    lgbm_max_rounds: int = 3000
    tweedie_power: float = 1.6
    lorenz_points: int = 200
    seed: int = 42


@dataclass(frozen=True)
class PlotThemeConfig:
    """Institutional actuarial-report palette."""

    page_bg: str = "#F7F8FA"
    surface_bg: str = "#FFFFFF"
    navy: str = "#0F2942"
    teal: str = "#0F766E"
    amber: str = "#B45309"
    crimson: str = "#B91C1C"
    slate: str = "#475569"
    dpi: int = 300


@dataclass(frozen=True)
class MtplpPipelineConfig:
    """Master immutable configuration for MTPLP."""

    paths: MtplpPathConfig
    model: MtplpModelConfig
    theme: PlotThemeConfig

    @classmethod
    def create_default(cls, root_dir: Path) -> MtplpPipelineConfig:
        """Build default frozen configuration anchored at project root."""
        root = root_dir.resolve()
        raw = root / "data" / "raw"
        artifacts = root / "artifacts"
        paths = MtplpPathConfig(
            project_root=root,
            raw_dir=raw,
            artifacts_dir=artifacts,
            images_dir=root / "images",
            frequency_arff_path=raw / "freMTPL2freq.arff",
            severity_arff_path=raw / "freMTPL2sev.arff",
            results_json_path=artifacts / "results.json",
            dashboard_html_path=artifacts / "dashboard.html",
        )
        return cls(paths=paths, model=MtplpModelConfig(), theme=PlotThemeConfig())
