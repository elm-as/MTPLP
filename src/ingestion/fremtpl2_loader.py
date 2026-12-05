"""freMTPL2 ARFF ingestion (OpenML 41214 frequency, 41215 severity) with schema checks."""

from __future__ import annotations

import io
from pathlib import Path

import pandas as pd

from src.core.mtplp_config import FREQUENCY_COLUMNS, SEVERITY_COLUMNS, MtplpPathConfig
from src.core.mtplp_contracts import MtplpDataError

DOWNLOAD_HINT = (
    "curl -L -o data/raw/freMTPL2freq.arff https://www.openml.org/data/v1/download/20649148/freMTPL2freq.arff ; "
    "curl -L -o data/raw/freMTPL2sev.arff https://www.openml.org/data/v1/download/20649149/freMTPL2sev.arff"
)


def read_arff_table(path: Path) -> pd.DataFrame:
    """Parse a dense ARFF file into a DataFrame (attribute names as columns, '?' as missing).

    The SciPy ARFF reader rejects `string` attributes such as `VehGas`, so the data block is
    read directly with quoted fields.
    """
    if not path.exists():
        raise MtplpDataError(f"Missing {path.name}. Download with: {DOWNLOAD_HINT}")
    lines = path.read_text(encoding="utf-8", errors="replace").splitlines()
    names = [line.split()[1] for line in lines if line.lower().startswith("@attribute")]
    data_starts = [pos for pos, line in enumerate(lines) if line.strip().lower() == "@data"]
    if not names or not data_starts:
        raise MtplpDataError(f"{path.name} is not a dense ARFF file.")
    body = "\n".join(lines[data_starts[0] + 1 :])
    return pd.read_csv(io.StringIO(body), header=None, names=names, quotechar="'", na_values="?")


def _check_columns(frame: pd.DataFrame, columns: tuple[str, ...], label: str) -> pd.DataFrame:
    """Fail loudly when an expected column is absent."""
    missing = [c for c in columns if c not in frame.columns]
    if missing:
        raise MtplpDataError(f"{label} lacks columns {missing}")
    return frame[list(columns)]


def load_fremtpl2_tables(paths: MtplpPathConfig) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Policy table (678,013 one-year-or-less contracts) and claim table (one row per claim payment)."""
    frequency = _check_columns(read_arff_table(paths.frequency_arff_path), FREQUENCY_COLUMNS, "freMTPL2freq")
    severity = _check_columns(read_arff_table(paths.severity_arff_path), SEVERITY_COLUMNS, "freMTPL2sev")
    if frequency["IDpol"].duplicated().any():
        raise MtplpDataError("IDpol must be unique in the policy table.")
    frequency = frequency.astype({"IDpol": "int64", "ClaimNb": "int64"})
    return frequency, severity.astype({"IDpol": "int64"})
