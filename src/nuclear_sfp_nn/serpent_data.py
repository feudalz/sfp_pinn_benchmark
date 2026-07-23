from __future__ import annotations

import hashlib
import math
import urllib.request
import zipfile
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.interpolate import RegularGridInterpolator


SERPENT_DATASET_DOI = "10.17632/8z3smmw63p.1"
SERPENT_ARCHIVE_URL = (
    "https://data.mendeley.com/public-files/datasets/8z3smmw63p/files/"
    "a03cd96d-d221-4c64-8f88-41f194ac9daa/file_downloaded"
)
SERPENT_ARCHIVE_SHA256 = "6bd82b6f66f019e6d42a86beb68ed9b61eea239936607fdff04e2666936a4c21"
PUBLISHED_INTERPOLATION_DOI = "10.5281/zenodo.11093087"
PWR_17X17_PIN_COUNT = 264
ACTIVE_LENGTH_CM = 365.8
PUBLISHED_SYSTEMATIC_CORRECTION_W = 27.1


def sha256_file(path: Path, chunk_size: int = 1024 * 1024) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(chunk_size):
            digest.update(chunk)
    return digest.hexdigest()


def download_serpent_archive(destination: Path) -> Path:
    destination.parent.mkdir(parents=True, exist_ok=True)
    if destination.exists() and sha256_file(destination) == SERPENT_ARCHIVE_SHA256:
        return destination
    urllib.request.urlretrieve(SERPENT_ARCHIVE_URL, destination)
    actual = sha256_file(destination)
    if actual != SERPENT_ARCHIVE_SHA256:
        destination.unlink(missing_ok=True)
        raise ValueError(f"Serpent archive checksum mismatch: expected {SERPENT_ARCHIVE_SHA256}, got {actual}")
    return destination


def _csv_member(archive_path: Path) -> str:
    with zipfile.ZipFile(archive_path) as archive:
        candidates = [name for name in archive.namelist() if name.lower().endswith(".csv")]
    if len(candidates) != 1:
        raise ValueError(f"Expected one CSV in {archive_path}, found {len(candidates)}")
    return candidates[0]


def preprocess_serpent_archive(archive_path: Path, output_path: Path, minimum_cooling_days: float = 1.0) -> Path:
    member = _csv_member(archive_path)
    with zipfile.ZipFile(archive_path) as archive, archive.open(member) as source:
        frame = pd.read_csv(source, usecols=["BU", "CT", "IE", "fuelType", "TOT_H"])
    frame = frame[(frame["fuelType"] == "UOX") & (frame["CT"] >= minimum_cooling_days)].copy()
    frame["assembly_decay_heat_w"] = frame["TOT_H"] * PWR_17X17_PIN_COUNT * ACTIVE_LENGTH_CM
    frame = frame[["BU", "IE", "CT", "assembly_decay_heat_w"]].drop_duplicates()

    burnup = np.sort(frame["BU"].unique())
    enrichment = np.sort(frame["IE"].unique())
    cooling_days = np.sort(frame["CT"].unique())
    expected = burnup.size * enrichment.size * cooling_days.size
    if frame.shape[0] != expected:
        raise ValueError(
            "The filtered Serpent points are not a complete regular grid: "
            f"found {frame.shape[0]:,}, expected {expected:,}."
        )
    values = (
        frame.set_index(["BU", "IE", "CT"])["assembly_decay_heat_w"]
        .reindex(pd.MultiIndex.from_product([burnup, enrichment, cooling_days]))
        .to_numpy(dtype=np.float64)
        .reshape(burnup.size, enrichment.size, cooling_days.size)
    )
    output_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        output_path,
        burnup_gwd_mtu=burnup,
        enrichment_wt_pct=enrichment,
        cooling_time_days=cooling_days,
        assembly_decay_heat_w=values,
        source_sha256=sha256_file(archive_path),
    )
    return output_path


@dataclass(frozen=True)
class SerpentDomain:
    burnup_min: float
    burnup_max: float
    enrichment_min: float
    enrichment_max: float
    cooling_days_min: float
    cooling_days_max: float


class SerpentDecayHeatInterpolator:
    def __init__(self, grid_path: Path) -> None:
        grid = np.load(grid_path)
        self.burnup = grid["burnup_gwd_mtu"].astype(float)
        self.enrichment = grid["enrichment_wt_pct"].astype(float)
        self.cooling_days = grid["cooling_time_days"].astype(float)
        self.values = grid["assembly_decay_heat_w"].astype(float)
        self._interpolator = RegularGridInterpolator(
            (self.burnup, self.enrichment, self.cooling_days),
            self.values,
            method="linear",
            bounds_error=True,
        )
        self.domain = SerpentDomain(
            float(self.burnup.min()),
            float(self.burnup.max()),
            float(self.enrichment.min()),
            float(self.enrichment.max()),
            float(self.cooling_days.min()),
            float(self.cooling_days.max()),
        )

    def predict_assembly_w(
        self,
        burnup_gwd_mtu: np.ndarray | float,
        enrichment_wt_pct: np.ndarray | float,
        cooling_time_days: np.ndarray | float,
    ) -> np.ndarray:
        burnup, enrichment, cooling = np.broadcast_arrays(
            np.asarray(burnup_gwd_mtu, dtype=float),
            np.asarray(enrichment_wt_pct, dtype=float),
            np.asarray(cooling_time_days, dtype=float),
        )
        points = np.column_stack([burnup.ravel(), enrichment.ravel(), cooling.ravel()])
        return self._interpolator(points).reshape(burnup.shape)


def read_clab_measurements(path: Path) -> pd.DataFrame:
    frame = pd.read_csv(path, sep=r"\s+")
    expected = {"Name", "BU", "IE", "CT", "DH", "Geometry"}
    if set(frame.columns) != expected:
        raise ValueError(f"Unexpected CLAB columns: {list(frame.columns)}")
    return frame.rename(
        columns={
            "Name": "assembly_id",
            "BU": "burnup_gwd_mtu",
            "IE": "enrichment_wt_pct",
            "CT": "cooling_time_days",
            "DH": "measured_decay_heat_w",
            "Geometry": "geometry",
        }
    )


def apply_published_geometry_correction(prediction_w: np.ndarray, geometry: pd.Series) -> np.ndarray:
    prediction = np.asarray(prediction_w, dtype=float).copy()
    volume_17x17 = math.pi * 0.41**2 * 264 * ACTIVE_LENGTH_CM
    volume_15x15 = math.pi * 0.4555**2 * 204 * ACTIVE_LENGTH_CM
    is_15x15 = geometry.to_numpy(dtype=str) == "15x15"
    prediction[is_15x15] *= volume_15x15 / volume_17x17
    prediction[~is_15x15] *= 4.0955**2 / 4.1**2
    return prediction


def evaluate_reference_on_clab(
    interpolator: SerpentDecayHeatInterpolator,
    measurements: pd.DataFrame,
) -> pd.DataFrame:
    raw = interpolator.predict_assembly_w(
        measurements["burnup_gwd_mtu"],
        measurements["enrichment_wt_pct"],
        measurements["cooling_time_days"],
    )
    geometry_adjusted = apply_published_geometry_correction(raw, measurements["geometry"])
    result = measurements.copy()
    result["serpent_interpolated_w"] = geometry_adjusted
    result["published_corrected_w"] = geometry_adjusted - PUBLISHED_SYSTEMATIC_CORRECTION_W
    result["raw_error_w"] = geometry_adjusted - result["measured_decay_heat_w"]
    result["published_corrected_error_w"] = (
        result["published_corrected_w"] - result["measured_decay_heat_w"]
    )
    return result
