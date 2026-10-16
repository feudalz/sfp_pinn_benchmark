from __future__ import annotations

from dataclasses import asdict

import numpy as np
import pandas as pd

from .ane_config import AneBenchmarkConfig
from .serpent_data import SerpentDecayHeatInterpolator


COHORT_COUNT = 3
COHORT_COLUMNS = [
    column
    for cohort in range(1, COHORT_COUNT + 1)
    for column in (
        f"cohort_{cohort}_fraction",
        f"cohort_{cohort}_burnup_gwd_mtu",
        f"cohort_{cohort}_enrichment_wt_pct",
        f"cohort_{cohort}_cooling_time_days",
    )
]
THERMAL_FEATURE_COLUMNS = [
    "assemblies_in_pool",
    "pool_volume_m3",
    "cooling_flow_kg_s",
    "inlet_temp_c",
    "ambient_temp_c",
    "heat_exchanger_effectiveness",
    "passive_loss_kw_per_k",
    "cooling_availability",
]
FEATURE_COLUMNS = COHORT_COLUMNS + THERMAL_FEATURE_COLUMNS
FUEL_FEATURE_COLUMNS = COHORT_COLUMNS + ["assemblies_in_pool"]
TARGET_COLUMNS = [
    "decay_heat_kw",
    "equilibrium_temp_c",
    "temp_6h_c",
    "temp_24h_c",
    "peak_temp_48h_c",
]
SPLIT_COLUMN = "split"
DOMAIN_COLUMN = "domain_shift_group"
THERMAL_DOMAIN_COLUMN = "thermal_domain_status"

SPLIT_FRACTIONS = {
    "train": 0.55,
    "val": 0.15,
    "iid_test": 0.15,
    "domain_val": 0.075,
    "domain_test": 0.075,
}


def split_counts(total: int) -> dict[str, int]:
    counts = {name: int(round(total * fraction)) for name, fraction in SPLIT_FRACTIONS.items()}
    counts["train"] += total - sum(counts.values())
    return counts


def _central_and_edge_bounds(axis: np.ndarray) -> tuple[float, float, float, float]:
    return tuple(float(value) for value in np.quantile(axis, [0.1, 0.25, 0.75, 0.9]))


def _sample_log_uniform(rng: np.random.Generator, low: float, high: float, size: int) -> np.ndarray:
    return np.exp(rng.uniform(np.log(low), np.log(high), size))


def _sample_cohorts(
    rng: np.random.Generator,
    size: int,
    interpolator: SerpentDecayHeatInterpolator,
    domain_shift: bool,
) -> tuple[pd.DataFrame, np.ndarray]:
    b10, _, _, b90 = _central_and_edge_bounds(interpolator.burnup)
    e10, _, _, e90 = _central_and_edge_bounds(interpolator.enrichment)
    _, _, _, c90 = _central_and_edge_bounds(interpolator.cooling_days)
    cooling_min = interpolator.domain.cooling_days_min
    cooling_max = interpolator.domain.cooling_days_max
    cooling_iid_min = float(
        np.exp(np.log(cooling_min) + 0.25 * (np.log(cooling_max) - np.log(cooling_min)))
    )
    fractions = rng.dirichlet(np.array([2.2, 2.0, 1.8]), size=size)
    groups = np.full(size, "iid", dtype=object)

    burnup = np.empty((size, COHORT_COUNT))
    enrichment = np.empty_like(burnup)
    cooling = np.empty_like(burnup)
    if not domain_shift:
        burnup[:] = rng.uniform(b10, b90, (size, COHORT_COUNT))
        enrichment[:] = rng.uniform(e10, e90, (size, COHORT_COUNT))
        cooling[:] = _sample_log_uniform(rng, cooling_iid_min, c90, size * COHORT_COUNT).reshape(
            size, COHORT_COUNT
        )
    else:
        group_options = np.array(
            ["short_cooling", "high_burnup", "edge_enrichment", "degraded_cooling", "combined_shift"]
        )
        groups = rng.choice(group_options, size=size, p=[0.2, 0.2, 0.15, 0.25, 0.2])
        burnup[:] = rng.uniform(b10, b90, (size, COHORT_COUNT))
        enrichment[:] = rng.uniform(e10, e90, (size, COHORT_COUNT))
        cooling[:] = _sample_log_uniform(rng, cooling_iid_min, c90, size * COHORT_COUNT).reshape(
            size, COHORT_COUNT
        )
        for row, group in enumerate(groups):
            if group in {"short_cooling", "combined_shift"}:
                cooling[row] = _sample_log_uniform(rng, cooling_min, cooling_iid_min, COHORT_COUNT)
            if group in {"high_burnup", "combined_shift"}:
                burnup[row] = rng.uniform(b90, interpolator.domain.burnup_max, COHORT_COUNT)
            if group == "edge_enrichment":
                if rng.random() < 0.5:
                    enrichment[row] = rng.uniform(interpolator.domain.enrichment_min, e10, COHORT_COUNT)
                else:
                    enrichment[row] = rng.uniform(e90, interpolator.domain.enrichment_max, COHORT_COUNT)

    order = np.argsort(cooling, axis=1)
    rows = np.arange(size)[:, None]
    fractions = fractions[rows, order]
    burnup = burnup[rows, order]
    enrichment = enrichment[rows, order]
    cooling = cooling[rows, order]
    data: dict[str, np.ndarray] = {}
    for cohort in range(COHORT_COUNT):
        index = cohort + 1
        data[f"cohort_{index}_fraction"] = fractions[:, cohort]
        data[f"cohort_{index}_burnup_gwd_mtu"] = burnup[:, cohort]
        data[f"cohort_{index}_enrichment_wt_pct"] = enrichment[:, cohort]
        data[f"cohort_{index}_cooling_time_days"] = cooling[:, cohort]
    return pd.DataFrame(data), groups


def sample_scenarios(
    rng: np.random.Generator,
    size: int,
    interpolator: SerpentDecayHeatInterpolator,
    domain_shift: bool,
) -> pd.DataFrame:
    cohorts, groups = _sample_cohorts(rng, size, interpolator, domain_shift)
    availability = rng.uniform(0.45, 1.0, size)
    shifted_cooling = np.isin(groups, ["degraded_cooling", "combined_shift"])
    availability[shifted_cooling] = rng.uniform(0.12, 0.4, shifted_cooling.sum())
    thermal = pd.DataFrame(
        {
            "assemblies_in_pool": rng.integers(200, 1201, size),
            "pool_volume_m3": rng.uniform(1200.0, 4000.0, size),
            "cooling_flow_kg_s": rng.uniform(50.0, 350.0, size),
            "inlet_temp_c": rng.uniform(18.0, 34.0, size),
            "ambient_temp_c": rng.uniform(15.0, 32.0, size),
            "heat_exchanger_effectiveness": rng.uniform(0.55, 0.92, size),
            "passive_loss_kw_per_k": rng.uniform(15.0, 80.0, size),
            "cooling_availability": availability,
        }
    )
    frame = pd.concat([cohorts, thermal], axis=1)
    frame[DOMAIN_COLUMN] = groups
    return frame


def cohort_assembly_counts(features: pd.DataFrame) -> np.ndarray:
    fractions = features[[f"cohort_{index}_fraction" for index in range(1, COHORT_COUNT + 1)]].to_numpy(float)
    return fractions * features["assemblies_in_pool"].to_numpy(float)[:, None]


def pool_decay_heat_kw(
    features: pd.DataFrame,
    interpolator: SerpentDecayHeatInterpolator,
    additional_cooling_days: float = 0.0,
) -> np.ndarray:
    counts = cohort_assembly_counts(features)
    total_w = np.zeros(features.shape[0], dtype=float)
    for cohort in range(1, COHORT_COUNT + 1):
        assembly_w = interpolator.predict_assembly_w(
            features[f"cohort_{cohort}_burnup_gwd_mtu"],
            features[f"cohort_{cohort}_enrichment_wt_pct"],
            features[f"cohort_{cohort}_cooling_time_days"] + additional_cooling_days,
        )
        total_w += counts[:, cohort - 1] * assembly_w
    return total_w / 1000.0


def heat_removal_coefficients(features: pd.DataFrame) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    active_kw_per_k = (
        features["cooling_flow_kg_s"].to_numpy(float)
        * 4.186
        * features["heat_exchanger_effectiveness"].to_numpy(float)
        * features["cooling_availability"].to_numpy(float)
    )
    passive_kw_per_k = features["passive_loss_kw_per_k"].to_numpy(float)
    total_kw_per_k = np.maximum(active_kw_per_k + passive_kw_per_k, 1e-9)
    return active_kw_per_k, passive_kw_per_k, total_kw_per_k


def equilibrium_temperature_c(features: pd.DataFrame, decay_heat_kw: np.ndarray) -> np.ndarray:
    active, passive, total = heat_removal_coefficients(features)
    return (
        decay_heat_kw
        + active * features["inlet_temp_c"].to_numpy(float)
        + passive * features["ambient_temp_c"].to_numpy(float)
    ) / total


def solve_pool_transient(
    features: pd.DataFrame,
    interpolator: SerpentDecayHeatInterpolator,
    config: AneBenchmarkConfig,
    return_trajectory: bool = False,
) -> tuple[pd.DataFrame, np.ndarray | None]:
    cp_kj_per_kg_k = 4.186
    density_kg_per_m3 = 997.0
    dt_seconds = config.time_step_minutes * 60.0
    hours = np.arange(0.0, config.transient_hours + config.time_step_minutes / 60.0, config.time_step_minutes / 60.0)
    q0 = pool_decay_heat_kw(features, interpolator)

    nominal = features.copy()
    nominal["cooling_availability"] = 1.0
    initial_temp = equilibrium_temperature_c(nominal, q0)
    active, passive, total = heat_removal_coefficients(features)
    capacity_kj_per_k = features["pool_volume_m3"].to_numpy(float) * density_kg_per_m3 * cp_kj_per_kg_k
    decay_factor = np.exp(-total * dt_seconds / capacity_kj_per_k)
    inlet = features["inlet_temp_c"].to_numpy(float)
    ambient = features["ambient_temp_c"].to_numpy(float)

    temperatures = np.empty((hours.size, features.shape[0]), dtype=float)
    temperatures[0] = initial_temp
    for step in range(1, hours.size):
        q = pool_decay_heat_kw(features, interpolator, additional_cooling_days=hours[step - 1] / 24.0)
        step_equilibrium = (q + active * inlet + passive * ambient) / total
        temperatures[step] = step_equilibrium + (temperatures[step - 1] - step_equilibrium) * decay_factor

    equilibrium = equilibrium_temperature_c(features, q0)
    index_6h = int(np.argmin(np.abs(hours - 6.0)))
    index_24h = int(np.argmin(np.abs(hours - 24.0)))
    targets = pd.DataFrame(
        {
            "decay_heat_kw": q0,
            "equilibrium_temp_c": equilibrium,
            "temp_6h_c": temperatures[index_6h],
            "temp_24h_c": temperatures[index_24h],
            "peak_temp_48h_c": temperatures.max(axis=0),
        }
    )
    return targets, temperatures if return_trajectory else None


def _generate_accepted_split(
    split_name: str,
    count: int,
    rng: np.random.Generator,
    interpolator: SerpentDecayHeatInterpolator,
    config: AneBenchmarkConfig,
) -> tuple[pd.DataFrame, int]:
    accepted: list[pd.DataFrame] = []
    accepted_count = 0
    rejected_count = 0
    domain_shift = split_name.startswith("domain_")
    while accepted_count < count:
        batch_size = max(256, int((count - accepted_count) * 1.3))
        features = sample_scenarios(rng, batch_size, interpolator, domain_shift)
        targets, _ = solve_pool_transient(features, interpolator, config)
        valid = (
            targets[["equilibrium_temp_c", "peak_temp_48h_c"]].max(axis=1).to_numpy(float)
            < config.subcooled_limit_c
        )
        rejected_count += int((~valid).sum())
        block = pd.concat([features.loc[valid].reset_index(drop=True), targets.loc[valid].reset_index(drop=True)], axis=1)
        block[SPLIT_COLUMN] = split_name
        block[THERMAL_DOMAIN_COLUMN] = "subcooled"
        accepted.append(block)
        accepted_count += block.shape[0]
    return pd.concat(accepted, ignore_index=True).iloc[:count].copy(), rejected_count


def generate_ane_benchmark(
    interpolator: SerpentDecayHeatInterpolator,
    config: AneBenchmarkConfig,
) -> tuple[pd.DataFrame, dict[str, object]]:
    if config.cohort_count != COHORT_COUNT:
        raise ValueError(f"This benchmark uses exactly {COHORT_COUNT} inventory cohorts")
    rng = np.random.default_rng(config.benchmark_seed)
    frames: list[pd.DataFrame] = []
    rejected: dict[str, int] = {}
    for split_name, count in split_counts(config.n_samples).items():
        frame, rejected_count = _generate_accepted_split(split_name, count, rng, interpolator, config)
        frames.append(frame)
        rejected[split_name] = rejected_count
    dataset = pd.concat(frames, ignore_index=True)
    dataset.insert(0, "case_id", [f"ANE-{index:06d}" for index in range(dataset.shape[0])])
    metadata = {
        "config": asdict(config),
        "split_sizes": dataset[SPLIT_COLUMN].value_counts().to_dict(),
        "outside_subcooled_domain_rejected": rejected,
        "feature_columns": FEATURE_COLUMNS,
        "target_columns": TARGET_COLUMNS,
        "serpent_domain": asdict(interpolator.domain),
        "sampling_protocol": {
            "iid_burnup": "10th to 90th percentile of the Serpent grid",
            "iid_enrichment": "10th to 90th percentile of the Serpent grid",
            "iid_cooling": "25% to 90% through the log/full-grid span",
            "domain_shift": [
                "short cooling below the IID lower bound",
                "burnup above the IID upper bound",
                "enrichment outside the IID bounds",
                "cooling availability below the IID range",
                "combined short-cooling, high-burnup, degraded-cooling cases",
            ],
        },
    }
    return dataset, metadata


def resplit_benchmark(dataset: pd.DataFrame, random_seed: int) -> pd.DataFrame:
    result = dataset.copy()
    result["design_split"] = result[SPLIT_COLUMN]
    rng = np.random.default_rng(random_seed)
    iid_indices = result.index[~result["design_split"].str.startswith("domain_")].to_numpy(copy=True)
    domain_indices = result.index[result["design_split"].str.startswith("domain_")].to_numpy(copy=True)
    rng.shuffle(iid_indices)
    rng.shuffle(domain_indices)

    train_end = int(round(iid_indices.size * 0.55 / 0.85))
    val_end = train_end + int(round(iid_indices.size * 0.15 / 0.85))
    result.loc[iid_indices[:train_end], SPLIT_COLUMN] = "train"
    result.loc[iid_indices[train_end:val_end], SPLIT_COLUMN] = "val"
    result.loc[iid_indices[val_end:], SPLIT_COLUMN] = "iid_test"
    domain_val_end = domain_indices.size // 2
    result.loc[domain_indices[:domain_val_end], SPLIT_COLUMN] = "domain_val"
    result.loc[domain_indices[domain_val_end:], SPLIT_COLUMN] = "domain_test"
    return result


def analytical_constant_heat_temperature(
    initial_temp_c: np.ndarray,
    equilibrium_temp_c_value: np.ndarray,
    total_kw_per_k: np.ndarray,
    capacity_kj_per_k: np.ndarray,
    elapsed_seconds: float,
) -> np.ndarray:
    return equilibrium_temp_c_value + (initial_temp_c - equilibrium_temp_c_value) * np.exp(
        -total_kw_per_k * elapsed_seconds / capacity_kj_per_k
    )


def build_physics_features(features: pd.DataFrame) -> pd.DataFrame:
    engineered = features[FEATURE_COLUMNS].copy()
    weighted_burnup = np.zeros(features.shape[0])
    weighted_log_cooling = np.zeros(features.shape[0])
    weighted_enrichment = np.zeros(features.shape[0])
    for cohort in range(1, COHORT_COUNT + 1):
        fraction = features[f"cohort_{cohort}_fraction"].to_numpy(float)
        weighted_burnup += fraction * features[f"cohort_{cohort}_burnup_gwd_mtu"].to_numpy(float)
        weighted_enrichment += fraction * features[f"cohort_{cohort}_enrichment_wt_pct"].to_numpy(float)
        weighted_log_cooling += fraction * np.log1p(features[f"cohort_{cohort}_cooling_time_days"].to_numpy(float))
    active, passive, total = heat_removal_coefficients(features)
    engineered["weighted_burnup_gwd_mtu"] = weighted_burnup
    engineered["weighted_enrichment_wt_pct"] = weighted_enrichment
    engineered["weighted_log_cooling_days"] = weighted_log_cooling
    engineered["active_heat_removal_kw_per_k"] = active
    engineered["total_heat_removal_kw_per_k"] = total
    engineered["thermal_capacity_gj_per_k"] = features["pool_volume_m3"] * 997.0 * 4.186 / 1e6
    engineered["cooling_time_constant_h"] = features["pool_volume_m3"] * 997.0 * 4.186 / total / 3600.0
    engineered["inlet_ambient_delta_c"] = features["inlet_temp_c"] - features["ambient_temp_c"]
    engineered["passive_fraction"] = passive / total
    return engineered
