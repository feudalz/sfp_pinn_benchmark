from __future__ import annotations

from time import perf_counter

import numpy as np
import pandas as pd

from .ane_benchmark import COHORT_COUNT, FEATURE_COLUMNS, TARGET_COLUMNS, heat_removal_coefficients


METRIC_COLUMNS = [
    "mae",
    "rmse",
    "mape_pct",
    "bias",
    "abs_error_p50",
    "abs_error_p90",
    "abs_error_p95",
    "abs_error_p99",
    "abs_error_max",
    "nrmse",
]


def evaluate_predictions(
    truth: pd.DataFrame,
    prediction: np.ndarray,
    model: str,
    split: str,
    train_target_scale: pd.Series,
) -> pd.DataFrame:
    rows = []
    for index, target in enumerate(TARGET_COLUMNS):
        actual = truth[target].to_numpy(float)
        estimated = prediction[:, index]
        error = estimated - actual
        absolute = np.abs(error)
        rows.append(
            {
                "model": model,
                "split": split,
                "target": target,
                "n": actual.size,
                "mae": float(absolute.mean()),
                "rmse": float(np.sqrt(np.mean(error**2))),
                "mape_pct": float(np.mean(absolute / np.maximum(np.abs(actual), 1e-9)) * 100.0),
                "bias": float(error.mean()),
                "abs_error_p50": float(np.quantile(absolute, 0.5)),
                "abs_error_p90": float(np.quantile(absolute, 0.9)),
                "abs_error_p95": float(np.quantile(absolute, 0.95)),
                "abs_error_p99": float(np.quantile(absolute, 0.99)),
                "abs_error_max": float(absolute.max()),
                "nrmse": float(np.sqrt(np.mean(error**2)) / max(float(train_target_scale[target]), 1e-12)),
            }
        )
    return pd.DataFrame(rows)


def bootstrap_metric_intervals(
    truth: pd.DataFrame,
    prediction: np.ndarray,
    model: str,
    split: str,
    random_seed: int,
    replicates: int = 1000,
) -> pd.DataFrame:
    rng = np.random.default_rng(random_seed)
    rows = []
    for target_index, target in enumerate(TARGET_COLUMNS):
        actual = truth[target].to_numpy(float)
        estimated = prediction[:, target_index]
        values = {"mae": [], "rmse": [], "bias": []}
        for _ in range(replicates):
            sample = rng.integers(0, actual.size, actual.size)
            error = estimated[sample] - actual[sample]
            values["mae"].append(float(np.abs(error).mean()))
            values["rmse"].append(float(np.sqrt(np.mean(error**2))))
            values["bias"].append(float(error.mean()))
        for metric, samples in values.items():
            rows.append(
                {
                    "model": model,
                    "split": split,
                    "target": target,
                    "metric": metric,
                    "ci_low": float(np.quantile(samples, 0.025)),
                    "ci_high": float(np.quantile(samples, 0.975)),
                    "bootstrap_replicates": replicates,
                }
            )
    return pd.DataFrame(rows)


def physics_diagnostics(
    features: pd.DataFrame, prediction: np.ndarray, temperature_tolerance_c: float = 1e-6
) -> dict[str, float]:
    active, passive, _ = heat_removal_coefficients(features)
    residual = (
        prediction[:, 0]
        - active * (prediction[:, 1] - features["inlet_temp_c"].to_numpy(float))
        - passive * (prediction[:, 1] - features["ambient_temp_c"].to_numpy(float))
    )
    nominal_active = (
        features["cooling_flow_kg_s"].to_numpy(float)
        * 4.186
        * features["heat_exchanger_effectiveness"].to_numpy(float)
    )
    initial = (
        prediction[:, 0]
        + nominal_active * features["inlet_temp_c"].to_numpy(float)
        + passive * features["ambient_temp_c"].to_numpy(float)
    ) / np.maximum(nominal_active + passive, 1e-6)
    heating = prediction[:, 1] >= initial
    between_steps = np.where(heating, prediction[:, 2] - prediction[:, 3], prediction[:, 3] - prediction[:, 2])
    initial_side = np.where(heating, initial - prediction[:, 2], prediction[:, 2] - initial)
    equilibrium_side = np.where(heating, prediction[:, 3] - prediction[:, 1], prediction[:, 1] - prediction[:, 3])
    peak_consistency = np.maximum.reduce([initial, prediction[:, 2], prediction[:, 3]]) - prediction[:, 4]
    order_violation = np.maximum.reduce(
        [between_steps, initial_side, equilibrium_side, peak_consistency]
    ) > temperature_tolerance_c
    return {
        "heat_balance_residual_rmse_kw": float(np.sqrt(np.mean(residual**2))),
        "heat_balance_residual_relative_pct": float(
            np.mean(np.abs(residual) / np.maximum(np.abs(prediction[:, 0]), 1.0)) * 100.0
        ),
        "transient_order_violation_rate": float(order_violation.mean()),
    }


def monotonic_violation_rate(estimator: object, features: pd.DataFrame, random_seed: int, sample_size: int = 512) -> float:
    rng = np.random.default_rng(random_seed)
    sample = features.sample(min(sample_size, features.shape[0]), random_state=random_seed)[FEATURE_COLUMNS].copy()
    more_cooling = sample.copy()
    higher_burnup = sample.copy()
    for cohort in range(1, COHORT_COUNT + 1):
        more_cooling[f"cohort_{cohort}_cooling_time_days"] *= 1.05
        higher_burnup[f"cohort_{cohort}_burnup_gwd_mtu"] += 1.0
        more_cooling[f"cohort_{cohort}_cooling_time_days"] = np.minimum(
            more_cooling[f"cohort_{cohort}_cooling_time_days"], 25550.0
        )
        higher_burnup[f"cohort_{cohort}_burnup_gwd_mtu"] = np.minimum(
            higher_burnup[f"cohort_{cohort}_burnup_gwd_mtu"], 70.0
        )
    base = estimator.predict(sample)[:, 0]
    cooling = estimator.predict(more_cooling)[:, 0]
    burnup = estimator.predict(higher_burnup)[:, 0]
    return float(np.mean((cooling > base) | (burnup < base)))


def inference_benchmark(estimator: object, features: pd.DataFrame, repeats: int = 5) -> dict[str, float]:
    sample = features[FEATURE_COLUMNS].head(min(1000, features.shape[0]))
    estimator.predict(sample.head(2))
    durations = []
    for _ in range(repeats):
        start = perf_counter()
        estimator.predict(sample)
        durations.append(perf_counter() - start)
    median = float(np.median(durations))
    return {
        "inference_cases": int(sample.shape[0]),
        "median_inference_seconds": median,
        "microseconds_per_case": median / sample.shape[0] * 1e6,
    }


def build_homogeneous_external_cases(measurements: pd.DataFrame, training_features: pd.DataFrame) -> pd.DataFrame:
    medians = training_features[FEATURE_COLUMNS].median(numeric_only=True)
    rows = []
    for _, measurement in measurements.iterrows():
        row = medians.to_dict()
        row["assemblies_in_pool"] = 600.0
        for cohort in range(1, COHORT_COUNT + 1):
            row[f"cohort_{cohort}_fraction"] = 1.0 / COHORT_COUNT
            row[f"cohort_{cohort}_burnup_gwd_mtu"] = measurement["burnup_gwd_mtu"]
            row[f"cohort_{cohort}_enrichment_wt_pct"] = measurement["enrichment_wt_pct"]
            row[f"cohort_{cohort}_cooling_time_days"] = measurement["cooling_time_days"]
        rows.append(row)
    return pd.DataFrame(rows)[FEATURE_COLUMNS]


def evaluate_models_on_clab(
    models: dict[str, object],
    measurements: pd.DataFrame,
    training_features: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    cases = build_homogeneous_external_cases(measurements, training_features)
    predictions = []
    metrics = []
    measured = measurements["measured_decay_heat_w"].to_numpy(float)
    for name, estimator in models.items():
        predicted = estimator.predict(cases)[:, 0] * 1000.0 / cases["assemblies_in_pool"].to_numpy(float)
        error = predicted - measured
        for index, row in measurements.reset_index(drop=True).iterrows():
            predictions.append(
                {
                    "model": name,
                    "assembly_id": row["assembly_id"],
                    "geometry": row["geometry"],
                    "measured_decay_heat_w": measured[index],
                    "predicted_decay_heat_w": predicted[index],
                    "error_w": error[index],
                }
            )
        for subset_name, mask in {
            "clab_17x17": measurements["geometry"].to_numpy(str) == "17x17",
            "clab_all_uncorrected_geometry": np.ones(measurements.shape[0], dtype=bool),
        }.items():
            subset_error = error[mask]
            subset_measured = measured[mask]
            metrics.append(
                {
                    "model": name,
                    "split": subset_name,
                    "n": int(mask.sum()),
                    "mae_w": float(np.abs(subset_error).mean()),
                    "rmse_w": float(np.sqrt(np.mean(subset_error**2))),
                    "mape_pct": float(np.mean(np.abs(subset_error) / subset_measured) * 100.0),
                    "bias_w": float(subset_error.mean()),
                    "max_abs_error_w": float(np.abs(subset_error).max()),
                }
            )
    return pd.DataFrame(predictions), pd.DataFrame(metrics)
