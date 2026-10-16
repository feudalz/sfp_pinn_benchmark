from __future__ import annotations

import argparse
import json
from dataclasses import asdict
from pathlib import Path

import numpy as np
import pandas as pd

from nuclear_sfp_nn.ane_benchmark import (
    DOMAIN_COLUMN,
    FEATURE_COLUMNS,
    SPLIT_COLUMN,
    TARGET_COLUMNS,
    generate_ane_benchmark,
    resplit_benchmark,
    solve_pool_transient,
)
from nuclear_sfp_nn.ane_config import AneBenchmarkConfig, AneTrainingConfig
from nuclear_sfp_nn.ane_evaluation import (
    METRIC_COLUMNS,
    bootstrap_metric_intervals,
    evaluate_models_on_clab,
    evaluate_predictions,
    inference_benchmark,
    monotonic_violation_rate,
    physics_diagnostics,
)
from nuclear_sfp_nn.ane_modeling import fit_ane_models, predict_with_optional_uncertainty
from nuclear_sfp_nn.serpent_data import (
    SERPENT_ARCHIVE_SHA256,
    SerpentDecayHeatInterpolator,
    evaluate_reference_on_clab,
    preprocess_serpent_archive,
    read_clab_measurements,
    sha256_file,
)


DEFAULT_SEEDS = (11, 23, 42, 73, 101)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run the ANE Serpent-informed benchmark and five-seed comparison.")
    parser.add_argument("--output-dir", type=Path, default=Path("artifacts/ane_v2"))
    parser.add_argument("--archive", type=Path, default=Path("data/source/UU_PWR_UOX-MOX.zip"))
    parser.add_argument("--grid", type=Path, default=Path("data/source/serpent_uox_decay_grid.npz"))
    parser.add_argument("--clab", type=Path, default=Path("data/source/SKB2006.txt"))
    parser.add_argument("--samples", type=int, default=20000)
    parser.add_argument("--benchmark-seed", type=int, default=20260721)
    parser.add_argument("--seeds", default=",".join(str(seed) for seed in DEFAULT_SEEDS))
    parser.add_argument("--ensemble-size", type=int, default=5)
    parser.add_argument("--max-epochs", type=int, default=300)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--device", default="auto")
    parser.add_argument(
        "--training-config",
        type=Path,
        default=Path(__file__).resolve().parents[1] / "configs" / "reported_model_configs.json",
    )
    parser.add_argument("--skip-existing", action="store_true")
    return parser.parse_args()


def _parse_seeds(value: str) -> list[int]:
    return [int(part.strip()) for part in value.split(",") if part.strip()]


def _ensure_grid(archive: Path, grid: Path) -> None:
    if grid.exists():
        return
    if not archive.exists():
        raise FileNotFoundError(
            f"Missing Serpent archive at {archive}. Run scripts/download_ane_source_data.py first."
        )
    actual = sha256_file(archive)
    if actual != SERPENT_ARCHIVE_SHA256:
        raise ValueError(f"Serpent archive checksum mismatch: {actual}")
    preprocess_serpent_archive(archive, grid)


def _reference_validation(interpolator, clab_path: Path, output_dir: Path) -> pd.DataFrame:
    measurements = read_clab_measurements(clab_path)
    results = evaluate_reference_on_clab(interpolator, measurements)
    results.to_csv(output_dir / "tables" / "serpent_reference_clab_predictions.csv", index=False)
    rows = []
    for prediction_column, label in [
        ("serpent_interpolated_w", "serpent_interpolation"),
        ("published_corrected_w", "solans_27.1_w_correction"),
    ]:
        for subset, mask in {
            "clab_17x17": results["geometry"] == "17x17",
            "clab_all_geometry_adjusted": np.ones(results.shape[0], dtype=bool),
        }.items():
            error = results.loc[mask, prediction_column] - results.loc[mask, "measured_decay_heat_w"]
            measured = results.loc[mask, "measured_decay_heat_w"]
            rows.append(
                {
                    "method": label,
                    "subset": subset,
                    "n": int(mask.sum()),
                    "mae_w": float(np.abs(error).mean()),
                    "rmse_w": float(np.sqrt(np.mean(error**2))),
                    "mape_pct": float(np.mean(np.abs(error) / measured) * 100.0),
                    "bias_w": float(error.mean()),
                    "max_abs_error_w": float(np.abs(error).max()),
                }
            )
    metrics = pd.DataFrame(rows)
    metrics.to_csv(output_dir / "tables" / "serpent_reference_clab_metrics.csv", index=False)
    return measurements


def _time_step_convergence(
    dataset: pd.DataFrame,
    interpolator: SerpentDecayHeatInterpolator,
    benchmark_seed: int,
    output_dir: Path,
) -> None:
    cases = dataset[dataset[SPLIT_COLUMN] == "domain_test"].sample(
        min(128, int((dataset[SPLIT_COLUMN] == "domain_test").sum())),
        random_state=benchmark_seed,
    )
    values = {}
    for minutes in (60, 30, 15, 5):
        targets, _ = solve_pool_transient(
            cases[FEATURE_COLUMNS],
            interpolator,
            AneBenchmarkConfig(
                n_samples=cases.shape[0],
                benchmark_seed=benchmark_seed,
                time_step_minutes=minutes,
            ),
        )
        values[minutes] = targets
    reference = values[5]
    rows = []
    for minutes, targets in values.items():
        for target in ["temp_6h_c", "temp_24h_c", "peak_temp_48h_c"]:
            difference = targets[target] - reference[target]
            rows.append(
                {
                    "time_step_minutes": minutes,
                    "target": target,
                    "max_abs_difference_c_vs_5_min": float(np.abs(difference).max()),
                    "rmse_difference_c_vs_5_min": float(np.sqrt(np.mean(difference**2))),
                }
            )
    pd.DataFrame(rows).to_csv(output_dir / "tables" / "time_step_convergence.csv", index=False)


def _thermal_consistency_table(dataset: pd.DataFrame, output_dir: Path) -> None:
    rows = [
        {
            "source": "Ge et al. (2016), DOI 10.1007/s41365-016-0017-6",
            "published_quantity": "Maximum abnormal-condition SFP heat load",
            "published_value": "11.98 MW",
            "benchmark_envelope": f"{dataset['decay_heat_kw'].min() / 1000:.3f}-{dataset['decay_heat_kw'].max() / 1000:.3f} MW",
            "interpretation": "Published heat-load scale lies within the benchmark envelope.",
        },
        {
            "source": "Ge et al. (2016), DOI 10.1007/s41365-016-0017-6",
            "published_quantity": "Maximum permissible pool-water temperature",
            "published_value": "80 degC",
            "benchmark_envelope": f"{dataset['peak_temp_48h_c'].min():.2f}-{dataset['peak_temp_48h_c'].max():.2f} degC",
            "interpretation": "The benchmark spans temperatures below and above the cited design limit while remaining subcooled.",
        },
        {
            "source": "U.S. NRC NUREG-1738 (2001), Table 2.1",
            "published_quantity": "PWR heat-up and boiloff to three feet above fuel after two years decay, 60 GWd/MTU",
            "published_value": "272 h",
            "benchmark_envelope": "0-48 h subcooled transient",
            "interpretation": "Boiloff is outside the declared model domain and is not extrapolated from the 48 h surrogate.",
        },
    ]
    pd.DataFrame(rows).to_csv(output_dir / "tables" / "external_thermal_consistency.csv", index=False)


def run_seed(
    seed: int,
    dataset: pd.DataFrame,
    measurements: pd.DataFrame,
    config: AneTrainingConfig,
    model_configs: dict[str, AneTrainingConfig],
    output_dir: Path,
) -> None:
    seed_dir = output_dir / f"seed_{seed}"
    tables = seed_dir / "tables"
    predictions_dir = seed_dir / "predictions"
    tables.mkdir(parents=True, exist_ok=True)
    predictions_dir.mkdir(parents=True, exist_ok=True)
    seeded_dataset = resplit_benchmark(dataset, seed)
    seeded_dataset[["case_id", "design_split", SPLIT_COLUMN]].to_csv(
        seed_dir / "split_manifest.csv", index=False
    )
    splits = {name: frame.reset_index(drop=True) for name, frame in seeded_dataset.groupby(SPLIT_COLUMN)}
    models = fit_ane_models(splits["train"], splits["val"], config, seed, model_configs=model_configs)
    train_scale = splits["train"][TARGET_COLUMNS].std(ddof=0)
    metric_frames = []
    diagnostic_rows = []
    timing_rows = []
    model_estimators = {name: model.estimator for name, model in models.items()}
    for name, fitted in models.items():
        timing = inference_benchmark(fitted.estimator, splits["iid_test"])
        timing_rows.append(
            {
                "model": name,
                "fit_seconds": fitted.fit_seconds,
                "parameter_or_tree_node_count": fitted.parameter_count,
                **timing,
            }
        )
        for split_name in ("val", "domain_val", "iid_test", "domain_test"):
            frame = splits[split_name]
            prediction, uncertainty = predict_with_optional_uncertainty(fitted.estimator, frame[FEATURE_COLUMNS])
            metric_frames.append(
                evaluate_predictions(frame[TARGET_COLUMNS], prediction, name, split_name, train_scale)
            )
            diagnostics = physics_diagnostics(frame[FEATURE_COLUMNS], prediction)
            diagnostics["monotonic_pair_violation_rate"] = monotonic_violation_rate(
                fitted.estimator, frame[FEATURE_COLUMNS], seed
            )
            diagnostic_rows.append({"model": name, "split": split_name, **diagnostics})
            if split_name in {"iid_test", "domain_test"}:
                export = frame[[SPLIT_COLUMN, DOMAIN_COLUMN, *FEATURE_COLUMNS, *TARGET_COLUMNS]].copy()
                for target_index, target in enumerate(TARGET_COLUMNS):
                    export[f"predicted_{target}"] = prediction[:, target_index]
                    export[f"ensemble_spread_{target}"] = uncertainty[:, target_index]
                export.to_csv(predictions_dir / f"{name}_{split_name}.csv", index=False)
    metrics = pd.concat(metric_frames, ignore_index=True)
    metrics.to_csv(tables / "metrics.csv", index=False)
    pd.DataFrame(diagnostic_rows).to_csv(tables / "physics_diagnostics.csv", index=False)
    pd.DataFrame(timing_rows).to_csv(tables / "computational_cost.csv", index=False)
    clab_predictions, clab_metrics = evaluate_models_on_clab(
        model_estimators,
        measurements,
        splits["train"][FEATURE_COLUMNS],
    )
    clab_predictions.to_csv(tables / "clab_model_predictions.csv", index=False)
    clab_metrics.to_csv(tables / "clab_model_metrics.csv", index=False)
    with (seed_dir / "config.json").open("w", encoding="utf-8") as handle:
        json.dump(
            {
                "seed": seed,
                "default_training": asdict(config),
                "model_training": {name: asdict(value) for name, value in model_configs.items()},
            },
            handle,
            indent=2,
        )


def aggregate(output_dir: Path, seeds: list[int]) -> dict[str, object]:
    all_metrics = []
    all_diagnostics = []
    all_cost = []
    all_clab = []
    for seed in seeds:
        table_dir = output_dir / f"seed_{seed}" / "tables"
        for collection, filename in [
            (all_metrics, "metrics.csv"),
            (all_diagnostics, "physics_diagnostics.csv"),
            (all_cost, "computational_cost.csv"),
            (all_clab, "clab_model_metrics.csv"),
        ]:
            frame = pd.read_csv(table_dir / filename)
            frame.insert(0, "seed", seed)
            collection.append(frame)
    tables = output_dir / "tables"
    metrics = pd.concat(all_metrics, ignore_index=True)
    metrics.to_csv(tables / "all_seed_metrics.csv", index=False)
    diagnostics = pd.concat(all_diagnostics, ignore_index=True)
    diagnostics.to_csv(tables / "all_seed_physics_diagnostics.csv", index=False)
    pd.concat(all_cost, ignore_index=True).to_csv(tables / "all_seed_computational_cost.csv", index=False)
    pd.concat(all_clab, ignore_index=True).to_csv(tables / "all_seed_clab_model_metrics.csv", index=False)

    aggregate_metrics = metrics.groupby(["model", "split", "target"])[METRIC_COLUMNS].agg(["mean", "std"])
    aggregate_metrics.columns = ["_".join(column) for column in aggregate_metrics.columns]
    aggregate_metrics = aggregate_metrics.reset_index()
    aggregate_metrics.to_csv(tables / "aggregate_metrics.csv", index=False)

    validation = (
        metrics[metrics["split"].isin(["val", "domain_val"])]
        .groupby(["seed", "model", "split"], as_index=False)["nrmse"]
        .mean()
        .pivot(index=["seed", "model"], columns="split", values="nrmse")
        .reset_index()
    )
    validation["selection_score"] = 0.7 * validation["val"] + 0.3 * validation["domain_val"]
    validation.to_csv(tables / "validation_selection_scores_by_seed.csv", index=False)
    selection = (
        validation.groupby("model", as_index=False)["selection_score"]
        .agg(["mean", "std"])
        .reset_index()
        .sort_values("mean")
    )
    if "index" in selection.columns:
        selection = selection.drop(columns="index")
    selection.to_csv(tables / "validation_model_selection.csv", index=False)
    primary_model = str(selection.iloc[0]["model"])

    primary_ci = []
    for seed in seeds:
        prediction_file = output_dir / f"seed_{seed}" / "predictions" / f"{primary_model}_domain_test.csv"
        frame = pd.read_csv(prediction_file)
        prediction = frame[[f"predicted_{target}" for target in TARGET_COLUMNS]].to_numpy(float)
        prediction_frame = pd.DataFrame(prediction, columns=TARGET_COLUMNS)
        primary_ci.append(
            bootstrap_metric_intervals(
                frame[TARGET_COLUMNS],
                prediction_frame.to_numpy(),
                primary_model,
                "domain_test",
                seed,
                replicates=500,
            ).assign(seed=seed)
        )
    pd.concat(primary_ci, ignore_index=True).to_csv(tables / "primary_model_bootstrap_intervals.csv", index=False)

    summary = {
        "seeds": seeds,
        "primary_model_selected_on_validation_only": primary_model,
        "selection_rule": "0.7 * IID validation mean NRMSE + 0.3 * domain-shift validation mean NRMSE",
        "test_results_used_for_selection": False,
        "external_clab_used_for_selection": False,
    }
    with (output_dir / "summary.json").open("w", encoding="utf-8") as handle:
        json.dump(summary, handle, indent=2)
    return summary


def main() -> None:
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    (args.output_dir / "tables").mkdir(exist_ok=True)
    _ensure_grid(args.archive, args.grid)
    interpolator = SerpentDecayHeatInterpolator(args.grid)
    benchmark_config = AneBenchmarkConfig(n_samples=args.samples, benchmark_seed=args.benchmark_seed)
    dataset_path = args.output_dir / "benchmark_dataset.csv.gz"
    metadata_path = args.output_dir / "benchmark_metadata.json"
    if dataset_path.exists() and metadata_path.exists():
        dataset = pd.read_csv(dataset_path)
    else:
        dataset, metadata = generate_ane_benchmark(interpolator, benchmark_config)
        dataset.to_csv(dataset_path, index=False, compression="gzip")
        with metadata_path.open("w", encoding="utf-8") as handle:
            json.dump(metadata, handle, indent=2)
    measurements = _reference_validation(interpolator, args.clab, args.output_dir)
    _time_step_convergence(dataset, interpolator, args.benchmark_seed, args.output_dir)
    _thermal_consistency_table(dataset, args.output_dir)
    training_config = AneTrainingConfig(
        ensemble_size=args.ensemble_size,
        max_epochs=args.max_epochs,
        batch_size=args.batch_size,
        device=args.device,
    )
    if not args.training_config.exists():
        raise FileNotFoundError(
            f"Training configuration not found: {args.training_config}. "
            "Run scripts/run_ane_hyperparameter_screen.py first."
        )
    model_configs = {}
    selected_by_model = json.loads(args.training_config.read_text(encoding="utf-8"))
    for model_name, selected_values in selected_by_model.items():
        selected_values["hidden_layer_sizes"] = tuple(selected_values["hidden_layer_sizes"])
        selected_values.update(
            ensemble_size=args.ensemble_size,
            max_epochs=args.max_epochs,
            batch_size=args.batch_size,
            device=args.device,
        )
        model_configs[model_name] = AneTrainingConfig(**selected_values)
    seeds = _parse_seeds(args.seeds)
    for seed in seeds:
        if args.skip_existing and (args.output_dir / f"seed_{seed}" / "tables" / "metrics.csv").exists():
            continue
        run_seed(seed, dataset, measurements, training_config, model_configs, args.output_dir)
    summary = aggregate(args.output_dir, seeds)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
