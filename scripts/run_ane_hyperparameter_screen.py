from __future__ import annotations

import argparse
import json
from dataclasses import asdict
from pathlib import Path

import pandas as pd

from nuclear_sfp_nn.ane_benchmark import FEATURE_COLUMNS, SPLIT_COLUMN, TARGET_COLUMNS, resplit_benchmark
from nuclear_sfp_nn.ane_config import AneTrainingConfig
from nuclear_sfp_nn.ane_evaluation import evaluate_predictions
from nuclear_sfp_nn.ane_modeling import build_model_candidates


NEURAL_MODELS = [
    "mlp_ensemble",
    "physics_feature_mlp",
    "pinn_mlp",
    "decay_residual_hybrid",
    "pinn_decay_residual_hybrid",
]


def main() -> None:
    parser = argparse.ArgumentParser(description="Validation-only ANE neural hyperparameter screen.")
    parser.add_argument("--dataset", type=Path, default=Path("artifacts/ane_v2/benchmark_dataset.csv.gz"))
    parser.add_argument("--output-dir", type=Path, default=Path("artifacts/ane_v2/hyperparameter_screen"))
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--ensemble-size", type=int, default=1)
    parser.add_argument("--max-epochs", type=int, default=100)
    parser.add_argument("--max-train-cases", type=int, default=4000)
    parser.add_argument("--max-validation-cases", type=int, default=1000)
    parser.add_argument("--device", default="auto")
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    dataset = resplit_benchmark(pd.read_csv(args.dataset), args.seed)
    splits = {name: frame.reset_index(drop=True) for name, frame in dataset.groupby(SPLIT_COLUMN)}
    splits["train"] = splits["train"].sample(
        min(args.max_train_cases, splits["train"].shape[0]), random_state=args.seed
    ).reset_index(drop=True)
    for split_name in ("val", "domain_val"):
        splits[split_name] = splits[split_name].sample(
            min(args.max_validation_cases, splits[split_name].shape[0]), random_state=args.seed
        ).reset_index(drop=True)
    train_scale = splits["train"][TARGET_COLUMNS].std(ddof=0)
    candidates = [
        AneTrainingConfig(
            ensemble_size=args.ensemble_size,
            hidden_layer_sizes=(96, 48),
            max_epochs=args.max_epochs,
            learning_rate=1e-3,
            heat_balance_weight=0.01,
            device=args.device,
        ),
        AneTrainingConfig(
            ensemble_size=args.ensemble_size,
            hidden_layer_sizes=(128, 64),
            max_epochs=args.max_epochs,
            learning_rate=1e-3,
            heat_balance_weight=0.05,
            device=args.device,
        ),
        AneTrainingConfig(
            ensemble_size=args.ensemble_size,
            hidden_layer_sizes=(192, 96),
            max_epochs=args.max_epochs,
            learning_rate=5e-4,
            heat_balance_weight=0.05,
            device=args.device,
        ),
        AneTrainingConfig(
            ensemble_size=args.ensemble_size,
            hidden_layer_sizes=(128, 64),
            max_epochs=args.max_epochs,
            learning_rate=5e-4,
            heat_balance_weight=0.10,
            device=args.device,
        ),
    ]
    rows = []
    for candidate_index, config in enumerate(candidates, start=1):
        models = build_model_candidates(config, args.seed + candidate_index * 1000)
        for model_name in NEURAL_MODELS:
            estimator = models[model_name]
            kwargs = {}
            if "pinn" in model_name:
                kwargs = {
                    "validation_features": splits["val"][FEATURE_COLUMNS],
                    "validation_targets": splits["val"][TARGET_COLUMNS],
                }
            estimator.fit(splits["train"][FEATURE_COLUMNS], splits["train"][TARGET_COLUMNS], **kwargs)
            split_scores = {}
            for split_name in ("val", "domain_val"):
                prediction = estimator.predict(splits[split_name][FEATURE_COLUMNS])
                metrics = evaluate_predictions(
                    splits[split_name][TARGET_COLUMNS], prediction, model_name, split_name, train_scale
                )
                split_scores[split_name] = float(metrics["nrmse"].mean())
            rows.append(
                {
                    "candidate": candidate_index,
                    "model": model_name,
                    "iid_validation_mean_nrmse": split_scores["val"],
                    "domain_validation_mean_nrmse": split_scores["domain_val"],
                    "selection_score": 0.7 * split_scores["val"] + 0.3 * split_scores["domain_val"],
                    **asdict(config),
                }
            )
    results = pd.DataFrame(rows)
    results.to_csv(args.output_dir / "screen_results.csv", index=False)
    candidate_summary = results.groupby("candidate", as_index=False)["selection_score"].mean().sort_values("selection_score")
    selected_index = int(candidate_summary.iloc[0]["candidate"])
    selected = candidates[selected_index - 1]
    (args.output_dir / "selected_config.json").write_text(json.dumps(asdict(selected), indent=2), encoding="utf-8")
    selected_by_model = {}
    for model_name in NEURAL_MODELS:
        model_row = results[results["model"] == model_name].sort_values("selection_score").iloc[0]
        candidate = candidates[int(model_row["candidate"]) - 1]
        selected_by_model[model_name] = asdict(candidate)
    (args.output_dir / "selected_configs_by_model.json").write_text(
        json.dumps(selected_by_model, indent=2), encoding="utf-8"
    )
    print(json.dumps({"selected_candidate": selected_index, "config": asdict(selected), "by_model": selected_by_model}, indent=2))


if __name__ == "__main__":
    main()
