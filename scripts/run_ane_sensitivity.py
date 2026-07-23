from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from nuclear_sfp_nn.ane_benchmark import FEATURE_COLUMNS, solve_pool_transient
from nuclear_sfp_nn.ane_config import AneBenchmarkConfig
from nuclear_sfp_nn.serpent_data import SerpentDecayHeatInterpolator


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run one-at-a-time ANE thermal-model sensitivity cases.")
    parser.add_argument("--dataset", type=Path, default=Path("artifacts/ane_v2/benchmark_dataset.csv.gz"))
    parser.add_argument("--grid", type=Path, default=Path("data/source/serpent_uox_decay_grid.npz"))
    parser.add_argument("--output", type=Path, default=Path("artifacts/ane_v2/tables/sensitivity_analysis.csv"))
    return parser.parse_args()


def representative_case(dataset: pd.DataFrame) -> pd.DataFrame:
    train = dataset[dataset["split"] == "train"]
    row = train[FEATURE_COLUMNS].median(numeric_only=True).to_dict()
    fractions = np.array([row[f"cohort_{index}_fraction"] for index in range(1, 4)], dtype=float)
    fractions /= fractions.sum()
    for index, fraction in enumerate(fractions, start=1):
        row[f"cohort_{index}_fraction"] = fraction
    return pd.DataFrame([row])[FEATURE_COLUMNS]


def evaluate(case: pd.DataFrame, interpolator: SerpentDecayHeatInterpolator) -> dict[str, float]:
    targets, _ = solve_pool_transient(case, interpolator, AneBenchmarkConfig(n_samples=1))
    return {column: float(targets.iloc[0][column]) for column in targets.columns}


def main() -> None:
    args = parse_args()
    dataset = pd.read_csv(args.dataset)
    interpolator = SerpentDecayHeatInterpolator(args.grid)
    baseline = representative_case(dataset)
    records = []

    factors = {
        "Pool volume": ("pool_volume_m3", [0.7, 1.0, 1.3]),
        "Active heat-removal capacity": ("cooling_flow_kg_s", [0.7, 1.0, 1.3]),
        "Passive heat loss": ("passive_loss_kw_per_k", [0.7, 1.0, 1.3]),
        "Cooling availability": ("cooling_availability", [0.5, 1.0, 1.5]),
        "Young-cohort inventory share": ("cohort_1_fraction", [0.6, 1.0, 1.4]),
    }
    for factor, (column, levels) in factors.items():
        for multiplier in levels:
            case = baseline.copy()
            if column == "cohort_1_fraction":
                young = float(np.clip(case.at[0, column] * multiplier, 0.05, 0.85))
                old = case.loc[0, ["cohort_2_fraction", "cohort_3_fraction"]].to_numpy(float)
                old *= (1.0 - young) / old.sum()
                case.at[0, "cohort_1_fraction"] = young
                case.at[0, "cohort_2_fraction"] = old[0]
                case.at[0, "cohort_3_fraction"] = old[1]
                level_value = young
            else:
                case.at[0, column] *= multiplier
                if column == "cooling_availability":
                    case.at[0, column] = min(float(case.at[0, column]), 1.0)
                level_value = float(case.at[0, column])
            record = {
                "factor": factor,
                "input_column": column,
                "level_multiplier": multiplier,
                "level_value": level_value,
            }
            record.update(evaluate(case, interpolator))
            records.append(record)

    result = pd.DataFrame(records)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    result.to_csv(args.output, index=False)
    print(result.to_string(index=False))


if __name__ == "__main__":
    main()
