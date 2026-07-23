from __future__ import annotations

import argparse
import json
from pathlib import Path

from nuclear_sfp_nn.ane_benchmark import generate_ane_benchmark
from nuclear_sfp_nn.ane_config import AneBenchmarkConfig
from nuclear_sfp_nn.serpent_data import SerpentDecayHeatInterpolator


def main() -> None:
    parser = argparse.ArgumentParser(description="Build the fixed Serpent-informed ANE benchmark dataset.")
    parser.add_argument("--grid", type=Path, default=Path("data/source/serpent_uox_decay_grid.npz"))
    parser.add_argument("--output-dir", type=Path, default=Path("artifacts/ane_v2"))
    parser.add_argument("--samples", type=int, default=20000)
    parser.add_argument("--benchmark-seed", type=int, default=20260721)
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    config = AneBenchmarkConfig(n_samples=args.samples, benchmark_seed=args.benchmark_seed)
    dataset, metadata = generate_ane_benchmark(SerpentDecayHeatInterpolator(args.grid), config)
    dataset.to_csv(args.output_dir / "benchmark_dataset.csv.gz", index=False, compression="gzip")
    (args.output_dir / "benchmark_metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    print(json.dumps(metadata["split_sizes"], indent=2))


if __name__ == "__main__":
    main()
