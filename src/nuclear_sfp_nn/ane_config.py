from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class AneBenchmarkConfig:
    n_samples: int = 20000
    benchmark_seed: int = 20260721
    transient_hours: int = 48
    time_step_minutes: int = 30
    cohort_count: int = 3
    subcooled_limit_c: float = 95.0


@dataclass(frozen=True)
class AneTrainingConfig:
    ensemble_size: int = 5
    hidden_layer_sizes: tuple[int, int] = (128, 64)
    max_epochs: int = 400
    batch_size: int = 256
    patience: int = 35
    learning_rate: float = 1e-3
    heat_balance_weight: float = 0.05
    order_weight: float = 0.02
    monotonic_weight: float = 0.02
    device: str = "auto"
